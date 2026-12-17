"""
Inference resource consumption of the MoE checkpoints produced by
MoE_pipeline_Jetson.py, loaded with load_global_moe() from MoE_inference_Jetson.py.

Profiles each checkpoint on the test loader MoE_inference_Jetson.py pairs it with:
    experience_0     MoE_experience_0.pt       first_experience_test_loader
    experience_1     MoE_experience_1.pt       middle_experience_test_loader
    final_experience MoE_final_experience.pt   last_experience_test_loader
                                               + test_loader (entire test set)

Per checkpoint it measures:
  * size:     parameters per component (gate if present + 4 experts), parameter
              and buffer memory, GPU memory taken by loading the model
  * PyTorch Profiler (recipe steps 3-6, one batch from the paired loader):
              operator time (CPU/CUDA), memory, input shapes, FLOPs, Chrome
              trace, stack traces, and CUDA time per component
              https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html
  * latency per batch size (profiler off): mean / p50 / p95 / p99 of one
              forward pass, timed with CUDA events; throughput; peak GPU memory;
              CPU time per batch and per image (separate pass)
  * test pass on the real test loader(s): end-to-end time incl. data loading
              and copy to the GPU, throughput, CPU time, peak memory
  * power and energy for every measured window:
              --power tegrastats  Jetson (default there): reads the power rails
                                  from tegrastats while the script runs
              --power nvml        discrete NVIDIA GPU (needs nvidia-ml-py)
              --power none        timing and memory only
  * windows.csv: wall-clock start/end (Unix time and local time, ms) of every
              measured window, for lining up with a tegrastats log of your own

Run from the repository root (the script imports MoE_inference_Jetson.py, which uses
MoE_pipeline_Jetson.py and ResNet20_DynamicModel_Jetson.py, all at the root; the checkpoints
are read from --model-dir, ./re-running_experiments_specialised_models/ by default), then:

    python profile_resource_consumption_scripts/PROFILE_MoE_pipeline_INFERENCE.py
    python profile_resource_consumption_scripts/PROFILE_MoE_pipeline_INFERENCE.py --runs final_experience
    python profile_resource_consumption_scripts/PROFILE_MoE_pipeline_INFERENCE.py --batch-sizes 1 32 --iters 500

On a Jetson, fix the power mode first (sudo nvpmodel -m <mode>; optionally
sudo jetson_clocks) and keep it the same for every run; the script records
`nvpmodel -q` in summary.json.

Results: ./profiler_out_moe_pipeline_inference/
    summary.json, windows.csv, import_log.txt
    <run>/1_time_by_cuda.txt ... 7_test_pass_<loader>.txt, 4_inference_trace.json
"""

import sys
from pathlib import Path
# Put the repository root on the import path so this script can import the modules at the root
# (Config_Jetson, Load_cifar100_Jetson, ...) and the scripts in the other folders, wherever it is run from.
REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import argparse
import contextlib
import csv
import datetime
import gc
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time

import torch
from torch.profiler import profile, ProfilerActivity, record_function

DEVICE = "cuda:0"
ACTIVITIES = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
EXPERT_ATTRS = ["outdoors", "nature", "people", "objects_and_vehicles"]
RUNS = {
    "experience_0": ("MoE_experience_0.pt", ["first_experience_test_loader"]),
    "experience_1": ("MoE_experience_1.pt", ["middle_experience_test_loader"]),
    "final_experience": ("MoE_final_experience.pt", ["last_experience_test_loader", "test_loader"]),
}

try:
    import psutil
except ImportError:
    psutil = None


def say(msg=""):
    """Print to the real console even while stdout is redirected."""
    print(msg, file=sys.__stdout__, flush=True)


def is_jetson():
    return os.path.exists("/etc/nv_tegra_release")


def local_iso(t):
    return datetime.datetime.fromtimestamp(t).isoformat(sep=" ", timespec="milliseconds")


# --------------------------------------------------------------------------- power backends
class NoPower:
    name = "none"

    def start(self):
        pass

    def stop(self):
        pass

    def energy_mj(self):
        return None

    def window(self, p0, p1, e0):
        return {}


class NvmlPower(NoPower):
    """Discrete NVIDIA GPU: GPU power/utilisation sampled via NVML; energy from
    the GPU's cumulative energy counter when available."""
    name = "nvml"

    def __init__(self, interval=0.02):
        import pynvml
        pynvml.nvmlInit()
        self.nv, self.h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)
        self.nv.nvmlDeviceGetPowerUsage(self.h)          # fails here if unsupported
        self.interval, self.samples, self._halt = interval, [], threading.Event()

    def start(self):
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        while not self._halt.is_set():
            try:
                u = self.nv.nvmlDeviceGetUtilizationRates(self.h)
                self.samples.append((time.perf_counter(),
                                     self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000.0, u.gpu))
            except Exception:
                pass
            self._halt.wait(self.interval)

    def stop(self):
        self._halt.set()
        self.th.join()

    def energy_mj(self):
        try:
            return self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h)
        except Exception:
            return None

    def window(self, p0, p1, e0):
        ss = [s for s in list(self.samples) if p0 <= s[0] <= p1]
        out = {"power_samples": len(ss)}
        if ss:
            w = [s[1] for s in ss]
            out.update(avg_power_w=sum(w) / len(w), max_power_w=max(w),
                       avg_gpu_util_pct=sum(s[2] for s in ss) / len(ss))
        e1 = self.energy_mj()
        if e0 is not None and e1 is not None:
            out["energy_j"] = (e1 - e0) / 1000.0
            out["energy_basis"] = "NVML GPU energy counter (GPU only)"
        elif ss:
            out["energy_j"] = out["avg_power_w"] * (p1 - p0)
            out["energy_basis"] = "NVML avg GPU power x time (GPU only)"
        return out


class TegraPower(NoPower):
    """Jetson: runs tegrastats in the background and parses its power rails,
    GPU load (GR3D_FREQ) and RAM. Board-level readings, not per process."""
    name = "tegrastats"
    RAIL = re.compile(r"([A-Za-z0-9_]+) (\d+)mW/(\d+)mW")
    GR3D = re.compile(r"GR3D_FREQ (\d+)%")
    RAM = re.compile(r"RAM (\d+)/(\d+)MB")

    def __init__(self, interval_ms=100):
        if shutil.which("tegrastats") is None:
            raise RuntimeError("tegrastats not found on PATH")
        self.interval_ms, self.samples = interval_ms, []

    def start(self):
        cmd = ["tegrastats", "--interval", str(self.interval_ms)]
        if shutil.which("stdbuf"):            # line-buffer the pipe so samples arrive on time
            cmd = ["stdbuf", "-oL"] + cmd
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, bufsize=1)
        self.th = threading.Thread(target=self._read, daemon=True)
        self.th.start()
        time.sleep(3 * self.interval_ms / 1000 + 0.5)
        if not self.samples:
            say("WARNING: no tegrastats output yet - power/energy may be missing "
                "(check that tegrastats runs without sudo here)")

    def _read(self):
        for line in self.proc.stdout:
            t = time.perf_counter()
            rails = {m.group(1): int(m.group(2)) for m in self.RAIL.finditer(line)}
            if not rails:
                continue
            g, r = self.GR3D.search(line), self.RAM.search(line)
            self.samples.append((t, rails, int(g.group(1)) if g else None,
                                 int(r.group(1)) if r else None))

    def stop(self):
        try:
            self.proc.terminate()
            self.proc.wait(timeout=3)
        except Exception:
            pass

    def window(self, p0, p1, e0):
        ss = [s for s in list(self.samples) if p0 <= s[0] <= p1]
        out = {"power_samples": len(ss)}
        if not ss:
            return out
        names = sorted({k for s in ss for k in s[1]})
        rails = {k: sum(s[1].get(k, 0) for s in ss) / len(ss) / 1000.0 for k in names}
        if "VDD_IN" in rails:                 # Orin NX / Nano: total module input rail
            totals = [s[1].get("VDD_IN", 0) / 1000.0 for s in ss]
            basis = "tegrastats VDD_IN (module input)"
        else:                                 # AGX Orin: no single input rail -> sum of rails
            totals = [sum(s[1].values()) / 1000.0 for s in ss]
            basis = "tegrastats sum of reported rails"
        out.update(avg_power_w=sum(totals) / len(totals), max_power_w=max(totals),
                   rails_avg_w={k: round(v, 3) for k, v in rails.items()},
                   energy_j=sum(totals) / len(totals) * (p1 - p0), energy_basis=basis)
        gr = [s[2] for s in ss if s[2] is not None]
        if gr:
            out["avg_gpu_util_pct"] = sum(gr) / len(gr)
        ram = [s[3] for s in ss if s[3] is not None]
        if ram:
            out["max_board_ram_used_mb"] = max(ram)   # shared CPU/GPU memory on Jetson
        if len(ss) < 5:
            out["energy_note"] = "fewer than 5 power samples - lengthen the window (--min-seconds)"
        return out


def make_power(choice, tegra_ms):
    order = {"auto": (["tegrastats", "nvml"] if is_jetson() else ["nvml"]),
             "tegrastats": ["tegrastats"], "nvml": ["nvml"], "none": []}[choice]
    for name in order:
        try:
            return TegraPower(tegra_ms) if name == "tegrastats" else NvmlPower()
        except Exception as e:
            say(f"Power backend '{name}' unavailable: {e}")
    return NoPower()


# --------------------------------------------------------------------------- measured windows
class Windows:
    """Times a block (CUDA-synchronised at both ends), attaches power/energy for
    exactly that block, and keeps wall-clock start/end for tegrastats alignment."""

    def __init__(self, power):
        self.power, self.rows = power, []

    @contextlib.contextmanager
    def __call__(self, run, name):
        stats = {}
        torch.cuda.synchronize()
        w0, p0, c0, e0 = time.time(), time.perf_counter(), time.process_time(), self.power.energy_mj()
        yield stats
        torch.cuda.synchronize()
        w1, p1, c1 = time.time(), time.perf_counter(), time.process_time()
        stats.update(self.power.window(p0, p1, e0))
        stats.update(seconds=p1 - p0, cpu_seconds_process=c1 - c0)
        self.rows.append({"run": run, "window": name,
                          "start_unix": round(w0, 3), "end_unix": round(w1, 3),
                          "start_local": local_iso(w0), "end_local": local_iso(w1),
                          "seconds": round(p1 - p0, 4),
                          "avg_power_w": stats.get("avg_power_w"),
                          "energy_j": stats.get("energy_j")})


# --------------------------------------------------------------------------- profiler helpers
def cpu_side_rows(ka):
    """Each record_function range appears twice in newer PyTorch: the CPU-side
    range (correct 'CUDA total') and a GPU-side annotation spanning first to last
    kernel, gaps included. Keep the CPU-side row."""
    out = {}
    for e in ka:
        if e.key not in out or e.cpu_time_total > out[e.key].cpu_time_total:
            out[e.key] = e
    return out


def dev_time(e):
    for a in ("device_time_total", "cuda_time_total"):
        if hasattr(e, a):
            return getattr(e, a)
    return 0.0


def label_module(module, name):
    """Puts a module's forward pass inside a named record_function range,
    without changing the model or its state_dict."""
    stack = []

    def pre(m, inp):
        rf = record_function(name)
        rf.__enter__()
        stack.append(rf)

    def post(m, inp, out):
        stack.pop().__exit__(None, None, None)

    return [module.register_forward_pre_hook(pre), module.register_forward_hook(post)]


def pct(sorted_vals, q):
    return sorted_vals[min(len(sorted_vals) - 1, int(round(q * (len(sorted_vals) - 1))))]


# --------------------------------------------------------------------------- one checkpoint
def profile_run(mi, run, ckpt, loader_names, args, windows, log):
    out = os.path.join(args.out, run)
    os.makedirs(out, exist_ok=True)

    def save(name, text):
        with open(os.path.join(out, f"{name}.txt"), "w", encoding="utf-8") as f:
            f.write(text)

    path = os.path.join(args.model_dir, ckpt)
    say(f"\n=== {run}: {path} ===")
    res = {"checkpoint": path, "loaders": loader_names}

    # ---- load: GPU memory taken by the model itself ----
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    with contextlib.redirect_stdout(log):
        try:
            model, _ = mi.load_global_moe(path, device=DEVICE)
        except UnboundLocalError:
            sys.exit(f"{path} is an old-style state_dict: load_global_moe() only defines "
                     f"experience_mapping for checkpoints with 'model_state_dict'.")
    model.eval()
    torch.cuda.synchronize()

    comps = {}
    if getattr(model, "gate", None) is not None:
        comps["gate"] = model.gate
    for a in EXPERT_ATTRS:
        comps[f"expert_{a}"] = getattr(model, a)
    res.update(
        has_gate="gate" in comps,
        routing=getattr(model, "routing", None),
        params_per_component={c: sum(p.numel() for p in m.parameters()) for c, m in comps.items()},
        total_params=sum(p.numel() for p in model.parameters()),
        param_memory_mib=sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20,
        buffer_memory_mib=sum(b.numel() * b.element_size() for b in model.buffers()) / 2**20,
        allocated_by_model_mib=(torch.cuda.memory_allocated() - base) / 2**20)

    loaders = {n: getattr(mi, n) for n in loader_names}
    first = loaders[loader_names[0]]
    x = next(iter(first))[0].to(DEVICE)
    with torch.inference_mode():                         # warm-up: cuDNN autotune, lazy init
        for _ in range(10):
            model(x)
    torch.cuda.synchronize()

    # ---- recipe steps 3+4: time, memory, FLOPs ----
    hooks = [h for c, m in comps.items() for h in label_module(m, c)]
    with profile(activities=ACTIVITIES, record_shapes=True, profile_memory=True,
                 with_flops=True) as prof:
        with record_function("moe_inference"), torch.inference_mode():
            model(x)
    ka = prof.key_averages()
    save("1_time_by_cuda", ka.table(sort_by="cuda_time_total", row_limit=25))
    save("1b_time_by_cpu", ka.table(sort_by="cpu_time_total", row_limit=25))
    save("1c_time_by_input_shape",
         prof.key_averages(group_by_input_shape=True).table(sort_by="cuda_time_total", row_limit=20))
    save("2_memory", ka.table(sort_by="self_cuda_memory_usage", row_limit=15)
         + "\n\n" + ka.table(sort_by="cuda_memory_usage", row_limit=15))

    by = cpu_side_rows(ka)
    total_cuda = dev_time(by["moe_inference"]) if "moe_inference" in by else 0.0
    lines = [f"Batch of {x.size(0)} from {loader_names[0]} (one profiled forward pass; "
             f"CPU times include profiler overhead)\n",
             "component                    CPU total(ms)  CUDA total(ms)  share of CUDA"]
    comp_ms = {}
    for c in comps:
        e = by.get(c)
        if e is None:
            continue
        ct = dev_time(e)
        comp_ms[c] = {"cpu_ms": e.cpu_time_total / 1000, "cuda_ms": ct / 1000}
        lines.append(f"{c:28s} {e.cpu_time_total/1000:13.3f}  {ct/1000:14.3f}  "
                     f"{(ct / total_cuda * 100 if total_cuda else 0):12.1f}%")
    other = total_cuda - sum(v["cuda_ms"] * 1000 for v in comp_ms.values())
    lines.append(f"{'combine (softmax/scatter)':28s} {'':13s}  {other/1000:14.3f}  "
                 f"{(other / total_cuda * 100 if total_cuda else 0):12.1f}%")
    lines.append(f"{'TOTAL moe_inference':28s} {'':13s}  {total_cuda/1000:14.3f}")
    flops = sum(getattr(e, "flops", 0) or 0 for e in ka)
    lines.append(f"\nFLOPs (conv/matmul): {flops/1e9:.3f} GFLOP per batch -> "
                 f"{flops/x.size(0)/1e6:.2f} MFLOP = ~{flops/x.size(0)/2e6:.2f} M MACs per image")
    save("3_per_component", "\n".join(lines))
    res.update(profiled_batch_size=x.size(0), gpu_time_ms_per_batch=total_cuda / 1000,
               per_component_ms=comp_ms, mflop_per_image=flops / x.size(0) / 1e6,
               mmac_per_image=flops / x.size(0) / 2e6)

    # ---- recipe step 5: Chrome trace ----
    with profile(activities=ACTIVITIES) as prof:
        with torch.inference_mode():
            model(x)
    prof.export_chrome_trace(os.path.join(out, "4_inference_trace.json"))

    # ---- recipe step 6: stack traces ----
    try:
        with profile(activities=ACTIVITIES, with_stack=True,
                     experimental_config=torch._C._profiler._ExperimentalConfig(verbose=True)) as prof:
            with torch.inference_mode():
                model(x)
        save("5_stacks", prof.key_averages(group_by_stack_n=5)
             .table(sort_by="self_cuda_time_total", row_limit=10))
    except Exception as e:
        save("5_stacks", f"stack tracing failed: {e}")
    for h in hooks:                                      # latency is measured without hooks
        h.remove()

    # ---- latency per batch size (profiler off) ----
    sample = first.dataset[0][0]
    head = (f"{'batch':>5}  {'mean ms':>8}  {'p50':>7}  {'p95':>7}  {'p99':>7}  {'img/s':>8}  "
            f"{'peak MiB':>8}  {'CPU ms/img':>10}  {'avg W':>6}  {'mJ/img':>8}")
    rows, sweep = [head], []
    for bs in args.batch_sizes:
        xb = torch.stack([sample] * bs).to(DEVICE)
        with torch.inference_mode():
            for _ in range(10):
                model(xb)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        times = []
        with windows(run, f"latency_bs{bs}") as st, torch.inference_mode():
            t_end = time.perf_counter() + args.min_seconds
            while len(times) < args.iters or time.perf_counter() < t_end:
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                model(xb)
                e.record()
                e.synchronize()
                times.append(s.elapsed_time(e))
        ts = sorted(times)
        mean = sum(ts) / len(ts)
        r = {"batch_size": bs, "iterations": len(ts),
             "latency_ms_mean": mean, "latency_ms_p50": pct(ts, 0.50),
             "latency_ms_p95": pct(ts, 0.95), "latency_ms_p99": pct(ts, 0.99),
             "latency_ms_min": ts[0], "latency_ms_max": ts[-1],
             "images_per_s": bs / (mean / 1000),
             "peak_gpu_mib": torch.cuda.max_memory_allocated() / 2**20,
             "reserved_gpu_mib": torch.cuda.max_memory_reserved() / 2**20}
        for k in ("avg_power_w", "max_power_w", "avg_gpu_util_pct", "energy_j",
                  "energy_basis", "power_samples", "rails_avg_w", "energy_note"):
            if k in st:
                r[k] = st[k]
        if "energy_j" in st:
            r["energy_mj_per_image"] = st["energy_j"] * 1000 / (bs * len(ts))

        # CPU time in a separate pass without per-batch synchronisation
        n_cpu = 0
        with windows(run, f"cpu_pass_bs{bs}") as st2, torch.inference_mode():
            th0 = time.thread_time()
            t_end = time.perf_counter() + args.min_seconds
            while n_cpu < args.iters or time.perf_counter() < t_end:
                model(xb)
                n_cpu += 1
            torch.cuda.synchronize()
            th1 = time.thread_time()
        r.update(cpu_ms_per_batch_main_thread=(th1 - th0) * 1000 / n_cpu,
                 cpu_ms_per_batch_process=st2["cpu_seconds_process"] * 1000 / n_cpu,
                 cpu_ms_per_image=st2["cpu_seconds_process"] * 1000 / (n_cpu * bs),
                 wall_ms_per_batch_pipelined=st2["seconds"] * 1000 / n_cpu,
                 cpu_busy_pct=st2["cpu_seconds_process"] / st2["seconds"] * 100)
        sweep.append(r)
        rows.append(f"{bs:5d}  {mean:8.3f}  {r['latency_ms_p50']:7.3f}  {r['latency_ms_p95']:7.3f}  "
                    f"{r['latency_ms_p99']:7.3f}  {r['images_per_s']:8.0f}  {r['peak_gpu_mib']:8.1f}  "
                    f"{r['cpu_ms_per_image']:10.4f}  "
                    + (format(r["avg_power_w"], "6.2f") if "avg_power_w" in r else "   n/a") + "  "
                    + (format(r["energy_mj_per_image"], "8.3f") if "energy_mj_per_image" in r else "     n/a"))
        del xb
    save("6_batch_size_sweep", "\n".join(rows))
    res["batch_size_sweep"] = sweep
    say("\n".join(rows))

    # ---- test passes on the real loaders (end-to-end incl. data loading) ----
    res["test_passes"] = {}
    for name, loader in loaders.items():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        n = 0
        with windows(run, f"test_pass_{name}") as st, torch.inference_mode():
            for xb, *_ in loader:
                model(xb.to(DEVICE, non_blocking=True))
                n += xb.size(0)
        tp = {"loader": name, "images": n, "batch_size": loader.batch_size,
              "seconds": st["seconds"], "images_per_s": n / st["seconds"],
              "ms_per_image": st["seconds"] * 1000 / n,
              "cpu_seconds_process": st["cpu_seconds_process"],
              "cpu_ms_per_image": st["cpu_seconds_process"] * 1000 / n,
              "peak_gpu_mib": torch.cuda.max_memory_allocated() / 2**20,
              "reserved_gpu_mib": torch.cuda.max_memory_reserved() / 2**20}
        if psutil:
            tp["host_rss_mib"] = psutil.Process().memory_info().rss / 2**20
        for k in ("avg_power_w", "max_power_w", "avg_gpu_util_pct", "energy_j", "energy_basis",
                  "power_samples", "rails_avg_w", "max_board_ram_used_mb", "energy_note"):
            if k in st:
                tp[k] = st[k]
        if "energy_j" in st:
            tp["energy_mj_per_image"] = st["energy_j"] * 1000 / n
        res["test_passes"][name] = tp
        save(f"7_test_pass_{name}", json.dumps(tp, indent=2))
        say(f"test pass {name}: {n} images in {st['seconds']:.3f} s "
            f"({n / st['seconds']:.0f} img/s), peak GPU {tp['peak_gpu_mib']:.1f} MiB, "
            f"energy {tp.get('energy_j', 'n/a')} J")

    del model, x
    return res


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", choices=list(RUNS), default=list(RUNS))
    ap.add_argument("--model-dir", default="re-running_experiments_specialised_models")
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32, 128, 256])
    ap.add_argument("--iters", type=int, default=100, help="min. timed forward passes per batch size")
    ap.add_argument("--min-seconds", type=float, default=2.0,
                    help="min. duration of each latency / CPU window (enough power samples)")
    ap.add_argument("--power", choices=["auto", "tegrastats", "nvml", "none"], default="auto")
    ap.add_argument("--tegrastats-interval", type=int, default=100, help="ms")
    ap.add_argument("--out", default="profiler_out_moe_pipeline_inference")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("CUDA is not available - run this on the machine with the NVIDIA GPU.")
    os.makedirs(args.out, exist_ok=True)

    env = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "cuda": torch.version.cuda, "python": platform.python_version(),
           "platform": platform.platform(), "jetson": is_jetson(), "float_dtype": "float32",
           "started_local": local_iso(time.time())}
    if is_jetson():
        try:
            env["nvpmodel"] = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True,
                                             timeout=10).stdout.strip()
        except Exception as e:
            env["nvpmodel"] = f"unavailable: {e}"

    power = make_power(args.power, args.tegrastats_interval)
    env["power_backend"] = power.name
    say(f"Device: {env['device']} | torch {env['torch']} | CUDA {env['cuda']} | "
        f"power: {power.name}" + (f" | {env.get('nvpmodel', '')}" if is_jetson() else ""))

    log = open(os.path.join(args.out, "import_log.txt"), "w", encoding="utf-8", errors="replace")
    with contextlib.redirect_stdout(log):
        import MoE_inference_Jetson as mi                # builds the loaders via MoE_pipeline

    windows = Windows(power)
    power.start()
    results = {}
    try:
        for run in args.runs:
            ckpt, loader_names = RUNS[run]
            results[run] = profile_run(mi, run, ckpt, loader_names, args, windows, log)
    finally:
        power.stop()
        log.close()

    env["finished_local"] = local_iso(time.time())
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"environment": env, "runs": results, "windows": windows.rows}, f, indent=2)
    with open(os.path.join(args.out, "windows.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(windows.rows[0]))
        wr.writeheader()
        wr.writerows(windows.rows)

    say("\n=== Summary ===")
    say(f"{'run':18s} {'params':>9s} {'weights MiB':>11s} {'GPU ms (bs32 prof.)':>19s} "
        f"{'lat bs1 ms':>10s} {'test pass':>28s}")
    for run, r in results.items():
        bs1 = next((s for s in r["batch_size_sweep"] if s["batch_size"] == 1), None)
        tp = r["test_passes"][r["loaders"][0]]
        say(f"{run:18s} {r['total_params']:9d} {r['param_memory_mib']:11.2f} "
            f"{r['gpu_time_ms_per_batch']:19.3f} "
            + (format(bs1["latency_ms_mean"], "10.3f") if bs1 else "       n/a")
            + f" {tp['images']:6d} img in {tp['seconds']:7.3f} s")
    say(f"\nResults in ./{args.out}/ (summary.json, windows.csv, one folder per checkpoint)")


if __name__ == "__main__":
    main()

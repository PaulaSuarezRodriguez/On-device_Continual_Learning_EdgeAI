"""
Training resource consumption of the LwF gating network
(LwFGate in training_scripts/Train_Gate_LwF_Jetson.py) on a discrete NVIDIA GPU or a Jetson.

One gate (ResNet20 with NUM_EXPERTS = 4 outputs) is trained class-incrementally
on the combined stream of all four specialists' data: experiences 0 / 1 / 2 with
13 / 16 / 16 CIFAR classes; the loop stops at experience 3, as in your file. The
gate's output layer never grows. From experience 1 onwards the gate trained on
the previous experience is the LwF teacher.

It runs YOUR LwFGate with the same settings as the __main__ block of that file
("OptimisePerExperience", the best results): batch 32, temperature 2.0,
alpha 1.0, EXPERT_WEIGHT_BETA 0.5 (class-weighted CE from each experience's
expert counts), no early stopping, no freezing, difference_ce_dist not called,
VERBOSE off, loss_metrics evaluator, and per experience:
    exp 0: Experience_0_* specialists, 33 epochs, lr 0.0836, momentum 0.833,
           weight_decay 5.07e-5, label_smoothing 0.189, cosine schedule
    exp 1: Experience_1_* specialists, 30 epochs, lr 0.0254, momentum 0.964,
           weight_decay 6.11e-5, label_smoothing 0.052, constant lr
    exp 2: final_* specialists,        17 epochs, lr 0.0418, momentum 0.844,
           weight_decay 2.19e-4, label_smoothing 0.140, cosine schedule
After each experience it also runs evaluate_all_experiences_post_training on the
test experiences seen so far, as your __main__ does (measured separately; skip
with --no-test-eval). It measures everything through an Avalanche plugin, so the
training code itself is untouched. It does NOT save or overwrite any model files
(gate_lwf_experience_0.pt, gate_lwf_experience_1.pt and
gate_lwf_final_experience.pt are not written).

Measured:
  * per epoch:      train time (excl. periodic eval), images/s, ms/iteration,
                    CPU time per image, peak GPU memory (allocated + reserved),
                    power, energy, GPU utilisation, CPU %, host RAM
  * per experience: total time incl. evaluation, train-only vs eval/other time,
                    energy, peak memory, this experience's gate hyperparameters
                    and expert weights; time and energy of the post-training
                    test evaluation
  * whole run:      wall time, CPU time, total energy (J and kWh), peaks, averages
  * PyTorch Profiler (recipe steps 3-7) on a window of training iterations of
    one epoch: operator time (CPU/CUDA), memory, input shapes, FLOPs, stack
    traces, Chrome trace, and a breakdown into gate forward / teacher (LwF)
    forward / backward / optimizer step / GPU->CPU syncs.
    https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html
  * power:          --power tegrastats  Jetson (default there): power rails read
                                        from tegrastats while the script runs
                    --power nvml        discrete NVIDIA GPU (needs nvidia-ml-py)
                    --power none        timing and memory only
  * windows.csv:    wall-clock start/end (Unix and local time, ms) of every epoch,
                    every experience, every post-training test evaluation and the
                    whole run, to line up with your own tegrastats log

Run from the repository root (the script imports training_scripts/Train_Gate_LwF_Jetson.py,
which uses Config_Jetson.py, ResNet20_DynamicModel_Jetson.py and MoE_pipeline_Jetson.py at the
root; the specialists' models and *_metadata.pkl files are read from MODEL_DIR,
./re-running_experiments_specialised_models/), then:

    pip install psutil                       # + nvidia-ml-py on a discrete GPU
    python profile_resource_consumption_scripts/PROFILE_GPU_gate_lwf_training.py
    python profile_resource_consumption_scripts/PROFILE_GPU_gate_lwf_training.py --epochs 2 2 2   # quick check
    python profile_resource_consumption_scripts/PROFILE_GPU_gate_lwf_training.py --profile-exp 2  # profile exp 2

On a Jetson, fix the power mode first (sudo nvpmodel -m <mode>; optionally
sudo jetson_clocks) and keep it the same for every run; `nvpmodel -q` is
recorded in summary.json.

Results: ./profiler_out_gate_lwf_training/
    summary.json, per_epoch.csv, windows.csv, prof_*.txt, prof_4_training_trace.json,
    training_log.txt (stdout of the training code)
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
from torch.profiler import profile, ProfilerActivity, record_function, schedule

from pathlib import Path

# LwFGate(...) in your __main__ (lr / momentum / weight_decay / epochs are then set per experience)
HYPERPARAMS = dict(lr=0.08364424411668171, momentum=0.83266715255933,
                   weight_decay=5.0707887549305055e-05, lr_decay_factor=0.1,
                   temperature=2.0, alpha=1.0, train_mb_size=32, eval_mb_size=32,
                   patience=5, ft_shared_after=0)
EXPERT_WEIGHT_BETA = 0.5
# gate_experiences in your __main__ ("OptimisePerExperience", the best results)
GATE_EXPERIENCES = {
    0: dict(model_names=['Experience_0_outdoors', 'Experience_0_nature', 'Experience_0_people',
                         'Experience_0_objects_and_vehicles'],
            epochs=33, lr=0.08364424411668171, momentum=0.83266715255933, weight_decay=5.0707887549305055e-05,
            label_smoothing=0.18850190415093798, lr_schedule="cosine"),
    1: dict(model_names=['Experience_1_outdoors', 'Experience_1_nature', 'Experience_1_people',
                         'Experience_1_objects_and_vehicles'],
            epochs=30, lr=0.025378334237538804, momentum=0.9644749939006887, weight_decay=6.110432851118497e-05,
            label_smoothing=0.051516813900220206, lr_schedule="constant"),
    2: dict(model_names=['final_outdoors', 'final_nature', 'final_people', 'final_objects_and_vehicles'],
            epochs=17, lr=0.04178652279553046, momentum=0.8444505087967513, weight_decay=0.00021935698764074437,
            label_smoothing=0.14030088003822905, lr_schedule='cosine'),
}
MODEL_DIR = Path("re-running_experiments_specialised_models")

try:
    import psutil
except ImportError:
    psutil = None


def say(msg=""):
    """Print to the real console even while training stdout is redirected."""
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
    """Discrete NVIDIA GPU: GPU power/utilisation via NVML; energy from the
    GPU's cumulative energy counter when available."""
    name = "nvml"

    def __init__(self, interval=0.1):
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
                                     self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000.0, u.gpu,
                                     self.nv.nvmlDeviceGetMemoryInfo(self.h).used / 2**20))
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
                       avg_gpu_util_pct=sum(s[2] for s in ss) / len(ss),
                       max_device_mem_used_mib=max(s[3] for s in ss))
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
            out["energy_note"] = "fewer than 5 power samples in this window"
        return out


def make_power(choice, tegra_ms):
    order = {"auto": (["tegrastats", "nvml"] if is_jetson() else ["nvml"]),
             "tegrastats": ["tegrastats"], "nvml": ["nvml"], "none": []}[choice]
    for name in order:
        try:
            return TegraPower(tegra_ms) if name == "tegrastats" else NvmlPower()
        except Exception as e:
            say("Power backend '%s' unavailable: %s" % (name, e))
    return NoPower()


class ProcSampler(threading.Thread):
    """CPU % and host RAM of this process (psutil)."""

    def __init__(self, interval=0.1):
        super().__init__(daemon=True)
        self.interval, self.samples, self._halt = interval, [], threading.Event()
        self.proc = psutil.Process() if psutil else None
        if self.proc:
            self.proc.cpu_percent(None)

    def run(self):
        while self.proc and not self._halt.is_set():
            self.samples.append((time.perf_counter(), self.proc.cpu_percent(None),
                                 self.proc.memory_info().rss / 2**20))
            self._halt.wait(self.interval)

    def stop(self):
        self._halt.set()
        if self.is_alive():
            self.join()

    def window(self, p0, p1):
        ss = [s for s in list(self.samples) if p0 <= s[0] <= p1]
        if not ss:
            return {}
        return {"avg_cpu_pct": sum(s[1] for s in ss) / len(ss),     # 100 = one full core
                "max_host_rss_mib": max(s[2] for s in ss)}


class Recorder:
    """Measured windows: CUDA-synchronised start/end, power/energy and CPU/RAM
    for exactly that window, and wall-clock timestamps for tegrastats alignment."""

    def __init__(self, power, procs):
        self.power, self.procs, self.rows = power, procs, []

    def begin(self):
        torch.cuda.synchronize()
        return time.time(), time.perf_counter(), time.process_time(), self.power.energy_mj()

    def end(self, name, token):
        torch.cuda.synchronize()
        w0, p0, c0, e0 = token
        w1, p1, c1 = time.time(), time.perf_counter(), time.process_time()
        st = self.power.window(p0, p1, e0)
        st.update(self.procs.window(p0, p1))
        st.update(seconds=p1 - p0, cpu_seconds_process=c1 - c0)
        self.rows.append({"window": name,
                          "start_unix": round(w0, 3), "end_unix": round(w1, 3),
                          "start_local": local_iso(w0), "end_local": local_iso(w1),
                          "seconds": round(p1 - p0, 4),
                          "avg_power_w": st.get("avg_power_w"), "energy_j": st.get("energy_j")})
        return st


# --------------------------------------------------------------------------- profiler helpers
def cpu_side_rows(ka):
    """Newer PyTorch lists each record_function range twice: the CPU-side range
    (whose 'CUDA total' is the GPU time of the kernels it launched) and a GPU-side
    annotation spanning first to last kernel, gaps included. Keep the CPU-side row."""
    out = {}
    for e in ka:
        if e.key not in out or e.cpu_time_total > out[e.key].cpu_time_total:
            out[e.key] = e
    return out


def dev_time(e, self_only=False):
    names = (("self_device_time_total", "self_cuda_time_total") if self_only
             else ("device_time_total", "cuda_time_total"))
    for n in names:
        if hasattr(e, n):
            return getattr(e, n)
    return 0.0


def label_module(module, name):
    """Puts a module's forward pass inside a named record_function range."""
    stack = []

    def pre(m, inp):
        rf = record_function(name)
        rf.__enter__()
        stack.append(rf)

    def post(m, inp, out):
        stack.pop().__exit__(None, None, None)

    return [module.register_forward_pre_hook(pre), module.register_forward_hook(post)]


# --------------------------------------------------------------------------- plugin
def make_plugin(SupervisedPlugin, args, rec, out):

    class ResourcePlugin(SupervisedPlugin):
        def __init__(self):
            super().__init__()
            self.epoch_rows, self.exp_rows = [], []
            self.prof, self.hooks, self.profiled = None, [], False

        # ---- experience ----
        def before_training_exp(self, strategy, **kw):
            self.epoch = 0
            self.exp_train_s = 0.0
            self.exp_peak = self.exp_reserved = 0.0
            self.exp_images = 0
            self.exp_token = rec.begin()

        def after_training_exp(self, strategy, **kw):
            # LwFGate.train() computes the expert weights and creates optimizer, criterion
            # and scheduler before train_experience(), and calls evaluate_all_experiences()
            # before this hook, so this window = setup + training + periodic eval + final
            # evaluation (on the validation stream; the post-training test evaluation of your
            # __main__ is measured separately)
            exp = strategy.experience.current_experience
            st = rec.end("experience_%d" % exp, self.exp_token)
            row = {"experience": exp, "epochs": self.epoch, "images_trained": self.exp_images,
                   "train_only_s": self.exp_train_s,
                   "eval_and_other_s": st["seconds"] - self.exp_train_s,
                   "peak_gpu_allocated_mib": self.exp_peak,
                   "peak_gpu_reserved_mib": self.exp_reserved,
                   "gate_outputs": int(strategy.model.num_classes),
                   "gate_params": sum(p.numel() for p in strategy.model.parameters()),
                   "lr": strategy.lr, "momentum": strategy.momentum,
                   "weight_decay": strategy.weight_decay,
                   "label_smoothing": strategy.label_smoothing, "lr_schedule": strategy.lr_schedule,
                   "temperature": strategy.temperature, "alpha": float(strategy.alpha),
                   "expert_weights": (strategy.criterion.weight.tolist()
                                      if getattr(strategy.criterion, "weight", None) is not None else None),
                   "lwf_teacher_used": exp > 0}
            if "energy_j" in st and self.exp_images:
                row["energy_mj_per_trained_image"] = st["energy_j"] * 1000 / self.exp_images
            row.update({"total_" + k: v for k, v in st.items()})
            self.exp_rows.append(row)
            say("[exp %d] %d epochs | total %.1f s (train %.1f s) | energy %s | peak GPU %.0f MiB"
                % (exp, self.epoch, st["seconds"], self.exp_train_s,
                   ("%.1f J" % st["energy_j"]) if "energy_j" in st else "n/a", self.exp_peak))

        # ---- epoch ----
        def before_training_epoch(self, strategy, **kw):
            exp = strategy.experience.current_experience
            self.profiling = (not args.no_profile and not self.profiled
                              and exp == args.profile_exp and self.epoch == args.profile_epoch)
            if self.profiling:
                self.hooks = label_module(strategy.model, "gate_forward")
                if strategy.teacher is not None:
                    self.hooks += label_module(strategy.teacher, "teacher_gate_forward_lwf")
                try:
                    n_batches = len(strategy.dataloader)
                except TypeError:
                    n_batches = args.profile_steps + 3
                wait = 1 if n_batches >= args.profile_steps + 3 else 0
                warmup = 2 if n_batches >= 3 else (1 if n_batches >= 2 else 0)
                self.active_steps = max(1, min(args.profile_steps, n_batches - wait - warmup))
                say("Profiling exp %d, epoch %d: %d iterations in epoch, wait %d, warm-up %d, "
                    "active %d" % (exp, self.epoch, n_batches, wait, warmup, self.active_steps))
                self.prof = profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                    schedule=schedule(wait=wait, warmup=warmup, active=self.active_steps, repeat=1),
                    on_trace_ready=self._report,
                    record_shapes=True, profile_memory=True, with_flops=True,
                    with_stack=True,
                    experimental_config=torch._C._profiler._ExperimentalConfig(verbose=True))
                self.prof.start()
            torch.cuda.reset_peak_memory_stats()
            self.n_img = self.n_it = 0
            self.ep_token = rec.begin()

        def after_training_iteration(self, strategy, **kw):
            self.n_img += strategy.mb_x.size(0)
            self.n_it += 1
            if self.prof is not None:
                self.prof.step()

        def after_training_epoch(self, strategy, **kw):
            # runs before PeriodicEval (plugin inserted first) -> excludes periodic eval
            exp = strategy.experience.current_experience
            st = rec.end("exp%d_epoch%d" % (exp, self.epoch), self.ep_token)
            if self.prof is not None:
                self.prof.stop()
                self.prof = None
                for h in self.hooks:
                    h.remove()
                self.hooks = []
                if not self.profiled:
                    say("WARNING: profiler window did not complete (%d iterations in epoch) - "
                        "try another --profile-exp / --profile-epoch" % self.n_it)
            peak = torch.cuda.max_memory_allocated() / 2**20
            reserved = torch.cuda.max_memory_reserved() / 2**20
            self.exp_peak, self.exp_reserved = max(self.exp_peak, peak), max(self.exp_reserved, reserved)
            self.exp_train_s += st["seconds"]
            self.exp_images += self.n_img
            row = {"experience": exp, "epoch": self.epoch,
                   "profiled": self.profiling, "iterations": self.n_it, "images": self.n_img,
                   "images_per_s": self.n_img / max(st["seconds"], 1e-9),
                   "ms_per_iteration": st["seconds"] * 1000 / max(self.n_it, 1),
                   "cpu_ms_per_image": st["cpu_seconds_process"] * 1000 / max(self.n_img, 1),
                   "peak_gpu_allocated_mib": peak, "peak_gpu_reserved_mib": reserved}
            if "energy_j" in st:
                row["energy_mj_per_image"] = st["energy_j"] * 1000 / max(self.n_img, 1)
            row.update({k: v for k, v in st.items() if k != "rails_avg_w"})
            self.epoch_rows.append(row)
            self.epoch += 1

        # ---- profiler report (recipe steps 3-7) ----
        def _report(self, p):
            self.profiled = True
            steps = self.active_steps
            ka = p.key_averages()

            def w(name, text):
                with open(os.path.join(out, name), "w", encoding="utf-8") as f:
                    f.write(text)

            w("prof_1_time_by_cuda.txt", ka.table(sort_by="cuda_time_total", row_limit=30))
            w("prof_1b_time_by_cpu.txt", ka.table(sort_by="cpu_time_total", row_limit=30))
            w("prof_1c_time_by_input_shape.txt",
              p.key_averages(group_by_input_shape=True).table(sort_by="cuda_time_total", row_limit=25))
            w("prof_2_memory.txt", ka.table(sort_by="self_cuda_memory_usage", row_limit=20)
              + "\n\n" + ka.table(sort_by="cuda_memory_usage", row_limit=20))
            try:
                w("prof_3_stacks.txt",
                  p.key_averages(group_by_stack_n=5).table(sort_by="self_cuda_time_total", row_limit=15))
            except Exception as e:
                w("prof_3_stacks.txt", "stack grouping failed: %s" % e)
            p.export_chrome_trace(os.path.join(out, "prof_4_training_trace.json"))

            by = cpu_side_rows(ka)
            lines = ["Per training iteration (avg over %d profiled iterations, exp %d, epoch %d; "
                     "profiler overhead included in CPU times)\n"
                     % (steps, args.profile_exp, args.profile_epoch),
                     "%-38s %9s %9s %7s" % ("component", "CPU ms", "CUDA ms", "calls")]
            for key in ["gate_forward", "teacher_gate_forward_lwf",
                        "Optimizer.zero_grad#SGD.zero_grad", "Optimizer.step#SGD.step"]:
                if key in by:
                    e = by[key]
                    lines.append("%-38s %9.3f %9.3f %7.1f" % (key, e.cpu_time_total / 1000 / steps,
                                                             dev_time(e) / 1000 / steps, e.count / steps))
            bw = [e for e in ka if e.key.startswith("autograd::engine::evaluate_function")]
            lines.append("%-38s %9.3f %9.3f" % ("backward (autograd engine, self)",
                                                sum(e.self_cpu_time_total for e in bw) / 1000 / steps,
                                                sum(dev_time(e, True) for e in bw) / 1000 / steps))
            for key in ["aten::_local_scalar_dense", "aten::item"]:
                if key in by:   # each call = a GPU->CPU sync (.item(), `if tensor.any():` in map_targets, ...)
                    e = by[key]
                    lines.append("%-38s %9.3f %9s %7.1f" % (key + " (GPU->CPU syncs)",
                                                            e.cpu_time_total / 1000 / steps, "",
                                                            e.count / steps))
            flops = sum(getattr(e, "flops", 0) or 0 for e in ka)
            lines.append("\nForward FLOPs counted (conv/matmul, gate + teacher): %.4f GFLOP per "
                         "iteration (backward is not counted; training ~= 3x gate forward + "
                         "teacher forward)" % (flops / steps / 1e9))
            w("prof_0_per_component.txt", "\n".join(lines))
            say("\n".join(lines))

    return ResourcePlugin()


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, nargs=3, metavar=("EXP0", "EXP1", "EXP2"),
                    default=[GATE_EXPERIENCES[k]["epochs"] for k in (0, 1, 2)],
                    help="train_epochs per experience (yours: 33 30 17; no early stopping)")
    ap.add_argument("--no-test-eval", action="store_true",
                    help="skip evaluate_all_experiences_post_training after each experience")
    ap.add_argument("--max-exp", type=int, default=3, help="train experiences 0..max-exp-1 (yours: 3)")
    ap.add_argument("--profile-exp", type=int, default=1, help="experience to profile (1 = has LwF teacher)")
    ap.add_argument("--profile-epoch", type=int, default=1, help="epoch to profile (1 = after warm-up)")
    ap.add_argument("--profile-steps", type=int, default=10,
                    help="max active iterations; capped to the epoch length")
    ap.add_argument("--no-profile", action="store_true")
    ap.add_argument("--power", choices=["auto", "tegrastats", "nvml", "none"], default="auto")
    ap.add_argument("--tegrastats-interval", type=int, default=100, help="ms")
    ap.add_argument("--out", default="profiler_out_gate_lwf_training")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("CUDA is not available - run this on the machine with the NVIDIA GPU.")
    os.makedirs(args.out, exist_ok=True)

    env = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "cuda": torch.version.cuda, "python": platform.python_version(),
           "platform": platform.platform(), "jetson": is_jetson(), "dtype": "float32",
           "started_local": local_iso(time.time())}
    if is_jetson():
        try:
            env["nvpmodel"] = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True,
                                             timeout=10).stdout.strip()
        except Exception as e:
            env["nvpmodel"] = "unavailable: %s" % e

    power = make_power(args.power, args.tegrastats_interval)
    env["power_backend"] = power.name
    say("Device: %s | torch %s | CUDA %s | power: %s | psutil: %s%s"
        % (env["device"], env["torch"], env["cuda"], power.name, "yes" if psutil else "no",
           (" | " + env.get("nvpmodel", "")) if is_jetson() else ""))
    say("Training output -> %s" % os.path.join(args.out, "training_log.txt"))

    procs = ProcSampler()
    rec = Recorder(power, procs)

    log = open(os.path.join(args.out, "training_log.txt"), "w", encoding="utf-8", errors="replace")
    with contextlib.redirect_stdout(log):
        from training_scripts import Train_Gate_LwF_Jetson as tr  # builds the combined datasets, streams and the gate
        from avalanche.training.plugins import SupervisedPlugin
        from avalanche.training.plugins.evaluation import EvaluationPlugin
        from avalanche.evaluation.metrics import loss_metrics
        from avalanche.logging import InteractiveLogger

        # These globals are defined only under `if __name__ == "__main__"` in your
        # file, so they must be set on the module (same values as yours). They are
        # the only __main__-only globals LwFGate reads: early stopping and freezing
        # are not in its training loop, and difference_ce_dist() is not called.
        tr.MATCH_AUTHOR_DISTILL = True
        tr.MATCH_AUTHOR_LOSS = True
        tr.VERBOSE = False
        tr.EXPERT_WEIGHT_BETA = EXPERT_WEIGHT_BETA

        trainer = tr.LwFGate(
            model=tr.gate, device="cuda:0", train_epochs=10,
            evaluator=EvaluationPlugin(loss_metrics(experience=True, stream=True),
                                       loggers=InteractiveLogger(), collect_all=True),
            eval_every=1, **HYPERPARAMS)
        n_params = sum(p.numel() for p in trainer.model.parameters())
        param_mib = sum(p.numel() * p.element_size() for p in trainer.model.parameters()) / 2**20

        plugin = make_plugin(SupervisedPlugin, args, rec, args.out)
        trainer.plugins.insert(0, plugin)   # first: epoch timing excludes PeriodicEval; Clock stays last

        stream = tr.lwf_gate_train_stream_class_il
        val_stream = tr.lwf_gate_val_stream_class_il
        test_stream = tr.lwf_gate_test_stream_class_il
        seen, seen_val, seen_test = [], [], []
        test_evals = []

        power.start()
        procs.start()
        try:
            token = rec.begin()
            for experience in stream:
                i = experience.current_experience
                if i >= args.max_exp:
                    break
                # as in your __main__: routing ground truth from this experience's specialists,
                # then this experience's gate hyperparameters
                hp = GATE_EXPERIENCES[i]
                mappings = tr.mappings_metadata(hp["model_names"], MODEL_DIR, device="cuda:0")
                lookup = tr.build_cifar_to_expert_lookup(mappings, expert_order=hp["model_names"])
                trainer.cifar_to_expert_lookup = lookup.to(trainer.device)
                trainer.train_epochs = args.epochs[i]
                trainer.lr = hp["lr"]
                trainer.momentum = hp["momentum"]
                trainer.weight_decay = hp["weight_decay"]
                trainer.label_smoothing = hp["label_smoothing"]
                trainer.lr_schedule = hp["lr_schedule"]
                say("--- training experience %d (%d images, %d classes, %d epochs, lr %.4g, %s) ---"
                    % (i, len(experience.dataset), len(experience.classes_in_this_experience),
                       trainer.train_epochs, trainer.lr, trainer.lr_schedule))
                seen.append(experience)
                seen_val.append(val_stream[i])
                seen_test.append(test_stream[i])
                trainer.train(experience, [seen, seen_val])
                if not args.no_test_eval:
                    # as in your __main__: routing accuracy on every test experience seen so far
                    tok = rec.begin()
                    trainer.evaluate_all_experiences_post_training([seen_test])
                    st = rec.end("test_eval_after_exp%d" % i, tok)
                    test_evals.append({"after_experience": i, "test_experiences": len(seen_test),
                                       "images": sum(len(e.dataset) for e in seen_test),
                                       "seconds": st["seconds"], "energy_j": st.get("energy_j")})
            total = rec.end("whole_training_run", token)
        finally:
            procs.stop()
            power.stop()
    log.close()

    # ---- write results ----
    rows = plugin.epoch_rows
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(args.out, "per_epoch.csv"), "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows(rows)
    with open(os.path.join(args.out, "windows.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rec.rows[0]))
        wr.writeheader()
        wr.writerows(rec.rows)

    clean = [r for r in rows if not r["profiled"]]
    n_img = sum(r["images"] for r in rows)

    def mean(key):
        return sum(r[key] for r in clean) / len(clean) if clean else None

    env["finished_local"] = local_iso(time.time())
    summary = {
        "environment": env,
        "hyperparameters": {"constructor": HYPERPARAMS, "expert_weight_beta": EXPERT_WEIGHT_BETA,
                            "per_experience": {k: dict(v, epochs=args.epochs[k])
                                               for k, v in GATE_EXPERIENCES.items()},
                            "early_stopping": None, "freezing": None, "difference_ce_dist": False},
        "batch_size": HYPERPARAMS["train_mb_size"],
        "gate_params": n_params, "gate_param_memory_mib": param_mib,
        "epochs_per_experience": [r["epochs"] for r in plugin.exp_rows],
        "experiences": len(plugin.exp_rows),
        "images_trained": n_img,
        "total_wall_s": total["seconds"],
        "total_train_only_s": sum(r["seconds"] for r in rows),
        "total_cpu_seconds_process": total["cpu_seconds_process"],
        "total_energy_j": total.get("energy_j"),
        "total_energy_kwh": total["energy_j"] / 3.6e6 if "energy_j" in total else None,
        "energy_basis": total.get("energy_basis"),
        "run_stats": total,
        "peak_gpu_allocated_mib": max((r["peak_gpu_allocated_mib"] for r in rows), default=None),
        "peak_gpu_reserved_mib": max((r["peak_gpu_reserved_mib"] for r in rows), default=None),
        "mean_images_per_s_unprofiled_epochs": mean("images_per_s"),
        "mean_ms_per_iteration_unprofiled_epochs": mean("ms_per_iteration"),
        "mean_cpu_ms_per_image_unprofiled_epochs": mean("cpu_ms_per_image"),
        "per_experience": plugin.exp_rows,
        "post_training_test_evaluations": test_evals,
        "windows": rec.rows,
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    say("\n=== Per experience ===")
    say("%3s %7s %9s %13s %10s %9s %6s %5s %10s" % ("exp", "epochs", "train s", "eval+other s",
                                                   "energy J", "peak MiB", "avg W", "GPU%", "lr"))
    for r in plugin.exp_rows:
        say("%3d %7d %9.1f %13.1f %10s %9.1f %6s %5s %10.4g"
            % (r["experience"], r["epochs"], r["train_only_s"], r["eval_and_other_s"],
               ("%.1f" % r["total_energy_j"]) if "total_energy_j" in r else "n/a",
               r["peak_gpu_allocated_mib"],
               ("%.1f" % r["total_avg_power_w"]) if "total_avg_power_w" in r else "n/a",
               ("%.0f" % r["total_avg_gpu_util_pct"]) if "total_avg_gpu_util_pct" in r else "n/a",
               r["lr"]))
    for t in test_evals:
        say("test evaluation after exp %d: %d images in %.2f s, energy %s"
            % (t["after_experience"], t["images"], t["seconds"],
               ("%.2f J" % t["energy_j"]) if t["energy_j"] is not None else "n/a"))
    say("\nWhole run: %.1f s wall, energy %s, peak GPU %.1f MiB allocated / %.1f MiB reserved"
        % (total["seconds"],
           ("%.1f J (%.6f kWh)" % (total["energy_j"], total["energy_j"] / 3.6e6))
           if "energy_j" in total else "n/a",
           summary["peak_gpu_allocated_mib"] or 0.0, summary["peak_gpu_reserved_mib"] or 0.0))
    say("Results in ./%s/ (summary.json, per_epoch.csv, windows.csv, prof_*.txt, "
        "prof_4_training_trace.json)" % args.out)


if __name__ == "__main__":
    main()

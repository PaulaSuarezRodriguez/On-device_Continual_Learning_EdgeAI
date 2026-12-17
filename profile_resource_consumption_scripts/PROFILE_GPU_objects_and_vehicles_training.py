"""
Training resource consumption of the "objects_and_vehicles" LwF specialist
(training_scripts/Train_ResNet20_Objects_and_Vehicles_LwF.py) on an NVIDIA GPU.

It runs YOUR LwFTrainer with the hyperparameters of the best run (#279) of the
objects_and_vehicles hyperparameter search, the same as the __main__ block of
Train_ResNet20_Objects_and_Vehicles_LwF.py: batch 64, up to 16 epochs, patience 5
early stopping (acc_limit 85, acc_threshold 1.658, loss_threshold 0.00589),
momentum 0.986, weight_decay 1.27e-4, temperature 3.50, ft_shared_after 56,
freezing FREEZING_SHARED_LAYERS_AND_OLD_ROWS_AFTER_EPOCH_SURPASSES_ft_shared_after,
difference_ce_dist off, VERBOSE off:
    exp 0: lr 0.01384,  alpha 0.5 (no teacher yet)
    exp 1: lr 0.009054, alpha 0.9194
    exp 2: lr 0.001655, alpha 1.4315
and measures it through an Avalanche plugin, so the training code itself is
untouched. The freezing strategy is set inside the training file (its
apply_freezing call), so this script must import the UPDATED
training_scripts/Train_ResNet20_Objects_and_Vehicles_LwF.py; it warns if it finds the old call. Early stopping is kept, so the number of epochs per experience is
whatever your criteria decide; it is recorded. It does NOT save or overwrite
any model/metadata files.

Measured:
  * per epoch:      train time (excl. periodic eval), images/s, s/iteration,
                    peak GPU memory (allocated + reserved), GPU power, energy,
                    GPU utilisation, CPU %, host RAM
  * per experience: total time incl. evaluation, train-only vs eval/other time,
                    energy, peak memory, parameter count after classifier expansion
  * whole run:      wall time, total energy (J and kWh), peaks, averages
  * PyTorch Profiler (recipe steps 3-7) on a window of training iterations of
    one epoch: operator time (CPU/CUDA), memory, input shapes, FLOPs, stack
    traces, Chrome trace, and a breakdown into student forward / teacher (LwF)
    forward / backward / optimizer step / GPU->CPU syncs.
    https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html

Run from the repository root (the script imports training_scripts/Train_ResNet20_Objects_and_Vehicles_LwF.py,
which uses Config_Jetson.py, Load_cifar100_Jetson.py, ResNet20_DynamicModel_Jetson.py ... at the root):

    pip install nvidia-ml-py psutil          # power/energy, CPU and RAM
    python profile_resource_consumption_scripts/PROFILE_GPU_objects_and_vehicles_training.py                  # your settings
    python profile_resource_consumption_scripts/PROFILE_GPU_objects_and_vehicles_training.py --epochs 2       # quick check
    python profile_resource_consumption_scripts/PROFILE_GPU_objects_and_vehicles_training.py --profile-exp 2  # profile exp 2 instead

Results: ./profiler_out_objects_and_vehicles_training/  (training stdout goes to
training_log.txt there; open trace .json in chrome://tracing or ui.perfetto.dev)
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
import json
import os
import sys
import threading
import time

import torch
from torch.profiler import profile, ProfilerActivity, record_function, schedule

try:
    import pynvml
    pynvml.nvmlInit()
    NVML = pynvml.nvmlDeviceGetHandleByIndex(0)   # trainer uses cuda:0
except Exception:
    NVML = None
try:
    import psutil
except ImportError:
    psutil = None


def say(msg=""):
    """Print to the real console even while training stdout is redirected."""
    print(msg, file=sys.__stdout__, flush=True)


# --------------------------------------------------------------------------- sampling
def energy_mj():
    if NVML is None:
        return None
    try:
        return pynvml.nvmlDeviceGetTotalEnergyConsumption(NVML)   # mJ, Volta and newer
    except Exception:
        return None


class Sampler(threading.Thread):
    """Background sampling of GPU power/utilisation/memory (NVML) and CPU/RAM (psutil)."""

    def __init__(self, interval=0.1):
        super().__init__(daemon=True)
        self.interval, self.samples, self._halt = interval, [], threading.Event()
        self.proc = psutil.Process() if psutil else None
        if self.proc:
            self.proc.cpu_percent(None)

    def run(self):
        while not self._halt.is_set():
            s = {"t": time.perf_counter()}
            if NVML:
                try:
                    s["w"] = pynvml.nvmlDeviceGetPowerUsage(NVML) / 1000.0
                    u = pynvml.nvmlDeviceGetUtilizationRates(NVML)
                    s["gpu_util"], s["mem_util"] = u.gpu, u.memory
                    s["gpu_mem_used"] = pynvml.nvmlDeviceGetMemoryInfo(NVML).used / 2**20
                except Exception:
                    pass
            if self.proc:
                s["cpu"] = self.proc.cpu_percent(None)
                s["rss"] = self.proc.memory_info().rss / 2**20
            self.samples.append(s)
            self._halt.wait(self.interval)

    def stop(self):
        self._halt.set()
        self.join()

    def window(self, t0, t1):
        ss = [s for s in list(self.samples) if t0 <= s["t"] <= t1]
        out = {}

        def agg(key, name, fn):
            v = [s[key] for s in ss if key in s]
            if v:
                out[name] = round(fn(v), 2)

        mean = lambda v: sum(v) / len(v)
        agg("w", "avg_power_w", mean)
        agg("w", "max_power_w", max)
        agg("gpu_util", "avg_gpu_util_pct", mean)
        agg("mem_util", "avg_gpu_mem_bw_util_pct", mean)
        agg("gpu_mem_used", "max_device_mem_used_mib", max)   # whole GPU, incl. CUDA context
        agg("cpu", "avg_cpu_pct", mean)                       # 100 = one full core
        agg("rss", "max_host_rss_mib", max)
        return out


def start_window():
    torch.cuda.synchronize()
    return time.perf_counter(), energy_mj()


def end_window(sampler, t0, e0):
    torch.cuda.synchronize()
    t1, e1 = time.perf_counter(), energy_mj()
    st = sampler.window(t0, t1)
    st["seconds"] = round(t1 - t0, 4)
    if e0 is not None and e1 is not None:
        st["energy_j"] = round((e1 - e0) / 1000.0, 2)
    elif "avg_power_w" in st:
        st["energy_j"] = round(st["avg_power_w"] * (t1 - t0), 2)   # estimate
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
def make_plugin(SupervisedPlugin, args, sampler, out):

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
            self.exp_t0, self.exp_e0 = start_window()

        def after_training_exp(self, strategy, **kw):
            # their train() calls evaluate_all_experiences() before this hook,
            # so this window = training + periodic eval + final evaluation
            st = end_window(sampler, self.exp_t0, self.exp_e0)
            exp = strategy.experience.current_experience
            row = {"experience": exp, "epochs": self.epoch,
                   "train_only_s": round(self.exp_train_s, 3),
                   "eval_and_other_s": round(st["seconds"] - self.exp_train_s, 3),
                   "peak_gpu_allocated_mib": round(self.exp_peak, 1),
                   "peak_gpu_reserved_mib": round(self.exp_reserved, 1),
                   "num_classes_after": int(strategy.model.num_classes),
                   "params_after": sum(p.numel() for p in strategy.model.parameters()),
                   "lr": strategy.lr, "weight_decay": strategy.weight_decay,
                   "alpha": strategy.alpha,
                   "lwf_teacher_used": exp > 0}
            row.update({f"total_{k}": v for k, v in st.items()})
            self.exp_rows.append(row)
            say(f"[exp {exp}] total {st['seconds']:.1f}s "
                f"(train {self.exp_train_s:.1f}s) | energy {st.get('energy_j', 'n/a')} J | "
                f"peak GPU {self.exp_peak:.0f} MiB")

        # ---- epoch ----
        def before_training_epoch(self, strategy, **kw):
            exp = strategy.experience.current_experience
            self.profiling = (not args.no_profile and not self.profiled
                              and exp == args.profile_exp and self.epoch == args.profile_epoch)
            if self.profiling:
                self.hooks = label_module(strategy.model, "student_forward")
                if strategy.teacher is not None:
                    self.hooks += label_module(strategy.teacher, "teacher_forward_lwf")
                # Batch size 128 on 1-2 class experiences -> only a handful of
                # iterations per epoch, so fit the window to the epoch length.
                try:
                    n_batches = len(strategy.dataloader)
                except TypeError:
                    n_batches = args.profile_steps + 1
                warmup = 1 if n_batches >= 2 else 0
                self.active_steps = max(1, min(args.profile_steps, n_batches - warmup))
                say(f"Profiling exp {exp}, epoch {self.epoch}: {n_batches} iterations in epoch, "
                    f"warm-up {warmup}, active {self.active_steps}")
                self.prof = profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                    schedule=schedule(wait=0, warmup=warmup, active=self.active_steps, repeat=1),
                    on_trace_ready=self._report,
                    record_shapes=True, profile_memory=True, with_flops=True,
                    with_stack=True,
                    experimental_config=torch._C._profiler._ExperimentalConfig(verbose=True))
                self.prof.start()
            torch.cuda.reset_peak_memory_stats()
            self.n_img = self.n_it = 0
            self.ep_t0, self.ep_e0 = start_window()

        def after_training_iteration(self, strategy, **kw):
            self.n_img += strategy.mb_x.size(0)
            self.n_it += 1
            if self.prof is not None:
                self.prof.step()

        def after_training_epoch(self, strategy, **kw):
            # runs before PeriodicEval (plugin inserted first) -> excludes periodic eval
            st = end_window(sampler, self.ep_t0, self.ep_e0)
            if self.prof is not None:
                self.prof.stop()
                self.prof = None
                for h in self.hooks:
                    h.remove()
                self.hooks = []
                if not self.profiled:
                    say(f"WARNING: profiler window did not complete ({self.n_it} iterations "
                        f"in epoch) - try another --profile-exp / --profile-epoch")
            peak = torch.cuda.max_memory_allocated() / 2**20
            reserved = torch.cuda.max_memory_reserved() / 2**20
            self.exp_peak, self.exp_reserved = max(self.exp_peak, peak), max(self.exp_reserved, reserved)
            self.exp_train_s += st["seconds"]
            row = {"experience": strategy.experience.current_experience, "epoch": self.epoch,
                   "profiled": self.profiling, "iterations": self.n_it, "images": self.n_img,
                   "images_per_s": round(self.n_img / st["seconds"], 1),
                   "ms_per_iteration": round(st["seconds"] * 1000 / max(self.n_it, 1), 2),
                   "peak_gpu_allocated_mib": round(peak, 1),
                   "peak_gpu_reserved_mib": round(reserved, 1)}
            row.update(st)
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
            w("prof_3_stacks.txt",
              p.key_averages(group_by_stack_n=5).table(sort_by="self_cuda_time_total", row_limit=15))
            p.export_chrome_trace(os.path.join(out, "prof_4_training_trace.json"))

            by = cpu_side_rows(ka)
            lines = [f"Per training iteration (avg over {steps} profiled iterations, "
                     f"exp {args.profile_exp}, epoch {args.profile_epoch}; profiler overhead included)\n",
                     f"{'component':38s} {'CPU ms':>9s} {'CUDA ms':>9s} {'calls':>7s}"]
            for key in ["student_forward", "teacher_forward_lwf",
                        "Optimizer.zero_grad#SGD.zero_grad", "Optimizer.step#SGD.step"]:
                if key in by:
                    e = by[key]
                    lines.append(f"{key:38s} {e.cpu_time_total/1000/steps:9.3f} "
                                 f"{dev_time(e)/1000/steps:9.3f} {e.count/steps:7.1f}")
            bw = [e for e in ka if e.key.startswith("autograd::engine::evaluate_function")]
            lines.append(f"{'backward (autograd engine, self)':38s} "
                         f"{sum(e.self_cpu_time_total for e in bw)/1000/steps:9.3f} "
                         f"{sum(dev_time(e, True) for e in bw)/1000/steps:9.3f}")
            for key in ["aten::_local_scalar_dense", "aten::item"]:
                if key in by:   # each call = a GPU->CPU sync (.item(), map_targets, prints)
                    e = by[key]
                    lines.append(f"{key + ' (GPU->CPU syncs)':38s} "
                                 f"{e.cpu_time_total/1000/steps:9.3f} {'':9s} {e.count/steps:7.1f}")
            flops = sum(getattr(e, "flops", 0) or 0 for e in ka)
            lines.append(f"\nForward FLOPs counted (conv/matmul, student + teacher): "
                         f"{flops/steps/1e9:.4f} GFLOP per iteration "
                         f"(backward is not counted; training ~= 3x student forward + teacher forward)")
            w("prof_0_per_component.txt", "\n".join(lines))
            say("\n".join(lines))

    return ResourcePlugin()


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=16,
                    help="max train_epochs per experience (best run: 16; early stopping may end sooner)")
    ap.add_argument("--max-exp", type=int, default=3, help="train experiences 0..max-exp-1 (yours: 3)")
    ap.add_argument("--profile-exp", type=int, default=1, help="experience to profile (1 = has LwF teacher)")
    ap.add_argument("--profile-epoch", type=int, default=1, help="epoch to profile (1 = after warm-up)")
    ap.add_argument("--profile-steps", type=int, default=10,
                    help="max active iterations; capped to the epoch length")
    ap.add_argument("--no-profile", action="store_true")
    ap.add_argument("--sample-interval", type=float, default=0.1)
    ap.add_argument("--out", default="profiler_out_objects_and_vehicles_training")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("CUDA is not available - run this on the machine with the NVIDIA GPU.")
    os.makedirs(args.out, exist_ok=True)
    say(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | "
        f"NVML: {'yes' if NVML else 'no (pip install nvidia-ml-py)'} | "
        f"psutil: {'yes' if psutil else 'no'}")
    say(f"Training output -> {os.path.join(args.out, 'training_log.txt')}")

    log = open(os.path.join(args.out, "training_log.txt"), "w", encoding="utf-8", errors="replace")
    with contextlib.redirect_stdout(log):
        from training_scripts import Train_ResNet20_Objects_and_Vehicles_LwF as tr
        from avalanche.training.plugins import SupervisedPlugin
        from avalanche.training.plugins.evaluation import EvaluationPlugin
        from avalanche.logging import InteractiveLogger

        # These globals are defined only under `if __name__ == "__main__"` in your
        # file, so they must be set on the module. Values of the best run (#279).
        tr.MATCH_AUTHOR_DISTILL = True
        tr.MATCH_AUTHOR_LOSS = True
        tr.acc_limit = 85
        tr.acc_threshold = 1.6581144895411248
        tr.loss_threshold = 0.005889934047757189
        tr.VERBOSE = False
        # Freezing (FREEZING_SHARED_LAYERS_AND_OLD_ROWS_AFTER_EPOCH_SURPASSES_ft_shared_after) and
        # difference_ce_dist (off) are no longer switched by module flags: they are fixed in the training
        # file's train_experience (apply_freezing call; difference_ce_dist() is not called).
        import inspect
        if "ft_shared_after_classifier=self.ft_shared_after" not in inspect.getsource(tr.LwFTrainer.train_experience):
            say("WARNING: training_scripts/Train_ResNet20_Objects_and_Vehicles_LwF.py still has the OLD apply_freezing call "
                "(independent old rows). Put the updated training file in training_scripts/, or the "
                "measured training is not the best run's.")

        trainer = tr.LwFTrainer(model=tr.objects_and_vehicles_specialised_model, device="cuda:0", lr=0.01383650377854867,
                                 # 0.001,
                                 momentum=0.9860165909159498,  # 0.9,
                                 weight_decay=0.00012663086841405808,  # 1e-3,
                                 lr_decay_factor=0.1,
                                 temperature=3.4997735733237003,  # 2.0,
                                 alpha=0.5,
                                 train_mb_size=64,
                                 train_epochs=args.epochs, #16,  # 40,
                                 eval_mb_size=64,
                                 patience=5,  # 6,
                                 ft_shared_after=56,  # 20,
                                 evaluator=EvaluationPlugin(
                                     # loss_metrics(experience=True, stream=True),
                                     loggers=InteractiveLogger(), collect_all=True),
                                 eval_every=1, )

        sampler = Sampler(args.sample_interval)
        plugin = make_plugin(SupervisedPlugin, args, sampler, args.out)
        trainer.plugins.insert(0, plugin)   # first: epoch timing excludes PeriodicEval; Clock stays last

        stream = tr.objects_and_vehicles_specialised_models_train_stream_class_il
        val_stream = tr.objects_and_vehicles_specialised_models_val_stream_class_il
        seen, seen_val = [], []

        sampler.start()
        t0, e0 = start_window()
        for experience in stream:
            i = experience.current_experience
            tr.i = i            # expand_classifier() prints the global `i`
            if i >= args.max_exp:
                break
            # per-experience schedule of the best run (#279), as in your __main__ block
            if i == 1:
                trainer.lr = 0.009054459912458193
                trainer.alpha = 0.9194492952742909
            if i == 2:
                trainer.alpha = 1.4314889698052111
                trainer.lr = 0.001655237156385195
            say(f"--- training experience {i} ({len(experience.dataset)} images, up to "
                f"{trainer.train_epochs} epochs, lr {trainer.lr}, alpha {trainer.alpha}) ---")
            seen.append(experience)
            seen_val.append(val_stream[i])
            trainer.train(experience, [seen, seen_val])
        total = end_window(sampler, t0, e0)
        sampler.stop()
    log.close()

    # ---- write results ----
    rows = plugin.epoch_rows
    if rows:
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k)
                      if k in rows[0] else 99)
        with open(os.path.join(args.out, "per_epoch.csv"), "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows(rows)

    clean = [r for r in rows if not r["profiled"]]
    summary = {
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "max_epochs_per_experience": args.epochs,
        "batch_size": 64,
        "hyperparameters": {
            "source": "objects_and_vehicles HPO best run #279",
            "lr_exp0": 0.01383650377854867, "lr_exp1": 0.009054459912458193, "lr_exp2": 0.001655237156385195,
            "alpha_exp0": 0.5, "alpha_exp1": 0.9194492952742909, "alpha_exp2": 1.4314889698052111,
            "momentum": 0.9860165909159498, "weight_decay": 0.00012663086841405808,
            "temperature": 3.4997735733237003, "train_mb_size": 64, "train_epochs": args.epochs,
            "patience": 5, "ft_shared_after": 56, "acc_limit": 85,
            "acc_threshold": 1.6581144895411248, "loss_threshold": 0.005889934047757189,
            "freezing_strategy": "FREEZING_SHARED_LAYERS_AND_OLD_ROWS_AFTER_EPOCH_SURPASSES_ft_shared_after",
            "difference_ce_dist": False},
        "epochs_actually_run": [r["epochs"] for r in plugin.exp_rows],
        "verbose": False,
        "experiences": len(plugin.exp_rows),
        "total_wall_s": total["seconds"],
        "total_train_only_s": round(sum(r["seconds"] for r in rows), 2),
        "total_energy_j": total.get("energy_j"),
        "total_energy_kwh": round(total["energy_j"] / 3.6e6, 6) if total.get("energy_j") else None,
        "run_stats": total,
        "peak_gpu_allocated_mib": max((r["peak_gpu_allocated_mib"] for r in rows), default=None),
        "peak_gpu_reserved_mib": max((r["peak_gpu_reserved_mib"] for r in rows), default=None),
        "mean_images_per_s_unprofiled_epochs":
            round(sum(r["images_per_s"] for r in clean) / len(clean), 1) if clean else None,
        "mean_ms_per_iteration_unprofiled_epochs":
            round(sum(r["ms_per_iteration"] for r in clean) / len(clean), 2) if clean else None,
        "per_experience": plugin.exp_rows,
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    say("\n=== Per experience ===")
    say(f"{'exp':>3s} {'train s':>9s} {'eval+other s':>13s} {'energy J':>10s} "
        f"{'peak MiB':>9s} {'avg W':>6s} {'GPU%':>5s} {'classes':>7s}")
    for r in plugin.exp_rows:
        say(f"{r['experience']:3d} {r['train_only_s']:9.1f} {r['eval_and_other_s']:13.1f} "
            f"{str(r.get('total_energy_j', 'n/a')):>10s} {r['peak_gpu_allocated_mib']:9.1f} "
            f"{str(r.get('total_avg_power_w', 'n/a')):>6s} "
            f"{str(r.get('total_avg_gpu_util_pct', 'n/a')):>5s} {r['num_classes_after']:7d}")
    say(f"\nWhole run: {total['seconds']:.1f} s wall, energy {summary['total_energy_j']} J "
        f"({summary['total_energy_kwh']} kWh), peak GPU {summary['peak_gpu_allocated_mib']} MiB "
        f"allocated / {summary['peak_gpu_reserved_mib']} MiB reserved")
    say(f"Results in ./{args.out}/ (summary.json, per_epoch.csv, prof_*.txt, prof_4_training_trace.json)")


if __name__ == "__main__":
    main()
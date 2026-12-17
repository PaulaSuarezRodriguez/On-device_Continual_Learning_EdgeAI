#!/usr/bin/env python3
"""Analyze a complete PROFILE_GPU_*_training.py output directory.

Inputs (same directory): summary.json, per_epoch.csv, prof_0_per_component.txt,
prof_1_time_by_cuda.txt, prof_1b_time_by_cpu.txt,
prof_1c_time_by_input_shape.txt, prof_2_memory.txt, prof_3_stacks.txt,
prof_4_training_trace.json, training_log.txt.

Only pandas and matplotlib are required. The Chrome trace is read incrementally
using the Python standard library (not loaded all at once). Missing inputs are
reported, and other available files are still analyzed. Uploaded filenames
such as 'summary(2).json' and 'per_epoch(1).csv' are supported.

Usage:
    python analyze_complete_training_profiler.py "C:/path/to/profiler_output"
    python analyze_complete_training_profiler.py "C:/path/to/summary.json"
    python analyze_complete_training_profiler.py --no-trace

With no input, scans for profiler summaries under this script's directory.
Outputs are written to <input directory>/complete_profiler_analysis/ by default.
report.txt and per_experience_training_performance.csv include per-experience
execution time, training time, evaluation/other, iteration latency and throughput.

Caveats:
 * GPU profiling tables cover a small, instrumented window, not the entire run.
 * CUDA events and nested CPU operator times overlap; sums are not wall time.
 * Memory columns are allocation *activity*, not peak GPU RAM usage.
 * Process CPU% from psutil can exceed 100% when multiple cores are used.
 * Power/energy are as recorded and may be internally inconsistent; checks flag this.
 * No Jetson idle subtraction is performed: this is a separate profiler dataset.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import re
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

FILES = {
    "summary": ("summary", ".json"),
    "epoch": ("per_epoch", ".csv"),
    "component": ("prof_0_per_component", ".txt"),
    "cuda": ("prof_1_time_by_cuda", ".txt"),
    "cpu": ("prof_1b_time_by_cpu", ".txt"),
    "shape": ("prof_1c_time_by_input_shape", ".txt"),
    "memory": ("prof_2_memory", ".txt"),
    "stacks": ("prof_3_stacks", ".txt"),
    "trace": ("prof_4_training_trace", ".json"),
    "trainlog": ("training_log", ".txt"),
}

NUM = r"[-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?"


def get_input(folder: Path, key: str) -> Path | None:
    stem, suffix = FILES[key]
    exact = folder / (stem + suffix)
    if exact.is_file():
        return exact
    matches = sorted(folder.glob(stem + "(*)" + suffix))
    return matches[0] if matches else None


def save_csv(rows, path: Path, columns=None):
    """Write a table, including its header when there are zero observations."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    if columns is not None and not len(frame.columns):
        frame = pd.DataFrame(columns=columns)
    frame.to_csv(path, index=False)
    return frame


def read_optional_csv(path: Path, required_columns=()):
    """Read an optional generated CSV without failing on an empty dataset.

    Earlier versions wrote a zero-byte or headerless file whenever the trace
    contained no matching events (such as GPU memcpy/memset events). Those are
    valid zero-observation results, not corrupt profiler runs.
    """
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        frame = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    except (OSError, pd.errors.ParserError) as exc:
        print(f"WARNING: Cannot read optional plot data {path}: {exc}", file=sys.stderr)
        return pd.DataFrame()
    if frame.empty or not set(required_columns).issubset(frame.columns):
        return pd.DataFrame()
    return frame


def scalar(v):
    if v is None:
        return None
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def fmt(v, precision=2):
    x = scalar(v)
    return f"{x:,.{precision}f}" if x is not None else "not measured"


def expected(a, b, name, checks, abs_tol=0.1, rel_tol=0.02, description=""):
    a, b = scalar(a), scalar(b)
    if a is None or b is None:
        status, diff = "UNAVAILABLE", None
    else:
        diff = a - b
        status = "PASS" if abs(diff) <= max(abs_tol, rel_tol * max(abs(a), abs(b))) else "WARNING"
    checks.append(dict(check=name, observed=a, derived_or_expected=b,
                       difference=diff, status=status, note=description))


def flat_run_metrics(data: dict):
    rows = []
    for k, v in data.items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            rows.append(dict(scope="run", metric=k, value=v))
    for k, v in data.get("run_stats", {}).items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            rows.append(dict(scope="run_stats", metric=k, value=v))
    return rows


def analyze_summary(path: Path, out: Path, checks: list):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    save_csv(flat_run_metrics(data), out / "run_metrics.csv")
    exp = pd.DataFrame(data.get("per_experience", []))
    if not exp.empty:
        exp = exp.sort_values("experience").reset_index(drop=True)
        exp["training_s_per_epoch"] = pd.to_numeric(exp["train_only_s"], errors="coerce") / pd.to_numeric(exp["epochs"], errors="coerce").replace(0, float("nan"))
        exp["eval_and_other_pct"] = (pd.to_numeric(exp["eval_and_other_s"], errors="coerce") / pd.to_numeric(exp["total_seconds"], errors="coerce").replace(0, float("nan"))) * 100
        exp["training_pct"] = 100 - exp["eval_and_other_pct"]
        save_csv(exp, out / "per_experience_enriched.csv")
        expected(data.get("total_train_only_s"), exp["train_only_s"].sum(),
                 "Total train-only time vs experiences", checks, 0.06)
        expected(data.get("total_wall_s"), exp["total_seconds"].sum(),
                 "Wall time vs experience windows", checks, 0.1,
                 description="Extra overhead outside training experience hooks is possible")
        expected(data.get("total_energy_j"), pd.to_numeric(exp.get("total_energy_j"), errors="coerce").sum() if "total_energy_j" in exp else None,
                 "Total energy vs experience energy", checks, 0.25)
        for _, row in exp.iterrows():
            expected(row.get("total_seconds"), scalar(row.get("train_only_s")) + scalar(row.get("eval_and_other_s")),
                     f"Experience {int(row['experience'])}: total = train + eval/other", checks, 0.01)
            # Independent energy/power readings may reflect different sensors,
            # windows, or an NVML counter implementation issue.
            power = scalar(row.get("total_avg_power_w"))
            seconds = scalar(row.get("total_seconds"))
            joules = scalar(row.get("total_energy_j"))
            expected(joules, power * seconds if power is not None and seconds is not None else None,
                     f"Experience {int(row['experience'])}: energy vs average power × duration",
                     checks, 2, 0.20, "Check energy counter if inconsistent; do not silently replace it")
    rs = data.get("run_stats", {})
    power, sec = scalar(rs.get("avg_power_w")), scalar(data.get("total_wall_s"))
    expected(data.get("total_energy_j"), power * sec if power is not None and sec is not None else None,
             "Whole run: energy vs mean power × wall duration", checks, 2, 0.20,
             "May indicate counter versus sampled power disagreement")
    return data, exp


def analyze_epochs(path: Path, out: Path, summary: dict | None, exp: pd.DataFrame, checks: list):
    df = pd.read_csv(path)
    if "profiled" in df:
        df["profiled"] = df["profiled"].astype(str).str.lower().eq("true")
    else:
        df["profiled"] = False
    for c in df.columns.difference(["profiled"]):
        if c not in ("experience", "epoch"):
            try:
                df[c] = pd.to_numeric(df[c], errors="raise")
            except (ValueError, TypeError):
                pass
    if "experience" in df and "epoch" in df:
        df = df.sort_values(["experience", "epoch"]).reset_index(drop=True)
    if "seconds" in df:
        df["cumulative_train_s"] = df["seconds"].cumsum()
    if {"images", "seconds"}.issubset(df.columns):
        df["recomputed_images_per_s"] = df["images"] / df["seconds"].replace(0, float("nan"))
    if {"iterations", "seconds"}.issubset(df.columns):
        df["recomputed_ms_per_iteration"] = 1000 * df["seconds"] / df["iterations"].replace(0, float("nan"))
    save_csv(df, out / "per_epoch_enriched.csv")
    if summary is not None:
        expected(summary.get("total_train_only_s"), df.get("seconds", pd.Series(dtype=float)).sum(),
                 "Summary train time vs epoch durations", checks, 0.06)
        if {"experience", "seconds"}.issubset(df.columns) and not exp.empty:
            per_exp = df.groupby("experience")["seconds"].sum()
            for _, row in exp.iterrows():
                key = row["experience"]
                if key in per_exp:
                    expected(row.get("train_only_s"), per_exp.loc[key],
                             f"Experience {int(key)}: train time vs epochs", checks, 0.01)
            expected(summary.get("mean_images_per_s_unprofiled_epochs"),
                     df.loc[~df["profiled"], "images_per_s"].mean() if "images_per_s" in df else None,
                     "Mean images/s (unprofiled epochs)", checks, 0.2)
            expected(summary.get("mean_ms_per_iteration_unprofiled_epochs"),
                     df.loc[~df["profiled"], "ms_per_iteration"].mean() if "ms_per_iteration" in df else None,
                     "Mean iteration latency (unprofiled epochs)", checks, 0.05)
    agg = []
    if "experience" in df:
        numeric_cols = [c for c in df.select_dtypes(include="number").columns if c not in ("experience", "epoch")]
        for (experience, profiled), group in df.groupby(["experience", "profiled"], dropna=False):
            result = {"experience": experience, "profiled": bool(profiled), "epoch_count": len(group)}
            for c in numeric_cols:
                if group[c].notna().any():
                    result[c + "_mean"] = group[c].mean()
                    result[c + "_max"] = group[c].max()
                    result[c + "_min"] = group[c].min()
                    result[c + "_sum"] = group[c].sum()
            if {"images", "seconds"}.issubset(group.columns):
                total_s = group["seconds"].sum()
                result["weighted_throughput_images_per_s"] = group["images"].sum() / total_s if total_s else None
            agg.append(result)
    save_csv(agg, out / "epoch_aggregates_by_experience.csv")
    return df



def summarize_per_experience_performance(exp: pd.DataFrame, epoch: pd.DataFrame,
                                         out: Path) -> pd.DataFrame:
    """Build per-experience training results for the report and a standalone CSV.

    Total duration and evaluation/other are taken from summary.json's
    per_experience array. The mean iteration latency and throughput are simple
    arithmetic means of per_epoch.csv's UNPROFILED epoch metrics, matching the
    original profiler's whole-run summary convention. Instrumented epochs are
    still part of recorded training-only and total durations.

    Never derive total execution time from training epochs alone, because that
    would omit evaluation and other work. Missing measurements stay missing.
    """
    columns = [
        "experience", "epochs_reported", "epochs_in_csv", "profiled_epochs_excluded",
        "nonprofiled_epochs_used", "total_execution_s", "training_only_s",
        "evaluation_and_other_s", "mean_iteration_latency_ms",
        "mean_training_throughput_images_s", "images_per_epoch",
        "iterations_per_epoch", "training_time_source", "latency_throughput_source",
    ]
    summary_by_exp = {}
    if not exp.empty and "experience" in exp:
        for _, record in exp.iterrows():
            number = scalar(record.get("experience"))
            if number is not None:
                summary_by_exp[int(number)] = record

    epochs_by_exp = {}
    if not epoch.empty and "experience" in epoch:
        for number, group in epoch.groupby("experience"):
            if scalar(number) is not None:
                epochs_by_exp[int(number)] = group

    records = []
    for exp_id in sorted(set(summary_by_exp) | set(epochs_by_exp)):
        summary_row = summary_by_exp.get(exp_id)
        group = epochs_by_exp.get(exp_id, pd.DataFrame())
        if group.empty:
            unprofiled = group
            excluded = 0
        elif "profiled" in group:
            profiled = group["profiled"].astype(str).str.lower().eq("true")
            unprofiled = group.loc[~profiled]
            excluded = int(profiled.sum())
        else:
            # analyze_epochs() adds profiled=False if the original CSV omitted it.
            unprofiled = group
            excluded = 0

        def group_mean(field):
            if unprofiled.empty or field not in unprofiled:
                return None
            return scalar(pd.to_numeric(unprofiled[field], errors="coerce").mean())

        def typical_per_epoch(field):
            """Return the common observation; do not hide varying epoch sizes."""
            if group.empty or field not in group:
                return None
            values = pd.to_numeric(group[field], errors="coerce").dropna().unique()
            return float(values[0]) if len(values) == 1 else None

        total = scalar(summary_row.get("total_seconds")) if summary_row is not None else None
        train = scalar(summary_row.get("train_only_s")) if summary_row is not None else None
        other = scalar(summary_row.get("eval_and_other_s")) if summary_row is not None else None
        train_source = "summary.json per_experience.train_only_s" if train is not None else "not measured"
        if train is None and not group.empty and "seconds" in group:
            values = pd.to_numeric(group["seconds"], errors="coerce")
            if values.notna().all():
                train = float(values.sum())
                train_source = "sum(per_epoch.csv seconds); derived"
        records.append({
            "experience": exp_id,
            "epochs_reported": scalar(summary_row.get("epochs")) if summary_row is not None else None,
            "epochs_in_csv": len(group) if not group.empty else 0,
            "profiled_epochs_excluded": excluded,
            "nonprofiled_epochs_used": len(unprofiled),
            "total_execution_s": total,
            "training_only_s": train,
            "evaluation_and_other_s": other,
            "mean_iteration_latency_ms": group_mean("ms_per_iteration"),
            "mean_training_throughput_images_s": group_mean("images_per_s"),
            "images_per_epoch": typical_per_epoch("images"),
            "iterations_per_epoch": typical_per_epoch("iterations"),
            "training_time_source": train_source,
            "latency_throughput_source": (
                "arithmetic means of nonprofiled per_epoch.csv epochs"
                if not unprofiled.empty else "not measured: no nonprofiled epochs"
            ),
        })
    return save_csv(records, out / "per_experience_training_performance.csv", columns=columns)


def per_experience_performance_report_lines(performance: pd.DataFrame) -> list[str]:
    """Human-readable table, with sources and profiled-epoch caveats."""
    lines = ["", "PER-EXPERIENCE TRAINING TIME, ITERATION LATENCY AND THROUGHPUT", "-"*75]
    if performance.empty:
        return lines + ["No per-experience timing/performance data available."]
    specs = [
        ("Exp", "experience", 4, 0),
        ("Epochs", "epochs_reported", 6, 0),
        ("Total (s)", "total_execution_s", 11, 2),
        ("Training (s)", "training_only_s", 12, 2),
        ("Eval/other (s)", "evaluation_and_other_s", 15, 2),
        ("Iter. latency (ms)", "mean_iteration_latency_ms", 18, 2),
        ("Throughput (img/s)", "mean_training_throughput_images_s", 20, 2),
        ("Unprofiled", "nonprofiled_epochs_used", 10, 0),
        ("Excluded", "profiled_epochs_excluded", 9, 0),
    ]
    header = " | ".join(label.rjust(width) for label, _, width, _ in specs)
    lines += [header, "-" * len(header)]
    for _, r in performance.iterrows():
        row = " | ".join(
            (fmt(r.get(field), precision) if scalar(r.get(field)) is not None else "N/A").rjust(width)
            for _, field, width, precision in specs
        )
        lines.append(row)
    lines += [
        "",
        "Sources: Total, training-only and evaluation/other durations are read from",
        "  summary.json -> per_experience[i] -> total_seconds, train_only_s,",
        "  eval_and_other_s. Total time includes evaluation and other overhead.",
        "Latency: arithmetic mean of per_epoch.csv -> ms_per_iteration for each",
        "  experience where profiled=False (ms per training mini-batch).",
        "Throughput: arithmetic mean of per_epoch.csv -> images_per_s for each",
        "  experience where profiled=False (training images per second).",
        "Unprofiled = epochs contributing to the mean latency/throughput;",
        "  Excluded = profiled epochs omitted from those means.",
        "Training-only and total durations still INCLUDE any profiled epoch and",
        "  may therefore be inflated by PyTorch instrumentation overhead.",
        "N/A means not recorded/derivable from the available files; it is not zero.",
        "Averaging epoch-level throughput values differs from total images / total",
        "  seconds; the arithmetic mean matches the original profiler summary.",
        "See per_experience_training_performance.csv for underlying counts/sources.",
    ]
    return lines


def parse_component(path: Path, out: Path):
    txt = path.read_text(encoding="utf-8", errors="replace")
    context = re.search(r"avg over\s+(\d+)\s+profiled iterations, exp\s+(\d+), epoch\s+(\d+)", txt)
    meta = {"profiled_iterations": int(context.group(1)), "profiled_experience": int(context.group(2)), "profiled_epoch": int(context.group(3))} if context else {}
    data = []
    for line in txt.splitlines():
        m = re.match(rf"^(.+?)\s+({NUM})\s+({NUM})(?:\s+({NUM}))?\s*$", line)
        if m and "component" not in m.group(1).lower() and "gflop" not in m.group(1).lower():
            component = m.group(1).strip()
            # Rows describing GPU-to-CPU synchronization omit the CUDA-ms column
            # (blank in the source report), but still provide call counts.
            is_sync = "GPU->CPU syncs" in component
            data.append({"component": component,
                         "cpu_ms_per_iteration": float(m.group(2)),
                         "cuda_ms_per_iteration": None if is_sync else float(m.group(3)),
                         "calls_per_iteration": float(m.group(3)) if is_sync else scalar(m.group(4))})
    flops = re.search(rf"({NUM})\s+GFLOP per iteration", txt)
    if flops:
        meta["counted_forward_gflop_per_iteration"] = float(flops.group(1))
    save_csv(data, out / "profiler_component_timings.csv")
    save_csv([meta], out / "profiler_component_context.csv")
    return meta, pd.DataFrame(data)


def convert_time_us(x: str):
    m = re.fullmatch(rf"\s*({NUM})(ns|us|ms|s)\s*", str(x))
    if not m:
        return None
    return float(m.group(1)) * {"ns": .001, "us": 1, "ms": 1000, "s": 1e6}[m.group(2)]


def convert_bytes(x: str):
    m = re.fullmatch(rf"\s*({NUM})\s*(B|KB|MB|GB|KiB|MiB|GiB)\s*", str(x))
    if not m:
        return None
    scale = {"B":1, "KB":1000, "MB":1000**2, "GB":1000**3,
             "KiB":1024, "MiB":1024**2, "GiB":1024**3}[m.group(2)]
    return float(m.group(1)) * scale


BASE_HEADERS = ["Name", "Self CPU %", "Self CPU", "CPU total %", "CPU total",
                "CPU time avg", "Self CUDA", "Self CUDA %", "CUDA total", "CUDA time avg",
                "CPU Mem", "Self CPU Mem", "CUDA Mem", "Self CUDA Mem", "# of Calls"]


def read_profiler_table(path: Path, kind: str):
    """Read PyTorch's human-readable table, retaining variants and original strings.

    Memory report has two separate tables (self, total). Stack report contains
    multiline source locations, retained separately in a raw-stack capture.
    """
    rows = []
    diagnostics = []
    current_header = None
    section = 0
    extra_stack_lines = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        stripped = line.strip()
        if not stripped or re.fullmatch(r"[- ]+", stripped):
            continue
        if stripped.startswith("Self CPU time total") or stripped.startswith("Self CUDA time total"):
            diagnostics.append({"table": kind, "line_number": line_number,
                                "issue": "total_time", "detail": stripped})
            continue
        pieces = re.split(r"\s{2,}", stripped)
        if pieces and pieces[0] == "Name":
            current_header = pieces
            section += 1
            continue
        if current_header is None:
            continue
        # The stable first 15 fields (name + profiler counters) do not contain spaces.
        if len(pieces) < 15:
            if kind == "stacks":
                if rows:
                    rows[-1]["source_location"] = (rows[-1].get("source_location", "") + " | " + stripped).strip(" | ")
                extra_stack_lines.append({"table": kind, "line_number": line_number,
                                          "operator_row_number": len(rows) if rows else None,
                                          "operator": rows[-1]["operator"] if rows else None,
                                          "source_location_text": stripped})
            else:
                diagnostics.append({"table": kind, "line_number": line_number,
                                    "issue": "short_or_multiline", "detail": stripped[:200]})
            continue
        if not re.fullmatch(r"\d+", pieces[14]):
            if kind == "stacks":
                if rows:
                    rows[-1]["source_location"] = (rows[-1].get("source_location", "") + " | " + stripped).strip(" | ")
                extra_stack_lines.append({"table": kind, "line_number": line_number,
                                          "operator_row_number": len(rows) if rows else None,
                                          "operator": rows[-1]["operator"] if rows else None,
                                          "source_location_text": stripped})
                continue
            diagnostics.append({"table": kind, "line_number": line_number,
                                "issue": "invalid_calls", "detail": stripped[:200]})
            continue
        base = dict(zip(BASE_HEADERS, pieces[:15]))
        extras = pieces[15:]
        row = {"table": kind, "section": section, "row_number": len(rows)+1,
               "operator": base["Name"], "calls": int(base["# of Calls"]),
               "self_cpu_pct": scalar(base["Self CPU %"].removesuffix("%")),
               "cpu_total_pct": scalar(base["CPU total %"].removesuffix("%")),
               "self_cuda_pct": scalar(base["Self CUDA %"].removesuffix("%")),
               "self_cpu_time_us": convert_time_us(base["Self CPU"]),
               "cpu_total_time_us": convert_time_us(base["CPU total"]),
               "cpu_time_avg_us": convert_time_us(base["CPU time avg"]),
               "self_cuda_time_us": convert_time_us(base["Self CUDA"]),
               "cuda_total_time_us": convert_time_us(base["CUDA total"]),
               "cuda_time_avg_us": convert_time_us(base["CUDA time avg"]),
               "cpu_mem_bytes": convert_bytes(base["CPU Mem"]),
               "self_cpu_mem_bytes": convert_bytes(base["Self CPU Mem"]),
               "cuda_mem_bytes": convert_bytes(base["CUDA Mem"]),
               "self_cuda_mem_bytes": convert_bytes(base["Self CUDA Mem"]),
               "raw_extra_fields": " | ".join(extras)}
        if kind == "shape":
            row["input_shapes"] = extras[0] if extras else None
            row["total_flops"] = scalar(extras[1]) if len(extras) > 1 else None
        elif kind == "stacks":
            # Source Location may be long/multiline, with missing FLOPs.
            row["source_location"] = " | ".join(extras)
        else:
            row["total_flops"] = scalar(extras[0]) if extras else None
        rows.append(row)
    return pd.DataFrame(rows), diagnostics, extra_stack_lines


def analyze_tables(files: dict, out: Path):
    tables = {}
    all_diag, stack_sources = [], []
    for kind in ("cuda", "cpu", "shape", "memory", "stacks"):
        if kind not in files:
            continue
        table, diag, multiline = read_profiler_table(files[kind], kind)
        tables[kind] = table
        save_csv(table, out / "operator_tables" / ("prof_" + kind + ".csv"))
        all_diag.extend(diag)
        stack_sources.extend(multiline)
    save_csv(all_diag, out / "operator_tables" / "parse_diagnostics.csv")
    save_csv(stack_sources, out / "operator_tables" / "stack_source_continuations.csv")
    return tables


def iter_trace_events(path: Path, chunk_size=1 << 20):
    """Yield traceEvents objects from a large Chrome trace without json.load()."""
    decoder = json.JSONDecoder()
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        buf = ""
        # Search only the header and advance to the traceEvents array.
        while True:
            new = f.read(chunk_size)
            buf += new
            m = re.search(r'"traceEvents"\s*:\s*\[', buf)
            if m:
                pos = m.end()
                break
            if not new or len(buf) > 32 * chunk_size:
                raise ValueError("No 'traceEvents' array found")
        while True:
            if pos > 2 * chunk_size:
                buf = buf[pos:]
                pos = 0
            while True:
                while pos < len(buf) and buf[pos] in " \t\n\r,":
                    pos += 1
                if pos < len(buf):
                    break
                new = f.read(chunk_size)
                if not new:
                    raise ValueError("Unexpected end of traceEvents array")
                buf = buf[pos:] + new
                pos = 0
            if buf[pos] == "]":
                return
            while True:
                try:
                    event, nextpos = decoder.raw_decode(buf, pos)
                    pos = nextpos
                    if isinstance(event, dict):
                        yield event
                    break
                except json.JSONDecodeError:
                    new = f.read(chunk_size)
                    if not new:
                        raise ValueError("Malformed JSON event near traceEvents offset")
                    buf += new
                    if len(buf) - pos > 64 * chunk_size:
                        raise ValueError("A single trace event is unexpectedly huge")


def analyze_trace(path: Path, out: Path, top_n=60, max_events=None):
    """Aggregate trace events without overlap-based claims of elapsed time.

    Durations in trace JSON are in microseconds. Nested events and async
    kernels can overlap; no sum of nested event durations equals wall time.
    """
    cat_counts, phase_counts, name_counts = Counter(), Counter(), Counter()
    ops = defaultdict(lambda: [0, 0.0, 0.0])  # count, sum durations us, max us
    kernels = defaultdict(lambda: [0, 0.0, 0.0])
    threads = defaultdict(lambda: [0, 0.0])
    memory_events = Counter()
    memory_by_device = defaultdict(lambda: {"records": 0, "allocation_events": 0,
                                             "free_events": 0, "allocated_bytes_event_sum": 0.0,
                                             "freed_bytes_event_sum": 0.0,
                                             "maximum_total_allocated_bytes": 0.0,
                                             "maximum_total_reserved_bytes": 0.0})
    copies = defaultdict(lambda: [0, 0.0, 0.0])  # count, bytes, durations microseconds
    kernel_occupancy = defaultdict(lambda: [0, 0.0, 0.0])
    trace_maxes = []
    n = 0
    earliest, latest = None, None
    for event in iter_trace_events(path):
        n += 1
        phase = str(event.get("ph", "?"))
        cat = str(event.get("cat", "uncategorized"))
        name = str(event.get("name", "<unnamed>"))
        cat_counts[cat] += 1
        phase_counts[phase] += 1
        name_counts[name] += 1
        ts = scalar(event.get("ts"))
        dur = scalar(event.get("dur"))
        if ts is not None:
            earliest = ts if earliest is None else min(earliest, ts)
            latest = (ts + max(dur or 0, 0)) if latest is None else max(latest, ts + max(dur or 0, 0))
        if phase == "X" and dur is not None and dur >= 0:
            dest = kernels if ("kernel" in cat.lower() or cat.lower() in ("gpu", "gpu_kernel")) else ops
            a = dest[(cat, name)]
            a[0] += 1
            a[1] += dur
            a[2] = max(a[2], dur)
            t = threads[(event.get("pid"), event.get("tid"), cat)]
            t[0] += 1
            t[1] += dur
            if len(trace_maxes) < top_n:
                trace_maxes.append((dur, name, cat, event.get("pid"), event.get("tid")))
                trace_maxes.sort(reverse=True)
            elif dur > trace_maxes[-1][0]:
                trace_maxes[-1] = (dur, name, cat, event.get("pid"), event.get("tid"))
                trace_maxes.sort(reverse=True)
        if phase == "i" or "memory" in name.lower() or cat == "memory":
            memory_events[(phase, cat, name)] += 1
        args = event.get("args", {})
        if isinstance(args, dict):
            if name == "[memory]" and "Bytes" in args:
                device = (args.get("Device Type", "unknown"), args.get("Device Id", "unknown"))
                entry = memory_by_device[device]
                entry["records"] += 1
                bytes_delta = scalar(args.get("Bytes"))
                if bytes_delta is not None:
                    if bytes_delta >= 0:
                        entry["allocation_events"] += 1
                        entry["allocated_bytes_event_sum"] += bytes_delta
                    else:
                        entry["free_events"] += 1
                        entry["freed_bytes_event_sum"] += abs(bytes_delta)
                for source, dest in (("Total Allocated", "maximum_total_allocated_bytes"),
                                     ("Total Reserved", "maximum_total_reserved_bytes")):
                    val = scalar(args.get(source))
                    if val is not None:
                        entry[dest] = max(entry[dest], val)
            if phase == "X" and cat in ("gpu_memcpy", "gpu_memset"):
                key = (cat, name, args.get("device", "unknown"))
                info = copies[key]
                info[0] += 1
                info[1] += scalar(args.get("bytes")) or 0
                info[2] += dur or 0
            if phase == "X" and cat == "kernel":
                occupancy = scalar(args.get("est. achieved occupancy %"))
                if occupancy is not None:
                    info = kernel_occupancy[name]
                    info[0] += 1
                    info[1] += occupancy
                    info[2] = max(info[2], occupancy)
        if max_events and n >= max_events:
            break
    def rows_for(tally):
        return [dict(category=cat, event_name=name, calls=v[0],
                     sum_event_durations_ms=v[1]/1000,
                     maximum_single_event_ms=v[2]/1000,
                     mean_event_duration_us=v[1]/v[0])
                for (cat,name), v in sorted(tally.items(), key=lambda p:-p[1][1])]
    save_csv([dict(category=k, events=v) for k,v in cat_counts.most_common()], out / "trace_categories.csv")
    save_csv([dict(phase=k, events=v) for k,v in phase_counts.most_common()], out / "trace_phases.csv")
    save_csv([dict(event_name=k, events=v) for k,v in name_counts.most_common()], out / "trace_names.csv")
    all_op_rows = rows_for(ops)
    all_kernel_rows = rows_for(kernels)
    save_csv(all_op_rows, out / "trace_operator_event_totals.csv")
    save_csv(all_kernel_rows, out / "trace_kernel_event_totals.csv")
    save_csv([dict(pid=pid, tid=tid, category=cat, events=v[0],
                   sum_event_durations_ms=v[1]/1000)
              for (pid, tid, cat), v in sorted(threads.items(), key=lambda p: -p[1][1])],
             out / "trace_threads.csv")
    save_csv([dict(phase=ph, category=cat, event_name=name, count=v)
              for (ph,cat,name),v in memory_events.most_common()],
             out / "trace_memory_related_events.csv")
    save_csv([dict(duration_ms=d/1000,event_name=name,category=cat,pid=pid,tid=tid)
              for d,name,cat,pid,tid in trace_maxes], out / "trace_longest_events.csv")
    device_rows=[]
    for (device_type, device_id), entry in memory_by_device.items():
        row={"device_type":device_type,"device_id":device_id,**entry}
        row["device_label"] = f"type={device_type}, device={device_id}"
        row["max_allocated_mib"] = entry["maximum_total_allocated_bytes"]/1024**2
        row["max_reserved_mib"] = entry["maximum_total_reserved_bytes"]/1024**2
        device_rows.append(row)
    save_csv(device_rows, out / "trace_memory_by_device.csv", columns=[
        "device_type", "device_id", "records", "allocation_events", "free_events",
        "allocated_bytes_event_sum", "freed_bytes_event_sum",
        "maximum_total_allocated_bytes", "maximum_total_reserved_bytes",
        "device_label", "max_allocated_mib", "max_reserved_mib",
    ])
    save_csv([dict(category=cat,event_name=name,device=device,events=v[0],
                   total_bytes=v[1],total_mib=v[1]/1024**2,
                   sum_event_durations_ms=v[2]/1000)
              for (cat,name,device),v in sorted(copies.items(),key=lambda p:-p[1][1])],
             out / "trace_gpu_copies_and_memsets.csv", columns=[
                 "category", "event_name", "device", "events", "total_bytes",
                 "total_mib", "sum_event_durations_ms",
             ])
    save_csv([dict(event_name=name,calls=v[0],mean_estimated_occupancy_pct=v[1]/v[0],
                   maximum_estimated_occupancy_pct=v[2])
              for name,v in sorted(kernel_occupancy.items(),key=lambda p:-p[1][0])],
             out / "trace_kernel_occupancy.csv", columns=[
                 "event_name", "calls", "mean_estimated_occupancy_pct",
                 "maximum_estimated_occupancy_pct",
             ])
    overview = dict(events_total=n, categories=len(cat_counts), phases=dict(phase_counts),
                    event_names=len(name_counts), cpu_or_other_complete_event_names=len(ops),
                    kernel_event_names=len(kernels),
                    memory_device_groups=len(memory_by_device),
                    gpu_copy_or_memset_types=len(copies),
                    trace_span_s=(latest-earliest)/1e6 if latest is not None and earliest is not None else None,
                    note="Trace span and summed event durations are not full-run latency; overlapping/nested events are not additive")
    (out / "trace_overview.json").write_text(json.dumps(overview, indent=2), encoding="utf-8")
    return overview, pd.DataFrame(all_op_rows), pd.DataFrame(all_kernel_rows), pd.DataFrame([dict(category=k,events=v) for k,v in cat_counts.most_common()])


def parse_training_log(path: Path, out: Path):
    """Extract training loss, CE/distillation, accuracy and stream validation losses.

    The log contains repeated progress updates. Only explicit epoch summary
    lines are accepted, not intermediate per-minibatch loss prints.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.replace("\r", "\n").splitlines()
    current_exp = current_epoch = None
    epoch_data = {}
    validation = []
    stream_validations = []
    metadata = {"log_lines":len(lines), "classifier_expansions":0,
                "backpropagated_loss_lines":0, "epoch_marker_lines":0}
    # Explicit run-context markers, with current epoch retained for evaluation.
    pat_exp = re.compile(r"EXECUTING Epoch\s+(\d+)\s+OF Experience\s+(\d+)", re.I)
    pat_ce = re.compile(rf"Epoch\s+(\d+)/\d+\s*\|\s*CE:\s*({NUM})\s*\|\s*Distil_loss:\s*({NUM})", re.I)
    pat_loss = re.compile(rf"Epoch\s+(\d+)/\d+\s*\|\s*Loss:\s*({NUM})\s*\|\s*Acc:\s*({NUM})", re.I)
    pat_val = re.compile(rf"Loss_Exp/eval_phase/(train|valid|test)_stream/Exp(\d+)\s*=\s*({NUM})", re.I)
    pat_stream_val = re.compile(rf"Loss_Stream/eval_phase/(train|valid|test)_stream\s*=\s*({NUM})", re.I)
    pat_alpha = re.compile(rf"^\s*self\.alpha:\s*({NUM})", re.I)
    for line_no, line in enumerate(lines, 1):
        if "Expanding classifier" in line:
            metadata["classifier_expansions"] += 1
        if "Backpropagated loss:" in line:
            metadata["backpropagated_loss_lines"] += 1
        m = pat_exp.search(line)
        if m:
            current_epoch, current_exp = int(m.group(1)), int(m.group(2))
            epoch_data.setdefault((current_exp,current_epoch), {"experience":current_exp,"epoch":current_epoch})
            metadata["epoch_marker_lines"] += 1
            continue
        if current_exp is None:
            continue
        data = epoch_data.setdefault((current_exp,current_epoch), {"experience":current_exp,"epoch":current_epoch})
        if (m := pat_ce.search(line)):
            data["cross_entropy_loss"] = float(m.group(2))
            data["distillation_loss"] = float(m.group(3))
        if (m := pat_loss.search(line)):
            data["printed_loss"] = float(m.group(2))
            data["printed_accuracy_pct"] = float(m.group(3))
        if (m := pat_alpha.search(line)):
            data["alpha"] = float(m.group(1))
        if (m := pat_val.search(line)):
            validation.append({"after_training_experience": current_exp,
                               "after_epoch": current_epoch, "eval_stream": m.group(1).lower(),
                               "evaluated_experience": int(m.group(2)),
                               "loss":float(m.group(3)),"source_line":line_no})
        if (m := pat_stream_val.search(line)):
            stream_validations.append({"after_training_experience": current_exp,
                                       "after_epoch": current_epoch,
                                       "eval_stream": m.group(1).lower(),
                                       "stream_loss": float(m.group(2)),
                                       "source_line": line_no})
    ep = save_csv(list(epoch_data.values()), out / "training_log_epoch_metrics.csv")
    val = save_csv(validation, out / "training_log_eval_losses.csv")
    save_csv(stream_validations, out / "training_log_stream_losses.csv")
    metadata["per_experience_eval_loss_records"] = len(validation)
    metadata["stream_eval_loss_records"] = len(stream_validations)
    (out / "training_log_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return ep, val, metadata


def plot_line(df, x, columns, title, ylabel, path, group=None):
    columns = [c for c in columns if c in df and pd.to_numeric(df[c],errors="coerce").notna().any()]
    if df.empty or not columns or x not in df:
        return False
    fig, ax = plt.subplots(figsize=(10,4.3))
    if group and group in df:
        for g, sub in df.groupby(group):
            for c in columns:
                ax.plot(sub[x], pd.to_numeric(sub[c],errors="coerce"),marker="o",markersize=3,label=f"{group} {g}: {c}")
    else:
        for c in columns:
            ax.plot(df[x], pd.to_numeric(df[c],errors="coerce"),marker="o",markersize=3,label=c)
    ax.set(title=title,xlabel=x.replace("_"," "),ylabel=ylabel)
    ax.grid(alpha=.25)
    ax.legend(fontsize=8,loc="best")
    fig.tight_layout()
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=140)
    plt.close(fig)
    return True


def plot_sorted_bar(df, measure, label, path, top=18, horizontal=True):
    if df.empty or measure not in df or label not in df:
        return False
    values = df.dropna(subset=[measure]).nlargest(top,measure).iloc[::-1]
    if values.empty:
        return False
    fig,ax=plt.subplots(figsize=(12,max(4, .43*len(values)+1.3)))
    # Long CUDA kernel symbols remain intact in CSVs but are shortened in the PNG.
    shown=[str(x) if len(str(x)) <= 58 else str(x)[:55]+"..." for x in values[label]]
    ax.barh(shown,values[measure].astype(float))
    ax.tick_params(axis='y',labelsize=8)
    ax.set(xlabel=measure.replace('_',' '),title=measure.replace('_',' ').title())
    ax.grid(axis="x",alpha=.23)
    fig.subplots_adjust(left=0.43,right=0.98,top=0.93,bottom=0.10)
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=140)
    plt.close(fig)
    return True


def generate_plots(out, summary, exp, epoch, comps, tables, trace_ops, trace_kernels, categories, logs_epoch, logs_eval):
    plots=out/"plots"
    n=0
    if not exp.empty:
        x=exp["experience"].astype(str)
        for mode, cols, filename, ylabel in [
            ("experience_time", ("train_only_s","eval_and_other_s"), "experience_time_breakdown.png", "seconds"),
            ("memory", ("peak_gpu_allocated_mib","peak_gpu_reserved_mib"), "experience_gpu_allocator_memory.png", "MiB"),
        ]:
            keep=[c for c in cols if c in exp]
            if keep:
                fig,ax=plt.subplots(figsize=(9,4.4))
                if mode=="experience_time" and len(keep)==2:
                    ax.bar(x,exp[keep[0]],label="Training only")
                    ax.bar(x,exp[keep[1]],bottom=exp[keep[0]],label="Evaluation / other")
                else:
                    ex=exp.set_index("experience")[keep]
                    ex.plot(kind="bar",ax=ax)
                ax.set(xlabel="Experience",ylabel=ylabel,title=filename.removesuffix(".png").replace("_"," "))
                ax.legend(fontsize=8)
                ax.grid(axis="y",alpha=.24)
                fig.tight_layout()
                plots.mkdir(parents=True,exist_ok=True)
                fig.savefig(plots / filename,dpi=140)
                plt.close(fig)
                n+=1
        for col, unit in [("total_energy_j","J"),("total_avg_cpu_pct","process CPU %"),
                          ("total_avg_gpu_util_pct","GPU %"),("total_max_host_rss_mib","MiB"),
                          ("params_after","parameters"),("num_classes_after","classes")]:
            if plot_line(exp,"experience",[col],f"Per-experience {col}",unit,plots/(col+".png")):
                n+=1
    if not epoch.empty:
        epoch=epoch.copy()
        epoch["epoch_position"] = epoch["experience"].astype(str)+"-"+epoch["epoch"].astype(str)
        epoch["order"] = range(len(epoch))
        for col,ylabel in [("seconds","s"),("images_per_s","images/s"),
                            ("ms_per_iteration","ms"),("avg_cpu_pct","process CPU %"),
                            ("avg_gpu_util_pct","GPU %"),("max_host_rss_mib","MiB"),
                            ("peak_gpu_allocated_mib","MiB"),("avg_power_w","W"),
                            ("energy_j","J")]:
            if plot_line(epoch,"order",[col],f"Per-epoch {col} (order: experiences 0 onward)",ylabel,plots/("epoch_"+col+".png"),group="experience"):
                n+=1
    if not comps.empty:
        for c in ("cuda_ms_per_iteration","cpu_ms_per_iteration","calls_per_iteration"):
            if plot_sorted_bar(comps,c,"component",plots/("components_"+c+".png"),20):n+=1
    for kind, col in (("cuda","self_cuda_time_us"),("cpu","self_cpu_time_us"),("memory","self_cuda_mem_bytes"),("shape","cuda_total_time_us")):
        table=tables.get(kind,pd.DataFrame())
        if plot_sorted_bar(table,col,"operator",plots/("operators_"+kind+".png")):
            n+=1
    if plot_sorted_bar(trace_ops,"sum_event_durations_ms","event_name",plots/"trace_top_event_durations.png",20):n+=1
    if plot_sorted_bar(trace_kernels,"sum_event_durations_ms","event_name",plots/"trace_top_kernels.png",20):n+=1
    if plot_sorted_bar(categories,"events","category",plots/"trace_category_counts.png",20):n+=1
    mem_path=out/"trace_analysis"/"trace_memory_by_device.csv"
    mem=read_optional_csv(mem_path, required_columns=("max_allocated_mib", "device_label"))
    if plot_sorted_bar(mem,"max_allocated_mib","device_label",plots/"trace_peak_allocated_memory.png",10):n+=1
    copy_path=out/"trace_analysis"/"trace_gpu_copies_and_memsets.csv"
    copies=read_optional_csv(copy_path, required_columns=("total_mib", "event_name"))
    if plot_sorted_bar(copies,"total_mib","event_name",plots/"trace_gpu_copy_volume.png",10):n+=1
    if not logs_epoch.empty:
        logs_epoch=logs_epoch.copy()
        logs_epoch["order"]=range(len(logs_epoch))
        for cols,ylabel,fname in [(("cross_entropy_loss","distillation_loss","printed_loss"),"loss","logged_losses.png"),
                                  (("printed_accuracy_pct",),"%","logged_accuracy.png")]:
            if plot_line(logs_epoch,"order",list(cols),"Training log: " + ylabel,ylabel,plots/fname,group="experience"):
                n+=1
    if not logs_eval.empty:
        val=logs_eval[logs_eval["eval_stream"].eq("valid")].copy()
        if not val.empty:
            val["evaluation_order"]=range(len(val))
            if plot_line(val,"evaluation_order",["loss"],"Validation losses across evaluation events","loss",plots/"logged_validation_losses.png",group="evaluated_experience"):
                n+=1
    return n


def write_report(out, files, summary, exp, epoch, performance, components, tables, trace_meta, logs_meta, checks, nplots):
    lines=["FULL TRAINING PROFILER ANALYSIS", "="*75,"",
           "INPUT COVERAGE", "-"*75]
    for k in FILES:
        lines.append(f"{k:10s}: {files[k].name if k in files else 'NOT PROVIDED'}")
    lines += ["", "WHOLE RUN", "-"*75]
    if summary:
        for k in ("gpu","torch","experiences","max_epochs_per_experience","epochs_actually_run",
                  "verbose","total_wall_s","total_train_only_s","total_energy_j",
                  "total_energy_kwh","peak_gpu_allocated_mib","peak_gpu_reserved_mib",
                  "mean_images_per_s_unprofiled_epochs","mean_ms_per_iteration_unprofiled_epochs"):
            lines.append(f"{k}: {summary.get(k, 'not measured')}")
        for k,v in summary.get("run_stats",{}).items():
            lines.append(f"run_stats.{k}: {v}")
    if not exp.empty:
        lines += ["", "PER EXPERIENCE", "-"*75]
        for _, row in exp.iterrows():
            lines.append(f"Exp {int(row['experience'])} | epochs {int(row.get('epochs',0))} | "
                         f"train {fmt(row.get('train_only_s'))}s | eval/other {fmt(row.get('eval_and_other_s'))}s | "
                         f"total {fmt(row.get('total_seconds'))}s | "
                         f"energy {fmt(row.get('total_energy_j'))}J | "
                         f"classes {fmt(row.get('num_classes_after'),0)} | params {fmt(row.get('params_after'),0)}")
    lines += per_experience_performance_report_lines(performance)
    if not epoch.empty:
        lines += ["", "PER EPOCH", "-"*75, f"Rows: {len(epoch)}",f"Profiled epochs: {epoch['profiled'].sum() if 'profiled' in epoch else 0}"]
        for exp_idx, group in epoch.groupby('experience'):
            lines.append(f"Experience {exp_idx}: {len(group)} epochs, "
                         f"train duration {fmt(group['seconds'].sum() if 'seconds' in group else None)} s, "
                         f"images {fmt(group['images'].sum() if 'images' in group else None,0)}, "
                         f"mean iteration time (unprofiled) {fmt(group.loc[~group['profiled'],'ms_per_iteration'].mean() if 'ms_per_iteration' in group else None)} ms")
    if not components.empty:
        lines += ["", "PROFILED TRAINING COMPONENTS (instrumented iterations only)","-"*75]
        for _,r in components.iterrows():
            lines.append(f"{r['component']}: CPU {fmt(r.get('cpu_ms_per_iteration'),3)} ms, "
                         f"CUDA {fmt(r.get('cuda_ms_per_iteration'),3)} ms, "
                         f"calls/iteration {fmt(r.get('calls_per_iteration'),1)}")
    if tables:
        lines += ["", "PYTORCH OPERATOR REPORTS", "-"*75]
        for kind, table in tables.items():
            lines.append(f"{kind}: {len(table)} rows across {table.get('section',pd.Series(dtype=int)).nunique() if not table.empty else 0} report section(s); see operator_tables/*.csv")
            if not table.empty:
                order = 'self_cuda_time_us' if kind=='cuda' else 'self_cpu_time_us'
                top = table.nlargest(3,order)
                for _,r in top.iterrows():
                    lines.append(f"  {r['operator']}: {fmt(r.get(order),2)} microseconds of reported self time")
    if trace_meta:
        lines += ["", "CHROME TRACE", "-"*75]
        for k,v in trace_meta.items():
            lines.append(f"{k}: {v}")
    if logs_meta:
        lines += ["", "TRAINING STDOUT LOG", "-"*75]
        lines += [f"{k}: {v}" for k,v in logs_meta.items()]
    lines += ["", "DATA QUALITY CHECKS", "-"*75]
    for c in checks:
        lines.append(f"{c['status']}: {c['check']} | observed {fmt(c['observed'])} | derived {fmt(c['derived_or_expected'])}")
    lines += ["",f"Plots generated: {nplots}","",
              "INTERPRETATION NOTES", "-"*75,
              "* Whole-run wall time includes eval and other overhead; train-only excludes it.",
              "* Per-epoch profiled=TRUE measurements include profiler overhead. Prefer nonprofiled epochs for throughput.",
              "* CPU% is from psutil for the process; can exceed 100% on a multicore system.",
              "* Memory operator columns quantify allocation/free activity, not peak VRAM.",
              "* Operator CPU/CUDA times are nested and/or overlapping; do NOT add them to calculate latency.",
              "* CUDA operator rows, shapes, and stack traces describe only the scheduled profiling window.",
              "* Trace event time sums reflect event durations, not additive wall-time or GPU busy time.",
              "* Counted FLOPs are for supported profiler operations, not total train FLOPs.",
              "* NVML power and energy may not reconcile; review checks before reporting joules.",
              "* LwF teacher time is a component measure, not a causal full-run overhead estimate.",
              "* The recorded hardware in this run must not be silently equated to Jetson tegrastats results.",
              "* Missing metrics remain missing, never estimated without explicit basis.", ""]
    s="\n".join(lines)
    (out/"report.txt").write_text(s,encoding='utf-8')
    return s


def determine_paths(args):
    paths=[]
    if args.inputs:
        for p in args.inputs:
            path=Path(p).expanduser().resolve()
            if path.is_dir():
                paths.append(path)
            elif path.is_file():
                paths.append(path.parent)
            else:
                print(f"WARNING: input does not exist: {path}",file=sys.stderr)
    else:
        root=Path(__file__).resolve().parent
        # Prefer a profiler directory rather than arbitrary JSON files.
        summaries=[p for p in root.rglob("summary.json") if "complete_profiler_analysis" not in p.parts]
        if not summaries:
            summaries=[p for p in root.glob("summary(*)" + ".json")]
        paths=sorted({p.parent for p in summaries})
        if not paths:
            print("No profiler summaries detected. Pass the full profiler output directory.",file=sys.stderr)
    # de-duplicate, retain order
    return list(dict.fromkeys(paths))


def run_one(folder:Path, out:Path, skip_trace:bool=False, skip_plots:bool=False, max_events=None):
    out.mkdir(parents=True,exist_ok=True)
    files={k:p for k in FILES if (p:=get_input(folder,k)) is not None}
    if not files:
        print(f"No recognizable profiler files in {folder}")
        return False
    checks=[]
    summary={}
    exp=pd.DataFrame()
    if "summary" in files:
        summary,exp=analyze_summary(files["summary"],out,checks)
    epochs=pd.DataFrame()
    if "epoch" in files:
        epochs=analyze_epochs(files["epoch"],out,summary,exp,checks)
    performance=summarize_per_experience_performance(exp,epochs,out)
    components=pd.DataFrame()
    if "component" in files:
        _,components=parse_component(files["component"],out)
    tables=analyze_tables(files,out)
    trace_meta, trace_ops,trace_kernels,categories = None, pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
    if "trace" in files and not skip_trace:
        print(f"Streaming large Chrome trace: {files['trace'].name} ({files['trace'].stat().st_size/1024**2:.1f} MiB)",flush=True)
        try:
            trace_meta,trace_ops,trace_kernels,categories=analyze_trace(files["trace"],out/"trace_analysis",max_events=max_events)
        except Exception as exc:
            print(f"WARNING: trace could not be fully processed: {exc}",file=sys.stderr)
            (out/"trace_error.txt").write_text(str(exc),encoding="utf-8")
    log_epoch,log_eval,log_meta=pd.DataFrame(),pd.DataFrame(),{}
    if "trainlog" in files:
        log_epoch,log_eval,log_meta=parse_training_log(files["trainlog"],out)
    if not epochs.empty and not log_epoch.empty and {"experience","epoch"}.issubset(epochs.columns):
        joined=epochs.merge(log_epoch,on=["experience","epoch"],how="left",validate="one_to_one")
        save_csv(joined,out/"epochs_combined_with_training_log.csv")
        expected(len(epochs),len(log_epoch),"Epoch profiler rows vs training-log epoch rows",checks,0)
    save_csv(checks,out/"consistency_checks.csv")
    nplots=0
    if not skip_plots:
        nplots=generate_plots(out,summary,exp,epochs,components,tables,trace_ops,trace_kernels,categories,log_epoch,log_eval)
    if nplots == 0 and not skip_plots:
        # A folder can contain recognized files (e.g. an inference-only summary)
        # but no per-experience, per-epoch, PyTorch operator or trace records
        # that the training-oriented chart functions understand.
        print(f"WARNING: No plottable training-profiler measurements found in {folder}.")
        print("  Recognized input files:", ", ".join(sorted(files)) or "none")
        if summary:
            print("  Summary JSON fields:", ", ".join(sorted(summary.keys())))
        print("  This analyzer expects the PROFILE_GPU_* training schema. "
              "A gating/inference summary may need a different plotting parser.")
    report=write_report(out,files,summary,exp,epochs,performance,components,tables,trace_meta,log_meta,checks,nplots)
    print(f"\nFINISHED: {folder}\nOutput: {out}\nPlots: {nplots}")
    warns=[row for row in checks if row['status']=='WARNING']
    print(f"Data-quality warnings: {len(warns)}")
    for row in warns[:8]:
        print("  WARNING:",row['check'])
    return True


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('inputs',nargs='*',help='One or more profiler output folders or files within them')
    ap.add_argument('--output',type=Path,help='Override output directory (for multiple inputs, subdirectories used)')
    ap.add_argument('--no-trace',action='store_true',help='Skip processing very large Chrome trace')
    ap.add_argument('--no-plots',action='store_true',help='Generate CSV and text only')
    ap.add_argument('--max-trace-events',type=int,default=None,help='For diagnostic test only: process only the first N trace events')
    args=ap.parse_args()
    folders=determine_paths(args)
    if not folders:
        ap.error('No profiler inputs found. Provide a profiler output directory.')
    failures=[]
    for folder in folders:
        out=(args.output / folder.name) if args.output and len(folders)>1 else (args.output if args.output else folder/'complete_profiler_analysis')
        try:
            run_one(folder,out,args.no_trace,args.no_plots,args.max_trace_events)
        except Exception as exc:
            # Keep processing the other profiler folders in an automatic scan.
            # An exception is still reported and the program exits unsuccessfully.
            print(f"ERROR: Could not finish {folder}: {type(exc).__name__}: {exc}",
                  file=sys.stderr)
            failures.append((str(folder), str(exc)))
    if failures:
        print(f"\n{len(failures)} profiler folder(s) failed: " +
              ", ".join(folder for folder, _ in failures), file=sys.stderr)
        raise SystemExit(1)

if __name__=='__main__':
    main()

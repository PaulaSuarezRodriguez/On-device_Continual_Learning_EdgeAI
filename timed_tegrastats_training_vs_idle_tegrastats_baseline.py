"""Compare each Jetson LwF training log with its matching idle log.

For each LwF specialist, MoE gating-network training, MoE construction and MoE
inference, show idle measurements, then workload measurements, then workload
minus idle. Every parsed metric is retained in the sample CSVs. If a matching
idle log is missing for the gating network, MoE construction or MoE inference,
workload-only plots and statistics are generated (no invented baseline).

Requirements: pandas, matplotlib (for plots)
Run: python timed_tegrastats_training_vs_idle_tegrastats_baseline.py

Edit BASE if your log directory differs.  Commented-out lines (starting '#',
possibly after whitespace) do not contribute to any calculation.

IMPORTANT:
  - tegrastats reports DEVICE-WIDE measurements, not Python-process-only use.
  - A baseline-adjusted mean is an estimate of incremental resource use, not a
    guarantee that exactly that amount was consumed by the Python process.
  - Temperature and clock differences are differences, not "consumption".
  - A peak difference is max(training) - max(idle), NOT max(training-idle).
  - Power rails may overlap; do not add rail powers to obtain total board power.
  - tegrastats power's second number is its running average, not another rail.
  - Commented-out samples (# at the beginning, after optional whitespace) are
    excluded before any calculations or session checks.
  - Gate experience-level comparisons use exact training time windows from the
    gate profiler's summary.json (or the supplied known dated windows). If the
    tegrastats timestamps do not match, no experience labels are invented.
  - Separate recording sessions are analysed independently, not averaged together.
    If multiple training sessions remain uncommented, each gets its own folder.
    If a single idle session exists, it is reused for each training session;
    multiple idle sessions are paired in source order only when counts match.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import json
import re

import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE = (Path.home() / "PycharmProjects" /
        "FurtherExperiments_ExemplarFreeClass-IL_EdgeAI" / "jetson-ai-tests")
OUT = BASE / "training_vs_idle_analysis"

LOG_PAIRS = {
    "People": (
        "people_lwf_timed_tegrastats.log",
        "people_lwf_idle_tegrastats.log",
    ),
    "Nature": (
        "nature_lwf_timed_tegrastats.log",
        "nature_lwf_idle_tegrastats.log",
    ),
    "Outdoors": (
        "outdoors_lwf_timed_tegrastats.log",
        "outdoors_lwf_idle_tegrastats.log",
    ),
    "Objects & vehicles": (
        "objects_and_vehicles_lwf_timed_tegrastats.log",
        "objects_and_vehicles_lwf_idle_tegrastats.log",
    ),
    # MoE gating network: training and matching idle baseline logs.
    "Gating network": (
        "gate_timed_tegrastats.log",
        "gate_idle_tegrastats.log",
    ),
    # MoE assembly / construction, measured separately from its inference.
    "MoE construction": (
        "moe_pipeline_timed_tegrastats.log",
        "moe_pipeline_idle_tegrastats.log",
    ),
    "MoE inference": (
        "moe_inference_timed_tegrastats.log",
        "moe_inference_idle_tegrastats.log",
    ),
}

# The original plot/CSV schema calls active workload measurements "training".
# Chart labels distinguish construction and inference correctly.
WORKLOAD_LABELS = {
    "MoE construction": "MoE construction",
    "MoE inference": "MoE inference",
}
OVERVIEW_FILENAMES = {
    "Gating network": "gating_training_overview.png",
    "MoE construction": "moe_construction_overview.png",
    "MoE inference": "moe_inference_overview.png",
}
WORKLOAD_ONLY_MODELS = set(OVERVIEW_FILENAMES)


# Per-experience gate analysis. Prefer the matching gate profiler summary.json;
# set this to its full path if automatic discovery does not find it.
# e.g. GATE_PROFILER_SUMMARY = Path(r"C:\\...\\profiler_out_gate_training_per_experience_jetson\\summary.json")
GATE_PROFILER_SUMMARY = None

# Exact windows from the gate-training profile previously supplied (13 Nov 2026).
# They are a FALLBACK, never applied to a log from another time/date. For a new
# gate run, supply its summary.json (or edit these timestamps to match the run).
GATE_KNOWN_EXPERIENCE_WINDOWS = {
    "experience_0": ("2026-11-13 19:00:43.746", "2026-11-13 19:03:25.145"),
    "experience_1": ("2026-11-13 19:03:26.175", "2026-11-13 19:06:37.567"),
    "final_experience": ("2026-11-13 19:06:38.640", "2026-11-13 19:09:50.592"),
}
GATE_EXPERIENCE_ORDER = ("experience_0", "experience_1", "final_experience")
GATE_MIN_SAMPLES_PER_EXPERIENCE = 2

MAKE_PLOTS = True
MAX_CONTINUOUS_GAP_SECONDS = 10.0  # Split monitoring sessions at gaps larger than this
DATE_FORMAT = "%m-%d-%Y %H:%M:%S"  # Confirmed format of the uploaded training logs

TIMESTAMP_RE = re.compile(r"\b\d{2}-\d{2}-\d{4}\s+\d{2}:\d{2}:\d{2}\b")
RAM_RE = re.compile(r"\bRAM\s+(\d+)/(\d+)MB(?:\s+\(lfb\s+(\d+)x(\d+)MB\))?", re.I)
SWAP_RE = re.compile(r"\bSWAP\s+(\d+)/(\d+)MB(?:\s+\(cached\s+(\d+)MB\))?", re.I)
CPU_RE = re.compile(r"\bCPU\s*\[([^\]]*)\]", re.I)
CPU_CORE_RE = re.compile(r"(?P<util>[\d.]+)%@(?P<clock>[\d.]+)")
TEMP_RE = re.compile(r"\b([a-z][a-z0-9_]*)@([\d.]+)C\b", re.I)
POWER_RE = re.compile(r"\b([A-Z][A-Z0-9_]*)\s+([\d.]+)mW(?:/([\d.]+)mW)?\b")
PERCENT_FREQ_RE = re.compile(
    r"\b([A-Z][A-Z0-9_]*(?:_FREQ)?)\s+([\d.]+)%(?:@([\d.]+))?"
)
EXTRA_MEM_RE = re.compile(r"\b([A-Z][A-Z0-9_]*)\s+(\d+)/(\d+)(kB|MB|GB)\b")

# These are metadata or source location, not measured resource metrics.
NON_METRIC_COLS = {"line_number", "timestamp", "elapsed_seconds", "raw_line", "unparsed_text"}


def resolve_log_paths(model: str, train_filename: str, idle_filename: str) -> tuple[Path, Path]:
    """Find a gating-network log even if its filename differs from defaults.

    Explicit filenames take priority. Otherwise accept a uniquely identifiable
    *gating/gate* tegrastats log of the correct type (training vs idle).
    Ambiguous matches are never silently selected.
    """
    training_path, idle_path = BASE / train_filename, BASE / idle_filename

    # Accept the user's idle names with or without the optional .log extension.
    # Never guess another unrelated monitoring log.
    def allow_no_extension(path: Path) -> Path:
        if not path.is_file() and path.suffix.lower() == ".log":
            without_extension = path.with_suffix("")
            if without_extension.is_file():
                print(f"Found log without .log extension: {without_extension.name}")
                return without_extension
        return path

    training_path = allow_no_extension(training_path)
    idle_path = allow_no_extension(idle_path)
    if model != "Gating network":
        return training_path, idle_path

    candidates = [p for p in BASE.glob("*.log") if
                  ("gating" in p.name.lower() or "gate" in p.name.lower())
                  and "tegrastats" in p.name.lower()]

    def resolve(current: Path, want_idle: bool) -> Path:
        if current.is_file():
            return current
        matches = [p for p in candidates
                   if ("idle" in p.stem.lower()) == want_idle]
        if len(matches) == 1:
            print(f"Found gating-network {'idle' if want_idle else 'training'} log: "
                  f"{matches[0].name}")
            return matches[0]
        if len(matches) > 1:
            names = ", ".join(sorted(p.name for p in matches))
            print(f"Multiple possible gating-network "
                  f"{'idle' if want_idle else 'training'} logs: {names}. "
                  f"Specify the correct name under LOG_PAIRS['Gating network'].")
        return current

    return resolve(training_path, False), resolve(idle_path, True)


def pretty(name: str) -> str:
    return name.replace("_", " ")


def metric_unit(name: str) -> str:
    if name.endswith("_pct"):
        return "%"
    if name.endswith("_mb"):
        return "MB"
    if name.endswith("_kb"):
        return "kB"
    if name.endswith("_gb"):
        return "GB"
    if name.endswith("_mhz"):
        return "MHz"
    if name.endswith("_c"):
        return "degrees C"
    if name.endswith("_w"):
        return "W"
    if name.endswith("_core_equivalents"):
        return "fully used CPU cores"
    return "count / state"


def parse_log(path: Path) -> tuple[pd.DataFrame, dict]:
    rows: list[dict] = []
    line_count = comments = empty = skipped = 0
    parse_warnings: list[str] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        line_count += 1
        line = raw.strip()
        if not line:
            empty += 1
            continue
        if line.startswith("#"):
            comments += 1
            continue

        stamp = TIMESTAMP_RE.search(line)
        # Tegrastats data lines have a timestamp and at least one hardware field.
        if not stamp:
            skipped += 1
            parse_warnings.append(f"Line {line_number}: no timestamp; skipped: {line[:100]}")
            continue
        try:
            timestamp = datetime.strptime(stamp.group(), DATE_FORMAT)
        except ValueError:
            skipped += 1
            parse_warnings.append(f"Line {line_number}: timestamp cannot be parsed: {stamp.group()}")
            continue

        row: dict = {"line_number": line_number, "timestamp": timestamp, "raw_line": line}
        covered = [False] * len(line)

        def mark(match: re.Match) -> None:
            for pos in range(*match.span()):
                covered[pos] = True

        mark(stamp)
        m = RAM_RE.search(line)
        if m:
            mark(m)
            used, total = int(m.group(1)), int(m.group(2))
            row.update(ram_used_mb=used, ram_total_mb=total,
                       ram_used_pct=100 * used / total if total else float("nan"),
                       ram_free_mb=total-used)
            if m.group(3) is not None:
                row["ram_lfb_count"] = int(m.group(3))
                row["ram_lfb_block_mb"] = int(m.group(4))

        m = SWAP_RE.search(line)
        if m:
            mark(m)
            used, total = int(m.group(1)), int(m.group(2))
            row.update(swap_used_mb=used, swap_total_mb=total,
                       swap_used_pct=100 * used / total if total else float("nan"))
            if m.group(3) is not None:
                row["swap_cached_mb"] = int(m.group(3))

        m = CPU_RE.search(line)
        if m:
            mark(m)
            cores = [item.strip() for item in m.group(1).split(",") if item.strip()]
            util_sum = 0.0
            online_clocks = []
            online_count = 0
            for i, token in enumerate(cores):
                prefix = f"cpu_core_{i:02d}"
                if token.lower() == "off":
                    row[prefix + "_online"] = 0
                    row[prefix + "_util_pct"] = 0.0  # Offline cores have no active utilization
                else:
                    cm = CPU_CORE_RE.fullmatch(token)
                    if cm:
                        util = float(cm.group("util"))
                        clock = float(cm.group("clock"))
                        row[prefix + "_online"] = 1
                        row[prefix + "_util_pct"] = util
                        row[prefix + "_clock_mhz"] = clock
                        util_sum += util
                        online_clocks.append(clock)
                        online_count += 1
                    else:
                        parse_warnings.append(f"Line {line_number}: unknown CPU core value: {token}")
            if cores:
                row["cpu_total_cores"] = len(cores)
                row["cpu_online_cores"] = online_count
                row["cpu_mean_all_cores_util_pct"] = util_sum / len(cores)
                row["cpu_core_equivalents"] = util_sum / 100.0
                row["cpu_mean_online_clock_mhz"] = (
                    sum(online_clocks) / len(online_clocks) if online_clocks else float("nan")
                )

        for m in TEMP_RE.finditer(line):
            mark(m)
            row[f"temp_{m.group(1).lower()}_c"] = float(m.group(2))

        for m in POWER_RE.finditer(line):
            mark(m)
            rail = m.group(1).lower()
            row[f"power_{rail}_instant_w"] = float(m.group(2)) / 1000.0
            if m.group(3) is not None:
                row[f"power_{rail}_reported_running_avg_w"] = float(m.group(3)) / 1000.0

        for m in PERCENT_FREQ_RE.finditer(line):
            mark(m)
            engine = m.group(1).lower()
            if engine == "gr3d_freq":
                row["gpu_util_pct"] = float(m.group(2))
                if m.group(3) is not None:
                    row["gpu_clock_mhz"] = float(m.group(3))
            else:
                row[f"{engine}_util_pct"] = float(m.group(2))
                if m.group(3) is not None:
                    row[f"{engine}_clock_mhz"] = float(m.group(3))

        # Other memory pools (if present on other Jetson firmware versions).
        for m in EXTRA_MEM_RE.finditer(line):
            if not any(covered[m.start():m.end()]):
                mark(m)
                field, used, total, unit = m.group(1).lower(), float(m.group(2)), float(m.group(3)), m.group(4).lower()
                row[f"{field}_used_{unit}"] = used
                row[f"{field}_total_{unit}"] = total

        # Keep unfamiliar fields visible instead of silently claiming complete coverage.
        residue = "".join(ch if not hit else " " for ch, hit in zip(line, covered))
        row["unparsed_text"] = " ".join(residue.split())
        rows.append(row)

    info = {"path": str(path), "total_lines": line_count, "commented_lines": comments,
            "empty_lines": empty, "skipped_lines": skipped, "valid_samples": len(rows),
            "warnings": parse_warnings}
    if not rows:
        return pd.DataFrame(), info
    # Preserve original log order. Sorting by timestamp can hide a clock reset or
    # appended recording, so session detection must operate in file order.
    df = pd.DataFrame(rows).sort_values("line_number").reset_index(drop=True)
    df["elapsed_seconds"] = (df["timestamp"] - df["timestamp"].iloc[0]).dt.total_seconds()
    return df, info


def discontinuities(df: pd.DataFrame) -> list[tuple[int, float]]:
    if df.empty:
        return []
    dt = df["timestamp"].diff().dt.total_seconds()
    # A negative timestamp will not occur after sort; if source ordering changes,
    # detect that separately from the original line numbers.
    gaps = [(int(i), float(value)) for i, value in dt.items()
            if pd.notna(value) and value > MAX_CONTINUOUS_GAP_SECONDS]
    return gaps


def split_monitoring_sessions(df: pd.DataFrame) -> tuple[list[pd.DataFrame], list[dict]]:
    """Split only *uncommented* samples into continuous recording sessions.

    A large timestamp gap or backwards clock jump marks a new recording.
    We retain the original file line numbers and reset the elapsed-time axis
    for each session. This prevents one execution's data mixing with another's.
    """
    if df.empty:
        return [], []
    ordered = df.sort_values("line_number").reset_index(drop=True)
    deltas = ordered["timestamp"].diff().dt.total_seconds()
    boundaries = [0]
    for index, gap in enumerate(deltas.iloc[1:], start=1):
        if pd.notna(gap) and (gap > MAX_CONTINUOUS_GAP_SECONDS or gap < 0):
            boundaries.append(index)
    boundaries.append(len(ordered))

    sessions = []
    details = []
    for session_num, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:]), start=1):
        session = ordered.iloc[start:end].copy().reset_index(drop=True)
        session["elapsed_seconds"] = (
            session["timestamp"] - session["timestamp"].iloc[0]
        ).dt.total_seconds()
        sessions.append(session)
        details.append({
            "session": session_num,
            "first_file_line": int(session["line_number"].iloc[0]),
            "last_file_line": int(session["line_number"].iloc[-1]),
            "start_time": str(session["timestamp"].iloc[0]),
            "end_time": str(session["timestamp"].iloc[-1]),
            "sample_count": len(session),
            "duration_s": float(session["elapsed_seconds"].iloc[-1]),
        })
    return sessions, details


def measurements(df: pd.DataFrame) -> list[str]:
    return sorted(c for c in df.select_dtypes(include="number").columns
                  if c not in NON_METRIC_COLS)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in measurements(df):
        s = df[col].dropna()
        if s.empty:
            continue
        rows.append({"metric": col, "unit": metric_unit(col),
                     "samples": len(s), "mean": float(s.mean()),
                     "minimum": float(s.min()), "maximum": float(s.max()),
                     "first": float(s.iloc[0]), "last": float(s.iloc[-1]),
                     "std_dev": float(s.std(ddof=0))})
    return pd.DataFrame(rows).set_index("metric") if rows else pd.DataFrame()


def subtract_metrics(training: pd.DataFrame, idle: pd.DataFrame) -> pd.DataFrame:
    joined = training.add_prefix("training_").join(idle.add_prefix("idle_"), how="outer")
    joined.index.name = "metric"
    joined["unit"] = joined["training_unit"].combine_first(joined["idle_unit"])
    joined["delta_mean_training_minus_idle"] = joined["training_mean"] - joined["idle_mean"]
    joined["delta_peak_training_minus_idle"] = joined["training_maximum"] - joined["idle_maximum"]
    joined["delta_minimum_training_minus_idle"] = joined["training_minimum"] - joined["idle_minimum"]
    joined["metric_present_in_both"] = joined["training_mean"].notna() & joined["idle_mean"].notna()
    joined["interpretation"] = [interpret_metric(c) for c in joined.index]
    preferred = ["unit", "training_mean", "idle_mean", "delta_mean_training_minus_idle",
                 "training_maximum", "idle_maximum", "delta_peak_training_minus_idle",
                 "training_minimum", "idle_minimum", "delta_minimum_training_minus_idle",
                 "training_samples", "idle_samples", "metric_present_in_both", "interpretation"]
    return joined[preferred + [c for c in joined.columns if c not in preferred]]


def interpret_metric(name: str) -> str:
    if name.endswith("_total_mb") or name.endswith("_total_kb") or name.endswith("_total_gb"):
        return "Device capacity; NOT resources consumed"
    if "_reported_running_avg_" in name:
        return "Reported running average; NOT a separate power rail or instantaneous reading"
    if name.startswith("power_") and name.endswith("_instant_w"):
        return "Incremental average power; use for baseline-adjusted energy estimate"
    if name.startswith("temp_"):
        return "Temperature rise/change, NOT power consumption"
    if name.endswith("_clock_mhz"):
        return "Difference in operating clock, NOT CPU/GPU utilization"
    if name.endswith("_online") or name == "cpu_online_cores":
        return "Core availability difference, NOT consumption"
    if name.startswith("ram_lfb_"):
        return "Memory fragmentation diagnostic, NOT memory consumed"
    if name.endswith("_pct"):
        return "Utilization difference measured in percentage points"
    return "Difference in system-level measurement (training minus idle)"


def integrate_power(df: pd.DataFrame, metric: str) -> float | None:
    """Trapezoidal energy in joules, only for a complete continuously sampled power rail."""
    if metric not in df or len(df) < 2 or df[metric].isna().any():
        return None
    dt = df["elapsed_seconds"].diff().iloc[1:].tolist()
    if any(d < 0 or d > MAX_CONTINUOUS_GAP_SECONDS for d in dt):
        return None
    power = df[metric].tolist()
    return float(sum((power[i] + power[i-1]) * 0.5 * dt[i-1]
                     for i in range(1, len(power))))


def energy_comparison(training: pd.DataFrame, idle: pd.DataFrame) -> pd.DataFrame:
    train_duration = float(training["elapsed_seconds"].iloc[-1])
    idle_duration = float(idle["elapsed_seconds"].iloc[-1])
    rows = []
    power_metrics = sorted(c for c in set(measurements(training)) & set(measurements(idle))
                           if c.startswith("power_") and c.endswith("_instant_w"))
    for metric in power_metrics:
        e_train = integrate_power(training, metric)
        e_idle = integrate_power(idle, metric)
        if e_train is None or e_idle is None or idle_duration <= 0:
            continue
        idle_mean_w = e_idle / idle_duration
        train_mean_w = e_train / train_duration if train_duration > 0 else float("nan")
        baseline_for_train_j = idle_mean_w * train_duration
        rows.append({
            "power_rail": metric,
            "idle_duration_s": idle_duration,
            "training_duration_s": train_duration,
            "idle_time_weighted_mean_w": idle_mean_w,
            "training_time_weighted_mean_w": train_mean_w,
            "incremental_mean_power_w": train_mean_w - idle_mean_w,
            "idle_measured_energy_j": e_idle,
            "training_measured_energy_j": e_train,
            "idle_energy_equivalent_to_training_duration_j": baseline_for_train_j,
            "estimated_incremental_energy_j": e_train - baseline_for_train_j,
        })
    return pd.DataFrame(rows)


def text_table(df: pd.DataFrame, columns: list[str], limit: int | None = None) -> str:
    if df.empty:
        return "(no metrics)"
    x = df.reset_index()[columns].copy()
    for col in x.select_dtypes(include="number").columns:
        if col == "samples":
            x[col] = x[col].map(lambda v: f"{int(v):,}" if pd.notna(v) else "N/A")
        else:
            x[col] = x[col].map(lambda v: f"{v:,.3f}" if pd.notna(v) else "N/A")
    return x.to_string(index=False, max_rows=limit)


def make_plots(training: pd.DataFrame, idle: pd.DataFrame, folder: Path,
               active_label: str = "Training") -> int:
    folder.mkdir(parents=True, exist_ok=True)
    count = 0
    for metric in sorted(set(measurements(training)) | set(measurements(idle))):
        fig, ax = plt.subplots(figsize=(10, 4))
        drawn = False
        for label, df in (("Idle baseline", idle), (active_label, training)):
            if metric in df and df[metric].notna().any():
                ax.plot(df["elapsed_seconds"] / 60, df[metric],
                        label=label, linewidth=1, alpha=0.85)
                drawn = True
        if drawn:
            ax.set(title=pretty(metric), xlabel="Minutes from this session's start",
                   ylabel=metric_unit(metric))
            ax.legend()
            ax.grid(alpha=0.2)
            fig.tight_layout()
            fig.savefig(folder / f"{metric}.png", dpi=120)
            count += 1
        plt.close(fig)
    return count


def plot_training_minus_idle(csv_path: Path, output_path: Path,
                             active_label: str = "Training") -> bool:
    """Plot the summary deltas saved in training_minus_idle_metrics.csv.

    A single figure contains one panel per unit so, for example, megabytes
    are never plotted on the same numerical axis as watts or degrees Celsius.
    Only individual CPU/GPU core measurements are excluded; aggregate CPU/GPU
    metrics are retained. Each panel shows training-minus-idle differences
    for the mean, maximum and minimum of the recorded metric.
    """
    comparison = pd.read_csv(csv_path)
    required = {
        "metric", "unit", "delta_mean_training_minus_idle",
        "delta_peak_training_minus_idle", "delta_minimum_training_minus_idle",
    }
    missing = required - set(comparison.columns)
    if missing:
        print(f"Cannot create delta plot: {csv_path} is missing {sorted(missing)}")
        return False

    # The source CSV retains per-core data; exclude only individual core IDs
    # (e.g. cpu_core_00_util_pct). Keep aggregate cpu_core_equivalents.
    per_core = comparison["metric"].astype(str).str.match(
        r"^(?:cpu|gpu)_core_\d+(?:_|$)"
    )
    comparison = comparison.loc[~per_core].copy()

    delta_columns = {
        "delta_mean_training_minus_idle": "Mean",
        "delta_peak_training_minus_idle": "Maximum",
        "delta_minimum_training_minus_idle": "Minimum",
    }
    for col in delta_columns:
        comparison[col] = pd.to_numeric(comparison[col], errors="coerce")
    comparison = comparison.dropna(subset=list(delta_columns), how="all")
    if comparison.empty:
        print(f"No comparable non-per-core metrics to plot in {csv_path}")
        return False

    # Keep units independent. Order groups by their first appearance in the CSV.
    comparison["unit"] = comparison["unit"].fillna("unit unspecified")
    groups = list(comparison.groupby("unit", sort=False))
    heights = [max(2.2, 0.48 * len(group) + 1.1) for _, group in groups]
    figure_height = sum(heights) + 1.1
    fig, axes = plt.subplots(
        len(groups), 1, figsize=(13.5, figure_height),
        gridspec_kw={"height_ratios": heights}, squeeze=False,
    )
    offsets = (-0.22, 0.0, 0.22)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"][:3]
    try:
        for ax, (unit, group) in zip(axes.flat, groups):
            group = group.iloc[::-1]  # first CSV metric appears at the top
            y_positions = list(range(len(group)))
            for offset, (column, label), color in zip(
                offsets, delta_columns.items(), colors
            ):
                values = group[column].tolist()
                ax.barh(
                    [position + offset for position in y_positions], values,
                    height=0.20, label=f"{label} difference", color=color,
                )
            ax.set_yticks(y_positions)
            ax.set_yticklabels([pretty(metric) for metric in group["metric"]], fontsize=9)
            ax.set_xlabel(f"{active_label} minus idle ({unit})")
            ax.set_title(f"{unit} — {len(group)} metrics", loc="left", fontsize=11)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.grid(axis="x", alpha=0.25)
            ax.set_axisbelow(True)
            ax.margins(x=0.08, y=0.14)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.54, 0.977))
        fig.suptitle(f"{active_label} − idle baseline: metric differences", fontsize=15, y=0.997)
        fig.text(
            0.5, 0.006,
            "Each bar subtracts the corresponding idle statistic. "
            f"Maximum difference = maximum({active_label.lower()}) − maximum(idle), "
            "NOT the maximum of paired differences. "
            "Device capacities and temperature/clock changes are not resource consumption.",
            ha="center", va="bottom", fontsize=9,
        )
        fig.tight_layout(rect=(0.03, 0.022, 0.99, 0.961), h_pad=2.0)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
        return True
    finally:
        plt.close(fig)



def plot_selected_training_minus_idle(csv_path: Path, output_path: Path,
                                      active_label: str = "Training") -> bool:
    """Create an additional, focused figure from training_minus_idle_metrics.csv.

    Keep the existing all-metrics delta plot unchanged. This figure includes
    GPU utilization, system RAM usage, GPU temperature, VDD_GPU_SOC power,
    and *all* other RAM and SWAP fields found in the comparison CSV.
    Separate panels are used when metrics have different units.
    """
    comparison = pd.read_csv(csv_path)
    required = {
        "metric", "unit", "delta_mean_training_minus_idle",
        "delta_peak_training_minus_idle", "delta_minimum_training_minus_idle",
    }
    missing = required - set(comparison.columns)
    if missing:
        print(f"Cannot create selected delta plot: {csv_path} is missing {sorted(missing)}")
        return False

    delta_columns = {
        "delta_mean_training_minus_idle": "Mean difference",
        "delta_peak_training_minus_idle": "Maximum difference",
        "delta_minimum_training_minus_idle": "Minimum difference",
    }
    for column in delta_columns:
        comparison[column] = pd.to_numeric(comparison[column], errors="coerce")
    # Never treat a one-sided metric as a measured training-minus-idle delta.
    comparison = comparison.dropna(subset=list(delta_columns), how="all").copy()
    if "metric_present_in_both" in comparison.columns:
        comparison = comparison.loc[
            comparison["metric_present_in_both"].astype(str).str.lower().eq("true")
        ]
    if comparison.empty:
        print(f"No comparable selected metrics to plot in {csv_path}")
        return False

    # The first four categories mirror the original interpretation report.
    # Other RAM fields are kept in RAM DETAILS without duplicating ram_used_mb.
    # Selecting RAM/SWAP by prefix also retains any new fields parsed in future.
    categories = [
        ("GPU UTILIZATION", lambda m: m == "gpu_util_pct"),
        ("SYSTEM RAM USAGE", lambda m: m == "ram_used_mb"),
        ("GPU TEMPERATURE", lambda m: m == "temp_gpu_c"),
        ("GPU + SOC POWER RAIL", lambda m: m.startswith("power_vdd_gpu_soc_")),
        ("OTHER RAM MEASUREMENTS", lambda m: m.startswith("ram_") and m != "ram_used_mb"),
        ("SWAP MEASUREMENTS", lambda m: m.startswith("swap_")),
    ]
    display_names = {
        "gpu_util_pct": "GPU utilization",
        "ram_used_mb": "System RAM used",
        "temp_gpu_c": "GPU temperature",
        "power_vdd_gpu_soc_instant_w": "GPU + SoC instantaneous power",
        "power_vdd_gpu_soc_reported_running_avg_w": "GPU + SoC reported running average",
        "ram_used_pct": "RAM used percentage",
        "ram_free_mb": "RAM free",
        "ram_total_mb": "Total RAM capacity",
        "ram_lfb_count": "Largest free block count",
        "ram_lfb_block_mb": "Largest free block size",
        "swap_used_mb": "SWAP used",
        "swap_total_mb": "Total SWAP capacity",
        "swap_used_pct": "SWAP used percentage",
        "swap_cached_mb": "SWAP cached",
    }

    panels = []
    for category, include in categories:
        selected = comparison.loc[comparison["metric"].astype(str).map(include)].copy()
        if selected.empty:
            continue
        # A separate axis per unit prevents MB, W, %, etc. being mixed.
        for unit, group in selected.groupby("unit", sort=False, dropna=False):
            group = group.copy()
            group["display_name"] = group["metric"].map(
                lambda m: display_names.get(m, pretty(m))
            )
            panels.append((category, str(unit), group))

    if not panels:
        print(f"No requested GPU/RAM/temperature/power/SWAP metrics found in {csv_path}")
        return False

    heights = [max(2.2, 0.47 * len(group) + 1.4) for _, _, group in panels]
    fig, axes = plt.subplots(
        len(panels), 1, figsize=(13.5, sum(heights) + 1.4),
        gridspec_kw={"height_ratios": heights}, squeeze=False,
    )
    offsets = (-0.23, 0.0, 0.23)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"][:3]
    try:
        for ax, (category, unit, group) in zip(axes.flat, panels):
            group = group.iloc[::-1]  # first listed metric is displayed at top
            y_positions = list(range(len(group)))
            for offset, (column, label), color in zip(
                offsets, delta_columns.items(), colors
            ):
                ax.barh(
                    [y + offset for y in y_positions], group[column].tolist(),
                    height=0.20, label=label, color=color,
                )
            ax.set_yticks(y_positions)
            ax.set_yticklabels(group["display_name"].tolist(), fontsize=9)
            ax.set_xlabel(f"{active_label} minus idle ({unit})")
            ax.set_title(f"{category} — {unit}", loc="left", fontsize=11)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.grid(axis="x", alpha=0.25)
            ax.set_axisbelow(True)
            ax.margins(x=0.10, y=0.18)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3,
                   bbox_to_anchor=(0.53, 0.973))
        fig.suptitle(f"{active_label} minus idle: selected resource metrics", y=0.998, fontsize=15)
        fig.text(
            0.5, 0.005,
            f"Deltas are {active_label.lower()} statistic minus idle statistic (mean / maximum / minimum). "
            "Maximum delta is NOT a paired peak. "
            "Temperatures and capacity fields are not resources consumed.",
            ha="center", va="bottom", fontsize=9,
        )
        fig.tight_layout(rect=(0.03, 0.022, 0.99, 0.956), h_pad=2.1)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
        return True
    finally:
        plt.close(fig)




def plot_selected_training_vs_idle(csv_path: Path, output_path: Path,
                                   active_label: str = "Training") -> bool:
    """Plot paired TRAINING and IDLE bars for the selected resource metrics.

    Uses the absolute mean, maximum and minimum columns already stored in
    training_minus_idle_metrics.csv, not the subtracted delta columns.
    Each of the three statistic columns contains a Training/Idle bar pair.
    Keep units and resource categories separate, as in the selected-delta plot.
    """
    comparison = pd.read_csv(csv_path)
    required = {"metric", "unit", "training_mean", "idle_mean",
                "training_maximum", "idle_maximum", "training_minimum", "idle_minimum"}
    missing = required - set(comparison.columns)
    if missing:
        print(f"Cannot create selected training-vs-idle plot: {csv_path} "
              f"is missing {sorted(missing)}")
        return False

    columns = {
        "Mean": ("training_mean", "idle_mean"),
        "Maximum": ("training_maximum", "idle_maximum"),
        "Minimum": ("training_minimum", "idle_minimum"),
    }
    for training_col, idle_col in columns.values():
        comparison[training_col] = pd.to_numeric(comparison[training_col], errors="coerce")
        comparison[idle_col] = pd.to_numeric(comparison[idle_col], errors="coerce")
    # Do not plot single-sided measurements as if they were comparisons.
    comparison = comparison.dropna(subset=["training_mean", "idle_mean"]).copy()
    if "metric_present_in_both" in comparison.columns:
        comparison = comparison.loc[
            comparison["metric_present_in_both"].astype(str).str.lower().eq("true")
        ]
    if comparison.empty:
        print(f"No paired training/idle metrics to plot in {csv_path}")
        return False

    # Exactly the same metric selection as plot_selected_training_minus_idle.
    # Per-core measurements are not included in any of these categories.
    categories = [
        ("GPU UTILIZATION", lambda m: m == "gpu_util_pct"),
        ("SYSTEM RAM USAGE", lambda m: m == "ram_used_mb"),
        ("GPU TEMPERATURE", lambda m: m == "temp_gpu_c"),
        ("GPU + SOC POWER RAIL", lambda m: m.startswith("power_vdd_gpu_soc_")),
        ("OTHER RAM MEASUREMENTS", lambda m: m.startswith("ram_") and m != "ram_used_mb"),
        ("SWAP MEASUREMENTS", lambda m: m.startswith("swap_")),
    ]
    display_names = {
        "gpu_util_pct": "GPU utilization",
        "ram_used_mb": "System RAM used",
        "temp_gpu_c": "GPU temperature",
        "power_vdd_gpu_soc_instant_w": "GPU + SoC instantaneous power",
        "power_vdd_gpu_soc_reported_running_avg_w": "GPU + SoC reported running average",
        "ram_used_pct": "RAM used percentage",
        "ram_free_mb": "RAM free",
        "ram_total_mb": "Total RAM capacity",
        "ram_lfb_count": "Largest free block count",
        "ram_lfb_block_mb": "Largest free block size",
        "swap_used_mb": "SWAP used",
        "swap_total_mb": "Total SWAP capacity",
        "swap_used_pct": "SWAP used percentage",
        "swap_cached_mb": "SWAP cached",
    }
    panels = []
    for category, include in categories:
        selected = comparison.loc[comparison["metric"].astype(str).map(include)].copy()
        for unit, group in selected.groupby("unit", sort=False, dropna=False):
            group = group.copy()
            group["display_name"] = group["metric"].map(
                lambda m: display_names.get(m, pretty(m))
            )
            panels.append((category, str(unit), group))
    if not panels:
        print(f"No requested selected metrics found in {csv_path}")
        return False

    # Rows are metric categories/units. Columns show mean, max, and min; each
    # metric has exactly TWO adjacent bars, in matching units.
    heights = [max(2.45, 0.70 * len(group) + 1.25) for _, _, group in panels]
    fig, axes = plt.subplots(
        len(panels), 3,
        figsize=(22, sum(heights) + 1.5),
        gridspec_kw={"height_ratios": heights},
        squeeze=False,
    )
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"][:2]
    try:
        for row_index, (category, unit, group) in enumerate(panels):
            # Reverse for the first listed metric to appear at the top.
            group = group.iloc[::-1]
            ys = list(range(len(group)))
            for col_index, (statistic, (training_col, idle_col)) in enumerate(columns.items()):
                ax = axes[row_index, col_index]
                t_values = group[training_col].to_numpy(dtype=float)
                i_values = group[idle_col].to_numpy(dtype=float)
                positions_training = [y + 0.19 for y in ys]
                positions_idle = [y - 0.19 for y in ys]
                ax.barh(positions_training, t_values, height=0.35,
                        color=colors[0], label=active_label)
                ax.barh(positions_idle, i_values, height=0.35,
                        color=colors[1], label="Idle baseline")

                # Use the same axis scale within each panel; the bars encode
                # absolute magnitudes, NOT training-minus-idle differences.
                all_values = [v for v in (*t_values, *i_values) if pd.notna(v)]
                low = min([0.0, *all_values])
                high = max([0.0, *all_values])
                span = high - low or max(abs(high), 1.0)
                ax.set_xlim(low - 0.06 * span, high + 0.23 * span)

                # Annotate each bar to keep small but real differences readable
                # when capacities (e.g. total RAM) dominate the axis scale.
                x_offset = 0.013 * span
                for positions, values in ((positions_training, t_values),
                                          (positions_idle, i_values)):
                    for y, v in zip(positions, values):
                        if pd.notna(v):
                            ax.text(v + (x_offset if v >= 0 else -x_offset), y,
                                    f"{v:,.2f}", va="center", fontsize=7.8,
                                    ha="left" if v >= 0 else "right")

                ax.set_yticks(ys)
                if col_index == 0:
                    ax.set_yticklabels(group["display_name"].tolist(), fontsize=9)
                else:
                    ax.set_yticklabels([])
                ax.set_title(f"{category} — {statistic} ({unit})",
                             loc="left", fontsize=10.3)
                ax.set_xlabel(unit)
                ax.axvline(0, color="black", linewidth=0.7)
                ax.grid(axis="x", alpha=0.22)
                ax.set_axisbelow(True)
                ax.margins(y=0.2)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=2, loc="upper center",
                   bbox_to_anchor=(0.53, 0.980))
        fig.suptitle(f"Selected resource metrics: {active_label} versus idle baseline",
                     y=0.999, fontsize=16)
        fig.text(
            0.5, 0.005,
            "Absolute measurements (not subtracted). Each pair compares the same statistic. "
            "Temperatures and RAM/SWAP capacity are measurements, not resources consumed. "
            "Running-average power is not an additional rail.",
            ha="center", va="bottom", fontsize=9,
        )
        fig.tight_layout(rect=(0.04, 0.025, 0.995, 0.957), h_pad=1.95, w_pad=1.8)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
        return True
    finally:
        plt.close(fig)



def plot_all_training_vs_idle(csv_path: Path, output_path: Path,
                              active_label: str = "Training") -> bool:
    """Plot paired TRAINING and IDLE bars for *all* comparable metrics.

    This complements the selected-metrics paired-bar plot. The values are the
    original training and idle statistics from training_minus_idle_metrics.csv,
    not the baseline-subtracted deltas. Metrics are grouped by unit so unlike
    units do not share an axis. Every metric present in both logs is included,
    including per-core CPU measurements.
    """
    comparison = pd.read_csv(csv_path)
    required = {"metric", "unit", "training_mean", "idle_mean",
                "training_maximum", "idle_maximum", "training_minimum", "idle_minimum"}
    missing = required - set(comparison.columns)
    if missing:
        print(f"Cannot create all-metrics training-vs-idle plot: {csv_path} "
              f"is missing {sorted(missing)}")
        return False

    columns = {
        "Mean": ("training_mean", "idle_mean"),
        "Maximum": ("training_maximum", "idle_maximum"),
        "Minimum": ("training_minimum", "idle_minimum"),
    }
    for training_col, idle_col in columns.values():
        comparison[training_col] = pd.to_numeric(comparison[training_col], errors="coerce")
        comparison[idle_col] = pd.to_numeric(comparison[idle_col], errors="coerce")

    # Plot only metrics that were measured in both logs and have at least one
    # pair of comparable values.
    comparison = comparison.dropna(
        subset=["training_mean", "idle_mean", "training_maximum", "idle_maximum",
                "training_minimum", "idle_minimum"],
        how="all",
    ).copy()
    if "metric_present_in_both" in comparison.columns:
        comparison = comparison.loc[
            comparison["metric_present_in_both"].astype(str).str.lower().eq("true")
        ]
    # Require at least a mean pair; the mean is the primary comparison.
    comparison = comparison.dropna(subset=["training_mean", "idle_mean"], how="any")
    if comparison.empty:
        print(f"No paired all-metrics training/idle values to plot in {csv_path}")
        return False

    comparison["unit"] = comparison["unit"].fillna("unit unspecified")
    panels = []
    for unit, group in comparison.groupby("unit", sort=False, dropna=False):
        group = group.copy()
        group["display_name"] = group["metric"].map(pretty)
        panels.append((str(unit), group))
    if not panels:
        print(f"No all-metrics training-vs-idle panels could be built from {csv_path}")
        return False

    heights = [max(2.45, 0.34 * len(group) + 1.45) for _, group in panels]
    fig, axes = plt.subplots(
        len(panels), 3,
        figsize=(22, sum(heights) + 1.6),
        gridspec_kw={"height_ratios": heights},
        squeeze=False,
    )
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"][:2]
    try:
        for row_index, (unit, group) in enumerate(panels):
            group = group.iloc[::-1]  # first CSV metric appears at the top
            ys = list(range(len(group)))
            for col_index, (statistic, (training_col, idle_col)) in enumerate(columns.items()):
                ax = axes[row_index, col_index]
                t_values = group[training_col].to_numpy(dtype=float)
                i_values = group[idle_col].to_numpy(dtype=float)
                positions_training = [y + 0.19 for y in ys]
                positions_idle = [y - 0.19 for y in ys]
                ax.barh(positions_training, t_values, height=0.35,
                        color=colors[0], label=active_label)
                ax.barh(positions_idle, i_values, height=0.35,
                        color=colors[1], label="Idle baseline")

                all_values = [v for v in (*t_values, *i_values) if pd.notna(v)]
                low = min([0.0, *all_values])
                high = max([0.0, *all_values])
                span = high - low or max(abs(high), 1.0)
                ax.set_xlim(low - 0.06 * span, high + 0.23 * span)

                x_offset = 0.013 * span
                for positions, values in ((positions_training, t_values),
                                          (positions_idle, i_values)):
                    for y, v in zip(positions, values):
                        if pd.notna(v):
                            ax.text(v + (x_offset if v >= 0 else -x_offset), y,
                                    f"{v:,.2f}", va="center", fontsize=7.2,
                                    ha="left" if v >= 0 else "right")

                ax.set_yticks(ys)
                if col_index == 0:
                    ax.set_yticklabels(group["display_name"].tolist(), fontsize=8.6)
                else:
                    ax.set_yticklabels([])
                ax.set_title(f"All metrics — {statistic} ({unit})",
                             loc="left", fontsize=10.2)
                ax.set_xlabel(unit)
                ax.axvline(0, color="black", linewidth=0.7)
                ax.grid(axis="x", alpha=0.22)
                ax.set_axisbelow(True)
                ax.margins(y=0.2)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=2, loc="upper center",
                   bbox_to_anchor=(0.53, 0.982))
        fig.suptitle(f"All comparable metrics: {active_label} versus idle baseline",
                     y=0.999, fontsize=16)
        fig.text(
            0.5, 0.005,
            "Absolute measurements (not subtracted). Every metric present in both logs is included. "
            "Panels are split by unit. Capacity, temperature, clock, and running-average power fields "
            "are displayed for completeness and are not all direct 'resources consumed'.",
            ha="center", va="bottom", fontsize=9,
        )
        fig.tight_layout(rect=(0.04, 0.026, 0.995, 0.958), h_pad=1.95, w_pad=1.8)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
        return True
    finally:
        plt.close(fig)


def write_report(model: str, folder: Path, idle: pd.DataFrame, training: pd.DataFrame,
                 idle_info: dict, train_info: dict, idle_stats: pd.DataFrame,
                 train_stats: pd.DataFrame, comparison: pd.DataFrame, energy: pd.DataFrame,
                 active_label: str = "Training") -> str:
    idle_duration = float(idle["elapsed_seconds"].iloc[-1])
    train_duration = float(training["elapsed_seconds"].iloc[-1])
    duration_difference = train_duration - idle_duration
    lines = [f"{'=' * 72}", f"{model.upper()} — {'TRAINING' if active_label == 'Training' else 'RESOURCE USAGE'} VS IDLE BASELINE",
             f"{'=' * 72}", "",
             "MEASUREMENT COVERAGE",
             f"Idle:     {idle_info['valid_samples']} usable samples; "
             f"{idle_info['commented_lines']} commented; "
             f"{idle_info['skipped_lines']} skipped; duration {idle_duration:.1f} s",
             f"{active_label}: {train_info['valid_samples']} usable samples; "
             f"{train_info['commented_lines']} commented; "
             f"{train_info['skipped_lines']} skipped; duration {train_duration:.1f} s",
             f"{active_label} minus idle duration: {duration_difference:+.1f} s", ""]
    if abs(duration_difference) > max(5.0, train_duration * .05):
        lines += ["WARNING: Monitoring durations differ by more than 5 s or 5%. ",
                  "Energy comparisons normalize idle power to training duration.", ""]

    lines += ["1) IDLE BASELINE — ORIGINAL MEASURED VALUES", "" ,
              text_table(idle_stats, ["metric", "unit", "samples", "mean", "minimum", "maximum"]), "",
              f"2) {active_label.upper()} — ORIGINAL MEASURED VALUES", "",
              text_table(train_stats, ["metric", "unit", "samples", "mean", "minimum", "maximum"]), "",
              f"3) {active_label.upper()} MINUS IDLE — BASELINE ADJUSTMENT", "",
              "DELTA MEAN is the main estimate of incremental usage.",
              f"DELTA PEAK = peak {active_label.lower()} minus peak idle, not peak of paired differences.", "",
              text_table(comparison, ["metric", "unit", "idle_mean", "training_mean",
                                      "delta_mean_training_minus_idle", "idle_maximum", "training_maximum",
                                      "delta_peak_training_minus_idle"]), "",
              "4) POWER / ENERGY (INSTANTANEOUS POWER RAILS ONLY)", ""]
    if energy.empty:
        lines.append("Not enough continuous, timestamped power samples to estimate energy.")
    else:
        lines.append(text_table(energy, ["power_rail", "idle_time_weighted_mean_w",
                                         "training_time_weighted_mean_w", "incremental_mean_power_w",
                                         "idle_measured_energy_j", "training_measured_energy_j",
                                         "estimated_incremental_energy_j"]))
    lines += ["", "READING THE RESULTS:",
              f"- Positive {active_label.lower()}-minus-idle CPU/GPU utilization = more device activity (percentage points).",
              f"- Positive {active_label.lower()}-minus-idle RAM/SWAP use = higher average system memory usage (MB).",
              f"- Positive {active_label.lower()}-minus-idle instantaneous power = additional average power (W).",
              "- Estimated incremental energy subtracts idle mean power × training duration",
              "  from training measured energy. This corrects for slightly different run lengths.",
              "- Temperature, clocks, free blocks, total capacities, and online core counts",
              "  are reported for completeness but are NOT direct 'resources consumed'.",
              "- tegrastats is system-wide; idle subtraction is an approximation, not process attribution.",
              "- Do NOT sum VDD_GPU_SOC, VDD_CPU_CV and VIN_SYS_5V0: power domains may overlap.",
              "- Running-average power metrics are included but must not be added to instant power.",
              "- Sample timestamps are relative to each run independently; no pointwise pairing assumed.",
              "- Every numeric metric, including per-core CPU data, appears in the CSVs.", ""]
    unknown = []
    for kind, df in (("idle", idle), ("training", training)):
        unrecognized = df[df["unparsed_text"] != ""]
        if len(unrecognized):
            unknown.append(f"{kind}: {len(unrecognized)} samples contain unparsed text; "
                           f"see {kind}_samples.csv")
    if unknown:
        lines += ["WARNING — POSSIBLE EXTRA METRICS NOT YET PARSED:", *unknown, ""]
    text = "\n".join(lines)
    (folder / "report.txt").write_text(text, encoding="utf-8")
    return text


def analyze_one_pair(model: str, folder: Path,
                     training: pd.DataFrame, idle: pd.DataFrame,
                     train_info: dict, idle_info: dict,
                     active_label: str = "Training") -> None:
    """Write reports, comparison CSVs and plots for one continuous pair."""
    folder.mkdir(parents=True, exist_ok=True)
    idle.to_csv(folder / "idle_samples.csv", index=False)
    training.to_csv(folder / "training_samples.csv", index=False)

    idle_stats = summarize(idle)
    train_stats = summarize(training)
    compare = subtract_metrics(train_stats, idle_stats)
    energy = energy_comparison(training, idle)
    idle_stats.to_csv(folder / "idle_metrics.csv")
    train_stats.to_csv(folder / "training_metrics.csv")
    compare.to_csv(folder / "training_minus_idle_metrics.csv")
    energy.to_csv(folder / "energy_baseline_adjusted.csv", index=False)
    report = write_report(model, folder, idle, training, idle_info, train_info,
                          idle_stats, train_stats, compare, energy, active_label=active_label)
    print(report)
    if MAKE_PLOTS:
        count = make_plots(training, idle, folder / "plots", active_label=active_label)
        print(f"Created {count} individual-metric idle-vs-training plots.")
        csv_path = folder / "training_minus_idle_metrics.csv"
        plots = (
            (plot_training_minus_idle, "training_minus_idle_metrics.png",
             "training-minus-idle summary"),
            (plot_selected_training_minus_idle, "training_minus_idle_selected_metrics.png",
             "selected training-minus-idle"),
            (plot_selected_training_vs_idle, "training_vs_idle_selected_metrics.png",
             "selected training-versus-idle paired-bar"),
            (plot_all_training_vs_idle, "training_vs_idle_all_metrics.png",
             "all-metrics training-versus-idle paired-bar"),
        )
        for plotting_function, filename, label in plots:
            output_path = folder / "plots" / filename
            if plotting_function(csv_path, output_path, active_label=active_label):
                print(f"Created {label} plot: {output_path}")
    print(f"Saved: {folder}\n")



def plot_workload_overview(training: pd.DataFrame, output_path: Path,
                           workload_label: str) -> bool:
    """Create a concise absolute resource-use overview for one workload.

    This plot is generated even when a matching idle baseline is available,
    supplementing the full training-vs-idle comparison charts.
    """
    fields = [
        ("gpu_util_pct", "GPU utilization (%)"),
        ("cpu_mean_all_cores_util_pct", "Mean CPU utilization across cores (%)"),
        ("ram_used_mb", "RAM used (MB)"),
        ("temp_gpu_c", "GPU temperature (°C)"),
        ("power_vdd_gpu_soc_instant_w", "GPU + SoC instantaneous power (W)"),
        ("power_vdd_cpu_cv_instant_w", "CPU + CV instantaneous power (W)"),
        ("power_vin_sys_5v0_instant_w", "5V input rail instantaneous power (W)"),
        ("swap_used_mb", "SWAP used (MB)"),
    ]
    available = [(column, label) for column, label in fields
                 if column in training and training[column].notna().any()]
    if not available:
        print(f"No {workload_label} resource metrics available for overview plot.")
        return False

    fig, axes = plt.subplots(len(available), 1,
                             figsize=(11.5, max(3.3, 2.35 * len(available))),
                             squeeze=False)
    try:
        minutes = training["elapsed_seconds"] / 60
        for ax, (column, label) in zip(axes.flat, available):
            ax.plot(minutes, training[column], linewidth=1.2)
            ax.set_ylabel(label, fontsize=9)
            ax.grid(alpha=0.2)
        axes[-1, 0].set_xlabel("Minutes since monitoring began")
        fig.suptitle(f"{workload_label}: Jetson resource measurements", fontsize=14)
        fig.tight_layout(rect=(0, 0, 1, 0.982), h_pad=1.25)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        return True
    finally:
        plt.close(fig)


def analyze_workload_only(training: pd.DataFrame, train_info: dict,
                          folder: Path, model: str, active_label: str) -> None:
    """Generate workload-only plots when no comparable idle baseline exists."""
    folder.mkdir(parents=True, exist_ok=True)
    training.to_csv(folder / "training_samples.csv", index=False)
    stats = summarize(training)
    stats.to_csv(folder / "training_metrics.csv")
    duration = float(training["elapsed_seconds"].iloc[-1])
    report = (
        f"{model.upper()} — WORKLOAD ONLY (NO MATCHING IDLE BASELINE)\n"
        f"Uncommented samples: {len(training)}\n"
        f"Commented lines in input: {train_info['commented_lines']}\n"
        f"Duration: {duration:.1f} s\n\n"
        f"The following are absolute {active_label.lower()} measurements; no baseline "
        "subtraction is possible without the matching idle log.\n\n"
        + text_table(stats, ["metric", "unit", "samples", "mean", "minimum", "maximum"])
        + "\n"
    )
    (folder / "report.txt").write_text(report, encoding="utf-8")
    print(report)
    if MAKE_PLOTS:
        count = make_plots(training, pd.DataFrame(), folder / "plots", active_label=active_label)
        print(f"Created {count} individual {active_label} plots.")
        overview = folder / "plots" / OVERVIEW_FILENAMES[model]
        if plot_workload_overview(training, overview, active_label):
            print(f"Created {active_label} overview: {overview}")
    print(f"Saved training-only measurements: {folder}\n")


def gate_profiler_summary_candidates() -> list[Path]:
    """Bounded search for the gate profiler's JSON, including nested output folders."""
    roots = [BASE, BASE.parent, Path(__file__).resolve().parent, Path.cwd()]
    result = []
    if GATE_PROFILER_SUMMARY is not None:
        result.append(Path(GATE_PROFILER_SUMMARY).expanduser())
    for root in roots:
        # Avoid expensive recursive scans of an entire PyCharm project.
        for sub in ("profiler_out_gate_training_per_experience_jetson",
                    "profiler_out_gate_training",
                    "profiler_out_gating_training"):
            result.extend([root / sub / "summary.json",
                           root / sub / sub / "summary.json"])
        result.extend(root.glob("profiler_out*gate*/summary.json"))
        result.extend(root.glob("profiler_out*gate*/*/summary.json"))
    # Preserve order and eliminate aliases / duplicates.
    unique = []
    seen = set()
    for p in result:
        key = str(p.resolve())
        if key not in seen and p.is_file():
            seen.add(key)
            unique.append(p)
    return unique


def gate_windows_from_summary(path: Path) -> dict[str, tuple[datetime, datetime]]:
    """Read the actual time windows of whole_gate_training for each experience."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = raw.get("windows", [])
    windows = {}
    for record in rows:
        if not isinstance(record, dict):
            continue
        run = record.get("run")
        if run not in GATE_EXPERIENCE_ORDER or record.get("window") != "whole_gate_training":
            continue
        try:
            start = datetime.fromisoformat(record["start_local"])
            end = datetime.fromisoformat(record["end_local"])
        except (TypeError, ValueError, KeyError):
            continue
        if end <= start or run in windows:
            raise ValueError(f"Invalid or duplicate gate-training window for {run}")
        windows[run] = (start, end)
    return windows


def gate_match_count(training: pd.DataFrame,
                     windows: dict[str, tuple[datetime, datetime]]) -> dict[str, int]:
    """At tegrastats 1-second precision, include the seconds containing endpoints."""
    counts = {}
    for run, (start, end) in windows.items():
        # Rounding down to whole seconds avoids excluding a sample merely because
        # the profiler recorded the boundary with millisecond precision.
        low = start.replace(microsecond=0)
        high = end.replace(microsecond=0)
        counts[run] = int(training["timestamp"].between(low, high, inclusive="both").sum())
    return counts


def choose_gate_experience_windows(training: pd.DataFrame):
    """Prefer the matching JSON; fall back to exact user-provided dated bounds.

    Inference from equal thirds or tegrastats activity peaks is deliberately
    forbidden: neither reliably identifies the continual-learning experience.
    """
    options = []
    for path in gate_profiler_summary_candidates():
        try:
            windows = gate_windows_from_summary(path)
            if windows:
                options.append((str(path), windows))
        except (OSError, json.JSONDecodeError, ValueError) as error:
            print(f"Gate summary cannot be used ({path}): {error}")
    fallback = {name: (datetime.fromisoformat(bounds[0]), datetime.fromisoformat(bounds[1]))
                for name, bounds in GATE_KNOWN_EXPERIENCE_WINDOWS.items()}
    options.append(("built-in gate-profile timestamps (13 Nov 2026)", fallback))
    for source, windows in options:
        counts = gate_match_count(training, windows)
        present = sum(n >= GATE_MIN_SAMPLES_PER_EXPERIENCE for n in counts.values())
        if present:
            print(f"Gate experience windows selected from: {source}")
            print("Samples per experience: " + ", ".join(f"{name}={counts.get(name, 0)}"
                  for name in GATE_EXPERIENCE_ORDER))
            return windows, source
    return None, None


def plot_gate_experience_comparison(summary: pd.DataFrame, root: Path) -> int:
    """Selected absolute and baseline-adjusted means for each experience."""
    if summary.empty:
        return 0
    metrics = [
        ("gpu_util_pct", "GPU utilization (%)"),
        ("cpu_mean_all_cores_util_pct", "Mean CPU-core utilization (%)"),
        ("cpu_core_equivalents", "CPU fully-utilized-core equivalents"),
        ("ram_used_mb", "System RAM used (MB)"),
        ("swap_used_mb", "SWAP used (MB)"),
        ("temp_gpu_c", "GPU temperature (°C)"),
        ("power_vdd_gpu_soc_instant_w", "VDD_GPU_SOC power (W)"),
        ("power_vdd_cpu_cv_instant_w", "VDD_CPU_CV power (W)"),
        ("power_vin_sys_5v0_instant_w", "VIN_SYS_5V0 power (W)"),
    ]
    # Only comparable metrics, with all three values present for at least 1 row.
    present = [(m, label) for m, label in metrics
               if ((summary["metric"] == m) & summary["training_mean"].notna()
                   & summary["idle_mean"].notna()).any()]
    if not present:
        return 0
    plot_dir = root / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for kind, outname in (("absolute", "gate_experiences_training_vs_idle.png"),
                          ("difference", "gate_experiences_minus_idle.png")):
        fig, axes = plt.subplots(len(present), 1, figsize=(12.7, 3.0 * len(present)),
                                 squeeze=False)
        try:
            for ax, (metric, label) in zip(axes.flat, present):
                data = summary.loc[summary["metric"] == metric].copy()
                data["order"] = data["experience"].map(
                    {run: i for i, run in enumerate(GATE_EXPERIENCE_ORDER)})
                data = data.sort_values(["order", "source_session"])
                if data.empty:
                    continue
                names = [str(v).replace("experience_0", "Exp. 0").replace(
                    "experience_1", "Exp. 1").replace("final_experience", "Final")
                         for v in data["experience"]]
                x = list(range(len(names)))
                if kind == "absolute":
                    ax.bar([v - 0.18 for v in x], data["training_mean"], 0.35,
                           label="Gate training")
                    ax.bar([v + 0.18 for v in x], data["idle_mean"], 0.35,
                           label="Idle baseline")
                else:
                    ax.bar(x, data["delta_mean_training_minus_idle"], 0.60,
                           label="Training mean − idle mean")
                    ax.axhline(0, color="black", lw=0.8)
                ax.set_xticks(x, names)
                ax.set_ylabel(label)
                ax.grid(axis="y", alpha=0.25)
                ax.set_axisbelow(True)
                ax.legend(fontsize=9, loc="best")
            subtitle = ("Absolute means; independent baseline per experience"
                        if kind == "absolute" else
                        "Differences of means; negatives retained (not clamped to 0)")
            fig.suptitle(f"Gate training by experience — {subtitle}", fontsize=14)
            fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=1.9)
            fig.savefig(plot_dir / outname, dpi=155, bbox_inches="tight")
            n += 1
        finally:
            plt.close(fig)
    return n


def gate_experience_thesis_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Small table for populating the thesis resource consumption table."""
    col_specs = [
        ("gpu_util_pct", "gpu_utilization_pct"),
        ("cpu_mean_all_cores_util_pct", "cpu_mean_all_cores_utilization_pct"),
        ("ram_used_mb", "system_ram_used_mb"),
        ("swap_used_mb", "swap_used_mb"),
        ("temp_gpu_c", "gpu_temperature_c"),
        ("power_vdd_gpu_soc_instant_w", "vdd_gpu_soc_power_w"),
    ]
    lines = []
    for run in GATE_EXPERIENCE_ORDER:
        sub = summary.loc[summary["experience"] == run]
        for _, row in sub.iterrows():
            for metric, label in col_specs:
                if row["metric"] != metric:
                    continue
                lines.append({
                    "experience": run,
                    "source_session": row["source_session"],
                    "metric": label,
                    "training_mean": row["training_mean"],
                    "idle_mean": row["idle_mean"],
                    "mean_minus_idle": row["delta_mean_training_minus_idle"],
                    "training_max": row["training_maximum"],
                    "idle_max": row["idle_maximum"],
                    "max_minus_max_idle": row["delta_peak_training_minus_idle"],
                    "training_min": row["training_minimum"],
                    "idle_min": row["idle_minimum"],
                    "min_minus_min_idle": row["delta_minimum_training_minus_idle"],
                })
    return pd.DataFrame(lines)


def analyze_gate_experiences(training_sessions: list[pd.DataFrame],
                             matched_idle_sessions: list[pd.DataFrame] | None,
                             folder: Path, train_info: dict,
                             idle_info: dict | None) -> None:
    """Add experience-specific reports while preserving whole-run gate outputs."""
    root = folder / "gate_experiences"
    root.mkdir(parents=True, exist_ok=True)
    all_training = pd.concat(training_sessions, ignore_index=True)
    windows, source = choose_gate_experience_windows(all_training)
    if windows is None:
        explanation = (
            "Cannot label individual gate experiences reliably: no matching "
            "whole_gate_training time windows from a gate profiler summary.json "
            "and the built-in 13-Nov-2026 windows do not overlap this gate log.\n"
            "The full-gate training-vs-idle analysis is still available in the "
            "parent directory.\n"
            "Set GATE_PROFILER_SUMMARY at the top of this script to the matching "
            "gate profiler summary.json (with windows[].window = 'whole_gate_training') "
            "or update GATE_KNOWN_EXPERIENCE_WINDOWS with actual device-local times.\n"
            "No equal-third split is performed.\n"
        )
        print("WARNING: " + explanation)
        (root / "how_to_enable_per_experience_analysis.txt").write_text(explanation,
                                                                        encoding="utf8")
        return
    summary_rows = []
    coverage_rows = []
    report_lines = ["GATE TRAINING — PER-EXPERIENCE COMPARISONS", f"Windows source: {source}",
                    "Device-local tegrastats timestamps have one-second resolution.",
                    "The final-second endpoints are included; exact subsecond attribution is unavailable.",
                    "A single idle session can be reused as the baseline for all three experiences.",
                    "Deltas use differences of independently computed statistics.",
                    "Maximum-minus-maximum is NOT maximum(time-aligned differences).", ""]
    created = 0
    for experience in GATE_EXPERIENCE_ORDER:
        if experience not in windows:
            report_lines.append(f"{experience}: no matching time window provided")
            continue
        start, end = windows[experience]
        low = start.replace(microsecond=0)
        high = end.replace(microsecond=0)
        matched = False
        for index, training in enumerate(training_sessions, 1):
            one_training = training.loc[training["timestamp"].between(
                low, high, inclusive="both")].copy().reset_index(drop=True)
            if len(one_training) < GATE_MIN_SAMPLES_PER_EXPERIENCE:
                continue
            matched = True
            one_training["elapsed_seconds"] = (
                one_training["timestamp"] - one_training["timestamp"].iloc[0]
            ).dt.total_seconds()
            # If a log includes multiple monitoring sessions, do not combine them.
            target = root / experience
            if len(training_sessions) > 1:
                target = target / f"source_session_{index:02d}"
            target.mkdir(parents=True, exist_ok=True)
            idle = (matched_idle_sessions[index - 1] if matched_idle_sessions is not None
                    else None)
            coverage = ((one_training["timestamp"].iloc[-1] -
                         one_training["timestamp"].iloc[0]).total_seconds()
                        / (end - start).total_seconds())
            coverage_rows.append({
                "experience": experience, "source_session": index,
                "windows_source": source,
                "requested_start_local": start.isoformat(sep=" "),
                "requested_end_local": end.isoformat(sep=" "),
                "observed_first_sample": str(one_training["timestamp"].iloc[0]),
                "observed_last_sample": str(one_training["timestamp"].iloc[-1]),
                "samples": len(one_training),
                "requested_duration_s": (end - start).total_seconds(),
                "observed_sample_span_s": float(one_training["elapsed_seconds"].iloc[-1]),
                "coverage_fraction_approx": coverage,
                "has_idle_baseline": idle is not None,
            })
            if coverage < 0.80:
                report_lines.append(
                    f"WARNING {experience}, source session {index}: only "
                    f"{coverage:.1%} of the window covered; check log recording times.")
            current_info = dict(train_info, valid_samples=len(one_training))
            label = f"Gate {experience.replace('_', ' ')} training"
            if idle is not None:
                current_idle_info = dict(idle_info, valid_samples=len(idle))
                analyze_one_pair(label, target, one_training, idle,
                                 current_info, current_idle_info, active_label=label)
                comparison = subtract_metrics(summarize(one_training), summarize(idle))
                table = comparison.reset_index()
                table.insert(0, "source_session", index)
                table.insert(0, "experience", experience)
                summary_rows.extend(table.to_dict(orient="records"))
                if MAKE_PLOTS:
                    plot_workload_overview(one_training, target / "plots" /
                        "gate_training_experience_overview.png", label)
            else:
                analyze_workload_only(one_training, current_info, target,
                                      "Gating network", label)
            created += 1
            report_lines.append(
                f"{experience}, source session {index}: {len(one_training)} samples; "
                f"coverage ~{coverage:.1%}; output {target}")
        if not matched:
            report_lines.append(
                f"WARNING {experience}: no two or more samples between {low} and {high}")
    pd.DataFrame(coverage_rows).to_csv(root / "gate_experience_windows_used.csv", index=False)
    if summary_rows:
        summary = pd.DataFrame(summary_rows)
        summary.to_csv(root / "gate_experience_resource_summary.csv", index=False)
        thesis = gate_experience_thesis_table(summary)
        thesis.to_csv(root / "gate_experience_thesis_metrics.csv", index=False)
        if MAKE_PLOTS:
            n = plot_gate_experience_comparison(summary, root)
            report_lines.append(f"Generated {n} cross-experience resource charts.")
    report_lines.append("\nNOTE: All tegrastats metrics are device-wide; subtracting idle is an estimate.")
    (root / "report.txt").write_text("\n".join(report_lines) + "\n", encoding="utf8")
    print(f"Gate experience analysis: {created} experience/session result(s). "
          f"Saved to {root}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for model, (train_filename, idle_filename) in LOG_PAIRS.items():
        training_path, idle_path = resolve_log_paths(model, train_filename, idle_filename)
        print(f"\n{'#' * 75}\n{model}\n{'#' * 75}")
        if not training_path.is_file():
            print(f"MISSING TRAINING LOG — skipped: {training_path}")
            continue
        if not idle_path.is_file() and model not in WORKLOAD_ONLY_MODELS:
            print(f"MISSING IDLE LOG — pair skipped: {idle_path}")
            continue
        has_idle_baseline = idle_path.is_file()
        active_label = WORKLOAD_LABELS.get(model, "Training")
        if model in WORKLOAD_ONLY_MODELS and not has_idle_baseline:
            print(f"No matching {model} idle log found: {idle_path.name}")
            print("Generating workload-only plots (no baseline adjustment).")

        folder = OUT / re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")
        folder.mkdir(parents=True, exist_ok=True)
        training, train_info = parse_log(training_path)
        idle, idle_info = (parse_log(idle_path) if has_idle_baseline
                           else (pd.DataFrame(), None))
        print(f"Training: {train_info['valid_samples']} included, "
              f"{train_info['commented_lines']} commented out, "
              f"{train_info['skipped_lines']} skipped.")
        if has_idle_baseline:
            print(f"Idle: {idle_info['valid_samples']} included, "
                  f"{idle_info['commented_lines']} commented out, "
                  f"{idle_info['skipped_lines']} skipped.")

        if training.empty or (has_idle_baseline and idle.empty):
            print("No uncommented, valid samples in training or idle log; pair skipped.")
            continue

        if not has_idle_baseline:
            # Absolute workload measurements remain useful even without idle data.
            training_sessions, train_details = split_monitoring_sessions(training)
            pd.DataFrame(train_details).to_csv(folder / "training_sessions.csv", index=False)
            multiple = len(training_sessions) > 1
            for index, one_training in enumerate(training_sessions, start=1):
                target = folder / f"session_{index:02d}" if multiple else folder
                analyze_workload_only(one_training, train_info, target, model, active_label)
            if model == "Gating network":
                analyze_gate_experiences(training_sessions, None, folder, train_info, None)
            continue

        for kind, info in (("idle", idle_info), ("training", train_info)):
            warnings_path = folder / f"{kind}_parsing_warnings.txt"
            if info["warnings"]:
                warnings_path.write_text("\n".join(info["warnings"]) + "\n", encoding="utf-8")
            elif warnings_path.exists():
                warnings_path.unlink()  # Do not leave stale warnings from earlier runs.

        training_sessions, train_details = split_monitoring_sessions(training)
        idle_sessions, idle_details = split_monitoring_sessions(idle)
        pd.DataFrame(train_details).to_csv(folder / "training_sessions.csv", index=False)
        pd.DataFrame(idle_details).to_csv(folder / "idle_sessions.csv", index=False)

        print(f"Detected {len(training_sessions)} training monitoring session(s) and "
              f"{len(idle_sessions)} idle monitoring session(s) after removing comments.")
        for detail in train_details:
            print(f"  Training session {detail['session']}: lines "
                  f"{detail['first_file_line']}-{detail['last_file_line']}, "
                  f"{detail['sample_count']} samples, {detail['duration_s']:.0f} s")

        if len(idle_sessions) == 1:
            # One matching idle baseline can be used for each separate training session.
            matched_idle_sessions = [idle_sessions[0]] * len(training_sessions)
        elif len(idle_sessions) == len(training_sessions):
            # Pair each separately recorded training/idle run in file order.
            matched_idle_sessions = idle_sessions
        else:
            print("WARNING: Ambiguous idle/training session pairing. "
                  "Comment out unwanted idle sessions or use matching session counts. "
                  "No comparisons generated for this model.")
            continue

        multiple = len(training_sessions) > 1
        if multiple:
            print("Multiple uncommented training sessions remain. "
                  "Generating SEPARATE plots and reports for each one; "
                  "no session data will be mixed.")
        for index, (one_training, one_idle) in enumerate(
                zip(training_sessions, matched_idle_sessions), start=1):
            target_folder = folder / f"session_{index:02d}" if multiple else folder
            current_train_info = dict(train_info, valid_samples=len(one_training))
            current_idle_info = dict(idle_info, valid_samples=len(one_idle))
            analyze_one_pair(model, target_folder, one_training, one_idle,
                             current_train_info, current_idle_info,
                             active_label=active_label)
            if model in WORKLOAD_ONLY_MODELS and MAKE_PLOTS:
                overview = target_folder / "plots" / OVERVIEW_FILENAMES[model]
                if plot_workload_overview(one_training, overview, active_label):
                    print(f"Created {active_label} overview: {overview}")

        if model == "Gating network":
            analyze_gate_experiences(training_sessions, matched_idle_sessions,
                                     folder, train_info, idle_info)

    print(f"\nFinished. Results for available matched pairs are in: {OUT}")


if __name__ == "__main__":
    main()

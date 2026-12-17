"""Analyse every recorded tegrastats metric for each LwF specialist separately.

Default input folder (Windows / PyCharm):
    ~/PycharmProjects/FurtherExperiments_ExemplarFreeClass-IL_EdgeAI/jetson-ai-tests

Each available specialist gets its OWN output folder, containing:
    parsed_samples.csv      All sample-level fields, including per-core CPU values
    metric_summary.csv      Statistics for every numeric metric
    state_summary.csv       Counts for categorical CPU-core states
    summary.txt             Readable full report (also printed to the terminal)
    unparsed_fragments.csv  Only if a line contains unrecognised tegrastats fields
    plots/                  Grouped plots and individual plots for varying metrics

Run normally in PyCharm, or pass --base to select another log directory:
    python analyze_jetson_logs_timed_tegrastats.py --base "C:/path/to/jetson-ai-tests"

Date format is MM-DD-YYYY, as in the uploaded Jetson log.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save plots; do not require a display.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_BASE = (
    Path.home()
    / "PycharmProjects/FurtherExperiments_ExemplarFreeClass-IL_EdgeAI/jetson-ai-tests"
)

LOGS = {
    "People": "people_lwf_timed_tegrastats.log",
    "Nature": "nature_lwf_timed_tegrastats.log",
    "Outdoors": "outdoors_lwf_timed_tegrastats.log",
    "Objects & vehicles": "objects_and_vehicles_lwf_timed_tegrastats.log",
}

DATE_FORMAT = "%m-%d-%Y %H:%M:%S"
TIMESTAMP_RE = re.compile(r"^\s*(?P<timestamp>\d{2}-\d{2}-\d{4}\s+\d{2}:\d{2}:\d{2})")
RAM_RE = re.compile(
    r"\bRAM\s+(?P<used>\d+)/(?P<total>\d+)MB"
    r"(?:\s*\(lfb\s+(?P<lfb_count>\d+)x(?P<lfb_mb>\d+)MB\))?"
)
SWAP_RE = re.compile(
    r"\bSWAP\s+(?P<used>\d+)/(?P<total>\d+)MB"
    r"(?:\s*\(cached\s+(?P<cached>\d+)MB\))?"
)
CPU_RE = re.compile(r"\bCPU\s*\[(?P<cores>[^\]]*)\]")
CPU_CORE_RE = re.compile(
    r"(?P<usage>\d+(?:\.\d+)?)%(?:@(?P<clock>\d+(?:\.\d+)?)(?:MHz)?)?",
    re.IGNORECASE,
)
# Matches GR3D_FREQ, EMC_FREQ, and any other tegrastats percentage engine.
ENGINE_RE = re.compile(
    r"\b(?P<engine>[A-Z][A-Z0-9_]*)\s+(?P<util>\d+(?:\.\d+)?)%"
    r"(?:@(?P<clocks>\[[\d.,\s]+\]|[\d.]+))?(?=\s|$)"
)
TEMP_RE = re.compile(
    r"\b(?P<sensor>[A-Za-z][A-Za-z0-9_]*)@(?P<temp>-?\d+(?:\.\d+)?)C\b"
)
POWER_RE = re.compile(
    r"\b(?P<rail>[A-Z][A-Z0-9_]*)\s+(?P<instant>\d+(?:\.\d+)?)mW"
    r"(?:/(?P<average>\d+(?:\.\d+)?)mW)?\b"
)


def parse_sample(line: str, date_format: str) -> dict:
    """Parse known fields and retain any unknown text so nothing is discarded silently."""
    row: dict = {"raw_line": line}
    matched_spans: list[tuple[int, int]] = []

    def consume(match: re.Match | None) -> None:
        if match is not None:
            matched_spans.append(match.span())

    stamp = TIMESTAMP_RE.search(line)
    consume(stamp)
    if stamp:
        # Invalid timestamps should be visible rather than quietly misinterpreted.
        row["timestamp"] = pd.to_datetime(
            stamp.group("timestamp"), format=date_format, errors="coerce"
        )
    else:
        row["timestamp"] = pd.NaT

    ram = RAM_RE.search(line)
    if ram:
        consume(ram)
        row["ram_used_mb"] = int(ram.group("used"))
        row["ram_total_mb"] = int(ram.group("total"))
        if ram.group("lfb_count") is not None:
            row["ram_lfb_count"] = int(ram.group("lfb_count"))
            row["ram_lfb_block_size_mb"] = int(ram.group("lfb_mb"))

    swap = SWAP_RE.search(line)
    if swap:
        consume(swap)
        row["swap_used_mb"] = int(swap.group("used"))
        row["swap_total_mb"] = int(swap.group("total"))
        if swap.group("cached") is not None:
            row["swap_cached_mb"] = int(swap.group("cached"))

    cpu = CPU_RE.search(line)
    if cpu:
        consume(cpu)
        core_entries = [x.strip() for x in cpu.group("cores").split(",")]
        row["cpu_core_count"] = len(core_entries)
        online = []
        usages = []
        clocks = []
        for index, entry in enumerate(core_entries):
            prefix = f"cpu_core_{index:02d}"
            core_match = CPU_CORE_RE.fullmatch(entry)
            if core_match:
                usage = float(core_match.group("usage"))
                clock = (
                    float(core_match.group("clock"))
                    if core_match.group("clock") is not None else np.nan
                )
                row[f"{prefix}_state"] = "online"
                row[f"{prefix}_online"] = 1
                row[f"{prefix}_util_pct"] = usage
                row[f"{prefix}_clock_mhz"] = clock
                online.append(1)
                usages.append(usage)
                if np.isfinite(clock):
                    clocks.append(clock)
            elif entry.lower() in {"off", "offline"}:
                row[f"{prefix}_state"] = "off"
                row[f"{prefix}_online"] = 0
                row[f"{prefix}_util_pct"] = np.nan
                row[f"{prefix}_clock_mhz"] = np.nan
                online.append(0)
            else:
                # Unexpected states are kept literally, not silently treated as zero.
                row[f"{prefix}_state"] = f"unrecognised: {entry}"
                row[f"{prefix}_online"] = np.nan
                row[f"{prefix}_util_pct"] = np.nan
                row[f"{prefix}_clock_mhz"] = np.nan
        row["cpu_online_cores"] = sum(online)
        row["cpu_mean_core_util_pct"] = float(np.mean(usages)) if usages else np.nan
        row["cpu_peak_core_util_pct"] = max(usages) if usages else np.nan
        row["cpu_mean_online_clock_mhz"] = (
            float(np.mean(clocks)) if clocks else np.nan
        )

    for match in ENGINE_RE.finditer(line):
        consume(match)
        engine = match.group("engine").lower()
        util_key = "gpu_activity_pct" if engine == "gr3d_freq" else f"{engine}_activity_pct"
        row[util_key] = float(match.group("util"))
        if match.group("clocks"):
            clocks = match.group("clocks").strip("[]").split(",")
            for index, value in enumerate(clocks):
                value = value.strip()
                if not value:
                    continue
                suffix = "clock_mhz" if len(clocks) == 1 else f"clock_{index:02d}_mhz"
                prefix = "gpu" if engine == "gr3d_freq" else engine
                row[f"{prefix}_{suffix}"] = float(value)

    # Sensor names are discovered dynamically rather than assuming a fixed list.
    for match in TEMP_RE.finditer(line):
        consume(match)
        sensor = match.group("sensor").lower()
        row[f"temp_{sensor}_c"] = float(match.group("temp"))

    # Retain BOTH numbers on each power rail (instantaneous / running average).
    # Values are converted exactly from logged mW to W.
    for match in POWER_RE.finditer(line):
        consume(match)
        rail = match.group("rail").lower()
        row[f"power_{rail}_instant_w"] = float(match.group("instant")) / 1000
        if match.group("average") is not None:
            row[f"power_{rail}_running_avg_w"] = float(match.group("average")) / 1000

    # Leave unrecognised fields visible in the exported CSV and in a warning file.
    # This matters if a different Jetson produces extra fields.
    chars = list(line)
    for start, end in matched_spans:
        chars[start:end] = [" "] * (end - start)
    row["unparsed_fields"] = " ".join("".join(chars).split())
    return row


def metric_group(key: str) -> str:
    if key.startswith(("ram_", "swap_")):
        return "Memory and SWAP"
    if key.startswith("cpu_core_"):
        return "Individual CPU cores"
    if key.startswith("cpu_"):
        return "CPU aggregate"
    if key.startswith("temp_"):
        return "Temperature sensors"
    if key.startswith("power_"):
        return "Power rails"
    if key.startswith(("gpu_", "gr3d_", "emc_")) or key.endswith("_activity_pct"):
        return "GPU / other engines"
    if key.startswith("elapsed_"):
        return "Timing"
    return "Other recorded numeric metrics"


def metric_unit(key: str) -> str:
    for suffix, unit in (
        ("_pct", "%"), ("_mhz", "MHz"), ("_mb", "MB"),
        ("_c", "°C"), ("_w", "W"), ("_seconds", "s"),
        ("_minutes", "min"),
    ):
        if key.endswith(suffix):
            return unit
    if key.endswith("_online"):
        return "0/1"
    return "count"


def display_label(key: str) -> str:
    for suffix, label in (
        ("_util_pct", " utilization"),
        ("_clock_mhz", " frequency"),
        ("_instant_w", " instantaneous power"),
        ("_running_avg_w", " logged running-average power"),
    ):
        if key.endswith(suffix):
            return key[:-len(suffix)].replace("_", " ").upper() + label
    return key.replace("_", " ").upper()


def numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for field in df.columns:
        if field in {"timestamp", "raw_line", "unparsed_fields", "source_line_number"}:
            continue
        if not pd.api.types.is_numeric_dtype(df[field]):
            continue
        series = pd.to_numeric(df[field], errors="coerce")
        nonempty = series.dropna()
        if nonempty.empty:
            # A field can exist only in a subset of samples or be entirely missing.
            records.append({
                "Group": metric_group(field), "Metric": field,
                "Unit": metric_unit(field), "Samples": 0,
                "Missing": len(df), "Minimum": np.nan,
                "Mean": np.nan, "Maximum": np.nan,
                "Last": np.nan, "Std dev": np.nan,
            })
        else:
            records.append({
                "Group": metric_group(field), "Metric": field,
                "Unit": metric_unit(field), "Samples": len(nonempty),
                "Missing": len(df) - len(nonempty),
                "Minimum": nonempty.min(), "Mean": nonempty.mean(),
                "Maximum": nonempty.max(), "Last": nonempty.iloc[-1],
                "Std dev": nonempty.std(ddof=1),
            })
    return pd.DataFrame(records)


def state_summary(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for column in df.columns:
        if re.fullmatch(r"cpu_core_\d+_state", column):
            for state, count in df[column].fillna("not recorded").value_counts().items():
                records.append({"Metric": column, "State": state, "Samples": count})
    return pd.DataFrame(records, columns=["Metric", "State", "Samples"])


def save_plot(df: pd.DataFrame, columns: list[str], path: Path,
              title: str, ylabel: str, always: bool = False) -> bool:
    available = [c for c in columns if c in df and df[c].notna().any()]
    if not available:
        return False
    # Constant metrics are still in the CSV and report; an individual constant
    # graph offers no further information. Grouped plots can show them.
    if not always and len(available) == 1 and df[available[0]].nunique() <= 1:
        return False

    fig, ax = plt.subplots(figsize=(11, 4.8))
    for col in available:
        ax.plot(df["elapsed_minutes"], df[col], linewidth=1.1,
                label=display_label(col))
    ax.set(xlabel="Minutes since monitoring started", ylabel=ylabel, title=title)
    ax.grid(alpha=0.25)
    if len(available) > 1:
        ax.legend(loc="best", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=135)
    plt.close(fig)
    return True


def create_plots(df: pd.DataFrame, output: Path, model: str) -> int:
    plots_dir = output / "plots"
    plots_dir.mkdir(exist_ok=True)
    produced = 0

    groups = [
        ("cpu_per_core_utilization.png",
         r"cpu_core_\d+_util_pct$", "CPU utilization per core", "%"),
        ("cpu_per_core_frequency.png",
         r"cpu_core_\d+_clock_mhz$", "CPU frequency per core", "MHz"),
        ("cpu_per_core_online.png",
         r"cpu_core_\d+_online$", "CPU core online status", "Online (1) / off (0)"),
        ("temperature_sensors.png",
         r"temp_[a-z0-9_]+_c$", "All temperature sensors", "°C"),
        ("instantaneous_power_rails.png",
         r"power_[a-z0-9_]+_instant_w$", "Instantaneous power rail readings", "W"),
        ("running_average_power_rails.png",
         r"power_[a-z0-9_]+_running_avg_w$", "Logged running-average power rail readings", "W"),
        ("engine_activity.png",
         r"(?:gpu_activity|[a-z0-9_]+_activity)_pct$", "GPU / engine utilization", "%"),
        ("engine_clock_frequencies.png",
         r"(?:gpu|emc_freq|[a-z0-9_]+)_clock(?:_\d+)?_mhz$",
         "GPU / engine frequency", "MHz"),
    ]
    for filename, pattern, title, unit in groups:
        columns = [c for c in df.columns if re.fullmatch(pattern, c)
                   and not (filename == "engine_clock_frequencies.png" and c.startswith("cpu_"))]
        produced += int(save_plot(df, columns, plots_dir / filename,
                                  f"{model}: {title}", unit, always=True))

    # Every nonconstant numeric metric ALSO gets its own plot, including
    # memory, per-core state, every separate sensor and every power rail.
    individual = plots_dir / "individual_metrics"
    individual.mkdir(exist_ok=True)
    for column in df.select_dtypes(include="number").columns:
        if column in {"elapsed_minutes", "source_line_number"}:
            continue
        produced += int(save_plot(
            df, [column], individual / f"{column}.png",
            f"{model}: {display_label(column)}", metric_unit(column)
        ))
    return produced


def format_report(model: str, file: Path, df: pd.DataFrame,
                  metrics: pd.DataFrame, states: pd.DataFrame,
                  warnings: list[str], number_of_plots: int) -> str:
    start = df["timestamp"].dropna()
    first = str(start.iloc[0]) if not start.empty else "unavailable"
    last = str(start.iloc[-1]) if not start.empty else "unavailable"
    duration = df["elapsed_minutes"].iloc[-1]
    lines = [
        "=" * 94,
        f"{model.upper()} — INDIVIDUAL JETSON TEGRASTATS REPORT",
        "=" * 94,
        f"Source: {file}",
        f"Number of samples: {len(df)}",
        f"First timestamp: {first}",
        f"Last timestamp:  {last}",
        f"Monitoring duration: {duration:.3f} minutes ({duration*60:.1f} seconds)",
        f"Numeric metrics: {len(metrics)}",
        f"Plots saved: {number_of_plots}",
        f"Lines containing unrecognised fields: {(df['unparsed_fields'] != '').sum()}",
        "",
        "ALL RECORDED NUMERIC METRICS: sample count, missing count, min, mean, max, last, std",
        "(Power fields represent source mW readings converted to W.)",
    ]
    group_order = [
        "Memory and SWAP", "CPU aggregate", "Individual CPU cores",
        "GPU / other engines", "Temperature sensors", "Power rails",
        "Timing", "Other recorded numeric metrics",
    ]
    for group in group_order:
        subset = metrics.loc[metrics["Group"] == group].copy()
        if subset.empty:
            continue
        lines += ["", f"--- {group.upper()} ---"]
        columns = ["Metric", "Unit", "Samples", "Missing", "Minimum",
                   "Mean", "Maximum", "Last", "Std dev"]
        lines.append(subset[columns].to_string(
            index=False, na_rep="n/a", float_format=lambda value: f"{value:.3f}"
        ))
    if not states.empty:
        lines += ["", "--- CPU CORE STATES (COUNTS) ---", states.to_string(index=False)]

    # Additional interpretations from the original script, per model only.
    if "gpu_activity_pct" in df:
        gpu = df["gpu_activity_pct"].dropna()
        if not gpu.empty:
            lines += ["", f"GPU nonzero-utilization samples: {(gpu.gt(0).sum() / len(gpu) * 100):.2f}%"]
    if warnings:
        lines += ["", "--- WARNINGS ---"] + warnings
    lines.append("=" * 94)
    return "\n".join(lines) + "\n"


def analyse_model(model: str, file: Path, output: Path,
                  date_format: str) -> None:
    lines = file.read_text(encoding="utf-8", errors="replace").splitlines()
    rows = []
    skipped = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip() or line.lstrip().startswith("#"):#if not line.strip():
            continue
        # A log can contain non-sample lines (headers / messages); do not silently lose them.
        if not re.search(r"\b(?:RAM\s+\d+/|SWAP\s+\d+/|CPU\s*\[|GR3D_FREQ\s+)", line):
            skipped.append({"line_number": line_number, "text": line})
            continue
        parsed = parse_sample(line, date_format)
        parsed["source_line_number"] = line_number
        rows.append(parsed)

    if not rows:
        print(f"NO TEGRASTATS SAMPLES: {file}")
        return

    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    warnings = []
    if df["timestamp"].notna().all():
        df["elapsed_minutes"] = (
            df["timestamp"] - df["timestamp"].iloc[0]
        ).dt.total_seconds() / 60.0
        if (df["elapsed_minutes"].diff().dropna() < 0).any():
            warnings.append("Timestamps go backwards: review the input log sequence.")
    else:
        missing = int(df["timestamp"].isna().sum())
        warnings.append(
            f"{missing} timestamps missing/invalid for {date_format}; "
            "elapsed time uses an ASSUMED one-second sample interval instead."
        )
        df["elapsed_minutes"] = np.arange(len(df), dtype=float) / 60.0

    unknown = df.loc[df["unparsed_fields"].fillna("").ne(""),
                     ["source_line_number", "timestamp", "unparsed_fields", "raw_line"]]
    if not unknown.empty:
        warnings.append(
            f"{len(unknown)} samples contain fields not recognised by this parser. "
            "See unparsed_fragments.csv — their raw text is preserved."
        )
    if skipped:
        warnings.append(f"{len(skipped)} nonempty non-sample lines were kept in skipped_lines.csv.")

    output.mkdir(parents=True, exist_ok=True)
    # Preserve the CSV with EVERY source field and the original source line.
    df.to_csv(output / "parsed_samples.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")
    metrics = numeric_summary(df)
    metrics.to_csv(output / "metric_summary.csv", index=False)
    states = state_summary(df)
    states.to_csv(output / "state_summary.csv", index=False)
    if not unknown.empty:
        unknown.to_csv(output / "unparsed_fragments.csv", index=False)
    if skipped:
        pd.DataFrame(skipped).to_csv(output / "skipped_lines.csv", index=False)

    number_of_plots = create_plots(df, output, model)
    report = format_report(model, file, df, metrics, states, warnings, number_of_plots)
    (output / "summary.txt").write_text(report, encoding="utf-8")
    (output / "metadata.json").write_text(json.dumps({
        "model": model,
        "source": str(file),
        "samples": len(df),
        "first_timestamp": str(df["timestamp"].dropna().iloc[0])
                           if df["timestamp"].notna().any() else None,
        "last_timestamp": str(df["timestamp"].dropna().iloc[-1])
                          if df["timestamp"].notna().any() else None,
        "duration_minutes": float(df["elapsed_minutes"].iloc[-1]),
        "numeric_metrics": metrics["Metric"].tolist(),
        "cpu_state_fields": states["Metric"].drop_duplicates().tolist(),
        "unparsed_samples": len(unknown),
        "skipped_non_sample_lines": len(skipped),
        "warnings": warnings,
    }, indent=2), encoding="utf-8")

    print(report)
    print(f"Files for {model} saved to: {output}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE,
                        help="Directory containing specialist .log files")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output folder (default: BASE/lwf_analysis)")
    parser.add_argument("--date-format", default=DATE_FORMAT,
                        help=f"Timestamp format, default: {DATE_FORMAT}")
    args = parser.parse_args()

    base = args.base.expanduser()
    out = args.out.expanduser() if args.out else base / "lwf_analysis"
    processed = 0
    for model, filename in LOGS.items():
        file = base / filename
        if not file.is_file():
            print(f"MISSING ({model}): {file}")
            continue
        folder = re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")
        analyse_model(model, file, out / folder, args.date_format)
        processed += 1
    if not processed:
        raise SystemExit(f"No specialist log files found in: {base}")
    print(f"Finished analysing {processed} specialist log(s) independently.")
    print(f"All outputs are under: {out}")


if __name__ == "__main__":
    main()

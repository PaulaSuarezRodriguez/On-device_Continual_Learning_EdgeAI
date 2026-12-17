from pathlib import Path
from datetime import datetime
import re
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path.home() / "PycharmProjects/FurtherExperiments_ExemplarFreeClass-IL_EdgeAI/jetson-ai-tests"
OUT = BASE / "lwf_analysis"
OUT.mkdir(parents=True, exist_ok=True)

LOGS = {
    "People": "people_lwf_timed_tegrastats.log",
    "Nature": "nature_lwf_timed_tegrastats.log",
    "Outdoors": "outdoors_lwf_timed_tegrastats.log",
    "Objects & vehicles": "objects_and_vehicles_lwf_timed_tegrastats.log",
}

def number(line, pattern):
    match = re.search(pattern, line, re.IGNORECASE)
    return float(match.group(1)) if match else float("nan")


series = {}
summary = []

for model, filename in LOGS.items():
    file = BASE / filename

    if not file.is_file():
        print(f"MISSING: {file}")
        continue

    rows = []

    for line in file.read_text(errors="replace").splitlines():
        # Skip blank lines and commented-out lines
        if not line.strip() or line.lstrip().startswith("#"):
            continue

        if "GR3D_FREQ" not in line:
            continue

        stamp = re.search(
            r"\d{2}-\d{2}-\d{4}\s+\d{2}:\d{2}:\d{2}",
            line
        )

        rows.append({
            "timestamp": (
                datetime.strptime(stamp.group(), "%m-%d-%Y %H:%M:%S")
                if stamp else None
            ),
            "gpu_activity_pct": number(
                line, r"\bGR3D_FREQ\s+([\d.]+)%"
            ),
            "ram_used_mb": number(
                line, r"\bRAM\s+(\d+)/\d+MB"
            ),
            "swap_used_mb": number(
                line, r"\bSWAP\s+(\d+)/\d+MB"
            ),
            "gpu_temp_c": number(
                line, r"\bgpu@([\d.]+)C"
            ),
            "gpu_soc_power_w": number(
                line, r"\bVDD_GPU_SOC\s+(\d+)mW"
            ) / 1000,
        })

    if not rows:
        print(f"NO USABLE SAMPLES: {file}")
        continue

    df = pd.DataFrame(rows)

    if df["timestamp"].notna().all():
        df["elapsed_minutes"] = (
            df["timestamp"] - df["timestamp"].iloc[0]
        ).dt.total_seconds() / 60
    else:
        # Fallback assumes the 1000 ms monitoring interval.
        df["elapsed_minutes"] = (
            pd.Series(range(len(df)), dtype=float) / 60
        )

    df.to_csv(
        OUT / f"{file.stem}_parsed.csv",
        index=False
    )

    series[model] = df

    summary.append({
        "Model": model,
        "Monitoring min": round(
            df["elapsed_minutes"].iloc[-1], 2
        ),
        "Avg GPU %": round(
            df["gpu_activity_pct"].mean(), 2
        ),
        "Max GPU %": round(
            df["gpu_activity_pct"].max(), 2
        ),
        "GPU active samples %": round(
            df["gpu_activity_pct"].gt(0).mean() * 100, 2
        ),
        "Avg RAM MB": round(
            df["ram_used_mb"].mean(), 1
        ),
        "Peak RAM MB": round(
            df["ram_used_mb"].max(), 1
        ),
        "Peak GPU temp C": round(
            df["gpu_temp_c"].max(), 1
        ),
        "Avg GPU+SoC W": round(
            df["gpu_soc_power_w"].mean(), 2
        ),
    })


if not summary:
    raise SystemExit(
        "No logs found. Check filenames in ~/jetson-ai-tests/"
    )

report = pd.DataFrame(summary)

report.to_csv(
    OUT / "lwf_comparison.csv",
    index=False
)

print("\n========== LWF RESOURCE COMPARISON ==========\n")
print(report.to_string(index=False))
print("\n=============================================\n")


charts = {
    "gpu_activity_pct": (
        "GPU activity (%)", "gpu_activity.png"
    ),
    "ram_used_mb": (
        "System RAM used (MB)", "system_ram.png"
    ),
    "gpu_temp_c": (
        "GPU temperature (C)", "gpu_temperature.png"
    ),
    "gpu_soc_power_w": (
        "GPU + SoC rail power (W)", "gpu_soc_power.png"
    ),
}

for column, (ylabel, filename) in charts.items():
    fig, ax = plt.subplots(figsize=(11, 4.5))
    plotted = False

    for name, df in series.items():
        if df[column].notna().any():
            ax.plot(
                df["elapsed_minutes"],
                df[column],
                label=name,
                linewidth=1
            )
            plotted = True

    if plotted:
        ax.set(
            xlabel="Minutes since monitoring started",
            ylabel=ylabel,
            title=ylabel + " by LwF experiment"
        )
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / filename, dpi=140)

    plt.close(fig)


print("Analysis completed!")
print(f"Results saved to: {OUT}")

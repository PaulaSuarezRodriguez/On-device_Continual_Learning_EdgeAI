import re
from pathlib import Path
from statistics import mean

BASE = Path.home() / "PycharmProjects/FurtherExperiments_ExemplarFreeClass-IL_EdgeAI/jetson-ai-tests"
OUT = BASE / "interpret_jetson"
OUT.mkdir(parents=True, exist_ok=True)

LOGS = {
    "People": "people_lwf_timed_tegrastats.log",
    "Nature": "nature_lwf_timed_tegrastats.log",
    "Outdoors": "outdoors_lwf_timed_tegrastats.log",
    "Objects & vehicles": "objects_and_vehicles_lwf_timed_tegrastats.log",
}
for model, filename in LOGS.items():
    file = BASE / filename

    if not file.is_file():
        print(f"MISSING: {file}")
        continue

    lines = file.read_text(errors="replace").splitlines() ###lines = log_file.read_text(errors="replace").splitlines()

    gpu_utilization = []
    ram_usage = []
    gpu_temperatures = []
    gpu_soc_power = []
    ram = []
    swap = []

    for line in lines:
        # Skip blank lines and commented-out lines
        if not line.strip() or line.lstrip().startswith("#"):
            continue

        # GPU utilization (%)
        match = re.search(r"GR3D_FREQ\s+(\d+)%", line)
        if match:
            gpu_utilization.append(int(match.group(1)))

        # Total system RAM used (MB)
        match = re.search(r"RAM\s+(\d+)/(\d+)MB", line)
        if match:
            ram_usage.append(int(match.group(1)))

        # GPU temperature (C)
        match = re.search(r"\bgpu@([\d.]+)C", line, re.IGNORECASE)
        if match:
            gpu_temperatures.append(float(match.group(1)))

        # GPU + SoC power rail (mW)
        match = re.search(r"VDD_GPU_SOC\s+(\d+)mW", line)
        if match:
            gpu_soc_power.append(int(match.group(1)))

        match = re.search(r"\bRAM\s+(\d+)/(\d+)MB", line)
        if match:
            ram.append(int(match.group(1)))
            total_ram = int(match.group(2))

        match = re.search(r"\bSWAP\s+(\d+)/(\d+)MB", line)
        if match:
            swap.append(int(match.group(1)))


    print(f"\n========== JETSON TRAINING RESOURCE REPORT of {model} ==========\n")

    print("Total log lines:", len(lines))

    if gpu_utilization:
        print("\nGPU UTILIZATION")
        print(f"Average: {mean(gpu_utilization):.2f}%")
        print(f"Maximum: {max(gpu_utilization)}%")
        print(f"Minimum: {min(gpu_utilization)}%")

    if ram_usage:
        print("\nSYSTEM RAM USAGE")
        print(f"Average: {mean(ram_usage):.2f} MB")
        print(f"Maximum: {max(ram_usage)} MB")
        print(f"Minimum: {min(ram_usage)} MB")

    if gpu_temperatures:
        print("\nGPU TEMPERATURE")
        print(f"Average: {mean(gpu_temperatures):.2f} C")
        print(f"Maximum: {max(gpu_temperatures):.2f} C")

    if gpu_soc_power:
        print("\nGPU + SOC POWER RAIL")
        print(f"Average: {mean(gpu_soc_power)/1000:.2f} W")
        print(f"Maximum: {max(gpu_soc_power)/1000:.2f} W")

    print(f"\n========== RAM and SWAP new measurements ==========")
    if ram:
        print(f"First recorded RAM: {ram[0]:,} MB")
        print(f"Minimum recorded RAM: {min(ram):,} MB")
        print(f"Peak recorded RAM: {max(ram):,} MB")
        print(f"Available system RAM: {total_ram:,} MB")
        print(f"Peak recorded RAM percentage: {100 * max(ram) / total_ram:.1f}%")

    if swap:
        print(f"Peak swap usage: {max(swap):,} MB")

    print("\n=====================================================\n")


"""Add measured single-GPU allocation intervals without double counting shared trajectories."""

from collections import Counter
import json
from pathlib import Path
import sys


def receipts(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def measure(root):
    """Account for each training, generation and evaluation attempt, plus isolated CPU grading."""
    charges = []
    for path in sorted((root / "runs").rglob("attempts.jsonl")):
        for entry in receipts(path):
            group = path.relative_to(root / "runs").parts[0]
            charges.append(
                {
                    "stage": group + " training",
                    "run": str(path.parent.relative_to(root)),
                    "success": entry["exit_code"] == 0,
                    "gpu": entry["gpu"],
                    "seconds": entry["seconds"],
                }
            )
    for parent in (root / "inputs", root / "calibration", root / "results/capabilities"):
        for path in sorted(parent.rglob("*-attempts.jsonl")):
            if path.name not in ("questions-attempts.jsonl", "capabilities-attempts.jsonl"):
                continue
            if path.name.startswith("questions"):
                stage = "probe drafting" if parent.name == "calibration" else "probe generation"
            else:
                stage = "interrupted capability evaluation" if parent.name == "calibration" else "capability evaluation"
            for entry in receipts(path):
                charges.append(
                    {
                        "stage": stage,
                        "run": str(path.parent.relative_to(root)),
                        "success": entry["exit_code"] == 0,
                        "gpu": entry["gpu"],
                        "seconds": entry["elapsed"],
                    }
                )
    hours = Counter()
    for entry in charges:
        hours[entry["stage"]] += entry["seconds"] / 3600
    cpu = sum(
        json.loads(p.read_text())["seconds_cpu_runner"]
        for p in (root / "results/capabilities").rglob("grader.json")
    )
    result = {
        "device": "NVIDIA L40S",
        "gpu_hours": dict(hours),
        "total_gpu_hours": sum(hours.values()),
        "cpu_grader_wall_hours": cpu / 3600,
        "intervals": charges,
        "scope": "GPU-worker container launch through exit, including startup, scoring and checkpoint I/O. "
        "Training fits shared across experiments appear once. Concurrent GPU seconds are additive.",
    }
    (root / "results").mkdir(exist_ok=True)
    (root / "results/costs.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    result = measure(Path(sys.argv[1]))
    print(json.dumps(result["gpu_hours"], indent=2))

"""Dispatch the compute-matched controls against the frozen 180-day archive."""

import json
from pathlib import Path
import sys

from dispatch import run_fits

ROOT = Path(__file__).resolve().parents[2]


def replay():
    budget = json.loads((ROOT / "docs/compute-matched-180d-355m/budget.json").read_text())
    ppm = str(budget["replay"]["ppm"])
    worker = str(ROOT / "scripts/experiment345_worker.py")
    run_fits("matched-dated", [("compute_replay", s) for s in (0, 1)],
             lambda _, seed, gpu: [worker, "dated", "standard_replay", str(seed), gpu,
                                   "--replay-ppm", ppm, "--compute-matched"])


if __name__ == "__main__" and sys.argv[1:] == ["replay"]:
    replay()

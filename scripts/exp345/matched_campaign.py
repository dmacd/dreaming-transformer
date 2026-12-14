"""Dispatch the compute-matched controls against the frozen 180-day archive."""

import json
from pathlib import Path
import sys

from dispatch import run_fits
from dispatch import STUDY
from measure import run_queue

ROOT = Path(__file__).resolve().parents[2]


def replay():
    budget = json.loads((ROOT / "docs/compute-matched-180d-355m/budget.json").read_text())
    ppm = str(budget["replay"]["ppm"])
    worker = str(ROOT / "scripts/experiment345_worker.py")
    run_fits("matched-dated", [("compute_replay", s) for s in (0, 1)],
             lambda _, seed, gpu: [worker, "dated", "standard_replay", str(seed), gpu,
                                   "--replay-ppm", ppm, "--compute-matched"])


def iid():
    worker = str(ROOT / "scripts/experiment345_worker.py")
    run_fits("matched-dated", [("pooled_iid", s) for s in (0, 1)],
             lambda arm, seed, gpu: [worker, "dated", arm, str(seed), gpu, "--compute-matched"])


def capabilities(arm):
    keys = []
    for seed in (0, 1):
        if arm == "compute_replay":
            slots = range(30, 181, 30)
        else:
            folder = STUDY / "runs/matched-dated" / f"seed-{seed}" / arm
            if not (folder / "complete.json").is_file():
                raise ValueError("Collect pooled checkpoints after validation selection")
            slots = sorted(map(int, json.loads((folder / "snapshots/index.json").read_text())))
        keys.extend(("matched-dated", seed, arm, n) for n in slots)
    run_queue("capabilities", "matched-dated", keys)


if __name__ == "__main__":
    mode, = sys.argv[1:]
    if mode == "replay":
        replay()
    elif mode == "iid":
        iid()
        capabilities("pooled_iid")
    elif mode == "replay-benchmarks":
        capabilities("compute_replay")
    else:
        raise ValueError(mode)

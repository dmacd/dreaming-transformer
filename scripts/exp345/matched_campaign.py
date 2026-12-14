"""Dispatch the compute-matched controls against the frozen 180-day archive."""

import json
from pathlib import Path
import sys
import time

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


def close_iid():
    dirs = [STUDY / "runs/matched-dated" / f"seed-{seed}/pooled_iid" for seed in (0, 1)]
    while not all((p / "complete.json").is_file() for p in dirs):
        time.sleep(20)
    extensions = [("pooled_iid", s) for s, p in enumerate(dirs)
                  if json.loads((p / "selection.json").read_text())["reason"] == "learning_budget"]
    if extensions:
        worker = str(ROOT / "scripts/experiment345_worker.py")
        run_fits("iid-allocation", list(extensions), lambda arm, seed, gpu:
                 [worker, "dated", arm, str(seed), gpu, "--compute-matched", "--extend-iid"])
    for p in dirs:
        result = json.loads((p / "selection.json").read_text())
        if result["reason"] not in ("allocation_budget", "validation"):
            raise ValueError("Pooled fit stopped before its full allocation")
        receipt = p / "allocation-complete.json"
        receipt.write_text(json.dumps({"reason": result["reason"], "selected_index": result["selected_index"]}) + "\n")
    if extensions:
        keys = [("matched-dated", s, arm, json.loads((dirs[s] / "selection.json").read_text())["selected_index"])
                for arm, s in extensions]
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
    elif mode == "close-iid":
        close_iid()
    else:
        raise ValueError(mode)

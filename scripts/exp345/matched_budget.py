"""Set the 180-day controls' budgets exclusively from previously measured runtimes."""

import csv
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from statistics import linear_regression, mean
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from dreaming_transformer.standard_replay import mixed_batches

OUT = ROOT / "docs/compute-matched-180d-355m/budget.json"


def table(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


@lru_cache(maxsize=None)
def physical_rows(old):
    return sum(len(b.fresh) + len(b.history) for b in mixed_batches(tuple(range(16)), range(old)))


def projected_rows(ppm):
    counts = [(h * ppm + 999_999) // 1_000_000 for h in range(0, 180 * 608, 16)]
    return sum(map(physical_rows, counts)), sum(counts), counts[-1]


def calibrate():
    previous = ROOT / "docs/standard-replay-355m"
    original = ROOT / "docs/experiment345-355m"
    files = [previous / "dated-batches.csv", previous / "dated-runs.csv", original / "dated-resources.csv"]
    batches, standard, resources = map(table, files)
    fits = {int(x["seed"]): float(x["measured_gpu_hours"]) for x in resources if x["arm"] == "finetune_free"}
    if set(fits) != {0, 1} or len(batches) != 360 or len(standard) != 2:
        raise ValueError("Expected both completed dreaming and replay trajectories")
    x = [int(r["historical"]) + int(r["physical_fresh"]) for r in batches]
    y = [float(r["seconds"]) for r in batches]
    slope, intercept = linear_regression(x, y)
    extra = mean(float(r["gpu_hours"]) for r in standard) * 3600 - sum(y) / 2

    def hours(ppm):
        return (180 * intercept + slope * projected_rows(ppm)[0] + extra) / 3600

    target = mean(fits.values())
    lo, hi = 2000, 4000
    if not hours(lo) < target < hours(hi):
        raise ValueError("Original fraction and doubled fraction must bracket the GPU budget")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if hours(mid) < target:
            lo = mid
        else:
            hi = mid
    ppm = min((lo, hi), key=lambda p: abs(hours(p) - target))
    rows, history, last = projected_rows(ppm)
    learning = {}
    for seed in fits:
        arm = f"seed-{seed}/finetune_free"
        archive = original / f"evidence/dated/seed-{seed}-finetune_free.tar.gz"
        files.append(archive)
        with tarfile.open(archive) as members:
            records = json.load(members.extractfile(f"{arm}/records.json"))
        timers = ["t_text", "t_dreams", "t_gen", "t_targets", "t_writer"]
        learning[seed] = {t: sum(r["day"][t] for r in records[1:]) for t in timers}
    return {
        "target": "same-seed nightly dreaming, single L40S, 180 UTC dates",
        "whole_fit_hours": fits, "dream_learning_seconds": {s: sum(v.values()) for s, v in learning.items()},
        "dream_timer_seconds": learning, "whole_fit_relative_tolerance": 0.02,
        "benchmark_evaluation": "separately costed for all methods",
        "replay": {"ppm": ppm, "predicted_whole_fit_hours": hours(ppm), "optimizer_updates": 6840,
                   "fresh_windows": 109440, "historical_draws": history, "final_update_historical": last,
                   "physical_window_presentations": rows, "per_day_overhead_seconds": intercept,
                   "seconds_per_physical_window": slope, "outside_night_seconds": extra,
                   "fit": "pooled OLS on 360 previous replay nights, then mean observed off-night time",
                   "sample_rule": "ceil(ppm * previously arrived training windows / 1,000,000), uniform within update"},
        "iid": {"pool": "all 109440 official training windows, shuffled without replacement each epoch",
                "batch_size": 16, "lr": 3e-5, "validation_every_updates": 3420,
                "validation": "equal mean of source-specific CE on the independent monthly banks",
                "early_stop": "two successive scheduled validations above the best observed value; restore best",
                "selection": "minimum validation loss through the stopping point or budget, earliest on ties",
                "ceilings": "same-seed dreaming active learning seconds and whole-fit allocation; time evaluation separately",
                "seeds": [0, 1]},
        "inputs_sha256": {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in files},
    }


if __name__ == "__main__":
    data = calibrate()
    if OUT.exists() and json.loads(OUT.read_text()) != json.loads(json.dumps(data)):
        raise ValueError("Existing budget disagrees with the prior measurements")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data["replay"]))

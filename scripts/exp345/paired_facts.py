"""Compare factual gains on the same exposure dates, holding both training seeds together."""

from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np


def paired_effects(source, destination):
    """Resample dates jointly across exposure groups and methods for each stated age."""
    with source.open() as file:
        last = max(int(row["lesson"]) for row in csv.DictReader(file))
    values = defaultdict(dict)
    with source.open() as file:
        for row in csv.DictReader(file):
            lesson, age = int(row["lesson"]), int(row["age"])
            if row["phase"] == "pre":
                phases = [("pre", "base")]
            else:
                labels = [str(age)] if age in (0, 1, 7, 30, 90) else []
                if lesson + age == last:
                    labels.append("endpoint")
                phases = [(phase, "pre") for phase in labels]
                phases.extend((phase, "post") for phase in labels if phase != "0")
            for phase, reference in phases:
                key = row["arm"], row["date"], int(row["seed"]), row["split"]
                values[phase, reference][key] = [
                    float(row[f"delta_{reference}_logp"]), float(row[f"delta_{reference}_acc"])
                ]
    rows = []
    for (phase, reference), observed in values.items():
        dates = sorted({date for _, date, _, _ in observed})
        arms = sorted({arm for arm, _, _, _ in observed})
        # Date × seed × metric. The same held-out date and seed supplies each subtraction.
        gains = {}
        for arm in arms:
            def for_split(split):
                return np.array([[observed[arm, date, seed, split] for seed in (0, 1)] for date in dates])

            gains[arm] = for_split("train") - for_split("holdout")
        contrasts = {(arm, ""): gain for arm, gain in gains.items()}
        ordinary = "finetune_nodream"
        if ordinary in gains:
            contrasts.update({(arm, ordinary): gain - gains[ordinary] for arm, gain in gains.items() if arm != ordinary})
        if "replay_stored" in gains and "finetune_free" in gains:
            contrasts["replay_stored", "finetune_free"] = gains["replay_stored"] - gains["finetune_free"]
        if "standard_replay" in gains:
            for comparator in ("finetune_free", "replay_stored"):
                if comparator in gains:
                    contrasts["standard_replay", comparator] = gains["standard_replay"] - gains[comparator]
        if "compute_replay" in gains:
            for comparator in ("finetune_free", "standard_replay"):
                if comparator in gains:
                    contrasts["compute_replay", comparator] = gains["compute_replay"] - gains[comparator]
        daily = np.stack([gain.mean(axis=1) for gain in contrasts.values()], axis=1)
        rng = np.random.default_rng(3452026)
        chunks = []
        for start in range(0, 20_000, 200):
            draws = rng.integers(len(dates), size=(min(200, 20_000 - start), len(dates)))
            chunks.append(daily[draws].mean(axis=1))
        low, high = np.quantile(np.concatenate(chunks), [0.025, 0.975], axis=0)
        for i, ((arm, comparator), gain) in enumerate(contrasts.items()):
            per_seed = gain.mean(axis=0)
            for j, metric in enumerate(("gold_logp", "accuracy")):
                rows.append((phase, reference, arm, comparator, metric, len(dates),
                             *per_seed[:, j], per_seed[:, j].mean(), low[i, j], high[i, j]))
    with destination.open("w") as file:
        writer = csv.writer(file)
        writer.writerow(("phase", "change_from", "arm", "subtract_arm", "metric", "paired_dates",
                         "seed_0", "seed_1", "mean", "low_95", "high_95"))
        writer.writerows(rows)


if __name__ == "__main__":
    paired_effects(Path(sys.argv[1]), Path(sys.argv[2]))

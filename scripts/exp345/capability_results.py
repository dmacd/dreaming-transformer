"""Paired checkpoint changes, including reduced-shot strata and scores at the floor."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path

import numpy as np


def load_rows(p):
    with gzip.open(p, "rt") as reader:
        return list(map(json.loads, reader))


def wilson(success, n):
    z = 1.959963984540054
    p = success / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * sqrt((p * (1 - p) + z * z / (4 * n)) / n) / (1 + z * z / n)
    return max(0, center - radius), min(1, center + radius)


def contrast(groups, seed):
    """Resample paired item differences within MMLU subject using their exact multinomial."""
    random = np.random.default_rng(seed)
    draws = np.zeros(20000)
    total = success = start = 0
    for items in groups.values():
        a, b = map(np.asarray, zip(*items))
        counts = np.bincount((a - b + 1).astype(int), minlength=3)
        sampled = random.multinomial(len(a), counts / len(a), size=len(draws))
        draws += sampled[:, 2] - sampled[:, 0]
        success += sum(a)
        start += sum(b)
        total += len(a)
    lower, upper = np.quantile(draws / total, [0.025, 0.975])
    lo, hi = wilson(success, total)
    return {
        "items": total,
        "correct": int(success),
        "base_correct": int(start),
        "score": success / total,
        "score_low": lo,
        "score_high": hi,
        "delta": (success - start) / total,
        "delta_low": lower,
        "delta_high": upper,
    }


def collect(directory, bank):
    observed = {}
    for name in bank:
        rows = load_rows(directory / f"{name}.jsonl.gz")
        if name == "humaneval":
            grades = {r["id"]: r["correct"] for r in load_rows(directory / "humaneval-grades.jsonl.gz")}
            for r in rows:
                if "response" in r:
                    r["correct"] = grades[r["id"]]
        values = {r["id"]: r["correct"] for r in rows if "correct" in r}
        if values.keys() != {i for i, r in bank[name].items() if r["fits"]}:
            raise ValueError(f"Incomplete item scores in {directory}/{name}")
        observed[name] = values
    return observed


def summarize(root, output, group):
    result_root = root / "results/capabilities"
    prompt_root = root / "inputs/capabilities"
    task_names = [p.name.split(".")[0] for p in sorted(prompt_root.glob("*.jsonl.gz"))]
    if group in ("dated", "standard-dated", "matched-dated"):
        task_names = ["hellaswag", "pubmedqa", "humaneval"]
    bank = {
        name: {
            r["id"]: {k: r[k] for k in ("fits", "shots", "requested")}
            for r in load_rows(prompt_root / f"{name}.jsonl.gz")
        }
        for name in task_names
    }
    base_dir = result_root / "core/seed-0/finetune_free/night-0000"
    base = collect(base_dir, bank)
    rows, coverage, reloads, snapshots = [], [], [], []
    evaluator = json.loads((base_dir / "checkpoint.json").read_text())["evaluator_sha256"]
    bank_hashes = {
        n: json.loads((prompt_root / (n + ".json")).read_text())["prompt_sha256"] for n in task_names
    }
    for name, data in bank.items():
        hist = Counter(str(r["shots"]) if r["fits"] else "unscorable" for r in data.values())
        coverage.extend(
            {"task": name, "requested": next(iter(data.values()))["requested"], "shots_used": k, "items": v}
            for k, v in hist.items()
        )
    files = sorted((result_root / group).glob("seed-*/*/night-*/complete.json"))
    if group == "matched-dated":
        expected = {(s, "compute_replay", n) for s in (0, 1) for n in range(30, 181, 30)}
        budget = root / "results/matched-budget.json"
        if budget.exists() and json.loads(budget.read_text())["replay"]["ppm"] is None:
            expected = set()
        for s in (0, 1):
            fit = root / "runs" / group / f"seed-{s}/pooled_iid"
            selected = json.loads((fit / "selection.json").read_text())["selected_index"]
            expected.update((s, "pooled_iid", i) for i in range(1, selected + 1))
        actual = {(int(f.parents[2].name.split("-")[1]), f.parents[1].name, int(f.parent.name.split("-")[1]))
                  for f in files}
        if actual != expected:
            raise ValueError(f"Missing or unexpected matched-control checkpoints: {expected ^ actual}")
    else:
        counts = {"core": 16, "dated": 60, "standard-dated": 12}
        if group == "dated":
            manifest = json.loads((root / "inputs/dated/stream.json").read_text())
            if manifest.get("source_balance") or manifest.get("model") == "allenai/OLMo-2-1124-7B":
                counts["dated"] = 48
        if len(files) != counts[group]:
            raise ValueError(f"Missing checkpoints for {group}: {len(files)}")
    for f in files:
        folder = f.parent
        settings = json.loads((folder / "checkpoint.json").read_text())
        if settings["evaluator_sha256"] != evaluator or any(settings["reload"].values()):
            raise ValueError(f"Evaluator or weight reload differs at {folder}")
        seed_dir, arm = folder.parent.parent.name, folder.parent.name
        night = int(folder.name.split("-")[1])
        storage = root / "runs" / group / seed_dir / arm / "snapshots"
        if json.loads((storage / "index.json").read_text())[str(night)] != settings["snapshot"]:
            raise ValueError(f"The retained snapshot index differs from the evaluated weights at {folder}")
        shards = settings.get("shards_sha256", {"model.safetensors": settings["weights_sha256"]})
        for name, digest in shards.items():
            if Path(name).name != name:
                raise ValueError(f"Invalid shard path in {folder}")
            weights = storage / settings["snapshot"] / name
            if weights.is_file():
                size = weights.stat().st_size
            else:
                packed = storage.parent / "snapshot-deltas" / settings["snapshot"]
                info = json.loads((packed / "delta.json").read_text())["shards"][name]
                if info["sha256"] != digest:
                    raise ValueError(f"Archived weights differ from evaluation at {packed}")
                size = info["bytes"]
                weights = packed / (name + ".delta")
            snapshots.append({
                "group": group, "seed": int(seed_dir.split("-")[1]), "arm": arm, "night": night,
                "path_from_study_root": str(weights.relative_to(root)), "bytes": size,
                "sha256_at_evaluation": digest,
            })
        for name in task_names:
            receipt = json.loads((folder / (name + ".json")).read_text())
            if receipt["prompt_sha256"] != bank_hashes[name]:
                raise ValueError(f"Task requests changed at {folder}/{name}")
        for name, loss in json.loads((folder / "reload-losses.json").read_text()).items():
            if not all(np.isfinite(x) for x in loss.values()):
                raise ValueError(f"Nonfinite reloaded loss in {folder}/{name}")
            reloads.append(
                {
                    "seed": int(folder.parent.parent.name.split("-")[1]),
                    "arm": folder.parent.name,
                    "night": int(folder.name.split("-")[1]),
                    "snapshot": settings["snapshot"],
                    "weights_sha256": settings["weights_sha256"],
                    "bank": name,
                    **loss,
                }
            )
        values = collect(folder, bank)
        by = defaultdict(lambda: defaultdict(list))
        for name, entries in values.items():
            task = "mmlu" if name.startswith("mmlu_") else name
            for i, correct in entries.items():
                r = bank[name][i]
                for stratum in ("all", "specified" if r["shots"] == r["requested"] else "reduced"):
                    by[task, stratum][name].append((correct, base[name][i]))
        for (task, stratum), groups in sorted(by.items()):
            key = "/".join((group, folder.parent.parent.name, folder.parent.name, folder.name, task, stratum))
            seed = int.from_bytes(sha256(key.encode()).digest()[:8], "little")
            result = contrast(groups, seed)
            rows.append(
                {
                    "seed": int(folder.parent.parent.name.split("-")[1]),
                    "arm": folder.parent.name,
                    "night": int(folder.name.split("-")[1]),
                    "task": task,
                    "coverage": stratum,
                    **result,
                }
            )
    output.mkdir(exist_ok=True, parents=True)
    for name, data in (
        (group + "-capabilities", rows),
        ("context-coverage", coverage),
        (group + "-reload-validation", reloads),
        (group + "-checkpoint-index", snapshots),
    ):
        if group != "core" and name == "context-coverage":
            continue
        with (output / (name + ".csv")).open("w") as f:
            writer = csv.DictWriter(f, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("group", choices=("core", "dated", "standard-dated", "matched-dated"))
    args = p.parse_args()
    summarize(args.root, args.output, args.group)

"""Collect the immutable manifests and decisions without copying weights or private caches."""

from collections import Counter, defaultdict
import gzip
from random import Random
from statistics import mean
from hashlib import sha256
import json
import shutil

from balance import SOURCES, validate_balance
from collect_balanced import ARCHIVES, DAYS, INVENTORY, ROOT
from olmo7_campaign import read, write

OUT = ROOT / "receipts"


def copy(source, destination):
    destination.parent.mkdir(exist_ok=True, parents=True)
    if destination.is_file() and destination.read_bytes() != source.read_bytes():
        raise ValueError(f"Previously published evidence changed: {destination}")
    if not destination.is_file():
        shutil.copy2(source, destination)


def acquisition_by_category(study, output):
    """Secondary diagnostic. Average seeds within a day and resample whole dates jointly."""
    stream = study / "inputs/pilot"
    days = read(stream / "stream.json")["dates"]
    bank = {q["id"]: q for q in map(json.loads, gzip.open(stream / "probes.jsonl.gz", "rt"))}
    values = defaultdict(list)
    for seed in (0, 1):
        folder = study / f"runs/pilot/seed-{seed}/finetune_nodream/facts"
        for night, day in enumerate(days, 1):
            def rows(phase):
                with gzip.open(folder / f"{phase}-{night:04d}.jsonl.gz", "rt") as f:
                    return {x["id"]: x for x in map(json.loads, f)}
            before, after = rows("pre"), rows("night")
            if set(before) != {i for i, q in bank.items() if q["date"] == day}:
                raise ValueError("Probe day changed")
            for i, row in before.items():
                q = bank[i]
                for metric in ("gold_logp", "correct"):
                    values[day, q["source"], q["split"], metric].append(after[i][metric] - row[metric])
    rng = Random(3452026)
    draws = [rng.choices(range(len(days)), k=len(days)) for _ in range(20000)]
    results = {}
    for category in (*SOURCES, "all_except_code", "all"):
        sources = ([category] if category in SOURCES else
                   [s for s in SOURCES if s != "code" or category == "all"])
        metrics = {}
        for metric in ("gold_logp", "correct"):
            data = {side: [mean(x for s in sources for x in values[d, s, side, metric]) for d in days]
                    for side in ("train", "holdout")}
            delta = [a - b for a, b in zip(data["train"], data["holdout"], strict=True)]
            sampled = sorted(sum(delta[i] for i in draw) / len(days) for draw in draws)
            metrics[metric] = {"train": mean(data["train"]), "holdout": mean(data["holdout"]),
                               "difference": mean(delta), "paired_95": [sampled[499], sampled[19499]]}
        results[category] = metrics
    gate = read(study / "results/pilot/gate.json")
    if abs(results["all"]["gold_logp"]["difference"] - gate["scores"]["logp"]["difference"]["mean"]) > 1e-8:
        raise ValueError("Category-level means disagree with primary acquisition")
    write(output, {"days": len(days), "seeds": [0, 1], "bootstrap_replicates": len(draws),
                   "scope": "Secondary post-minus-pre diagnostic, same dates resampled for both groups and seeds. No change to the pilot gate.",
                   "categories": results})


def collect():
    receipts = [p["name"] for p in read(INVENTORY)] + [f"weather/{day}.zip" for day in DAYS]
    if all((ARCHIVES / (n + ".json")).is_file() for n in receipts):
        write(OUT / "source-archives.json", [read(ARCHIVES / (n + ".json")) for n in sorted(receipts)])
    for scale, study in [("355m", ROOT / "study"), ("7b", ROOT / "study/olmo7")]:
        for period in ("pilot", "dated"):
            source, dest = study / "inputs" / period, OUT / scale / period
            if not (source / "corpus-audit.json").is_file():
                continue
            manifest = read(source / "stream.json")
            validate_balance(manifest)
            audit = read(source / "corpus-audit.json")
            if audit["manifest_sha256"] != sha256((source / "stream.json").read_bytes()).hexdigest():
                raise ValueError("Stale corpus audit")
            for name in ("stream.json", "corpus-audit.json"):
                copy(source / name, dest / name)
            summary = {}
            for s in SOURCES:
                values = [row[s]["train"] for row in manifest["volume"].values()]
                summary[s] = {"train": sum(values), "minimum_daily": min(values),
                              "maximum_daily": max(values), "histogram": dict(Counter(values)),
                              "validation": sum(v[s]["holdout"] for v in manifest["volume"].values())}
            write(dest / "mix.json", summary)
            if (source / "scope-review.json").is_file() and (source / "probe-audit.json").is_file():
                for name in ("scope-review.json", "probe-audit.json", "probes.json", "probes.jsonl.gz"):
                    copy(source / name, dest / name)
                for path in sorted((study / "inputs").glob(period + "-part-*/probes.json")):
                    copy(path, dest / "writers" / (path.parent.name + ".json"))
            print(scale, period, summary, flush=True)
        for name in ("pilot/gate.json", "pilot/projected-cost.json", "pilot/projected-cost-7b.json",
                     "pilot/official-cost-forecast.json", "pilot/restart-verification.json",
                     "standard-replay/selection.json", "standard-replay/restart.json",
                     "standard-replay/restart-verification.json", "matched-budget.json",
                     "dated-allocation-verification.json"):
            source = study / "results" / name
            if source.is_file():
                copy(source, OUT / scale / name)
        if (study / "results/pilot/gate.json").is_file():
            acquisition_by_category(study, OUT / scale / "pilot/source-acquisition.json")
        cache = study / "control/precision-pilot/cache.json"
        if cache.is_file():
            copy(cache, OUT / scale / "pilot/cache.json")
        timing = study / "runs/pilot/seed-0/finetune_nodream/scorer-timing.json"
        if timing.is_file():
            copy(timing, OUT / scale / "pilot/scorer-timing.json")
        for effects in (study / "results/pilot").glob("category-*-effects.csv"):
            copy(effects, OUT / scale / "pilot" / effects.name)
        verification = study / "runs/restart-validation/seed-1/finetune_nodream/verification.json"
        if verification.is_file():
            copy(verification, OUT / scale / "pilot/restart-verification.json")
    write(OUT / "sha256.json", {str(p.relative_to(OUT)): sha256(p.read_bytes()).hexdigest()
                                for p in sorted(OUT.rglob("*")) if p.is_file() and p.name != "sha256.json"})


if __name__ == "__main__":
    collect()

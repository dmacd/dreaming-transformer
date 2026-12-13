"""Verify the returned replay archives against the original questions and frozen benchmark items."""

from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean
import sys
import tarfile

from verify_delivery import check_factual_scores, file_digest, scores


def bank(inputs, period, nights):
    by_date, gold = defaultdict(set), {}
    path = inputs / f"{period}-probes.jsonl.gz"
    if file_digest(path) != json.loads((inputs / f"{period}-probes.json").read_text())["sha256"]:
        raise ValueError(f"Changed {period} question bank")
    with gzip.open(path, "rt") as file:
        for q in map(json.loads, file):
            by_date[q["date"]].add(q["id"])
            gold[q["id"]] = q["gold"]
    expected = {("base", 0): set(gold)}
    seen = set()
    for n, date in enumerate(sorted(by_date)[:nights], 1):
        seen = seen | by_date[date]
        expected["pre", n], expected["night", n] = by_date[date], seen
    return gold, expected


def verify(study, original):
    inputs = original / "inputs"
    tasks = {}
    with tarfile.open(inputs / "capability-requests.tar.gz", "r|gz") as archive:
        for member in archive:
            task = Path(member.name).name.removesuffix(".jsonl.gz")
            if task in ("hellaswag", "humaneval", "pubmedqa"):
                tasks[task] = {r["id"] for r in scores(archive, member)}
    tasks["humaneval-grades"] = tasks["humaneval"]
    selection = json.loads((study / "selection.json").read_text())
    trials = {r["records_sha256"]: r for r in selection["trials"]}
    earlier_replay = json.loads((original.parent / "experiment1-355m/results.json").read_text())
    with (study / "core-runs.csv").open() as file:
        short_arrivals = {int(r["seed"]): r["arrivals_sha256"] for r in csv.DictReader(file)}
    stream = json.loads((inputs / "dated-stream.json").read_text())
    holdout_counts = {s: sum(day[s]["holdout"] for day in stream["volume"].values()) for s in stream["sources"]}
    observed_scores = {}
    dutch_gap = {}
    endpoint_holdouts = {}
    receipt = {}
    for group, runs, nights in (("pilot", 8, 14), ("restart", 1, 3), ("core", 2, 38),
                               ("dated", 2, 180), ("capabilities", 2, 180)):
        directory = study / "evidence" / group
        entries = json.loads((directory / "archives.json").read_text())
        if len(entries) != runs:
            raise ValueError(f"Missing {group} archives")
        gold, expected = {}, {}
        if group in ("pilot", "restart", "dated"):
            gold, expected = bank(inputs, "dated" if group == "dated" else "pilot", nights)
        totals, maximum = Counter(), 0.0
        for entry in entries:
            path = directory / entry["archive"]
            if path.stat().st_size != entry["bytes"] or file_digest(path) != entry["sha256"]:
                raise ValueError(f"Archive checksum or size mismatch: {path}")
            seen, members, caps = set(), set(), set()
            arrivals = {}
            gap_draws = []
            with tarfile.open(path, "r|gz") as archive:
                for member in archive:
                    if not member.isfile():
                        continue
                    if member.name in members:
                        raise ValueError(f"Repeated member: {member.name}")
                    members.add(member.name)
                    name = Path(member.name)
                    if group == "pilot" and name.name == "records.json":
                        raw = archive.extractfile(member).read()
                        trial = trials[sha256(raw).hexdigest()]
                        source_scores = json.loads(raw)[-1]["all_dates_holdout"]
                        score = mean(r["ce"] for r in source_scores.values())
                        if source_scores != trial["sources"] or score != trial["score"]:
                            raise ValueError(f"Pilot decision differs from {member.name}")
                        observed_scores[trial["ppm"], trial["seed"]] = score
                    elif group == "dated" and name.name == "records.json":
                        source_scores = json.load(archive.extractfile(member))[-1]["all_dates_holdout"]
                        if ({s: r["windows"] for s, r in source_scores.items()} != holdout_counts
                                or any(not isfinite(r["ce"]) for r in source_scores.values())):
                            raise ValueError(f"Incorrect final held-out text coverage: {path}")
                        seed = int(path.name.split("-")[1])
                        endpoint_holdouts[seed] = {"source_balanced_ce": mean(r["ce"] for r in source_scores.values()),
                                                   "sources": source_scores}
                    elif group == "core" and name.parent.name == "batches" and name.name.startswith("night-"):
                        n = int(name.stem.split("-")[1])
                        trace = json.load(archive.extractfile(member))
                        arrivals[n] = trace["current_windows"]
                        if n > 20:
                            gap_draws.extend(i for _, _, old, _ in trace["updates"] for i in old)
                    elif name.parent.name == "facts" and name.name.endswith(".jsonl.gz"):
                        phase, n = name.name.split(".")[0].split("-")
                        key = phase, int(n)
                        count, error = check_factual_scores(archive, member, gold, expected[key])
                        totals[phase] += count
                        maximum = max(maximum, error)
                        seen.add(key)
                    elif group == "capabilities" and name.name.endswith(".jsonl.gz"):
                        task = name.name.removesuffix(".jsonl.gz")
                        ids = [r["id"] for r in scores(archive, member)]
                        if len(ids) != len(tasks[task]) or set(ids) != tasks[task]:
                            raise ValueError(f"Different benchmark items: {member.name}")
                        n = int(name.parent.name.split("-")[1])
                        caps.add((n, task))
                        totals["isolated_grades" if task == "humaneval-grades" else "benchmark_scores"] += len(ids)
            if seen != set(expected) or len(members) != entry["files"]:
                raise ValueError(f"Incomplete native output: {path}")
            if group == "core":
                seed = int(path.name.split("-")[1])
                h = sha256()
                sources = []
                for n in range(1, nights + 1):
                    h.update(json.dumps(arrivals[n], separators=(",", ":")).encode() + b"\n")
                    sources.extend(source for source, _ in arrivals[n])
                    if n > 20 and any(source == "dutch" for source, _ in arrivals[n]):
                        raise ValueError(f"Unexpected fresh Dutch input during the gap: {path}")
                if h.hexdigest() != short_arrivals[seed] or (seed == 0 and h.hexdigest() != earlier_replay["archive_sha256"]):
                    raise ValueError(f"Incoming passages differ from the archived replay comparisons: {path}")
                repeated_dutch = [i for i in gap_draws if sources[i] == "dutch"]
                dutch_gap[seed] = {"fresh_dutch_after_night_20": 0, "historical_draws": len(gap_draws),
                                   "dutch_draws": len(repeated_dutch), "distinct_dutch_windows": len(set(repeated_dutch))}
            if group == "capabilities" and caps != {(n, t) for n in range(30, 181, 30) for t in tasks}:
                raise ValueError(f"Incomplete capability milestones: {path}")
        receipt[group] = {"archives": runs, **totals, "max_factual_logp_error": maximum}
    fractions = (125, 500, 2000, 8000)
    if set(observed_scores) != {(f, s) for f in fractions for s in (0, 1)}:
        raise ValueError("Incomplete fraction selection")
    best = min(fractions, key=lambda f: (mean(observed_scores[f, s] for s in (0, 1)), f))
    if best != selection["fraction_ppm"]:
        raise ValueError("The published fraction differs from the eight native validation scores")
    receipt["pilot"]["verified_fraction_ppm"] = best
    receipt["core"]["experiment1_seed_0_arrivals_sha256"] = short_arrivals[0]
    receipt["core"]["dutch_during_nights_21_to_38"] = dutch_gap
    if set(endpoint_holdouts) != {0, 1}:
        raise ValueError("Missing an endpoint held-out text measurement")
    receipt["dated"]["endpoint_text_holdout"] = endpoint_holdouts
    for group in ("core", "dated"):
        with (study / f"{group}-weights.csv").open() as file:
            rows = list(csv.DictReader(file))
        if len(rows) != (2 if group == "core" else 12):
            raise ValueError("Missing retained weights")
        if group == "dated":
            with (study / "standard-dated-checkpoint-index.csv").open() as file:
                evaluated = {(r["seed"], r["night"]): r["sha256_at_evaluation"] for r in csv.DictReader(file)}
            if {(r["seed"], r["night"]): r["sha256"] for r in rows} != evaluated:
                raise ValueError("Returned weight hashes disagree with the capability evaluator")
        receipt[group]["retained_weights"] = len(rows)
    (study / "verified-delivery.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))

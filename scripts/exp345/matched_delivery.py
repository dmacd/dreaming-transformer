"""Read back the delivered 355M control scores against the frozen question and benchmark banks."""

from collections import Counter
import csv
import json
from pathlib import Path
import sys
import tarfile

from standard_delivery import bank
from verify_delivery import check_factual_scores, file_digest, scores


def verify(study, inputs):
    gold, nightly = bank(inputs, "dated", 180)
    tasks = {}
    with tarfile.open(inputs / "capability-requests.tar.gz", "r|gz") as requests:
        for member in requests:
            task = Path(member.name).name.removesuffix(".jsonl.gz")
            if task in ("hellaswag", "pubmedqa", "humaneval"):
                tasks[task] = {r["id"] for r in scores(requests, member)}
    if len(tasks) != 3:
        raise ValueError("Missing a frozen benchmark bank")
    tasks["humaneval-grades"] = tasks["humaneval"]
    with (study / "iid-factual-trajectory.csv").open() as f:
        pooled = {s: set() for s in (0, 1)}
        for row in csv.DictReader(f):
            pooled[int(row["seed"])].add(int(row["slot"]))
    with (study / "all-resources.csv").open() as f:
        runs = {(row["arm"], int(row["seed"])) for row in csv.DictReader(f)}
    if len(runs) != 16:
        raise ValueError("Expected two seeds for eight schedules")
    evidence = study / "evidence"
    groups = (
        ("replay", evidence / "dated", evidence / "dated/archives.json", {"compute_replay"}),
        ("iid", evidence / "dated", study / "iid-archives.json", {"pooled_iid"}),
        ("capabilities", evidence / "capabilities", study / "capability-archives.json", {"compute_replay", "pooled_iid"}),
        ("holdouts", evidence / "endpoint-holdout", study / "endpoint-test-archives.json", {a for a, _ in runs}),
    )
    receipt = {}
    for name, directory, manifest, arms in groups:
        entries = json.loads(manifest.read_text())
        totals, checked = Counter(), set()
        max_error = 0.0
        for entry in entries:
            path = directory / entry["archive"]
            _, seed, arm = path.name.removesuffix(".tar.gz").split("-", 2)
            seed = int(seed)
            if (arm, seed) in checked or path.stat().st_size != entry["bytes"] or file_digest(path) != entry["sha256"]:
                raise ValueError(f"Duplicate or changed archive: {path}")
            checked.add((arm, seed))
            slots = pooled[seed] - {0} if arm == "pooled_iid" else set(range(30, 181, 30))
            expected = nightly if name == "replay" else {("pooled", n): set(gold) for n in pooled[seed]}
            seen, members = set(), set()
            with tarfile.open(path, "r|gz") as archive:
                for member in archive:
                    n = Path(member.name)
                    if member.name in members:
                        raise ValueError(f"Duplicate archive member: {member.name}")
                    members.add(member.name)
                    if n.parent.name == "facts" and n.name.endswith(".jsonl.gz"):
                        phase, number = n.name.removesuffix(".jsonl.gz").rsplit("-", 1)
                        key = phase, int(number)
                        count, error = check_factual_scores(archive, member, gold, expected[key])
                        seen.add(key)
                        totals[phase] += count
                        max_error = max(max_error, error)
                    elif name == "capabilities" and n.name.endswith(".jsonl.gz"):
                        task = n.name.removesuffix(".jsonl.gz")
                        ids = [r["id"] for r in scores(archive, member)]
                        if len(ids) != len(tasks[task]) or set(ids) != tasks[task]:
                            raise ValueError(f"Changed benchmark questions: {member.name}")
                        seen.add((task, int(n.parent.name.removeprefix("night-"))))
                        totals[task] += len(ids)
                    elif name == "holdouts" and n.name == "items.jsonl.gz":
                        ids = [r["id"] for r in scores(archive, member)]
                        if len(ids) != 5760 or len(set(ids)) != len(ids):
                            raise ValueError(f"Incomplete independent test: {member.name}")
                        seen.add("items")
                        totals["window_scores"] += len(ids)
            if name == "capabilities":
                required = {(t, n) for t in tasks for n in slots}
            elif name == "holdouts":
                required = {"items"}
            else:
                required = set(expected)
            if seen != required or len(members) != entry["files"]:
                raise ValueError(f"Incomplete delivered output: {path}")
        if checked != {r for r in runs if r[0] in arms}:
            raise ValueError(f"Incomplete set of {name} runs")
        receipt[name] = {"archives": len(checked), "scores": dict(totals)}
        if name in ("replay", "iid"):
            receipt[name]["max_recomputed_logp_error"] = max_error
    (study / "verified-delivery.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    print(json.dumps(verify(*(Path(p) for p in sys.argv[1:])), indent=2))

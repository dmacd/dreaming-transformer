"""Generate the official probe bank on independent dates after the pilot decision."""

import gzip
from hashlib import sha256
import json
import os

from balance import scope_issue
from corpus import write_rows
from dispatch import STUDY
from measure import run_queue


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def partition(root, days=15, period_name="dated"):
    """Keep the original window IDs and tensor offsets when assigning dates to writers."""
    period = root / "inputs" / period_name
    manifest = json.loads((period / "stream.json").read_text())
    dates = manifest["dates"]
    assignments = {}
    membership = {}
    for start in range(0, len(dates), days):
        subset = dates[start : start + days]
        folder = root / "inputs" / f"{period_name}-part-{start // days + 1:02d}"
        folder.mkdir(exist_ok=True)
        for date in subset:
            membership[date] = folder
        tensor = folder / "windows.safetensors"
        if not tensor.exists():
            os.link(period / tensor.name, tensor)
        elif not tensor.samefile(period / tensor.name):
            raise ValueError(f"Shard does not refer to the original token tensor: {folder.name}")
        assignments[folder] = subset
    with gzip.open(period / "windows.jsonl.gz", "rt") as fp:
        split = {f: [] for f in assignments}
        for row in map(json.loads, fp):
            split[membership[row["date"]]].append(row)
    for folder, rows in split.items():
        index = folder / "windows.jsonl.gz"
        write_rows(index, rows)
        shard = {k: manifest[k] for k in ("period", "model", "revision", "sources", "source_balance")}
        shard.update(
            dates=assignments[folder],
            parent_stream_sha256=file_hash(period / "stream.json"),
            files={
                index.name: file_hash(index),
                "windows.safetensors": manifest["files"]["windows.safetensors"],
            },
        )
        description = json.dumps(shard, indent=2) + "\n"
        target = folder / "stream.json"
        if target.exists() and target.read_text() != description:
            raise ValueError(f"Shard assignment changed: {folder.name}")
        target.write_text(description)
    return list(assignments)


def merge(period, shards):
    """Keep the earliest occurrence of a shared stem and refill the later date before freezing."""
    rows, excluded, seen, authors = [], {}, set(), []
    for folder in shards:
        path = folder / "probes.jsonl.gz"
        receipt = json.loads((folder / "probes.json").read_text())
        if (
            file_hash(path) != receipt["sha256"]
            or file_hash(folder / "stream.json") != receipt["stream_sha256"]
        ):
            raise ValueError(f"Unverified probe shard: {folder}")
        authors.append(receipt)
        with gzip.open(path, "rt") as src:
            for q in map(json.loads, src):
                stem = q["question"].casefold()
                issue = scope_issue(q)
                if issue:
                    excluded.setdefault(folder, {})[q["id"]] = issue
                    continue
                if stem in seen:
                    excluded.setdefault(folder, {})[q["id"]] = (
                        "The same closed-book question occurs on an earlier stream date."
                    )
                seen.add(stem)
                rows.append(q)
    if excluded:
        if (period / "probes.json").is_file():
            old = period / ("before-scope-review-" + file_hash(period / "probes.json")[:16])
            old.mkdir(exist_ok=True)
            for name in ("probes.jsonl.gz", "probes.json", "probe-audit.json"):
                if (period / name).is_file():
                    (period / name).replace(old / name)
        for folder, new in excluded.items():
            review = folder / "probe-exclusions.json"
            prior = json.loads(review.read_text()) if review.exists() else {"excluded": {}}
            prior["excluded"].update(new)
            review.write_text(json.dumps(prior, indent=2) + "\n")
            receipt = folder / "probes.json"
            archive = folder / ("bank-before-dedup-" + file_hash(receipt)[:16])
            archive.mkdir(exist_ok=True)
            for name in ("probes.jsonl.gz", "probes.json"):
                (folder / name).replace(archive / name)
        return list(excluded)
    stream = json.loads((period / "stream.json").read_text())
    if len(rows) != len(stream["dates"]) * 40 or len({q["id"] for q in rows}) != len(rows):
        raise ValueError("Incomplete official question bank")
    shared = (
        "model", "revision", "generator_source_sha256", "generator_prompt", "quality_prompt", "verifier_prompt"
    )
    if any(row[k] != authors[0][k] for row in authors for k in shared):
        raise ValueError("Shards used different writers or checks")
    target = period / "probes.jsonl.gz"
    if (period / "probes.json").is_file():
        return []
    write_rows(target, rows)
    result = {k: authors[0][k] for k in shared}
    result.update(
        questions=len(rows),
        attempts=sum(r["attempts"] for r in authors),
        sha256=file_hash(target),
        stream_sha256=file_hash(period / "stream.json"),
        matching=authors[0]["matching"],
        shard_receipts={f.name: file_hash(f / "probes.json") for f in shards},
    )
    temp = period / "probes.tmp"
    temp.write_text(json.dumps(result, indent=2) + "\n")
    temp.replace(period / "probes.json")
    return []


def build(root):
    period = root / "inputs/dated"
    gate = json.loads((root / "results/pilot/gate.json").read_text())
    if not gate["passed"] or not (root / "results/pilot/projected-cost.json").is_file():
        raise ValueError("Official generation requires a passing pilot and published cost projection")
    if (period / "probes.json").exists():
        return
    shards = partition(root)
    waiting = shards
    while waiting:
        run_queue("questions", "dated", [(f.name, 0, "qwen", 0) for f in waiting])
        waiting = merge(period, shards)


if __name__ == "__main__":
    build(STUDY)

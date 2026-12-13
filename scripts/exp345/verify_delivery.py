"""Read back the delivered archives, including every factual score and capability grade."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import tarfile


GROUPS = {
    "calibration", "capabilities-core", "core", "pilot", "pilot-inputs", "stability-policy",
    "restart-validation", "dated-inputs", "dated", "capabilities-dated",
}


def scores(archive, member):
    with gzip.open(archive.extractfile(member), "rt") as file:
        yield from map(json.loads, file)


def content_digest(file):
    h = sha256()
    while part := file.read(1024 * 1024):
        h.update(part)
    return h.hexdigest()


def file_digest(path):
    with path.open("rb") as file:
        return content_digest(file)


def verify_inputs(study, period):
    inputs = study / "inputs"
    manifest = inputs / f"{period}-stream.json"
    hashes = json.loads(manifest.read_text())["files"]
    audit = json.loads((inputs / f"{period}-probe-audit.json").read_text())
    receipt = json.loads((inputs / f"{period}-probes.json").read_text())
    stream_sha = file_digest(manifest)
    probe_sha = file_digest(inputs / f"{period}-probes.jsonl.gz")
    if {audit["manifest_sha256"], receipt["stream_sha256"]} != {stream_sha} or {audit["probe_sha256"], receipt["sha256"]} != {probe_sha}:
        raise ValueError(f"The {period} stream or factual bank differs from its frozen receipt")
    observed = {}
    if period == "dated":
        observed["documents.jsonl.gz"] = file_digest(inputs / "dated-documents.jsonl.gz")
    with tarfile.open(inputs / f"{period}-windows.tar.gz", "r|gz") as archive:
        for member in archive:
            if member.name in hashes:
                observed[member.name] = content_digest(archive.extractfile(member))
    if observed != hashes:
        raise ValueError(f"The {period} source documents or token windows differ from the manifest")
    return {"stream_sha256": stream_sha, "probe_sha256": probe_sha, "verified_corpus_files": observed}


def verify_requests(study):
    receipts, hashes, counts = {}, {}, {}
    with tarfile.open(study / "inputs/capability-requests.tar.gz", "r|gz") as archive:
        for member in archive:
            name = Path(member.name).name
            if name.endswith(".json"):
                receipts[name[:-5]] = json.load(archive.extractfile(member))["prompt_sha256"]
            elif name.endswith(".jsonl.gz"):
                task = name[:-9]
                h = sha256()
                ids = set()
                with gzip.open(archive.extractfile(member), "rb") as file:
                    for line in file:
                        h.update(line)
                        key = json.loads(line)["id"]
                        if key in ids:
                            raise ValueError(f"Duplicate frozen capability request: {task}/{key}")
                        ids.add(key)
                hashes[task], counts[task] = h.hexdigest(), len(ids)
    if hashes != receipts or len(counts) != 66 or sum(counts.values()) != 31_206:
        raise ValueError("Delivered capability requests differ from the frozen task manifests")
    return {"verified_frozen_task_files": len(counts), "verified_frozen_requests": sum(counts.values())}


def verify(study, complete):
    index = {}
    for register in sorted((study / "evidence").glob("*/archives.json")):
        group = register.parent.name
        archives = json.loads(register.read_text())
        counts, checkpoints, factual = Counter(), Counter(), Counter()
        expected = {}
        gold = {}
        max_logp_error = 0.0
        if group in ("pilot", "dated"):
            by_date = defaultdict(set)
            with gzip.open(study / f"inputs/{group}-probes.jsonl.gz", "rt") as file:
                for q in map(json.loads, file):
                    by_date[q["date"]].add(q["id"])
                    gold[q["id"]] = q["gold"]
            available = set()
            for i, date in enumerate(sorted(by_date), 1):
                available = available.union(by_date[date])
                expected["pre", i] = by_date[date]
                expected["night", i] = available
            expected["base", 0] = available
        byte_count = 0
        for entry in archives:
            path = register.parent / entry["archive"]
            if path.stat().st_size != entry["bytes"] or file_digest(path) != entry["sha256"]:
                raise ValueError(f"Archive differs from its receipt: {path}")
            byte_count += entry["bytes"]
            with tarfile.open(path, "r|gz") as archive:
                files = 0
                for member in archive:
                    if not member.isfile():
                        continue
                    files += 1
                    name = Path(member.name)
                    if group.startswith("capabilities-") and name.name.endswith(".jsonl.gz"):
                        ids = [r["id"] for r in scores(archive, member)]
                        if len(ids) != len(set(ids)):
                            raise ValueError(f"Duplicate capability item: {member.name}")
                        if name.name == "humaneval-grades.jsonl.gz":
                            if len(ids) != 164:
                                raise ValueError(f"Incomplete HumanEval grade file: {member.name}")
                            counts["isolated_humaneval_grades"] += len(ids)
                        else:
                            checkpoints[str(name.parent)] += len(ids)
                    elif expected and name.parent.name == "facts" and name.name.endswith(".jsonl.gz"):
                        phase, n = name.name.split(".")[0].split("-")
                        seen = set()
                        for r in scores(archive, member):
                            ll, key = r["ll"], r["id"]
                            if len(ll) != 4 or key in seen or key not in gold or not all(map(math.isfinite, ll)):
                                raise ValueError(f"Invalid four-option score: {member.name} {r['id']}")
                            best = max(ll)
                            normalized = ll[gold[key]] - best - math.log(sum(math.exp(x - best) for x in ll))
                            error = abs(normalized - r["gold_logp"])
                            if not math.isfinite(error) or error > 1e-10 or r["correct"] != (ll.index(best) == gold[key]):
                                raise ValueError(f"Factual likelihood or accuracy mismatch: {member.name} {key}")
                            max_logp_error = max(max_logp_error, error)
                            seen.add(key)
                        if seen != expected[phase, int(n)]:
                            raise ValueError(f"Scored a different factual item set: {member.name}")
                        factual[phase] += len(seen)
                if files != entry["files"]:
                    raise ValueError(f"Archive member count mismatch: {path}")
        if group.startswith("capabilities-"):
            n, items = (16, 31_206) if group == "capabilities-core" else (60, 10_706)
            if len(checkpoints) != n or set(checkpoints.values()) != {items} or counts["isolated_humaneval_grades"] != 164 * n:
                raise ValueError(f"Incomplete evaluation: {group}")
            counts.update(checkpoints=n, item_scores=n * items)
        if expected:
            runs = 2 if group == "pilot" else 10
            want = Counter()
            for (phase, _), ids in expected.items():
                want[phase] += len(ids) * runs
            if len(archives) != runs or factual != want:
                raise ValueError(f"Incomplete nightly factual record: {group}")
        index[group] = {"files_in_index": len(archives), "archive_bytes": byte_count, **counts, **factual}
        if expected:
            index[group]["max_recomputed_gold_logp_error"] = max_logp_error
        if group in ("pilot-inputs", "dated-inputs"):
            index[group].update(verify_inputs(study, group.split("-")[0]))
        if group == "capabilities-core":
            index[group].update(verify_requests(study))
    if complete and set(index) != GROUPS:
        raise ValueError(f"Missing or unexpected evidence groups: {GROUPS.symmetric_difference(index)}")
    out = study / "evidence/verified-delivery.json"
    temp = out.with_suffix(".tmp")
    temp.write_text(json.dumps(index, indent=2) + "\n")
    temp.replace(out)
    print(json.dumps(index, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--complete", action="store_true")
    args = parser.parse_args()
    verify(args.study, args.complete)

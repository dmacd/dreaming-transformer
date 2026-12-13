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


def file_digest(path):
    h = sha256()
    with path.open("rb") as file:
        while part := file.read(1024 * 1024):
            h.update(part)
    return h.hexdigest()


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

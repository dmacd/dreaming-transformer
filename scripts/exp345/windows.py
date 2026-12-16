"""Freeze and audit a chronological split before any model sees its questions."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file
from transformers import AutoTokenizer

from corpus import RAW, dates, docs, path_for, write_rows
from balance import POLICY, PROBE_RESERVE, SOURCES, TARGET, allocate, validate_balance


WIDTH = 257
RUN = 32
MODEL = "openai-community/gpt2-medium"
REVISION = "6dcaa7a952f72f9298047fd5137cd6e4f05f41da"
# A matching sequence always hashes identically. Collisions only discard extra candidates.
POWERS = np.array([pow(1000003, i, 2**64) for i in range(RUN)], dtype=np.uint64)


def digest(text):
    return sha256(text.encode()).hexdigest()


def role(source, family):
    bucket = int(digest(source + "/" + family)[:8], 16) % 100
    return "month" if bucket < 10 else "holdout" if bucket < 30 else "train"


def grams(tokens):
    view = np.lib.stride_tricks.sliding_window_view(np.asarray(tokens, dtype=np.uint64), RUN)
    return (view @ POWERS).tolist()


def candidates(root, date, source, tok, *, complete=False):
    target = root / ("complete-candidates" if complete else "candidates") / source / (date + ".jsonl.gz")
    if target.exists():
        return
    documents = sorted(docs(source, date), key=lambda r: ("provider" in r["evidence"], digest(r["id"])))
    groups = defaultdict(list)
    for doc in documents:
        if doc["date"] != date or sha256(doc["text"].encode()).hexdigest() != doc["sha256"]:
            raise ValueError(f"Source date or digest mismatch in {doc['id']}")
        if source == "news" and doc["evidence"]["modified"][:10] != date:
            continue
        groups[role(source, doc["family"])].append(doc)
    rows = []
    for split, group in groups.items():
        tail, spans = [], []
        max_rows = {"train": 520, "holdout": 106, "month": 48}[split]
        n_rows = 0
        for doc in group:
            ids = tok.encode(doc["text"], add_special_tokens=False, verbose=False)
            start = 0
            while start < len(ids):
                n = min(WIDTH - len(tail), len(ids) - start)
                spans.append(
                    {
                        "doc": doc["id"],
                        "family": doc["family"],
                        "sha256": doc["sha256"],
                        "license": doc["license"],
                        "provider": doc["evidence"].get("provider", {"code": "crates.io", "science": "Europe PMC", "news": "VOA"}.get(source)),
                        "date": date,
                        "source": source,
                        "window_start": len(tail),
                        "doc_start": start,
                        "n": n,
                    }
                )
                tail.extend(ids[start : start + n])
                start += n
                if len(tail) == WIDTH:
                    key = sha256(np.asarray(tail, dtype="<i4").tobytes()).hexdigest()
                    rows.append(
                        {
                            "date": date,
                            "source": source,
                            "role": split,
                            "id": key,
                            "spans": spans,
                            "tokens": tail,
                        }
                    )
                    n_rows += 1
                    tail, spans = [], []
                if not complete and n_rows >= max_rows:
                    break
            if not complete and n_rows >= max_rows:
                break
            if tail and len(tail) < WIDTH - 1:
                tail.append(tok.eos_token_id)
        # An incomplete trailing window is excluded; every selected window predicts 256 tokens.
    write_rows(target, rows)


def read_candidates(root, date, source, *, complete=False):
    pool = "complete-candidates" if complete else "candidates"
    with gzip.open(root / pool / source / (date + ".jsonl.gz"), "rt") as f:
        rows = sorted(map(json.loads, f), key=lambda w: w["id"])
    # Give scarce original news and abstracts priority within their own categories.
    if source in ("news", "science"):
        rows.sort(key=lambda w: w["spans"][0]["provider"] not in ("VOA", "Europe PMC"))
    return {split: [w for w in rows if w["role"] == split] for split in ("train", "holdout", "month")}


def freeze(period, root, tok, model=MODEL, revision=REVISION):
    calendar = dates(period)
    identity = root / "candidate-tokenizer.json"
    tokenizer_id = {"model": model, "revision": revision}
    root.mkdir(exist_ok=True, parents=True)
    if identity.exists() and json.loads(identity.read_text()) != tokenizer_id:
        raise ValueError("Candidate windows belong to a different tokenizer")
    if not identity.exists():
        if any((root / p).exists() for p in ("candidates", "complete-candidates")) and model != MODEL:
            raise ValueError("A different tokenizer needs its own window candidate directory")
        identity.write_text(json.dumps(tokenizer_id, indent=2) + "\n")
    for date in calendar:
        for source in SOURCES:
            candidates(root, date, source, tok)
    destination = root / period
    destination.mkdir(exist_ok=True)
    if (destination / "stream.json").exists():
        validate_balance(json.loads((destination / "stream.json").read_text()))
        return
    groups = defaultdict(list)
    seen, protected, families = set(), set(), {}
    pilot_docs = set()
    if period == "dated":
        pilot = root / "pilot"
        if not (pilot / "stream.json").is_file():
            raise ValueError("Freeze the disjoint pilot before the official stream")
        with gzip.open(pilot / "documents.jsonl.gz", "rt") as file:
            pilot_docs.update(r["sha256"] for r in map(json.loads, file))
        with safe_open(pilot / "windows.safetensors", framework="np") as tensors:
            for key in tensors.keys():
                for tokens in tensors.get_tensor(key):
                    protected.update(grams(tokens))
    rejected = Counter()

    def admit(w, split):
        if any(s["sha256"] in pilot_docs for s in w["spans"]):
            rejected[split + "/pilot_document"] += 1
            return False
        if w["id"] in seen:
            rejected[split + "/exact"] += 1
            return False
        hashes = grams(w["tokens"])
        if not protected.isdisjoint(hashes):
            rejected[split + "/shared_32gram"] += 1
            return False
        for span in w["spans"]:
            key = (span["source"], span["family"])
            if families.setdefault(key, split) != split:
                raise ValueError(f"Document family crosses splits: {key}")
        seen.add(w["id"])
        if split != "train":
            protected.update(hashes)
        return True

    # Protect monthly test text across all dates before selecting daily controls or fitting.
    for month in sorted({d[:7] for d in calendar}):
        for source in SOURCES:
            group = groups["month", month, source]
            monthly_days = [d for d in calendar if d.startswith(month)]
            per_day = [read_candidates(root, d, source)["month"] for d in monthly_days]
            for k in range(max(map(len, per_day), default=0)):
                for options in per_day:
                    if k < len(options) and admit(options[k], "month"):
                        group.append(options[k])
                    if len(group) == 32:
                        break
                if len(group) == 32:
                    break
            if len(group) != TARGET["month"]:
                raise ValueError(f"Missing monthly bank for {month}/{source}")

    shortfalls = []
    for split in ("holdout", "train"):
        for date in calendar:
            for source in SOURCES:
                group = groups[split, date, source]
                reserve = groups["probe", date, source] if split == "holdout" else []
                target = TARGET[split]
                for complete in (False, True):
                    if complete:
                        if len(group) == target:
                            break
                        candidates(root, date, source, tok, complete=True)
                    for window in read_candidates(root, date, source, complete=complete)[split]:
                        if len(group) >= target and (split == "train" or len(reserve) >= PROBE_RESERVE):
                            break
                        if admit(window, split):
                            (group if len(group) < target else reserve).append(window)
                if split == "holdout" and len(group) < target:
                    shortfalls.append({"date": date, "source": source, "split": split, "available": len(group)})
            if split == "train" and any(len(groups[split, date, s]) < TARGET[split] for s in SOURCES):
                for source in SOURCES:
                    group = groups[split, date, source]
                    limit = POLICY["train_limits"][source][1]
                    if len(group) < TARGET[split] or limit == TARGET[split]:
                        continue
                    for window in read_candidates(root, date, source)[split]:
                        if len(group) == limit:
                            break
                        if window["id"] not in seen and admit(window, split):
                            group.append(window)
                available = {s: len(groups[split, date, s]) for s in SOURCES}
                try:
                    allocation = allocate(available)
                except ValueError:
                    shortfalls.append({"date": date, "split": split, "available": available})
                else:
                    for source, keep in allocation.items():
                        del groups[split, date, source][keep:]
    if shortfalls:
        (destination / "source-shortfalls.json").write_text(json.dumps(shortfalls, indent=2) + "\n")
        raise ValueError(f"Expand versioned source collection for {len(shortfalls)} date/split shortfalls")

    tensors, index, inventory = {}, [], {}
    for (split, date, source), group in sorted(groups.items()):
        if not group:
            continue
        key = f"{split}/{date}/{source}"
        tensors[key] = np.asarray([w["tokens"] for w in group], dtype="<i4")
        for row, w in enumerate(group):
            index.append({k: v for k, v in w.items() if k != "tokens"} | {"key": key, "row": row})
            for span in w["spans"]:
                inventory.setdefault((source, span["date"]), set()).add(span["doc"])
    write_rows(destination / "windows.jsonl.gz", index)
    metadata = (
        doc | {"source": s}
        for (s, d), ids in sorted(inventory.items())
        for doc in docs(s, d)
        if doc["id"] in ids
    )
    write_rows(destination / "documents.jsonl.gz", metadata)
    tmp = destination / "weights.tmp"
    save_file(tensors, str(tmp))
    tmp.replace(destination / "windows.safetensors")
    files = {
        name: sha256((destination / name).read_bytes()).hexdigest()
        for name in ("documents.jsonl.gz", "windows.jsonl.gz", "windows.safetensors")
    }
    volume = {
        d: {s: {split: len(groups[split, d, s]) for split in ("train", "holdout")} for s in SOURCES}
        for d in calendar
    }
    providers = Counter()
    for w in index:
        if w["role"] == "train":
            for span in w["spans"]:
                providers[span["provider"]] += span["n"]
    manifest = {
        "period": period,
        "dates": calendar,
        "sources": SOURCES,
        "model": model,
        "revision": revision,
        "width": WIDTH,
        "files": files,
        "volume": volume,
        "monthly": {k: len(v) for k, v in tensors.items() if k.startswith("month/")},
        "rejected": rejected,
        "heldout_overlap_run_length": RUN,
        "family_crossings": 0,
        "protected_pilot_document_hashes": len(pilot_docs),
        "raw_daily_sha256": {
            s: {d: sha256(path_for(s, d).read_bytes()).hexdigest() for d in calendar} for s in SOURCES
        },
        "source_balance": POLICY,
        "probe_reserve": {k: len(v) for k, v in tensors.items() if k.startswith("probe/")},
        "selection": "SHA-256 family split 70:20:10, bounded same-day quotas, protected 32-token matches, extra probe-only text isolated as holdout",
        "train_tokens_by_provider": dict(providers),
    }
    validate_balance(manifest)
    tmp = destination / "stream.tmp"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(destination / "stream.json")
    print(
        f"Froze {period}: {len(calendar)} dates, {len(index)} windows, {len(families)} families", flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("period", choices=("pilot", "dated"))
    p.add_argument("--output-root", type=Path, default=RAW.parent)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--revision", default=REVISION)
    args = p.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, cache_dir="/cache/hub", local_files_only=True
    )
    freeze(args.period, args.output_root, tokenizer, args.model, args.revision)

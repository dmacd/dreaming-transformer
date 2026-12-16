"""Reconstruct selected passages and verify temporal provenance and train/test isolation."""

from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open
from transformers import AutoTokenizer

from windows import grams
from balance import QUESTIONS, validate_balance


def rows(path):
    with gzip.open(path, "rt") as f:
        yield from map(json.loads, f)


def audit(folder):
    """Independently verify every chosen document, token span, protected bank and factual answer."""
    manifest = json.loads((folder / "stream.json").read_text())
    validate_balance(manifest)
    for name, digest in manifest["files"].items():
        if sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input digest changed: {name}")
    print(f"Checking frozen {manifest['period']} passages under {folder}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        manifest["model"], revision=manifest["revision"], cache_dir="/cache/hub", local_files_only=True
    )
    tokens = {}
    licenses = Counter()
    used_dates = set(manifest["dates"])
    for doc in rows(folder / "documents.jsonl.gz"):
        key = (doc["source"], doc["date"], doc["id"])
        e = doc["evidence"]
        if (
            doc["date"] not in used_dates
            or sha256(doc["text"].encode()).hexdigest() != doc["sha256"]
            or key in tokens
        ):
            raise ValueError(f"Incorrect source text or date: {key}")
        if e.get("provider") == "NWS":
            valid = (doc["source"] == "news" and doc["license"] == "US-PD"
                     and e["published"][:10] == doc["date"] and e["published"].endswith("Z")
                     and e["member"].startswith(e["office"] + "_" + doc["date"].replace("-", ""))
                     and len(e["archive_sha256"]) == len(e["bulletin_sha256"]) == 64)
        elif e.get("provider") == "English Wikipedia":
            valid = (doc["source"] == "reference" and doc["license"] == "CC-BY-SA-4.0"
                     and e["modified"][:10] == doc["date"] and e["modified"].endswith("Z")
                     and e["url"].endswith("oldid=" + e["version"])
                     and len(e["archive_sha256"]) == len(e["wikitext_sha256"]) == 64)
        elif e.get("provider") == "Stack Exchange":
            valid = (doc["source"] == "science" and doc["license"] == "CC-BY-SA-4.0"
                     and e["published"][:10] == doc["date"] and bool(e["initial_body"])
                     and len(e["archive_sha256"]) == 64)
        elif doc["source"] == "news":
            valid = (
                e["release"] == "MOT-v1.11"
                and e["published"][:10] == doc["date"]
                and e["modified"][:10] == doc["date"]
                and e["collection_license"] == "CC-BY-4.0"
            )
        elif doc["source"] == "science":
            valid = (
                doc["license"] in ("CC-BY", "CC0")
                and e["version"] == 1
                and bool(e["europe_pmc"])
                and len(e["first_version_abstract_sha256"]) == 64
            )
        else:
            valid = (
                doc["license"] in ("MIT", "Apache-2.0")
                and e["uploaded"][:10] == doc["date"]
                and e["uploaded"].endswith(("+00", "+00:00", "Z"))
                and len(e["archive_sha256"]) == 64
            )
        if not valid:
            raise ValueError(f"Invalid version/license evidence for {key}")
        licenses[doc["source"] + "/" + doc["license"]] += 1
        tokens[key] = np.asarray(
            tokenizer.encode(doc["text"], add_special_tokens=False, verbose=False), dtype="<i4"
        )
    probes = defaultdict(list)
    if (folder / "probes.json").exists():
        receipt = json.loads((folder / "probes.json").read_text())
        if (sha256((folder / "probes.jsonl.gz").read_bytes()).hexdigest() != receipt["sha256"]
            or sha256((folder / "stream.json").read_bytes()).hexdigest() != receipt["stream_sha256"]):
            raise ValueError("Factual bank checksum mismatch")
        for q in rows(folder / "probes.jsonl.gz"):
            probes[q["window"]].append(q)
    families = {}
    seen = set()
    protected = set()
    prior = set()
    if manifest["period"] == "dated":
        with safe_open(folder.parent / "pilot/windows.safetensors", framework="np") as arrays:
            for key in arrays.keys():
                for w in arrays.get_tensor(key):
                    prior.update(grams(w))
    count = Counter()
    questions = Counter()
    choice_stats = defaultdict(Counter)
    volume = Counter()
    all_windows = sorted(rows(folder / "windows.jsonl.gz"), key=lambda r: (r["role"] == "train", r["date"]))
    earlier_training, today_training = set(), set()
    training_date = None
    repeated = Counter()
    with safe_open(folder / "windows.safetensors", framework="np") as arrays:
        for w in all_windows:
            t = arrays.get_slice(w["key"])[w["row"], :]
            if (
                len(t) != 257
                or sha256(t.astype("<i4", copy=False).tobytes()).hexdigest() != w["id"]
                or w["id"] in seen
            ):
                raise ValueError("Repeated or changed GPT-2 window")
            seen.add(w["id"])
            hashes = grams(t)
            if not prior.isdisjoint(hashes) or not protected.isdisjoint(hashes):
                raise ValueError("A protected 32-token sequence appears in another bank")
            if w["role"] != "train":
                protected.update(hashes)
            else:
                if training_date != w["date"]:
                    earlier_training.update(today_training)
                    today_training.clear()
                    training_date = w["date"]
                if not earlier_training.isdisjoint(hashes):
                    repeated[w["date"], w["source"]] += 1
                today_training.update(hashes)
            filled = np.zeros(len(t), dtype=bool)
            visible = defaultdict(list)
            for span in w["spans"]:
                identity = (span["source"], span["date"], span["doc"])
                if (
                    identity[:2] != (w["source"], w["date"])
                    or families.setdefault((w["source"], span["family"]), w["role"]) != w["role"]
                ):
                    raise ValueError("A family, UTC date or source crosses a split")
                a, b, n = span["window_start"], span["doc_start"], span["n"]
                if filled[a : a + n].any() or not np.array_equal(t[a : a + n], tokens[identity][b : b + n]):
                    raise ValueError(f"Window differs from independently tokenized {identity}")
                filled[a : a + n] = True
                if probes.get(w["id"]):
                    visible[span["doc"]].append(
                        tokenizer.decode(t[a : a + n], clean_up_tokenization_spaces=False)
                    )
            if np.any(t[~filled] != tokenizer.eos_token_id):
                raise ValueError("Untraced tokens between source fragments")
            for q in probes.pop(w["id"], []):
                if (
                    (q["date"], q["split"], q["source"]) != (w["date"], w["role"], w["source"])
                    or not any(q["evidence"] in s for s in visible[q["doc"]])
                    or q["options"][q["gold"]].casefold() not in q["evidence"].casefold()
                ):
                    raise ValueError(f"Unsupported answer for {q['id']}")
                questions[q["date"], q["source"], q["split"]] += 1
                group = choice_stats[q["source"], q["split"]]
                lengths = [
                    len(tokenizer.encode(" " + option.strip(), add_special_tokens=False))
                    for option in q["options"]
                ]
                gold_length = lengths[q["gold"]]
                group.update(
                    {
                        "questions": 1,
                        "gold_tokens": gold_length,
                        "distractor_tokens": sum(lengths) - gold_length,
                        "gold_tied_or_sole_shortest": int(gold_length == min(lengths)),
                        f"gold_position_{q['gold']}": 1,
                    }
                )
            bank, when, source = w["key"].split("/")
            if (source != w["source"] or when != (w["date"][:7] if bank == "month" else w["date"])
                    or ("holdout" if bank == "probe" else bank) != w["role"]):
                raise ValueError("Token index disagrees with the bank assignment")
            count[bank] += 1
            volume[when, source, bank] += 1
    if probes:
        raise ValueError("A question references an unselected training or control window")
    for key, n in {**manifest["monthly"], **manifest["probe_reserve"]}.items():
        bank, when, source = key.split("/")
        if volume[when, source, bank] != n:
            raise ValueError(f"Incorrect protected bank volume at {key}")
    for date in used_dates:
        for split, n in (("train", 608), ("holdout", 32)):
            for s in manifest["sources"]:
                if volume[date, s, split] != manifest["volume"][date][s][split]:
                    raise ValueError(f"Actual {s} count differs from the manifest on {date}")
                if questions and questions[date, s, split] != QUESTIONS:
                    raise ValueError(f"Incorrect {s} probe quota on {date}/{split}")
            if sum(volume[date, s, split] for s in manifest["sources"]) != n:
                raise ValueError(f"Incorrect daily volume at {date}")
            if questions and sum(questions[date, s, split] for s in manifest["sources"]) != 20:
                raise ValueError(f"Incomplete factual bank at {date}")
        if any(questions[date, s, "train"] != questions[date, s, "holdout"] for s in manifest["sources"]):
            raise ValueError(f"Factual probe sources differ by group at {date}")
    result = {
        "period": manifest["period"],
        "manifest_sha256": sha256((folder / "stream.json").read_bytes()).hexdigest(),
        "probe_sha256": receipt["sha256"] if questions else None,
        "dates_checked": len(used_dates),
        "windows_retokenized": dict(count),
        "document_families": len(families),
        "verified_documents": dict(licenses),
        "protected_32gram_collisions": 0,
        "training_windows_sharing_32_tokens_with_an_earlier_training_date": sum(repeated.values()),
        "training_overlap_by_date_source": {"/".join(k): v for k, v in sorted(repeated.items())},
        "verified_answers": sum(questions.values()),
        "date_source_question_counts": {"/".join(k): v for k, v in sorted(questions.items())},
        "answer_length_and_position_by_source_split": {
            "/".join(k): dict(v) for k, v in sorted(choice_stats.items())
        },
        "prior_pilot_32grams_checked": len(prior),
    }
    target = folder / ("probe-audit.json" if result["verified_answers"] else "corpus-audit.json")
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(target)
    print(
        f"Verified {len(all_windows)} token windows and {result['verified_answers']} supported answers",
        flush=True,
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))

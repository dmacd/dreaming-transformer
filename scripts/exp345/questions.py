"""Generate and independently check four-choice probes from the frozen visible windows."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
import time

from safetensors import safe_open
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from corpus import write_rows
from balance import POLICY, QUESTIONS, SOURCES, scope_issue


QWEN = "Qwen/Qwen2.5-7B-Instruct"
REV = "a09a35458c702b33eeacc393d103063234e8bc28"
SYSTEM = """Create a short factual quiz from the numbered source lines. First find a concrete named entity and one attribute or relationship stated in a line. Ask a standalone question naming that entity. For Rust, identifiers are factual entities: ask the type of a named field, value of a named constant, return type of a named method, or mapping in a named implementation. For math or science, state any conditions needed to identify the problem and ask about a specific stated property or result. For weather reports identify a location and time window. For news or research, identify the event, person, study subject or place and ask what the source says happened to it. The answer must be a short string copied from ONE numbered line. Give three distinct and plausible alternatives of the same kind and similar length. The reader will see only the question. Do not ask for harmful procedures or generic trivia. Output just a JSON object as in these FORMAT examples:
{"question":"What integer is assigned to the Rust constant DEFAULT_PAGE_LIMIT?","answer":"48","distractors":["16","32","64"],"line":3}
{"question":"Which city hosted the North Coast art fair in May 2023?","answer":"Bergen","distractors":["Oslo","Aarhus","Malmö"],"line":2}
Use an actual fact and line number from the new source. If it contains no usable descriptive fact, output null."""
CHECK = """Answer a factual multiple-choice question using only the supplied excerpt. If the question needs more context, has multiple correct answers, or cannot be answered from the excerpt, reply X. Otherwise reply with the single letter of the one best answer. Do not explain."""
QUALITY = """Judge whether a factual quiz is valid. Reply A to accept or B to reject. Inspect the exact question, claimed answer, distractors and evidence. Reject if the answer has the wrong type (for example a country when the question asks for a person's name), reverses a relationship, has a plausible second correct option, or relies on an unnamed report, event, test or study that the question fails to identify. Reject evidence that cuts off before establishing the fact. The question must stand alone for a reader who learned the fact earlier. A correct answer must be entailed by the supplied source. Do not grade difficulty. Return exactly one letter."""
LETTERS = "ABCDX"


def digest(s):
    return sha256(s.encode()).hexdigest()


def candidates(root, tokenizer):
    with gzip.open(root / "windows.jsonl.gz", "rt") as f:
        windows = [w for w in map(json.loads, f) if w["role"] != "month"]
    groups = defaultdict(lambda: defaultdict(list))
    with safe_open(root / "windows.safetensors", framework="np") as tensors:
        for w in windows:
            span = max(w["spans"], key=lambda s: s["n"])
            if span["n"] < 35:
                continue
            ids = tensors.get_slice(w["key"])[w["row"], :]
            text = tokenizer.decode(
                ids[span["window_start"] : span["window_start"] + span["n"]].tolist(),
                clean_up_tokenization_spaces=False,
            )
            groups[w["date"], w["role"]][w["source"]].append(
                {
                    "window": w["id"],
                    "doc": span["doc"],
                    "family": span["family"],
                    "source": w["source"],
                    "text": text,
                }
            )
    ordered = {}
    for key, sources in groups.items():
        for rows in sources.values():
            rows.sort(key=lambda r: digest(r["window"]))
            # Prefer independent documents at equal domain exposure.
            present = set()
            first, rest = [], []
            for r in rows:
                (rest if r["doc"] in present else first).append(r)
                present.add(r["doc"])
            rows[:] = first + rest
        ordered[key] = [
            rows[i]
            for i in range(max(map(len, sources.values())))
            for _, rows in sorted(sources.items())
            if i < len(rows)
        ]
    return ordered


def messages(tok, system, user):
    return tok.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
    )


def evidence_lines(item):
    """Number exact source spans so evidence survives JSON escaping and typographic variation."""
    boundaries = r"\n+" if item["source"] == "code" else r"(?<=[.!?])\s+|\n+"
    return [line.strip() for line in re.split(boundaries, item["text"]) if line.strip()]


@torch.inference_mode()
def generate(model, tok, inputs):
    batch = tok(inputs, padding=True, return_tensors="pt", add_special_tokens=False).to(model.device)
    output = model.generate(
        **batch, do_sample=False, max_new_tokens=235, pad_token_id=tok.pad_token_id, disable_compile=True
    )
    return tok.batch_decode(output[:, batch["input_ids"].shape[1] :], skip_special_tokens=True)


def parse(raw, item, date, split, attempt):
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return None
    try:
        x = json.loads(match.group())
        question, answer = (x[k].strip() for k in ("question", "answer"))
        lines = evidence_lines(item)
        line = int(x["line"])
        if not 1 <= line <= len(lines):
            return None
        evidence = lines[line - 1]
        options = [answer, *x["distractors"]]
        if (
            len(options) != 4
            or any(not isinstance(o, str) or not o.strip() or len(o) > 110 for o in options)
            or len({o.strip().casefold() for o in options}) != 4
            or len(question) < 15
            or len(question) > 260
            or len(evidence) < 8
            or evidence not in item["text"]
            or answer.casefold() not in evidence.casefold()
            or re.search(
                r"\b(?:this|the|given|above|following|provided) (?:passage|excerpt|snippet|text|code snippet)\b",
                question,
                re.I,
            )
        ):
            return None
    except (AttributeError, ValueError, KeyError, TypeError):
        return None
    if item["doc"].startswith("NWS/"):
        office = item["family"].split("/")[-1]
        scope = f"NWS {office}, {date} UTC"
        if answer.casefold() in scope.casefold() or any(o.casefold() in scope.casefold() for o in options):
            return None
        question = f"{scope} — {question}"
    key = digest(f"{date}/{split}/{item['window']}/{attempt}/{question}")[:24]
    Random(key).shuffle(options)
    return {
        "id": key,
        "date": date,
        "split": split,
        "source": item["source"],
        "window": item["window"],
        "doc": item["doc"],
        "question": question,
        "options": options,
        "gold": options.index(answer),
        "evidence": evidence,
    }


@torch.inference_mode()
def verify(model, tok, examples):
    texts = [
        messages(
            tok,
            CHECK,
            excerpt
            + "\n\n"
            + q["question"]
            + "\n"
            + "\n".join(f"{l}. {o}" for l, o in zip(LETTERS, q["options"])),
        )
        for q, excerpt in examples
    ]
    batch = tok(texts, padding=True, return_tensors="pt", add_special_tokens=False).to(model.device)
    # Explicit positions make left padding equivalent to scoring the same prompt alone.
    pos = (batch.attention_mask.cumsum(-1) - 1).clamp_min(0)
    logits = model(**batch, position_ids=pos, logits_to_keep=1, use_cache=False).logits[:, -1, :]
    columns = [tok.encode(l, add_special_tokens=False) for l in LETTERS]
    if any(len(c) != 1 for c in columns):
        raise ValueError("Verifier option letters must be individual tokens")
    return logits[:, [c[0] for c in columns]].argmax(-1).tolist()


@torch.inference_mode()
def quality(model, tok, examples):
    texts = []
    for q, excerpt in examples:
        opts = "\n".join(q["options"])
        user = (
            f"Question: {q['question']}\nClaimed answer: {q['options'][q['gold']]}\n"
            f"All alternatives:\n{opts}\nCited evidence: {q['evidence']}\nSource context:\n{excerpt}"
        )
        texts.append(messages(tok, QUALITY, user))
    batch = tok(texts, padding=True, return_tensors="pt", add_special_tokens=False).to(model.device)
    pos = (batch.attention_mask.cumsum(-1) - 1).clamp_min(0)
    logits = model(**batch, position_ids=pos, logits_to_keep=1, use_cache=False).logits[:, -1, :]
    ids = [tok.encode(letter, add_special_tokens=False) for letter in "AB"]
    if any(len(i) != 1 for i in ids):
        raise ValueError("Quality labels must be individual tokens")
    return (logits[:, ids[0][0]] > logits[:, ids[1][0]]).tolist()


def focused_requests(items, accepted, used, processed, matched, tok):
    """Fill date/source deficits from distinct factual lines in the same frozen windows."""
    anchors = defaultdict(list)
    for (date, side), rows in items.items():
        for j, item in enumerate(rows):
            lines = evidence_lines(item)
            for line_no, line in enumerate(lines, 1):
                if len(line) < 12 or len(line) > 1500 or not re.search(r"[A-Za-z]{3,}", line):
                    continue
                specific = (
                    bool(re.search(r"\b(?:const|struct|enum|fn|impl|type|pub|for)\b|: | -> ", line))
                    if item["source"] == "code"
                    else bool(re.search(r"[A-Z][a-z]{2,}|\d", line))
                )
                attempt = -(1 + j * 10000 + line_no)
                rank = (not specific, digest(item["window"] + f"/{line_no}"))
                anchors[date, side, item["source"]].append((rank, attempt, line_no, line, item))
    for rows in anchors.values():
        rows.sort(key=lambda a: a[0])
    while True:
        work = []
        for (date, side, source), rows in anchors.items():
            other = "holdout" if side == "train" else "train"
            if matched(date) >= 20 or (date, other, source) not in anchors:
                continue
            mine = sum(q["source"] == source for q in accepted[date, side])
            if mine >= QUESTIONS:
                continue
            count = min(5, 1 + QUESTIONS - mine)
            windows = set()
            for _, attempt, line_no, line, item in rows:
                window = item["window"]
                if (date, side, attempt) in processed or line in used[window] or window in windows:
                    continue
                numbered = "\n".join(f"[{n}] {t}" for n, t in enumerate(evidence_lines(item), 1))
                prompt = (
                    f"Source: {source}. Write one standalone question about the explicit fact in line "
                    f"[{line_no}]. Name the relevant source entity in the question. Copy the answer "
                    f"from line [{line_no}], use the surrounding lines for context.\n{numbered}\nReturn the JSON quiz."
                )
                work.append((date, side, attempt, item, messages(tok, SYSTEM, prompt)))
                windows.add(window)
                if len(windows) == count:
                    break
        if not work:
            return
        yield work


def supported_prior(items, prior):
    manifest = json.loads((prior / "probes.json").read_text())
    path = prior / "probes.jsonl.gz"
    if (sha256(path.read_bytes()).hexdigest() != manifest["sha256"] or
            sha256((prior / "stream.json").read_bytes()).hexdigest() != manifest["stream_sha256"]):
        raise ValueError("Prior probe bank does not match its frozen stream")
    by_doc = defaultdict(list)
    for (day, split), candidates_for_day in items.items():
        for candidate in candidates_for_day:
            by_doc[day, split, candidate["source"], candidate["doc"]].append(candidate)
    retained = []
    with gzip.open(path, "rt") as f:
        for q in map(json.loads, f):
            matches = by_doc[q["date"], q["split"], q["source"], q["doc"]]
            for m in matches:
                if q["evidence"] in m["text"] and q["options"][q["gold"]].casefold() in q["evidence"].casefold():
                    retained.append({**q,"window":m["window"],"prior_window":q["window"]})
                    break
    return manifest["sha256"], retained


def build(root, batch_size, prior=None):
    manifest = json.loads((root / "stream.json").read_text())
    if manifest.get("source_balance") != POLICY or tuple(manifest["sources"]) != SOURCES:
        raise ValueError("Probe writing requires the balanced stream")
    output = root / "probes.jsonl.gz"
    if (root / "probes.json").exists():
        return
    gpt = AutoTokenizer.from_pretrained(
        manifest["model"], revision=manifest["revision"], cache_dir="/cache/hub", local_files_only=True
    )
    items = candidates(root, gpt)
    tok = AutoTokenizer.from_pretrained(QWEN, revision=REV, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        QWEN, revision=REV, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cuda"}
    ).eval()
    journal = root / "probe-attempts.jsonl"
    review_path = root / "probe-exclusions.json"
    excluded = set(json.loads(review_path.read_text()).get("excluded", {})) if review_path.exists() else set()
    passages = {r["window"]: r["text"] for rows in items.values() for r in rows}
    quality_path = root / "probe-quality.jsonl"
    decisions = {}
    if quality_path.exists():
        decisions.update(
            (r["id"], r["accepted"]) for r in map(json.loads, quality_path.read_text().splitlines())
        )

    def screen(probes):
        pending = [q for q in probes if q["id"] not in decisions]
        with quality_path.open("a", buffering=1) as out:
            for start in range(0, len(pending), batch_size):
                group = pending[start : start + batch_size]
                flags = quality(model, tok, [(q, passages[q["window"]]) for q in group])
                for q, ok in zip(group, flags, strict=True):
                    decisions[q["id"]] = ok
                    print(json.dumps({"id": q["id"], "accepted": ok}), file=out)

    accepted, used, questions, processed = defaultdict(list), defaultdict(set), set(), set()

    def ingest(r):
        k = (r["date"], r["split"])
        processed.add((*k, r["i"]))
        q = r["probe"]
        if (q and q["id"] not in excluded and decisions[q["id"]] and not scope_issue(q)
                and q["question"].casefold() not in questions
                and q["evidence"] not in used[q["window"]]
                and sum(x["source"] == q["source"] for x in accepted[k]) < QUESTIONS):
            accepted[k].append(q)
            used[q["window"]].add(q["evidence"])
            questions.add(q["question"].casefold())

    prior_sha, inherited = (None, []) if prior is None else supported_prior(items, prior)
    if inherited:
        screen(inherited)
        for i, q in enumerate(inherited, 1):
            ingest({"date":q["date"],"split":q["split"],"i":-i,"probe":q})
    if journal.exists():
        past = list(map(json.loads, journal.read_text().splitlines()))
        screen([r["probe"] for r in past if r["probe"]])
        for r in past:
            ingest(r)
    keys = [(d, s) for d in manifest["dates"] for s in ("train", "holdout")]

    def matched(date):
        counts = [Counter(q["source"] for q in accepted[date, s]) for s in ("train", "holdout")]
        return sum((counts[0] & counts[1]).values())

    def select(date):
        training = defaultdict(list)
        for q in accepted[date, "train"]:
            training[q["source"]].append(q)
        paired = []
        for q in accepted[date, "holdout"]:
            if training[q["source"]]:
                paired.append((training[q["source"]].pop(0), q))
            if len(paired) == 20:
                break
        return [q for pair in paired for q in pair]

    def evaluate(work, log):
        for n in range(0, len(work), batch_size):
            chunk = work[n : n + batch_size]
            raw = generate(model, tok, [c[-1] for c in chunk])
            results, checks = [], []
            for (date, split, i, item, _), answer in zip(chunk, raw, strict=True):
                q = parse(answer, item, date, split, i)
                results.append(
                    {
                        "date": date,
                        "split": split,
                        "i": i,
                        "window": item["window"],
                        "raw": answer,
                        "probe": None,
                    }
                )
                if q and q["question"].casefold() not in questions and q["evidence"] not in used[q["window"]]:
                    checks.append((len(results) - 1, q, item["text"]))
            if checks:
                predictions = verify(model, tok, [(q, t) for _, q, t in checks])
                for (j, q, _), pred in zip(checks, predictions, strict=True):
                    results[j]["verification"] = LETTERS[pred]
                    if pred == q["gold"] and q["question"].casefold() not in questions:
                        results[j]["probe"] = q
            screen([r["probe"] for r in results if r["probe"]])
            for r in results:
                ingest(r)
                print(json.dumps(r, ensure_ascii=False), file=log)
        if work:
            print(
                f"Accepted {2 * sum(min(20, matched(d)) for d in manifest['dates'])}/{len(keys) * 20} date- and source-matched probes; "
                f"{len(processed)} attempts, {time.monotonic() - start:.0f}s this session",
                flush=True,
            )

    def publish():
        if not all(matched(d) >= 20 for d in manifest["dates"]):
            return False
        selected = [q for d in manifest["dates"] for q in select(d)]
        write_rows(output, selected)
        receipt = {
            "model": QWEN,
            "revision": REV,
            "batch_size": batch_size,
            "generator_prompt": SYSTEM,
            "verifier_prompt": CHECK,
            "quality_prompt": QUALITY,
            "prior_probe_sha256": prior_sha,
            "prior_questions_with_evidence_in_actual_windows": len(inherited),
            "retained_prior_questions": sum("prior_window" in q for q in selected),
            "quality_decisions_sha256": sha256(quality_path.read_bytes()).hexdigest(),
            "review_exclusions_sha256": sha256(review_path.read_bytes()).hexdigest()
            if review_path.exists()
            else None,
            "generator_source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "sha256": sha256(output.read_bytes()).hexdigest(),
            "stream_sha256": sha256((root / "stream.json").read_bytes()).hexdigest(),
            "questions": len(keys) * 20,
            "attempts": len(processed),
            "matching": "five questions per category on each date for each exposure group",
        }
        temp = root / "probes.tmp"
        temp.write_text(json.dumps(receipt, indent=2) + "\n")
        temp.replace(root / "probes.json")
        return True

    start = time.monotonic()
    if publish():
        return
    with journal.open("a", buffering=1) as log:
        for round_no in range(5):
            # Give all held-out windows a first turn before requesting a second fact.
            # Training documents have ample alternatives even on low-volume news days.
            offsets = max(min(len(rows), 128) for rows in items.values())
            work = []
            for offset in range(offsets):
                for k in keys:
                    date, split = k
                    rows = items[k]
                    i = round_no * len(rows) + offset
                    if offset >= len(rows) or matched(date) >= 20 or (*k, i) in processed:
                        continue
                    j = ((round_no * offsets + offset) % len(rows)) if split == "train" else offset
                    item = rows[j]
                    previous = used[item["window"]]
                    if len(previous) >= (1 if round_no == 0 else 3):
                        continue
                    mine = sum(q["source"] == item["source"] for q in accepted[k])
                    if mine >= QUESTIONS:
                        continue
                    lines = evidence_lines(item)
                    numbered = "\n".join(f"[{n}] {line}" for n, line in enumerate(lines, 1))
                    hint = [
                        "Choose an explicit named relationship.",
                        "Look for a concrete value or proper name.",
                        "Look for a type, place, finding, or named attribute.",
                        "Find another specific fact.",
                        "Choose a different relationship.",
                    ][round_no]
                    omit = [str(n) for n, text in enumerate(lines, 1) if text in previous]
                    extra = " Already used lines: " + ", ".join(omit) + "." if omit else ""
                    user = f"Source: {item['source']}. {hint}{extra}\n{numbered}\nReturn the JSON quiz."
                    work.append((date, split, i, item, messages(tok, SYSTEM, user)))
                if len(work) >= batch_size or offset == offsets - 1:
                    evaluate(work, log)
                    work = []
                    if publish():
                        return
        for work in focused_requests(items, accepted, used, processed, matched, tok):
            evaluate(work, log)
            if publish():
                return
    raise ValueError(
        f"Insufficient verified questions: {[(d, matched(d)) for d in manifest['dates'] if matched(d) < 20]}"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--prior-bank", type=Path)
    a = p.parse_args()
    build(a.root, a.batch_size, a.prior_bank)

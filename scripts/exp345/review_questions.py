"""Ask the frozen writer to clarify reviewed questions before fitting or scoring a model."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from corpus import write_rows
from questions import QWEN, REV, candidates, generate, messages, quality, verify


PROMPT = (
    "Rewrite one factual multiple-choice question so a reader can answer it without seeing the source. "
    "Use the reviewer's scope instruction and only stated facts. Keep the exact fact, correct answer "
    "and choices. Output only a single short question ending in a question mark."
)


def draft(folder, review_path, device="cuda"):
    review = json.loads(review_path.read_text())
    manifest = json.loads((folder / "stream.json").read_text())
    gpt = AutoTokenizer.from_pretrained(
        manifest["model"], revision=manifest["revision"], cache_dir="/cache/hub", local_files_only=True
    )
    windows = {w["window"]: w["text"] for group in candidates(folder, gpt).values() for w in group}
    tok = AutoTokenizer.from_pretrained(QWEN, revision=REV, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        QWEN, revision=REV, local_files_only=True, dtype=torch.bfloat16, device_map={"": device}
    ).eval()
    bank = {q["id"]: q for q in map(json.loads, gzip.open(folder / "probes.jsonl.gz", "rt"))}
    drafts, prompts = [], []
    for key, info in review.items():
        q = bank[key]
        excerpt = windows[q["window"]]
        if info["evidence"] not in excerpt or q["options"][q["gold"]].casefold() not in info["evidence"].casefold():
            raise ValueError(f"Revised support must be in the selected window for {key}")
        prompt = (
            f"Source window:\n{excerpt}\nOriginal question: {q['question']}\nChoices: {q['options']}\n"
            f"Correct answer: {q['options'][q['gold']]}\nReviewer instruction: {info['focus']}"
        )
        prompts.append(messages(tok, PROMPT, prompt))
        drafts.append(({**q, "evidence": info["evidence"]}, excerpt))
    authored = generate(model, tok, prompts)
    for answer, (q, _) in zip(authored, drafts, strict=True):
        q["question"] = review[q["id"]].get("reviewed_question", answer.strip().strip('"'))
    predictions = verify(model, tok, drafts)
    valid = quality(model, tok, drafts)
    rows = []
    for (q, _), raw, predicted, accepted in zip(drafts, authored, predictions, valid, strict=True):
        rows.append(
            {"original": bank[q["id"]], "writer_rewrite": raw, "revision": q,
             "blind_choice": predicted, "accepted": accepted}
        )
    output = {
        "bank_before": sha256((folder / "probes.jsonl.gz").read_bytes()).hexdigest(),
        "model": QWEN, "revision": REV, "device": device, "system_prompt": PROMPT, "instructions": review, "items": rows,
    }
    (folder / "review-drafts.json").write_text(json.dumps(output, indent=2) + "\n")


def publish(folder):
    """Apply the inspected stems and evidence while keeping options and assignment fixed."""
    report = json.loads((folder / "review-drafts.json").read_text())
    data = folder / "probes.jsonl.gz"
    receipt = json.loads((folder / "probes.json").read_text())
    if sha256(data.read_bytes()).hexdigest() != report["bank_before"] or receipt["sha256"] != report["bank_before"]:
        raise ValueError("Reviewed draft bank changed")
    edited = {}
    for item in report["items"]:
        q = item["revision"]
        if not item["accepted"] or item["blind_choice"] != q["gold"] or not q["question"].endswith("?"):
            raise ValueError(f"Revised item requires further review: {q['id']}")
        edited[q["id"]] = q
    with gzip.open(data, "rt") as inp:
        rows = [edited.get(q["id"], q) for q in map(json.loads, inp)]
    if len({q["question"].casefold() for q in rows}) != len(rows):
        raise ValueError("Revised question duplicates another stem")
    write_rows(data, rows)
    receipt.update(
        sha256=sha256(data.read_bytes()).hexdigest(),
        prescore_review_sha256=sha256((folder / "review-drafts.json").read_bytes()).hexdigest(),
        bank_before_scope_review=report["bank_before"],
    )
    tmp = folder / "probes.tmp"
    tmp.write_text(json.dumps(receipt, indent=2) + "\n")
    tmp.replace(folder / "probes.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.draft and not args.publish:
        draft(args.folder, args.draft, args.device)
    elif args.publish and not args.draft:
        publish(args.folder)
    else:
        parser.error("Choose --draft INSTRUCTIONS or --publish")

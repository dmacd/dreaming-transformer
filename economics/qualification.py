"""Shared preparation and development-only reference fits with raw prediction traces."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
from pathlib import Path
import random
import time

import torch

from .protocol import (ANSWER_CAP, CONTEXT, CUTOFFS, MODELS, WARM_SEED, WARM_STEPS,
                       Query, cohort, extract, load_worlds, save_json)
from .runtime import fit_pass, generate, model_for, progress, raw_windows, supervised, tokenizer_for, update

ROOT = Path("/results")
DATA = Path("/inputs/oaks-babi.json")


def warm(name: str, worlds, manifest) -> None:
    """Create one common checkpoint from disclosed QA supervision on preparation worlds."""
    start = time.monotonic()
    dest = ROOT / name / "warm"
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "complete.json").exists():
        return
    torch.manual_seed(WARM_SEED)
    rng = random.Random(WARM_SEED)
    tok = tokenizer_for(name)
    model = model_for(name)
    opt = torch.optim.Adam(model.parameters(), lr=5e-5 if name == "gpt2" else 2e-5)
    corpus = []
    while len(corpus) < WARM_STEPS * 8:
        world = worlds[rng.choice(manifest["splits"]["preparation"])]
        stage = rng.randint(2, 32)
        cutoff = stage if rng.random() < .5 else rng.randint(1, stage - 1)
        question = rng.choice(world.questions)
        if not question.known(cutoff) and rng.random() < .8:
            continue
        evidence = world.evidence(stage) if rng.random() < .8 else ""
        example = supervised(Query(world.key, cutoff, question.text).prompt(evidence), question.target(cutoff), tok)
        if example is not None:
            corpus.append(example)
    with (dest / "steps.jsonl").open("w", buffering=1) as out:
        for step in range(WARM_STEPS):
            loss, shape, tokens = update(model, opt, corpus[8 * step:8 * step + 8], tok.pad_token_id)
            print(json.dumps(dict(step=step + 1, loss=loss, shape=shape, target_tokens=tokens)), file=out)
            if (step + 1) % 16 == 0:
                progress(f"{name} shared warm-up", step + 1, WARM_STEPS, start)
    model.save_pretrained(dest)
    torch.cuda.synchronize()
    save_json(dest / "complete.json", dict(model=name, revision=MODELS[name][1], seed=WARM_SEED,
                                           steps=WARM_STEPS, examples=len(corpus), seconds=time.monotonic() - start,
                                           worlds=manifest["splits"]["preparation"]))


def score(model, tok, world, stage: int, cutoff: int, kind: str, recipe: str, out, evidence: str = "") -> dict:
    """Write every prediction immediately, including unavailable complete-evidence probes."""
    rows = list(world.questions)
    times = time.monotonic()
    result = []
    for left in range(0, len(rows), 8):
        batch = rows[left:left + 8]
        prompts = [tok.encode(Query(world.key, cutoff, q.text).prompt(evidence), add_special_tokens=False) for q in batch]
        valid = [p for p in prompts if len(p) + ANSWER_CAP <= CONTEXT]
        outputs, shape = generate(model, tok, valid) if valid else ([], None)
        iterator = iter(outputs)
        for q, p in zip(batch, prompts):
            answer = next(iterator) if len(p) + ANSWER_CAP <= CONTEXT else None
            parsed = extract(answer) if answer is not None else None
            accepted = q.accepted(cutoff)
            record = dict(world=world.key, question_id=q.key, question_type=q.kind, stage=stage,
                          cutoff=cutoff, role=kind, recipe=recipe, raw=answer, normalized=parsed,
                          correct=parsed in accepted if answer is not None else None,
                          accepted=sorted(accepted), prompt_tokens=len(p), executed_batch_shape=shape)
            print(json.dumps(record), file=out)
            result.append(record)
    return dict(stage=stage, cutoff=cutoff, role=kind, recipe=recipe, n=len(rows),
                available=sum(r["correct"] is not None for r in result),
                hits=sum(r["correct"] is True for r in result), seconds=time.monotonic() - times)


def diagnostic(name: str, world, manifest, cutoffs=CUTOFFS) -> None:
    """Evaluate both no-learning controls and the evidence-supplied reader at registered cutoffs."""
    dest = ROOT / name / world.key / "reader"
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "complete.json").exists():
        return
    start = time.monotonic()
    model = model_for(name, ROOT / name / "warm")
    tok = tokenizer_for(name)
    stats = []
    with (dest / "predictions.jsonl").open("w", buffering=1) as out:
        for i, stage in enumerate(cutoffs):
            for cutoff in sorted({stage, cutoffs[max(0, i - 1)]}):
                for role in ("closed-control", "reader"):
                    evidence = world.evidence(stage) if role == "reader" else ""
                    stats.append(score(model, tok, world, stage, cutoff, role, "common", out, evidence))
            progress(f"{name} reader {world.key}", i + 1, len(cutoffs), start)
    save_json(dest / "complete.json", dict(stats=stats, seconds=time.monotonic() - start))


def reference(name: str, world, stage: int, lr: float, passes=(1, 3, 8, 16)) -> None:
    """Refit each raw prefix from the identical common start, then score without source evidence."""
    dest = ROOT / name / world.key / f"prefix-{stage:02d}-lr-{lr:g}"
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "complete.json").exists():
        return
    start = time.monotonic()
    torch.manual_seed(WARM_SEED)
    model = model_for(name, ROOT / name / "warm")
    tok = tokenizer_for(name)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = random.Random(WARM_SEED + stage)
    items = tuple(e for arrival in world.arrivals[:stage] for e in raw_windows(arrival, tok))
    stats = []
    with (dest / "predictions.jsonl").open("w", buffering=1) as out, (dest / "steps.jsonl").open("w", buffering=1) as steps:
        for epoch in range(1, max(passes) + 1):
            for loss, shape, targets in fit_pass(model, opt, items, 8, rng, tok.pad_token_id):
                print(json.dumps(dict(epoch=epoch, loss=loss, shape=shape, target_tokens=targets)), file=steps)
            if epoch in passes:
                for cutoff in sorted({stage, max((c for c in CUTOFFS if c < stage), default=stage)}):
                    stats.append(score(model, tok, world, stage, cutoff, "prefix-reference", f"{lr:g}/{epoch}", out))
                progress(f"{name} prefix {world.key}/{stage} lr={lr:g}", epoch, max(passes), start)
    save_json(dest / "complete.json", dict(stats=stats, seconds=time.monotonic() - start,
                                          raw_windows=len(items), stage=stage, lr=lr,
                                          prefix_sha256=__import__("hashlib").sha256(
                                              "".join(a.header + a.text for a in world.arrivals[:stage]).encode()).hexdigest()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["warm", "reader", "prefix"])
    parser.add_argument("name", choices=MODELS)
    parser.add_argument("world", nargs="?")
    parser.add_argument("cutoff", type=int, nargs="?")
    parser.add_argument("lr", type=float, nargs="?")
    args = parser.parse_args()
    worlds, manifest = load_worlds(DATA)
    if args.action == "warm":
        warm(args.name, worlds, manifest)
    elif args.world not in manifest["splits"]["tuning"]:
        raise ValueError("This development entry point can only score tuning worlds")
    elif args.action == "reader":
        diagnostic(args.name, worlds[args.world], manifest)
    else:
        reference(args.name, worlds[args.world], args.cutoff, args.lr)


if __name__ == "__main__":
    main()

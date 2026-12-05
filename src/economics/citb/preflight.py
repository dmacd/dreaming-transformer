"""Check the actual scorer, cached teacher and the next update after a restart."""

from dataclasses import asdict
import gc
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

from dreaming_transformer.dreams import cache_distance, live_targets
from dreaming_transformer.objectives import dream_cross_entropy
from economics.accounting import Ledger
from .files import CONFIG, RAW, ROOT, digest, read, save
from .policy import Memory, ingest, sampling_writer, write_pool
from .training import (
    checkpoint,
    initialize,
    load_warm,
    optimizer,
    predictions,
    recover,
    response_loss,
    score,
    signature,
)
from .worker import audit_ids, visible


def state_digest(learner):
    """Hash model parameters in iteration order for a bitwise restart comparison."""
    h = hashlib.sha256()
    for parameter in learner.network.parameters():
        h.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def audit_batching(horizon=19):
    """Decode the first held-out generative lesson from identical weights in both recorded audit layouts."""
    dest = ROOT / "generation-batch-check.json"
    if dest.exists():
        return
    bank = read(ROOT / "bank.json.gz")
    rows, tasks = bank["examples"], bank["orders"][str(horizon)]["3"]
    task = tasks[0]
    panel = bank["tasks"][task]
    learner = initialize()
    load_warm(learner)
    opt = optimizer(learner, CONFIG["stream"]["lr"])
    ingest(
        learner,
        opt,
        "sequential",
        visible(rows, panel["train"]),
        Memory(),
        CONFIG["seeds"]["3"],
        1,
        Ledger(),
        {},
    )
    isolated = predictions(learner, rows, panel["test"] + panel["test_extra"])
    stream = predictions(learner, rows, audit_ids(bank, tasks, "test", 1))
    records = (
        ROOT / f"references-three-pass/{horizon}/3" / (task + ".json.gz"),
        ROOT / f"trajectories/{horizon}/3/sequential/stage-01.json.gz",
    )
    for measured, path in zip((isolated, stream), records, strict=True):
        if measured != read(path)["predictions"]:
            raise ValueError("Batch-layout check failed to reproduce its recorded answers")
    ids = panel["test"]
    save(
        dest,
        dict(
            task=task,
            order=3,
            primary_rows=len(ids),
            weights_sha256=state_digest(learner),
            differing_answers=sum(stream[i][0] != isolated[i][0] for i in ids),
            stream_minus_isolated_score=sum(stream[i][2] - isolated[i][2] for i in ids) / len(ids),
        ),
    )


def full_restart(policy, *, horizon=19, reset_final_momentum=False):
    """Compare an uninterrupted full lesson to the same lesson after restoring all online state."""
    dest = ROOT / ("momentum-restarts" if reset_final_momentum and horizon == 19 else "full-restarts") / (policy + ".json")
    if dest.exists():
        return
    allowed = ("dream-quarter", "dream-full") if reset_final_momentum else ("dream-full", "replay-full")
    if policy not in allowed:
        raise ValueError("A full restart check requires a dream or replay policy")
    bank = read(ROOT / "bank.json.gz")
    tasks = bank["orders"][str(horizon)]["1"]
    rows = bank["examples"]
    first, second = [visible(rows, bank["tasks"][t]["train"]) for t in tasks[:2]]
    ids = audit_ids(bank, tasks, "dev", 2)
    rates = read(ROOT / "rates.json")["ratios"]
    seed = CONFIG["seeds"]["1"]
    key = digest([signature(), horizon, policy, rates, reset_final_momentum, "full-restart"])
    with TemporaryDirectory(dir=ROOT, prefix="full-restart-") as temp:

        def load():
            model = initialize()
            load_warm(model)
            opt = optimizer(model, CONFIG["stream"]["lr"])
            cp, last = recover(Path(temp), model, opt, key)
            return model, opt, cp, Memory(**last.get("memory", {}))

        def next_lesson(model, opt, memory):
            ledger = Ledger()
            trace = ingest(model, opt, policy, second, memory, seed, 2, ledger, rates,
                           reset_final_momentum=reset_final_momentum)
            opts = hashlib.sha256()
            for param_name, parameter in model.network.named_parameters():
                opts.update(param_name.encode())
                for name, tensor in sorted(opt.state[parameter].items()):
                    opts.update(name.encode())
                    opts.update(tensor.detach().cpu().contiguous().numpy().tobytes())
            return dict(
                model=state_digest(model),
                optimizer=opts.hexdigest(),
                memory=digest(asdict(memory)),
                trace=digest(trace),
                objectives=digest([e["loss"] for e in ledger.rows if "loss" in e]),
                predictions=digest(predictions(model, rows, ids)),
            )

        model, opt, cp, memory = load()
        ingest(model, opt, policy, first, memory, seed, 1, Ledger(), rates,
               reset_final_momentum=reset_final_momentum)
        checkpoint(cp, model, opt, key, 1, memory=asdict(memory))
        uninterrupted = next_lesson(model, opt, memory)
        del model, opt
        gc.collect()
        model, opt, cp, memory = load()
        resumed = next_lesson(model, opt, memory)
        if uninterrupted != resumed:
            raise ValueError(f"Full-task restart diverged for {policy}: {uninterrupted}, {resumed}")
    save(
        dest,
        dict(
            policy=policy,
            signature=signature(),
            horizon=horizon,
            reset_final_momentum=reset_final_momentum,
            train_rows=[len(first), len(second)],
            audited_prompts=len(ids),
            hashes=resumed,
        ),
    )
    print(
        f"Full-size next task reproduced exactly for {policy}: {len(second)} training rows, {len(ids)} audit answers.",
        flush=True,
    )


def preflight():
    """Check scorer, supervised and dream objectives, writer precision and next-task restart parity."""
    sig = signature()
    if (ROOT / "preflight.json").exists() and read(ROOT / "preflight.json")["signature"] == sig:
        return
    sys.path.insert(0, str(RAW / "tk-instruct"))
    from rouge.rouge_scorer import RougeScorer

    oracle = RougeScorer(["rougeL"], use_stemmer=True)
    examples = [
        ("The cats ran.", ["cats ran", "the cat ran"]),
        ("second", ["first", "second"]),
        ("", ["abc"]),
        ("x x y", ["y x", "y y y"]),
        ("He was arguing!", ["he argues", "unrelated"]),
    ]
    errors = [
        abs(score(p, refs) - 100 * max(oracle.score(r, p)["rougeL"].fmeasure for r in refs))
        for p, refs in examples
    ]
    if max(errors) > 1e-10 or score("second", ["first", "second"]) != 100:
        raise ValueError("Upstream multi-reference ROUGE-L parity failed")
    bank = read(ROOT / "bank.json.gz")
    tasks = bank["orders"]["19"]["1"]
    rows = bank["examples"]
    first, second = [visible(rows, bank["tasks"][t]["train"][:4]) for t in tasks[:2]]
    probes = bank["tasks"][tasks[0]]["dev"][:2]
    learner = initialize()
    load_warm(learner)
    tokens, _ = write_pool(learner, 8, 17, 1, Ledger(), "fp16")
    checks = {}
    for precision in ("fp16", "fp32-math"):
        with torch.no_grad(), sampling_writer(learner, precision) as writer:
            checks[precision] = cache_distance(writer, tokens[:2, :33])
        if checks[precision]["max_tv"] < 0.01:
            break
    tokens, stored = write_pool(learner, 8, 17, 1, Ledger(), precision)
    tv = checks[precision]
    with torch.no_grad():
        fresh = live_targets(learner, tokens, 32)
        if (
            not torch.equal(stored.values, fresh.values)
            or not torch.equal(stored.indices, fresh.indices)
            or tv["max_tv"] >= 0.01
        ):
            raise ValueError(f"Dream target or cached writer mismatch {tv}")
        target_error = abs(
            (
                dream_cross_entropy(learner.logits(tokens), fresh)
                - dream_cross_entropy(learner.logits(tokens), stored)
            ).item()
        )
        r = first[0]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ids = torch.tensor([r["prompt"] + r["answer"]], device="cuda")
            labels = torch.tensor([[-100] * len(r["prompt"]) + r["answer"]], device="cuda")
            dense = learner.network(ids, labels=labels, use_cache=False).loss
        sparse, n = response_loss(learner, [r])
        mask_error = abs((dense - sparse).item())
        if target_error or n != len(r["answer"]) or mask_error > 0.02:
            raise ValueError("Sparse answer objective or dream loss differs from reference")
    del learner, stored, fresh
    outcomes = {}
    for policy in ("dream-full", "replay-full"):
        with TemporaryDirectory(dir=ROOT, prefix="restart-probe-") as temporary:
            folder = Path(temporary)

            def new():
                model = initialize()
                load_warm(model)
                opt = optimizer(model, CONFIG["stream"]["lr"])
                cp, record = recover(folder, model, opt, sig)
                return model, opt, cp, Memory(**record.get("memory", {}))

            def advance(model, opt, state):
                ledger = Ledger()
                trace = ingest(
                    model, opt, policy, second, state, 17, 2, ledger, {"replay-full": 1.0}, precision
                )
                return digest(
                    [
                        trace,
                        asdict(state),
                        predictions(model, rows, probes),
                        [
                            (e["component"], e.get("tokens", 0), e.get("target_tokens", 0), e.get("loss"))
                            for e in ledger.rows
                        ],
                        state_digest(model),
                    ]
                )

            model, opt, cp, state = new()
            ingest(model, opt, policy, first, state, 17, 1, Ledger(), {"replay-full": 1.0}, precision)
            checkpoint(cp, model, opt, sig, 1, memory=asdict(state))
            expected = advance(model, opt, state)
            del model, opt
            gc.collect()
            model, opt, cp, state = new()
            actual = advance(model, opt, state)
            if actual != expected:
                raise ValueError(f"{policy} changed across restart: {expected} vs {actual}")
            outcomes[policy] = actual
            del model, opt
    save(
        ROOT / "preflight.json",
        dict(
            signature=sig,
            writer=precision,
            cache=checks,
            target_loss_error=target_error,
            response_loss_error=mask_error,
            rouge_absolute_errors=errors,
            restart_hashes=outcomes,
        ),
    )
    print("Scorer, prompt masking, fixed dream targets, cache and both restart probes passed", flush=True)

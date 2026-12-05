"""Full-parameter GPT-2 updates, deterministic generation and shared initialization."""

from functools import lru_cache
import os
from pathlib import Path
import random
from time import perf_counter

import torch
import torch.nn.functional as F
from transformers import GenerationConfig

from dreaming_transformer.checkpoints import Checkpoints, run_lock
from dreaming_transformer.models import ModelFamily, load_learner
from dreaming_transformer.parallel import Parallel
from economics.accounting import Ledger
from .data import seed_for
from .files import CONFIG, ROOT, digest, read, save


def initialize():
    """Load the pinned 124M learner with deterministic kernels and bfloat16 forward computation."""
    torch.set_num_threads(2)
    torch.manual_seed(701)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    family = ModelFamily.create(CONFIG["model"], CONFIG["model_revision"])
    parallel = Parallel(torch.device("cuda"))
    return load_learner(family, parallel, bfloat16=True, initialization_seed=701)


def optimizer(learner, rate):
    return torch.optim.Adam(learner.network.parameters(), lr=rate, foreach=False)


def load_warm(learner):
    """Restore the same selected instruction-tuned weights for every reference and trajectory."""
    record = read(ROOT / "warm/done.json")
    state = torch.load(ROOT / "warm" / record["weights"], map_location="cpu", weights_only=True)
    learner.network.load_state_dict(state)
    return record


def batches(ids, width, seed=None, lengths=None):
    """Create one deterministic shuffled pass, optionally bucketing sequence lengths during warm-up."""
    ids = list(ids)
    if seed is not None:
        random.Random(seed).shuffle(ids)
    if lengths is not None:
        # Warm-up uses short, shuffled length buckets. Later arms share the same unbucketed order.
        bucket = width * 12
        ids = [i for pos in range(0, len(ids), bucket) for i in sorted(ids[pos : pos + bucket], key=lengths)]
    return [ids[i : i + width] for i in range(0, len(ids), width)]


def response_loss(learner, rows):
    """Compute next-token loss only at observed answer and end-of-sequence positions."""
    width = max(len(r["prompt"]) + len(r["answer"]) for r in rows)
    ids, labels = [], []
    eos = learner.family.tokenizer.eos_token_id
    for row in rows:
        p, a = row["prompt"], row["answer"]
        pad = [eos] * (width - len(p) - len(a))
        ids.append(p + a + pad)
        labels.append([-100] * len(p) + a + [-100] * len(pad))
    tokens = torch.tensor(ids, device="cuda")
    expected = torch.tensor(labels, device="cuda")
    b, pos = torch.where(expected[:, 1:] != -100)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = learner.network.transformer(tokens, use_cache=False).last_hidden_state
        logits = learner.network.lm_head(hidden[b, pos])
        loss = F.cross_entropy(logits.float(), expected[b, pos + 1])
    return loss, len(b)


def update(learner, opt, rows, ledger, component, role="update"):
    """Apply one supervised optimizer step and record its tokens and duration."""
    with ledger.component(component, role) as event:
        opt.zero_grad(set_to_none=True)
        loss, targets = response_loss(learner, rows)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(learner.network.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        event.update(
            loss=loss.item(),
            presentations=len(rows),
            target_tokens=targets,
            tokens=sum(len(r["prompt"]) + len(r["answer"]) for r in rows),
        )


@torch.no_grad()
def validation_loss(learner, rows, ids, size):
    """Measure mean answer-token loss across a disjoint panel."""
    total, count = 0.0, 0
    for batch in batches(sorted(ids, key=lambda i: len(rows[i]["prompt"])), size):
        loss, n = response_loss(learner, [rows[i] for i in batch])
        total += loss.item() * n
        count += n
    return total / count


def signature():
    return digest([CONFIG, read(ROOT / "data-manifest.json")["bank_hash"]])


def recover(folder, learner, opt, key):
    """Restore the learner, optimizer and stream memory from the last compatible committed boundary."""
    cp = Checkpoints(folder, learner.parallel)
    if (cp.root / "latest.json").exists():
        previous = read(cp.latest() / "run.json")
        if previous["signature"] != key:
            raise ValueError("Checkpoint does not match data, settings or trajectory")
        cp.restore(learner.network, opt, None)
        return cp, previous
    return cp, {"signature": key, "records": [{"night": 0}]}


def checkpoint(cp, learner, opt, key, stage, **state):
    cp.save(learner.network, opt, None, dict(signature=key, records=[{"night": stage}], **state))


def save_weights(path: Path, learner):
    """Publish an evaluation checkpoint atomically when its validation loss improves."""
    tmp = path.with_suffix(".tmp")
    torch.save(learner.network.state_dict(), tmp)
    os.replace(tmp, path)


def warm():
    """Select one instruction-tuned starting point, resuming only from a committed epoch."""
    folder = ROOT / "warm"
    learner = initialize()
    with run_lock(folder, learner.parallel):
        key = signature()
        if (folder / "done.json").exists():
            if read(folder / "done.json")["signature"] != key:
                raise ValueError("Warm-up configuration changed")
            return
        bank = read(ROOT / "bank.json.gz")
        rows, parts = bank["examples"], bank["warm"]
        train = [i for ids in parts["train"].values() for i in ids]
        dev = [i for ids in parts["dev"].values() for i in ids]
        cfg = CONFIG["warmup"]
        opt = optimizer(learner, cfg["lr"])
        cp, prev = recover(folder, learner, opt, key)
        history = prev.get("history", [])
        if history and (folder / "progress.json").exists():
            observed = {row["epoch"]: row for row in read(folder / "progress.json")}
            history = [observed.get(row["epoch"], row) for row in history]
        best = min(history, key=lambda x: x["dev_nll"]) if history else None
        for epoch in range(len(history) + 1, cfg["epochs"] + 1):
            if best and len(history) - best["epoch"] >= cfg["patience"]:
                break
            start = perf_counter()
            ledger = Ledger()
            schedule = batches(
                train,
                cfg["batch"],
                seed_for(701, epoch),
                lambda i: len(rows[i]["prompt"]) + len(rows[i]["answer"]),
            )
            for j, chunk in enumerate(schedule, 1):
                update(learner, opt, [rows[i] for i in chunk], ledger, "warm_training", "preparation")
                if j % 120 == 0:
                    dt = perf_counter() - start
                    print(
                        f"Warm-up epoch {epoch}/{cfg['epochs']}, batch {j}/{len(schedule)}, epoch ETA {dt * (len(schedule) - j) / j:.0f}s",
                        flush=True,
                    )
            with ledger.component("warm_validation", "research"):
                loss = validation_loss(learner, rows, dev, cfg["batch"])
            info = dict(
                epoch=epoch,
                dev_nll=loss,
                train_rows=len(train),
                dev_rows=len(dev),
                training_seconds=ledger.seconds("preparation"),
                validation_seconds=ledger.seconds("research"),
                target_tokens=sum(x.get("target_tokens", 0) for x in ledger.rows),
            )
            if best is None or loss < best["dev_nll"]:
                best = info
                save_weights(folder / f"best-{epoch}.pt", learner)
            history.append(info)
            info.update(wall_seconds=perf_counter() - start, timing_includes_checkpoint=False)
            checkpoint(cp, learner, opt, key, epoch, history=history)
            info.update(wall_seconds=perf_counter() - start, timing_includes_checkpoint=True)
            save(folder / "progress.json", history)
            print(f"Warm-up epoch {epoch}: dev NLL {loss:.4f}; {info['wall_seconds']:.1f}s", flush=True)
        save(
            folder / "done.json",
            dict(
                signature=key,
                best_epoch=best["epoch"],
                weights=f"best-{best['epoch']}.pt",
                history=history,
                peak_gpu_bytes=torch.cuda.max_memory_allocated(),
            ),
        )


@lru_cache(maxsize=1)
def scorer():
    from rouge_score.rouge_scorer import RougeScorer

    return RougeScorer(["rougeL"], use_stemmer=True)


def score(prediction, references):
    return 100 * max(scorer().score(ref, prediction)["rougeL"].fmeasure for ref in references)


@torch.inference_mode()
def predictions(learner, rows, ids, width=None):
    """Generate greedy answers from left-padded prompts and score each against all references."""
    tokenizer = learner.family.tokenizer
    eos = tokenizer.eos_token_id
    limit = CONFIG["answer_limit"]
    config = GenerationConfig(
        do_sample=False, num_beams=1, max_new_tokens=limit, eos_token_id=eos, pad_token_id=eos, use_cache=True
    )
    output = {}
    unique = sorted(set(ids), key=lambda i: (len(rows[i]["prompt"]), i))
    for group in batches(unique, width or CONFIG["stream"]["decode_batch"]):
        prompts = [rows[i]["prompt"] for i in group]
        maxlen = max(map(len, prompts))
        tokens = torch.tensor([[eos] * (maxlen - len(p)) + p for p in prompts], device="cuda")
        masks = torch.tensor([[0] * (maxlen - len(p)) + [1] * len(p) for p in prompts], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gen = learner.network.generate(
                input_ids=tokens, attention_mask=masks, generation_config=config, use_model_defaults=False
            )
        for uid, seq in zip(group, gen[:, maxlen:].tolist(), strict=True):
            stop = seq.index(eos) if eos in seq else len(seq)
            answer = tokenizer.decode(
                seq[:stop], skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            output[uid] = [answer, stop, score(answer, rows[uid]["refs"])]
    return output

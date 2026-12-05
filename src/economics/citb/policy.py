"""Online policies see a sequence of current labeled examples and a boundary counter."""

import json
import random
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch

from dreaming_transformer.dreams import fp16_writer_for, live_targets, write_dreams
from dreaming_transformer.models import writer_for
from dreaming_transformer.objectives import Targets, dream_cross_entropy
from dreaming_transformer.randomness import generator
from .data import seed_for
from .files import CONFIG, ROOT, read
from .training import batches, update


@dataclass
class Memory:
    """Carry retained replay examples and unused fractional practice allowances across task boundaries."""

    # Only replay retains earlier real examples. Fractional quotas span boundaries.
    archive: list = field(default_factory=list)
    credit: dict = field(default_factory=dict)

    def quota(self, key, numerator, denominator):
        """Take full units of a practice budget and preserve its remainder for the following task."""
        total = self.credit.get(key, 0) + numerator
        count, self.credit[key] = divmod(total, denominator)
        return count


@contextmanager
def sampling_writer(learner, precision):
    """Create an independent pre-task writer at the precision selected by the parity test."""
    if precision == "fp16":
        with fp16_writer_for(learner) as writer:
            yield writer
    elif precision == "fp32-math":
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel(SDPBackend.MATH), writer_for(learner, dtype=torch.float32) as writer:
            yield writer
    else:
        raise ValueError(f"Unknown writer precision {precision}")


def write_pool(learner, count, seed, stage, ledger, precision):
    """Generate unconditional samples and cache the pre-task learner's top-k prediction targets."""
    night = CONFIG["night"]
    with ledger.component("dream_writing") as event:
        with sampling_writer(learner, precision) as writer:
            tokens = write_dreams(
                writer,
                count,
                night["length"],
                night["burn"],
                generator(seed, stage, "write", device="cuda"),
                32,
            )
        event.update(
            tokens=count * (night["burn"] + night["length"]), retained_tokens=count * night["length"]
        )
    with ledger.component("teacher_scoring") as event:
        with torch.no_grad():
            groups = [live_targets(learner, part, night["top_k"]) for part in tokens.split(8)]
            targets = Targets(torch.cat([t.values for t in groups]), torch.cat([t.indices for t in groups]))
        event["target_tokens"] = count * night["length"]
    return tokens, targets


def practice(learner, opt, pool, count, rng, ledger, component):
    """Apply the registered distillation objective on uniformly sampled dream sequences."""
    if not count:
        return
    tokens, targets = pool
    while count:
        size = min(16, count, len(tokens))
        ids = torch.randperm(len(tokens), generator=rng)[:size].to(tokens.device)
        with ledger.component(component) as event:
            opt.zero_grad(set_to_none=True)
            loss = dream_cross_entropy(learner.logits(tokens[ids]), targets.select(ids))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(learner.network.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            event.update(target_tokens=size * (tokens.shape[1] - 1), presentations=size, loss=loss.item())
        count -= size


def real_practice(rows, token_budget, rng, *, shuffled_passes):
    """Use shuffled additional current passes or uniform draws from released history."""
    sampled, remaining = [], []
    while token_budget > 0 and rows:
        if shuffled_passes and not remaining:
            remaining = list(range(len(rows)))
            rng.shuffle(remaining)
        i = remaining.pop() if shuffled_passes else rng.randrange(len(rows))
        row = rows[i]
        sampled.append(i)
        token_budget -= len(row["prompt"]) + len(row["answer"])
    return sampled, token_budget


def ingest(learner, opt, policy, current, state, seed, stage, ledger, rates, precision=None, *, reset_final_momentum=False):
    """Train on one arrival, interleave the policy's practice, then finish consolidation before the audit."""
    cfg, night = CONFIG["stream"], CONFIG["night"]
    incoming = sum(len(r["prompt"]) + len(r["answer"]) for r in current)
    current_steps = [
        batch
        for epoch in range(cfg["passes"])
        for batch in batches(range(len(current)), cfg["batch"], seed_for(seed, stage, epoch, "current"))
    ]
    written = interleaved = tail = 0
    pool, sampled = None, []
    dream_rng = generator(seed, stage, "practice")
    old = state.archive if policy.startswith("replay") else current
    with ledger.envelope("update_overhead"):
        if policy.startswith("dream"):
            divisor = night["incoming"] * night["length"] * (4 if policy == "dream-quarter" else 1)
            written = state.quota("write", incoming * night["written"], divisor)
            if written:
                precision = precision or read(ROOT / "preflight.json")["writer"]
                pool = write_pool(learner, written, seed, stage, ledger, precision)
                interleaved = state.quota("interleaved", incoming * night["interleaved"], divisor)
                tail = state.quota("tail", incoming * night["final"], divisor)
            else:
                for label, setting in (("interleaved", "interleaved"), ("tail", "final")):
                    state.credit[label] = state.credit.get(label, 0) + incoming * night[setting]
        if policy in ("extra-current", "replay-quarter", "replay-full") and old:
            # A replay archive is empty at the first task; unspent first-task
            # work is not transferred to the second task.
            budget = state.credit.get("real", 0.0) + rates[policy] * incoming
            sampled, state.credit["real"] = real_practice(
                old,
                budget,
                random.Random(seed_for(seed, stage, "extra")),
                shuffled_passes=policy == "extra-current",
            )
        steps = len(current_steps)
        for j, batch in enumerate(current_steps):
            update(learner, opt, [current[i] for i in batch], ledger, "current_training")
            extra = sampled[len(sampled) * j // steps : len(sampled) * (j + 1) // steps]
            for group in batches(extra, cfg["batch"]):
                label = "historical_replay" if policy.startswith("replay") else "extra_current"
                update(learner, opt, [old[i] for i in group], ledger, label)
            practice(
                learner,
                opt,
                pool,
                interleaved * (j + 1) // steps - interleaved * j // steps,
                dream_rng,
                ledger,
                "interleaved_dreams",
            )
        if reset_final_momentum and tail:
            with ledger.component("reset_adam_first_moment") as event:
                for parameter_state in opt.state.values():
                    parameter_state["exp_avg"].zero_()
                event["parameter_tensors"] = len(opt.state)
        practice(learner, opt, pool, tail, dream_rng, ledger, "final_consolidation")
        if policy.startswith("replay"):
            state.archive.extend(current)
    return dict(
        incoming_tokens=incoming,
        incoming_rows=len(current),
        current_batches=current_steps,
        supplemental_indices=sampled,
        written=written,
        interleaved=interleaved,
        final=tail,
        archive_rows=len(state.archive),
        archive_bytes=len(json.dumps(state.archive, separators=(",", ":")).encode()) if state.archive else 0,
        pool_bytes=sum(t.numel() * t.element_size() for t in (pool[0], pool[1].values, pool[1].indices))
        if pool
        else 0,
    )

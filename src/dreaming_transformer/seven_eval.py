"""Score matched text and freeze the distributions written at bedtime."""

from math import log
from time import monotonic

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .checkpoints import write_json
from .data import tensor_sha256
from .dreams import cache_distance, score_pool, write_dreams
from .randomness import generator
from .schedule import Protocol
from .seven_state import read_json, save_tensor_file, sync_dir


def padded(rows, device):
    lengths = torch.tensor([len(row) for row in rows], device=device)
    tokens = pad_sequence([torch.as_tensor(row, dtype=torch.long) for row in rows],
                          batch_first=True).to(device)
    return tokens, lengths


def text_nll(model, rows):
    tokens, lengths = padded(rows, model.parallel.device)
    logits = model.logits(tokens)
    target = tokens[:, 1:]
    losses = F.cross_entropy(logits.float().flatten(0, 1), target.reshape(-1),
                             reduction="none").reshape_as(target)
    indices = torch.arange(1, tokens.shape[1], device=tokens.device)
    losses = losses * (indices[None, :] < lengths[:, None])
    return losses, indices


@torch.no_grad()
def evaluate(writer, banks, batch_size):
    parallel = writer.parallel
    report = {}
    for subject, bank in banks.items():
        rows = bank["rows"]
        ids = parallel.local(torch.arange(len(rows))).tolist()
        totals = []
        for offset in range(0, len(ids), batch_size):
            indices = ids[offset:offset + batch_size]
            losses, positions = text_nll(writer, [rows[i] for i in indices])
            cuts = torch.tensor([bank["common_start"][i] for i in indices], device=losses.device)
            shared = (losses * (positions[None, :] >= cuts[:, None])).sum(1, dtype=torch.float64)
            totals.append(torch.stack((losses.sum(1, dtype=torch.float64), shared), dim=1))
        all_totals = parallel.collect(torch.cat(totals), len(rows)).cpu()
        native, common = all_totals.sum(0).tolist()
        tokens = [len(row) - 1 for row in rows]
        report[subject] = dict(ce=native / sum(tokens),
                               bits_per_byte=common / (sum(bank["common_bytes"]) * log(2)),
                               nll=all_totals[:, 0].tolist(), suffix_nll=all_totals[:, 1].tolist(),
                               tokens=tokens, suffix_bytes=bank["common_bytes"])
    return report


@torch.no_grad()
def capture(writer, tokens, batch_size):
    return {"tokens": tokens.cpu(), "log_probs": torch.cat([
        F.log_softmax(writer.logits(b.to(writer.parallel.device)).float(), -1).half().cpu()
        for b in tokens.split(batch_size)])}


@torch.no_grad()
def compare(writer, ref, batch_size):
    total = torch.zeros(2, dtype=torch.float64, device=writer.parallel.device)
    for batch, saved in zip(ref["tokens"].split(batch_size), ref["log_probs"].split(batch_size), strict=True):
        current = F.log_softmax(writer.logits(batch.to(total.device)).float(), -1)
        reference = saved.to(total.device, torch.float32)
        # Renormalize after storage rounding so that both sides represent probability measures.
        reference = reference.log_softmax(-1)
        total[0] += (reference.exp() * (reference - current)).sum(dtype=torch.float64)
        total[1] += current.shape[0] * current.shape[1]
    result = writer.parallel.reduce(total)
    return (result[0] / result[1]).item()


def load_reference(directory, rank):
    return torch.load(directory / f"held-{rank}.pt", map_location="cpu", weights_only=True, mmap=True)


def draw(writer, count, length, day, purpose, batch):
    rank, device = writer.parallel.rank, writer.parallel.device
    rng = generator(0, day, purpose, stretch=0 if purpose == "dream" else None, rank=rank, device=device)
    return write_dreams(writer, count, length, Protocol().burn, rng, batch)


@torch.no_grad()
def prepare_context(learner, directory, first, dreaming, data, source_day, signature, must_exist):
    """Only the marker certifies a complete pool and every held reference."""
    parallel = learner.parallel
    ready = directory / "ready.json"
    if ready.exists():
        metadata = read_json(ready)
        if metadata["signature"] != signature or metadata["source_day"] != source_day:
            raise ValueError("Bedtime context identity mismatch")
        return metadata
    if must_exist:
        raise FileNotFoundError(f"No frozen bedtime reference for checkpoint in {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    is_large = learner.shards[0].device.type == "cpu"
    generation_batch, scoring_batch = (16, 2) if is_large else (32, 4)
    cfg = Protocol()
    metadata = dict(source_day=source_day, signature=signature)
    with learner.writer(torch.float16) as writer:
        if first:
            rows = data["evaluation"]["code"]["rows"][:cfg.batch_size]
            # Match the cache check across all models at 128 native input tokens.
            windows = torch.tensor([r[:128] for r in rows], device=parallel.device)
            metadata["cache_check"] = cache_distance(writer, parallel.local(windows))
            if not 0 <= metadata["cache_check"]["max_tv"] < 0.01:
                raise RuntimeError(f"Cache check failed: {metadata['cache_check']}")
            sample = draw(writer, cfg.base_dreams, cfg.text_length, 0, "base", generation_batch)
            base = parallel.collect(sample, cfg.base_dreams).cpu()
            held = parallel.local(base[:cfg.held_dreams]).to(parallel.device)
            if parallel.primary:
                save_tensor_file(directory / "base-tokens.pt", base)
        else:
            held = draw(writer, cfg.held_dreams, cfg.dream_length, source_day, "held", generation_batch)
        if dreaming:
            pool = draw(writer, cfg.dreams, cfg.dream_length, source_day, "dream", generation_batch)
    parallel.synchronize()
    metadata["sampling_with_writer_seconds"] = monotonic() - started
    scored = monotonic()
    with learner.writer(torch.bfloat16) as writer:
        reference = capture(writer, held, scoring_batch)
        save_tensor_file(directory / f"held-{parallel.rank}.pt", reference)
        metadata["held_sha256"] = tensor_sha256(parallel.collect(held, cfg.held_dreams))
        if dreaming:
            health, targets = score_pool(writer, pool, cfg.dreams, scoring_batch, top_k=cfg.top_k)
            all_tokens = parallel.collect(pool, cfg.dreams)
            if parallel.primary:
                entropy, surprise, typicality, distinct = health.unbind(-1)
                metadata["pool"] = dict(entropy=entropy.mean().item(), surprisal=surprise.mean().item(),
                                        typicality=typicality.mean().item(), distinct=distinct.mean().item(),
                                        degenerate=((distinct < .3) | (entropy > 6)).float().mean().item(),
                                        sha256=tensor_sha256(all_tokens), count=len(all_tokens))
                save_tensor_file(directory / "pool.pt", {"tokens": all_tokens.cpu(),
                                 "values": targets.values.cpu(), "indices": targets.indices.cpu()})
        if first:
            evaluation = evaluate(writer, data["evaluation"], scoring_batch)
            if parallel.primary:
                write_json(directory / "evaluation.json", evaluation)
    parallel.barrier()
    if parallel.primary:
        metadata["reference_and_scoring_seconds"] = monotonic() - scored
        write_json(ready, metadata)
        sync_dir(directory)
    parallel.barrier()
    return read_json(ready)

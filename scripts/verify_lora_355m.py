"""Audit the two streams, nightly minibatch order and the actual BF16 bedtime teacher."""

from hashlib import sha256
import json
import os
from pathlib import Path

import torch

from dreaming_transformer.checkpoints import write_json
from dreaming_transformer.data import DOMAINS, DataBundle, Stream, core_stream
from dreaming_transformer.dreams import live_targets
from dreaming_transformer.lora import bedtime_snapshot, install_adapter
from dreaming_transformer.objectives import text_cross_entropy
from dreaming_transformer.randomness import day_split_generator
from dreaming_transformer.schedule import lora_arm_names
from stream_355m import ArchivedStudy


STUDY = Path("/study")
RANK = int(os.environ.get("LORA_RANK", "8"))
ARMS = lora_arm_names(RANK)


def digest(value: list) -> str:
    return sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def reference_orders(stream: Stream, seed: int) -> list[dict]:
    """Reconstruct the original dense nightly as three real permutations and intervening dream draws."""
    cfg = stream.protocol
    orders = []
    for night in range(1, len(stream.days) + 1):
        rng = day_split_generator(seed, night, colab=True)
        day = stream.day(night, rng)
        current = [[DOMAINS[s], i] for s, i in zip(day.train_sources.tolist(), day.source_rows.tolist(), strict=True)]
        batches = []
        for _ in range(3):
            permutation = torch.randperm(len(day.train), generator=rng)
            for batch in permutation.split(cfg.batch_size):
                batches.append(batch.tolist())
                torch.randperm(cfg.dreams, generator=rng)
        orders.append({"admissions": digest(current), "real_minibatches": digest(batches)})
    return orders


def archive_and_development() -> tuple[ArchivedStudy, Stream]:
    """Verify original admissions and disjoint calibration windows; freeze real batch hashes for both arms."""
    study = ArchivedStudy.load()
    original = study.stream
    development = Stream(original.protocol, DataBundle.load(STUDY / "development-data"), core_stream())

    def keys(tensors):
        return {row.tobytes() for tensor in tensors for row in tensor.numpy()}

    official = keys([*original.data.train.values(), *original.data.evaluation.values()])
    training, held = (keys(x.values()) for x in (development.data.train, development.data.evaluation))
    if (len(training) != 38 * 640 or len(held) != 8 * 128 or training & held
            or (training | held) & official):
        raise ValueError("Training and held-out passages in the independent stream failed the overlap audit")
    for night in range(1, 39):
        study.day(night)  # Checks the exact seed-0 archive against its recorded admissions.
    write_json(STUDY / "input-audit.json", {
        "development_unique_training_pool": len(training), "development_unique_evaluation": len(held),
        "development_official_exact_overlap": 0, "development_internal_exact_overlap": 0,
        "archived": study.audit_text(), "development_orders": reference_orders(development, 1),
        "official_orders": reference_orders(original, 0),
    })
    return study, development


@torch.no_grad()
def predictions(model, rows):
    """Capture ordinary scoring, autoregressive cached decoding, and the actual soft targets."""
    prefix = model.forward(rows[:, :-2], cache=True)
    decoded = model.forward(rows[:, -2:-1], past=prefix.past_key_values, cache=True).logits
    targets = live_targets(model, rows, 32)
    return model.logits(rows), decoded, targets.indices, targets.values


def verify_teacher(study: ArchivedStudy, development: Stream) -> None:
    """Exercise the single-GPU 355M network and prove frozen tensors and both teacher paths are isolated."""
    model = study.model()
    rows = development.data.train["code"][:2, :34].to(model.parallel.device).long()
    clean = predictions(model, rows)
    base_parameters = dict(model.network.named_parameters())
    base_versions = {k: p._version for k, p in base_parameters.items()}
    factors = install_adapter(model, RANK, 1)
    if not all(torch.equal(a, b) for a, b in zip(clean, predictions(model, rows), strict=True)):
        raise ValueError("Zero adapters changed pretrained predictions")
    size = sum(p.numel() for p in factors.parameters())
    if size != 393_216 * RANK or any(p.requires_grad for p in base_parameters.values()):
        raise ValueError("Unexpected trainable parameters")
    optimizer = torch.optim.Adam(factors.parameters(), lr=4e-4)

    def update():
        optimizer.zero_grad(set_to_none=True)
        text_cross_entropy(model.logits(rows), rows).backward()
        torch.nn.utils.clip_grad_norm_(factors.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()

    update()
    teacher = bedtime_snapshot(model)
    fixed = predictions(teacher, rows)
    if not all(torch.equal(a, b) for a, b in zip(fixed, predictions(model, rows), strict=True)):
        raise ValueError("Bedtime snapshot and learner disagree")
    adapted = [(a.float() - b.float()).abs().max().item() for a, b in zip(clean, fixed, strict=True)]
    if min(adapted[0], adapted[1], adapted[3]) <= 0:
        raise ValueError("The nonzero adapter failed to affect cached decoding or teacher scoring")
    for name, p in model.network.named_parameters():
        other = teacher.network.get_parameter(name)
        if other.requires_grad or (p.data_ptr() == other.data_ptr()) == p.requires_grad:
            raise ValueError(f"Incorrect teacher storage sharing at {name}")
    update()
    if not all(torch.equal(a, b) for a, b in zip(fixed, predictions(teacher, rows), strict=True)):
        raise ValueError("Student training altered the teacher")
    if torch.equal(fixed[0], predictions(model, rows)[0]) or any(
            p._version != base_versions[k] for k, p in base_parameters.items()):
        raise ValueError("Student failed to change independently of the backbone")
    write_json(STUDY / "teacher-audit.json", {
        "rank": RANK, "base_parameters": sum(p.numel() for p in base_parameters.values()), "trainable_parameters": size,
        "student_adapter_bytes": sum(p.nbytes for p in factors.parameters()),
        "bedtime_adapter_bytes": sum(p.nbytes for p in factors.parameters()),
        "adam_state_bytes": sum(t.nbytes for state in optimizer.state.values() for t in state.values()),
        "zero_max_logit_change": 0, "frozen_base_parameter_version_changes": 0,
        "frozen_teacher_max_logit_change_after_update": 0, "adapted_max_logit_change": adapted[0],
        "adapted_cached_logit_change": adapted[1], "adapted_top32_probability_change": adapted[3],
    })


if __name__ == "__main__":
    archive, development_stream = archive_and_development()
    verify_teacher(archive, development_stream)
    print("Verified both 38-day streams and the 355M BF16 teacher.", flush=True)

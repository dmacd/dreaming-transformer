"""Check anchor immutability and EMA updates on a text and a dream step at 7B."""

import argparse
from hashlib import sha256
import os
from pathlib import Path

import torch
import torch.distributed as dist

from dreaming_transformer.checkpoints import run_lock, write_json
from dreaming_transformer.data import DataBundle, Stream, core_stream
from dreaming_transformer.dreams import fp16_writer_for, live_targets, write_dreams
from dreaming_transformer.models import FrozenTeacher, ModelFamily, _local, _parameters, load_learner
from dreaming_transformer.parallel import parallel_session
from dreaming_transformer.randomness import DayRandomness
from dreaming_transformer.schedule import Protocol
from dreaming_transformer.trainer import RunOptions, Trainer


def fingerprint(tensors) -> str:
    digest = sha256()
    for tensor in tensors:
        array = _local(tensor.detach()).cpu().contiguous().numpy()
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    bundle = DataBundle.load(args.data)
    family = ModelFamily.create(bundle.provenance["model"], bundle.provenance["revision"])
    config = Protocol()
    stream = Stream(config, bundle, core_stream())
    options = RunOptions("day_whole_ema_2day", 0, 3e-6, 16, 0, validate_cache=True, fp16_dreams=True)
    with parallel_session("cuda") as parallel, run_lock(args.output.parent, parallel):
        if parallel.size != 8:
            raise ValueError("Use the pilot's eight ranks")
        learner = load_learner(
            family, parallel, bfloat16=True, initialization_seed=0, checkpoint_activations=True,
        )
        trainer = Trainer(learner, stream, args.output.parent, options)
        fixed = FrozenTeacher(learner, tau=None).model
        base, _ = trainer.prepare_baseline()
        base_before = fingerprint((base.tokens, base.log_probs))
        fixed_before = fingerprint(fixed.network.parameters())
        rng = DayRandomness.create(0, 1, parallel.device, parallel.rank, colab=False, nightly=False)
        text = parallel.local(stream.day(1, rng.split).train[:config.batch_size]).to(parallel.device)
        with fp16_writer_for(learner) as sampler:
            dreams = write_dreams(sampler, config.batch_size, config.dream_length, config.burn, rng.dream(0), 16)
        del sampler
        targets = live_targets(fixed, dreams, config.top_k)
        update = trainer.ema.update
        maximum_by_step = []

        @torch.no_grad()
        def verify_update() -> None:
            previous = {name: _local(p).clone() for name, p in _parameters(trainer.ema.model.network).items()}
            update()
            current = _parameters(learner.network)
            maximum = torch.zeros((), device=parallel.device)
            for name, target in _parameters(trainer.ema.model.network).items():
                expected = torch.lerp(previous[name], _local(current[name]), 1 / options.ema_tau)
                maximum = torch.maximum(maximum, (_local(target) - expected).abs().max())
            maximum_by_step.append(parallel.reduce(maximum, dist.ReduceOp.MAX).item())

        trainer.ema.update = verify_update
        trainer._optimize_batch(text, None, "text", 1)
        trainer._optimize_batch(dreams, targets, "dream", 1)
        trainer.optimizer.zero_grad(set_to_none=True)
        drift = base.compare(learner, trainer.drift_batch)
        captured = live_targets(fixed, dreams, config.top_k)
        local_checks = torch.tensor([
            base_before == fingerprint((base.tokens, base.log_probs)),
            fixed_before == fingerprint(fixed.network.parameters()),
            torch.equal(captured.indices, targets.indices) and torch.equal(captured.values, targets.values),
        ], dtype=torch.int32, device=parallel.device)
        immutable = parallel.reduce(local_checks, dist.ReduceOp.MIN).tolist()
        passed = all(immutable) and maximum_by_step == [0.0, 0.0]
        result = {
            "revision": family.revision,
            "world_size": parallel.size,
            "steps": ["text", "dream"],
            "tau": options.ema_tau,
            "ema_step_max_abs_delta": maximum_by_step,
            "base_reference_immutable": bool(immutable[0]),
            "fixed_parameters_immutable": bool(immutable[1]),
            "fixed_targets_immutable": bool(immutable[2]),
            "post_update_drift": drift,
            "passed": passed,
        }
        if parallel.primary:
            write_json(args.output, result)
            print(result, flush=True)
        if not passed:
            raise RuntimeError("Anchor or EMA invariant failed")


if __name__ == "__main__":
    main()

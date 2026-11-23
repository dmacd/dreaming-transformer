"""Compare cached and live BF16 targets on the same OLMo 2 dream windows."""

import argparse
from contextlib import nullcontext
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.attention import SDPBackend, sdpa_kernel

from dreaming_transformer.checkpoints import write_json
from dreaming_transformer.data import DataBundle, tensor_sha256
from dreaming_transformer.dreams import fp16_writer_for, live_targets, score_pool, write_dreams
from dreaming_transformer.models import FrozenTeacher, ModelFamily, load_learner, writer_for
from dreaming_transformer.parallel import parallel_session
from dreaming_transformer.randomness import DayRandomness
from dreaming_transformer.schedule import Protocol


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--math-scoring", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    bundle = DataBundle.load(args.data)
    family = ModelFamily.create(bundle.provenance["model"], bundle.provenance["revision"])
    config = Protocol()
    count = 128
    with parallel_session("cuda") as parallel:
        if parallel.size != 8:
            raise ValueError("Use the pilot's eight ranks")
        microbatch = config.batch_size // parallel.size
        learner = load_learner(
            family, parallel, bfloat16=True, initialization_seed=0, checkpoint_activations=True,
        )
        rng = DayRandomness.create(0, 1, parallel.device, parallel.rank, colab=False, nightly=False)
        with fp16_writer_for(learner) as sampler:
            local = write_dreams(sampler, count, config.dream_length, config.burn, rng.dream(0), 16)
        del sampler
        tokens = parallel.collect(local, count)
        if args.math_scoring:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        policy = sdpa_kernel(SDPBackend.MATH) if args.math_scoring else nullcontext()
        batch_sizes = (config.batch_size, microbatch)
        maximum = torch.zeros(len(batch_sizes), device=parallel.device)
        counts = torch.zeros((len(batch_sizes), 2), device=parallel.device, dtype=torch.int64)
        with policy:
            with writer_for(learner) as scorer:
                cached = [
                    score_pool(scorer, local, count, size, top_k=config.top_k)[1]
                    for size in batch_sizes
                ]
            del scorer
            teacher = FrozenTeacher(learner, tau=None)
            order = torch.randperm(count, generator=rng.text)
            for batch in order.split(config.batch_size):
                rows = parallel.local(batch).to(parallel.device)
                live = live_targets(teacher.model, tokens[rows], config.top_k)
                for index, targets in enumerate(cached):
                    expected = targets.select(rows)
                    delta = (expected.values - live.values).abs().max()
                    maximum[index] = torch.maximum(maximum[index], delta)
                    counts[index, 0] += (expected.indices != live.indices).sum()
                    counts[index, 1] += (expected.values != live.values).sum()
        peak = parallel.reduce(maximum, dist.ReduceOp.MAX).tolist()
        differences = parallel.reduce(counts).tolist()
        data = {
            "revision": family.revision,
            "writer": "fp16_math_sdpa",
            "scoring": "bf16_math_sdpa" if args.math_scoring else "bf16_default",
            "dream_count": count,
            "dream_hash": tensor_sha256(tokens),
            "live_local_batch": microbatch,
            "stored": {
                str(size): {
                    "max_probability_delta": delta,
                    "different_token_ids": mismatch[0],
                    "different_probabilities": mismatch[1],
                    "comparisons": count * config.dream_length * config.top_k,
                }
                for size, delta, mismatch in zip(batch_sizes, peak, differences, strict=True)
            },
        }
        if parallel.primary:
            write_json(args.output, data)
            print(data, flush=True)


if __name__ == "__main__":
    main()

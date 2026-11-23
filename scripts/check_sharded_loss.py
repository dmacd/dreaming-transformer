"""Compare one-rank and multi-rank FSDP2 on identical global batches."""

import argparse
import json
import os
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch.distributed.tensor import DTensor

from dreaming_transformer.checkpoints import write_json
from dreaming_transformer.models import ModelFamily, _parameters, load_learner
from dreaming_transformer.objectives import Targets, dream_cross_entropy, text_cross_entropy
from dreaming_transformer.parallel import parallel_session


def full_tensor(value: torch.Tensor) -> torch.Tensor:
    return value.full_tensor() if isinstance(value, DTensor) else value


def gradients(model, baseline: Path, create: bool) -> dict:
    parameters = _parameters(model.network)
    if create:
        save_file(
            {name: full_tensor(parameter.grad.detach()).cpu().contiguous() for name, parameter in parameters.items()},
            baseline,
        )
        return {}

    stats = torch.zeros(3, dtype=torch.float64, device=model.parallel.device)
    with safe_open(baseline, framework="pt", device="cpu") as reference:
        if set(reference.keys()) != set(parameters):
            raise ValueError("Sharded and eager gradient parameter sets differ")
        for name, parameter in parameters.items():
            actual = full_tensor(parameter.grad.detach())
            if model.parallel.primary:
                expected = reference.get_tensor(name).to(model.parallel.device)
                difference = actual - expected
                stats[0] += difference.square().sum(dtype=torch.float64)
                stats[1] += expected.square().sum(dtype=torch.float64)
                stats[2] = torch.maximum(stats[2], difference.abs().max())
                del expected, difference
            del actual
    if not model.parallel.primary:
        return {}
    numerator, denominator, maximum = stats.tolist()
    return {"relative_gradient_l2": (numerator / denominator) ** 0.5, "max_gradient_delta": maximum}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--create-reference", action="store_true")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--reference-partitions", type=int, default=1)
    parser.add_argument("--text-length", type=int, default=256)
    parser.add_argument("--dream-length", type=int, default=128)
    args = parser.parse_args()

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    family = ModelFamily.create(args.model, args.revision)
    with parallel_session("cuda") as parallel:
        if not parallel.sharded or (parallel.size == 1) != args.create_reference:
            parser.error("Use torchrun to create the reference on one rank and compare with multiple ranks")
        if args.batch < 1 or args.batch % parallel.size or min(args.text_length, args.dream_length, args.reference_partitions) < 1:
            parser.error("Use positive lengths and a batch divisible by world size")
        if args.batch % args.reference_partitions:
            parser.error("Global batch must divide evenly into reference partitions")
        learner = load_learner(family, parallel, bfloat16=True, initialization_seed=0, checkpoint_activations=True)
        if args.create_reference:
            args.reference.mkdir(parents=True, exist_ok=False)
        expected_losses = {} if args.create_reference else json.loads((args.reference / "losses.json").read_text())
        rng = torch.Generator().manual_seed(1917)
        results = {}
        passed = True
        for kind, length in (("text", args.text_length), ("dream", args.dream_length)):
            learner.network.zero_grad(set_to_none=True)
            windows = torch.randint(family.vocab, (args.batch, length + 1), generator=rng)
            local = parallel.local(windows).to(parallel.device)
            partitions = args.reference_partitions if args.create_reference else 1
            losses = []
            # This serial diagnostic preserves the same global mean while
            # matching the forward shape used by each distributed rank.
            for batch in local.split(len(local) // partitions):
                logits = learner.logits(batch)
                if kind == "text":
                    loss = text_cross_entropy(logits, batch)
                else:
                    k = min(32, family.vocab)
                    positions = batch[:, :-1, None] + torch.arange(k, device=parallel.device)
                    indices = (positions % family.vocab).to(torch.int32)
                    targets = Targets(torch.full_like(indices, 0.5 / k, dtype=torch.float32), indices)
                    loss = dream_cross_entropy(logits, targets)
                losses.append(loss.detach())
                (loss / partitions).backward()
                del loss, logits
            average = parallel.reduce(torch.stack(losses).mean()).item() / parallel.size
            norm = torch.nn.utils.clip_grad_norm_(learner.network.parameters(), float("inf"), error_if_nonfinite=True)
            stats = {"loss": average, "gradient_norm": full_tensor(norm).item()}
            stats.update(gradients(learner, args.reference / f"{kind}.safetensors", args.create_reference))
            if parallel.primary and not args.create_reference:
                stats["loss_delta"] = abs(average - expected_losses[kind])
                passed = passed and stats["loss_delta"] <= 0.002 and stats["relative_gradient_l2"] <= 0.03
            results[kind] = stats
            if parallel.primary:
                print(kind, json.dumps(stats), flush=True)

        if parallel.primary:
            if args.create_reference:
                write_json(args.reference / "losses.json", {kind: row["loss"] for kind, row in results.items()})
            write_json(args.output, {
                "model": args.model, "world_size": parallel.size,
                "reference_partitions": args.reference_partitions, "results": results, "passed": passed,
            })
            if not passed:
                raise SystemExit("Loss or gradient difference exceeded the BF16 validation tolerance")


if __name__ == "__main__":
    main()

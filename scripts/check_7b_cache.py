"""Compare cache parity on the pilot's held-out prefixes with no training."""

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import replace
import math
import os
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from torch.nn.attention import SDPBackend, sdpa_kernel

from dreaming_transformer.checkpoints import write_json
from dreaming_transformer.data import DataBundle
from dreaming_transformer.dreams import cache_distance, fp16_writer_for
from dreaming_transformer.models import ModelFamily, load_learner, writer_for
from dreaming_transformer.parallel import Parallel, parallel_session
from dreaming_transformer.schedule import Protocol


def measure(writer, tokens, backend) -> dict:
    parallel = writer.parallel
    local = replace(writer, parallel=Parallel(parallel.device))
    start = perf_counter()
    try:
        with sdpa_kernel(backend) if backend is not None else nullcontext():
            result = cache_distance(local, tokens)
        if not all(math.isfinite(value) for value in result.values()):
            result = {"error": "Nonfinite cache distance"}
    except RuntimeError as error:
        result = {"error": str(error)}
    result["seconds"] = perf_counter() - start
    ranks = [None] * parallel.size
    dist.all_gather_object(ranks, result)
    errors = {f"rank{rank}": row["error"] for rank, row in enumerate(ranks) if "error" in row}
    if errors:
        return {"errors": errors}
    return {
        "max_tv": max(row["max_tv"] for row in ranks),
        "mean_tv": sum(row["mean_tv"] for row in ranks) / len(ranks),
        "seconds": max(row["seconds"] for row in ranks),
        "by_rank": ranks,
    }


@contextmanager
def fp32_logits(writer):
    head = writer.network.get_output_embeddings()
    if head.bias is not None or head.weight.dtype != torch.bfloat16:
        raise ValueError("The output projection must be bias-free with BF16 weights")
    original = head.forward

    def project(hidden):
        shape = (*hidden.shape[:-1], head.out_features)
        with torch.autocast("cuda", enabled=False):
            values = torch.mm(
                hidden.reshape(-1, head.in_features).to(torch.bfloat16),
                head.weight.T,
                out_dtype=torch.float32,
            )
        return values.reshape(shape)

    head.forward = project
    try:
        yield
    finally:
        head.forward = original


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--fp32-logits", action="store_true", help="test BF16 projections with FP32 output")
    variant.add_argument("--fp16", action="store_true", help="test FP16 cache parity across evaluation sets")
    args = parser.parse_args()

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    cpu_data = DataBundle.load(args.data)
    family = ModelFamily.create(cpu_data.provenance["model"], cpu_data.provenance["revision"])
    report = {"model": family.identifier, "revision": family.revision, "threshold": 0.01, "results": {}}
    with parallel_session("cuda") as parallel:
        if parallel.size != 8:
            raise ValueError("Use the same eight ranks as the pilot")
        tokens = parallel.local(cpu_data.evaluation["code"][:Protocol().batch_size, :128]).to(parallel.device)
        learner = load_learner(family, parallel, bfloat16=True, initialization_seed=0, checkpoint_activations=True)

        def record(name: str, result: dict) -> None:
            if parallel.primary:
                report["results"][name] = result
                write_json(args.output, report)
                print(f"{name} {result.get('max_tv', result.get('errors'))}", flush=True)

        if args.fp16:
            with fp16_writer_for(learner) as writer:
                for name, windows in cpu_data.evaluation.items():
                    prefix = parallel.local(windows[:Protocol().batch_size, :128]).to(parallel.device)
                    record(f"fp16_math_{name}", measure(writer, prefix, None))
            return

        with writer_for(learner) as writer:
            original = writer.network.config._attn_implementation
            report["default_attention"] = original
            if args.fp32_logits:
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
                with fp32_logits(writer):
                    record("bf16_fp32_logits_sdpa", measure(writer, tokens, None))
                    record("bf16_fp32_logits_math", measure(writer, tokens, SDPBackend.MATH))
                return
            record("bf16_default", measure(writer, tokens, None))
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            record("bf16_no_reduced_precision_reduction", measure(writer, tokens, None))
            for backend in (
                SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH,
            ):
                record(f"bf16_{backend.name.lower()}", measure(writer, tokens, backend))
            writer.network.config._attn_implementation = "eager"
            record("bf16_transformers_eager", measure(writer, tokens, None))
            writer.network.config._attn_implementation = original
        del writer
        torch.cuda.empty_cache()
        with writer_for(replace(learner, bfloat16=False)) as writer:
            record("fp32_diagnostic", measure(writer, tokens, SDPBackend.MATH))


if __name__ == "__main__":
    main()

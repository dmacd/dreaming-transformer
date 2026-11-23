"""Measure local NCCL collectives on the selected GPUs."""

import argparse
import json

import torch
import torch.distributed as dist

from dreaming_transformer.parallel import parallel_session


def milliseconds(operation, iterations: int, device: torch.device) -> float:
    for _ in range(5):
        operation()
    dist.barrier()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(iterations):
        operation()
    end.record()
    end.synchronize()
    result = torch.tensor(begin.elapsed_time(end) / iterations, device=device)
    dist.all_reduce(result, op=dist.ReduceOp.MAX)
    return result.item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes-mib", type=int, nargs="+", default=[4, 32, 128, 512])
    parser.add_argument("--iterations", type=int, default=30)
    args = parser.parse_args()
    if min(args.sizes_mib) < 1 or args.iterations < 1:
        parser.error("Sizes and iterations must be positive")
    with parallel_session("cuda") as parallel:
        if parallel.size < 2:
            parser.error("Use torchrun with at least two CUDA ranks")
        for mib in args.sizes_mib:
            bytes_count = mib * 1024**2
            elements = bytes_count // (parallel.size * 2)
            if elements * 2 * parallel.size != bytes_count:
                parser.error("Each payload must divide evenly across ranks")
            local = torch.full((elements,), parallel.rank + 1, device=parallel.device, dtype=torch.bfloat16)
            full = local.new_empty(elements * parallel.size)
            gather = milliseconds(lambda: dist.all_gather_into_tensor(full, local), args.iterations, parallel.device)
            for rank, block in enumerate(full.split(elements)):
                if not bool((block == rank + 1).all()):
                    raise RuntimeError("Unexpected values in all-gather")

            del local, full, block
            elements //= 2
            local = torch.empty(elements, device=parallel.device, dtype=torch.float32)
            full = local.new_full((elements * parallel.size,), parallel.rank + 1)
            scatter = milliseconds(lambda: dist.reduce_scatter_tensor(local, full), args.iterations, parallel.device)
            if not bool((local == parallel.size * (parallel.size + 1) // 2).all()):
                raise RuntimeError("Unexpected values in reduce-scatter")
            if parallel.primary:
                print(json.dumps({
                    "ranks": parallel.size, "payload_mib": mib,
                    "all_gather_dtype": "bf16", "reduce_scatter_dtype": "fp32",
                    "all_gather_ms": gather, "reduce_scatter_ms": scatter,
                    "all_gather_gbps": bytes_count / gather / 1e6, "reduce_scatter_gbps": bytes_count / scatter / 1e6,
                }), flush=True)


if __name__ == "__main__":
    main()

"""Single-process and single-node training primitives."""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
import os

import torch
from torch import Tensor
import torch.distributed as dist
from torch.distributed.tensor import DTensor


@dataclass(frozen=True)
class Parallel:
    device: torch.device
    rank: int = 0
    size: int = 1
    sharded: bool = False

    @property
    def primary(self) -> bool:
        return self.rank == 0

    def barrier(self) -> None:
        if self.size > 1:
            dist.barrier()

    def reduce(self, values: Tensor, op: dist.ReduceOp = dist.ReduceOp.SUM) -> Tensor:
        if self.size > 1:
            dist.all_reduce(values, op=op)
        return values

    def sizes(self, count: int) -> tuple[int, ...]:
        share, extra = divmod(count, self.size)
        return tuple(share + int(rank < extra) for rank in range(self.size))

    def local(self, values: Tensor) -> Tensor:
        counts = self.sizes(len(values))
        start = sum(counts[: self.rank])
        return values.narrow(0, start, counts[self.rank])

    def collect(self, local: Tensor, count: int) -> Tensor:
        """Gather contiguous rank blocks, including uneven stretch allocations."""
        if self.size == 1:
            return local
        counts = self.sizes(count)
        if len(local) != counts[self.rank]:
            raise ValueError("Local row count disagrees with the global partition")
        maximum = max(counts)
        if len(local) < maximum:
            padded = local.new_zeros((maximum, *local.shape[1:]))
            padded[: len(local)].copy_(local)
            local = padded
        gathered = local.new_empty((maximum * self.size, *local.shape[1:]))
        dist.all_gather_into_tensor(gathered, local.contiguous())
        if all(size == maximum for size in counts):
            return gathered
        return torch.cat([chunk[:size] for chunk, size in zip(gathered.split(maximum), counts)])

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def clip_gradients(self, params, maximum: float) -> float:
        if not self.sharded:
            return torch.nn.utils.clip_grad_norm_(params, maximum, error_if_nonfinite=True).item()
        grads = [parameter.grad for parameter in params if parameter.grad is not None]
        local = [grad.to_local() if isinstance(grad, DTensor) else grad for grad in grads]
        # Accumulate the norm statistic accurately across differently sized shards.
        # Model gradients and Adam use FP32.
        local_norms = torch.stack([torch.linalg.vector_norm(grad, dtype=torch.float64) for grad in local])
        norm = self.reduce(local_norms.square().sum()).sqrt()
        if not torch.isfinite(norm):
            raise FloatingPointError("Non-finite gradient norm")
        scale = (maximum / (norm + 1e-6)).clamp(max=1).float()
        torch._foreach_mul_(local, scale)
        return norm.item()


@contextmanager
def parallel_session(device_name: str):
    size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda":
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    else:
        device = torch.device(device_name)
    if size == 1 and "RANK" not in os.environ:
        yield Parallel(device)
        return
    if device.type != "cuda":
        raise ValueError("The sharded trainer requires CUDA devices")
    dist.init_process_group(backend="nccl", timeout=timedelta(minutes=5), device_id=device)
    try:
        yield Parallel(device, dist.get_rank(), dist.get_world_size(), sharded=True)
    finally:
        dist.destroy_process_group()

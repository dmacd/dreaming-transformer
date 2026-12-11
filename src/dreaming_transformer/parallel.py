"""Single-process and single-node training primitives."""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
import math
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

    @property
    def tensor_group(self):
        return None

    def reduce(self, values: Tensor, op: dist.ReduceOp = dist.ReduceOp.SUM) -> Tensor:
        if self.size > 1:
            dist.all_reduce(values, op=op, group=self.tensor_group)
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
        dist.all_gather_into_tensor(gathered, local.contiguous(), group=self.tensor_group)
        if all(size == maximum for size in counts):
            return gathered
        return torch.cat([chunk[:size] for chunk, size in zip(gathered.split(maximum), counts)])

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @property
    def devices(self) -> tuple[torch.device, ...]:
        return (self.device,)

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


@dataclass(frozen=True)
class PairedParallel(Parallel):
    """Each data replica owns two decoder stages on adjacent GPUs."""

    first: torch.device = torch.device("cpu")
    first_group: object | None = None
    last_group: object | None = None

    @property
    def tensor_group(self):
        return self.last_group

    @property
    def devices(self) -> tuple[torch.device, ...]:
        return (self.first, self.device)

    def synchronize(self) -> None:
        for device in self.devices:
            torch.cuda.synchronize(device)

    @torch.no_grad()
    def clip_gradients(self, params, maximum: float) -> float:
        grads = [p.grad for p in params]
        if any(g is None for g in grads):
            raise RuntimeError("An adapter factor received no gradient")
        stage_norms = []
        for device, group in zip(self.devices, (self.first_group, self.last_group), strict=True):
            bucket = []
            nbytes = 0
            stage = [g for g in grads if g.device == device]
            for index, gradient in enumerate(stage):
                bucket.append(gradient)
                nbytes += gradient.nbytes
                if nbytes < 32 * 1024**2 and index + 1 < len(stage):
                    continue
                flat = torch.cat([value.reshape(-1) for value in bucket])
                if self.size > 1:
                    dist.all_reduce(flat, group=group)
                    flat.div_(self.size)
                chunks = flat.split([value.numel() for value in bucket])
                torch._foreach_copy_(bucket, [part.view_as(value) for part, value in zip(chunks, bucket)])
                bucket = []
                nbytes = 0
            stage_norms.append(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(stage))).item())
        # These PCIe GPUs use host staging for all inter-stage transfers, even norm scalars.
        norm = math.hypot(*stage_norms)
        if not math.isfinite(norm):
            raise FloatingPointError("Non-finite adapter gradient norm")
        scale = min(1.0, maximum / (norm + 1e-6))
        for device in self.devices:
            torch._foreach_mul_([g for g in grads if g.device == device], scale)
        return norm


@contextmanager
def paired_session(device_name: str):
    if device_name == "cpu" or not torch.cuda.is_available():
        raise ValueError("Paired OLMo adapters require two CUDA devices per process")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    size = int(os.environ.get("WORLD_SIZE", "1"))
    if int(os.environ.get("LOCAL_WORLD_SIZE", str(size))) != size or torch.cuda.device_count() < 2 * size:
        raise ValueError("Expose two GPUs per data replica on one node")
    first, last = (torch.device("cuda", 2 * local_rank + stage) for stage in (0, 1))
    torch.cuda.set_device(last)
    if size == 1:
        yield PairedParallel(last, first=first)
        return
    # A device-bound default NCCL group forbids a second group on another local device.
    # Gloo handles host barriers. Each stage has its own NCCL communicator.
    dist.init_process_group("gloo", timeout=timedelta(minutes=10))
    try:
        first_group = dist.new_group(backend="nccl")
        last_group = dist.new_group(backend="nccl")
        yield PairedParallel(last, dist.get_rank(), size, first=first, first_group=first_group, last_group=last_group)
    finally:
        dist.destroy_process_group()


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

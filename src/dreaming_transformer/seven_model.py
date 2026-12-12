"""Four-rank full-weight learners and frozen, per-rank sampling replicas."""

from contextlib import contextmanager
from datetime import timedelta
import gc
import math
import os

import torch
import torch.distributed as dist
from torch.distributed.fsdp import CPUOffloadPolicy
from torch.nn.attention import SDPBackend, sdpa_kernel

from .models import CausalModel, ModelFamily, _materialize, _parameter_pairs, _prepare
from .parallel import Parallel
from .seven_data import LR, MODELS, model_snapshot


def connect():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    timeout = timedelta(minutes=60)
    dist.init_process_group("nccl", timeout=timeout, device_id=device)
    cpu_group = dist.new_group(backend="gloo", timeout=timeout)
    return Parallel(device, rank, dist.get_world_size(), True), cpu_group


class FullLearner:
    def __init__(self, scale, parallel, cpu_group):
        self.parallel = parallel
        self.cpu_group = cpu_group
        family = ModelFamily.create(model_snapshot(scale), MODELS[scale][1])
        network = family.from_weights(0)
        self.count = sum(p.numel() for p in network.parameters())
        offload = CPUOffloadPolicy(pin_memory=True) if scale == "22b" else None
        _prepare(network, parallel, True, True, True, offload_policy=offload)
        self.model = CausalModel(network, family, parallel, True)
        self.names, self.params = zip(*network.named_parameters())
        self.shards = [torch.nn.Parameter(p.to_local().detach()) for p in self.params]
        if not all(p.requires_grad and p.dtype == torch.float32 for p in self.params):
            raise ValueError("All pretrained parameters must participate in full-weight FP32 Adam")
        if sum(s.numel() for s in self.shards) * parallel.size != self.count:
            raise ValueError("Unequal or missing shards")
        self.adam = torch.optim.Adam(self.shards, lr=LR, fused=True)

    def place_moments(self, *, training):
        """Free space for frozen replicas while preserving the full FP32 Adam state."""
        if self.shards[0].device.type == "cpu":
            return
        for parameter, state in self.adam.state.items():
            device = parameter.device if training else torch.device("cpu")
            for name in ("exp_avg", "exp_avg_sq"):
                if state[name].device != device:
                    state[name] = state[name].to(device)

    @torch.no_grad()
    def update(self):
        torch.cuda.synchronize()
        grads = []
        for name, parameter, shard in zip(self.names, self.params, self.shards, strict=True):
            if parameter.to_local().data_ptr() != shard.data_ptr() or parameter.grad is None:
                raise RuntimeError(f"Missing full-weight gradient or changed shard at {name}")
            shard.grad = parameter.grad.to_local()
            grads.append(shard.grad)
        norms = torch.stack(torch._foreach_norm(grads))
        square = norms.double().square().sum().to(self.parallel.device)
        norm = self.parallel.reduce(square).sqrt().item()
        if not math.isfinite(norm):
            raise FloatingPointError("Nonfinite gradient norm")
        if norm > 1:
            torch._foreach_mul_(grads, 1.0 / (norm + 1e-6))
        self.place_moments(training=True)
        self.adam.step()
        self.adam.zero_grad(set_to_none=True)
        self.model.network.zero_grad(set_to_none=True)
        return norm

    @contextmanager
    def writer(self, dtype):
        """Gather half-precision shards on the host to bound peak accelerator memory."""
        parallel = self.parallel
        self.place_moments(training=False)
        torch.cuda.empty_cache()
        network = self.model.family.empty(dtype)
        _materialize(network, parallel.device)
        network.tie_weights()
        with torch.no_grad():
            for target, param in _parameter_pairs(network, self.model.network):
                shard = param.to_local().detach().to(device="cpu", dtype=dtype).contiguous()
                full = torch.empty(tuple(param.shape), dtype=dtype)
                dist.all_gather_into_tensor(full, shard, group=self.cpu_group)
                target.copy_(full)
        network.eval().requires_grad_(False)
        try:
            if dtype == torch.float16:
                with sdpa_kernel(SDPBackend.MATH):
                    yield CausalModel(network, self.model.family, parallel, False)
            else:
                yield CausalModel(network, self.model.family, parallel, True)
        finally:
            network.to_empty(device="meta")
            gc.collect()
            torch.cuda.empty_cache()

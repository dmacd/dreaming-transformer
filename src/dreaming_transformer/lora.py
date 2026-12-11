"""A persistent GPT-2 adapter and its immutable bedtime copy."""

from copy import deepcopy
from dataclasses import replace
from math import sqrt

import torch
from torch import Tensor, nn
from transformers.pytorch_utils import Conv1D

from .models import CausalModel
from .parallel import PairedParallel


PROJECTIONS = ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")


class LowRankUpdate(nn.Module):
    def __init__(self, inputs: int, outputs: int, rank: int, rng: torch.Generator):
        super().__init__()
        self.a = nn.Parameter(torch.randn(inputs, rank, generator=rng) / sqrt(inputs))
        self.b = nn.Parameter(torch.zeros(rank, outputs))

    def forward(self, inputs: Tensor) -> Tensor:
        return (inputs @ self.a) @ self.b  # alpha = rank


class AdaptedProjection(nn.Module):
    def __init__(self, base: Conv1D, adapter: LowRankUpdate):
        super().__init__()
        self.base = base
        self.adapter = adapter

    def forward(self, inputs: Tensor) -> Tensor:
        return self.base(inputs) + self.adapter(inputs)


def install_adapter(learner: CausalModel, rank: int, seed: int) -> nn.ModuleDict:
    """Return exactly the factors optimized and checkpointed."""
    if isinstance(learner.parallel, PairedParallel):
        return learner.network.install_adapter(rank, seed)
    if learner.family.config.model_type != "gpt2" or learner.parallel.sharded:
        raise ValueError("The shared-backbone adapter study uses one GPT-2 process")
    network = learner.network
    network.requires_grad_(False)
    rng = torch.Generator().manual_seed(1_000_000 + seed)
    factors = nn.ModuleDict()
    for index, block in enumerate(network.transformer.h):
        for path in PROJECTIONS:
            base = block.get_submodule(path)
            if not isinstance(base, Conv1D):
                raise ValueError(f"Expected a fused GPT-2 Conv1D projection at {path}")
            inputs, outputs = base.weight.shape  # HF Conv1D stores (in, out).
            adapter = LowRankUpdate(inputs, outputs, rank, rng).to(base.weight)
            factors[f"block{index}_{path.replace('.', '_')}"] = adapter
            parent, name = path.split(".")
            setattr(block.get_submodule(parent), name, AdaptedProjection(base, adapter))
    return factors


def bedtime_snapshot(learner: CausalModel) -> CausalModel:
    """Copy active factors while sharing frozen backbone parameters and read-only buffers."""
    network = learner.network
    shared = {id(value): value for value in network.parameters() if not value.requires_grad}
    shared.update({id(value): value for value in network.buffers()})
    fixed = deepcopy(network, shared).eval().requires_grad_(False)
    return replace(learner, network=fixed)

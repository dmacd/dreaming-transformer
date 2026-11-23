"""The text and detached-tail dream cross-entropies."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class Targets:
    values: Tensor
    indices: Tensor

    def select(self, rows: Tensor) -> "Targets":
        return Targets(self.values[rows], self.indices[rows])


def text_cross_entropy(logits: Tensor, windows: Tensor, *, reduction: str = "mean") -> Tensor:
    expected = windows[:, 1:].long().reshape(-1)
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), expected, reduction=reduction)


@torch.no_grad()
def teacher_top(logits: Tensor, k: int) -> Targets:
    values, indices = F.softmax(logits.float(), dim=-1).topk(k, dim=-1)
    return Targets(values, indices.to(torch.int32))


def dream_target(log_probs: Tensor, teacher: Targets) -> Tensor:
    values = teacher.values.detach()
    indices = teacher.indices.long()
    probabilities = log_probs.detach().exp()
    learner_top = probabilities.gather(-1, indices)
    tail = (1 - values.sum(-1, keepdim=True)).clamp_min(0)
    learner_tail = (1 - learner_top.sum(-1, keepdim=True)).clamp_min(1e-6)
    return probabilities.mul_(tail / learner_tail).scatter_(-1, indices, values)


def dream_cross_entropy(logits: Tensor, teacher: Targets) -> Tensor:
    log_probs = F.log_softmax(logits.float(), dim=-1)
    target = dream_target(log_probs, teacher)
    return -(target * log_probs).sum(dim=-1).mean()

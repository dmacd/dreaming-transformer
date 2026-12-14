"""Evaluation on held-out text and immutable predictive distributions."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .data import DataBundle
from .models import CausalModel
from .objectives import text_cross_entropy


@torch.no_grad()
def cross_entropy(model: CausalModel, windows: Tensor, batch_size: int) -> float:
    total = torch.zeros((), device=model.parallel.device, dtype=torch.float64)
    for batch in windows.split(batch_size):
        local = model.parallel.local(batch).to(model.parallel.device)
        if len(local):
            total.add_(text_cross_entropy(model.logits(local), local, reduction="sum"))
        else:
            # Every FSDP rank participates in the forward, even for a one-window source bank.
            model.logits(batch[:1].to(model.parallel.device))
    total = model.parallel.reduce(total)
    return total.item() / (len(windows) * (windows.shape[1] - 1))


@dataclass(frozen=True)
class KLReference:
    tokens: Tensor
    log_probs: Tensor

    @classmethod
    @torch.no_grad()
    def capture(
        cls, writer: CausalModel, local_tokens: Tensor, batch_size: int, dtype: torch.dtype = torch.float16,
    ) -> "KLReference":
        refs = []
        for batch in local_tokens.split(batch_size):
            log_probs = F.log_softmax(writer.logits(batch).float(), dim=-1)
            refs.append(log_probs.to(dtype))
        return cls(local_tokens, torch.cat(refs))

    @torch.no_grad()
    def compare(self, learner: CausalModel, batch_size: int) -> float:
        device = learner.parallel.device
        total = torch.zeros(2, device=device, dtype=torch.float64)
        for batch, refs in zip(self.tokens.split(batch_size), self.log_probs.split(batch_size), strict=True):
            current = F.log_softmax(learner.logits(batch).float(), dim=-1)
            reference = refs.float()
            total[0].add_((reference.exp() * (reference - current)).sum(dtype=torch.float64))
            total[1].add_(current.shape[0] * current.shape[1])
        total = learner.parallel.reduce(total)
        return (total[0] / total[1]).item()


@dataclass(frozen=True)
class DreamClassifier:
    names: tuple[str, ...]
    log_probs: Tensor

    @classmethod
    def fit(cls, data: DataBundle, base_samples: Tensor, vocab: int, *, alpha: float) -> "DreamClassifier":
        def counts(tokens: Tensor) -> Tensor:
            return torch.bincount(tokens.cpu().reshape(-1).long(), minlength=vocab)

        general = counts(data.general) + counts(base_samples)
        unigrams = torch.stack([general, *(counts(windows) for windows in data.train.values())]).double() + alpha
        return cls(("general", *data.train), (unigrams / unigrams.sum(dim=-1, keepdim=True)).log().float())

    def summarize(self, tokens: Tensor, health: Tensor) -> tuple[dict[str, float], dict[str, int]]:
        table = self.log_probs.to(tokens.device)
        likeliest = table[:, tokens.long()].sum(dim=-1).argmax(dim=0)
        counts = torch.bincount(likeliest, minlength=len(self.names)).tolist()
        entropy, surprisal, typicality, distinct = health.unbind(-1)
        stats = {
            "entropy": entropy.mean().item(),
            "surprisal": surprisal.mean().item(),
            "typicality": typicality.mean().item(),
            "unique": distinct.mean().item(),
            "degenerate": ((distinct < 0.3) | (entropy > 6.0)).float().mean().item(),
            "general_share": counts[0] / len(tokens),
        }
        return stats, dict(zip(self.names, counts, strict=True))

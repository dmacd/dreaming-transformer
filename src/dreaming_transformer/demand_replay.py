"""Joint loss-based selection with a causal adaptation specialist and a frozen replay reference."""

from dataclasses import dataclass
from random import Random

import torch
from torch import Tensor

from .models import CausalModel
from .objectives import text_cross_entropy


def text_update(model: CausalModel, optimizer: torch.optim.Optimizer, batch: Tensor) -> float:
    """Take one clipped next-token update using the same objective as the archived learner."""
    optimizer.zero_grad(set_to_none=True)
    loss = text_cross_entropy(model.logits(batch), batch)
    loss.backward()
    model.parallel.clip_gradients((p for p in model.network.parameters() if p.requires_grad), 1.0)
    optimizer.step()
    return loss.detach().item()


@torch.no_grad()
def passage_losses(model: CausalModel, batch: Tensor) -> Tensor:
    """Return one mean next-token loss per passage on the device running the learner."""
    values = text_cross_entropy(model.logits(batch), batch, reduction="none").view(len(batch), -1)
    return values.mean(dim=1)


@dataclass
class DemandReplay:
    learner: CausalModel
    learner_optimizer: torch.optim.Optimizer
    specialist: CausalModel
    specialist_optimizer: torch.optim.Optimizer
    pretrained: CausalModel
    sampler: Random
    history: list[Tensor]
    pretrained_losses: list[float]

    def admit(self, fresh: Tensor) -> tuple[Tensor, Tensor]:
        """Fit the specialist on this arrival and cache each passage's two reference losses."""
        for _ in range(3):
            text_update(self.specialist, self.specialist_optimizer, fresh)
        return passage_losses(self.specialist, fresh), passage_losses(self.pretrained, fresh)

    def select_and_train(self, fresh: Tensor, specialist_losses: Tensor) -> dict:
        """Score the new batch and a uniform sample of strictly older passages, then train on the top half."""
        count = len(fresh)
        old_ids = self.sampler.sample(range(len(self.history)), min(len(self.history), count))
        new_ids = list(range(len(self.history), len(self.history) + count))
        current = passage_losses(self.learner, fresh)
        if old_ids:
            old = torch.stack([self.history[i] for i in old_ids]).to(fresh.device)
            old_reference = current.new_tensor([self.pretrained_losses[i] for i in old_ids])
            gaps = torch.cat([current - specialist_losses, passage_losses(self.learner, old) - old_reference])
            candidates = torch.cat([fresh, old])
        else:
            gaps, candidates = current - specialist_losses, fresh
        if not torch.isfinite(gaps).all():
            raise FloatingPointError("Nonfinite passage loss difference")
        selected = torch.argsort(gaps, descending=True, stable=True)[:count]
        loss = text_update(self.learner, self.learner_optimizer, candidates[selected])
        ids = new_ids + old_ids
        return {"old_candidates": old_ids, "loss_gaps": gaps.tolist(),
                "selected": [ids[i] for i in selected.tolist()], "learner_loss": loss}

    def archive(self, fresh: Tensor, pretrained_losses: Tensor) -> None:
        """Make this admitted batch eligible for the next arrival."""
        if len(fresh) != len(pretrained_losses):
            raise ValueError("Each historical passage needs its own pretrained reference loss")
        self.history.extend(fresh.cpu().unbind())
        self.pretrained_losses.extend(pretrained_losses.tolist())

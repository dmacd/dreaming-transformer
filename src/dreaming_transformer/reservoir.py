"""A uniform reservoir of the real training windows admitted on completed days."""

from dataclasses import dataclass
from random import Random

import torch
from torch import Tensor

from .data import Day


@dataclass(frozen=True)
class WindowReservoir:
    capacity: int
    seen: int
    tokens: Tensor
    sources: Tensor
    rows: Tensor

    @classmethod
    def empty(cls, width: int, capacity: int = 4096) -> "WindowReservoir":
        return cls(
            capacity,
            0,
            torch.empty((0, width), dtype=torch.int32),
            torch.empty(0, dtype=torch.int32),
            torch.empty(0, dtype=torch.int64),
        )

    def admit(self, day: Day, rng: Random) -> "WindowReservoir":
        """Apply Algorithm R once per new window, preserving the tokens and original IDs."""
        size = len(self.rows)
        indices = list(range(size))
        for offset in range(len(day.train)):
            position = self.seen + offset
            if position < self.capacity:
                indices.append(size + offset)
            else:
                slot = rng.randrange(position + 1)
                if slot < self.capacity:
                    indices[slot] = size + offset
        selected = torch.tensor(indices, dtype=torch.int64)
        return WindowReservoir(
            self.capacity,
            self.seen + len(day.train),
            torch.cat((self.tokens, day.train))[selected],
            torch.cat((self.sources, day.train_sources))[selected],
            torch.cat((self.rows, day.source_rows))[selected],
        )

    def checkpoint(self) -> dict:
        return {
            "capacity": self.capacity,
            "seen": self.seen,
            "tokens": self.tokens.tolist(),
            "sources": self.sources.tolist(),
            "rows": self.rows.tolist(),
        }

    @classmethod
    def restore(cls, saved: dict, width: int) -> "WindowReservoir":
        size = min(saved["capacity"], saved["seen"])
        if not (len(saved["tokens"]) == len(saved["sources"]) == len(saved["rows"]) == size):
            raise ValueError("Invalid checkpoint reservoir length")
        return cls(
            saved["capacity"],
            saved["seen"],
            torch.tensor(saved["tokens"], dtype=torch.int32).reshape(size, width),
            torch.tensor(saved["sources"], dtype=torch.int32),
            torch.tensor(saved["rows"], dtype=torch.int64),
        )

"""Bind the replay sampler to the ordered training passages from the reference run."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import torch
from torch import Tensor

from .data import DOMAINS, Stream
from .randomness import generator
from .schedule import ARMS, Event, events


@dataclass(frozen=True)
class ReplayArchive:
    tokens: Tensor
    days: tuple[tuple[Event, ...], ...]
    arrivals_sha256: str

    @classmethod
    def load(cls, stream: Stream, seed: int, days: int, directory: Path) -> "ReplayArchive":
        """Verify the reference order and prepare reproducible global row IDs, including on resume."""
        digest = sha256()
        sampler = Random(seed)
        tokens, plans = [], []
        for night in range(1, days + 1):
            saved = json.loads((directory / f"night-{night:04d}.json").read_text())
            day = stream.day(night, generator(seed, night, "split"))
            ids = [[DOMAINS[source], row] for source, row in zip(
                day.train_sources.tolist(), day.source_rows.tolist(), strict=True)]
            if saved["night"] != night or saved["current_windows"] != ids:
                raise ValueError(f"The admitted training passages differ from the reference on day {night}")
            digest.update(json.dumps(ids, separators=(",", ":")).encode() + b"\n")
            tokens.append(day.train)
            plans.append(tuple(events(stream.protocol, ARMS["uniform_replay"], range, range,
                                      prior_arrivals=(night - 1) * stream.protocol.arrivals, replay_rng=sampler)))
        return cls(torch.cat(tokens), tuple(plans), digest.hexdigest())

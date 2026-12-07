"""Bind the replay sampler to the ordered training passages from the reference run."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import torch
from torch import Tensor

from .data import DOMAINS, Stream
from .randomness import day_split_generator
from .schedule import ARMS, EXPERIMENT1_REPLAY_PPM, Event, events


@dataclass(frozen=True)
class ReplayArchive:
    tokens: Tensor
    days: tuple[tuple[Event, ...], ...]
    arrivals_sha256: str
    ppm: int

    @classmethod
    def load(cls, stream: Stream, seed: int, days: int, directory: Path, *, colab: bool = False,
             ppm: int = EXPERIMENT1_REPLAY_PPM) -> "ReplayArchive":
        """Verify the reference order and prepare reproducible global row IDs, including on resume."""
        if not 0 <= ppm <= 1_000_000:
            raise ValueError("Replay must sample a fraction of the available history between zero and one")
        digest = sha256()
        sampler = Random(seed)
        tokens, plans = [], []
        for night in range(1, days + 1):
            saved = json.loads((directory / f"night-{night:04d}.json").read_text())
            day = stream.day(night, day_split_generator(seed, night, colab=colab))
            ids = [[DOMAINS[source], row] for source, row in zip(
                day.train_sources.tolist(), day.source_rows.tolist(), strict=True)]
            if saved["night"] != night or saved["current_windows"] != ids:
                raise ValueError(f"The admitted training passages differ from the reference on day {night}")
            digest.update(json.dumps(ids, separators=(",", ":")).encode() + b"\n")
            tokens.append(day.train)
            plans.append(tuple(events(stream.protocol, ARMS["uniform_replay"], range, range,
                                      prior_arrivals=(night - 1) * stream.protocol.arrivals, replay_rng=sampler,
                                      replay_ppm=ppm)))
        return cls(torch.cat(tokens), tuple(plans), digest.hexdigest(), ppm)

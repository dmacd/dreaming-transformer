"""Arm-independent random streams for a simulated day."""

from hashlib import sha256
from dataclasses import dataclass

import torch


def generator(
    seed: int,
    day: int,
    purpose: str,
    *,
    stretch: int | None = None,
    rank: int | None = None,
    device: torch.device | str = "cpu",
) -> torch.Generator:
    key = f"{seed}/{day}/{purpose}/{stretch}/{rank}".encode()
    value = int.from_bytes(sha256(key).digest()[:8], "little")
    return torch.Generator(device=device).manual_seed(value)


def day_split_generator(seed: int, night: int, *, colab: bool) -> torch.Generator:
    """Reproduce the protocol's shuffle before admitting a day's fresh windows."""
    if colab:
        return torch.Generator().manual_seed(1_000_003 * (seed + 1) + 7919 * night)
    return generator(seed, night, "split")


@dataclass
class DayRandomness:
    seed: int
    night: int
    device: torch.device
    rank: int
    split: torch.Generator
    text: torch.Generator
    shuffle: torch.Generator
    colab_dreams: torch.Generator | None = None

    @classmethod
    def create(
        cls, seed: int, night: int, device: torch.device, rank: int, *, colab: bool, nightly: bool,
    ) -> "DayRandomness":
        split = day_split_generator(seed, night, colab=colab)
        if not colab:
            return cls(
                seed, night, device, rank,
                split,
                generator(seed, night, "text"),
                generator(seed, night, "shuffle"),
            )
        base = seed + 1
        text = split if nightly else torch.Generator().manual_seed(5_000_011 * base + 7919 * night)
        dream_factor = 2_000_029 if nightly else 6_000_007
        dreams = torch.Generator(device=device).manual_seed(dream_factor * base + 104_729 * night)
        shuffle = torch.Generator().manual_seed(9_000_011 * base + 7919 * night)
        return cls(seed, night, device, rank, split, text, shuffle, dreams)

    def dream(self, stretch: int | None = None) -> torch.Generator:
        if self.colab_dreams is not None:
            return self.colab_dreams
        purpose = "held" if stretch is None else "dream"
        return generator(self.seed, self.night, purpose, stretch=stretch, rank=self.rank, device=self.device)


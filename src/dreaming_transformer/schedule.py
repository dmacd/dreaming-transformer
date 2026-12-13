"""The day plan and optimizer order from sections 3.6 and 3.7."""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from itertools import accumulate
from random import Random
from typing import Literal


@dataclass(frozen=True)
class Protocol:
    text_length: int = 256
    batch_size: int = 16
    windows: int = 640
    holdout: int = 32
    dreams: int = 2048
    dream_length: int = 128
    burn: int = 16
    top_k: int = 32
    held_dreams: int = 64
    block_steps: int = 160
    stretch_size: int = 4
    repeat_gap: int = 2
    base_dreams: int = 512

    def __post_init__(self) -> None:
        if self.batch_size < 1 or not 0 < self.holdout < self.windows:
            raise ValueError("A day needs positive training and held-out batches")
        if self.training_windows % self.batch_size:
            raise ValueError("Training windows must fill complete global batches")
        if min(self.text_length, self.dream_length, self.top_k, self.held_dreams, self.stretch_size) < 1:
            raise ValueError("Prediction lengths, top-k, held dreams, and stretch size must be positive")
        if self.dreams < self.batch_size or self.base_dreams < self.held_dreams:
            raise ValueError("Dream pools must cover a batch and the drift sample")
        if min(self.block_steps, self.repeat_gap, self.burn) < 0:
            raise ValueError("Block steps, repeat gap, and burn-in must be nonnegative")

    @property
    def training_windows(self) -> int:
        return self.windows - self.holdout

    @property
    def arrivals(self) -> int:
        return self.training_windows // self.batch_size


TINY = Protocol(
    text_length=8,
    batch_size=2,
    windows=12,
    holdout=4,
    dreams=24,
    dream_length=5,
    burn=2,
    top_k=4,
    held_dreams=4,
    block_steps=4,
    stretch_size=2,
    base_dreams=8,
)


@dataclass(frozen=True)
class Arm:
    schedule: Literal["night", "bunched", "once", "spread", "rolling", "uniform_replay", "standard_replay"]
    anchor: Literal["none", "fixed", "ema"]
    adapter_rank: int = 0
    stored_replay: bool = False


LORA_RANKS = (8, 16, 32, 64)


def lora_arm_names(rank: int) -> tuple[str, str]:
    """Return the dreaming and text-only conditions for a supported adapter rank."""
    if rank not in LORA_RANKS:
        raise ValueError(f"Choose an adapter rank from {LORA_RANKS}")
    return f"lora{rank}_free", f"lora{rank}_nodream"


ARMS = {
    **{name: Arm("night", anchor, rank) for rank in LORA_RANKS
       for name, anchor in zip(lora_arm_names(rank), ("fixed", "none"), strict=True)},
    "uniform_replay": Arm("uniform_replay", "none"),
    "standard_replay": Arm("standard_replay", "none"),
    "replay_stored": Arm("night", "none", stored_replay=True),
    "once_nodream": Arm("once", "none"),
    "finetune_nodream": Arm("night", "none"),
    "finetune_free": Arm("night", "fixed"),
    "day_whole_morning_evening_dawn": Arm("bunched", "fixed"),
    "day_whole_morning_evening_once": Arm("once", "fixed"),
    "day_whole_ema_2day": Arm("spread", "ema"),
    "day_whole_ema_rolling": Arm("rolling", "ema"),
    "day_whole_morning": Arm("spread", "fixed"),
}


@dataclass(frozen=True)
class ArrivalTime:
    time: int
    batches: tuple[int, ...]


def arrival_stretches(
    arrivals: int, repeats: int, gap: int, stretch_size: int
) -> tuple[tuple[ArrivalTime, ...], ...]:
    """Group arrivals and repeats, putting trailing repeats in the final stretch."""
    times: dict[int, list[tuple[int, int]]] = {}
    for batch in range(arrivals):
        for repeat in range(repeats + 1):
            time = batch + repeat * gap
            times.setdefault(time, []).append((repeat, batch))
    count = (arrivals + stretch_size - 1) // stretch_size
    stretches: list[list[ArrivalTime]] = [[] for _ in range(count)]
    for time, batches in sorted(times.items()):
        stretch = min(time // stretch_size, count - 1)
        stretches[stretch].append(ArrivalTime(time, tuple(batch for _, batch in sorted(batches))))
    return tuple(tuple(cycle) for cycle in stretches)


def budget_shares(total: int, text_steps: Sequence[int]) -> tuple[int, ...]:
    weights = sum(text_steps)
    ends = (round(total * steps / weights) for steps in accumulate(text_steps))
    result = []
    previous = 0
    for end in ends:
        result.append(end - previous)
        previous = end
    return tuple(result)


@dataclass(frozen=True)
class Event:
    kind: Literal["held", "pool", "text", "dream", "probe", "replay"]
    stretch: int = 0
    windows: tuple[int, ...] = ()
    count: int = 0
    block: bool = False
    mark: str = ""
    history: tuple[int, ...] = ()


Order = Callable[[int], Sequence[int]]
EXPERIMENT1_REPLAY_PPM = 13_734


def replay_batch_count(prior_arrivals: int, ppm: int = EXPERIMENT1_REPLAY_PPM) -> int:
    """Round the preregistered share of prior minibatches to the nearest whole minibatch."""
    return (ppm * prior_arrivals + 500_000) // 1_000_000


def historical_passages(seen: int, ppm: int) -> int:
    """Round a positive fraction of historical windows up to a whole passage."""
    if seen < 0 or not 0 < ppm <= 1_000_000:
        raise ValueError("Standard replay needs a positive fraction of available history")
    return (seen * ppm + 999_999) // 1_000_000


def _passes(protocol: Protocol, count: int, order: Order) -> Iterator[tuple[int, ...]]:
    for _ in range(count):
        ids = order(protocol.training_windows)
        for start in range(0, len(ids), protocol.batch_size):
            yield tuple(ids[start : start + protocol.batch_size])


def _updates(arm: Arm, stretch: int, windows: tuple[int, ...]) -> Iterator[Event]:
    yield Event("text", stretch, windows)
    if arm.anchor != "none":
        yield Event("dream", stretch)


def events(protocol: Protocol, arm: Arm, text_order: Order, evening_order: Order, *,
           recent_days: int = 0, prior_arrivals: int = 0, replay_rng: Random | None = None,
           replay_ppm: int = EXPERIMENT1_REPLAY_PPM, reservoir_size: int = 0) -> Iterator[Event]:
    """Plan one day. Rolling indices address today, yesterday, then the preceding day."""
    rolling = arm.schedule == "rolling"
    if recent_days not in (0, 1, 2) or (recent_days and not rolling):
        raise ValueError("Only the rolling schedule can revisit up to two earlier training days")
    yield Event("held", count=protocol.held_dreams)
    if arm.schedule == "standard_replay":
        if replay_rng is None:
            raise ValueError("Standard replay needs its seeded historical sampler")
        yield Event("probe", mark="0")
        for arrival in range(prior_arrivals, prior_arrivals + protocol.arrivals):
            start = arrival * protocol.batch_size
            old = replay_rng.sample(range(start), historical_passages(start, replay_ppm))
            yield Event("text", arrival, tuple(range(start, start + protocol.batch_size)), history=tuple(old))
        return
    if arm.schedule == "uniform_replay":
        if replay_rng is None and prior_arrivals:
            raise ValueError("The replay sampler must continue across arrivals")
        sampler = replay_rng if replay_rng is not None else Random(0)
        yield Event("probe", mark="0")
        batch = protocol.batch_size
        for prior in range(prior_arrivals, prior_arrivals + protocol.arrivals):
            boundary = prior * batch
            drawn = sampler.sample(range(boundary), replay_batch_count(prior, replay_ppm) * batch)
            for start in range(0, len(drawn), batch):
                yield Event("replay", prior, tuple(drawn[start:start + batch]))
            yield Event("text", prior, tuple(range(boundary, boundary + batch)))
        return
    if arm.schedule == "night":
        if reservoir_size and (not arm.stored_replay or replay_rng is None or reservoir_size < protocol.batch_size):
            raise ValueError("Stored replay needs a sampleable reservoir from earlier days")
        if arm.anchor == "fixed":
            yield Event("pool", count=protocol.dreams)
        yield Event("probe", mark="0")
        for windows in _passes(protocol, 3, text_order):
            yield from _updates(arm, 0, windows)
            if reservoir_size:
                yield Event("replay", windows=tuple(replay_rng.sample(range(reservoir_size), protocol.batch_size)))
        if arm.anchor == "fixed":
            for _ in range(protocol.block_steps):
                yield Event("dream", block=True)
        if reservoir_size:
            for _ in range(protocol.block_steps):
                yield Event("replay", block=True,
                            windows=tuple(replay_rng.sample(range(reservoir_size), protocol.batch_size)))
        return

    once = arm.schedule == "once"
    stretch_size = protocol.stretch_size if arm.schedule in ("spread", "rolling") else protocol.arrivals
    stretches = arrival_stretches(protocol.arrivals, 0 if once or rolling else 2, protocol.repeat_gap, stretch_size)
    weights = [sum(len(at.batches) for at in stretch) * (1 + recent_days) for stretch in stretches]
    prior_order = evening_order(recent_days * protocol.training_windows) if recent_days else ()
    weights[-1] += 2 * protocol.arrivals if once else 0
    pools = budget_shares(protocol.dreams, weights)
    blocks = budget_shares(protocol.block_steps, weights)
    if min(pools) < protocol.batch_size:
        raise ValueError("Every stretch must have enough dreams for a global batch")

    if arm.anchor == "fixed":
        for index, count in enumerate(pools):
            yield Event("pool", stretch=index, count=count)
    yield Event("probe", mark="0")
    marks = tuple(((protocol.arrivals * n + 3) // 4, str(n / 4)) for n in range(1, 4))
    for index, stretch in enumerate(stretches):
        if arm.anchor == "ema":
            yield Event("pool", stretch=index, count=pools[index])
        for at in stretch:
            for batch in at.batches:
                start = batch * protocol.batch_size
                yield from _updates(arm, index, tuple(range(start, start + protocol.batch_size)))
            for revisit in range(at.time * recent_days, (at.time + 1) * recent_days):
                start = revisit * protocol.batch_size
                windows = tuple(protocol.training_windows + row for row in prior_order[start:start + protocol.batch_size])
                yield from _updates(arm, index, windows)
            for arrival, mark in marks:
                if at.time + 1 == arrival:
                    yield Event("probe", mark=mark)
        if once:
            for windows in _passes(protocol, 2, evening_order):
                yield from _updates(arm, index, windows)
        if arm.anchor != "none":
            for _ in range(blocks[index]):
                yield Event("dream", index, block=True)
    yield Event("probe", mark="1")


"""Partition a single fresh-plus-history optimizer batch into mixed physical batches."""

from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class MixedBatch:
    fresh: tuple[int, ...]
    history: tuple[int, ...]
    fresh_weights: tuple[float, ...]


def rank_rows(chunk, rank, size):
    """Give every data rank both populations while preserving each window's global weight."""
    ids, weights, counts = [], [], []
    for values, mass in ((chunk.fresh, chunk.fresh_weights), (chunk.history, (1.0,) * len(chunk.history))):
        if not values:
            counts.append(0)
            continue
        n = len(values)
        slots = max(size, n)
        counts.append(slots)
        for i in range(rank, slots, size):
            j = i % n
            ids.append(values[j])
            weights.append(mass[j] / ((slots - 1 - j) // n + 1))
    return ids, weights, counts


def mixed_batches(fresh, history):
    """Keep both kinds in each forward pass and give each unique passage unit total weight."""
    width = len(fresh)
    if width < 1:
        raise ValueError("An arrival needs fresh passages")
    if not history:
        yield MixedBatch(fresh, (), (1.0,) * width)
        return
    # A pass contains at most width+1 rows. If history is very large, a fresh
    # row can occur in several passes; the accumulated loss still counts it once.
    groups = max((width + len(history) + width) // (width + 1),
                 (len(history) + width - 1) // width)
    slots = max(groups, width)
    assignments = tuple(fresh[i % width] for i in range(slots))
    occurrences = Counter(assignments)
    new_size, new_extra = divmod(slots, groups)
    old_size, old_extra = divmod(len(history), groups)
    new_start = old_start = 0
    for i in range(groups):
        new_stop = new_start + new_size + (i < new_extra)
        old_stop = old_start + old_size + (i >= groups - old_extra)
        current = assignments[new_start:new_stop]
        yield MixedBatch(current, history[old_start:old_stop], tuple(1 / occurrences[r] for r in current))
        new_start, old_start = new_stop, old_stop

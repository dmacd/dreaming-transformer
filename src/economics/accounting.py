"""Exclusive synchronized component times, using the economics worker's envelope convention."""

from contextlib import contextmanager
from time import perf_counter

import torch


class Ledger:
    """Record exclusive CUDA-synchronized intervals and charge remaining overhead to the enclosing operation."""

    def __init__(self):
        self.rows = []
        self.active = False

    @contextmanager
    def component(self, name, role="update"):
        """Time one nonoverlapping component and collect its observed work counters."""
        if self.active:
            raise RuntimeError("Overlapping resource intervals")
        self.active = True
        torch.cuda.synchronize()
        start = perf_counter()
        fields = {}
        try:
            yield fields
        finally:
            torch.cuda.synchronize()
            self.rows.append(dict(component=name, role=role, seconds=perf_counter() - start, **fields))
            self.active = False

    @contextmanager
    def envelope(self, name, role="update"):
        """Record the elapsed time outside any timed components within this operation."""
        torch.cuda.synchronize()
        start, offset = perf_counter(), len(self.rows)
        try:
            yield
        finally:
            torch.cuda.synchronize()
            accounted = sum(row["seconds"] for row in self.rows[offset:])
            self.rows.append(
                dict(component=name, role=role, seconds=max(0.0, perf_counter() - start - accounted))
            )

    def seconds(self, role):
        return sum(row["seconds"] for row in self.rows if row["role"] == role)

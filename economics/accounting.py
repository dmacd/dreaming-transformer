"""Synchronized worker occupancy and a separate, coverage-labelled arithmetic ledger."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from statistics import median
import time

import torch
from torch import nn

from .protocol import read_json


def reference_unit(root: Path) -> tuple[float, float]:
    rows = [read_json(path) for path in sorted((root / "calibration").glob("start-gpu-*.json"))]
    if len(rows) != 8 or len({r["arithmetic_per_sequence"] for r in rows}) != 1:
        raise ValueError("Eight comparable reference calibrations are required")
    return median(r["reference_seconds_per_sequence"] for r in rows), rows[0]["arithmetic_per_sequence"]


@dataclass(frozen=True)
class ModelArithmetic:
    """Account dense projections and both attention products using executed padded shapes."""
    inner_weights: int
    head_weights: int
    layers: int
    attention_width: int
    parameters: int

    @classmethod
    def from_model(cls, model):
        from transformers.pytorch_utils import Conv1D
        head = model.get_output_embeddings()
        linear = sum(m.weight.numel() for m in model.modules() if isinstance(m, (nn.Linear, Conv1D)) and m is not head)
        cfg = model.config
        return cls(linear, head.weight.numel(), cfg.num_hidden_layers, cfg.hidden_size,
                   sum(p.numel() for p in model.parameters()))

    def forward(self, batch, length, attended, logit_positions):
        return (2 * batch * (length * self.inner_weights + logit_positions * self.head_weights)
                + 4 * batch * self.layers * self.attention_width * length * attended)

    def generation(self, shape, full_prefill_logits: bool = False):
        batch, prefill, steps = shape
        initial = self.forward(batch, prefill, prefill, prefill if full_prefill_logits else 1)
        return initial + sum(self.forward(batch, 1, prefill+i, 1) for i in range(1, steps))

    def train(self, shape, trainable: bool = True):
        batch, length = shape
        forward = self.forward(batch, length, length, length)
        # Each linear weight and activation gradient is a separate matrix product.
        activation_gradient = 2*batch*length*(self.inner_weights + self.head_weights)
        weight_gradient = activation_gradient if trainable else 0
        attention_gradients = 8*batch*self.layers*self.attention_width*length*length
        adam = 12 * self.parameters if trainable else 0
        return forward + activation_gradient + weight_gradient + attention_gradients + adam


class Ledger:
    """Keep component intervals exclusive inside a single synchronized occupied-worker envelope."""

    def __init__(self, root: Path, run: str):
        self.tau, self.fref = reference_unit(root)
        self.run = run
        self.rows = []
        self._active = False
        self.stage = 0

    @contextmanager
    def component(self, name: str, ledger="deployed"):
        if self._active:
            raise RuntimeError("Overlapping component intervals")
        self._active = True
        torch.cuda.synchronize()
        tick = time.perf_counter()
        fields = dict(arithmetic=0, coverage="shape-counted dense projections and attention; other operators partial")
        try:
            yield fields
        finally:
            torch.cuda.synchronize()
            self.record(name, time.perf_counter()-tick, fields, ledger)
            self._active = False

    def record(self, name: str, seconds: float, fields: dict, ledger="deployed"):
        ops = fields["arithmetic"]
        self.rows.append(dict(run=self.run, arrival=self.stage, component=name, ledger=ledger,
                              occupied_seconds=seconds, inclusive_fpe=seconds/self.tau, arithmetic_fpe=ops/self.fref,
                              **fields))

    @contextmanager
    def envelope(self, name, ledger="deployed"):
        """Charge Python overhead, tokenization and stalls outside explicitly timed components once."""
        torch.cuda.synchronize()
        start = time.perf_counter()
        first = len(self.rows)
        try:
            yield
        finally:
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            parts = sum(r["occupied_seconds"] for r in self.rows[first:])
            self.record(name, max(0., elapsed-parts), dict(arithmetic=0, coverage="elapsed overhead"), ledger)

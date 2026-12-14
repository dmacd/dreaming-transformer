"""The offline control covers the full pool and selects only from monthly validation."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from scripts.exp345.pooled_iid import shuffled_epoch, validate_step


class PooledControl(unittest.TestCase):
    def test_epoch_covers_each_window_and_resumes_from_offset(self):
        first = shuffled_epoch(0, 0, 96)
        self.assertEqual(sorted(first.tolist()), list(range(96)))
        self.assertTrue(torch.equal(first[32:], shuffled_epoch(0, 0, 96)[32:]))
        self.assertFalse(torch.equal(first, shuffled_epoch(1, 0, 96)))
        self.assertFalse(torch.equal(first, shuffled_epoch(0, 1, 96)))

    def test_early_stop_restores_minimum_and_resets_on_improvement(self):
        with TemporaryDirectory() as tmp:
            model = torch.nn.Linear(1, 1, bias=False)
            trainer = SimpleNamespace(output=Path(tmp), learner=SimpleNamespace(network=model),
                                      parallel=SimpleNamespace(sharded=False),
                                      stream=SimpleNamespace(source_names=("news", "code", "science")))
            state = {"validation": [], "above_best": 0, "learning_seconds": 0}
            for i, loss in enumerate((5, 3, 4, 2, 3, 4)):
                state["updates"] = i
                model.weight.data.fill_(i)
                trainer._ce = lambda source: loss + {"news": 1, "code": 0, "science": -1}[source]
                self.assertEqual(validate_step(trainer, state), i == 5)
            self.assertEqual(state["best"]["updates"], 3)
            saved = torch.load(Path(tmp) / "best-3.pt", weights_only=True)
            self.assertEqual(float(saved["weight"].item()), 3)

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
import torch.distributed as dist

from dreaming_transformer.models import CausalModel, ModelFamily
from dreaming_transformer.objectives import text_cross_entropy
from dreaming_transformer.parallel import Parallel
from dreaming_transformer.seven_eval import text_nll
from dreaming_transformer.seven_state import StateStore


class SevenDayTests(unittest.TestCase):
    def test_ragged_next_token_loss_has_no_padding_targets(self):
        family = ModelFamily.create("tiny", None)
        model = CausalModel(family.from_weights(0).eval(), family, Parallel(torch.device("cpu")), False)
        rows = [[3, 5, 6, 7, 9], [6, 2], [53, 4, 1]]
        losses, _ = text_nll(model, rows)
        for row, actual in zip(rows, losses, strict=True):
            single = torch.tensor([row])
            expected = text_cross_entropy(model.logits(single), single, reduction="sum")
            torch.testing.assert_close(actual.sum(), expected)
            assert actual[len(row)-1:].count_nonzero() == 0


    def test_atomic_adam_fork_and_midday_resume(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        tmp_path = Path(directory.name)
        dist.init_process_group("gloo", rank=0, world_size=1, init_method=f"file://{tmp_path}/rendezvous")
        try:
            parallel = Parallel(torch.device("cpu"))
            p = torch.nn.Parameter(torch.arange(12, dtype=torch.float32))
            adam = torch.optim.Adam([p], lr=0.01, fused=True)
            learner = SimpleNamespace(parallel=parallel, cpu_group=dist.group.WORLD, shards=[p], names=["w"],
                                      adam=adam, count=p.numel())
            store = StateStore(tmp_path, learner, {"seed": 0, "world_size": 1})
            def step():
                p.square().sum().backward()
                adam.step()
                adam.zero_grad()
            step()
            fork = store.publish("shared", {"day": 2, "step": 0, "adam_steps": 1})
            step()
            after_two = p.clone()
            middle = store.publish("dream", {"day": 2, "step": 1, "adam_steps": 2})
            step()
            after_three = p.clone()
            (tmp_path / "dream/.incomplete").mkdir()
            assert store.latest("dream") == middle
            store.restore("dream", middle)
            step()
            torch.testing.assert_close(p, after_three, rtol=0, atol=0)
            store.restore("shared", fork)
            step()
            torch.testing.assert_close(p, after_two, rtol=0, atol=0)
            broken = StateStore(tmp_path, learner, {"seed": 1, "world_size": 1})
            with self.assertRaisesRegex(ValueError, "Wrong model"):
                broken.restore("shared", fork)
        finally:
            dist.destroy_process_group()

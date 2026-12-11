from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from dreaming_transformer.data import fixture_stream
from dreaming_transformer.lora import AdaptedProjection, bedtime_snapshot, install_adapter
from dreaming_transformer.models import ModelFamily, load_learner
from dreaming_transformer.parallel import Parallel
from dreaming_transformer.schedule import ARMS, LORA_RANKS, TINY, lora_arm_names
from dreaming_transformer.trainer import RunOptions, Trainer


class LoRATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.family = ModelFamily.create("tiny", None)
        self.parallel = Parallel(torch.device("cpu"))
        self.stream = fixture_stream(TINY, self.family.vocab)

    def model(self):
        return load_learner(self.family, self.parallel, bfloat16=False, initialization_seed=0)

    def test_doubling_rank_doubles_trainable_state_for_both_conditions(self):
        counts = {}
        for rank in LORA_RANKS:
            teacher_arm, text_arm = (ARMS[name] for name in lora_arm_names(rank))
            self.assertEqual((teacher_arm.adapter_rank, text_arm.adapter_rank), (rank, rank))
            self.assertEqual((teacher_arm.anchor, text_arm.anchor), ("fixed", "none"))
            model = self.model()
            factors = install_adapter(model, rank, 1)
            counts[rank] = sum(p.numel() for p in factors.parameters())
            self.assertEqual(counts[rank], sum(p.numel() for p in model.network.parameters() if p.requires_grad))
        for narrow, wide in zip(LORA_RANKS, LORA_RANKS[1:]):
            self.assertEqual(counts[wide], 2 * counts[narrow])

    def test_snapshot_equals_independently_merged_weights_and_shares_frozen_storage(self):
        model = self.model()
        base = deepcopy(model.network).double()
        windows = self.stream.data.evaluation["code"]
        original = model.logits(windows).detach()
        factors = install_adapter(model, 8, 42)
        self.assertTrue(torch.equal(original, model.logits(windows)))
        with torch.no_grad():
            for adapter in factors.values():
                adapter.b.copy_(adapter.a.new_full(adapter.b.shape, 0.01))
            for name, layer in model.network.named_modules():
                if isinstance(layer, AdaptedProjection):
                    base.get_submodule(name).weight.add_(layer.adapter.a.double() @ layer.adapter.b.double())
        teacher = bedtime_snapshot(model)
        self.assertTrue(torch.equal(teacher.logits(windows), model.logits(windows)))
        self.assertFalse(torch.equal(original, teacher.logits(windows)))
        expected = base(input_ids=windows[:, :-1].long(), use_cache=False).logits
        torch.testing.assert_close(teacher.logits(windows).double(), expected, atol=3e-6, rtol=3e-5)
        for (name, student), (other, frozen) in zip(model.network.named_parameters(),
                                                    teacher.network.named_parameters(), strict=True):
            self.assertEqual(name, other)
            self.assertEqual(student.data_ptr() == frozen.data_ptr(), not student.requires_grad)
            self.assertFalse(frozen.requires_grad)

    def test_real_order_and_resumed_night(self):
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)

            def run(arm, until, folder, resume=False):
                path = root / folder
                path.mkdir(exist_ok=True)
                trainer = Trainer(self.model(), self.stream, path, RunOptions(
                    arm, 0, 4e-4, 8, 1, colab=True, record_batches=True))
                return trainer.run(until, resume_existing=resume)

            full = run("lora8_free", 2, "dream")
            run("lora8_free", 1, "resumed")
            resumed = run("lora8_free", 2, "resumed", True)
            for key in ("eval", "losses", "drift", "dream_hashes", "held_hash", "grad_norm_mean"):
                self.assertEqual(full[-1][key], resumed[-1][key], key)
            run("lora8_nodream", 2, "text")
            run("finetune_free", 2, "dense")
            for night in (1, 2):
                traces = [json.loads((root / key / f"batches/night-{night:04d}.json").read_text())
                          for key in ("dense", "dream", "resumed", "text")]
                for trace in traces[1:]:
                    self.assertEqual(trace["current_windows"], traces[0]["current_windows"])
                    self.assertEqual([u for u in trace["updates"] if u[0] == "text"],
                                     [u for u in traces[0]["updates"] if u[0] == "text"])
                self.assertEqual(traces[1], traces[2])

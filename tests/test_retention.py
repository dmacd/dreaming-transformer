from collections import Counter
from dataclasses import replace
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from dreaming_transformer.data import DataBundle, Stream, fixture_stream
from dreaming_transformer.models import ModelFamily, load_learner
from dreaming_transformer.parallel import Parallel
from dreaming_transformer.randomness import generator
from dreaming_transformer.retention import SwitchTrainer, build_stream_data, historical_windows, switch_days, text_order
from dreaming_transformer.schedule import TINY
from dreaming_transformer.trainer import RunOptions


class RetentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_switch_filters_copied_passages_and_preserves_the_dutch_acquisition_set(self):
        cfg = replace(TINY, text_length=40)
        data = fixture_stream(cfg, 64).data
        provenance = {"model": "tiny", "revision": None, "colab": False}
        german = data.train["german"]
        german = torch.cat((data.train["dutch"][:1], data.evaluation["dutch"][:1], german))
        # Put the shared 32-token fragment at a non-strided position.
        german[0, :2] = 63
        german[0, -3:] = 63
        baseline = DataBundle({"german": german}, data.evaluation, data.general, provenance)
        dutch = DataBundle({"dutch": data.train["dutch"]}, data.evaluation, data.general,
                           {**provenance, "candidate_domain": "dutch"})
        result = build_stream_data(baseline, dutch, cfg)
        self.assertEqual(result.provenance["german_removed"], 2)
        self.assertTrue(torch.equal(result.train["dutch"], dutch.train["dutch"]))
        self.assertTrue(torch.equal(result.train["german"], german[2:]))

    def test_history_excludes_current_text_and_daily_holdouts(self):
        stream = Stream(TINY, fixture_stream(TINY, 64).data, switch_days(TINY))
        for seed in (0, 1):
            days = [stream.day(n, generator(seed, n, "split")) for n in (1, 2, 3)]
            archive = historical_windows(stream, seed, 3)
            self.assertTrue(torch.equal(archive, torch.cat([day.train for day in days[:2]])))
            old = set(map(tuple, archive.tolist()))
            for excluded in (days[0].holdout, days[1].holdout, days[2].train, days[2].holdout):
                self.assertTrue(old.isdisjoint(map(tuple, excluded.tolist())))
            order = text_order(TINY, seed, 2)
            self.assertEqual(Counter(order.flatten().tolist()), dict.fromkeys(range(TINY.training_windows), 3))

    def test_all_methods_share_new_text_and_replay_spends_the_generation_budget(self):
        family = ModelFamily.create("tiny", None)
        stream = Stream(TINY, fixture_stream(TINY, family.vocab).data, switch_days(TINY))
        valid = set(map(tuple, historical_windows(stream, 0, 2).tolist()))
        days = {}
        traces = {}
        replayed = {}
        with TemporaryDirectory() as directory:
            for method in ("dream", "plain", "replay", "replay_interleaved"):
                traces[method] = []
                replayed[method] = []
                arm = "finetune_free" if method == "dream" else "finetune_nodream"
                learner = load_learner(family, Parallel(torch.device("cpu")), bfloat16=False, initialization_seed=0)
                trainer = SwitchTrainer(learner, stream, Path(directory), RunOptions(arm, 0, 3e-6, 8, 0))
                real_step, real_pool = trainer._optimize_batch, trainer.pool
                elapsed = 0.

                def step(tokens, targets, kind, night):
                    nonlocal elapsed
                    elapsed += 1.
                    traces[method].append(kind)
                    if kind == "replay":
                        self.assertTrue(valid.issuperset(map(tuple, tokens.tolist())))
                        replayed[method].extend(tokens.tolist())
                    return real_step(tokens, targets, kind, night)

                def pool(rng):
                    nonlocal elapsed
                    elapsed += 10.
                    return real_pool(rng)

                budget = days["dream"]["training_seconds"] if method.startswith("replay") else None
                count = days["replay"]["steps"]["replay"] if method == "replay_interleaved" else None
                with (patch.object(trainer, "_optimize_batch", new=step), patch.object(trainer, "pool", new=pool),
                      patch("dreaming_transformer.retention.perf_counter", side_effect=lambda: elapsed)):
                    days[method] = trainer.german_day(method, 2, io.StringIO(), budget, count)
        self.assertEqual(len({row["fresh_text_sha256"] for row in days.values()}), 1)
        self.assertEqual(days["dream"]["steps"], {"text": 12, "dream": 16})
        self.assertEqual(days["plain"]["steps"], {"text": 12})
        self.assertEqual(days["replay"]["steps"], {"text": 12, "replay": 26})
        self.assertEqual(days["replay"]["training_seconds"], days["dream"]["training_seconds"])
        self.assertEqual(days["replay"]["replayed_windows"], {"dutch": 52, "german": 0})
        self.assertTrue(days["replay"]["within_time_tolerance"])
        self.assertEqual(replayed["replay_interleaved"], replayed["replay"])
        self.assertEqual(days["replay_interleaved"]["steps"], days["replay"]["steps"])
        self.assertTrue(days["replay_interleaved"]["within_time_tolerance"])
        phases = "".join("T" if step == "text" else "R" for step in traces["replay_interleaved"]).split("T")[1:]
        self.assertEqual({len(phase) for phase in phases}, {2, 3})


if __name__ == "__main__":
    unittest.main()

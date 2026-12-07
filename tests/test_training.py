from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import warnings
import weakref

import torch
from transformers import AutoModelForCausalLM

from dreaming_transformer.checkpoints import Checkpoints, write_json
from dreaming_transformer.data import DOMAINS, Stream, fixture_stream
from dreaming_transformer.dreams import score_pool, write_dreams
from dreaming_transformer.evaluation import KLReference
from dreaming_transformer.models import ModelFamily, load_learner
from dreaming_transformer.parallel import Parallel
from dreaming_transformer.randomness import DayRandomness, generator
from dreaming_transformer.schedule import TINY
from dreaming_transformer.snapshots import snapshot
from dreaming_transformer.trainer import RunOptions, Trainer
from dreaming_transformer.uniform_replay import ReplayArchive


SCIENCE = ("eval", "drift", "kl_bed", "sameday", "midday", "dream_hashes", "held_hash", "losses", "grad_norm_mean")
DAWN = "day_whole_morning_evening_dawn"
EMA = "day_whole_ema_2day"


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def run_arm(self, root, name, arm, days, *, live=False, cadence=0, resume=False, batches=False):
        path = root / name
        path.mkdir(exist_ok=True)
        family = ModelFamily.create("tiny", None)
        module = load_learner(family, Parallel(torch.device("cpu")), bfloat16=False, initialization_seed=0)
        options = RunOptions(arm, 0, 3e-5, 8, cadence, live_fixed_targets=live, record_batches=batches)
        trainer = Trainer(module, fixture_stream(TINY, family.vocab), path, options)
        with warnings.catch_warnings(), redirect_stdout(io.StringIO()):
            warnings.filterwarnings("ignore", message="torch.distributed is disabled")
            warnings.filterwarnings("ignore", message="TypedStorage is deprecated")
            return trainer.run(days, resume_existing=resume)

    def test_t4_metrics_and_t5_pool_hashes_on_day_one(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            dawn = self.run_arm(root, "dawn", DAWN, 1)[1]
            live = self.run_arm(root, "live", DAWN, 1, live=True)[1]
            for key in SCIENCE:
                self.assertEqual(dawn[key], live[key], key)
            once = self.run_arm(root, "once", "day_whole_morning_evening_once", 1)[1]
            night = self.run_arm(root, "night", "finetune_free", 1)[1]
            for row in (once, night):
                self.assertEqual(dawn["dream_hashes"], row["dream_hashes"])
                self.assertEqual(dawn["held_hash"], row["held_hash"])

    def test_batch_trace_identifies_every_text_and_dream_update(self):
        with TemporaryDirectory() as folder:
            family = ModelFamily.create("tiny", None)
            stream = fixture_stream(TINY, family.vocab)
            learner = load_learner(family, Parallel(torch.device("cpu")), bfloat16=False, initialization_seed=0)
            path = Path(folder)
            trainer = Trainer(learner, stream, path, RunOptions("finetune_free", 0, 3e-5, 8, 0, record_batches=True))
            row = trainer.run(1, resume_existing=False)[1]
            trace = json.loads((path / "batches/night-0001.json").read_text())
            self.assertEqual(trace["pool_sha256"], row["dream_hashes"])
            self.assertEqual([s for s, _ in trace["current_windows"]], ["code"] * TINY.training_windows)
            self.assertEqual(len(set(r for _, r in trace["current_windows"])), TINY.training_windows)
            order = [i for kind, _, ids in trace["updates"] if kind == "text" for i in ids]
            self.assertEqual(sorted(order), sorted(list(range(TINY.training_windows)) * 3))
            kinds = [kind for kind, _, _ in trace["updates"]]
            self.assertEqual(kinds, ["text", "dream"] * (3 * TINY.arrivals) + ["block_dream"] * TINY.block_steps)

    def test_uniform_replay_resumes_with_the_same_old_passages_and_optimizer(self):
        family = ModelFamily.create("tiny", None)
        stream = fixture_stream(replace(TINY, windows=80), family.vocab)
        options = RunOptions("uniform_replay", 0, 3e-5, 8, 1, record_batches=True)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for night in (1, 2):
                day = stream.day(night, generator(0, night, "split"))
                ids = [[DOMAINS[s], r] for s, r in zip(day.train_sources.tolist(), day.source_rows.tolist())]
                write_json(root / f"night-{night:04d}.json", {"night": night, "current_windows": ids})

            def run(name, until, resume=False):
                path = root / name
                path.mkdir(exist_ok=True)
                learner = load_learner(family, Parallel(torch.device("cpu")), bfloat16=False, initialization_seed=0)
                archive = ReplayArchive.load(stream, 0, 2, root)
                trainer = Trainer(learner, stream, path, options, archive=archive)
                return trainer.run(until, resume_existing=resume)[-1]

            control = run("continuous", 2)
            first = run("resumed", 1)
            resumed = run("resumed", 2, resume=True)
            self.assertEqual((first["replay_batches"], resumed["replay_batches"]), (1, 38))
            self.assertEqual(control["eval"], resumed["eval"])
            trace = Path("batches/night-0002.json")
            self.assertEqual((root / "continuous" / trace).read_bytes(), (root / "resumed" / trace).read_bytes())
            write_json(root / "night-0001.json", {"night": 1, "current_windows": []})
            with self.assertRaisesRegex(ValueError, "differ from the reference"):
                ReplayArchive.load(stream, 0, 2, root)

    def test_colab_replay_uses_archived_split_and_calibrated_fraction(self):
        stream = fixture_stream(TINY, ModelFamily.create("tiny", None).vocab)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for night in (1, 2):
                rng = torch.Generator().manual_seed(1_000_003 + 7919 * night)
                day = stream.day(night, rng)
                ids = [[DOMAINS[s], r] for s, r in zip(day.train_sources.tolist(), day.source_rows.tolist())]
                write_json(root / f"night-{night:04d}.json", {"night": night, "current_windows": ids})
                original = DayRandomness.create(0, night, torch.device("cpu"), 0, colab=True, nightly=True)
                self.assertIs(original.split, original.text)
            archive = ReplayArchive.load(stream, 0, 2, root, colab=True, ppm=500_000)
            replay = [[e for e in day if e.kind == "replay"] for day in archive.days]
            self.assertEqual([len(day) for day in replay], [4, 12])
            self.assertTrue(all(max(e.windows) < e.stretch * TINY.batch_size for day in replay for e in day))
            with self.assertRaisesRegex(ValueError, "differ from the reference"):
                ReplayArchive.load(stream, 0, 2, root, ppm=500_000)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for the FP16 writer")
    def test_fp16_samples_are_scored_by_the_bf16_anchor(self):
        family = ModelFamily.create("tiny", None)
        learner = load_learner(family, Parallel(torch.device("cuda")), bfloat16=True, initialization_seed=0)
        previous_reduction = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
        generate_refs = []
        capture = KLReference.capture

        def generate(writer, *args, **kwargs):
            self.assertEqual(next(writer.network.parameters()).dtype, torch.float16)
            self.assertFalse(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)
            self.assertFalse(torch.backends.cuda.flash_sdp_enabled())
            generate_refs.append(weakref.ref(writer.network))
            return write_dreams(writer, *args, **kwargs)

        def score_with(method):
            def score(writer, *args, **kwargs):
                self.assertTrue(writer.bfloat16)
                self.assertTrue(all(ref() is None for ref in generate_refs))
                self.assertEqual(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction, previous_reduction)
                return method(writer, *args, **kwargs)
            return score

        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            options = RunOptions(DAWN, 0, 3e-5, 8, 0, validate_cache=True, fp16_dreams=True)
            trainer = Trainer(learner, fixture_stream(TINY, family.vocab), Path(folder), options)
            with (
                patch("dreaming_transformer.trainer.write_dreams", new=generate),
                patch("dreaming_transformer.trainer.score_pool", new=score_with(score_pool)),
                patch.object(KLReference, "capture", new=score_with(capture)),
            ):
                rows = trainer.run(1, resume_existing=False)
            self.assertEqual(len(generate_refs), 3)
            self.assertEqual(rows[-1]["day"]["pools"], [TINY.dreams])
            check = json.loads((Path(folder) / "cache_check.json").read_text())
            self.assertEqual(check["precision"], "fp16")
            self.assertLess(check["max_tv"], 0.01)

    def test_rolling_checkpoint_restores_the_passages_and_revisit_order(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            arm = "day_whole_ema_rolling"
            full = self.run_arm(root, "full", arm, 4, batches=True)
            self.run_arm(root, "resumed", arm, 2, cadence=2, batches=True)
            saved = Checkpoints(root / "resumed", Parallel(torch.device("cpu"))).latest()
            kept = json.loads((saved / "run.json").read_text())["recent_days"]
            self.assertEqual([d["night"] for d in kept], [2, 1])
            base = fixture_stream(TINY, ModelFamily.create("tiny", None).vocab).data
            from dreaming_transformer.data import DOMAINS
            for day in kept:
                self.assertEqual(len(day["tokens"]), TINY.training_windows)
                for tokens, source, row in zip(day["tokens"], day["sources"], day["rows"], strict=True):
                    self.assertEqual(tokens, base.train[DOMAINS[source]][row].tolist())
            resumed = self.run_arm(root, "resumed", arm, 4, cadence=2, resume=True, batches=True)
            prior = []
            for n in range(1, 5):
                for key in SCIENCE:
                    self.assertEqual(full[n][key], resumed[n][key], (n, key))
                path = Path("batches") / f"night-{n:04d}.json"
                self.assertEqual((root / "full" / path).read_bytes(), (root / "resumed" / path).read_bytes())
                trace = json.loads((root / "full" / path).read_text())
                self.assertEqual(trace["revisit_days"], prior)
                prior = [{"night": n, "windows": trace["current_windows"]}, *prior[:1]]

    def test_t6_resume_from_night_four(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            full = self.run_arm(root, "full", EMA, 8, cadence=4)
            self.run_arm(root, "resume", EMA, 5, cadence=4)
            resumed = self.run_arm(root, "resume", EMA, 8, cadence=4, resume=True)
            self.assertEqual([record["night"] for record in resumed], list(range(9)))
            for night in range(5, 9):
                for key in SCIENCE:
                    self.assertEqual(full[night][key], resumed[night][key], (night, key))

    def test_failed_checkpoint_publication_can_retry(self):
        with TemporaryDirectory() as folder, warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="torch.distributed is disabled")
            warnings.filterwarnings("ignore", message="TypedStorage is deprecated")
            root = Path(folder)
            family = ModelFamily.create("tiny", None)
            parallel = Parallel(torch.device("cpu"))
            model = load_learner(family, parallel, bfloat16=False, initialization_seed=0).network
            optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)
            saves = Checkpoints(root, parallel)
            saves.save(model, optimizer, None, {"records": [{"night": 1}]})
            first = saves.latest()

            def fail_pointer(path, value):
                if path.name == "latest.json":
                    raise OSError("simulated interruption")
                write_json(path, value)

            with patch("dreaming_transformer.checkpoints.write_json", fail_pointer):
                with self.assertRaisesRegex(OSError, "simulated interruption"):
                    saves.save(model, optimizer, None, {"records": [{"night": 2}]})
            self.assertEqual(saves.latest(), first)

            saves.save(model, optimizer, None, {"records": [{"night": 2}]})
            self.assertEqual(len(list(saves.root.glob("night-*"))), 1)
            self.assertEqual(saves.restore(model, optimizer, None)["records"], [{"night": 2}])

    def test_bfloat16_snapshot_reloads_without_mutating_learner(self):
        with TemporaryDirectory() as folder:
            root = Path(folder) / "snapshots"
            family = ModelFamily.create("tiny", None)
            parallel = Parallel(torch.device("cpu"))
            learner = load_learner(family, parallel, bfloat16=False, initialization_seed=2)
            original = {name: value.detach().clone() for name, value in learner.network.state_dict().items()}
            snapshot(learner, root, 0)
            name = json.loads((root / "index.json").read_text())["0"]
            restored = AutoModelForCausalLM.from_pretrained(root / name, dtype=torch.bfloat16).state_dict()
            for key, value in original.items():
                torch.testing.assert_close(learner.network.state_dict()[key], value, rtol=0, atol=0)
                expected = value.bfloat16() if value.is_floating_point() else value
                torch.testing.assert_close(restored[key], expected, rtol=0, atol=0)

    def test_text_loss_guard_separates_domain_changes_from_spikes(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            family = ModelFamily.create("tiny", None)
            parallel = Parallel(torch.device("cpu"))
            learner = load_learner(family, parallel, bfloat16=False, initialization_seed=0)
            original = fixture_stream(TINY, family.vocab)
            stream = Stream(TINY, original.data, (original.days[0], original.days[1], original.days[1]))
            options = RunOptions("finetune_nodream", 0, 3e-5, 8, 0)
            trainer = Trainer(learner, stream, root, options)

            def run_controlled_day(night, *unused):
                loss = (1.0, 4.0, 13.0)[night - 1]
                trainer._check_loss(loss, "text", night)
                total, count = trainer.loss_history["text"]
                trainer.loss_history["text"] = [total + loss, count + 1]
                return {
                    "night": night, "domain": stream.days[night - 1].domain,
                    "eval": {"web": {"ce": loss}}, "seconds_total": 0.0,
                }

            with patch.object(trainer, "run_day", run_controlled_day), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(FloatingPointError, "Night 3 text loss"):
                    trainer.run(3, resume_existing=False)
            published = json.loads((root / "records.json").read_text())
            self.assertEqual([row["night"] for row in published], [0, 1, 2])

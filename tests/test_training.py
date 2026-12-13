from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
from random import Random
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
from dreaming_transformer.facts import FactBank, score_choices
from dreaming_transformer.models import ModelFamily, load_learner
from dreaming_transformer.parallel import Parallel
from dreaming_transformer.randomness import DayRandomness, generator
from dreaming_transformer.reservoir import WindowReservoir
from dreaming_transformer.schedule import Event, TINY
from dreaming_transformer.snapshots import snapshot
from dreaming_transformer.trainer import DayRecord, RunOptions, Trainer
from dreaming_transformer.uniform_replay import ReplayArchive


SCIENCE = ("eval", "drift", "kl_bed", "sameday", "midday", "dream_hashes", "held_hash", "losses", "grad_norm_mean")
DAWN = "day_whole_morning_evening_dawn"
EMA = "day_whole_ema_2day"


class TrainingTests(unittest.TestCase):
    def test_resume_before_first_published_checkpoint(self):
        from dreaming_transformer.__main__ import _parser, _run

        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)

            def run(label, extra):
                args = _parser().parse_args(
                    [
                        "run",
                        "--arm",
                        "once_nodream",
                        "--device",
                        "cpu",
                        "--days",
                        "2",
                        "--checkpoint-every",
                        "2",
                        "--record-batches",
                        "--output",
                        str(root / label),
                        *extra,
                    ]
                )
                _run(args)

            run("reference", [])
            run("interrupted", ["--until-night", "1"])
            self.assertFalse((root / "interrupted/checkpoints/latest.json").exists())
            run("interrupted", ["--resume"])
            for label in ("reference", "interrupted"):
                self.assertTrue((root / label / "checkpoints/latest.json").is_file())
            observed, expected = (
                json.loads((root / label / "records.json").read_text())
                for label in ("interrupted", "reference")
            )
            self.assertEqual(observed[-1]["eval"], expected[-1]["eval"])
            for n in (1, 2):
                trace = Path("batches") / f"night-{n:04d}.json"
                self.assertEqual(
                    (root / "interrupted" / trace).read_bytes(), (root / "reference" / trace).read_bytes()
                )

    def test_fact_likelihood_and_resume(self):
        family = ModelFamily.create("tiny", None)
        parallel = Parallel(torch.device("cpu"))

        def learner():
            return load_learner(family, parallel, bfloat16=False, initialization_seed=0)

        examples = [[([2, 3, 4, 5 + i], 2) for i in range(4)], [([1, 4, 6 + i], 2) for i in range(4)]]
        model = learner()
        values = score_choices(model, examples)
        for i, options in enumerate(examples):
            for j, (tokens, cut) in enumerate(options):
                ids = torch.tensor(tokens)
                reference = model.network(ids[None, :-1]).logits[0, cut - 1 :].log_softmax(-1)
                expected = reference.gather(-1, ids[cut:, None]).sum()
                self.assertAlmostEqual(values[i, j].item(), expected.item(), places=5)
        bank = FactBank.__new__(FactBank)
        bank.questions = [{"id": "a", "gold": 0}, {"id": "b", "gold": 3}]
        bank.encoded, bank.by_night, bank.period = examples, {1: [0], 2: [1]}, "test"
        stream = fixture_stream(TINY, family.vocab)
        stream.facts = bank
        opts = RunOptions("finetune_nodream", 0, 3e-5, 8, 1, colab=True, record_batches=True)
        with TemporaryDirectory() as tmp:
            uninterrupted, resumed = (Path(tmp) / p for p in ("uninterrupted", "resumed"))
            for p in (uninterrupted, resumed):
                p.mkdir()
            Trainer(learner(), stream, uninterrupted, opts).run(2, resume_existing=False)
            Trainer(learner(), stream, resumed, opts).run(1, resume_existing=False)
            Trainer(learner(), stream, resumed, opts).run(2, resume_existing=True)
            for path in (
                "facts/base-0000.jsonl.gz",
                "facts/pre-0002.jsonl.gz",
                "facts/night-0002.jsonl.gz",
                "batches/night-0002.json",
            ):
                self.assertEqual((uninterrupted / path).read_bytes(), (resumed / path).read_bytes())

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def run_arm(self, root, name, arm, days, *, live=False, cadence=0, resume=False, batches=False, colab=False,
                ppm=None):
        path = root / name
        path.mkdir(exist_ok=True)
        family = ModelFamily.create("tiny", None)
        module = load_learner(family, Parallel(torch.device("cpu")), bfloat16=False, initialization_seed=0)
        options = RunOptions(arm, 0, 3e-5, 8, cadence, colab=colab, live_fixed_targets=live,
                             record_batches=batches, standard_replay_ppm=ppm)
        trainer = Trainer(module, fixture_stream(TINY, family.vocab), path, options)
        with warnings.catch_warnings(), redirect_stdout(io.StringIO()):
            warnings.filterwarnings("ignore", message="torch.distributed is disabled")
            warnings.filterwarnings("ignore", message="TypedStorage is deprecated")
            return trainer.run(days, resume_existing=resume)

    def test_mixed_history_resumes_and_every_batch_contains_fresh_rows(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            options = dict(cadence=1, batches=True, ppm=500_000, colab=True)
            full = self.run_arm(root, "full", "standard_replay", 3, **options)
            self.run_arm(root, "resume", "standard_replay", 2, **options)
            resumed = self.run_arm(root, "resume", "standard_replay", 3, resume=True, **options)
            self.assertEqual(full[3]["eval"], resumed[3]["eval"])
            self.assertEqual(full[3]["standard_replay"], resumed[3]["standard_replay"])
            for night in (1, 2, 3):
                path = f"batches/night-{night:04d}.json"
                self.assertEqual((root/"full"/path).read_bytes(), (root/"resume"/path).read_bytes())
                trace = json.loads((root/"full"/path).read_text())
                for kind, fresh, old, physical in trace["updates"]:
                    self.assertEqual(kind, "mixed")
                    self.assertEqual(fresh, list(range(fresh[0], fresh[0] + TINY.batch_size)))
                    self.assertEqual(len(set(old)), (fresh[0] + 1) // 2)
                    self.assertTrue(all(0 <= j < fresh[0] for j in old))
                    self.assertTrue(all(a >= 1 and (b >= 1 or not fresh[0]) for a, b in physical))
                    self.assertEqual(sum(b for _, b in physical), len(old))

    def test_mixed_gradient_matches_one_joint_loss_at_large_history_ratio(self):
        with TemporaryDirectory() as tmp:
            family = ModelFamily.create("tiny", None)
            stream = fixture_stream(TINY, family.vocab)
            options = RunOptions("standard_replay", 0, 3e-5, 8, 0, standard_replay_ppm=500000)
            def trainer():
                learner = load_learner(family, Parallel(torch.device("cpu")), bfloat16=False,
                                       initialization_seed=0)
                return Trainer(learner, stream, Path(tmp), options)
            mixed, joint = trainer(), trainer()
            tokens = torch.randint(family.vocab, (19, 9), generator=torch.Generator().manual_seed(1))
            event = Event("text", windows=(17, 18), history=tuple(range(17)))
            record = DayRecord()
            actual = mixed._mixed_update(tokens, event, record, 1)
            expected = joint._optimize_batch(tokens, None, "text", 1)
            torch.testing.assert_close(torch.tensor(actual), torch.tensor(expected), atol=1e-6, rtol=1e-5)
            self.assertGreater(record.fresh_computations, 2)
            for a, b in zip(mixed.params, joint.params, strict=True):
                torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-5)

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

    def test_exp3_pairs_match_real_orders_and_recover(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for arm, reference in (("replay_stored", "finetune_free"),
                                   ("once_nodream", "day_whole_morning_evening_once")):
                self.run_arm(root, reference, reference, 2, colab=True, batches=True)
                rows = self.run_arm(root, arm, arm, 2, colab=True, batches=True, cadence=1)
                self.run_arm(root, arm+"-resume", arm, 1, colab=True, batches=True, cadence=1)
                resumed = self.run_arm(root, arm+"-resume", arm, 2, colab=True, batches=True, cadence=1, resume=True)
                self.assertEqual(rows[-1]["eval"], resumed[-1]["eval"])
                for night in (1, 2):
                    trace = Path("batches") / f"night-{night:04d}.json"
                    self.assertEqual((root/arm/trace).read_bytes(), (root/(arm+"-resume")/trace).read_bytes())
                    observed, expected = (json.loads((root/name/trace).read_text()) for name in (arm, reference))
                    self.assertEqual(observed["current_windows"], expected["current_windows"])
                    self.assertEqual([u for u in observed["updates"] if u[0]=="text"],
                                     [u for u in expected["updates"] if u[0]=="text"])
                    if arm == "replay_stored":
                        old = observed["reservoir_windows"]
                        self.assertEqual(len(old), (night-1)*TINY.training_windows)
                        self.assertTrue(set(map(tuple,old)).isdisjoint(map(tuple,observed["current_windows"])))
                        self.assertEqual(rows[night]["replay_batches"], 0 if night==1 else 3*TINY.arrivals+TINY.block_steps)
                        for kind, _, ids in observed["updates"]:
                            if kind in ("replay","block_replay"):
                                self.assertEqual(len(set(ids)),TINY.batch_size)
                                self.assertTrue(all(0 <= i < len(old) for i in ids))

    def test_reservoir_replacement_matches_algorithm_r(self):
        stream = fixture_stream(TINY, 64)
        store = WindowReservoir.empty(TINY.text_length+1, capacity=5)
        oracle = []
        seen = 0
        for night in (1, 2, 3):
            day = stream.day(night, generator(0, night, "split"))
            store = store.admit(day, Random(night))
            rng = Random(night)
            for tokens in day.train.tolist():
                seen += 1
                if len(oracle) < 5:
                    oracle.append(tokens)
                else:
                    slot = rng.randrange(seen)
                    if slot < 5:
                        oracle[slot] = tokens
            self.assertEqual(store.tokens.tolist(), oracle)
            self.assertEqual(store.seen, seen)
            store = WindowReservoir.restore(store.checkpoint(), TINY.text_length+1)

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

    def test_reservoir_alert_checks_the_current_population_before_updating(self):
        with TemporaryDirectory() as folder:
            family = ModelFamily.create("tiny", None)
            learner = load_learner(
                family, Parallel(torch.device("cpu")), bfloat16=False, initialization_seed=0
            )
            stream = fixture_stream(TINY, family.vocab)
            trainer = Trainer(learner, stream, Path(folder), RunOptions("replay_stored", 0, 3e-5, 8, 1))
            day = stream.day(1, torch.Generator().manual_seed(0))
            trainer.reservoir = trainer.reservoir.admit(day, Random(0))
            trainer.loss_history["replay"] = [0.2, 1]
            with patch("dreaming_transformer.trainer.cross_entropy", return_value=0.8) as evaluate:
                trainer._check_loss(1.25, "replay", 2)
                evaluate.assert_called_once_with(learner, trainer.reservoir.tokens, TINY.batch_size)
                with self.assertRaises(FloatingPointError):
                    trainer._check_loss(3.0, "replay", 2)
                with self.assertRaises(FloatingPointError):
                    trainer._check_loss(float("nan"), "replay", 2)
            audits = [
                json.loads(s) for s in (Path(folder) / "stability-checks.jsonl").read_text().splitlines()
            ]
            self.assertEqual([r["confirmed_stable"] for r in audits], [True, False])

    def test_recorded_finite_spike_preserves_the_optimizer_update(self):
        with TemporaryDirectory() as folder:
            family = ModelFamily.create("tiny", None)
            parallel = Parallel(torch.device("cpu"))
            stream = fixture_stream(TINY, family.vocab)
            batch = stream.day(1, torch.Generator().manual_seed(0)).train[:8].long()
            models = []
            for force_spike in (False, True):
                learner = load_learner(family, parallel, bfloat16=False, initialization_seed=0)
                trainer = Trainer(learner, stream, Path(folder), RunOptions(
                    "replay_stored", 0, 3e-5, 8, 1, record_finite_spikes=force_spike
                ))
                if force_spike:
                    trainer.loss_history["replay"] = [0.01, 1]
                trainer._optimize_batch(batch, None, "replay", 1)
                models.append(learner.network.state_dict())
            for key in models[0]:
                torch.testing.assert_close(models[0][key], models[1][key], rtol=0, atol=0)
            event = json.loads((Path(folder) / "finite-loss-spikes.jsonl").read_text())
            self.assertGreater(event["batch_loss"], 3 * event["prior_mean"])
            for value in (float("nan"), float("inf")):
                with self.assertRaises(FloatingPointError):
                    trainer._check_loss(value, "replay", 1)

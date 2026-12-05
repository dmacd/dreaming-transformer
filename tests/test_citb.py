"""Regression checks for a matched, causal CITB cost comparison (CPU only)."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from economics.citb.analysis import classification, estimate, frontiers, transfer, weights
from economics.citb import continuation
from economics.citb.data import grouped, key, prompt_tokens
from economics.citb.files import digest, save
from economics.citb.exposure import allocate
from economics.citb.momentum_analysis import paired, verify_reset


class CITBProtocol(unittest.TestCase):
    def test_long_stream_uses_original_adam_when_the_reset_gain_is_unresolved(self):
        with TemporaryDirectory() as temp, patch.object(continuation, "ROOT", Path(temp)):
            spec = continuation.protocol()
            save(Path(temp) / "continuation-registration.json", spec)
            for lower, setting in ((-0.3, "original"), (0, "original"), (0.1, "reset")):
                selection = dict(registration=digest(spec), primary={"delta": {"low": lower}}, selected=setting)
                save(Path(temp) / "optimizer-selection.json", selection)
                self.assertEqual(continuation.selected_setting(), setting)
            selection["selected"] = "original"
            save(Path(temp) / "optimizer-selection.json", selection)
            with self.assertRaises(ValueError):
                continuation.selected_setting()

    def test_reset_is_charged_once_immediately_before_the_final_dream_steps(self):
        def record(final, components):
            return {"trace": {"final": final}, "events": [{"component": name} for name in components]}

        phases = ["current_training", "interleaved_dreams", "reset_adam_first_moment", "final_consolidation"]
        self.assertEqual(verify_reset(record(6, phases), True), 1)
        self.assertEqual(verify_reset(record(0, phases[:2]), True), 0)
        with self.assertRaises(ValueError):
            verify_reset(record(6, phases), False)
        with self.assertRaises(ValueError):
            verify_reset(record(6, [phases[2], phases[0], phases[3]]), True)

    def test_optimizer_comparison_pairs_the_same_prompt_draws_across_orders(self):
        baseline = np.array([51.0, 25.0, 75.0, 40.0, 60.0])
        first = np.array([baseline, baseline + 7.0])
        second = np.array([baseline + 8.0, baseline + 5.0])
        difference = paired(np.mean([first, second], axis=0))["delta"]
        self.assertEqual([difference[k] for k in ("low", "value", "high")], [2.0, 2.0, 2.0])

    def test_extra_training_uses_shared_ids_only_once_and_preserves_scarce_tasks(self):
        candidates = {"scarce": {"shared"}, "other": {"shared", "a", "b", "c"}, "full": {"unused"}}
        current = {"scarce": 1, "other": 1, "full": 3}
        selected = allocate(candidates, current, cap=3, seed=42)
        self.assertEqual(selected["scarce"], ["shared"])
        self.assertEqual(selected["full"], [])
        self.assertEqual(len(selected["other"]), 2)
        self.assertTrue(set(selected["other"]).issubset({"a", "b", "c"}))
        self.assertEqual(selected, allocate(dict(reversed(list(candidates.items()))), current, 3, 42))

    def test_duplicate_inputs_share_all_references(self):
        rows = grouped(
            [
                {"id": "a", "input": "Hello   world", "output": ["one"]},
                {"id": "b", "input": "Hello world", "output": ["two", "one"]},
            ]
        )
        self.assertEqual(len(rows), 1)
        only = rows[key("Hello world")]
        self.assertEqual(only["source_ids"], ["a", "b"])
        self.assertEqual(only["refs"], ["one", "two"])

    def test_long_question_gets_priority_over_demonstrations_and_definition(self):
        def encode(text):
            return list(text.encode())

        query = "a" * 999 + "LAST"
        demo = [{"input": "DEMO", "output": "abc"}]
        result, (lost, definition_lost, n) = prompt_tokens(encode, "definition", demo, query)
        self.assertEqual(len(result), 896)
        self.assertGreater(lost, 0)
        self.assertGreater(definition_lost, 0)
        self.assertEqual(n, 0)
        self.assertIn(b"LAST", bytes(result))
        self.assertTrue(bytes(result).endswith(b"\nOutput:"))
        short, counts = prompt_tokens(encode, "definition", demo, "?")
        self.assertEqual(counts, (0, 0, 1))
        self.assertIn(b"DEMO", bytes(short))

    def test_transfer_uses_the_immediately_previous_model_and_task_diagonal(self):
        # After learning A and B, A drops four points. B starts six points above its base.
        levels = np.asarray([[10, 20], [20, 26], [16, 30]], dtype=float)
        matrix = np.repeat(levels[:, :, None], 12, axis=2)
        refs = np.repeat(np.asarray([30, 40])[:, None], 12, axis=1)
        answer = transfer(matrix, refs, 2)
        expected = {
            "AR": 23,
            "BWT": -4,
            "FWT": 26,
            "forward_gain": 6,
            "lesson_gain": 7,
            "attained_gain": 10,
            "reference_gain": 20,
            "acquisition_fraction": 0.5,
        }
        for name, value in expected.items():
            np.testing.assert_allclose(answer[name], value)

    def test_unresolved_reference_is_never_treated_as_zero_cost_success(self):
        matrix = np.zeros((2, 1, 10))
        metrics = transfer(matrix, np.zeros((1, 10)), 1)
        self.assertNotIn("acquisition_fraction", metrics)
        self.assertEqual(classification([{}], 0.5, 10), "unresolved")

    def test_feasibility_requires_one_intact_policy(self):
        def point(gain, drop, seconds):
            return {
                "acquisition_fraction": {"value": gain},
                "BWT": {"value": -drop},
                "cumulative_update_seconds": seconds,
            }

        series = {
            "first": [point(0.9, 0, 1), point(0.2, 0, 2)],
            "second": [point(0.2, 0, 1), point(0.9, 0, 3)],
        }
        row = next(x for x in frontiers(series, [2]) if x["acquisition"] == 0.75 and x["loss"] == 5)
        self.assertEqual(row["status"], "unreached")
        self.assertIsNone(row["seconds"])

    def test_paired_resampling_preserves_identical_predictions(self):
        w = weights("task", "dev", ["q1", "q2", "q3"])
        np.testing.assert_allclose(w.sum(axis=1), 1.0)
        diff = w @ (np.asarray([0, 20, 100]) - np.asarray([0, 20, 100]))
        self.assertEqual(estimate(diff)["high"], 0.0)


if __name__ == "__main__":
    unittest.main()

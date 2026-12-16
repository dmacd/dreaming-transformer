"""Regression tests for scarce dates and the separation of exposure and test windows."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/exp345"))
from balance import POLICY, SOURCES, allocate, validate_balance
from dated_questions import scope_issue


class StudyDispatch(unittest.TestCase):
    def test_invocation_only_submits_one_scale(self):
        import os
        from unittest.mock import patch
        import balanced_campaign as runner

        root = Path("/tmp/balanced/study")
        for args, expected in (([], "355m"), (["--scale", "355m"], "355m"), (["--scale", "7b"], "7b")):
            with self.subTest(args=args), patch.object(runner, "STUDY", root), \
                    patch.dict(os.environ, DREAMING_STUDY_ROOT=str(root)), \
                    patch.object(sys, "argv", ["balanced_campaign.py", *args]), \
                    patch.object(runner, "campaign") as dispatch:
                runner.main()
                dispatch.assert_called_once_with(expected)


class BalancedSampling(unittest.TestCase):
    def test_sensitivity_uses_fifteen_unweighted_non_rust_items(self):
        from fact_results import category_means
        items = [(name, [gain, 1]) for name, gain in zip(SOURCES, (1, 2, 3, 50)) for _ in range(5)]
        result = category_means(items, SOURCES)
        self.assertEqual(result["code"][0], 5)
        count, outcome = result["all_except_code"]
        self.assertEqual((count, *outcome), (15, 2, 1))
        with self.assertRaises(ValueError):
            category_means(items[:-1] + [items[0]], SOURCES)

    def test_unlimited_code_stays_at_a_quarter(self):
        result = allocate(dict(news=152, science=152, reference=152, code=25000))
        self.assertEqual(result, dict.fromkeys(SOURCES, 152))

    def test_bounded_water_filling(self):
        counts = allocate(dict(news=120, science=400, reference=400, code=5000))
        self.assertEqual(counts, dict(news=120, science=168, reference=168, code=152))
        self.assertEqual(sum(counts.values()), 608)
        with self.assertRaises(ValueError):
            allocate(dict(news=0, science=12, reference=9000, code=25000))
        with self.assertRaises(ValueError):
            allocate(dict(news=119, science=300, reference=300, code=400))

    def test_reject_rust_backfill_and_missing_month_even_with_correct_totals(self):
        day = "2024-02-29"
        valid = {"sources": list(SOURCES), "source_balance": POLICY, "dates": [day],
                 "volume": {day: {s: {"train": 152, "holdout": 8} for s in SOURCES}},
                 "monthly": {f"month/2024-02/{s}": 32 for s in SOURCES}}
        validate_balance(valid)
        for split in ("train", "holdout"):
            bad = deepcopy(valid)
            bad["volume"][day]["code"][split] += 1
            bad["volume"][day]["science"][split] -= 1
            with self.assertRaises(ValueError):
                validate_balance(bad)
        del valid["monthly"]["month/2024-02/science"]
        with self.assertRaises(ValueError):
            validate_balance(valid)

    def test_no_line_number_or_generic_study(self):
        for text in ("What value does line 12 assign to a?", "What was the purpose of the study?"):
            self.assertTrue(scope_issue({"question": text}))
        self.assertIsNone(scope_issue({"question": "Which city hosted the 2024 Aspen conference?"}))


class MatchedCost(unittest.TestCase):
    def test_single_card_budget_includes_repeated_fresh_rows_and_real_non_text_time(self):
        import json
        from tempfile import TemporaryDirectory
        from matched_budget import physical_rows, projected_rows
        from olmo7_long import calibrate_budget, mixed_counts, write

        with TemporaryDirectory() as temp:
            root = Path(temp)
            selected, target = 2000, 3250
            write(root / "results/standard-replay/selection.json", {"fraction_ppm": selected})
            budget = root / "results/matched-budget.json"
            replay = []
            for day in range(180):
                old = [(h * selected + 999999) // 1000000 for h in range(day * 608, (day + 1) * 608, 16)]
                rows = sum(map(physical_rows, old))
                replay.append({"standard_replay": {"physical_batches": sum(map(mixed_counts, old)),
                                                   "fresh_computations": rows - sum(old),
                                                   "history_computations": sum(old)},
                               "day": {"t_text": 1.5 + rows / 100}})
            for seed in (0, 1):
                for group, arm in (("dated", "finetune_free"), ("standard-dated", "standard_replay")):
                    path = root / f"runs/{group}/seed-{seed}/{arm}"
                    timers = dict.fromkeys(("t_text", "t_dreams", "t_gen", "t_targets", "t_writer"), 2.0)
                    write(path / "records.json", [{}] + (replay if group == "standard-dated"
                                                         else [{"day": timers}] * 180))
                    ppm = selected if group == "standard-dated" else target
                    seconds = 1.5 * 180 + projected_rows(ppm)[0] / 100 + 65
                    (path / "attempts.jsonl").write_text(json.dumps({"seconds": seconds}) + "\n")
                    write(path / "complete.json", {})
            result = calibrate_budget(root, budget, 1, "gpt2", "revision", 3e-5)
            self.assertEqual(result, target)
            info = json.loads(budget.read_text())
            self.assertEqual(info["gpu_count_per_fit"], 1)
            self.assertEqual(info["replay"]["physical_window_presentations"], projected_rows(target)[0])
            self.assertAlmostEqual(info["replay"]["other_wall_seconds_per_fit"][0], 65)
            self.assertEqual(info["iid"]["lr"], 3e-5)

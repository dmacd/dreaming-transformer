"""The sharded matched control increases the historical fraction using timing data alone."""

from importlib import import_module
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts/exp345"), str(ROOT / "src")]
study = import_module("olmo7_long")
mixed_batches = import_module("dreaming_transformer.standard_replay").mixed_batches


class SameCompute(unittest.TestCase):
    def test_only_an_increased_fraction_qualifies_for_the_second_replay_condition(self):
        ppm, reason = study.higher_fraction(2000, 4.0, lambda p: p / 400)
        self.assertIsNone(ppm)
        self.assertIn("already reaches", reason)
        self.assertEqual(study.higher_fraction(2000, 6.0, lambda p: p / 400)[0], 2400)

    def test_native_counts_and_two_seed_calibration(self):
        for n in range(513):
            self.assertEqual(
                study.mixed_counts(n),
                sum(1 for _ in mixed_batches(tuple(range(16)), range(n))),
            )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            budget = root / "results/budget.json"
            with patch.multiple(study, ROOT=root, BUDGET=budget):
                selected = 2000
                target_ppm = 3827
                study.write(
                    root / "results/standard-replay/selection.json",
                    {"fraction_ppm": selected},
                )
                nightly = []
                for night in range(180):
                    n = sum(
                        study.mixed_counts((16 * i * selected + 999999) // 1000000)
                        for i in range(38 * night, 38 * (night + 1))
                    )
                    nightly.append(
                        {
                            "standard_replay": {"physical_batches": n},
                            "day": {"t_text": 2 + n / 10},
                        }
                    )
                target_seconds = 180 * 2 + study.replay_work(target_ppm)[0] / 10 + 25
                for seed in (0, 1):
                    for group, arm in (
                        ("dated", study.DREAM),
                        ("standard-dated", "standard_replay"),
                    ):
                        dest = root / f"runs/{group}/seed-{seed}/{arm}"
                        dream = group == "dated"
                        day = {
                            k: 10
                            for k in (
                                "t_text",
                                "t_dreams",
                                "t_gen",
                                "t_targets",
                                "t_writer",
                            )
                        }
                        study.write(
                            dest / "records.json",
                            [{}] + ([{"day": day}] * 180 if dream else nightly),
                        )
                        study.write(dest / "complete.json", {})
                        seconds = (
                            target_seconds
                            if dream
                            else sum(v["day"]["t_text"] for v in nightly) + 25
                        )
                        (dest / "attempts.jsonl").write_text(
                            json.dumps(
                                {"seconds": seconds, "gpu_hours": 8 * seconds / 3600}
                            )
                            + "\n"
                        )
                self.assertEqual(study.lock_budget(), target_ppm)
                self.assertEqual(study.lock_budget(), target_ppm)
                result = study.read(budget)
                self.assertAlmostEqual(
                    result["replay"]["predicted_gpu_hours"],
                    8 * target_seconds / 3600,
                    places=10,
                )

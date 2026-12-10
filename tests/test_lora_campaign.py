import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Barrier, Lock
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_lora_355m as campaign


class ParallelCampaignTest(unittest.TestCase):
    def test_exclusive_cards_both_edge_trials_and_locked_official_rates(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for audit in ("input-audit.json", "teacher-audit.json"):
                (root / audit).write_text("{}")
            optimal = dict(zip(campaign.ARMS, (1e-5, 0.003)))
            gate, pair = Barrier(4, timeout=5), Barrier(2, timeout=5)
            mutex, active, evaluated = Lock(), set(), []
            original_read = campaign.read
            baseline = {s: {"ce": 1.0} for s in campaign.DOMAINS}

            def read(path):
                return [{"eval": baseline}] if path == Path("/dream/records.json") else original_read(path)

            def fit(folder, arm, rate, *, official, device):
                with mutex:
                    self.assertNotIn(device, active)
                    active.add(device)
                    evaluated.append((arm, rate, official))
                self.assertEqual(official, (root / "rates.json").exists())
                (gate if rate in campaign.RATES and not official else pair).wait()
                with mutex:
                    active.remove(device)
                loss = abs(rate - optimal[arm])
                return [{"eval": baseline}, {"eval": {s: {"ce": loss} for s in campaign.DOMAINS}}]

            with (patch.dict(os.environ, CUDA_VISIBLE_DEVICES="A,B,C,D"), patch.object(campaign, "STUDY", root),
                  patch.object(campaign, "recovery_check"), patch.object(campaign, "fit", fit),
                  patch.object(campaign, "read", read)):
                campaign.run()
            self.assertEqual(len(evaluated), 12)
            for arm, expected_rate in optimal.items():
                self.assertEqual(read(root / "rates.json")[arm]["rate"], expected_rate)
                self.assertEqual([lr for name, lr, official in evaluated if name == arm and official], [expected_rate])
            self.assertEqual(read(root / "complete.json")["official_nights"], 38)

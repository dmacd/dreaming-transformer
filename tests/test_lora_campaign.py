import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Lock
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_lora_355m as campaign


class ParallelCampaignTest(unittest.TestCase):
    def test_eight_exclusive_cards_and_official_dreams_before_text_rate_is_locked(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "input-audit.json").write_text("{}")
            campaign.write_json(root / "teacher-audit.json", {"trainable_parameters": 393_216 * campaign.RANK})
            optimal = dict(zip(campaign.ARMS, (1e-5, 0.003)))
            gate, dreams_started = Barrier(8, timeout=5), Event()
            mutex, active, evaluated = Lock(), set(), []
            original_read = campaign.read
            baseline = {s: {"ce": 1.0} for s in campaign.DOMAINS}

            def read(path):
                return [{"eval": baseline}] if path == Path("/dream/records.json") else original_read(path)

            def fit(folder, arm, rate, *, official, device, until, attempts):
                folder.mkdir(parents=True, exist_ok=True)
                with mutex:
                    self.assertNotIn(device, active)
                    active.add(device)
                    evaluated.append((arm, rate, official))
                self.assertEqual(official, (root / "development" / arm / "selection.json").exists())
                if rate in campaign.RATES and not official:
                    gate.wait()
                elif arm == campaign.ARMS[0] and official:
                    self.assertFalse((root / "rates.json").exists())
                    dreams_started.set()
                elif arm == campaign.ARMS[1] and not official:
                    self.assertTrue(dreams_started.wait(timeout=5))
                with mutex:
                    active.remove(device)
                loss = abs(rate - optimal[arm])
                return [{"eval": baseline}, {"eval": {s: {"ce": loss} for s in campaign.DOMAINS}}]

            with (patch.dict(os.environ, CUDA_VISIBLE_DEVICES="A,B,C,D,E,F,G,H"), patch.object(campaign, "STUDY", root),
                  patch.object(campaign, "recovery_check"), patch.object(campaign, "run_worker", fit),
                  patch.object(campaign, "read", read)):
                campaign.run()
            self.assertEqual(len(evaluated), 12)
            for arm, expected_rate in optimal.items():
                self.assertEqual(read(root / "rates.json")[arm]["rate"], expected_rate)
                self.assertEqual([lr for name, lr, official in evaluated if name == arm and official], [expected_rate])
            self.assertEqual(read(root / "complete.json")["official_nights"], 38)

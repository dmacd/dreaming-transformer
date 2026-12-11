from pathlib import Path
import sys
import time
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
            study = campaign.Study(32, root)
            optimal = dict(zip(study.arms, (1e-5, 0.003)))
            gate, dreams_started = Barrier(8, timeout=5), Event()
            mutex, active, evaluated = Lock(), set(), []
            original_read = campaign.read
            baseline = {s: {"ce": 1.0} for s in campaign.DOMAINS}

            def read(path):
                return [{"eval": baseline}] if path == Path("/dream/records.json") else original_read(path)

            def fit(study, folder, arm, rate, *, official, device, until, attempts):
                folder.mkdir(parents=True, exist_ok=True)
                with mutex:
                    self.assertNotIn(device, active)
                    active.add(device)
                    evaluated.append((arm, rate, official))
                self.assertEqual(official, (root / "development" / arm / "selection.json").exists())
                if rate in campaign.RATES and not official:
                    gate.wait()
                elif arm == study.arms[0] and official:
                    self.assertFalse((root / "rates.json").exists())
                    dreams_started.set()
                elif arm == study.arms[1] and not official:
                    self.assertTrue(dreams_started.wait(timeout=5))
                with mutex:
                    active.remove(device)
                loss = abs(rate - optimal[arm])
                return [{"eval": baseline}, {"eval": {s: {"ce": loss} for s in campaign.DOMAINS}}]

            with (patch.object(campaign, "verify"),
                  patch.object(campaign, "recovery_check"), patch.object(campaign, "run_worker", fit),
                  patch.object(campaign, "read", read)):
                campaign.run([study], list("ABCDEFGH"))
            self.assertEqual(len(evaluated), 12)
            for arm, expected_rate in optimal.items():
                self.assertEqual(read(root / "rates.json")[arm]["rate"], expected_rate)
                self.assertEqual([lr for name, lr, official in evaluated if name == arm and official], [expected_rate])
            self.assertEqual(read(root / "complete.json")["official_nights"], 38)

    def test_two_ranks_share_all_cards_without_double_booking(self):
        with TemporaryDirectory() as directory:
            studies = [campaign.Study(r, Path(directory) / str(r)) for r in (32, 64)]
            for study in studies:
                study.root.mkdir()
            mutex, active, high_water = Lock(), set(), []
            scores = {s: {"ce": 1.0} for s in campaign.DOMAINS}
            original_read = campaign.read

            def read(path):
                return [{"eval": scores}] if path == Path("/dream/records.json") else original_read(path)

            def fit(study, folder, arm, rate, *, official, device, until, attempts):
                self.assertIn(arm, study.arms)
                with mutex:
                    self.assertNotIn(device, active)
                    active.add(device)
                    high_water.append(len(active))
                time.sleep(0.04)
                with mutex:
                    active.remove(device)
                result = {s: {"ce": abs(rate - 0.0001)} for s in scores}
                return [{"eval": scores}, {"eval": result}]

            with (patch.object(campaign, "verify"), patch.object(campaign, "recovery_check"),
                  patch.object(campaign, "run_worker", fit), patch.object(campaign, "read", read)):
                campaign.run(studies, list("ABCDEFGH"))
            self.assertEqual(max(high_water), 8)
            for study in studies:
                self.assertEqual(set(read(study.root / "complete.json")["rates"]), set(study.arms))

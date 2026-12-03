import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from experiment1_transfer import subject_phases, transfer


class TransferTests(unittest.TestCase):
    def test_forward_measurement_freezes_at_first_exposure_and_gaps_stop_at_return(self):
        sources = (("code",), ("code", "german"), ("german",), ("german",), ("code",))
        calendar = [{"day": day, "sources": dict.fromkeys(domains, 1)} for day, domains in enumerate(sources, 1)]
        rows = [{"night": n, "eval": {"code": {"ce": code}, "german": {"ce": german}}}
                for n, (code, german) in enumerate(((2., 3.), (1.8, 2.9), (1.7, 2.7),
                                                     (1.9, 2.6), (2., 2.5), (1.6, 2.4)))]
        self.assertEqual(subject_phases(calendar)["code"], [(1, 2), (5, 5)])
        partial = transfer(rows[:4], calendar)
        self.assertAlmostEqual(partial["german"]["forward"]["gain"], .1)
        self.assertEqual(partial["code"]["gaps"][0]["through_night"], 3)
        self.assertFalse(partial["code"]["gaps"][0]["complete"])
        final = transfer(rows, calendar)
        gap = final["code"]["gaps"][0]
        self.assertEqual((gap["last_taught_night"], gap["through_night"], gap["complete"]), (2, 4, True))
        self.assertAlmostEqual(gap["gain"], -.3)
        self.assertAlmostEqual(final["german"]["gaps"][0]["gain"], .1)
        self.assertIsNone(transfer(rows[:1], calendar)["german"]["first_phase_gain"])

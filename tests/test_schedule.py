from collections import Counter
import unittest

from dreaming_transformer.schedule import ARMS, Protocol, arrival_stretches, budget_shares, events


class ScheduleTests(unittest.TestCase):
    def test_t1_reference_spread(self):
        stretches = arrival_stretches(38, 2, 2, 4)
        weights = [sum(len(time.batches) for time in stretch) for stretch in stretches]
        self.assertEqual(weights, [6] + [12] * 9)
        self.assertEqual(budget_shares(2048, weights), (108, 215, 216, 216, 215, 216, 215, 216, 215, 216))
        self.assertEqual(budget_shares(160, weights), (8, 17, 17, 17, 17, 17, 16, 17, 17, 17))
        self.assertEqual(stretches[1][0].batches, (4, 2, 0))
        self.assertEqual(stretches[-1][-1].time, 41)
        self.assertEqual(stretches[-1][-1].batches, (37,))

    def test_t2_budget_and_window_coverage(self):
        protocol = Protocol()
        for name, arm in ARMS.items():
            with self.subTest(arm=name):
                trace = list(events(protocol, arm, range, range))
                learned = [i for event in trace if event.kind == "text" for i in event.windows]
                self.assertEqual(Counter(learned), dict.fromkeys(range(608), 3))
                self.assertEqual(sum(e.kind == "text" for e in trace), 114)
                self.assertEqual(sum(e.count for e in trace if e.kind == "held"), 64)
                if arm.anchor == "none":
                    self.assertFalse(any(e.kind in ("dream", "pool") for e in trace))
                else:
                    self.assertEqual(sum(e.kind == "dream" and not e.block for e in trace), 114)
                    self.assertEqual(sum(e.kind == "dream" and e.block for e in trace), 160)
                    self.assertEqual(sum(e.count for e in trace if e.kind == "pool"), 2048)

    def test_once_probes_precede_evening_passes(self):
        arm = ARMS["day_whole_morning_evening_once"]
        steps = 0
        marks = {}
        for event in events(Protocol(), arm, range, range):
            if event.kind == "text":
                steps += 1
            if event.kind == "probe":
                marks[event.mark] = steps
        self.assertEqual(marks, {"0": 0, "0.25": 10, "0.5": 19, "0.75": 29, "1": 114})

    def test_ema_writes_after_each_preceding_stretch(self):
        arm = ARMS["day_whole_ema_2day"]
        seen = []
        for event in events(Protocol(), arm, range, range):
            if event.kind == "pool":
                self.assertEqual(event.stretch, len(seen))
                seen.append(event.stretch)
            if event.kind in ("text", "dream"):
                self.assertEqual(event.stretch, seen[-1])
        self.assertEqual(seen, list(range(10)))

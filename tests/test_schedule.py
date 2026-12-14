from collections import Counter
from random import Random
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
                sampling = {"replay_rng": Random(0), "replay_ppm": 2000} if arm.schedule == "standard_replay" else {}
                trace = list(events(protocol, arm, range, range, **sampling))
                learned = [i for event in trace if event.kind == "text" for i in event.windows]
                passes = 1 if arm.schedule in ("rolling", "uniform_replay", "standard_replay") else 3
                self.assertEqual(Counter(learned), dict.fromkeys(range(608), passes))
                self.assertEqual(sum(e.kind == "text" for e in trace), 38 * passes)
                self.assertEqual(sum(e.count for e in trace if e.kind == "held"), 64)
                if arm.anchor == "none":
                    self.assertFalse(any(e.kind in ("dream", "pool") for e in trace))
                else:
                    self.assertEqual(sum(e.kind == "dream" and not e.block for e in trace), 38 * passes)
                    self.assertEqual(sum(e.kind == "dream" and e.block for e in trace), 160)
                    self.assertEqual(sum(e.count for e in trace if e.kind == "pool"), 2048)

    def test_all_replay_draws_precede_the_correct_arrival(self):
        cfg = Protocol()
        sampler = Random(0)
        replay_batches = fresh_batches = 0
        for day in range(38):
            draw = []
            for event in events(cfg, ARMS["uniform_replay"], range, range,
                                prior_arrivals=day * cfg.arrivals, replay_rng=sampler):
                if event.kind == "replay":
                    self.assertEqual(len(event.windows), 16)
                    draw.extend(event.windows)
                    replay_batches += 1
                if event.kind == "text":
                    start = 16 * fresh_batches
                    self.assertEqual(event.windows, tuple(range(start, start + 16)))
                    self.assertTrue(all(0 <= idx < start for idx in draw))
                    self.assertEqual(len(set(draw)), len(draw))
                    self.assertEqual(len(draw), 16 * int(0.013734 * fresh_batches + 0.5))
                    fresh_batches += 1
                    draw = []
            self.assertEqual(draw, [])
            if day == 18:
                self.assertEqual(replay_batches, 3574)
        self.assertEqual((fresh_batches, replay_batches), (1444, 14307))

    def test_rolling_revisits_every_admitted_window_in_shuffled_order(self):
        cfg = Protocol()
        arm = ARMS["day_whole_ema_rolling"]
        for prior_days in (0, 1, 2):
            with self.subTest(prior_days=prior_days):
                shuffled = list(range(prior_days * 608))[::2] + list(range(prior_days * 608))[1::2]
                trace = list(events(cfg, arm, range, lambda n: shuffled, recent_days=prior_days))
                real = [e.windows for e in trace if e.kind == "text"]
                self.assertEqual(len(real), 38 * (1 + prior_days))
                revisits = []
                for t in range(38):
                    group = real[t * (1 + prior_days):(t + 1) * (1 + prior_days)]
                    self.assertEqual(group[0], tuple(range(t * 16, (t + 1) * 16)))
                    revisits.extend(i for batch in group[1:] for i in batch)
                self.assertEqual(revisits, [608 + i for i in shuffled])
                self.assertTrue(all(trace[i + 1].kind == "dream" and not trace[i + 1].block
                                    for i, e in enumerate(trace) if e.kind == "text"))
                pools = [e.count for e in trace if e.kind == "pool"]
                self.assertEqual(tuple(pools), budget_shares(2048, [4] * 9 + [2]))
                blocks = Counter(e.stretch for e in trace if e.block)
                self.assertEqual(tuple(blocks[i] for i in range(10)), budget_shares(160, [4] * 9 + [2]))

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

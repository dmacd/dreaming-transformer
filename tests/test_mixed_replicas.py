"""Check mixing and the global loss weights for sharded replay, including a sparse first archive."""

from collections import defaultdict
import unittest

from dreaming_transformer.standard_replay import mixed_batches, rank_rows


class MixedReplicas(unittest.TestCase):
    def test_every_rank_mixes_and_every_example_keeps_unit_weight(self):
        fresh = tuple(range(16))
        for size in (1, 2, 4, 8):
            for n in (0, 1, 7, 16, 47, 219, 356):
                history = tuple(range(16, 16 + n))
                mass = defaultdict(float)
                for chunk in mixed_batches(fresh, history):
                    seen = []
                    for rank in range(size):
                        rows, weights, counts = rank_rows(chunk, rank, size)
                        self.assertTrue(any(i in fresh for i in rows))
                        if n:
                            self.assertTrue(any(i in history for i in rows))
                        seen.extend(rows)
                        for i, w in zip(rows, weights, strict=True):
                            mass[i] += w
                    self.assertEqual(sum(counts), len(seen))
                self.assertEqual(set(mass), set(fresh + history))
                for value in mass.values():
                    self.assertAlmostEqual(value, 1)

from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from dreaming_transformer.data import DataBundle, core_stream, deduplicate, fixture_stream, token_windows, window_needs
from dreaming_transformer.randomness import DayRandomness, generator
from dreaming_transformer.schedule import TINY


class DataTests(unittest.TestCase):
    def test_t9_stream_quotas(self):
        days = core_stream()
        self.assertEqual(len(days), 38)
        self.assertEqual(
            window_needs(days),
            {"code": 9600, "german": 6720, "dutch": 2880, "pubmed": 4480, "french": 640},
        )
        self.assertEqual(days[14].quotas, (("german", 480), ("dutch", 160)))
        self.assertEqual(days[27].quotas, (("code", 320), ("pubmed", 320)))

    def test_t9_windows_are_disjoint_and_reproducible(self):
        stream = fixture_stream(TINY, vocab=64)
        seen = Counter()
        for number in range(1, 9):
            draw = stream.day(number, generator(0, number, "split"))
            repeat = stream.day(number, generator(0, number, "split"))
            torch.testing.assert_close(draw.train, repeat.train, rtol=0, atol=0)
            torch.testing.assert_close(draw.holdout, repeat.holdout, rtol=0, atol=0)
            seen.update(map(tuple, draw.train.tolist()))
            seen.update(map(tuple, draw.holdout.tolist()))
        self.assertEqual(len(seen), 8 * TINY.windows)
        self.assertEqual(set(seen.values()), {1})

    def test_t9_audit_catches_overlaps_between_stride_positions(self):
        held = torch.tensor([list(range(40))])
        train = torch.tensor([[100, *range(32), *range(100, 107)]])
        self.assertEqual(len(deduplicate(train, held, stride=8)), 1)
        self.assertEqual(len(deduplicate(train, held, stride=1)), 0)

    def test_streaming_windows_keep_only_complete_rows(self):
        self.assertEqual(list(token_windows([[0], [1, 2, 3, 4, 5], [], [6, 7]], 3)), [[0, 1, 2], [3, 4, 5]])

    def test_t9_bundle_hash_is_stable_and_checked(self):
        with TemporaryDirectory() as directory:
            first = Path(directory) / "first"
            second = Path(directory) / "second"
            bundle = fixture_stream(TINY, vocab=64).data
            bundle.save(first)
            DataBundle.load(first).save(second)
            manifest = json.loads((first / "manifest.json").read_text())
            self.assertEqual(manifest, json.loads((second / "manifest.json").read_text()))
            manifest["tensors"]["train/code"]["sha256"] = "0" * 64
            (first / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                DataBundle.load(first)

    def test_colab_split_and_first_pass_follow_original_rng(self):
        seed, night = 1, 4
        state = DayRandomness.create(seed, night, torch.device("cpu"), 0, colab=True, nightly=True)
        reference = torch.Generator().manual_seed(1_000_003 * (seed + 1) + 7919 * night)
        torch.testing.assert_close(
            torch.randperm(640, generator=state.split), torch.randperm(640, generator=reference),
            rtol=0, atol=0,
        )
        torch.testing.assert_close(
            torch.randperm(608, generator=state.text), torch.randperm(608, generator=reference),
            rtol=0, atol=0,
        )
        self.assertIs(state.dream(), state.dream(0))

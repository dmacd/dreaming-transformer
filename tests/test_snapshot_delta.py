"""A compact milestone restores every HF byte even when sharding order changes."""

from hashlib import sha256
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts.exp345 import snapshot_delta as delta


def checkpoint(root, shards):
    root.mkdir()
    index = {}
    for file, tensors in shards.items():
        h, data = {}, bytearray()
        for name, values in tensors:
            v = np.asarray(values, dtype="<u2")
            h[name] = {
                "dtype": "BF16",
                "shape": [len(v)],
                "data_offsets": [len(data), len(data) + v.nbytes],
            }
            data.extend(v.tobytes())
            index[name] = file
        head = json.dumps(h).encode()
        (root / file).write_bytes(struct.pack("<Q", len(head)) + head + data)
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index})
    )
    (root / "config.json").write_text('{"model_type":"olmo2"}')


class RetainedCheckpoint(unittest.TestCase):
    def test_round_trip_and_wrong_base(self):
        with TemporaryDirectory() as tmp, patch.object(delta, "BLOCK", 16):
            root = Path(tmp)
            base = root / "base"
            current = root / "night-0030"
            values = np.arange(21, dtype=np.uint16)
            checkpoint(base, {"a.safetensors": [("x", values), ("y", values[::-1])]})
            checkpoint(
                current,
                {
                    "b.safetensors": [("y", values + 32100)],
                    "c.safetensors": [("x", values - 7)],
                },
            )
            archive = root / "archived"
            receipt = delta.pack(current, base, archive)
            delta.restore(archive, base, root / "reloaded")
            for p in current.iterdir():
                self.assertEqual(
                    p.read_bytes(), (root / "reloaded" / p.name).read_bytes()
                )
                if p.suffix == ".safetensors":
                    self.assertEqual(
                        receipt["shards"][p.name]["sha256"],
                        sha256(p.read_bytes()).hexdigest(),
                    )
            meta = archive / "config.json"
            original = meta.read_bytes()
            meta.write_text("{}")
            with self.assertRaisesRegex(ValueError, "metadata has changed"):
                delta.restore(archive, base, root / "bad-config")
            meta.write_bytes(original)
            shard = base / "a.safetensors"
            raw = bytearray(shard.read_bytes())
            raw[-3] ^= 1
            shard.write_bytes(raw)
            with self.assertRaises(ValueError):
                delta.restore(archive, base, root / "different")
            self.assertFalse((root / "different").exists())

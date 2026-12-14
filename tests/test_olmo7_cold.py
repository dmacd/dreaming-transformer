"""Only a verified second copy permits releasing a newly generated cluster shard."""

from importlib import import_module
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/exp345"))
cold = import_module("olmo7_cold")


class StudyArchive(TestCase):
    def test_verified_custody_and_round_trip(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "cluster"
            dest = (
                root
                / "runs/dated/seed-0/finetune_free/snapshot-deltas"
                / ("night-0030-" + "2" * 32)
            )
            dest.mkdir(parents=True)
            shard = "model-00001-of-00001.safetensors.delta"
            (dest / shard).write_bytes(b"compressed")
            (dest / "delta.json").write_text("{}")
            with patch.multiple(
                cold, ROOT=root, QUEUE=root / "control/archive-transfers"
            ):
                with self.assertRaises(ValueError):
                    cold.request(root / "historical", "pull")
                ticket = cold.request(dest, "pull")
                info = cold.read(ticket)
                local = Path(tmp) / "local"
                shutil.copytree(dest, local)
                receipt = {
                    "local_path": str(local),
                    "host": "project",
                    "files_sha256": cold.files(local),
                }
                with self.assertRaises(ValueError):
                    cold.remote_confirm(info["key"], {**receipt, "files_sha256": {}})
                self.assertTrue((dest / shard).is_file())
                cold.remote_confirm(info["key"], receipt)
                cold.remote_confirm(info["key"], receipt)
                self.assertTrue(cold.read(ticket)["done"])
                self.assertFalse((dest / shard).exists())
                back = cold.read(cold.request(dest, "return"))
                temporary = root / "scratch" / back["key"]
                shutil.copytree(local, temporary)
                cold.remote_confirm(back["key"], receipt)
                with cold.temporary_source(dest) as restored:
                    self.assertEqual((restored / shard).read_bytes(), b"compressed")
                self.assertFalse(temporary.exists())
                self.assertTrue((local / shard).exists())

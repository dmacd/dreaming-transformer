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
    def test_only_completed_balanced_recovery_is_movable(self):
        with TemporaryDirectory() as tmp:
            study = Path(tmp).resolve() / "balanced/study"
            root = study / "olmo7"
            fit = study / "runs/standard-pilot/seed-1/standard_replay-2000ppm"
            folder = fit / "checkpoints" / ("night-0014-" + "c" * 32)
            folder.mkdir(parents=True)
            cold.write(study / "results/standard-replay/restart.json", {})
            cold.write(folder.parent / "latest.json", {"directory": folder.name})
            for key in ("run.json", ".metadata", "__0_0.distcp"):
                (folder / key).write_bytes(b"trained")
            with patch.multiple(cold, ROOT=root, QUEUE=root / "control/archive-transfers", BALANCED=True):
                self.assertIsNone(cold.next_recovery())
                with self.assertRaises(ValueError):
                    cold.request(study / "runs/core/seed-1/method/checkpoints" / folder.name, "pull")
                cold.write(fit / "complete.json", {"arm": "standard_replay", "days": 14})
                job = cold.next_recovery()
                self.assertEqual(cold.archive_path(job), folder)
                local = Path(tmp) / "project"
                shutil.copytree(folder, local)
                receipt = {"local_path": str(local), "host": "project", "files_sha256": cold.files(local)}
                cold.write(folder.parent / "latest.json", {"directory": "changed"})
                with self.assertRaises(ValueError):
                    cold.remote_confirm(job["key"], receipt)
                self.assertTrue((folder / "__0_0.distcp").is_file())
                cold.write(folder.parent / "latest.json", {"directory": folder.name})
                cold.remote_confirm(job["key"], receipt)
                self.assertIsNone(cold.next_recovery())
                self.assertTrue((folder / "run.json").exists())
                self.assertFalse((folder / "__0_0.distcp").exists())
                self.assertEqual(cold.read(folder / "location.json"), receipt)
                self.assertEqual(cold.files(local), job["files_sha256"])
                self.assertEqual(cold.read(cold.request(folder, "return"))["files_sha256"], cold.files(local))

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

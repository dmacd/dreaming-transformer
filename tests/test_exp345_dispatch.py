"""Keep GPU reservations consistent when an auto-removed study worker exits."""

from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/exp345"))
from dispatch import free_devices


class WorkerInventory(unittest.TestCase):
    def test_exited_container_defers_the_allocation(self):
        failure = subprocess.CalledProcessError(1, ["docker", "inspect", "first", "last"])
        with patch("dispatch.subprocess.check_output", side_effect=["first\nlast\n", failure, "first\n"]):
            self.assertEqual(free_devices(), [])

    def test_inspection_failure_for_an_active_worker_is_reported(self):
        failure = subprocess.CalledProcessError(1, ["docker", "inspect", "first"])
        with patch("dispatch.subprocess.check_output", side_effect=["first\n", failure, "first\n"]):
            with self.assertRaises(subprocess.CalledProcessError):
                free_devices()

"""Regression checks for the published paper against the frozen TRACE record."""
import gzip
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess
import tarfile
import unittest

from .report import policy_description, publish_render

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts" / "trace-001"


class PublishedReportTests(unittest.TestCase):
    def test_rebuild_updates_only_rendered_checksums(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            measured = sha256(b"original measurement").hexdigest()
            original = f"{measured}  scores.csv\n"
            (root / "SHA256SUMS").write_text(original)
            (root / "scores.csv").write_bytes(b"changed independently")
            with TemporaryDirectory(dir=root) as scratch:
                staged = Path(scratch)
                (staged / "report.pdf").write_bytes(b"revised report")
                publish_render(staged, root)
            lines = (root / "SHA256SUMS").read_text().splitlines()
            self.assertIn(original.strip(), lines)
            self.assertIn(f"{sha256(b'revised report').hexdigest()}  report.pdf", lines)
            self.assertEqual((root / "report.pdf").read_bytes(), b"revised report")

    def test_learning_rates_keep_their_frozen_precision(self):
        summary = json.loads((ARTIFACTS / "summary.json").read_text())
        for run in summary["trajectories"]:
            setting = run["setting"]
            if setting["family"] != "retrieval":
                with self.subTest(family=run["family"], seed=run["seed"]):
                    description = policy_description(setting)
                    rate = description.split("learning rate ")[1].split(". ")[0].rstrip(".")
                    self.assertEqual(float(rate), setting["lr"])

    def test_worked_example_matches_its_training_rows_and_audit(self):
        item = json.loads((ARTIFACTS / "stream-example.json").read_text())
        frozen = json.loads((ARTIFACTS / "frozen.json").read_text())
        labels = item["train"]["labels"]
        ids = item["train"]["ids"]
        first = next(i for i, value in enumerate(labels) if value != -100)
        self.assertEqual(labels, [-100] * first + ids[first:])
        self.assertEqual(ids[:len(item["prefix_ids"])], item["prefix_ids"])
        self.assertEqual(ids[first-len(item["suffix_ids"]):first], item["suffix_ids"])
        self.assertEqual(ids[-1], item["stop"])
        plain = item["test"]["ids"]
        with_demo = item["retrieval"]["ids"]
        length = item["retrieval"]["evidence_tokens"]
        start = len(item["prefix_ids"])
        self.assertEqual(plain, with_demo[:start] + with_demo[start + length:])
        self.assertEqual(length, sum(b["tokens"] for b in item["retrieval"]["blocks"]))
        for block in item["retrieval"]["blocks"]:
            self.assertTrue(block["possible_train_rows"])
            self.assertTrue(all(1 <= arrival <= item["arrival"] for arrival, _ in block["possible_train_rows"]))
        for family, expected in item["test"]["generated"].items():
            with self.subTest(family=family):
                member = (f"trajectories/confirmation/{family}-{frozen['selected'][family]}/"
                          f"{item['seed']}/stage-{item['arrival']:02d}.json.gz")
                with tarfile.open(ARTIFACTS / f"raw-confirmation-{family}.tar.gz") as archive:
                    with gzip.open(archive.extractfile(member), "rt") as handle:
                        stage = json.load(handle)
                self.assertEqual(stage["rows"], item["train_rows"])
                self.assertEqual(stage["rows"][0], item["train"]["row"])
                prediction = next(v["text"] for v in stage["audits"] if v["id"] == item["test"]["id"] and v["source"] == item["source"])
                self.assertEqual(prediction, expected)

    @unittest.skipUnless(shutil.which("pdftotext"), "Poppler is needed to inspect rendered text")
    def test_published_pdf_starts_with_the_summary_and_preserves_the_exact_rate(self):
        output = subprocess.check_output(["pdftotext", "-layout", str(ARTIFACTS / "report.pdf"), "-"], text=True)
        pages = output.split("\f")
        self.assertIn("Executive summary", pages[0])
        self.assertIn("Glossary", output)
        settings = next(p for p in pages if "Policies frozen after development" in p)
        sample = json.loads((ARTIFACTS / "summary.json").read_text())
        config = next(r["setting"] for r in sample["trajectories"] if r["family"] == "osft")
        self.assertIn(f"learning rate {config['lr']:g}.", settings)


if __name__ == "__main__":
    unittest.main()

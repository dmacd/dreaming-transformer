"""Check the pilot decision from known per-item scores through the final receipts."""

from contextlib import redirect_stdout
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.exp345.fact_results import analyze


def write_rows(path, rows):
    with gzip.open(path, "wt") as file:
        for row in rows:
            print(json.dumps(row), file=file)


class AcquisitionGate(unittest.TestCase):
    def test_exposure_specific_gain_is_required(self):
        dates = ["2023-12-01", "2023-12-02"]
        questions = [
            {"id": f"{date}/{s}/{i}", "date": date, "source": "news", "split": s}
            for date in dates
            for s in ("train", "holdout")
            for i in range(20)
        ]

        def row(q, value):
            return {"id": q["id"], "gold_logp": value, "correct": 0}

        for held_gain, expected in ((0.25, True), (0.5, False)):
            with self.subTest(held_gain=held_gain), TemporaryDirectory() as directory:
                root = Path(directory)
                inputs = root / "inputs/pilot"
                inputs.mkdir(parents=True)
                (inputs / "stream.json").write_text(
                    json.dumps(
                        {
                            "dates": dates,
                            "sources": ["news"],
                            "volume": {d: {"news": {"train": 1}} for d in dates},
                        }
                    )
                )
                write_rows(inputs / "probes.jsonl.gz", questions)
                for seed in (0, 1):
                    run = root / f"runs/pilot/seed-{seed}/finetune_nodream"
                    facts = run / "facts"
                    facts.mkdir(parents=True)
                    (run / "batches").mkdir()
                    (run / "manifest.json").write_text(
                        json.dumps(
                            {
                                "data": {
                                    "stream_sha256": sha256(
                                        (inputs / "stream.json").read_bytes()
                                    ).hexdigest(),
                                    "facts_sha256": sha256(
                                        (inputs / "probes.jsonl.gz").read_bytes()
                                    ).hexdigest(),
                                }
                            }
                        )
                    )
                    (run / "complete.json").write_text("{}")
                    (run / "attempts.jsonl").write_text('{"seconds":10}\n')
                    (run / "scorer-timing.json").write_text(
                        json.dumps(
                            [
                                {"questions": 40, "seconds": [0.1] * 3},
                                {"questions": 7200, "seconds": [8.0] * 3},
                            ]
                        )
                    )
                    write_rows(facts / "base-0000.jsonl.gz", [row(q, -2) for q in questions])
                    records = [{"night": 0, "domain": None, "eval": {}, "fact_base": {"seconds": 0.1}}]
                    for night, date in enumerate(dates, 1):
                        (run / "batches" / f"night-{night:04d}.json").write_text(
                            json.dumps({"current_windows": [["news", night - 1]]})
                        )
                        pre = -1.5 + 0.125 * seed
                        write_rows(
                            facts / f"pre-{night:04d}.jsonl.gz",
                            [row(q, pre) for q in questions if q["date"] == date],
                        )
                        write_rows(
                            facts / f"night-{night:04d}.jsonl.gz",
                            [
                                row(q, pre + (0.5 if q["split"] == "train" else held_gain))
                                for q in questions
                                if q["date"] <= date
                            ],
                        )
                        records.append(
                            {
                                "night": night,
                                "domain": date,
                                "eval": {},
                                "fact_night": {"seconds": 0.1},
                                "fact_pre": {"seconds": 0.1},
                            }
                        )
                    (run / "records.json").write_text(json.dumps(records))
                with redirect_stdout(io.StringIO()):
                    analyze(root, "pilot")
                results = root / "results/pilot"
                gate = json.loads((results / "gate.json").read_text())
                self.assertEqual(gate["passed"], expected)
                self.assertEqual(gate["scores"]["logp"]["train"]["low"], 0.5)
                self.assertEqual(gate["scores"]["logp"]["difference"]["low"], 0.5 - held_gain)
                self.assertEqual(
                    json.loads((results / "projected-cost.json").read_text())["nightly_questions"], 6_516_000
                )

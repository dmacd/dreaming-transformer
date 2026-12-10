"""Archive native CITB measurements alongside the published prompt-level answers."""

import argparse
import gzip
import hashlib
import json
import os
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory


def source_path(key, orders, controls):
    horizon, order, role, stage = key
    if controls:
        return Path("momentum-control", str(order), role, f"stage-{stage:02d}.json.gz")
    if role == "warm-up":
        return Path("baseline", f"{horizon}-{order}.json.gz")
    if role in {"isolated", "isolated-three-pass"}:
        task = orders[str(horizon)][str(order)][stage - 1]
        folder = "references" if role == "isolated" else "references-three-pass"
        return Path(folder, str(horizon), str(order), task + ".json.gz")
    return Path("trajectories", str(horizon), str(order), role, f"stage-{stage:02d}.json.gz")


def observations(run, publication):
    with gzip.open(publication / "row-assignments.json.gz", "rt") as assignments:
        orders = json.load(assignments)["orders"]
    horizons = json.loads((publication / "run-manifest.json").read_text())["complete"]["horizons"]
    expected = set()
    for h in horizons:
        for pattern in (
            f"baseline/{h}-*.json.gz", f"references/{h}/*/*.json.gz",
            f"references-three-pass/{h}/*/*.json.gz", f"trajectories/{h}/*/*/stage-*.json.gz",
        ):
            expected.update(path.relative_to(run) for path in run.glob(pattern))
    expected.update(path.relative_to(run) for path in run.glob("momentum-control/*/*/stage-*.json.gz"))
    answer_files = [publication / "answers.jsonl.gz"]
    control_answers = publication / "control-answers.jsonl.gz"
    if control_answers.is_file():
        answer_files.append(control_answers)
    seen = set()
    for answers in answer_files:
        controls = answers == control_answers
        with gzip.open(answers, "rt") as archive:
            for key, rows in groupby(map(json.loads, archive), key=lambda row: tuple(row[:4])):
                path = source_path(key, orders, controls)
                if path in seen:
                    raise ValueError(f"Repeated answer group for {path}")
                seen.add(path)
                native = (run / path).read_bytes()
                record = json.loads(gzip.decompress(native))
                predictions = record.pop("predictions")
                count = len(predictions)
                for *_, uid, answer, tokens, score in rows:
                    if predictions.pop(uid) != [answer, tokens, score]:
                        raise ValueError(f"Answer differs for {path} at {uid}")
                if predictions:
                    raise ValueError(f"Missing {len(predictions)} published answers for {path}")
                yield {
                    "source": path.as_posix(),
                    "source_sha256": hashlib.sha256(native).hexdigest(),
                    "answer_file": answers.name,
                    "answer_key": key,
                    "prediction_count": count,
                    "record": record,
                }
    if not seen or seen != expected:
        raise ValueError(f"Native and published record groups differ in {publication}: {seen ^ expected}")


def write_archive(run, publication, output):
    with TemporaryDirectory(dir=output.parent) as temporary:
        temp_path = Path(temporary) / output.name
        with temp_path.open("wb") as raw, gzip.GzipFile(
            filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=6
        ) as stream:
            for row in observations(run, publication):
                stream.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
        os.replace(temp_path, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="native run directory")
    parser.add_argument("publication", type=Path, help="directory containing the published answer files")
    parser.add_argument("output", type=Path, help="destination .jsonl.gz")
    args = parser.parse_args()
    write_archive(args.run, args.publication, args.output)

"""Restore the native CITB report inputs from the compact measurement and answer archives."""

import argparse
import gzip
import hashlib
import json
import os
from itertools import groupby
from pathlib import Path
from tempfile import NamedTemporaryFile

REPO = Path(__file__).resolve().parents[1]
STUDIES = (
    ("citb-124m", "dreaming-transformer-citb"),
    ("citb-124m-extension", "dreaming-transformer-citb-extension"),
    ("citb-124m-500", "dreaming-transformer-citb-500"),
)


def answer_groups(publication):
    for filename in ("answers.jsonl.gz", "control-answers.jsonl.gz"):
        path = publication / filename
        if filename.startswith("control-") and not path.is_file():
            continue
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for key, rows in groupby(map(json.loads, stream), key=lambda r: r[:4]):
                yield filename, key, {row[4]: row[5:] for row in rows}


def native_bytes(row, predictions):
    # The original writer preserves field insertion order in compact UTF-8 JSON.
    # Each writer placed predictions before the measurement named below.
    before = {
        "baseline": "audit_seconds",
        "references": "seconds",
        "references-three-pass": "training_seconds",
        "trajectories": "events",
        "momentum-control": "events",
    }[Path(row["source"]).parts[0]]
    record = {}
    for field, value in row["record"].items():
        if field == before:
            record["predictions"] = predictions
        record[field] = value
    encoded = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    packed = bytearray(gzip.compress(encoded, compresslevel=3, mtime=0))
    packed[9] = 3  # The source gzip header identifies Unix, including on hosts that default to 255.
    return packed


def install_verified(path, content, expected):
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Reconstructed bytes differ from the recorded SHA-256 for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as handle:
        handle.write(content)
        handle.flush()
        try:
            os.link(handle.name, path)
        except FileExistsError:
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise FileExistsError(f"Different file already exists at {path}") from None


def restore_study(study, output):
    count = 0
    archive = REPO / "runs" / study / "measurement-records.jsonl.gz"
    with gzip.open(archive, "rt", encoding="utf-8") as records:
        groups = answer_groups(REPO / "docs" / study)
        for row, (filename, key, predictions) in zip(map(json.loads, records), groups, strict=True):
            expected = row["answer_file"], row["answer_key"], row["prediction_count"]
            if (filename, key, len(predictions)) != expected:
                raise ValueError(f"Answer group differs from the measurement record for {key}")
            path = output / row["source"]
            install_verified(path, native_bytes(row, predictions), row["source_sha256"])
            count += 1
    return count


def restore(root):
    for study, project in STUDIES:
        count = restore_study(study, root / project / "run")
        print(f"{study}: verified {count} native records", flush=True)
    pilot, extension, exposure = (root / project / "run" for _, project in STUDIES)
    imported = json.loads((extension / "pilot-import.json").read_text())["sha256"]
    for name, expected in imported.items():
        if name.startswith("warm/") and name.endswith(".pt"):
            continue  # The historical report verifier accepts a mirror without the warm weights.
        install_verified(extension / name, (pilot / name).read_bytes(), expected)
    install_verified(exposure / "parent/bank.json.gz", (pilot / "bank.json.gz").read_bytes(), imported["bank.json.gz"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing the extracted CITB input and report archives")
    restore(parser.parse_args().root)

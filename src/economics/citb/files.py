"""Frozen configuration and single-writer, atomic artifacts."""

import gzip
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(os.environ.get("CITB_ROOT", "runs/citb-124m")).resolve()
PROTOCOL = ROOT / "protocol.json"
CONFIG = json.loads((PROTOCOL if PROTOCOL.exists() else Path(__file__).with_name("pilot.json")).read_text())
RAW = ROOT / "inputs"


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_hash(path: Path) -> str:
    """Stream the SHA-256 of a file without loading its contents into memory."""
    stamp = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            stamp.update(block)
    return stamp.hexdigest()


def read(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        return json.load(source)


def save(path: Path, value) -> None:
    """Atomically publish one JSON artifact, with deterministic compression for gzip paths."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix="." + path.name, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            data = json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()
            handle.write(gzip.compress(data, compresslevel=3, mtime=0) if path.suffix == ".gz" else data)
            handle.flush()
            os.fsync(handle.fileno())
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

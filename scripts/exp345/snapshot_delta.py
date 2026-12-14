"""Losslessly store and reconstruct BF16 milestone weights relative to an immutable base export."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory
import zlib

import numpy as np

BLOCK = 4 << 20
FORMAT = "bf16-modular-difference-v1"


def file_info(file):
    prefix = file.read(8)
    (size,) = struct.unpack("<Q", prefix)
    if not 2 <= size <= 16_000_000:
        raise ValueError("Invalid safetensors header length")
    header = file.read(size)
    entries = json.loads(header)
    entries.pop("__metadata__", None)
    order = sorted(entries.items(), key=lambda x: x[1]["data_offsets"][0])
    cursor = 0
    for name, value in order:
        lo, hi = value["data_offsets"]
        if (
            value["dtype"] != "BF16"
            or lo != cursor
            or hi - lo != 2 * int(np.prod(value["shape"]))
        ):
            raise ValueError(f"Invalid BF16 tensor layout for {name}")
        cursor = hi
    return prefix + header, order


def base_index(directory):
    ref = {}
    for path in sorted(directory.glob("*.safetensors")):
        with path.open("rb") as f:
            header, records = file_info(f)
            for name, val in records:
                lo, hi = val["data_offsets"]
                if name in ref:
                    raise ValueError(f"Repeated reference tensor {name}")
                ref[name] = path, len(header) + lo, hi - lo
            if path.stat().st_size != len(header) + records[-1][1]["data_offsets"][1]:
                raise ValueError(f"Incomplete reference shard {path}")
    if not ref:
        raise ValueError("An uncompressed BF16 base checkpoint is required")
    index = directory / "model.safetensors.index.json"
    if index.exists() and json.loads(index.read_text())["weight_map"] != {
        k: v[0].name for k, v in ref.items()
    }:
        raise ValueError(f"Checkpoint shards disagree with their index in {directory}")
    return ref


def encode(current, reference):
    diff = np.frombuffer(current, "<u2") - np.frombuffer(reference, "<u2")
    zigzag = (diff << 1) ^ (np.uint16(0) - (diff >> 15))
    planes = zigzag.astype("<u2", copy=False).view(np.uint8).reshape(-1, 2).T.copy()
    return zlib.compress(planes.tobytes(), 3)


def decode(block, reference):
    packed = zlib.decompress(block)
    if len(packed) != len(reference):
        raise ValueError("Decompressed chunk has the wrong length")
    code = np.frombuffer(packed, np.uint8).reshape(2, -1).T.copy().view("<u2").ravel()
    diff = (code >> 1) ^ (np.uint16(0) - (code & 1))
    return (diff + np.frombuffer(reference, "<u2")).astype("<u2", copy=False).tobytes()


def copy_metadata(source, stage, names, expected=None):
    checksums = {}
    for name in sorted(names):
        if Path(name).name != name:
            raise ValueError("Invalid checkpoint metadata name")
        dest = stage / name
        shutil.copyfile(source / name, dest)
        checksums[name] = sha256(dest.read_bytes()).hexdigest()
    if expected is not None and checksums != expected:
        raise ValueError("Archived tokenizer or checkpoint metadata has changed")
    return checksums


def transform(source, destination, ref, *, reverse):
    """Write a shard or verify it in memory. The digest always names the original HF bytes."""
    digest = sha256()
    with ExitStack() as stack:
        incoming = stack.enter_context(source.open("rb"))
        outgoing = (
            stack.enter_context(destination.open("xb"))
            if destination is not None
            else None
        )
        header, records = file_info(incoming)
        digest.update(header)
        if outgoing:
            outgoing.write(header)
        files = {}
        for name, info in records:
            path, offset, size = ref[name]
            if size != info["data_offsets"][1] - info["data_offsets"][0]:
                raise ValueError(f"Base tensor shape differs for {name}")
            if path not in files:
                files[path] = stack.enter_context(path.open("rb"))
            f = files[path]
            f.seek(offset)
            for start in range(0, size, BLOCK):
                count = min(BLOCK, size - start)
                base = f.read(count)
                if len(base) != count:
                    raise ValueError(f"Truncated base tensor {name}")
                if reverse:
                    (length,) = struct.unpack("<I", incoming.read(4))
                    if length > 2 * BLOCK:
                        raise ValueError("Oversized compressed block")
                    raw = decode(incoming.read(length), base)
                    if outgoing:
                        outgoing.write(raw)
                else:
                    raw = incoming.read(count)
                    if len(raw) != count:
                        raise ValueError(f"Truncated target tensor {name}")
                    compressed = encode(raw, base)
                    outgoing.write(struct.pack("<I", len(compressed)))
                    outgoing.write(compressed)
                digest.update(raw)
        if incoming.read(1):
            raise ValueError(f"Unexpected trailing data in {source}")
    return digest.hexdigest()


def pack(target, base, output):
    reference = base_index(base)
    target_shapes = base_index(target)
    if target_shapes.keys() != reference.keys() or any(
        v[2] != reference[k][2] for k, v in target_shapes.items()
    ):
        raise ValueError("Target and base contain different parameters")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent, prefix=".packing-") as temp:
        stage = Path(temp)
        paths = sorted(target.glob("*.safetensors"))
        if not paths:
            raise ValueError("Expected a complete BF16 checkpoint to archive")

        def shard(path):
            packed = stage / (path.name + ".delta")
            original = transform(path, packed, reference, reverse=False)
            if transform(packed, None, reference, reverse=True) != original:
                raise ValueError(f"Failed on-disk round trip for {path}")
            return path.name, {
                "sha256": original,
                "bytes": path.stat().st_size,
                "stored_bytes": packed.stat().st_size,
            }

        with ThreadPoolExecutor(min(4, len(paths))) as jobs:
            shards = dict(jobs.map(shard, paths))
        metadata = copy_metadata(
            target,
            stage,
            [
                p.name
                for p in target.iterdir()
                if p.is_file() and p.suffix != ".safetensors"
            ],
        )
        manifest = {
            "format": FORMAT,
            "chunk_bytes": BLOCK,
            "base": base.name,
            "snapshot": target.name,
            "shards": shards,
            "metadata_sha256": metadata,
        }
        (stage / "delta.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(output)
    return manifest


def restore(archive, base, output):
    receipt = json.loads((archive / "delta.json").read_text())
    if (
        receipt["format"] != FORMAT
        or receipt["chunk_bytes"] != BLOCK
        or receipt["base"] != base.name
    ):
        raise ValueError("Different base checkpoint or archive format")
    ref = base_index(base)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent, prefix=".restoring-") as temp:
        stage = Path(temp)

        def unpack(entry):
            name, saved = entry
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError("Invalid shard name")
            path = stage / name
            h = transform(archive / (name + ".delta"), path, ref, reverse=True)
            if h != saved["sha256"] or path.stat().st_size != saved["bytes"]:
                raise ValueError(
                    f"Restored checkpoint differs from the evaluated shard {name}"
                )

        with ThreadPoolExecutor(min(4, len(receipt["shards"]))) as jobs:
            list(jobs.map(unpack, receipt["shards"].items()))
        copy_metadata(
            archive,
            stage,
            receipt["metadata_sha256"],
            expected=receipt["metadata_sha256"],
        )
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pack", "restore"))
    parser.add_argument("source", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "pack":
        print(json.dumps(pack(args.source, args.base, args.output), indent=2))
    else:
        restore(args.source, args.base, args.output)

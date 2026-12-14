"""Export native measurements and manifests, omitting large model and optimizer tensors."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tarfile


def merge_tables(inputs, out):
    with out.open("wb") as dest:
        for i, source in enumerate(inputs):
            with source.open("rb") as f:
                header = f.readline()
                if not i:
                    first = header
                    dest.write(header)
                elif header.rstrip() != first.rstrip():
                    raise ValueError(f"Incompatible columns in {source}")
                shutil.copyfileobj(f, dest)


def package(destination, base, files):
    """Publish a deterministic archive and record its member count, byte size and SHA-256."""
    files = sorted(set(p for p in files if p.is_file()))
    if not files:
        raise ValueError(f"No evidence for {destination}")
    destination.parent.mkdir(exist_ok=True, parents=True)
    tmp = destination.with_suffix(".part")
    with tmp.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w|") as archive:
            for path in files:
                info = archive.gettarinfo(str(path), arcname=str(path.relative_to(base)))
                info.mtime = info.uid = info.gid = 0
                info.uname = info.gname = ""
                with path.open("rb") as content:
                    archive.addfile(info, content)
    tmp.replace(destination)
    return {
        "archive": destination.name,
        "files": len(files),
        "bytes": destination.stat().st_size,
        "sha256": sha256(destination.read_bytes()).hexdigest(),
    }


def export(root, group):
    """Export one study stage only when all expected runs have produced complete receipts."""
    output = root / "export" / group
    receipts = []
    if group == "calibration":
        files = list((root / "calibration").rglob("*"))
        for path in (root / "runs/interrupted").glob("*/*/*"):
            files.extend(p for p in path.rglob("*") if "checkpoints" not in p.parts)
        receipts.append(package(output / "interrupted-and-draft-attempts.tar.gz", root, files))
    elif group.startswith("capabilities-"):
        period = group.split("-", 1)[1]
        directory = root / "results/capabilities" / period
        complete = list(directory.glob("seed-*/*/night-*/complete.json"))
        if len(complete) != (16 if period == "core" else 60):
            raise ValueError(f"Only {len(complete)} complete capability checkpoints")
        for seed in sorted(directory.glob("seed-*")):
            for arm in sorted(seed.iterdir()):
                receipts.append(package(output / f"{seed.name}-{arm.name}.tar.gz", directory, arm.rglob("*")))
    else:
        directory = root / "runs" / group
        complete = list(directory.glob("seed-*/*/complete.json"))
        if len(complete) != {"core": 11, "pilot": 2, "dated": 10}[group]:
            raise ValueError(f"Only {len(complete)} complete {group} fits")
        for c in sorted(complete):
            run = c.parent
            files = [
                p
                for p in run.rglob("*")
                if "checkpoints" not in p.parts
                and ("snapshots" not in p.parts or p.name in ("index.json", "config.json"))
                and not p.name.startswith(".")
            ]
            receipts.append(package(output / f"{run.parent.name}-{run.name}.tar.gz", directory, files))
    target = output / "archives.json"
    target.write_text(json.dumps(receipts, indent=2) + "\n")
    print(f"Exported {len(receipts)} archives under {output}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "stage", choices=("core", "pilot", "dated", "capabilities-core", "capabilities-dated", "calibration")
    )
    args = p.parse_args()
    export(args.root, args.stage)

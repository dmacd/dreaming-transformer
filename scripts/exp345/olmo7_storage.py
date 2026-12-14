"""Measure lossless checkpoint storage and retain the exact weights scored by the 7B campaign."""

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from olmo7_campaign import ORIGINAL, ROOT, read, run_container, write


def base_snapshot():
    snaps = ORIGINAL / "seed-0/finetune_free/snapshots"
    return snaps / read(snaps / "index.json")["0"]


def transform(mode, source, destination):
    base = base_snapshot()
    destination.parent.mkdir(parents=True, exist_ok=True)
    run_container(
        f"{mode}-{destination.name}",
        ROOT / "control/snapshot-storage",
        [
            "python",
            "-u",
            "/work/scripts/exp345/snapshot_delta.py",
            mode,
            f"/source/{source.name}",
            f"/reference/{base.name}",
            f"/output/{destination.name}",
        ],
        [
            (base, f"/reference/{base.name}", True),
            (source, f"/source/{source.name}", True),
            (destination.parent, "/output", False),
        ],
        cpus=4,
        memory="6g",
    )


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        while block := f.read(4 << 20):
            h.update(block)
    return h.hexdigest()


def price():
    output = ROOT / "results/snapshot-storage.json"
    if output.is_file():
        return
    snaps = base_snapshot().parent
    target = snaps / read(snaps / "index.json")["12"]
    with TemporaryDirectory(dir=ROOT / "scratch", prefix="storage-check-") as tmp:
        folder = Path(tmp)
        archive, restored = folder / "packed", folder / "restored"
        start = monotonic()
        transform("pack", target, archive)
        packed = monotonic()
        transform("restore", archive, restored)
        ended = monotonic()
        names = {p.name for p in target.iterdir() if p.is_file()}
        if names != {p.name for p in restored.iterdir()} or any(
            digest(target / n) != digest(restored / n) for n in sorted(names)
        ):
            raise ValueError("The restored 7B checkpoint differs from the original")
        write(
            output,
            {
                "source": str(target),
                "base": str(base_snapshot()),
                "identical_files": len(names),
                "uncompressed_bytes": sum(p.stat().st_size for p in restored.iterdir()),
                "archived_bytes": sum(p.stat().st_size for p in archive.iterdir()),
                "pack_and_verify_seconds": packed - start,
                "restore_and_verify_seconds": ended - packed,
                "format": read(archive / "delta.json")["format"],
            },
        )


def archive_snapshot(fit, slot, scored):
    """Release generated duplicate shards only after independent scoring and an on-disk round trip."""
    if (
        not fit.is_relative_to(ROOT / "runs")
        or not (fit / "complete.json").is_file()
        or not scored.is_file()
    ):
        raise ValueError(
            "Archiving requires a completed new study fit and its evaluation receipt"
        )
    snapshot = fit / "snapshots" / read(fit / "snapshots/index.json")[str(slot)]
    archive = fit / "snapshot-deltas" / snapshot.name
    if not archive.exists():
        transform("pack", snapshot, archive)
    receipt = read(archive / "delta.json")
    if receipt["snapshot"] != snapshot.name or receipt["base"] != base_snapshot().name:
        raise ValueError("The stored difference belongs to a different checkpoint")
    evaluated = read(scored.parent / "checkpoint.json")
    if evaluated["snapshot"] != snapshot.name or evaluated["shards_sha256"] != {
        n: d["sha256"] for n, d in receipt["shards"].items()
    }:
        raise ValueError("The retained checkpoint differs from the evaluated weights")
    for name, info in receipt["shards"].items():
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("Invalid generated shard name")
        path = snapshot / name
        if path.exists():
            # Covers retries, including an interruption between releasing two duplicate shards.
            if path.stat().st_size != info["bytes"] or digest(path) != info["sha256"]:
                raise ValueError(f"Scored weights differ from archive at {path}")
            path.unlink()
    write(
        snapshot / "lossless-archive.json",
        {"archive": str(archive), "base": str(base_snapshot())},
    )


@contextmanager
def materialized(fit, slot):
    snapshot = fit / "snapshots" / read(fit / "snapshots/index.json")[str(slot)]
    archive = fit / "snapshot-deltas" / snapshot.name
    if not archive.exists():
        yield snapshot
        return
    from olmo7_cold import temporary_source

    with (
        TemporaryDirectory(dir=ROOT / "scratch", prefix="hydrated-") as tmp,
        temporary_source(archive) as source,
    ):
        restored = Path(tmp) / snapshot.name
        transform("restore", source, restored)
        yield restored


if __name__ == "__main__":
    price()

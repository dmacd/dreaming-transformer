"""Check what Git would commit, even when the checkout has no LFS payloads."""

from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MIB = 1024**2
POINTER = re.compile(
    rb"version https://git-lfs.github.com/spec/v1\noid sha256:[0-9a-f]{64}\nsize [0-9]+\n"
)
RAW = re.compile(
    r"(^|/)(batches|arrivals)/|(^|/)checkpoints/(?!.*\.json$)|\.(ckpt|safetensors|pt|pth)$|"
    r"(^|/)(steps-from-[^/]*\.csv|worker\.log)$"
)


def git(*args, data=None):
    return subprocess.check_output(["git", *args], cwd=ROOT, input=data)


def problems():
    entries = {}
    for entry in git("ls-files", "--stage", "-z").split(b"\0"):
        if not entry:
            continue
        meta, name = entry.split(b"\t", 1)
        mode, oid, stage = meta.split()
        if stage != b"0":
            yield f"Unresolved merge in {name!r}"
        elif mode.startswith(b"100"):
            entries[name] = oid

    external = {line[66:] for line in git("show", ":reproduction/external.sha256").splitlines()}
    attrs = git("check-attr", "--cached", "-z", "--stdin", "filter",
                data=b"\0".join(entries) + b"\0").split(b"\0")
    lfs = {name for name, value in zip(attrs[::3], attrs[2::3]) if value == b"lfs"}
    sizes = git("cat-file", "--batch-check=%(objectsize)",
                data=b"\n".join(entries.values()) + b"\n").splitlines()
    for (name, oid), size in zip(entries.items(), map(int, sizes), strict=True):
        path = name.decode(errors="replace")
        if name in external or RAW.search(path):
            yield f"Keep raw material outside version control: {path}"
        elif name in lfs:
            if size > 256 or not POINTER.fullmatch(git("cat-file", "blob", oid)):
                yield f"Expected a Git LFS pointer: {path}"
        elif 120 <= size <= 160 and POINTER.fullmatch(git("cat-file", "blob", oid)):
            yield f"LFS pointer without a matching .gitattributes rule: {path}"
        elif path.endswith((".tar.gz", ".jsonl.gz", ".parquet", ".records.json.gz")):
            yield f"Review the data and add a narrow LFS rule or keep it external: {path}"
        elif size > (5 if path.lower().endswith((".pdf", ".png", ".jpg", ".svg")) else 1) * MIB:
            yield f"Oversized ordinary Git blob ({size:,} bytes): {path}"


if __name__ == "__main__":
    failures = list(problems())
    if failures:
        print(*failures, sep="\n", file=sys.stderr)
        sys.exit(1)
    print("Staged artifact policy checks passed.")

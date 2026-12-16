"""Coordinate extraction and each tokenizer independently of GPU work."""

from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import shutil
import os
from pathlib import Path
import subprocess
import sys
import time

from collect_balanced import ARCHIVES, DAYS, INVENTORY, ROOT, download, weather_url
from corpus import RAW, dates


def setup():
    """Only share static caches, archived sources and original benchmark measurements."""
    base, study = ROOT.parent, ROOT / "study"
    for old, new in ((base, study), (base / "olmo7", study / "olmo7")):
        for name in ("inputs", "runs", "control", "results", "releases"):
            (new / name).mkdir(parents=True, exist_ok=True)
        for name in ("evalenv", "inputs/hf", "inputs/grade",
                     "releases/evaluation-v2", "reference"):
            if (old / name).is_dir() and not (new / name).exists():
                (new / name).symlink_to(old / name)
        bank = new / "inputs/capabilities"
        if not bank.exists():
            shutil.copytree(old / "inputs/capabilities", bank)
        # The analysis containers mount the study root without its parent.
        # Keep the actual base scores and the 16 timing receipts under this root.
        core = old / "results/capabilities/core"
        for key in ("hellaswag", "pubmedqa", "humaneval", "complete"):
            for source in core.glob(f"seed-*/*/night-*/{key}.json"):
                target = new / source.relative_to(old)
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    shutil.copy2(source, target)
        key = "results/capabilities/core/seed-0/finetune_free/night-0000"
        shutil.copytree(old / key, new / key, dirs_exist_ok=True)
    key = "olmo7/results/snapshot-storage.json"
    shutil.copy2(base / key, study / key)
    target = ROOT / "raw/by-date/code"
    target.mkdir(parents=True, exist_ok=True)
    for day in DAYS:
        source = RAW / f"by-date/code/{day}.jsonl.gz"
        if not (target / source.name).exists():
            os.link(source, target / source.name)
        if not source.samefile(target / source.name):
            raise ValueError(f"Different Rust inputs for {day}")


def run(name, cmd, *, scale=None):
    raw = ROOT / "raw" if scale else RAW
    cache = Path.home() / ("dreaming-transformer-phase1" if scale == "7b" else "dreaming-transformer-phase0")
    command = ["docker", "run", "--name", f"gpt345-balanced-{name}", "--rm", "--network=none",
               "--cpus=16", "--cpu-shares=256", "--memory=64g", "--user", f"{os.getuid()}:{os.getgid()}",
               "-v", f"{ROOT}:{ROOT}", "-v", f"{raw}:{RAW}:ro", "-v", f"{cache}/cache:/cache:ro",
               "-e", "OMP_NUM_THREADS=1", "-e", "OPENBLAS_NUM_THREADS=1", "-e", "HOME=/tmp",
               "-e", "TOKENIZERS_PARALLELISM=false", "-e", "HF_HUB_OFFLINE=1",
               "-e", f"PYTHONPATH={ROOT}/extract-tools:{ROOT}/builder",
               "dreaming-transformer:phase0-verified", "nice", "-n", "10", "python", "-Bu", *cmd]
    print("Starting", name, flush=True)
    with (ROOT / f"{name}.log").open("a") as out:
        subprocess.run(command, check=True, stdout=out, stderr=subprocess.STDOUT)
    print("Finished", name, flush=True)


def prepare(period):
    missing = [p["name"] for p in json.loads(INVENTORY.read_text())
               if not (ROOT / "extracted" / p["name"] / "counts.json").exists()]
    if missing:
        print("Waiting for extracts", missing, flush=True)
        while missing and "gpt345-balanced-extract" in subprocess.check_output(
                ["docker", "ps", "--format", "{{.Names}}"], text=True):
            time.sleep(4)
            missing = [p for p in missing if not (ROOT / "extracted" / p / "counts.json").exists()]
        if missing:
            run("extract-retry", ["-m", "extract_balanced", "extract"])
    for d in dates(period):
        name = f"weather/{d}.zip"
        while not (ARCHIVES / (name + ".json")).exists():
            with (ROOT / "collection.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    time.sleep(8)
                    continue
                download({"name": name, "url": weather_url(d)})
    run(f"merge-{period}", ["-m", "extract_balanced", period])
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(run, f"{period}-{scale}", ["-m", "balanced_inputs", period, scale], scale=scale)
                for scale in ("355m", "7b")]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    if sys.argv[1] == "setup":
        setup()
    else:
        prepare(sys.argv[1])

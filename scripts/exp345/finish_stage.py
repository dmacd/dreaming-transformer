"""Run the independent data and outcome checks as soon as a dated stage has its inputs."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from dispatch import METHODS, STUDY


def await_files(paths):
    """Wait for the atomic publication receipts, reporting changes in completeness."""
    last = -1
    while True:
        ready = sum(p.is_file() for p in paths)
        if ready != last:
            print(f"{ready}/{len(paths)} required receipts available", flush=True)
            last = ready
        if ready == len(paths):
            return
        time.sleep(15)


def container(script, *args):
    """Run a read-only-code, CPU-limited analysis in the verified environment."""
    cache = Path.home() / "dreaming-transformer-phase0/cache"
    scripts = Path(__file__).resolve().parent
    cmd = [
        "docker",
        "run",
        "--rm",
        "--network=none",
        "--cpus=4",
        "--memory=28g",
        "--cpu-shares=256",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        "HOME=/tmp",
        "-e",
        "TOKENIZERS_PARALLELISM=false",
        "-e",
        "OMP_NUM_THREADS=3",
        "-v",
        f"{cache}:/cache:ro",
        "-v",
        f"{STUDY}:/study",
        "-v",
        f"{scripts}:/scripts:ro",
        "dreaming-transformer:phase0-verified",
        "nice",
        "-n",
        "10",
        "python",
        "-u",
        f"/scripts/{script}",
        *args,
    ]
    subprocess.run(cmd, check=True)


def finish(period):
    """Audit the corpus and probes, then compute the gate or long-run estimates."""
    folder = STUDY / "inputs" / period
    await_files([folder / "stream.json"])
    if not (folder / "corpus-audit.json").exists():
        container("audit.py", f"/study/inputs/{period}")
    await_files([folder / "probes.json"])
    container("audit.py", f"/study/inputs/{period}")
    audit = json.loads((folder / "probe-audit.json").read_text())
    if audit["verified_answers"] != (560 if period == "pilot" else 7200):
        raise ValueError("Probe audit does not cover the complete study")
    arms = ("finetune_nodream",) if period == "pilot" else METHODS
    await_files(
        [STUDY / "runs" / period / f"seed-{s}" / arm / "complete.json" for arm in arms for s in (0, 1)]
    )
    container("fact_results.py", "/study", period)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("period", choices=("pilot", "dated"))
    finish(p.parse_args().period)

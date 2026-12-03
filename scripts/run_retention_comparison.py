"""Run the two-seed Dutch-to-German comparison on the offline eight-GPU node."""

import argparse
import fcntl
import math
from pathlib import Path
import subprocess
import time

from run_7b_pilot import MODEL, PLAIN, REVISION, Pilot, PilotStop, read_json, status, write_json


IMAGE = "sha256:1c00ab0a587ae528d0258a6664952876249f29dfe4c06d45810d21951ea90111"
RATE = 3e-6
SEEDS = (0, 1)
METHODS = ("dream", "plain", "replay")
BUDGET_HOURS = 6
TORCHRUN = [
    "torchrun", "--nnodes=1", "--nproc-per-node=8", "--rdzv-backend=static",
    "--master-addr=127.0.0.1", "--master-port=29500", "-m",
]


def run_job(pilot, name, command):
    remaining = int(pilot.budget - pilot.spent) - 45
    if remaining <= 0:
        raise PilotStop("The six-node-hour comparison budget is exhausted")
    if subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip():
        raise PilotStop("Another process is using the GPUs")
    path = pilot.directory / name
    path.mkdir(parents=True, exist_ok=True)
    status(pilot.directory, f"RUNNING {name}")
    start = time.monotonic()
    code = None
    try:
        with (path / "worker.log").open("a") as log:
            code = subprocess.run([
                *pilot.runtime, "timeout", "--signal=TERM", "--kill-after=30s", f"{remaining}s", *command,
            ], stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    finally:
        pilot.usage.append({"run": name, "seconds": time.monotonic() - start, "exit_code": code})
        write_json(pilot.usage_path, pilot.usage)
    if code:
        raise PilotStop(f"{name} exited with status {code}. See {name}/worker.log")


def acquire(pilot, seed):
    name = f"seed-{seed}/acquire"
    path = pilot.directory / name
    if not (path / "checkpoints/latest.json").is_file():
        if (path / "manifest.json").exists():
            raise PilotStop(f"Unfinished acquisition at {name}. Archive its diagnostics before a fresh attempt.")
        run_job(pilot, name, [
            *TORCHRUN, "dreaming_transformer", "run", "--profile", "pdf", "--device", "cuda",
            "--model", MODEL, "--revision", REVISION, "--arm", PLAIN, "--seed", str(seed),
            "--lr", str(RATE), "--days", "1", "--first-day-domain", "dutch",
            "--data", "/data/novelty-candidates-1/dutch", "--output", f"/pilot/{name}",
            "--generation-batch", "16", "--fp16-dream-generation", "--checkpoint-every", "1",
        ])
    directory = read_json(path / "checkpoints/latest.json")["directory"]
    checkpoint = path / "checkpoints" / directory
    records = read_json(checkpoint / "run.json")["records"]
    if len(list(checkpoint.glob("*.distcp"))) != 8 or not (checkpoint / ".metadata").is_file():
        raise PilotStop(f"Incomplete sharded acquisition checkpoint for seed {seed}")
    gain = records[0]["eval"]["dutch"]["ce"] - records[1]["eval"]["dutch"]["ce"]
    if not math.isfinite(gain) or gain < 0.05:
        raise PilotStop(f"Dutch acquisition for seed {seed} gave {gain:.5f} nats of improvement")
    status(pilot.directory, f"ACQUIRED seed={seed} dutch_gain={gain:.5f}")


def compare(pilot, methods):
    if not (pilot.directory / "data/manifest.json").exists():
        run_job(pilot, "prepare", ["python", "-m", "dreaming_transformer.retention", "prepare", "/pilot/data"])
    for seed in SEEDS:
        for method in methods:
            name = f"seed-{seed}/{method}"
            if not (pilot.directory / name / "result.json").is_file():
                run_job(pilot, name, [
                    *TORCHRUN, "dreaming_transformer.retention", "switch", "/pilot", str(seed), method,
                ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("release", type=Path)
    parser.add_argument("--stage", choices=("acquire", "compare", "all", "interleaved"), default="all")
    args = parser.parse_args()
    root = args.project.resolve()
    directory = root / "retention-switch"
    directory.mkdir(exist_ok=True)
    with (root / "pilot/.pilot-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pilot = Pilot(root, IMAGE, BUDGET_HOURS * 3600, release=args.release.resolve(), directory=directory)
        try:
            for seed in SEEDS:
                acquire(pilot, seed)
            if args.stage == "acquire":
                status(directory, "ACQUISITION_COMPLETE")
            elif args.stage == "interleaved":
                compare(pilot, ("replay_interleaved",))
                status(directory, "COMPLETE_WITH_INTERLEAVED_REPLAY")
            else:
                compare(pilot, METHODS)
                status(directory, "COMPLETE")
        except PilotStop as error:
            status(directory, f"STOPPED {error}")
            return 1
        except Exception as error:
            status(directory, f"FAILED {error}")
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

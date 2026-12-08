"""Run the OSFT development switch and the two single-seed follow-ups serially on snet-cluster."""

from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import subprocess
import time

from run_355m_uniform_replay import DREAM, ORDER, PROJECT, RELEASE, STUDY, check_inputs, gpu
from run_7b_pilot import read_json, status, write_json


def launch(folder: str, script: str, original: dict) -> None:
    """Time the detached worker from Docker launch through exit, with every attempt in its ledger."""
    root = STUDY / folder
    root.mkdir(exist_ok=True)
    ledger = root / "usage.json"
    attempts = read_json(ledger) if ledger.exists() else []
    if attempts and attempts[-1]["exit_code"] == 0:
        return
    if any(row["exit_code"] is None for row in attempts):
        raise RuntimeError(f"An unfinished attempt needs reconciliation in {ledger}")
    prior = sum(row["seconds"] for row in attempts)
    device = gpu()
    package_dir = Path.home() / "dreaming-transformer-economics/inputs/packages"
    mounts = [(RELEASE, "/work"), (PROJECT / "cache", "/cache"),
              (PROJECT / "data/gpt2-medium-colab-rebuilt", "/data"), (DREAM, "/dream"), (ORDER, "/order"),
              (STUDY, "/budget")]
    if folder in ("osft-probe", "osft"):
        mounts.append((package_dir, "/addons"))
    cmd = ["docker", "run", "--rm", "--network", "none", "--gpus", f"device={device}", "--shm-size=2g",
           "--user", f"{os.getuid()}:{os.getgid()}", "-e", "CUDA_DEVICE_ORDER=PCI_BUS_ID",
           "-e", "CUBLAS_WORKSPACE_CONFIG=:4096:8", "-e", "PYTHONPATH=/work/src:/addons",
           "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "OMP_NUM_THREADS=4", "-e", "HF_HOME=/cache",
           "-e", "HF_HUB_OFFLINE=1", "-e", f"PRIOR_SECONDS={prior}", "-e", "WORKER_START",
           *(item for source, dest in mounts for item in ("-v", f"{source}:{dest}:ro")),
           "-v", f"{root}:/result", original["image_id"], "nice", "-n", "10", "python", "-u", f"/work/scripts/{script}.py"]
    write_json(root / "command.json", cmd)
    attempt = {"device": device, "start_utc": datetime.now(timezone.utc).isoformat(), "exit_code": None, "seconds": 0.}
    attempts.append(attempt)
    write_json(ledger, attempts)
    status(STUDY, f"RUNNING {folder}")
    print(f"Detailed measurements in {root}, worker output in {root}/worker.log", flush=True)
    start = time.monotonic()
    with (root / "worker.log").open("a") as log:
        code = subprocess.run(cmd, env={**os.environ, "WORKER_START": str(time.time())}, stdout=log,
                              stderr=subprocess.STDOUT).returncode
    attempt.update(seconds=time.monotonic() - start, exit_code=code, end_utc=datetime.now(timezone.utc).isoformat())
    write_json(ledger, attempts)
    if code:
        raise RuntimeError(f"{folder} exited {code}. See {root}/worker.log")


def run() -> None:
    """Wait for the uniform comparison to release the GPU, then give each method a turn."""
    with (STUDY / ".followup-lock").open("a") as followup, (STUDY / ".uniform-lock").open("a") as uniform:
        fcntl.flock(followup, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print("Queued behind the fixed-fraction worker. Contact with the client is optional.", flush=True)
        fcntl.flock(uniform, fcntl.LOCK_EX)
        original = check_inputs()
        if not (STUDY / "uniform-budget.json").exists():
            raise ValueError("Missing frozen GPU-time reference")
        failures = []
        for folder, script in (("osft-probe", "probe_355m_osft"), ("demand_replay", "run_355m_demand"),
                               ("osft", "run_355m_osft")):
            try:
                launch(folder, script, original)
            except Exception as exc:
                failures.append(str(exc))
                print(str(exc), flush=True)
        if failures:
            raise RuntimeError(". ".join(failures))
        if [r["night"] for r in read_json(STUDY / "osft/records.json")] != list(range(39)):
            raise ValueError("Missing OSFT daily measurements")
        status(STUDY, "COMPLETE 355M OSFT development probe, 38-day streaming Replay on Demand and 38-day OSFT")


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        status(STUDY, f"STOPPED {exc}")
        raise

"""Dispatch independent study conditions onto distinct available L40S devices."""

import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time


STUDY = Path(os.environ.get("DREAMING_STUDY_ROOT", "/data/dreaming-gpt2-exp345"))
METHODS = (
    "finetune_free",
    "finetune_nodream",
    "day_whole_morning_evening_once",
    "day_whole_ema_rolling",
    "replay_stored",
)


def free_devices(min_free_mib=25_000):
    """Exclude GPUs occupied by this campaign, including during checkpoint I/O."""
    list_workers = ["docker", "ps", "-q", "--filter", "name=gpt345-"]
    names = subprocess.check_output(list_workers, text=True).split()
    reserved = set()
    if names:
        try:
            containers = subprocess.check_output(["docker", "inspect", *names])
        except subprocess.CalledProcessError:
            running = subprocess.check_output(list_workers, text=True).split()
            if set(names).issubset(running):
                raise
            # An auto-removed worker finished between ps and inspect. Reserve
            # nothing on this poll and let the dispatcher take a fresh inventory.
            return []
        for container in json.loads(containers):
            for req in container["HostConfig"].get("DeviceRequests") or []:
                reserved.update(req.get("DeviceIDs") or [])
    for file in (STUDY / "control").glob("gpu-*.pid"):
        if Path("/proc", file.read_text().strip()).is_dir():
            reserved.add(file.stem[4:])
    info = Path("/proc/meminfo").read_text().splitlines()
    if int(next(row.split()[1] for row in info if row.startswith("MemAvailable:"))) <= 2 * 1024**2:
        return []
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    )
    devices = []
    for row in output.splitlines():
        index, uuid, free, usage = (x.strip() for x in row.split(","))
        if index not in reserved and uuid not in reserved and int(free) >= min_free_mib and int(usage) < 30:
            devices.append(index)
    return devices


def dispatch(stage, release):
    """Keep one trial per available card and record worker failures for recovery."""
    stream = "core" if stage == "controls" else stage
    arms = {"controls": ("replay_stored", "once_nodream"), "pilot": ("finetune_nodream",), "dated": METHODS}[
        stage
    ]
    if stage == "dated":
        gate = json.loads((STUDY / "results/pilot/gate.json").read_text())
        if not gate["passed"] or not (STUDY / "results/pilot/projected-cost.json").is_file():
            raise ValueError("The 180-day study requires a passing pilot and published cost projection")
    if stage in ("pilot", "dated"):
        inputs = STUDY / "inputs" / stage
        receipt = inputs / "probe-audit.json"
        while not receipt.is_file():
            time.sleep(10)
        audit = json.loads(receipt.read_text())
        if (
            audit["verified_answers"] != (560 if stage == "pilot" else 7200)
            or audit["probe_sha256"] != sha256((inputs / "probes.jsonl.gz").read_bytes()).hexdigest()
            or audit["manifest_sha256"] != sha256((inputs / "stream.json").read_bytes()).hexdigest()
        ):
            raise ValueError("Dated training requires the complete independently audited probe bank")
    jobs = [
        (arm, seed)
        for seed in (0, 1)
        for arm in arms
        if not (STUDY / "runs" / stream / f"seed-{seed}" / arm / "complete.json").exists()
    ]
    script = str(release / "scripts/experiment345_worker.py")
    run_fits(stream, jobs, lambda arm, seed, gpu: [script, stream, arm, str(seed), gpu])


def run_fits(stream, jobs, command):
    """Reserve one GPU for each worker and join the completed fit receipts on restart."""
    total = len(jobs)
    workers, failures = {}, []
    start = time.monotonic()
    while jobs or workers:
        for proc, key in list(workers.items()):
            code = proc.poll()
            if code is not None:
                if code:
                    failures.append(key)
                del workers[proc]
        # A replacement dispatcher can join a campaign with completed and in-flight jobs.
        ready = []
        for arm, seed in list(jobs):
            folder = STUDY / "runs" / stream / f"seed-{seed}" / arm
            if (folder / "complete.json").exists():
                jobs.remove((arm, seed))
                continue
            worker_lock = folder / ".worker.lock"
            if worker_lock.exists():
                with worker_lock.open("a") as current:
                    try:
                        fcntl.flock(current, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
            ready.append((arm, seed))
        with (STUDY / "control/gpu-launch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for gpu, (arm, seed) in zip(free_devices() if ready else (), ready):
                jobs.remove((arm, seed))
                with (STUDY / "control" / f"{stream}-{seed}-{arm}.log").open("a") as log:
                    proc = subprocess.Popen(
                        [
                            "nice",
                            "-n",
                            "10",
                            sys.executable,
                            "-u",
                            *command(arm, seed, gpu),
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                (STUDY / "control" / f"gpu-{gpu}.pid").write_text(str(proc.pid))
                workers[proc] = (arm, seed)
                print(f"Started {arm} seed {seed} on GPU {gpu}", flush=True)
        done = total - len(jobs) - len(workers)
        elapsed = time.monotonic() - start
        print(
            f"{stream} [{done}/{total}] {len(workers)} running, {len(jobs)} queued,"
            f" ETA {round(elapsed / done * (total - done) / 60, 1) if done else 'pending'} min",
            flush=True,
        )
        if jobs or workers:
            time.sleep(20)
    if failures:
        raise RuntimeError(f"Failed {stream} workers: {failures}")


if __name__ == "__main__":
    dispatch(sys.argv[1], Path(sys.argv[2]).resolve())

"""Run one low-priority worker in the pinned experiment image on snet-cluster."""

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

RELEASE = Path(__file__).resolve().parents[1]
SETTINGS = json.loads((RELEASE / "src/economics/citb/pilot.json").read_text())
RESULTS = Path(os.environ.get("CITB_ROOT", RELEASE.parent / "run"))
CACHE = Path.home() / "dreaming-transformer-phase0/cache"
FLOOR_KIB = 2 * 1024 * 1024


def available_kib():
    """Read the kernel estimate of RAM available to new allocations."""
    return int(
        next(
            line.split()[1]
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:")
        )
    )


def run(device, args):
    """Wait for a free device, run a low-priority worker and record its physical occupation time."""
    jobs = RESULTS / "jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    locks = Path(os.environ.get("CITB_DEVICE_LOCKS", jobs))
    with (locks / f"device-{device}.lock").open("a") as lock:
        if device != "cpu":
            fcntl.flock(lock, fcntl.LOCK_EX)
        while True:
            gpu = []
            if device != "cpu":
                gpu = [
                    int(x)
                    for x in subprocess.check_output(
                        [
                            "nvidia-smi",
                            "-i",
                            str(device),
                            "--query-gpu=memory.free,utilization.gpu",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                    )
                    .strip()
                    .split(",")
                ]
            if available_kib() > FLOOR_KIB and (not gpu or (gpu[0] >= 8192 and gpu[1] < 50)):
                break
            time.sleep(15)
        start = time.time()
        tag = f"citb-{device}-{uuid.uuid4().hex[:10]}"
        record = dict(
            args=args, device=device, start=start, inventory=gpu, host_available_kib=available_kib()
        )
        base = jobs / ("-".join(args) + "-" + tag)
        command = [
            "docker",
            "run",
            "--rm",
            "--name",
            tag,
            "--network",
            "none",
            "--cpus=4",
            "--shm-size=2g",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "-e",
            "PYTHONPATH=/work/src:/result/packages",
            "-e",
            "CITB_ROOT=/result",
            "-e",
            "HF_HOME=/cache",
            "-e",
            "HF_HUB_OFFLINE=1",
            "-e",
            "OMP_NUM_THREADS=2",
            "-e",
            "TOKENIZERS_PARALLELISM=false",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "CUBLAS_WORKSPACE_CONFIG=:4096:8",
            "-v",
            f"{RELEASE}:/work:ro",
            "-v",
            f"{CACHE}:/cache:ro",
            "-v",
            f"{RESULTS}:/result",
            "-w",
            "/work",
        ]
        if device != "cpu":
            command.extend(["--gpus", f"device={device}"])
        command.extend([SETTINGS["image"], "nice", "-n", "10", "python", "-u", "-m", "economics.citb", *args])
        with base.with_suffix(".log").open("w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            while process.poll() is None:
                if available_kib() < FLOOR_KIB:
                    subprocess.run(["docker", "stop", "-t", "5", tag], stdout=log, stderr=log)
                    record["reason"] = "host RAM floor"
                    break
                time.sleep(1)
            record.update(status=process.wait(), seconds=time.time() - start, end=time.time())
        base.with_suffix(".json").write_text(json.dumps(record))
        if record["status"]:
            raise RuntimeError(f"{args} failed: {base.with_suffix('.log').read_text()[-2500:]}")
        return record


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:])

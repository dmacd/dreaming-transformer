"""Allocate independent probe-generation and checkpoint jobs; record time and resume completed tasks."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from dispatch import STUDY, free_devices
from isolated_grade import grade


PHASE0 = Path.home() / "dreaming-transformer-phase0"
SCRIPTS = Path(__file__).resolve().parent
CORE = (
    "finetune_free",
    "finetune_nodream",
    "day_whole_morning_evening_dawn",
    "day_whole_morning_evening_once",
    "day_whole_ema_2day",
)


def job(kind, key, gpu):
    group, seed, arm, night = key
    scripts = STUDY / "releases/evaluation-v2/scripts/exp345" if kind == "capabilities" else SCRIPTS
    image = subprocess.check_output(
        ["docker", "image", "inspect", "--format={{.Id}}", "dreaming-transformer:phase0-verified"], text=True
    ).strip()
    common = [
        "docker",
        "run",
        "--rm",
        "--name",
        f"gpt345-{kind}-{group}-{seed}-{arm}-{night}",
        "--network=none",
        "--gpus",
        f"device={gpu}",
        "--cpus=4",
        "--cpu-shares=256",
        "--memory=38g",
        "--shm-size=2g",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        "HOME=/tmp",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        "HF_DATASETS_OFFLINE=1",
        "-e",
        "TOKENIZERS_PARALLELISM=false",
        "-e",
        "HF_HOME=/hf",
        "-e",
        "OMP_NUM_THREADS=3",
        "-v",
        f"{scripts}:/scripts:ro",
        "-v",
        f"{PHASE0}/cache:/cache:ro",
        "-v",
        f"{STUDY}/inputs/hf:/hf:ro",
    ]
    if kind == "questions":
        output = STUDY / "inputs" / group
        commands = [
            *common,
            "-v",
            f"{output}:/period",
            image,
            "nice",
            "-n",
            "10",
            "python",
            "-u",
            "/scripts/questions.py",
            "/period",
        ]
    else:
        directory = STUDY / "runs" / group / f"seed-{seed}" / arm / "snapshots"
        weights = directory / json.loads((directory / "index.json").read_text())[str(night)]
        records = directory.parent / "records.json"
        while not records.exists() or json.loads(records.read_text())[-1]["night"] < night:
            time.sleep(2)
        output = STUDY / "results/capabilities" / group / f"seed-{seed}" / arm / f"night-{night:04d}"
        output.mkdir(parents=True, exist_ok=True)
        commands = [
            *common,
            "-v",
            f"{STUDY}/evalenv:/study/evalenv:ro",
            "-v",
            f"{weights}:/weights/{weights.name}:ro",
            "-v",
            f"{STUDY}/inputs/capabilities:/bank:ro",
            "-v",
            f"{PHASE0}/data/gpt2-medium-colab-rebuilt/windows.safetensors:/reference/windows.safetensors:ro",
            "-v",
            f"{directory.parent}/records.json:/reference/records.json:ro",
            "-v",
            f"{output}:/result",
            image,
            "nice",
            "-n",
            "10",
            "/study/evalenv/bin/python",
            "-u",
            "/scripts/capabilities.py",
            f"/weights/{weights.name}",
            "/bank",
            "/result",
        ]
        if group in ("dated", "standard-dated", "matched-dated"):
            commands.append("--reduced")
    start = time.monotonic()
    with (output / f"{kind}.log").open("a") as log:
        proc = subprocess.run(commands, stdout=log, stderr=subprocess.STDOUT)
    with (output / f"{kind}-attempts.jsonl").open("a") as f:
        print(
            json.dumps(
                {
                    "elapsed": time.monotonic() - start,
                    "gpu": gpu,
                    "exit_code": proc.returncode,
                    "command": commands,
                }
            ),
            file=f,
        )
    proc.check_returncode()
    if kind == "capabilities":
        with (STUDY / "control/gpu-launch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            reservation = STUDY / "control" / f"gpu-{gpu}.pid"
            if reservation.exists() and reservation.read_text() == str(os.getpid()):
                reservation.unlink()
        grade(output)
        (output / "complete.json").write_text(
            json.dumps({"group": group, "seed": seed, "arm": arm, "night": night}) + "\n"
        )


def run_queue(kind, group, keys=None):
    if keys is not None:
        keys = list(keys)
    elif kind == "questions":
        keys = [(group, 0, "qwen", 0)]
    elif group == "core":
        keys = [(group, 0, CORE[0], 0)] + [(group, 0, arm, n) for n in (12, 26, 38) for arm in CORE]
    else:
        from dispatch import METHODS

        keys = [(group, s, a, n) for n in range(30, 181, 30) for s in (0, 1) for a in METHODS]
    jobs, failed = {}, []
    while keys or jobs:
        for p, key in list(jobs.items()):
            code = p.poll()
            if code is not None:
                if code:
                    failed.append(key)
                del jobs[p]
        ready = []
        for key in list(keys):
            group, seed, arm, night = key
            if kind == "questions":
                folder = STUDY / "inputs" / group
                exists = (folder / "probes.json").exists()
                ok = (folder / "stream.json").is_file()
            else:
                out = STUDY / "results/capabilities" / group / f"seed-{seed}" / arm / f"night-{night:04d}"
                exists = (out / "complete.json").exists()
                index = STUDY / "runs" / group / f"seed-{seed}" / arm / "snapshots/index.json"
                ok = (
                    index.exists()
                    and str(night) in json.loads(index.read_text())
                    and len(list((STUDY / "inputs/capabilities").glob("*.json"))) == 66
                )
            if exists:
                keys.remove(key)
            elif ok:
                ready.append(key)
        if ready:
            with (STUDY / "control/gpu-launch.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                for gpu, key in zip(free_devices(), ready):
                    with (STUDY / "control" / f"{kind}-{key[0]}.log").open("a") as log:
                        p = subprocess.Popen(
                            [
                                "nice",
                                "-n",
                                "10",
                                sys.executable,
                                str(Path(__file__).resolve()),
                                "job",
                                kind,
                                *map(str, key),
                                gpu,
                            ],
                            stdout=log,
                            stderr=subprocess.STDOUT,
                        )
                    (STUDY / "control" / f"gpu-{gpu}.pid").write_text(str(p.pid))
                    keys.remove(key)
                    jobs[p] = key
                    print(f"{kind} {key} on GPU {gpu}", flush=True)
        if keys or jobs:
            time.sleep(3 if kind == "questions" else 10)
    if failed:
        raise RuntimeError(f"Failed {kind}: {failed}")


if __name__ == "__main__":
    if sys.argv[1] == "job":
        kind, group, seed, arm, night, gpu = sys.argv[2:]
        job(kind, (group, int(seed), arm, int(night)), gpu)
    else:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("kind", choices=("questions", "capabilities"))
        p.add_argument("group", choices=("core", "pilot", "dated"))
        a = p.parse_args()
        run_queue(a.kind, a.group)

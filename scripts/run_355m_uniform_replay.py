"""Calibrate and run uniform replay against the archived Run 31 GPT-2 medium dreamer."""

from bisect import bisect_left
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import mean
import subprocess
import sys
import time

from run_7b_pilot import read_json, status, write_json

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE / "src"))
from dreaming_transformer.schedule import EXPERIMENT1_REPLAY_PPM, replay_batch_count

PROJECT = Path.home() / "dreaming-transformer-phase0"
STUDY = PROJECT / "runs/experiment1-355m"
DREAM = PROJECT / "runs/colab-phase0/gpt2-medium/finetune_free"
ORDER = PROJECT / "runs/experiment2-355m/tau-776/seed-0/batches"
ARRIVAL_HASH = "374d866d41d8d655060dab1a5eb3f2cac643a48a6a6a87e0fd7a0382665dd772"
REFERENCE_CLOCK = {
    "container": "b217143d1626b776130a8f3f5e98c9f420e62f79defe0e54ae2cade6777d3bc7",
    "launch_log_created_utc": "2026-11-18T01:04:05.684795+00:00",
    "container_deleted_utc": "2026-11-18T02:04:50.265081+00:00",
}
CALIBRATION_DAYS = 6
DAYS = 38
ARRIVALS = 38


def gpu():
    """Choose a free L40S with capacity for the measured GPT-2 medium workload."""
    required_mib = math.ceil(max(r["peak_reserved_gb"] for r in read_json(DREAM / "records.json")[1:]) * 1e9 / 2**20)
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name,memory.free,utilization.gpu",
                                      "--format=csv,noheader,nounits"], text=True)
    devices = [tuple(field.strip() for field in line.split(",")) for line in output.splitlines()]
    candidates = sorted((int(util), -int(free), uuid) for uuid, name, free, util in devices
                        if "L40S" in name and int(free) >= required_mib and int(util) < 30)
    if not candidates:
        raise RuntimeError("No L40S currently has capacity for this run")
    return candidates[0][-1]


def replay_total(ppm: int, days: int = DAYS) -> int:
    return sum(replay_batch_count(n, ppm) for n in range(days * ARRIVALS))


def check_inputs() -> dict:
    """Verify the frozen passage order, input hashes, and archived baseline measurements."""
    original = read_json(DREAM / "manifest.json")
    order_manifest = read_json(ORDER.parent / "manifest.json")
    shared = ("model", "revision", "data_hashes", "profile", "precision", "world_size")
    if (original["arm"] != "finetune_free" or any(original[k] != order_manifest[k] for k in shared)
            or any(m["options"]["seed"] != 0 for m in (original, order_manifest))):
        raise ValueError("The saved training passages do not belong to the archived seed-0 input")
    digest = hashlib.sha256()
    seen = set()
    for n in range(1, DAYS + 1):
        trace = read_json(ORDER / f"night-{n:04d}.json")
        windows = trace["current_windows"]
        seen.update(map(tuple, windows))
        if trace["night"] != n or len(windows) != 608:
            raise ValueError(f"Wrong archived arrival count on day {n}")
        digest.update(json.dumps(windows, separators=(",", ":")).encode() + b"\n")
    if len(seen) != 23_104 or digest.hexdigest() != ARRIVAL_HASH:
        raise ValueError("The 355M input order or coverage changed")
    if [r["night"] for r in read_json(DREAM / "records.json")] != list(range(DAYS + 1)):
        raise ValueError("The archived dreaming run is incomplete")
    return original


def worker(name: str, days: int, ppm: int, original: dict, device: str) -> None:
    """Time the worker from launch through exit and preserve all attempts for compute accounting."""
    root = STUDY / name
    root.mkdir(exist_ok=True)
    ledger = root / "usage.json"
    attempts = read_json(ledger) if ledger.exists() else []
    if attempts and attempts[-1]["exit_code"] == 0:
        if read_json(root / "records.json")[-1]["night"] != days:
            raise ValueError("A successful worker ledger has an incomplete result")
        return
    cmd = ["docker", "run", "--rm", "--network", "none", "--gpus", f"device={device}",
           "--shm-size=2g", "--user", f"{os.getuid()}:{os.getgid()}", "-e", "CUDA_DEVICE_ORDER=PCI_BUS_ID",
           "-e", "PYTHONPATH=/work/src", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "OMP_NUM_THREADS=4",
           "-e", "HF_HOME=/cache", "-e", "HF_HUB_OFFLINE=1", "-e", f"DREAMING_IMAGE_ID={original['image_id']}",
           "-v", f"{RELEASE}:/work:ro", "-v", f"{PROJECT}/cache:/cache:ro",
           "-v", f"{PROJECT}/data/gpt2-medium-colab-rebuilt:/data:ro", "-v", f"{ORDER}:/order:ro",
           "-v", f"{root}:/result", original["image_id"], "nice", "-n", "10", "python", "-u", "-m",
           "dreaming_transformer", "run", "--arm", "uniform_replay", "--profile", "colab", "--seed", "0",
           "--device", "cuda", "--model", original["model"], "--revision", original["revision"],
           "--lr", str(original["options"]["learning_rate"]), "--replay-ppm", str(ppm), "--reference-batches",
           "/order", "--days", str(days), "--checkpoint-every", "6", "--record-batches", "--data", "/data",
           "--output", "/result"]
    if (root / "checkpoints/latest.json").exists():
        cmd.append("--resume")
    elif (root / "manifest.json").exists():
        raise RuntimeError(f"Previous attempt in {root} has no checkpoint, preserve its evidence before retrying")
    write_json(root / "command.json", cmd)
    attempt = {"started_utc": datetime.now(timezone.utc).isoformat(), "device": device, "seconds": 0.,
               "exit_code": None, "day_finished_seconds": {}}
    attempts.append(attempt)
    write_json(ledger, attempts)
    start = time.monotonic()
    budget = read_json(STUDY / "uniform-budget.json") if name == "uniform_replay" else None
    with (root / "worker.log").open("a") as log, subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line)
            log.flush()
            stamp = time.monotonic() - start
            match = re.match(r"night (\d+) ", line)
            if "beginning after night " in line:
                attempt["base_finished_seconds"] = stamp
            if match:
                day = int(match.group(1))
                attempt["day_finished_seconds"][str(day)] = stamp
                due = days * ARRIVALS + replay_total(ppm, days)
                done = day * ARRIVALS + replay_total(ppm, day)
                if budget:
                    measured = read_json(root / "records.json")[1:]
                    update_seconds = sum(r["day"]["t_text"] for r in measured) / done
                    daily_overhead = (budget["projected_overhead_seconds"] - attempt["base_finished_seconds"]) / days
                    eta = (due - done) * update_seconds + (days - day) * daily_overhead
                else:
                    eta = stamp * (due / done - 1)
                print(f"{name} [{'#' * (20 * day // days):<20}] day {day}/{days}, roughly {eta/60:.1f} minutes left", flush=True)
            if match or "beginning after night " in line:
                attempt["seconds"] = stamp
                write_json(ledger, attempts)
        code = process.wait()
    attempt.update(seconds=time.monotonic() - start, exit_code=code, ended_utc=datetime.now(timezone.utc).isoformat())
    write_json(ledger, attempts)
    if code:
        raise RuntimeError(f"{name} exited {code}. See {root}/worker.log")


def calibrate(target: float) -> dict:
    """Use measured update, setup, evaluation and checkpoint times to freeze a historical fraction."""
    path = STUDY / "calibration"
    attempts = read_json(path / "usage.json")
    if len(attempts) != 1 or attempts[0]["exit_code"] != 0:
        raise ValueError("Timing calibration requires one complete, uninterrupted sample")
    clock = attempts[0]
    rows = read_json(path / "records.json")[1:]
    text_seconds = [r["day"]["t_text"] for r in rows]
    ends = [clock["base_finished_seconds"], *(clock["day_finished_seconds"][str(r["night"])] for r in rows)]
    per_update = sum(text_seconds) / sum(r["text_batches"] + r["replay_batches"] for r in rows)
    overhead = [b-a-t for a, b, t in zip(ends[:-1], ends[1:], text_seconds, strict=True)]
    overhead_seconds = ends[0] + clock["seconds"] - ends[-1] + 32 * mean(overhead[:-1]) + 6 * overhead[-1]
    wanted = (target - overhead_seconds) / per_update - DAYS * ARRIVALS
    if not 0 < wanted < replay_total(1_000_000):
        raise ValueError("The replay budget cannot fit the arrival and evaluation costs")
    upper = bisect_left(range(1_000_001), wanted, key=replay_total)
    ppm = min((upper - 1, upper), key=lambda rate: abs(replay_total(rate) - wanted))
    return {"target_clock": REFERENCE_CLOCK, "target_seconds": target, "calibration_seconds": clock["seconds"],
            "update_seconds": per_update, "projected_overhead_seconds": overhead_seconds, "replay_ppm": ppm,
            "fresh_updates": DAYS * ARRIVALS, "replay_updates": replay_total(ppm),
            "predicted_seconds": overhead_seconds + (DAYS * ARRIVALS + replay_total(ppm)) * per_update,
            "arrival_sha256": ARRIVAL_HASH}


def run() -> None:
    """Carry the frozen calibration and seed-0 run through completion without a client connection."""
    data = check_inputs()
    start, end = (datetime.fromisoformat(REFERENCE_CLOCK[k]) for k in ("launch_log_created_utc", "container_deleted_utc"))
    target = (end - start).total_seconds()
    device = gpu()
    frozen = STUDY / "uniform-budget.json"
    if not frozen.exists():
        status(STUDY, "CALIBRATING six days of text updates and the regular checkpoint")
        worker("calibration", CALIBRATION_DAYS, EXPERIMENT1_REPLAY_PPM, data, device)
        write_json(frozen, calibrate(target))
    budget = read_json(frozen)
    if budget != calibrate(target):
        raise ValueError("Frozen budget differs from the calibration ledger")
    status(STUDY, f"RUNNING seed-0 uniform replay, {budget['replay_updates']} historical updates")
    worker("uniform_replay", DAYS, budget["replay_ppm"], data, device)
    result = read_json(STUDY / "uniform_replay/records.json")
    history = read_json(DREAM / "records.json")
    if result[0]["eval"] != history[0]["eval"] or sum(r["replay_batches"] for r in result[1:]) != budget["replay_updates"]:
        raise ValueError("Base predictions or total replay updates differ")
    if [r["night"] for r in result] != list(range(DAYS + 1)) or not all(
            math.isfinite(v["ce"]) for r in result for v in r["eval"].values()):
        raise ValueError("Incomplete daily scores")
    status(STUDY, "COMPLETE uniform replay through day 38")


if __name__ == "__main__":
    STUDY.mkdir(exist_ok=True)
    with (STUDY / ".uniform-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run()
        except Exception as exc:
            status(STUDY, f"STOPPED {exc}")
            raise

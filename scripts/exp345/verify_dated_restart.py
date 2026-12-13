"""Verify a real 355M factual restart against the already completed uninterrupted pilot."""

import csv
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time

from dispatch import STUDY, free_devices
from export import package


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def step_rows(path, last_night=3):
    with path.open() as file:
        rows = csv.reader(file)
        next(rows)
        return [row for row in rows if int(row[0]) <= last_night]


def verify(root, release):
    reference = root / "runs/pilot/seed-1/finetune_nodream"
    run = root / "runs/restart-validation/seed-1/finetune_nodream"
    run.mkdir(parents=True, exist_ok=True)
    command = json.loads((reference / "attempts.jsonl").read_text().splitlines()[-1])["command"]
    command[command.index("--name") + 1] = "gpt345-restart-validation"
    command[command.index(str(reference) + ":/result")] = str(run) + ":/result"
    work = next(i for i, arg in enumerate(command) if arg.endswith(":/work:ro"))
    command[work] = str(release) + ":/work:ro"
    command.append("--record-finite-spikes")
    while True:
        with (root / "control/gpu-launch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            available = free_devices()
            if available:
                gpu = available[0]
                reservation = root / "control" / f"gpu-{gpu}.pid"
                reservation.write_text(str(os.getpid()))
                break
        time.sleep(2)
    command[command.index("--gpus") + 1] = f"device={gpu}"
    try:
        for night in (2, 3):
            receipt = run / f"finished-{night}.json"
            if receipt.is_file():
                continue
            cmd = [*command, "--until-night", str(night)]
            if night == 3:
                cmd.append("--resume")
            started = time.monotonic()
            with (run / "validation.log").open("a") as log:
                job = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
            attempt = {"seconds": time.monotonic() - started, "gpu": gpu, "exit_code": job.returncode,
                       "command": cmd, "release": str(release)}
            with (run / "attempts.jsonl").open("a") as file:
                print(json.dumps(attempt), file=file)
            job.check_returncode()
            receipt.write_text(json.dumps({"through_night": night}) + "\n")
    finally:
        if reservation.read_text() == str(os.getpid()):
            reservation.unlink()
    names = ["facts/base-0000.jsonl.gz"]
    for night in (1, 2, 3):
        names.extend([f"batches/night-{night:04d}.json", f"facts/pre-{night:04d}.jsonl.gz",
                      f"facts/night-{night:04d}.jsonl.gz"])
    hashes = {name: digest(run / name) for name in names}
    if any(digest(reference / name) != value for name, value in hashes.items()):
        raise ValueError("A real factual score or minibatch differed after restart")
    rows = json.loads((run / "records.json").read_text())
    original = json.loads((reference / "records.json").read_text())[:4]
    if len(rows) != 4 or any(r["eval"] != s["eval"] for r, s in zip(rows, original, strict=True)):
        raise ValueError("A 355M held-out loss differed after restart")
    steps = step_rows(run / "steps-from-0001.csv") + step_rows(run / "steps-from-0003.csv")
    if steps != step_rows(reference / "steps-from-0001.csv"):
        raise ValueError("A 355M optimizer-step loss or gradient norm differed after restart")
    receipt = {
        "reference": str(reference.relative_to(root)), "release": release.name, "seed": 1,
        "restart_after_night": 2, "verified_through_night": 3, "identical_optimizer_steps": len(steps),
        "identical_heldout_bank_evaluations": sum(len(r["eval"]) for r in rows),
        "identical_factual_item_scores": 560 + 3 * 40 + (40 + 80 + 120),
        "matching_files": hashes,
    }
    (run / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n")
    folder = root / "export/restart-validation"
    files = [p for p in run.rglob("*") if "checkpoints" not in p.parts and p.is_file()]
    entry = package(folder / "actual-355m-restart.tar.gz", run, files)
    (folder / "archives.json").write_text(json.dumps([entry], indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    verify(STUDY, STUDY / "releases/dated-v5")

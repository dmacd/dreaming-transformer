"""Run and account for the 38-day seed-0 replay control on the Experiment 1 server."""

from datetime import timedelta
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from experiment1_progress import bar
from run_7b_pilot import NIGHT, Pilot, read_json, status, write_json
from run_experiment1 import IMAGE, now, recovery_owner, worker_command


NAME = "seed-0/uniform_replay"
REFERENCE = f"seed-0/{NIGHT}"
FROZEN_ARRIVALS = "86b4d78326dc1a07bf842711d7b32d7602be2227b4f7e2e2ceaffb33b737f255"
WINDOWS_SHA256 = "4e0831ed17b419e79ad5349dd4e97823cdd1da0dcf84ec2544631d601d7db5de"
TOTAL_STEPS = 15_751


def check_reference(reference: Path) -> None:
    """Check the input tensor file and the admitted passage sequence against the local design."""
    if hashlib.sha256((reference / "data/windows.safetensors").read_bytes()).hexdigest() != WINDOWS_SHA256:
        raise ValueError("The token bundle differs from the archived experiment")
    digest = hashlib.sha256()
    unique = set()
    for day in range(1, 39):
        trace = read_json(reference / REFERENCE / f"batches/night-{day:04d}.json")
        ids = trace["current_windows"]
        if trace["night"] != day or len(ids) != 608:
            raise ValueError(f"Incomplete source trace on day {day}")
        unique.update(map(tuple, ids))
        digest.update(json.dumps(ids, separators=(",", ":")).encode() + b"\n")
    if digest.hexdigest() != FROZEN_ARRIVALS or len(unique) != 23_104:
        raise ValueError("Reference passage order or coverage changed")


def train(pilot: Pilot, reference: Path) -> None:
    """Charge every worker attempt from container launch to exit and publish progress offline."""
    path = pilot.directory / NAME
    path.mkdir(parents=True, exist_ok=True)
    (pilot.directory / "recovery").mkdir(exist_ok=True)
    records = path / "records.json"
    if records.exists() and read_json(records)[-1]["night"] == 38 and pilot.usage and pilot.usage[-1]["exit_code"] == 0:
        return
    resume = recovery_owner(pilot.directory) == f"/pilot/{NAME}"
    if not resume and (path / "manifest.json").exists():
        backup = pilot.directory / "attempts" / str(time.time_ns())
        backup.parent.mkdir(exist_ok=True)
        path.rename(backup)
        path.mkdir()
    command = [*pilot.runtime[:-1], "-v", f"{reference}:/reference:ro",
               "-v", f"{reference / 'data'}:/pilot/data:ro", IMAGE, "nice", "-n", "8",
               *worker_command(NAME, "uniform_replay", 0, resume), "--reference-batches", f"/reference/{REFERENCE}/batches"]
    write_json(pilot.directory / "command.json", command)
    status(pilot.directory, f"RUNNING {NAME} {'from checkpoint' if resume else 'from base'}")
    entry = {"run": NAME, "started_at": now(), "seconds": 0.0, "exit_code": None}
    pilot.usage.append(entry)
    write_json(pilot.usage_path, pilot.usage)
    historical = read_json(reference / "seed-0/finetune_nodream/records.json")[1:]
    step_seconds = sum(r["day"]["t_text"] for r in historical) / sum(r["text_batches"] for r in historical)
    plain_job = next(r for r in read_json(reference / "usage.json") if r["run"] == "seed-0/finetune_nodream")
    overhead = (plain_job["seconds"] - sum(r["day"]["t_text"] for r in historical)) / 38
    completed = 0
    if resume:
        slot = pilot.directory / "recovery/checkpoints"
        checkpoint = slot / read_json(slot / "latest.json")["directory"]
        completed = read_json(checkpoint / "run.json")["records"][-1]["night"]
    first = completed + 1
    previous = sum(38 + sum((13_734 * j + 500_000) // 1_000_000 for j in range(38 * d, 38 * (d + 1)))
                   for d in range(completed))
    steps = path / f"steps-from-{first:04d}.csv"
    with (path / "worker.log").open("a") as log:
        start = time.monotonic()
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        while True:
            try:
                process.wait(timeout=60)
                break
            except subprocess.TimeoutExpired:
                entry["seconds"] = time.monotonic() - start
                write_json(pilot.usage_path, pilot.usage)
                completed = read_json(records)[-1]["night"] if records.is_file() else 0
                done = previous + (max(0, steps.read_bytes().count(b"\n") - 1) if steps.is_file() else 0)
                eta = max(0, (TOTAL_STEPS - done) * step_seconds + (38 - completed) * overhead)
                print(f"{bar(done, TOTAL_STEPS)} {done:,}/{TOTAL_STEPS:,} updates | {completed}/38 days scored | "
                      f"estimated remaining {timedelta(seconds=round(eta))}", flush=True)
        entry.update(seconds=time.monotonic() - start, ended_at=now(), exit_code=process.returncode)
        write_json(pilot.usage_path, pilot.usage)
        if process.returncode:
            raise RuntimeError(f"Replay worker exited {process.returncode}. See {path}/worker.log")


def run(project: Path, release: Path, study: Path) -> None:
    """Keep training, verification and report generation on the host after SSH disconnects."""
    reference = project / "experiment1"
    check_reference(reference)
    campaign = {"release": release.name, "image": IMAGE, "fraction": 0.013734, "fresh_updates": 1444,
                "replay_updates": 14307, "arrivals_sha256": FROZEN_ARRIVALS, "windows_sha256": WINDOWS_SHA256}
    receipt = study / "campaign.json"
    if receipt.exists() and read_json(receipt) != campaign:
        raise ValueError("Replay release or campaign settings differ from the existing run")
    write_json(receipt, campaign)
    pilot = Pilot(project, IMAGE, float("inf"), release=release, directory=study)
    train(pilot, reference)
    status(study, "SCORING final losses and learning curves")
    subprocess.run(["docker", "run", "--rm", "--network", "none", "--user", f"{study.stat().st_uid}:{study.stat().st_gid}",
                    "-e", "PYTHONPATH=/release/src:/report-libs", "-e", "MPLCONFIGDIR=/tmp/matplotlib",
                    "-e", "PYTHONDONTWRITEBYTECODE=1", "-v", f"{study}:/pilot", "-v", f"{reference}:/reference:ro",
                    "-v", f"{release}:/release:ro", "-v", f"{reference / 'report-libs'}:/report-libs:ro",
                    IMAGE, "nice", "-n", "8", "python", "/release/scripts/report_uniform_replay.py",
                    "/reference", "/pilot"], check=True)
    status(study, "COMPLETE 38-day uniform replay and dreaming comparison")


if __name__ == "__main__":
    project = Path(sys.argv[1]).resolve()
    release = Path(__file__).resolve().parents[1]
    study = project / "experiment1-uniform-replay"
    study.mkdir(exist_ok=True)
    with (project / "pilot/.pilot-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(project, release, study)
        except Exception as error:
            status(study, f"STOPPED {type(error).__name__} {error}")
            raise

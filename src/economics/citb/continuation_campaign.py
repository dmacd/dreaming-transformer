"""Run the optimizer comparison and the authorized long stream without writing to the original pilot."""

from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
from queue import Empty, Queue
import shutil
import subprocess
import sys
from time import time

from .campaign import record_release
from .continuation import candidate_folder, register, registration
from .files import ROOT, digest, file_hash, read, save


def import_pilot(pilot):
    if (
        ROOT == pilot
        or (ROOT / "complete.json").exists()
        and not (ROOT / "continuation-registration.json").exists()
    ):
        raise ValueError("Use a separate results directory for the follow-up")
    if (ROOT / "pilot-import.json").exists():
        register()
        return
    warm = read(pilot / "warm/done.json")
    source = read(pilot / "release-provenance.json")
    members = [
        "bank.json.gz",
        "data-manifest.json",
        "frozen.json",
        "rates.json",
        "preflight.json",
        "development-gate.json",
        "scorer-source.json",
        "forecast-19.json",
        "forecast-confirm-19.json",
        "generation-batch-check.json",
        "warm/done.json",
        "warm/" + warm["weights"],
    ]
    for pattern in (
        "baseline/19-*.json.gz",
        "full-restarts/*.json",
        "trajectories/19/*/*/stage-*.json.gz",
        "trajectories/19/*/*/start.json",
        "trajectories/19/*/*/progress.json",
        "references/19/*/*.json.gz",
        "references-three-pass/19/*/*.json.gz",
    ):
        members.extend(str(p.relative_to(pilot)) for p in sorted(pilot.glob(pattern)))
    imported = {}
    for member in members:
        dst = ROOT / member
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pilot / member, dst)
        imported[member] = file_hash(dst)
    if imported["warm/" + warm["weights"]] != source["warm_checkpoint_sha256"]:
        raise ValueError("Warm weights differ from the recorded pilot")
    if len(list((ROOT / "trajectories/19").glob("*/*/stage-*.json.gz"))) != 3 * 6 * 19:
        raise ValueError("The original pilot is missing a task boundary")
    shutil.copytree(pilot / "packages", ROOT / "packages", dirs_exist_ok=True)
    save(ROOT / "pilot-complete.json", read(pilot / "complete.json"))
    save(ROOT / "pilot-release.json", source)
    register()
    save(ROOT / "pilot-import.json", dict(pilot=str(pilot), sha256=imported, time=time()))


def stage_done(folder, through):
    progress = folder / "progress.json"
    if not progress.exists() or read(progress)["stage"] < through:
        return False
    latest = read(folder / "checkpoints/latest.json")["directory"]
    state = read(folder / "checkpoints" / latest / "run.json")
    return state["records"][-1]["night"] >= through and (folder / f"stage-{through:02d}.json.gz").exists()


def cluster_workers(release, locks):
    """Run one low-priority job at a time on each available accelerator."""
    env = {**os.environ, "CITB_ROOT": str(ROOT), "CITB_DEVICE_LOCKS": str(locks)}
    worker = release / "scripts/citb_worker.py"
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True
    ).split()

    def call(device, *args):
        print(f"Device {device}: {' '.join(map(str, args))}", flush=True)
        subprocess.run([sys.executable, str(worker), str(device), *map(str, args)], env=env, check=True)

    def pool(jobs):
        waiting = Queue()
        for job in jobs:
            waiting.put(job)

        def consume(device):
            while True:
                try:
                    job = waiting.get_nowait()
                except Empty:
                    return
                call(device, *job)

        with ThreadPoolExecutor(max_workers=len(devices)) as executor:
            list(executor.map(consume, devices[: len(jobs)]))

    return call, pool


def run(pilot, part):
    if part not in ("control", "long", "all"):
        raise ValueError("Choose control, long or all")
    release = Path(__file__).resolve().parents[3]
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "continuation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        import_pilot(pilot)
        record_release(release, read(ROOT / "warm/done.json"))
        call, pool = cluster_workers(release, pilot / "jobs")
        if part in ("all", "control"):
            run_control(pool)
        if part in ("all", "long"):
            from .long_stream import run_long

            run_long(pool, call)


def run_control(pool):
    spec = registration()
    doses = spec["decision_doses"]
    probes = [
        ("momentum-restart", p) for p in doses if not (ROOT / "momentum-restarts" / (p + ".json")).exists()
    ]
    probes.extend(
        ("momentum-control", 19, 1, p, 2) for p in doses if not stage_done(candidate_folder(1, p), 2)
    )
    if probes:
        pool(probes)
    for p in doses:
        check = read(ROOT / "momentum-restarts" / (p + ".json"))["hashes"]
        stage = read(candidate_folder(1, p) / "stage-02.json.gz")
        if (
            digest(stage["trace"]) != check["trace"]
            or digest(stage["predictions"]) != check["predictions"]
            or digest([e["loss"] for e in stage["events"] if "loss" in e]) != check["objectives"]
        ):
            raise ValueError(f"Reset restart differs from the development trajectory for {p}")
    if not (ROOT / "control-forecast.json").exists():
        first = {p: read(candidate_folder(1, p) / "stage-01.json.gz") for p in doses}
        observed = {
            p: sum(
                read(q)["update_seconds"] + read(q)["audit_seconds"]
                for q in (ROOT / "trajectories/19/1" / p).glob("stage-*.json.gz")
            )
            for p in doses
        }
        save(
            ROOT / "control-forecast.json",
            dict(
                first_task_learning_and_audit_seconds={
                    p: r["update_seconds"] + r["audit_seconds"] for p, r in first.items()
                },
                original_full_development_seconds=observed,
                projected_control_gpu_hours=3 * sum(observed.values()) / 3600,
                basis="Original complete development trajectories at both doses, three orders. Runtime excludes additional worker/checkpoint overhead.",
            ),
        )
    jobs = [
        ("momentum-control", 19, o, p, 19)
        for o in (1, 2, 3)
        for p in reversed(doses)
        if not stage_done(candidate_folder(o, p), 19)
    ]
    if jobs:
        pool(jobs)
    if not all(stage_done(candidate_folder(o, p), 19) for o in (1, 2, 3) for p in doses):
        raise RuntimeError("A 19-task control trajectory is incomplete")
    save(
        ROOT / "control-complete.json",
        dict(trajectories=6, stages=114, registration=digest(spec), finished=time()),
    )

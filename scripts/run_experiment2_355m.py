"""Run and verify the four GPT-2 medium rolling-revisit conditions on separate cluster GPUs."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time

from run_7b_pilot import read_json, status, write_json


RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE / "src"))
from dreaming_transformer.metrics import summarize

PROJECT = Path.home() / "dreaming-transformer-phase0"
STUDY = PROJECT / "runs" / "experiment2-355m"
MODEL = "openai-community/gpt2-medium"
REVISION = "6dcaa7a952f72f9298047fd5137cd6e4f05f41da"
ARM = "day_whole_ema_rolling"
JOBS = tuple((tau, seed) for tau in (776, 1552) for seed in (0, 1))


def directory(tau, seed):
    return STUDY / f"tau-{tau}" / f"seed-{seed}"


def now():
    return datetime.now(timezone.utc).isoformat()


def available_gpus():
    """Choose distinct GPUs with room for the measured 355M learner and the moving teacher."""
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,memory.free,utilization.gpu",
                                      "--format=csv,noheader,nounits"], text=True)
    candidates = []
    for line in output.splitlines():
        uuid, free_mib, utilization = (item.strip() for item in line.split(","))
        if int(free_mib) >= 25_000 and int(utilization) < 30:
            candidates.append((int(utilization), -int(free_mib), uuid))
    return [uuid for _, _, uuid in sorted(candidates)[:len(JOBS)]]


def verify(folder):
    """Verify exposure order and the finite nightly evaluations against the rolling schedule."""
    records = read_json(folder / "records.json")
    if [r["night"] for r in records] != list(range(39)):
        raise ValueError(f"Incomplete nightly records in {folder}")
    sources = ("code", "german", "dutch", "pubmed", "french", "web", "c4", "pile")
    recent = []
    for record in records:
        night = record["night"]
        if set(record["eval"]) != set(sources) or not all(math.isfinite(record["eval"][s]["ce"]) for s in sources):
            raise ValueError(f"Invalid evaluation on night {night}")
        if not night:
            continue
        trace = read_json(folder / f"batches/night-{night:04d}.json")
        fresh = trace["current_windows"]
        if len(fresh) != 608 or len(set(map(tuple, fresh))) != 608 or trace["revisit_days"] != recent:
            raise ValueError(f"Training passage identities differ on night {night}")
        batches = [ids for kind, _, ids in trace["updates"] if kind == "text"]
        copies = 1 + len(recent)
        if len(batches) != 38 * copies or any(len(ids) != 16 for ids in batches):
            raise ValueError(f"Wrong minibatch budget on night {night}")
        arrivals = [batches[t * copies] for t in range(38)]
        if [i for ids in arrivals for i in ids] != list(range(608)):
            raise ValueError(f"Fresh passage order differs on night {night}")
        if Counter(i for ids in batches for i in ids) != dict.fromkeys(range(608 * copies), 1):
            raise ValueError(f"Repeated or missing passages on night {night}")
        if (record["dream_batches"], record["rem_batches"], sum(record["day"]["pools"])) != (len(batches), 160, 2048):
            raise ValueError(f"Dream practice differs on night {night}")
        recent = [{"night": night, "windows": fresh}, *recent[:1]]
    pointer = read_json(folder / "checkpoints/latest.json")["directory"]
    checkpoint = read_json(folder / "checkpoints" / pointer / "run.json")
    if checkpoint["records"] != records or [d["night"] for d in checkpoint["recent_days"]] != [38, 37]:
        raise ValueError(f"Final checkpoint differs from the completed stream in {folder}")
    result = {"verified_at": now(), "records_sha256": sha256((folder / "records.json").read_bytes()).hexdigest(),
              "metrics": summarize(records), "unmade_real_revisits_by_arrival_day": {"37": 608, "38": 1216},
              "dutch_loss_by_night": {n: records[n]["eval"]["dutch"]["ce"] for n in (0, 14, 20, 22, 38)}}
    write_json(folder / "verified.json", result)
    return result


def worker(tau, seed, gpu, image):
    """Start one offline worker or resume the same frozen configuration after interruption."""
    folder = directory(tau, seed)
    folder.mkdir(parents=True, exist_ok=True)
    records = folder / "records.json"
    if records.exists() and read_json(records)[-1]["night"] == 38:
        return verify(folder)
    resume = (folder / "checkpoints/latest.json").exists()
    if (folder / "manifest.json").exists() and not resume:
        folder.rename(folder.with_name(folder.name + f"-interrupted-{time.time_ns()}"))
        folder.mkdir()
    name = f"exp2-355m-tau{tau}-seed{seed}"
    cmd = ["docker", "run", "--rm", "--name", name, "--network", "none", "--gpus", f"device={gpu}",
           "--shm-size=2g", "--cpus=4", "--user", f"{os.getuid()}:{os.getgid()}",
           "-e", "PYTHONPATH=/work/src", "-e", "OMP_NUM_THREADS=4", "-e", "HF_HOME=/cache",
           "-e", "HF_HUB_OFFLINE=1", "-e", f"DREAMING_IMAGE_ID={image}",
           "-v", f"{RELEASE}:/work:ro", "-v", f"{PROJECT}/cache:/cache:ro",
           "-v", f"{PROJECT}/data/gpt2-medium-colab-rebuilt:/data:ro", "-v", f"{folder}:/result",
           image, "nice", "-n", "10", "python", "-u", "-m", "dreaming_transformer", "run",
           "--profile", "colab", "--device", "cuda", "--model", MODEL, "--revision", REVISION,
           "--arm", ARM, "--ema-tau", str(tau), "--seed", str(seed), "--lr", "3e-5",
           "--days", "38", "--checkpoint-every", "2", "--record-batches", "--data", "/data", "--output", "/result"]
    if resume:
        cmd.append("--resume")
    started = time.monotonic()
    attempt = {"started_at": now(), "gpu": gpu, "resumed": resume}
    with (folder / "worker.log").open("a") as log:
        print(f"{attempt['started_at']} {name} on {gpu}, resume={resume}", file=log, flush=True)
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    usage = folder / "usage.json"
    past = read_json(usage) if usage.exists() else []
    write_json(usage, [*past, {**attempt, "ended_at": now(), "seconds": time.monotonic() - started,
                              "exit_code": result.returncode}])
    if result.returncode:
        raise RuntimeError(f"{name} exited {result.returncode}. See {folder / 'worker.log'}")
    return verify(folder)


def progress():
    """Publish night counts and early held-out measurements without polling the training process."""
    current = {}
    for tau, seed in JOBS:
        path = directory(tau, seed) / "records.json"
        rows = read_json(path) if path.is_file() else []
        night = rows[-1]["night"] if rows else 0
        latest = rows[-1]["eval"] if rows else {}
        seconds = mean(r["seconds_total"] for r in rows[1:]) if night else None
        current[f"tau-{tau}/seed-{seed}"] = {
            "night": night, "seconds_per_day": seconds,
            "remaining_seconds": (38 - night) * seconds if seconds else None,
            "latest_heldout_loss": {s: m["ce"] for s, m in latest.items()},
        }
    write_json(STUDY / "progress.json", {"observed_at": now(), "jobs": current})
    return current


def run():
    """Run both teacher settings and seeds, with independent state for each training job."""
    image = subprocess.check_output(["docker", "image", "inspect", "--format={{.Id}}",
                                     "dreaming-transformer:phase0-verified"], text=True).strip()
    devices = available_gpus()
    if not devices:
        raise RuntimeError("No L40S has sufficient available memory and compute for the 355M worker")
    campaign = {"model": MODEL, "revision": REVISION, "profile": "colab", "learning_rate": 3e-5,
                "days": 38, "teacher_steps": [776, 1552], "seeds": [0, 1], "release": str(RELEASE),
                "image": image, "controller_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                "data_manifest_sha256": sha256(
                    (PROJECT / "data/gpt2-medium-colab-rebuilt/manifest.json").read_bytes()).hexdigest()}
    manifest = STUDY / "campaign.json"
    if manifest.exists() and read_json(manifest) != campaign:
        raise ValueError("Campaign inputs changed. Use the recorded release and image to resume.")
    write_json(manifest, campaign)
    status(STUDY, f"RUNNING on {len(devices)} GPUs. Records and ordered batch traces in {STUDY}")
    # One queue per GPU keeps each worker on its own device even when fewer than four are available.
    def run_on_device(jobs, gpu):
        return [worker(tau, seed, gpu, image) for tau, seed in jobs]

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [pool.submit(run_on_device, JOBS[i::len(devices)], gpu) for i, gpu in enumerate(devices)]
        pending = set(futures)
        previous = None
        while pending:
            finished, pending = wait(pending, timeout=15)
            for future in finished:
                if future.exception() is not None:
                    status(STUDY, f"WORKER_ERROR {future.exception()}")
            jobs = progress()
            counts = [j["night"] for j in jobs.values()]
            if counts != previous:
                eta = max((j["remaining_seconds"] or 0 for j in jobs.values()), default=0)
                total = sum(counts)
                bar = "#" * (total * 20 // 152)
                print(f"{now()} [{bar:<20}] {total}/152 nights {counts}, "
                      f"longest active run about {eta / 60:.0f} min remaining" if eta else
                      f"{now()} {total}/152 nights {counts}", flush=True)
                previous = counts
        for future in futures:
            future.result()
    results = {f"tau-{t}/seed-{s}": read_json(directory(t, s) / "verified.json") for t, s in JOBS}
    write_json(STUDY / "summary.json", results)
    status(STUDY, "COMPLETE 4 verified runs, 152 simulated days")


if __name__ == "__main__":
    STUDY.mkdir(parents=True, exist_ok=True)
    with (STUDY / ".controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run()
        except Exception as exc:
            status(STUDY, f"STOPPED {exc}")
            raise

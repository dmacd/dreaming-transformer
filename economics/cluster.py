"""Launch bounded single-GPU jobs inside the scaling study's exact, read-only runtime image."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .protocol import CAMPAIGN, CUTOFFS, START, load_worlds, save_json

PROJECT = Path.home() / "dreaming-transformer-economics"
RELEASE = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "runs" / CAMPAIGN
IMAGE = "sha256:1c00ab0a587ae528d0258a6664952876249f29dfe4c06d45810d21951ea90111"
CACHE = Path.home() / "dreaming-transformer-phase0/cache"
AVAILABLE_KIB = 2 * 1024 * 1024


def utc():
    return datetime.now(timezone.utc).isoformat()


def free_kib() -> int:
    return int(next(s.split()[1] for s in Path("/proc/meminfo").read_text().splitlines() if s.startswith("MemAvailable:")))


def inventory() -> str:
    return subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,uuid,memory.total,memory.free,utilization.gpu",
                                    "--format=csv,noheader,nounits"], text=True)


def run_job(gpu: int, job: tuple, deadline: float) -> dict:
    """Use an exclusive per-GPU campaign lock and account for every physical attempt."""
    label, module, *args = job
    logs = RESULTS / "jobs"
    logs.mkdir(parents=True, exist_ok=True)
    with (RESULTS / f"gpu-{gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        start = time.time()
        name = f"dt-econ-{gpu}-{int(start*1000)}"
        base = logs / f"{label}-{int(start*1000)}"
        if start >= deadline:
            record = dict(label=label, gpu=gpu, status="deadline-before-start", seconds=0, start=start)
            save_json(base.with_name(base.name+".json"), record)
            return record
        current = inventory()
        if free_kib() < AVAILABLE_KIB:
            record = dict(label=label, gpu=gpu, status="host-memory-floor", seconds=0, start=start)
            save_json(base.with_name(base.name+".json"), record)
            return record
        row = next(row for row in current.splitlines() if int(row.split(",")[0]) == gpu).split(",")
        if int(row[-1].strip()) > 35 and int(row[-2].strip()) < int(row[-3].strip()) - 2048:
            record = dict(label=label, gpu=gpu, status="active-external-load", seconds=0, start=start, gpu_row=row)
            save_json(base.with_name(base.name+".json"), record)
            return record
        cache = CACHE if CACHE.is_dir() else PROJECT / "inputs" / "cache"
        if not cache.is_dir():
            cache.mkdir(parents=True,exist_ok=True)
        command = ["docker", "run", "--rm", "--name", name, "--network", "none", "--gpus", f"device={gpu}",
                   "--cpus=4", "--shm-size=2g", "--user", f"{os.getuid()}:{os.getgid()}",
                   "-e", "PYTHONPATH=/work:/work/src:/inputs/packages", "-e", "OMP_NUM_THREADS=4",
                   "-e", "TOKENIZERS_PARALLELISM=false", "-e", "HF_HUB_OFFLINE=1", "-e", "HF_HOME=/cache",
                   "-v", f"{RELEASE}:/work:ro", "-v", f"{PROJECT}/inputs:/inputs:ro",
                   "-v", f"{cache}:/cache:ro", "-v", f"{RESULTS}:/results", "-w", "/work",
                   IMAGE, "nice", "-n", "10", "python", "-u", "-m", module, *map(str,args)]
        record = dict(label=label, gpu=gpu, start=start, invocation=[module,*args], image=IMAGE,
                      worker=name, inventory=current, phase_deadline=deadline)
        save_json(base.with_name(base.name+".running"), record)
        with base.with_name(base.name+".log").open("w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            reason = None
            while process.poll() is None:
                if time.time() >= deadline or free_kib() < AVAILABLE_KIB:
                    reason = "deadline" if time.time() >= deadline else "host-memory-floor"
                    subprocess.run(["docker","stop","-t","3",name], stdout=log, stderr=log)
                    break
                time.sleep(1)
            status = process.wait()
        record.update(end=time.time(), seconds=time.time()-start, status=reason or ("complete" if status == 0 else "failed"),
                      exit_code=status)
        save_json(base.with_name(base.name+".json"), record)
        base.with_name(base.name+".running").unlink(missing_ok=True)
        print(utc(), label, record["status"], round(record["seconds"]), "s", flush=True)
        return record


def pool(jobs: list[tuple], until: int, devices=tuple(range(8))) -> list[dict]:
    """Start one serial queue per GPU, balancing the longest prefix fits first."""
    import queue
    waiting = queue.Queue()
    for job in jobs:
        waiting.put(job)
    def worker(gpu):
        records = []
        while True:
            try:
                job = waiting.get_nowait()
            except queue.Empty:
                return records
            records.append(run_job(gpu, job, START + until*60))
    with ThreadPoolExecutor(max_workers=len(devices)) as workers:
        futures = [workers.submit(worker, gpu) for gpu in devices]
        return [r for future in as_completed(futures) for r in future.result()]


def main() -> None:
    phase, *args = sys.argv[1:]
    RESULTS.mkdir(parents=True, exist_ok=True)
    _, manifest = load_worlds(PROJECT / "inputs/oaks-babi.json")
    if phase == "calibrate":
        label = args[0]
        save_json(RESULTS / f"hardware-{label}.json", dict(epoch=time.time(), gpus=inventory(),
                  meminfo=Path("/proc/meminfo").read_text(), cpu=os.cpu_count(), image=IMAGE,
                  host=subprocess.check_output(["hostname"],text=True).strip()))
        if label == "start":
            save_json(RESULTS / "data-manifest.json", manifest)
        with ThreadPoolExecutor(max_workers=8) as workers:
            futures = [workers.submit(run_job, gpu, (f"cal-{label}-{gpu}", "economics.calibrate", label, gpu),
                                      START + (30 if label=="start" else 360)*60) for gpu in range(8)]
            result = [f.result() for f in futures]
    elif phase == "warm":
        model = args[0]
        result = pool([(f"warm-{model}", "economics.qualification", "warm", model)], 90, (0,))
    elif phase == "qualify":
        model = args[0]
        worlds = manifest["splits"]["tuning"]
        jobs = [(f"reader-{model}-{w}", "economics.qualification", "reader", model, w) for w in worlds]
        jobs += [(f"ref-{model}-{w}-{stage}-{lr}", "economics.qualification", "prefix", model, w, stage, lr)
                 for stage in reversed(CUTOFFS) for w in worlds for lr in (3e-5,1e-4)]
        result = pool(jobs, 90)
    elif phase == "profile":
        models=args or ("gpt2","qwen")
        result=pool([(f"arithmetic-{n}","economics.arithmetic_audit",n) for n in models if (RESULTS/n/"warm/complete.json").exists()],90,(6,7))
    elif phase == "acceptance":
        jobs=[(f"resume-{family}","economics.resume_check",family) for family in ("dt","replay","osft","retrieval")]
        jobs += [("answer-cap","economics.answer_cap")]
        jobs += [("unit-tests","unittest","discover","-s","economics/tests","-v")]
        result=pool(jobs,90,(4,5,6,7))
    elif phase == "smoke":
        result = pool([(f"smoke-{args[0]}-{fam}","economics.smoke",args[0],fam) for fam in
                       ("dt","replay","osft","retrieval")], 30 if args[0]=="gpt2" else 90, (4,5,6,7))
    else:
        raise ValueError(f"Unknown cluster phase {phase}")
    if any(row["status"] != "complete" for row in result):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

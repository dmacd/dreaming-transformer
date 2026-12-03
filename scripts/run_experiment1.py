"""Run the 38-day OLMo comparison sequentially on the eight-GPU host."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import time

from run_7b_pilot import CORE, MODEL, NIGHT, PLAIN, REVISION, Pilot, PilotStop, read_json, status, write_json
from experiment1_progress import progress
IMAGE = "sha256:1c00ab0a587ae528d0258a6664952876249f29dfe4c06d45810d21951ea90111"
RATE = 3e-6
TORCHRUN = ["torchrun", "--nnodes=1", "--nproc-per-node=8", "--rdzv-backend=static",
            "--master-addr=127.0.0.1", "--master-port=29500", "-m"]
ORDER = (NIGHT, PLAIN, *CORE[2:])
HOURS = 160


def now():
    return datetime.now(timezone.utc).isoformat()


def snapshot_shapes(folder, *, exported=False):
    """Check shard indices, byte extents and exported dtypes, then return the parameter shapes."""
    index = read_json(folder / "model.safetensors.index.json")["weight_map"]
    shapes = {}
    for name in sorted(set(index.values())):
        if Path(name).name != name:
            raise ValueError("Unexpected shard name")
        shard = folder / name
        with shard.open("rb") as file:
            length = struct.unpack("<Q", file.read(8))[0]
            if length > 16_000_000:
                raise ValueError(f"Invalid safetensors header in {shard}")
            header = json.loads(file.read(length))
        header.pop("__metadata__", None)
        size = shard.stat().st_size - length - 8
        offset = 0
        for key, info in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"]):
            lo, hi = info["data_offsets"]
            if index.get(key) != name or key in shapes or lo != offset or not lo <= hi <= size:
                raise ValueError(f"Invalid tensor entry for {key} in {shard}")
            if exported and (info["dtype"] != "BF16" or hi - lo != 2 * math.prod(info["shape"])):
                raise ValueError(f"Unexpected exported type or tensor size for {key}")
            shapes[key] = info["shape"]
            offset = hi
        if offset != size:
            raise ValueError(f"Truncated or oversized shard {shard}")
    if set(shapes) != set(index):
        raise ValueError(f"Incomplete parameter index at {folder}")
    return shapes


def validate_outputs(path, arm, seed, base_shapes):
    """Check every night, every batch identity and each required weight snapshot before advancing."""
    rows = read_json(path / "records.json")
    if [r["night"] for r in rows] != list(range(39)):
        raise ValueError(f"Incomplete 38-day sequence in {path}")
    for r in rows:
        if len(r["eval"]) != 8 or not all(math.isfinite(v["ce"]) for v in r["eval"].values()):
            raise ValueError(f"Invalid held-out measurements at {path} night {r['night']}")
    for r in rows[1:]:
        dreaming = arm != PLAIN
        if (r["text_batches"], r["dream_batches"], r["rem_batches"], sum(r["day"]["pools"])) != (
            114, 114 if dreaming else 0, 160 if dreaming else 0, 2048 if dreaming else 0
        ):
            raise ValueError(f"Unexpected optimizer or source counts at {path} night {r['night']}")
        trace = read_json(path / "batches" / f"night-{r['night']:04d}.json")
        current = trace["current_windows"]
        if len(current) != 608 or len({tuple(x) for x in current}) != 608 or trace["pool_sha256"] != r["dream_hashes"]:
            raise ValueError(f"Incorrect input identities at {path} night {r['night']}")
        fresh, counts = Counter(), Counter()
        for kind, pool, ids in trace["updates"]:
            if len(ids) != 16 or len(set(ids)) != 16:
                raise ValueError("Unexpected optimizer batch width or duplicated passage")
            counts[kind] += 1
            if kind == "text":
                fresh.update(ids)
            elif pool is None or min(ids) < 0 or max(ids) >= r["day"]["pools"][pool]:
                raise ValueError("Dream trace refers to a missing passage")
        if fresh != Counter({i: 3 for i in range(608)}) or counts != Counter(
            text=114, dream=r["dream_batches"], block_dream=r["rem_batches"]
        ):
            raise ValueError(f"Batch order and nightly counts differ at {path} night {r['night']}")
    snapshots = {}
    if seed == 0:
        expected = {0, 12, 26, 38} if arm == NIGHT else {12, 26, 38}
        index = read_json(path / "snapshots/index.json")
        if {int(k) for k in index} != expected:
            raise ValueError(f"Missing scheduled weight exports in {path}")
        for night, name in index.items():
            folder = path / "snapshots" / name
            if Path(name).name != name or not (folder / "tokenizer.json").is_file():
                raise ValueError(f"Missing snapshot tokenizer at {folder}")
            if read_json(folder / "config.json")["model_type"] != "olmo2" or snapshot_shapes(folder, exported=True) != base_shapes:
                raise ValueError(f"Snapshot parameters differ from the pinned model at {folder}")
            snapshots[night] = {"directory": name, "parameters": len(base_shapes)}
    return {"verified_at": now(), "night": 38, "records_sha256": hashlib.sha256((path / "records.json").read_bytes()).hexdigest(),
            "snapshots": snapshots}


def recovery_owner(directory):
    """Find the run that owns the single published optimizer checkpoint."""
    slot = directory / "recovery/checkpoints"
    pointer = slot / "latest.json"
    if not pointer.is_file():
        return None
    name = read_json(pointer)["directory"]
    if Path(name).name != name or not (slot / name / ".metadata").is_file():
        raise ValueError("Invalid recovery checkpoint")
    return read_json(slot / name / "run.json")["output"]


def worker_command(name, arm, seed, resume):
    """Build the offline eight-rank command for one of the five core conditions."""
    command = [*TORCHRUN, "dreaming_transformer", "run", "--profile", "pdf", "--device", "cuda",
               "--model", MODEL, "--revision", REVISION, "--arm", arm,
               "--seed", str(seed), "--lr", str(RATE), "--days", "38", "--generation-batch", "16",
               "--fp16-dream-generation", "--checkpoint-every", "6", "--checkpoint-workspace", "/pilot/recovery",
               "--data", "/pilot/data", "--output", f"/pilot/{name}", "--record-batches"]
    if seed == 0:
        command += ["--snapshot-nights", *(["0"] if arm == NIGHT else []), "12", "26", "38"]
    if resume:
        command.append("--resume")
    return command


def wait_for_capacity(project, arm):
    """Wait for measured memory headroom and sustained availability on every training GPU."""
    measured = read_json(project / "pilot/timed" / arm / "records.json")[-1]["peak_reserved_gb"] * 1e9
    directory = project / "experiment1"
    while True:
        samples = []
        for i in range(3):
            raw = subprocess.check_output([
                "nvidia-smi", "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits",
            ], text=True)
            samples.append([tuple(map(int, line.split(","))) for line in raw.splitlines()])
            if i < 2:
                time.sleep(1)
        if any(len(values) != 8 for values in samples):
            raise PilotStop("The eight training GPUs are unavailable")
        free_bytes = min(pair[0] for pair in samples[-1]) * 1024**2
        sustained_load = max(min(sample[gpu][1] for sample in samples) for gpu in range(8))
        if free_bytes >= measured and sustained_load < 20:
            return
        status(directory, f"WAITING_FOR_GPUS {arm} available_min={free_bytes / 1e9:.1f}GB "
               f"pilot_peak={measured / 1e9:.1f}GB sustained_utilization={sustained_load}%")
        time.sleep(60)


def launch(pilot, path, name, arm, seed):
    """Run one condition with atomic cost updates and recovery from the last completed checkpoint."""
    remaining = int(pilot.budget - pilot.spent) - 45
    if remaining < 60:
        raise PilotStop("The Experiment 1 eight-GPU time limit was reached")
    if shutil.disk_usage(path.parent).free < 240 * 1024**3:
        raise PilotStop("Less than 240 GiB is available for the rolling checkpoint and its replacement")
    wait_for_capacity(pilot.directory.parent, arm)
    records_path = path / "records.json"
    if records_path.is_file() and read_json(records_path)[-1]["night"] == 38:
        return
    owner = recovery_owner(pilot.directory)
    resume = owner == f"/pilot/{name}"
    if not resume and (path / "manifest.json").exists():
        # Preserve the entire unfinished attempt before going back to the base model.
        archive = pilot.directory / "attempts" / f"{name.replace('/', '-')}-{time.time_ns()}"
        archive.parent.mkdir(exist_ok=True)
        path.rename(archive)
    path.mkdir(exist_ok=True)
    status(pilot.directory, f"RUNNING {name}" + (" from checkpoint" if resume else " from base"))
    entry = {"run": name, "started_at": now(), "seconds": 0., "exit_code": None}
    pilot.usage.append(entry)
    write_json(pilot.usage_path, pilot.usage)
    start = time.monotonic()
    command = [*pilot.runtime, "nice", "-n", "8", "timeout", "--signal=TERM", "--kill-after=30s", f"{remaining}s",
               *worker_command(name, arm, seed, resume)]
    with (path / "worker.log").open("a") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        last_completed = -1
        while process.poll() is None:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                entry["seconds"] = time.monotonic() - start
                write_json(pilot.usage_path, pilot.usage)
                records = path / "records.json"
                completed = read_json(records)[-1]["night"] if records.is_file() else -1
                if completed != last_completed:
                    print(progress(pilot.directory), flush=True)
                    last_completed = completed
    entry.update(seconds=time.monotonic() - start, exit_code=process.returncode, ended_at=now())
    write_json(pilot.usage_path, pilot.usage)
    if process.returncode:
        raise PilotStop(f"{name} exited with status {process.returncode}. See {path}/worker.log")


def run(project, release):
    """Advance each seed through the approved core comparison and publish its paired scientific report."""
    directory = project / "experiment1"
    (directory / "recovery").mkdir(parents=True, exist_ok=True)
    if not (directory / "data/manifest.json").is_file():
        raise PilotStop("The audited full-stream dataset has not been published")
    base = project / "cache/hub/models--allenai--OLMo-2-1124-7B/snapshots" / REVISION
    base_shapes = snapshot_shapes(base)
    pilot = Pilot(project, IMAGE, HOURS * 3600, release=release, directory=directory)
    frame = {"model": MODEL, "revision": REVISION, "rate": RATE, "image": IMAGE, "seeds": [0, 1],
             "order_each_seed": ORDER, "days": 38, "hard_limit_eight_gpu_node_hours": HOURS,
             "data_manifest_sha256": hashlib.sha256((directory / "data/manifest.json").read_bytes()).hexdigest(),
             "code_release": release.name}
    campaign = directory / "campaign.json"
    if campaign.is_file() and read_json(campaign) != {**frame, "order_each_seed": list(ORDER)}:
        raise PilotStop("Campaign inputs or settings changed since launch")
    write_json(campaign, frame)
    for seed in (0, 1):
        for arm in ORDER:
            name = f"seed-{seed}/{arm}"
            path = directory / name
            path.parent.mkdir(exist_ok=True)
            if not (path / "verified.json").is_file():
                records = path / "records.json"
                if not records.is_file() or read_json(records)[-1]["night"] != 38:
                    launch(pilot, path, name, arm, seed)
                write_json(path / "verified.json", validate_outputs(path, arm, seed, base_shapes))
            status(directory, f"VERIFIED {name} night=38")
        subprocess.run([
            "docker", "run", "--rm", "--network", "none", "--user", f"{directory.stat().st_uid}:{directory.stat().st_gid}",
            "-e", "PYTHONPATH=/release/src:/report-libs", "-e", "MPLCONFIGDIR=/tmp/matplotlib",
            "-e", "PYTHONDONTWRITEBYTECODE=1", "-v", f"{directory}:/pilot", "-v", f"{release}:/release:ro",
            "-v", f"{directory / 'report-libs'}:/report-libs:ro", IMAGE,
            "nice", "-n", "8", "python", "/release/scripts/report_experiment1.py", "/pilot",
        ], check=True)
    status(directory, "COMPLETE experiment1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("release", type=Path)
    args = parser.parse_args()
    project = args.project.resolve()
    with (project / "pilot/.pilot-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(project, args.release.resolve())
        except Exception as error:
            status(project / "experiment1", f"STOPPED {type(error).__name__} {error}")
            raise

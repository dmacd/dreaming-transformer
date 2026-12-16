"""Run the OLMo 2 7B replication using the historical fits and the offline cluster caches."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from dispatch import STUDY, free_devices
from isolated_grade import grade
from verify_delivery import file_digest

RELEASE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(RELEASE / "scripts"), str(RELEASE / "src")]
from run_experiment1 import CORE, IMAGE, MODEL, RATE, REVISION, snapshot_shapes

ROOT = STUDY / "olmo7"
PHASE1 = Path.home() / "dreaming-transformer-phase1"
ORIGINAL = PHASE1 / "experiment1"
INPUTS = ROOT / "inputs"
SEEDS = (0, 1)
EVAL_PYTHON = "/study/evalenv/bin/python"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


@contextmanager
def reserve(count, min_free_mib=25_000):
    """Share the node's existing GPU reservation lock with training and benchmark workers."""
    control = STUDY / "control"
    devices = []
    while len(devices) != count:
        with (control / "gpu-launch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            devices = free_devices(min_free_mib)[:count]
            if len(devices) == count:
                for card in devices:
                    (control / f"gpu-{card}.pid").write_text(str(os.getpid()))
        if len(devices) != count:
            time.sleep(15)
    try:
        yield devices
    finally:
        with (control / "gpu-launch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for card in devices:
                pid = control / f"gpu-{card}.pid"
                if pid.exists() and pid.read_text() == str(os.getpid()):
                    pid.unlink()


def run_container(name, folder, command, mounts, *, cards=(), evaluation=False, cpus=4, memory="32g", cache=None):
    folder.mkdir(parents=True, exist_ok=True)
    cpu_cache = ROOT / "scratch/datasets"
    cpu_cache.mkdir(exist_ok=True, parents=True)
    binds = [(RELEASE, "/work", True), (cache or PHASE1 / "cache", "/cache", True), *mounts]
    if evaluation:
        binds.extend(
            [
                (STUDY / "evalenv", "/study/evalenv", True),
                (STUDY / "inputs/hf", "/hf", True),
                (cpu_cache, "/datasetcache", False),
            ]
        )
    args = [
        "docker",
        "run",
        "--rm",
        "--network=none",
        "--name",
        f"gpt345-olmo7-{name}",
        "--cpus",
        str(cpus),
        "--cpu-shares=256",
        "--memory",
        memory,
        "--shm-size=16g",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
    ]
    if cards:
        setting = "device=" + ",".join(cards)
        args.extend(["--gpus", f'"{setting}"' if len(cards) > 1 else setting])
    env = {
        "PYTHONPATH": "/work/src:/work",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HOME": "/tmp",
        "HF_HOME": "/hf" if evaluation else "/cache",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_DATASETS_CACHE": "/datasetcache",
        "OMP_NUM_THREADS": "2",
        "TOKENIZERS_PARALLELISM": "false",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "NCCL_P2P_DISABLE": "1",
        "NCCL_SOCKET_IFNAME": "lo",
        "GLOO_SOCKET_IFNAME": "lo",
        "DREAMING_IMAGE_ID": IMAGE,
    }
    for key, value in env.items():
        args.extend(["-e", f"{key}={value}"])
    for src, dst, readonly in binds:
        if not src.exists():
            raise FileNotFoundError(src)
        args.extend(["--mount", f"type=bind,src={src},dst={dst}" + (",readonly" if readonly else "")])
    args.extend([IMAGE, "nice", "-n", "10", *command])
    start, utc = time.monotonic(), datetime.now(timezone.utc).isoformat()
    with (folder / f"{name}.log").open("a") as log:
        result = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT)
    seconds = time.monotonic() - start
    with (folder / "attempts.jsonl").open("a") as f:
        print(
            json.dumps(
                {
                    "started_utc": utc,
                    "seconds": seconds,
                    "gpu_count": len(cards),
                    "gpu_hours": seconds * len(cards) / 3600,
                    "gpus": list(cards),
                    "exit_code": result.returncode,
                    "command": args,
                    "release": str(RELEASE),
                }
            ),
            file=f,
        )
    result.check_returncode()


def inventory():
    base = PHASE1 / "cache/hub/models--allenai--OLMo-2-1124-7B/snapshots" / REVISION
    shapes = snapshot_shapes(base)
    out = []
    for arm in CORE:
        run = ORIGINAL / "seed-0" / arm
        index = read(run / "snapshots/index.json")
        expected = {0, 12, 26, 38} if arm == "finetune_free" else {12, 26, 38}
        if set(map(int, index)) != expected:
            raise ValueError(f"Unverified original snapshot set at {run}")
        for n, name in index.items():
            folder = run / "snapshots" / name
            if not (folder / "tokenizer.json").is_file() or snapshot_shapes(folder, exported=True) != shapes:
                raise ValueError(f"Incomplete historical export at {folder}")
            out.append(
                {
                    "arm": arm,
                    "night": int(n),
                    "path": str(folder),
                    "parameter_tensors": len(shapes),
                    "bytes": sum(p.stat().st_size for p in folder.glob("*.safetensors")),
                }
            )
        for s in SEEDS:
            path = ORIGINAL / f"seed-{s}" / arm / "records.json"
            if [r["night"] for r in read(path)] != list(range(39)):
                raise ValueError(f"Incomplete 7B comparator: {path}")
            if file_digest(path) != read(path.parent / "verified.json")["records_sha256"]:
                raise ValueError(f"The historical measurement file changed: {path}")
    write(
        ROOT / "results/historical-checkpoints.json",
        {"model": MODEL, "revision": REVISION, "learning_rate": RATE, "image": IMAGE, "checkpoints": out},
    )


def freeze_weights():
    inventory()
    path = ROOT / "results/historical-shards.json"
    checkpoints = read(ROOT / "results/historical-checkpoints.json")["checkpoints"]
    if path.exists():
        saved = read(path)
        if saved["revision"] != REVISION or set(saved["checkpoints"]) != {Path(c["path"]).name for c in checkpoints}:
            raise ValueError("The historical weight manifest names different checkpoints")
        return
    def hash_checkpoint(c):
        directory = Path(c["path"])
        shards = sorted(directory.glob("*.safetensors"))
        before = [(p.stat().st_size, p.stat().st_mtime_ns) for p in shards]
        hashes = {p.name: file_digest(p) for p in shards}
        if before != [(p.stat().st_size, p.stat().st_mtime_ns) for p in shards]:
            raise ValueError(f"Historical checkpoint changed while hashing: {directory}")
        return directory.name, {"arm":c["arm"], "night":c["night"], "shards_sha256":hashes, "bytes":c["bytes"]}
    with ThreadPoolExecutor(2) as workers:
        frozen = dict(workers.map(hash_checkpoint, checkpoints))
    write(path, {"revision":REVISION,"checkpoints":frozen})


def preflight():
    with reserve(2) as cards:
        run_container(
            "gradient-preflight",
            ROOT / "control/gradient-preflight",
            [
                "torchrun",
                "--nnodes=1",
                "--nproc-per-node=2",
                "--rdzv-backend=static",
                "--master-addr=127.0.0.1",
                "--master-port=29500",
                "/work/tests/check_fsdp_mixed.py",
            ],
            [],
            cards=cards,
            memory="16g",
        )


def prompts():
    bank = INPUTS / "capabilities"
    bank.mkdir(parents=True, exist_ok=True)

    def freeze(group):
        name = f"prompts-{group}"
        run_container(
            name,
            ROOT / "control" / name,
            [
                EVAL_PYTHON,
                "-u",
                "/work/scripts/exp345/benchmarks.py",
                "/bank",
                "--group",
                group,
                "--model",
                MODEL,
                "--revision",
                REVISION,
            ],
            [(bank, "/bank", False)],
            evaluation=True,
            memory="20g",
        )

    with ThreadPoolExecutor(2) as tasks:
        list(tasks.map(freeze, ("other", "mmlu")))
    receipts = {p.stem: read(p) for p in bank.glob("*.json")}
    if len(receipts) != 66 or any(
        r["tokenizer_revision"] != REVISION or r["context"] != 4096 for r in receipts.values()
    ):
        raise ValueError("Incomplete OLMo-native prompt inventory")
    write(ROOT / "results/prompt-coverage.json", receipts)


def windows(period):
    INPUTS.mkdir(parents=True, exist_ok=True)
    name = f"windows-{period}"
    run_container(
        name,
        ROOT / "control" / name,
        [
            "python",
            "-u",
            "/work/scripts/exp345/windows.py",
            period,
            "--output-root",
            "/inputs",
            "--model",
            MODEL,
            "--revision",
            REVISION,
        ],
        [(INPUTS, "/inputs", False), (STUDY / "inputs/raw", "/data/dreaming-gpt2-exp345/inputs/raw", True)],
        cpus=6,
        memory="70g",
    )
    run_container(
        f"audit-{period}",
        ROOT / "control" / name,
        ["python", "-u", "/work/scripts/exp345/audit.py", f"/inputs/{period}"],
        [(INPUTS, "/inputs", False)],
        cpus=4,
        memory="70g",
    )


def questions(period):
    directory = INPUTS / period
    with reserve(1) as cards:
        run_container(
            f"questions-{period}",
            directory,
            ["python", "-u", "/work/scripts/exp345/questions.py", "/period", "--prior-bank", "/prior"],
            [(directory, "/period", False), (STUDY / "inputs" / period, "/prior", True)],
            cards=cards,
            evaluation=True,
            memory="40g",
        )
    run_container(
        f"verify-questions-{period}",
        ROOT / "control" / f"windows-{period}",
        ["python", "-u", "/work/scripts/exp345/audit.py", f"/inputs/{period}"],
        [(INPUTS, "/inputs", False)],
        cpus=4,
        memory="70g",
    )
    if read(directory / "probe-audit.json")["verified_answers"] != (560 if period == "pilot" else 7200):
        raise ValueError("Incomplete model-native factual bank")


def capability(key):
    group, seed, arm, night = key
    source = ORIGINAL if group == "core" else ROOT / "runs" / group
    fit = source / f"seed-{seed}" / arm
    out = ROOT / "results/capabilities" / group / f"seed-{seed}" / arm / f"night-{night:04d}"
    out.mkdir(exist_ok=True, parents=True)
    with (out / ".worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (out / "complete.json").is_file():
            return
        snapshot = fit / "snapshots" / read(fit / "snapshots/index.json")[str(night)]
        bank = INPUTS / "capabilities"
        name = f"eval-{group}-{seed}-{arm}-{night}"
        command = [
            EVAL_PYTHON,
            "-u",
            "/work/scripts/exp345/capabilities.py",
            f"/weights/{snapshot.name}",
            "/bank",
            "/result",
            "--batch-size",
            "4",
        ]
        if group != "core":
            command.append("--reduced")
        from olmo7_storage import materialized
        with materialized(fit, night) as ready, reserve(1) as cards:
            run_container(
                name,
                out,
                command,
                [
                    (ready, f"/weights/{snapshot.name}", True),
                    (bank, "/bank", True),
                    (ORIGINAL / "data/windows.safetensors", "/reference/windows.safetensors", True),
                    (fit / "records.json", "/reference/records.json", True),
                    (out, "/result", False),
                ],
                cards=cards,
                evaluation=True,
                memory="48g",
            )
        if group == "core":
            frozen = read(ROOT / "results/historical-shards.json")["checkpoints"][snapshot.name]
            if read(out / "checkpoint.json")["shards_sha256"] != frozen["shards_sha256"]:
                raise ValueError(f"Evaluated weights differ from the frozen historical checkpoint: {snapshot}")
        grade(out, bank)
        write(out / "complete.json", {"group": group, "arm": arm, "seed": seed, "night": night})


def capabilities():
    freeze_weights()
    checkpoints = read(ROOT / "results/historical-checkpoints.json")["checkpoints"]
    keys = [("core", 0, c["arm"], c["night"]) for c in sorted(checkpoints, key=lambda c: c["night"])]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(capability, keys))


def measured_fit_memory(arm):
    analog = {"standard_replay": "finetune_nodream", "once_nodream": "finetune_nodream",
              "pooled_iid": "finetune_nodream", "day_whole_ema_rolling": "day_whole_ema_2day"}
    reference = analog.get(arm, arm)
    rows = [r for seed in SEEDS for r in read(ORIGINAL / f"seed-{seed}/{reference}/records.json")[1:]]
    return math.ceil(max(r["peak_mem_gb"] for r in rows) * 1e9 / 2**20)


def fit(group, arm, seed, *, ppm=None, cards_per_fit=8, milestones=(), until=None, planned_days=None):
    condition = f"{arm}-{ppm}ppm" if group == "standard-pilot" else arm
    if group == "matched-dated" and arm == "standard_replay":
        condition = "compute_replay"
    out = ROOT / "runs" / group / f"seed-{seed}" / condition
    out.mkdir(exist_ok=True, parents=True)
    period = "pilot" if "pilot" in group else "core" if "core" in group else "dated"
    days = planned_days or {"core": 38, "pilot": 14, "dated": 180}[period]
    with (out / ".worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (out / "complete.json").is_file():
            return
        if period != "core":
            if (
                read(INPUTS / period / "probe-audit.json")["verified_answers"]
                != {"pilot": 560, "dated": 7200}[period]
            ):
                raise ValueError("Training requires an independently audited probe bank")
            if period == "dated" and (
                not read(ROOT / "results/pilot/gate.json")["passed"]
                or not (ROOT / "results/pilot/projected-cost-7b.json").exists()
            ):
                raise ValueError("Official factual runs require both the 7B gate and the measured projection")
        with reserve(cards_per_fit, measured_fit_memory(arm)) as cards:
            scratch = ROOT / "scratch" / ("recovery-" + "-".join(cards))
            scratch.mkdir(parents=True, exist_ok=True)
            target = out.relative_to(ROOT)
            owner = scratch / "fit.json"
            if owner.is_file():
                previous = ROOT / read(owner)["path"]
                if previous != out and not (previous / "complete.json").is_file():
                    raise ValueError(f"Recovery slot still belongs to {previous}")
            write(owner, {"path": str(target)})
            args = [
                "torchrun",
                "--nnodes=1",
                f"--nproc-per-node={len(cards)}",
                "--rdzv-backend=static",
                "--master-addr=127.0.0.1",
                "--master-port=29500",
                "-m",
                "dreaming_transformer",
                "run",
                "--profile",
                "pdf",
                "--device",
                "cuda",
                "--model",
                MODEL,
                "--revision",
                REVISION,
                "--arm",
                arm,
                "--seed",
                str(seed),
                "--lr",
                str(RATE),
                "--days",
                str(days),
                "--generation-batch",
                "16",
                "--fp16-dream-generation",
                "--record-finite-spikes",
                "--record-batches",
                "--checkpoint-every",
                "2",
                "--checkpoint-workspace",
                "/recovery",
                "--data",
                "/core",
                "--output",
                f"/study/{target}",
            ]
            if (out / "manifest.json").exists():
                args.append("--resume")
            if until is not None:
                args.extend(["--until-night", str(until)])
            if ppm is not None:
                args.extend(["--replay-ppm", str(ppm)])
            if milestones:
                args.extend(["--snapshot-nights", *map(str, milestones)])
            mounts = [
                (ORIGINAL / "data", "/core", True),
                (ROOT, "/study", False),
                (scratch, "/recovery", False),
            ]
            if period != "core":
                args.extend(["--dated-stream", f"/inputs/{period}"])
                mounts.append((INPUTS, "/inputs", True))
            run_container(
                f"fit-{group}-{seed}-{condition}",
                out,
                args,
                mounts,
                cards=cards,
                cpus=4 * len(cards),
                memory="280g",
            )
        records = read(out / "records.json")
        if [r["night"] for r in records] != list(range((until or days) + 1)):
            raise ValueError(f"Missing completed nights at {out}")
        if until is None or until == days:
            write(out / "complete.json", {"days": days, "arm": arm, "seed": seed, "ppm": ppm})


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "inventory":
        inventory()
    elif mode == "freeze-weights":
        freeze_weights()
    elif mode == "preflight":
        preflight()
    elif mode == "prompts":
        prompts()
    elif mode == "windows":
        windows(*args)
    elif mode == "questions":
        questions(*args)
    elif mode == "capabilities":
        capabilities()
    elif mode == "fit":
        group, arm, seed, *ppm = args
        fit(
            group,
            arm,
            int(seed),
            ppm=int(ppm[0]) if ppm else None,
            milestones=tuple(range(30, 181, 30)) if "dated" in group else (),
        )
    else:
        raise ValueError(mode)

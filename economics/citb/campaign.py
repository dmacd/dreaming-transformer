"""Run the preregistered phases on a GPU host. Completed task boundaries are reusable."""

from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from time import time

from .files import CONFIG, ROOT, file_hash, read, save


def record_release(release, warm):
    """Identify the exact code, weights, hardware and libraries behind the measurements."""
    path = ROOT / "release-provenance.json"
    if path.exists():
        return
    source_dirs = (release / "src/dreaming_transformer", release / "economics/citb")
    sources = sorted(p for root in source_dirs for p in root.rglob("*") if p.suffix in (".py", ".json"))
    sources.extend([release / "economics/__init__.py", release / "scripts/citb_worker.py"])
    cache = Path.home() / "dreaming-transformer-phase0/cache/hub"
    model = cache / ("models--" + CONFIG["model"].replace("/", "--")) / "snapshots" / CONFIG["model_revision"]
    git = subprocess.run(["git", "-C", str(release), "rev-parse", "HEAD"], capture_output=True, text=True)
    versions = subprocess.check_output(
        [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            CONFIG["image"],
            "python",
            "-c",
            "import torch, transformers, pyarrow; print(torch.__version__, torch.version.cuda, transformers.__version__, pyarrow.__version__)",
        ],
        text=True,
    )
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,uuid,driver_version,memory.total", "--format=csv,noheader"],
        text=True,
    )
    save(
        path,
        dict(
            git_parent=git.stdout.strip() if git.returncode == 0 else None,
            image=CONFIG["image"],
            source_sha256={str(p.relative_to(release)): file_hash(p) for p in sources},
            warm_checkpoint=warm["weights"],
            warm_checkpoint_sha256=file_hash(ROOT / "warm" / warm["weights"]),
            base_weight_sha256=file_hash(model / "model.safetensors"),
            devices=devices.splitlines(),
            versions=versions.strip(),
            host_run=str(ROOT),
        ),
    )


def campaign():
    """Resume the development run, freeze its settings, then run the eligible held-out orders."""
    release = Path.cwd()
    if not (release / "scripts/citb_worker.py").exists():
        release = Path(__file__).resolve().parents[2]
    worker = release / "scripts/citb_worker.py"
    if not worker.exists():
        raise SystemExit("Run the campaign from its source checkout on the GPU host.")
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / "campaign.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    devices = [
        int(s)
        for s in subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True
        ).split()
    ]
    env = {**os.environ, "CITB_ROOT": str(ROOT)}

    def call(device, *args):
        subprocess.run([sys.executable, str(worker), str(device), *map(str, args)], env=env, check=True)

    def pool(jobs):
        waiting = Queue()
        for j in jobs:
            waiting.put(j)

        def consume(device):
            while True:
                try:
                    job = waiting.get_nowait()
                except Empty:
                    return
                print(f"GPU {device}: {' '.join(map(str, job))}", flush=True)
                call(device, *job)

        with ThreadPoolExecutor(max_workers=min(len(jobs), len(devices))) as executor:
            list(executor.map(consume, devices[: len(jobs)]))

    def reference_jobs(h, o):
        return [("reference", h, o, idx, 4) for idx in range(4)]

    def trajectory_jobs(h, o):
        return [("trajectory", h, o, p, h) for p in CONFIG["policies"]]

    def freeze(path, value):
        if path.exists() and read(path) != value:
            raise ValueError(f"Frozen experiment settings changed: {path}")
        save(path, value)

    print("CITB campaign directory", ROOT, flush=True)
    packages = ROOT / "packages"
    if not all((packages / name).is_dir() for name in ("rouge_score", "nltk", "absl", "joblib")):
        packages.mkdir(exist_ok=True)
        subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--user",
                f"{os.getuid()}:{os.getgid()}",
                "-v",
                f"{packages}:/pkgs",
                CONFIG["image"],
                "python",
                "-m",
                "pip",
                "install",
                "--no-cache-dir",
                "--no-deps",
                "--target",
                "/pkgs",
                "rouge-score==0.1.2",
                "nltk==3.9.2",
                "absl-py==2.3.1",
                "joblib==1.5.2",
            ],
            check=True,
        )
    if not (ROOT / "scorer-source.json").exists():
        from .fetch import fetch_scorer

        fetch_scorer()
    if not (ROOT / "data-manifest.json").exists():
        from .fetch import fetch

        fetch()
        call("cpu", "prepare")
    if not (ROOT / "warm/done.json").exists():
        call(devices[0], "warm")
    if not (ROOT / "preflight.json").exists():
        call(devices[0], "preflight")
    warm = read(ROOT / "warm/done.json")
    record_release(release, warm)
    if not (ROOT / "forecast-19.json").exists():
        chosen = ("sequential", "dream-quarter", "dream-full")
        pool([("trajectory", 19, 1, p, 1) for p in chosen] + [("baseline", 19, 1)] + reference_jobs(19, 1))
        root = ROOT / "trajectories/19/1"
        measured = {p: read(root / p / "progress.json")["wall_seconds"] for p in chosen}
        # Development controls are calibrated to the corresponding dream time.
        first_task_projection = (
            measured["sequential"] + 2 * measured["dream-quarter"] + 3 * measured["dream-full"]
        )
        refs = sum(read(p)["seconds"] for p in (ROOT / "references/19/1").glob("*.json.gz"))
        forecast = dict(
            warmup=warm["history"],
            first_task_seconds=measured,
            projected_19_trajectory_gpu_hours=first_task_projection * 19 * 3 / 3600,
            measured_19_development_reference_seconds=refs,
            basis="First complete development task including all decoding and checkpoint I/O. Milestones and output lengths vary.",
        )
        save(ROOT / "forecast-19.json", forecast)
        print("Measured first-task forecast", forecast, flush=True)
    if not (ROOT / "rates.json").exists():
        call(devices[0], "calibrate")
    restarts = [
        ("full-restart", p)
        for p in ("dream-full", "replay-full")
        if not (ROOT / "full-restarts" / (p + ".json")).exists()
    ]
    if restarts:
        pool(restarts)
    if not all((ROOT / p).exists() for p in ("development-gate.json", "analysis/19-1.json")):
        pool(trajectory_jobs(19, 1))
        call("cpu", "analyze", 19, 1)
    gate = read(ROOT / "development-gate.json")
    freeze(
        ROOT / "frozen.json",
        dict(
            signature=warm["signature"],
            settings=CONFIG,
            calibration=read(ROOT / "rates.json"),
            gate=gate,
            data_hash=read(ROOT / "data-manifest.json")["bank_hash"],
        ),
    )

    def confirm(h):
        if all((ROOT / "analysis" / f"{h}-{o}.json").exists() for o in (2, 3)):
            return
        pool(
            [
                ("baseline", h, 2),
                *reference_jobs(h, 2),
                *reference_jobs(h, 3),
                *trajectory_jobs(h, 2),
                *trajectory_jobs(h, 3),
            ]
        )
        for order in (2, 3):
            call("cpu", "analyze", h, order)

    confirm(19)
    if gate["advance"]:
        if not (ROOT / "forecast-38.json").exists():
            short = sum(
                read(p)["update_seconds"] + read(p)["audit_seconds"]
                for p in (ROOT / "trajectories/19").glob("*/*/stage-*.json.gz")
            )
            save(
                ROOT / "forecast-38.json",
                dict(
                    measured_short_gpu_hours=short / 3600,
                    projected_range_gpu_hours=[2 * short / 3600, 4 * short / 3600],
                    basis="Twice as many arrivals. The number of prompts scored at each arrival also doubles.",
                ),
            )
        if not (ROOT / "analysis/38-1.json").exists():
            pool([("baseline", 38, 1), *reference_jobs(38, 1), *trajectory_jobs(38, 1)])
            call("cpu", "analyze", 38, 1)
        confirm(38)
    horizons = [19, 38] if gate["advance"] else [19]
    for h in horizons:
        missing = [
            ("reference-three-pass", h, order, shard, 4)
            for order in (1, 2, 3)
            if len(list((ROOT / "references-three-pass" / str(h) / str(order)).glob("*.json.gz"))) != h
            for shard in range(4)
        ]
        if missing:
            pool(missing)
    if not (ROOT / "generation-batch-check.json").exists():
        call(devices[0], "audit-batching")
    save(
        ROOT / "complete.json",
        dict(
            signature=warm["signature"],
            horizons=horizons,
            gate=gate,
            completed_epoch=time(),
        ),
    )
    print("CITB campaign complete", flush=True)

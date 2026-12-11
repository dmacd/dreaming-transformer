"""Run independent adapter ranks, rate sweeps and seed-zero comparisons, with one exclusive GPU per fit."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
from heapq import heappop, heappush
from itertools import count
from threading import Condition
from statistics import mean
import subprocess
import sys
import time

import torch
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

from dreaming_transformer.checkpoints import write_json
from dreaming_transformer.data import DOMAINS
from dreaming_transformer.schedule import ARMS, lora_arm_names
from verify_lora_355m import digest


RATES = (0.00003, 0.0001, 0.0004, 0.001)
DAYS = 38


@dataclass(frozen=True)
class Study:
    rank: int
    root: Path

    @property
    def arms(self) -> tuple[str, str]:
        return lora_arm_names(self.rank)


class GpuPool:
    """Lease one exclusive GPU per fit and admit newly eligible official fits before queued calibration."""

    def __init__(self, devices: list[str]):
        if not devices or len(set(devices)) != len(devices):
            raise ValueError("Expose distinct physical GPUs")
        self.free = deque(devices)
        self.waiters = []
        self.sequence = count()
        self.condition = Condition()

    @contextmanager
    def claim(self, priority: int):
        with self.condition:
            ticket = (priority, next(self.sequence))
            heappush(self.waiters, ticket)
            self.condition.wait_for(lambda: self.free and self.waiters[0] == ticket)
            heappop(self.waiters)
            device = self.free.popleft()
            self.condition.notify_all()
        try:
            yield device
        finally:
            with self.condition:
                self.free.append(device)
                self.condition.notify_all()


def read(path: Path):
    return json.loads(path.read_text())


def endpoint(row: dict) -> float:
    return mean(row["eval"][name]["ce"] for name in DOMAINS)


def audit_run(folder: Path, arm: str, until: int, orders: list[dict]) -> list[dict]:
    """Check every actual real minibatch against a reconstruction of the original dense schedule."""
    records = read(folder / "records.json")
    if [r["night"] for r in records] != list(range(until + 1)):
        raise ValueError(f"Incomplete nightly record at {folder}")
    for record, expected in zip(records[1:], orders[:until], strict=True):
        night = record["night"]
        trace = read(folder / f"batches/night-{night:04d}.json")
        observed = [batch for kind, _, batch in trace["updates"] if kind == "text"]
        if (digest(trace["current_windows"]) != expected["admissions"]
                or digest(observed) != expected["real_minibatches"]):
            raise ValueError(f"Real passages or minibatch order changed at {folder} on night {night}")
        kinds = [u[0] for u in trace["updates"]]
        required = (["text", "dream"] * 114 + ["block_dream"] * 160 if ARMS[arm].anchor == "fixed" else ["text"] * 114)
        if kinds != required or record["day"]["pools"] != ([2048] if ARMS[arm].anchor == "fixed" else []):
            raise ValueError(f"Dream or text budget changed at {folder} on night {night}")
    return records


def fit(study: Study, folder: Path, arm: str, rate: float, *, available: GpuPool, priority: int = 0,
        official: bool = False, until: int = DAYS) -> list[dict]:
    """Join an existing fit or own its worker and ledger through a successful audit."""
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / ".fit-owner.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX)
        ledger = folder / "usage.json"
        attempts = read(ledger) if ledger.exists() else []
        if attempts and attempts[-1]["exit_code"] == 0 and attempts[-1]["until"] == until:
            orders = read(study.root / "input-audit.json")["official_orders" if official else "development_orders"]
            return audit_run(folder, arm, until, orders)
        with available.claim(priority) as device:
            return run_worker(study, folder, arm, rate, official=official, until=until, device=device, attempts=attempts)


def run_worker(study: Study, folder: Path, arm: str, rate: float, *, official: bool, until: int, device: str,
               attempts: list[dict]) -> list[dict]:
    """Run or resume one fit, recording wall time including setup and nightly checkpoint writes."""
    orders = read(study.root / "input-audit.json")["official_orders" if official else "development_orders"]
    ledger = folder / "usage.json"
    reference = read(Path("/dream/manifest.json"))
    cmd = [sys.executable, "-u", "-m", "dreaming_transformer", "run", "--profile", "colab",
           "--model", reference["model"], "--revision", reference["revision"], "--arm", arm,
           "--seed", "0" if official else "1", "--lr", str(rate), "--days", str(DAYS), "--until-night", str(until),
           "--data", "/data" if official else str(study.root / "development-data"), "--output", str(folder),
           "--record-batches", "--checkpoint-every", "1"]
    if (folder / "checkpoints/latest.json").is_file():
        cmd.append("--resume")
    elif (folder / "manifest.json").exists():
        # A worker lost before its first checkpoint has no recoverable updates.
        old = folder / f"interrupted-before-night-one-{time.time_ns()}"
        old.mkdir()
        for path in list(folder.iterdir()):
            if path != old and path.name not in ("usage.json", "worker.log", ".fit-owner.lock") and not path.name.startswith("interrupted-"):
                path.rename(old / path.name)
    if attempts and attempts[-1]["exit_code"] is None:
        attempts[-1]["exit_code"] = "interrupted"
    attempt = {"start_utc": datetime.now(timezone.utc).isoformat(), "until": until, "seconds": 0.0, "exit_code": None}
    attempt["gpu"] = device
    attempts.append(attempt)
    write_json(ledger, attempts)
    label = str(folder.relative_to(study.root))
    print(f"Starting {label}. Nightly results and logs are in {folder}", flush=True)
    start = time.monotonic()
    last = -1
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": device}
    with (folder / "worker.log").open("a") as log, subprocess.Popen(cmd, env=environment, stdout=log, stderr=subprocess.STDOUT) as process:
        while True:
            try:
                process.wait(timeout=18)
            except subprocess.TimeoutExpired:
                pass
            attempt["seconds"] = time.monotonic() - start
            attempt["exit_code"] = process.returncode
            write_json(ledger, attempts)
            path = folder / "records.json"
            if path.exists():
                records = read(path)
                latest = records[-1]
                night = latest["night"]
                if night != last:
                    eta = mean(r["seconds_total"] for r in records[1:]) * (until - night) if night else None
                    status = {"phase": label, "arm": arm, "rate": rate, "night": night, "until": until,
                              "phase_eta_seconds": eta, "loss": latest["eval"],
                              "utc": datetime.now(timezone.utc).isoformat()}
                    write_json(folder / "progress.json", status)
                    write_json(study.root / "progress.json", status)
                    print(f"{label} [{night}/{until}] mean {endpoint(latest):.5f} nats"
                          + (f", phase ETA {eta/60:.1f} min" if eta is not None else ""), flush=True)
                    last = night
            if process.returncode is not None:
                break
    if attempt["exit_code"] != 0:
        raise RuntimeError(f"{label} exited {attempt['exit_code']}; see {folder}/worker.log")
    return audit_run(folder, arm, until, orders)


def recovery_check(study: Study, available: GpuPool) -> None:
    """Compare a real interrupted and continuous 355M night, including generated passages and Adam state."""
    root = study.root / "checks"
    target = root / "recovery-audit.json"
    if target.exists():
        return
    def resume_after_one():
        split = root / "resumed"
        prior = read(split / "usage.json") if (split / "usage.json").is_file() else []
        if not any(attempt["until"] == 2 for attempt in prior):
            fit(study, split, study.arms[0], 0.0004, until=1, available=available)
        return fit(study, split, study.arms[0], 0.0004, until=2, available=available)

    with ThreadPoolExecutor(max_workers=3) as workers:
        full = workers.submit(fit, study, root / "continuous", study.arms[0], 0.0004, until=2, available=available)
        recovered = workers.submit(resume_after_one)
        paired_text = workers.submit(fit, study, root / "text", study.arms[1], 0.0004, until=1, available=available)
        continuous, resumed = full.result(), recovered.result()
        paired_text.result()
    science = ("eval", "drift", "kl_bed", "losses", "dream_hashes", "held_hash", "grad_norm_mean")
    for key in science:
        if continuous[-1][key] != resumed[-1][key]:
            raise ValueError(f"Resuming from night one changed {key} on night two")
    states = []
    for name in ("continuous", "resumed"):
        pointer = read(root / name / "checkpoints/latest.json")["directory"]
        state = root / name / "checkpoints" / pointer
        # Read back all serialized factors and Adam tensors, independently of the training process.
        temporary = root / f"{name}-readback.pt"
        dcp_to_torch_save(state, temporary)
        states.append(torch.load(temporary, map_location="cpu", weights_only=True))
        temporary.unlink()
    torch.testing.assert_close(states[0]["learner"], states[1]["learner"], rtol=0, atol=0)
    torch.testing.assert_close(states[0]["optimizer"]["state"], states[1]["optimizer"]["state"], rtol=0, atol=0)
    write_json(target, {"continuous_and_resumed_night": 2, "identical_science": list(science),
                        "identical_adapter_and_adam_tensors": True, "real_order_verified": True})


def fit_grid(study: Study, jobs: list[tuple[str, float]], available: GpuPool, *, official: bool = False) -> dict:
    """Audit finished jobs and give each pending training process a separate visible physical GPU."""
    if not jobs:
        return {}
    def evaluate(job):
        arm, rate = job
        folder = study.root / "official" / arm if official else study.root / "development" / arm / f"{rate:g}"
        # Newly locked fits and boundary trials can unblock an entire method.
        if official or rate not in RATES:
            priority = 1
        elif (arm == study.arms[0] and rate != RATES[-1]) or (arm == study.arms[1] and rate == RATES[0]):
            priority = 2
        else:
            priority = 3
        rows = fit(study, folder, arm, rate, official=official, available=available, priority=priority)
        if official and rows[0]["eval"] != read(Path("/dream/records.json"))[0]["eval"]:
            raise ValueError("Official run did not reproduce the archived pretrained evaluation")
        result = endpoint(rows[-1])
        if not math.isfinite(result):
            raise ValueError(f"Nonfinite endpoint in {folder}")
        return job, result

    with ThreadPoolExecutor(max_workers=len(jobs)) as workers:
        return dict(workers.map(evaluate, jobs))


def run_arm(study: Study, arm: str, available: GpuPool) -> dict:
    """Lock one method's rate from its own development data and immediately run its official fit."""
    scores = fit_grid(study, [(arm, rate) for rate in RATES], available)
    tested = {rate: loss for (_, rate), loss in scores.items()}
    winner = min(tested, key=lambda r: (tested[r], r))
    edge = {RATES[0]: 0.00001, RATES[-1]: 0.003}.get(winner)
    if edge is not None:
        tested[edge] = fit_grid(study, [(arm, edge)], available)[arm, edge]
    selected = {"rate": min(tested, key=lambda r: (tested[r], r)), "scores": tested}
    path = study.root / "development" / arm / "selection.json"
    if path.is_file():
        if read(path) != json.loads(json.dumps(selected)):
            raise ValueError(f"Previously locked selection differs for {arm}")
    else:
        write_json(path, selected)
    paths = {a: study.root / "development" / a / "selection.json" for a in study.arms}
    if all(p.is_file() for p in paths.values()):
        write_json(study.root / "rates.json", {a: read(p) for a, p in paths.items()})
    fit_grid(study, [(arm, selected["rate"])], available, official=True)
    return selected


def verify(study: Study, available: GpuPool) -> None:
    """Audit the shared inputs and real teacher before using the rank for training."""
    path = study.root / "teacher-audit.json"
    if not path.is_file():
        with available.claim(0) as device:
            env = {**os.environ, "LORA_RANK": str(study.rank), "CUDA_VISIBLE_DEVICES": device}
            subprocess.run([sys.executable, "-u", str(Path(__file__).with_name("verify_lora_355m.py"))], env=env, check=True)
    if ((study.root / "input-audit.json").read_bytes() != Path("/r8-input-audit.json").read_bytes()
            or read(path)["trainable_parameters"] != 393_216 * study.rank):
        raise ValueError(f"Data, order or teacher differs for rank {study.rank}")


def run_study(study: Study, available: GpuPool) -> None:
    """Advance each arm of one rank independently on the shared pool."""
    with (study.root / ".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify(study, available)
        recovery_check(study, available)
        with ThreadPoolExecutor(max_workers=len(study.arms)) as pipelines:
            results = [pipelines.submit(run_arm, study, arm, available) for arm in study.arms]
            for outcome in results:
                outcome.result()
        selections = read(study.root / "rates.json")
        write_json(study.root / "complete.json", {"rates": selections, "official_nights": DAYS, "official_seed": 0})
        print(f"Rank {study.rank} completed and audited both official 38-day runs.", flush=True)


def run(studies: list[Study], devices: list[str]) -> None:
    """Give all ready ranks, methods and learning rates access to the same exclusive physical GPUs."""
    if not studies or len({s.rank for s in studies}) != len(studies):
        raise ValueError("Choose distinct adapter ranks")
    pool = GpuPool(devices)
    with ThreadPoolExecutor(max_workers=len(studies)) as workers:
        futures = [workers.submit(run_study, study, pool) for study in studies]
        for future in futures:
            future.result()


if __name__ == "__main__":
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible else subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True).splitlines()
    ranks = [int(r) for r in os.environ["LORA_RANKS"].split(",")]
    run([Study(rank, Path("/studies") / f"lora-r{rank}-355m") for rank in ranks], devices)

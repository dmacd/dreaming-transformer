"""Run one adapter rank's development sweep and seed-zero comparison, with one exclusive GPU per fit."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
from queue import Queue
from statistics import mean
import subprocess
import sys
import time

import torch
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

from dreaming_transformer.checkpoints import write_json
from dreaming_transformer.data import DOMAINS
from verify_lora_355m import ARMS, RANK, STUDY, digest


RATES = (0.00003, 0.0001, 0.0004, 0.001)
DAYS = 38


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
        required = (["text", "dream"] * 114 + ["block_dream"] * 160 if arm == ARMS[0] else ["text"] * 114)
        if kinds != required or record["day"]["pools"] != ([2048] if arm == ARMS[0] else []):
            raise ValueError(f"Dream or text budget changed at {folder} on night {night}")
    return records


def fit(folder: Path, arm: str, rate: float, *, official: bool = False, until: int = DAYS,
        available: Queue | None = None) -> list[dict]:
    """Join an existing fit or own its worker and ledger through a successful audit."""
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / ".fit-owner.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX)
        ledger = folder / "usage.json"
        attempts = read(ledger) if ledger.exists() else []
        if attempts and attempts[-1]["exit_code"] == 0 and attempts[-1]["until"] == until:
            orders = read(STUDY / "input-audit.json")["official_orders" if official else "development_orders"]
            return audit_run(folder, arm, until, orders)
        device = available.get() if available is not None else None
        try:
            return run_worker(folder, arm, rate, official=official, until=until, device=device, attempts=attempts)
        finally:
            if available is not None:
                available.put(device)


def run_worker(folder: Path, arm: str, rate: float, *, official: bool, until: int, device: str | None,
               attempts: list[dict]) -> list[dict]:
    """Run or resume one fit, recording wall time including setup and nightly checkpoint writes."""
    orders = read(STUDY / "input-audit.json")["official_orders" if official else "development_orders"]
    ledger = folder / "usage.json"
    reference = read(Path("/dream/manifest.json"))
    cmd = [sys.executable, "-u", "-m", "dreaming_transformer", "run", "--profile", "colab",
           "--model", reference["model"], "--revision", reference["revision"], "--arm", arm,
           "--seed", "0" if official else "1", "--lr", str(rate), "--days", str(DAYS), "--until-night", str(until),
           "--data", "/data" if official else str(STUDY / "development-data"), "--output", str(folder),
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
    if device is not None:
        attempt["gpu"] = device
    attempts.append(attempt)
    write_json(ledger, attempts)
    label = str(folder.relative_to(STUDY))
    print(f"Starting {label}. Nightly results and logs are in {folder}", flush=True)
    start = time.monotonic()
    last = -1
    environment = os.environ if device is None else {**os.environ, "CUDA_VISIBLE_DEVICES": device}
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
                    write_json(STUDY / "progress.json", status)
                    print(f"{label} [{night}/{until}] mean {endpoint(latest):.5f} nats"
                          + (f", phase ETA {eta/60:.1f} min" if eta is not None else ""), flush=True)
                    last = night
            if process.returncode is not None:
                break
    if attempt["exit_code"] != 0:
        raise RuntimeError(f"{label} exited {attempt['exit_code']}; see {folder}/worker.log")
    return audit_run(folder, arm, until, orders)


def recovery_check(available: Queue) -> None:
    """Compare a real interrupted and continuous 355M night, including generated passages and Adam state."""
    root = STUDY / "checks"
    target = root / "recovery-audit.json"
    if target.exists():
        return
    def resume_after_one():
        split = root / "resumed"
        prior = read(split / "usage.json") if (split / "usage.json").is_file() else []
        if not any(attempt["until"] == 2 for attempt in prior):
            fit(split, ARMS[0], 0.0004, until=1, available=available)
        return fit(split, ARMS[0], 0.0004, until=2, available=available)

    with ThreadPoolExecutor(max_workers=3) as workers:
        full = workers.submit(fit, root / "continuous", ARMS[0], 0.0004, until=2, available=available)
        recovered = workers.submit(resume_after_one)
        paired_text = workers.submit(fit, root / "text", ARMS[1], 0.0004, until=1, available=available)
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


def fit_grid(jobs: list[tuple[str, float]], available: Queue, *, official: bool = False) -> dict:
    """Audit finished jobs and give each pending training process a separate visible physical GPU."""
    if not jobs:
        return {}
    def evaluate(job):
        arm, rate = job
        folder = STUDY / "official" / arm if official else STUDY / "development" / arm / f"{rate:g}"
        rows = fit(folder, arm, rate, official=official, available=available)
        if official and rows[0]["eval"] != read(Path("/dream/records.json"))[0]["eval"]:
            raise ValueError("Official run did not reproduce the archived pretrained evaluation")
        result = endpoint(rows[-1])
        if not math.isfinite(result):
            raise ValueError(f"Nonfinite endpoint in {folder}")
        return job, result

    with ThreadPoolExecutor(max_workers=len(jobs)) as workers:
        return dict(workers.map(evaluate, jobs))


def run_arm(arm: str, available: Queue) -> dict:
    """Lock one method's rate from its own development data and immediately run its official fit."""
    scores = fit_grid([(arm, rate) for rate in RATES], available)
    tested = {rate: loss for (_, rate), loss in scores.items()}
    winner = min(tested, key=lambda r: (tested[r], r))
    edge = {RATES[0]: 0.00001, RATES[-1]: 0.003}.get(winner)
    if edge is not None:
        tested[edge] = fit_grid([(arm, edge)], available)[arm, edge]
    selected = {"rate": min(tested, key=lambda r: (tested[r], r)), "scores": tested}
    path = STUDY / "development" / arm / "selection.json"
    if path.is_file():
        if read(path) != json.loads(json.dumps(selected)):
            raise ValueError(f"Previously locked selection differs for {arm}")
    else:
        write_json(path, selected)
    paths = {a: STUDY / "development" / a / "selection.json" for a in ARMS}
    if all(p.is_file() for p in paths.values()):
        write_json(STUDY / "rates.json", {a: read(p) for a, p in paths.items()})
    fit_grid([(arm, selected["rate"])], available, official=True)
    return selected


def run() -> None:
    """Give each arm its own dependency chain on a shared pool of exclusive GPU slots."""
    with (STUDY / ".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not all((STUDY / f).is_file() for f in ("input-audit.json", "teacher-audit.json")):
            raise ValueError("Complete the pinned-data and real-teacher verification first")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        devices = (visible.split(",") if visible else subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True).splitlines())
        if not devices or len(set(devices)) != len(devices):
            raise ValueError("Expose a distinct physical GPU per parallel worker")
        available = Queue()
        for device in devices:
            available.put(device)
        if read(STUDY / "teacher-audit.json")["trainable_parameters"] != 393_216 * RANK:
            raise ValueError("The teacher audit belongs to another adapter rank")
        recovery_check(available)
        with ThreadPoolExecutor(max_workers=len(ARMS)) as pipelines:
            results = [pipelines.submit(run_arm, arm, available) for arm in ARMS]
            for outcome in results:
                outcome.result()
        selections = read(STUDY / "rates.json")
        write_json(STUDY / "complete.json", {"rates": selections, "official_nights": DAYS, "official_seed": 0})
        print("Completed and audited both official 38-day runs.", flush=True)


if __name__ == "__main__":
    run()

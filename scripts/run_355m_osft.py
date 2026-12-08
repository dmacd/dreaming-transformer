"""Train fixed-rank OSFT across the archived GPT-2 stream under the dreaming time budget."""

import json
import math
import os
from pathlib import Path
import time

import torch

from dreaming_transformer.checkpoints import write_json
from dreaming_transformer.demand_replay import text_update
from dreaming_transformer.models import CausalModel
from dreaming_transformer.osft import SGD_LR, check_displacement, constrain, materialize
from dreaming_transformer.randomness import generator
from stream_355m import ArchivedStudy

RESULT = Path("/result")


def train_lesson(model: CausalModel, rows: torch.Tensor, day: int, deadline: float, step_seconds: float,
                 trace_path: Path) -> tuple[int, float]:
    """Read the arriving rows in order, then shuffle only today's passages for each additional pass."""
    optimizer = torch.optim.SGD((p for p in model.network.parameters() if p.requires_grad), lr=SGD_LR)
    shuffle = generator(0, day, "osft-current-day")
    order = torch.arange(len(rows))
    steps = 0
    with trace_path.open("w") as trace:
        while True:
            for indices in order.split(16):
                start = time.monotonic()
                loss = text_update(model, optimizer, rows[indices].to(model.parallel.device))
                if not math.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite OSFT text loss on day {day}, update {steps+1}")
                trace.write(json.dumps({"rows": indices.tolist(), "loss": loss}, separators=(",", ":")) + "\n")
                steps += 1
                step_seconds = .85 * step_seconds + .15 * (time.monotonic() - start)
                if steps * 16 >= len(rows) and time.monotonic() + .5 * step_seconds >= deadline:
                    return steps, step_seconds
            trace.flush()
            order = torch.randperm(len(rows), generator=shuffle)


def run() -> None:
    """Recompute the protected directions at each day boundary and publish one recoverable dense checkpoint."""
    start_unix = float(os.environ["WORKER_START"])
    prior_seconds = float(os.environ["PRIOR_SECONDS"])
    def elapsed() -> float:
        return prior_seconds + time.time() - start_unix

    budget = json.loads(Path("/budget/uniform-budget.json").read_text())
    target = budget["target_seconds"]
    calibration = json.loads(Path("/budget/calibration/usage.json").read_text())[-1]
    teardown = calibration["seconds"] - calibration["day_finished_seconds"]["6"]
    traces = RESULT / "batches"
    traces.mkdir(exist_ok=True)
    print(f"Daily checkpoints and held-out losses in {RESULT}. Current-day training batches in {traces}.", flush=True)
    study = ArchivedStudy.load()
    model = study.model()
    start = time.monotonic()
    base = study.eval(model)
    if base != json.loads(Path("/dream/records.json").read_text())[0]["eval"]:
        raise ValueError("OSFT starting predictions differ from the archived dreamer")
    clock = {"evaluate": time.monotonic() - start, "merge": 1., "save": 3., "step": .28}
    records = [{"night": 0, "eval": base}]
    recovery = RESULT / "checkpoint.pt"
    if recovery.exists():
        state = torch.load(recovery, map_location="cpu", mmap=True, weights_only=True)
        model.network.load_state_dict(state["model"])
        records, clock = state["records"], state["clock"]
        del state
        if study.eval(model) != records[-1]["eval"]:
            raise ValueError("Recovered weights disagree with the last committed evaluation")
        print(f"Resuming after day {records[-1]['night']} from the verified dense weights.", flush=True)
    manifest = {"method": "fixed-rank OSFT", "seed": 0, "model": study.original["model"],
                "revision": study.original["revision"], "data_hashes": study.original["data_hashes"],
                "arrival_sha256": budget["arrival_sha256"], "target_seconds": target, "preserved_rank_fraction": .5,
                "basis": "current dense model at the start of each day, including day 1", "batch_size": 16,
                "optimizer": "projected SGD", "learning_rate": SGD_LR, "gradient_clip": 1.,
                "training": "all 608 in admission order, then shuffled passes of the current day until its time is used",
                "time_accounting": "Docker launch to exit, including setup, evaluation, daily merges and checkpoints"}
    write_json(RESULT / "manifest.json", manifest)
    write_json(RESULT / "records.json", records)
    for number in range(len(records), 39):
        day = study.day(number)
        end = time.monotonic() + (target - elapsed() - teardown) / (39 - number)
        train_until = end - clock["evaluate"] - clock["merge"] - clock["save"]
        example = day.train[:1, :16].long().to(model.parallel.device)
        start = time.monotonic()
        installed = constrain(model, example)
        decomposition = time.monotonic() - start
        print(f"Day {number}/38 {day.spec.domain}: protected directions set, "
              f"{max(0, train_until-time.monotonic()):.0f}s for current text, "
              f"overall ETA {max(0,target-elapsed())/60:.1f} min.", flush=True)
        start = time.monotonic()
        updates, clock["step"] = train_lesson(model, day.train, number, train_until, clock["step"],
                                              traces / f"day-{number:02d}.jsonl")
        training = time.monotonic() - start
        start = time.monotonic()
        displacement = check_displacement(model)
        merge_error, checked_merge, merge_tv = materialize(model, example)
        clock["merge"] = time.monotonic() - start
        start = time.monotonic()
        scores = study.eval(model)
        if any(not math.isfinite(s["ce"]) for s in scores.values()):
            raise FloatingPointError(f"Nonfinite OSFT evaluation on day {number}")
        clock["evaluate"] = time.monotonic() - start
        records.append({"night": number, "domain": day.spec.domain, "eval": scores,
                        "fresh_available": len(day.train), "learner_updates": updates, "decomposition_seconds": decomposition,
                        "training_seconds": training, "merge_seconds": clock["merge"], "evaluation_seconds": clock["evaluate"],
                        "implementation": installed, "projection_check": displacement, "max_merge_logit_error": merge_error,
                        "checked_merge_logit_error": checked_merge, "max_merge_tv": merge_tv})
        start = time.monotonic()
        temporary = recovery.with_suffix(".pt.part")
        with temporary.open("wb") as file:
            torch.save({"model": model.network.state_dict(), "records": records, "clock": clock}, file)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(recovery)
        clock["save"] = time.monotonic() - start
        write_json(RESULT / "records.json", records)
        print(f"[{'#' * (20 * number // 38):<20}] day {number}/38 complete, {updates} updates, "
              f"{elapsed()/60:.1f} min used, ETA {max(0., target-elapsed())/60:.1f} min.", flush=True)


if __name__ == "__main__":
    run()

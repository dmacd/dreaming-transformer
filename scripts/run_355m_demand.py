"""Run the streaming Replay on Demand comparison for the frozen dreaming GPU budget."""

import json
import os
from pathlib import Path
from random import Random
import time

import torch

from dreaming_transformer.checkpoints import write_json
from dreaming_transformer.demand_replay import DemandReplay
from stream_355m import ArchivedStudy

RESULT = Path("/result")


def checkpoint(policy: DemandReplay, records: list, clock: dict) -> None:
    """Atomically save both learners, both optimizers, the archive's losses and the RNG state."""
    partial = RESULT / "checkpoint.pt.part"
    torch.save({"learner": policy.learner.network.state_dict(), "specialist": policy.specialist.network.state_dict(),
                "learner_optimizer": policy.learner_optimizer.state_dict(),
                "specialist_optimizer": policy.specialist_optimizer.state_dict(), "rng": policy.sampler.getstate(),
                "pretrained_losses": policy.pretrained_losses, "records": records, "clock": clock}, partial)
    partial.replace(RESULT / "checkpoint.pt")


def restore(study: ArchivedStudy, policy: DemandReplay) -> tuple[list, dict]:
    """Restore models and reconstruct the admitted CPU archive through the latest complete checkpoint."""
    saved = torch.load(RESULT / "checkpoint.pt", map_location="cpu", weights_only=True, mmap=True)
    for name in ("learner", "specialist"):
        getattr(policy, name).network.load_state_dict(saved[name])
        getattr(policy, name + "_optimizer").load_state_dict(saved[name + "_optimizer"])
    policy.sampler.setstate(saved["rng"])
    for row in saved["records"][1:]:
        policy.history.extend(study.day(row["night"]).train.unbind())
    policy.pretrained_losses.extend(saved["pretrained_losses"])
    if len(policy.history) != len(policy.pretrained_losses):
        raise ValueError("Incomplete historical reference at recovery")
    return saved["records"], saved["clock"]


def lesson(policy: DemandReplay, day, finish_training: float, step_seconds: float, trace) -> tuple[int, int, float, float]:
    """Spend this day's training allocation across successive arrivals without looking past the current batch."""
    start = time.monotonic()
    updates = old_selections = 0
    reference_seconds = 0.
    for batch_number, rows in enumerate(day.train.split(16), 1):
        cutoff = len(policy.history)
        fresh = rows.to(policy.learner.parallel.device)
        deadline = start + (finish_training - start) * batch_number / 38
        reference_start = time.monotonic()
        fresh_ref, old_ref = policy.admit(fresh)
        reference_seconds += time.monotonic() - reference_start
        selected_batches = []
        while True:
            step_start = time.monotonic()
            selected = policy.select_and_train(fresh, fresh_ref)
            duration = time.monotonic() - step_start
            step_seconds = .85 * step_seconds + .15 * duration
            updates += 1
            old_selections += sum(i < cutoff for i in selected["selected"])
            selected_batches.append(selected)
            if time.monotonic() + step_seconds / 2 >= deadline:
                break
        trace.write(json.dumps({"arrival": cutoff // 16, "fresh_specialist_ce": fresh_ref.tolist(),
                                "fresh_pretrained_ce": old_ref.tolist(), "updates": selected_batches},
                               separators=(",", ":"), allow_nan=False) + "\n")
        trace.flush()
        policy.archive(rows, old_ref)
    return updates, old_selections, reference_seconds, step_seconds


def run() -> None:
    """Train and score one chronological run, charging reference fitting, selection, I/O and evaluation."""
    start_unix = float(os.environ["WORKER_START"])
    prior = float(os.environ["PRIOR_SECONDS"])
    budget = json.loads(Path("/budget/uniform-budget.json").read_text())
    target = budget["target_seconds"]
    calibration = json.loads(Path("/budget/calibration/usage.json").read_text())[-1]
    teardown = calibration["seconds"] - calibration["day_finished_seconds"]["6"]
    elapsed = lambda: prior + time.time() - start_unix

    study = ArchivedStudy.load()
    learner, specialist, pretrained = (study.model() for _ in range(3))
    pretrained.network.requires_grad_(False)
    lr = study.original["options"]["learning_rate"]
    def optimizer(model):
        return torch.optim.Adam(model.network.parameters(), lr=lr)
    policy = DemandReplay(learner, optimizer(learner), specialist, optimizer(specialist), pretrained, Random(0), [], [])
    write_json(RESULT / "manifest.json", {"method": "streaming Replay on Demand", "model": study.original["model"],
               "revision": study.original["revision"], "seed": 0, "data_hashes": study.original["data_hashes"],
               "arrival_sha256": budget["arrival_sha256"], "target_seconds": target, "learning_rate": lr,
               "batch_size": 16, "candidate_counts": [16, 16], "specialist_passes_per_arrival": 3,
               "replay_reference": "original pretrained model", "time_schedule": "equal time per arrival; no padding",
               "calibration_teardown_seconds": teardown})
    initial = time.monotonic()
    baseline = study.eval(learner)
    if baseline != json.loads(Path("/dream/records.json").read_text())[0]["eval"]:
        raise ValueError("The starting evaluation differs from the archived dreamer")
    clock = {"evaluation": time.monotonic() - initial, "checkpoint": 5., "step": .4}
    records = [{"night": 0, "eval": baseline}]
    if (RESULT / "checkpoint.pt").exists():
        records, clock = restore(study, policy)
    write_json(RESULT / "records.json", records)
    print(f"Training and scoring through day 38. Live passage-level traces in {RESULT}/arrivals", flush=True)
    traces = RESULT / "arrivals"
    traces.mkdir(exist_ok=True)
    for number in range(len(records), 39):
        remaining = target - elapsed() - teardown
        seconds_for_day = remaining / (39 - number)
        checkpoint_due = number % 6 == 0
        finish_training = time.monotonic() + seconds_for_day - clock["evaluation"] - checkpoint_due * clock["checkpoint"]
        day = study.day(number)
        with (traces / f"day-{number:02d}.jsonl").open("w") as trace:
            updates, old, reference_seconds, clock["step"] = lesson(policy, day, finish_training, clock["step"], trace)
        start_eval = time.monotonic()
        scores = study.eval(learner)
        clock["evaluation"] = .5 * (time.monotonic() - start_eval + clock["evaluation"])
        records.append({"night": number, "domain": day.spec.domain, "eval": scores, "fresh_available": len(day.train),
                        "learner_updates": updates, "old_selected": old, "reference_seconds": reference_seconds,
                        "specialist_updates": 3 * 38, "elapsed_seconds": elapsed()})
        if checkpoint_due:
            start_save = time.monotonic()
            checkpoint(policy, records, clock)
            clock["checkpoint"] = time.monotonic() - start_save
        write_json(RESULT / "records.json", records)
        print(f"[{'#' * (20 * number // 38):<20}] day {number}/38 {day.spec.domain}, "
              f"{old}/{16 * updates} old passages selected, {(target - elapsed())/60:.1f} minutes left", flush=True)
    if len(policy.history) != 23_104:
        raise ValueError("Incorrect final archive size")


if __name__ == "__main__":
    run()

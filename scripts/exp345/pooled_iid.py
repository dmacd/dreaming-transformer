"""Fit the pooled offline control on the training partition of the frozen factual stream."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
from statistics import mean
from time import monotonic

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_model_state_dict, set_model_state_dict

from dreaming_transformer.checkpoints import Checkpoints, run_lock, write_json
from dreaming_transformer.data import DataBundle, tensor_sha256
from dreaming_transformer.dated import DatedStream
from dreaming_transformer.models import ModelFamily, load_learner
from dreaming_transformer.parallel import parallel_session
from dreaming_transformer.randomness import generator
from dreaming_transformer.schedule import Protocol
from dreaming_transformer.snapshots import snapshot
from dreaming_transformer.trainer import RunOptions, Trainer

ROOT = Path(__file__).resolve().parents[2]
BUDGET = ROOT / "docs/compute-matched-180d-355m/budget.json"
MODEL = "openai-community/gpt2-medium"
REVISION = "6dcaa7a952f72f9298047fd5137cd6e4f05f41da"


def shuffled_epoch(seed, epoch, size):
    return torch.randperm(size, generator=generator(seed, epoch, "pooled_iid_epoch"))


def validation(trainer):
    by_source = {name: trainer._ce(name) for name in trainer.stream.source_names}
    loss = mean(by_source.values())
    if not math.isfinite(loss):
        raise FloatingPointError("Nonfinite monthly validation loss")
    return {"loss": loss, "sources": by_source}


def save_best(trainer, step):
    if trainer.parallel.sharded:
        destination = trainer.checkpoints.root.parent / f"best-{step}.dcp"
        dcp.save({"learner": get_model_state_dict(trainer.checkpoint_model)}, checkpoint_id=destination)
        trainer.parallel.barrier()
        return
    path = trainer.output / f"best-{step}.pt"
    temporary = path.with_suffix(".tmp")
    torch.save(trainer.learner.network.state_dict(), temporary)
    temporary.replace(path)


def load_best(trainer, step):
    if trainer.parallel.sharded:
        path = trainer.checkpoints.root.parent / f"best-{step}.dcp"
        state = {"learner": get_model_state_dict(trainer.checkpoint_model)}
        dcp.load(state, checkpoint_id=path)
        set_model_state_dict(trainer.checkpoint_model, state["learner"])
    else:
        weights = torch.load(trainer.output / f"best-{step}.pt", map_location=trainer.parallel.device,
                             weights_only=True, mmap=True)
        trainer.learner.network.load_state_dict(weights)


def primary_seconds(parallel, value):
    if parallel.size == 1:
        return value
    result = torch.tensor(value if parallel.primary else 0., dtype=torch.float64, device=parallel.device)
    dist.broadcast(result, src=0, group=parallel.tensor_group)
    return result.item()


def validate_step(trainer, state):
    point = {**validation(trainer), "updates": state["updates"], "learning_seconds": state["learning_seconds"]}
    state["validation"].append(point)
    best = state.get("best")
    if best is None or point["loss"] < best["loss"]:
        save_best(trainer, point["updates"])
        state["best"] = point
    state["above_best"] = state["above_best"] + 1 if point["loss"] > state["best"]["loss"] else 0
    return state["above_best"] >= 2


def checkpoint(trainer, state):
    state["loss_history"] = trainer.loss_history
    trainer.checkpoints.save(trainer.checkpoint_model, trainer.optimizer, None, state)
    if trainer.parallel.primary:
        suffix = "dcp" if trainer.parallel.sharded else "pt"
        parent = trainer.checkpoints.root.parent if trainer.parallel.sharded else trainer.output
        best = f"best-{state['best']['updates']}.{suffix}"
        for path in parent.glob(f"best-*.{suffix}"):
            if path.name != best and path.stem[5:].isdigit():
                if trainer.parallel.sharded:
                    shutil.rmtree(path)
                else:
                    path.unlink()
    trainer.parallel.barrier()


def measure(trainer, state, role, selected):
    index = len(state["records"])
    stream, output = trainer.stream, trainer.output
    row = {"night": index, "role": role, "updates": selected["updates"],
           "learning_seconds": selected["learning_seconds"], "eval": trainer._evaluate()}
    row["facts"] = stream.facts.score(trainer.learner, output, "pooled", index)
    if role in ("base", "selected"):
        row["daily_test"] = {d: trainer._dated_holdout(i) for i, d in enumerate(stream.calendar, 1)}
    if role != "base":
        snapshot(trainer.learner, output / "snapshots", index)
    state["records"].append(row)
    if trainer.parallel.primary:
        write_json(output / "records.json", state["records"])
    return index


def fit(args, parallel, started):
    cfg = json.loads(args.budget.read_text())
    limits, seed = cfg["iid"], args.seed
    cap = cfg["dream_learning_seconds"][str(seed)]
    whole = cfg["whole_fit_hours"][str(seed)] * 3600 / parallel.size
    if parallel.size != cfg.get("gpu_count_per_fit", 1):
        raise ValueError("The number of GPUs differs from the same-seed dreaming allocation")
    every = limits["validation_every_updates"]
    protocol = Protocol()
    model, revision = cfg.get("model", MODEL), cfg.get("revision", REVISION)
    family = ModelFamily.create(model, revision)
    stream = DatedStream(args.stream, protocol, DataBundle.load(args.data), family)
    pool = torch.cat([stream.tensors[f"train/{d}/{s}"] for d in stream.calendar for s in stream.source_names
                      if f"train/{d}/{s}" in stream.tensors])
    size, width = len(pool), protocol.batch_size
    if size != 109440 or len(stream.calendar) != 180 or width != limits["batch_size"] or size % width:
        raise ValueError("Unexpected official training partition or batch size")
    identity = {"arm": "pooled_iid", "seed": seed, "model": model, "revision": revision, "lr": limits["lr"],
                "sources": list(stream.source_names), "pool_order": "date, then manifest source, then frozen row",
                "windows": size, "pool_sha256": tensor_sha256(pool), "data": stream.data.provenance,
                "budget_sha256": sha256(args.budget.read_bytes()).hexdigest(), "image": os.environ.get("DREAMING_IMAGE_ID"),
                "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}
    path = args.output / "manifest.json"
    if path.exists():
        saved_identity = json.loads(path.read_text())
        expected = dict(identity)
        if args.extend_allocation:
            expected["script_sha256"] = "b39769c7ffbe5c6ac06cc1f859f506a735cedbe9d7289ee166ce60d613f64aed"
        if expected != saved_identity:
            raise ValueError("Pooled control configuration changed during recovery")
    else:
        if args.extend_allocation:
            raise ValueError("The whole-allocation continuation needs the original fit")
        if parallel.primary:
            write_json(path, identity)
    parallel.barrier()
    learner = load_learner(family, parallel, bfloat16=True, initialization_seed=seed,
                           checkpoint_activations=parallel.sharded)
    trainer = Trainer(learner, stream, args.output, RunOptions("finetune_nodream", seed, limits["lr"], 512, 1,
                                                              colab=not parallel.sharded, record_finite_spikes=True))
    if args.recovery:
        trainer.checkpoints = Checkpoints(args.recovery, parallel)
    state = {"updates": 0, "learning_seconds": 0.0, "records": [], "validation": [], "above_best": 0,
             "epochs": {}, "milestones": 0, "stop": None, "output": str(args.output)}
    recover = (trainer.checkpoints.root / "latest.json").exists()
    if recover and args.recovery:
        saved = json.loads((trainer.checkpoints.latest() / "run.json").read_text())
        recover = saved.get("output") == str(args.output)
        if not recover and (args.output / "progress.json").exists():
            raise ValueError("A pooled fit with published updates lost its recovery checkpoint")
    if recover:
        state = trainer.checkpoints.restore(trainer.checkpoint_model, trainer.optimizer, None)
        trainer.loss_history = state["loss_history"]
        if args.extend_allocation and not state.get("extension"):
            if state["stop"] != "learning_budget":
                raise ValueError("Only a training-time budget stop can enter the continuation")
            prior = json.loads((args.output / "selection.json").read_text())
            if parallel.primary:
                write_json(args.output / "training-budget-selection.json", prior)
            records = json.loads((args.output / "records.json").read_text())
            records[-1]["role"] = "training_budget_selection"
            state["records"] = records
            state["stop"], state["extension"] = None, True
            if state["updates"] % every:
                scheduled = [p for p in state["validation"] if p["updates"] % every == 0]
                best_scheduled = min(p["loss"] for p in scheduled)
                state["above_best"] = 0
                for point in reversed(scheduled):
                    if point["loss"] <= best_scheduled:
                        break
                    state["above_best"] += 1
            checkpoint(trainer, state)
    else:
        tick = monotonic()
        validate_step(trainer, state)
        measure(trainer, state, "base", state)
        state["final_reserve_seconds"] = primary_seconds(parallel, 2 * (monotonic() - tick) + 15)
        checkpoint(trainer, state)
    steps_per_epoch = size // width
    last_epoch = None
    while not state["stop"]:
        step, seconds = state["updates"], state["learning_seconds"]
        remaining = primary_seconds(parallel, whole - (monotonic() - started + args.prior_seconds) - state["final_reserve_seconds"])
        if not args.extend_allocation and not args.whole_allocation:
            remaining = min(cap - seconds, remaining)
        if remaining <= 0:
            state["stop"] = "learning_budget" if not (args.extend_allocation or args.whole_allocation) and seconds >= cap else "allocation_budget"
            break
        epoch, offset = divmod(step, steps_per_epoch)
        if epoch != last_epoch:
            order = shuffled_epoch(seed, epoch, size)
            state["epochs"][str(epoch)] = tensor_sha256(order)
            last_epoch = epoch
        # Check the clock frequently near the cap. A completed optimizer step is indivisible.
        estimate = seconds / max(1, step) if step else 1
        count = min(32, every - step % every, steps_per_epoch - offset, max(1, int(remaining / estimate)))
        parallel.synchronize()
        tick = monotonic()
        for i in range(offset, offset + count):
            batch = pool[parallel.local(order[i * width:(i + 1) * width])].to(parallel.device)
            trainer._optimize_batch(batch, None, "text", epoch + 1)
        parallel.synchronize()
        state["learning_seconds"] += primary_seconds(parallel, monotonic() - tick)
        state["updates"] += count
        step = state["updates"]
        scheduled = step % every == 0
        if scheduled and validate_step(trainer, state):
            state["stop"] = "validation"
        crossed = state["milestones"] < 6 and state["learning_seconds"] >= cap * (state["milestones"] + 1) / 6
        if crossed:
            measure(trainer, state, "learning_budget_milestone", state)
            state["milestones"] += 1
        if scheduled or crossed:
            checkpoint(trainer, state)
            if parallel.primary:
                print(f"updates={step} epochs={step / steps_per_epoch:.3f} learning_seconds={state['learning_seconds']:.1f}", flush=True)
        if parallel.primary and step % 256 < count:
            write_json(args.output / "progress.json", {k: state[k] for k in ("updates", "learning_seconds", "best")})
    if state["validation"][-1]["updates"] != state["updates"]:
        validate_step(trainer, state)
    # Publish the stop before rewinding. A crash during endpoint measurements can repeat them from disk.
    checkpoint(trainer, state)
    best = state["best"]
    load_best(trainer, best["updates"])
    index = measure(trainer, state, "selected", best)
    if not parallel.primary:
        return
    write_json(args.output / "selection.json", {
        "reason": state["stop"], "selected_index": index, "best": best, "validation": state["validation"],
        "updates_spent": state["updates"], "epochs_spent": state["updates"] / steps_per_epoch,
        "windows_presented": state["updates"] * width, "distinct_windows_seen": min(size, state["updates"] * width),
        "epochs_sha256": state["epochs"], "learning_seconds": state["learning_seconds"],
        "learning_budget_seconds": cap, "allocation_budget_seconds": whole,
        "full_allocation_continuation": args.extend_allocation,
        "whole_fit_from_start": args.whole_allocation, "gpu_count": parallel.size,
        "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(parallel.device),
    })


if __name__ == "__main__":
    started = monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=(0, 1))
    parser.add_argument("--data", type=Path, default=Path("/data"))
    parser.add_argument("--stream", type=Path, default=Path("/dated"))
    parser.add_argument("--output", type=Path, default=Path("/result"))
    parser.add_argument("--prior-seconds", type=float, default=0.0)
    parser.add_argument("--extend-allocation", action="store_true")
    parser.add_argument("--whole-allocation", action="store_true", help="use the full wall-time budget from launch")
    parser.add_argument("--budget", type=Path, default=BUDGET)
    parser.add_argument("--recovery", type=Path)
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with parallel_session("cuda") as parallel, run_lock(args.output, parallel):
        if parallel.sharded:
            torch.use_deterministic_algorithms(True, warn_only=True)
        else:
            torch.set_float32_matmul_precision("high")
        fit(args, parallel, started)

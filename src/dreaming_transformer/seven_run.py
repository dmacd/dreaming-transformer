"""Resumable matched seven-day full-weight dreaming and text-only trajectories."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic

import torch
import torch.distributed as dist

from .checkpoints import run_lock, write_json
from .objectives import Targets, dream_cross_entropy
from .seven_data import DAYS, LR, MODELS, digest
from .seven_eval import compare, evaluate, load_reference, prepare_context, text_nll
from .seven_model import FullLearner, connect
from .seven_state import StateStore, read_json


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def event(parallel, root, name, **values):
    if parallel.primary:
        message = {"time": now(), "event": name, **values}
        print(json.dumps(message), flush=True)
        write_json(root / "status.json", message)
        with (root / "events.jsonl").open("a") as out:
            out.write(json.dumps(message) + "\n")


def paused(parallel, root):
    flag = torch.tensor(int(parallel.primary and (root / "PAUSE").exists()), device=parallel.device)
    dist.broadcast(flag, 0)
    return bool(flag.item())


def fingerprint(learner):
    """Sample every local weight and both Adam tensors before and after a cold reload."""
    h = sha256()
    for p in learner.shards:
        state = learner.adam.state[p]
        for tensor in (p, state["exp_avg"], state["exp_avg_sq"], state["step"]):
            flat = tensor.detach().reshape(-1)
            h.update(flat[[0, flat.numel() // 2, flat.numel() - 1]].cpu().numpy().tobytes())
    local = h.hexdigest()
    hashes = [None] * learner.parallel.size
    dist.all_gather_object(hashes, local, group=learner.cpu_group)
    return hashes


@contextmanager
def timed(ledger, key):
    start = monotonic()
    try:
        yield
    finally:
        ledger[key] = ledger.get(key, 0) + monotonic() - start


def update(learner, lesson, pool, instruction):
    parallel = learner.parallel
    kind, _, batch = instruction
    local = parallel.local(torch.tensor(batch)).tolist()
    if kind == "text":
        rows = lesson["rows"]
        n = sum(len(rows[i]) - 1 for i in batch)
        losses, _ = text_nll(learner.model, [rows[i] for i in local])
        loss = losses.sum() * (parallel.size / n)
    else:
        tokens = pool["tokens"][local].to(parallel.device)
        targets = Targets(pool["values"][local].to(parallel.device), pool["indices"][local].to(parallel.device))
        loss = dream_cross_entropy(learner.model.logits(tokens), targets)
    loss.backward()
    norm = learner.update()
    average = parallel.reduce(loss.detach()).item() / parallel.size
    return average, norm


def stage_run(stage, end_day, store, data, proof_run):
    learner, root = store.learner, store.root
    parallel = learner.parallel
    stage_dir = root / stage
    stage_dir.mkdir(exist_ok=True)
    latest = store.latest(stage)
    source = stage
    if latest is None and stage != "shared":
        source = "shared"
        latest = store.latest(source)
        if latest is None or (latest["day"], latest["step"]) != (2, 0):
            raise ValueError("Shared day must be complete before the branches fork")
    if latest and latest["day"] > end_day:
        return True
    if latest:
        event(parallel, root, "restoring", stage=stage, source=source, checkpoint=latest["directory"])
        store.restore(source, latest)
    pos = {k: latest[k] for k in ("day", "step", "adam_steps", "timings")} if latest else {
        "day": 1, "step": 0, "adam_steps": 0, "timings": {}}
    proof = root / "restart-saved.json"
    verify = (stage == "shared" and latest and latest["day"] == 1 and latest["step"] == 2
              and proof.exists() and not (root / "restart-verified.json").exists())
    if verify and fingerprint(learner) != read_json(proof)["fingerprints"]:
        raise RuntimeError("Cold restart fingerprint differs in weights or Adam")
    for day in range(pos["day"], end_day + 1):
        if paused(parallel, root):
            event(parallel, root, "paused", stage=stage, day=day, step=pos["step"])
            return False
        lesson = data["days"][day - 1]
        dreaming = stage == "dream"
        updates = [u for u in lesson["updates"] if dreaming or u[0] == "text"]
        context = stage_dir / f"bedtime-{day:02d}"
        event(parallel, root, "bedtime", stage=stage, day=day, step=pos["step"])
        prep = prepare_context(learner, context, False, dreaming, data, lesson["source_day"],
                               store.signature, pos["step"] > 0)
        pool = (torch.load(context / "pool.pt", map_location="cpu", mmap=True, weights_only=True)
                if dreaming else None)
        for index in range(pos["step"], len(updates)):
            if paused(parallel, root):
                if pos["step"] and (not latest or (latest["day"], latest["step"]) != (day, pos["step"])):
                    event(parallel, root, "saving-for-pause", stage=stage, day=day, step=pos["step"])
                    store.publish(stage, pos)
                event(parallel, root, "paused", stage=stage, day=day, step=pos["step"])
                return False
            with timed(pos["timings"], "text_seconds" if updates[index][0] == "text" else "dream_seconds"):
                loss, norm = update(learner, lesson, pool, updates[index])
            pos["step"] = index + 1
            pos["adam_steps"] += 1
            if index < 3 or pos["step"] % 10 == 0:
                event(parallel, root, "training", stage=stage, day=day, step=pos["step"],
                      adam_steps=pos["adam_steps"], loss=loss, gradient_norm=norm)
            if verify:
                if parallel.primary:
                    write_json(root / "restart-verified.json", {"time": now(), "checkpoint": latest["directory"],
                               "ranks": parallel.size, "restored_adam_steps": pos["adam_steps"] - 1,
                               "next_adam_step": pos["adam_steps"], "loss": loss, "gradient_norm": norm,
                               "shard_fingerprints": read_json(proof)["fingerprints"]})
                verify = False
            if proof_run and stage == "shared" and day == 1 and pos["step"] == 2:
                event(parallel, root, "saving-restart-test", stage=stage, day=day, step=2)
                latest = store.publish(stage, pos)
                fingerprints = fingerprint(learner)
                if parallel.primary:
                    write_json(proof, {"checkpoint": latest["directory"], "fingerprints": fingerprints})
                parallel.barrier()
                return False
            if pos["step"] % 114 == 0 and pos["step"] < len(updates):
                with timed(pos["timings"], "checkpoint_seconds"):
                    latest = store.publish(stage, pos)
        event(parallel, root, "evaluating", stage=stage, day=day, step=pos["step"])
        with timed(pos["timings"], "evaluation_seconds"), learner.writer(torch.bfloat16) as writer:
            batch = 2 if learner.shards[0].device.type == "cpu" else 4
            evaluation = evaluate(writer, data["evaluation"], batch)
            bedtime_kl = compare(writer, load_reference(context, parallel.rank), batch)
            base_kl = compare(writer, load_reference(root / "baseline", parallel.rank), batch)
        if parallel.primary:
            write_json(stage_dir / f"day-{day:02d}.json", {
                "time": now(), "day": day, "source_day": lesson["source_day"], "domain": lesson["domain"],
                "updates": len(updates), "adam_steps": pos["adam_steps"], "evaluation": evaluation,
                "bedtime_kl": bedtime_kl, "base_kl": base_kl, "bedtime": prep, "timings": pos["timings"]})
        pos = {"day": day + 1, "step": 0, "adam_steps": pos["adam_steps"], "timings": {}}
        event(parallel, root, "saving-day", stage=stage, day=day, step=len(updates))
        t = monotonic()
        latest = store.publish(stage, pos)
        event(parallel, root, "day-complete", stage=stage, day=day, step=len(updates),
              checkpoint_seconds=monotonic() - t, checkpoint=latest["directory"])
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scale", choices=MODELS)
    parser.add_argument("--proof-run", action="store_true")
    parser.add_argument("--input", type=Path, default=Path("/inputs"))
    parser.add_argument("--job", type=Path, default=Path("/job"))
    args = parser.parse_args()
    parallel, cpu_group = connect()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    with run_lock(args.job, parallel):
        if paused(parallel, args.job):
            return
        event(parallel, args.job, "loading-pretrained", scale=args.scale, worker_release=os.environ["STUDY_RELEASE"])
        inputs = read_json(args.input / "manifest.json")
        file = args.input / f"{args.scale}.json"
        if digest(file) != inputs["files"][args.scale]:
            raise ValueError("Input digest mismatch")
        data = read_json(file)
        learner = FullLearner(args.scale, parallel, cpu_group)
        signature = dict(model=MODELS[args.scale][0], revision=MODELS[args.scale][1], seed=0, lr=LR,
                         parameters=learner.count, data=inputs["files"][args.scale], text=inputs["text_sha256"],
                         source_days=list(DAYS), world_size=parallel.size, format_version=1)
        manifest = args.job / "manifest.json"
        if manifest.exists() and read_json(manifest)["signature"] != signature:
            raise ValueError("Cannot resume a different experiment in this directory")
        if parallel.primary and not manifest.exists():
            write_json(manifest, {"signature": signature, "started": now(), "code": os.environ["STUDY_RELEASE"],
                       "adam_device": learner.shards[0].device.type, "clip_norm": 1, "optimizer": "FP32 Adam",
                       "physical_gpus": os.environ["STUDY_GPUS"], "source_inputs": inputs})
        event(parallel, args.job, "baseline", parameters=learner.count)
        prepare_context(learner, args.job / "baseline", True, False, data, 0, signature, False)
        store = StateStore(args.job, learner, signature)
        for name, last in (("shared", 1), ("dream", 7), ("text", 7)):
            if not stage_run(name, last, store, data, args.proof_run):
                return
        if parallel.primary:
            write_json(args.job / "complete.json", {"time": now(), "signature": signature,
                       "checkpoints": {k: store.latest(k)["directory"] for k in ("shared","dream","text")}})
        event(parallel, args.job, "complete")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

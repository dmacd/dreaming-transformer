"""Publish consistent model, Adam and input cursors at optimizer boundaries."""

import json
import os
import shutil
from uuid import uuid4

import torch
import torch.distributed as dist

from .checkpoints import write_json


def read_json(path):
    return json.loads(path.read_text())


def sync_dir(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_tensor_file(path, value):
    with path.open("wb") as out:
        torch.save(value, out)
        out.flush()
        os.fsync(out.fileno())


class StateStore:
    def __init__(self, root, learner, signature):
        self.root = root
        self.learner = learner
        self.parallel = learner.parallel
        self.signature = signature

    def latest(self, stage):
        path = self.root / stage / "latest.json"
        return read_json(path) if path.exists() else None

    def publish(self, stage, position):
        parallel = self.parallel
        base = self.root / stage
        previous = self.latest(stage)
        token = [uuid4().hex if parallel.primary else None]
        dist.broadcast_object_list(token, src=0, group=self.learner.cpu_group)
        name = f"day-{position['day']:02d}-step-{position['step']:04d}-{token[0]}"
        staged, target = base / f".{name}", base / name
        if parallel.primary:
            staged.mkdir(parents=True)
        parallel.barrier()
        shard = {"weights": [p.detach() for p in self.learner.shards],
                 "adam": self.learner.adam.state_dict(), "rank": parallel.rank,
                 "names": list(self.learner.names), "signature": self.signature}
        save_tensor_file(staged / f"rank-{parallel.rank}.pt", shard)
        parallel.barrier()
        receipt = {"directory": name, **position, "signature": self.signature}
        if parallel.primary:
            sizes = [(staged / f"rank-{i}.pt").stat().st_size for i in range(parallel.size)]
            if min(sizes) < self.learner.count * 12 // parallel.size:
                raise ValueError("Incomplete weights or Adam checkpoint")
            write_json(staged / "cursor.json", {**receipt, "shard_bytes": sizes})
            sync_dir(staged)
            staged.rename(target)
            write_json(base / "latest.json", receipt)
            sync_dir(base)
            if previous and previous["directory"] != name:
                shutil.rmtree(base / previous["directory"])
        parallel.barrier()
        return receipt

    @torch.no_grad()
    def restore(self, source, receipt):
        folder = self.root / source / receipt["directory"]
        saved = read_json(folder / "cursor.json")
        path = folder / f"rank-{self.parallel.rank}.pt"
        if saved["signature"] != self.signature or saved["shard_bytes"][self.parallel.rank] != path.stat().st_size:
            raise ValueError("Wrong model, data, world size or incomplete checkpoint")
        payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        if (payload["names"] != list(self.learner.names) or payload["rank"] != self.parallel.rank
                or payload["signature"] != self.signature):
            raise ValueError("Rank checkpoint identity mismatch")
        for current, weight in zip(self.learner.shards, payload["weights"], strict=True):
            if current.shape != weight.shape or current.dtype != weight.dtype:
                raise ValueError("Full-weight checkpoint tensor layout changed")
            current.copy_(weight)
        self.learner.adam.state.clear()
        self.learner.adam.load_state_dict(payload["adam"])
        steps = set()
        for param, state in self.learner.adam.state.items():
            for key in ("exp_avg", "exp_avg_sq", "step"):
                if param.device.type == "cpu":
                    state[key] = state[key].clone()
            steps.add(int(state["step"].item()))
        if steps != {receipt["adam_steps"]} or len(self.learner.adam.state) != len(self.learner.shards):
            raise ValueError("Adam state disagrees with update cursor")
        self.parallel.barrier()
        return saved

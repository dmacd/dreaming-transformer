"""Atomic publication and recovery of a completed night."""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile
from uuid import uuid4

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict,
    get_state_dict,
    set_model_state_dict,
    set_state_dict,
)

from .parallel import PairedParallel, Parallel


def write_json(path: Path, value) -> None:
    with NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}-", delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            json.dump(value, tmp, indent=2, allow_nan=False)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def run_lock(directory: Path, parallel: Parallel):
    if parallel.primary:
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            parallel.barrier()
            yield
    else:
        parallel.barrier()
        yield


class Checkpoints:
    def __init__(self, directory: Path, parallel: Parallel):
        self.root = directory / "checkpoints"
        self.parallel = parallel

    def _state(self, model, optimizer, teacher) -> dict:
        learner, adam = get_state_dict(model, optimizer)
        state = {"learner": learner, "optimizer": adam}
        if teacher is not None:
            state["ema"] = get_model_state_dict(teacher)
        return state

    def latest(self) -> Path:
        path = self.root / "latest.json"
        if not path.exists():
            raise FileNotFoundError(f"No completed checkpoint in {self.root}")
        name = json.loads(path.read_text())["directory"]
        if not name.startswith("night-") or Path(name).name != name:
            raise ValueError("Invalid checkpoint pointer")
        directory = self.root / name
        state_file = "adapter.pt" if isinstance(self.parallel, PairedParallel) else ".metadata"
        if not (directory / state_file).is_file() or not (directory / "run.json").is_file():
            raise ValueError(f"Unfinished checkpoint {directory}")
        return directory

    def save(self, model, optimizer, teacher, metadata: dict) -> None:
        records = metadata["records"]
        token = [uuid4().hex if self.parallel.primary else None]
        if self.parallel.size > 1:
            dist.broadcast_object_list(token, src=0, device=self.parallel.device, group=self.parallel.tensor_group)
        name = f"night-{records[-1]['night']:04d}-{token[0]}"
        staged = self.root / f".{name}"
        target = self.root / name
        if self.parallel.primary:
            self.root.mkdir(exist_ok=True)
            if target.exists():
                raise FileExistsError(f"Checkpoint already published at {target}")
        self.parallel.barrier()
        if isinstance(self.parallel, PairedParallel):
            if teacher is not None:
                raise ValueError("Paired checkpoints require a nightly adapter teacher")
            if self.parallel.primary:
                staged.mkdir()
                torch.save({"learner": model.state_dict(), "optimizer": optimizer.state_dict()}, staged / "adapter.pt")
        else:
            dcp.save(self._state(model, optimizer, teacher), checkpoint_id=staged)
            if self.parallel.primary:
                index = dcp.FileSystemReader(staged).read_metadata()
                if any(not (staged / file.relative_path).is_file() for file in index.storage_data.values()):
                    raise ValueError(f"Incomplete checkpoint files at {staged}")
        if self.parallel.primary:
            write_json(staged / "run.json", metadata)
            previous = self.latest() if (self.root / "latest.json").exists() else None
            staged.rename(target)
            write_json(self.root / "latest.json", {"directory": name})
            if previous is not None:
                shutil.rmtree(previous)
            for abandoned in self.root.iterdir():
                if abandoned != target and re.fullmatch(r"\.?night-\d{4,}-[a-f0-9]{32}", abandoned.name):
                    if abandoned.is_dir() and not abandoned.is_symlink():
                        shutil.rmtree(abandoned)
        self.parallel.barrier()

    def restore(self, model, optimizer, teacher) -> dict:
        directory = self.latest()
        metadata = json.loads((directory / "run.json").read_text())
        if isinstance(self.parallel, PairedParallel):
            state = torch.load(directory / "adapter.pt", map_location="cpu", mmap=True, weights_only=True)
            model.load_state_dict(state["learner"])
            optimizer.load_state_dict(state["optimizer"])
            return metadata
        state = self._state(model, optimizer, teacher)
        dcp.load(state, checkpoint_id=directory)
        set_state_dict(model, optimizer, model_state_dict=state["learner"], optim_state_dict=state["optimizer"])
        if teacher is not None:
            set_model_state_dict(teacher, state["ema"])
        return metadata

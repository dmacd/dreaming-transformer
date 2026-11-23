"""Export BF16 weights in the format used by capability evaluation."""

import copy
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

from huggingface_hub import save_torch_state_dict
import torch
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

from .checkpoints import write_json
from .models import CausalModel


def snapshot(learner: CausalModel, root: Path, night: int) -> None:
    options = StateDictOptions(full_state_dict=True, cpu_offload=True)
    state = get_model_state_dict(learner.network, options=options)
    if learner.parallel.primary:
        root.mkdir(exist_ok=True)
        index = root / "index.json"
        completed = json.loads(index.read_text()) if index.exists() else {}
        weights = {name: value.bfloat16() if value.is_floating_point() else value for name, value in state.items()}
        config = copy.deepcopy(learner.network.config)
        config.dtype = torch.bfloat16
        name = f"night-{night:04d}-{uuid4().hex}"
        with TemporaryDirectory(prefix=f".{name}-", dir=root) as temporary:
            staging = Path(temporary)
            config.save_pretrained(staging)
            if learner.family.tokenizer is not None:
                learner.family.tokenizer.save_pretrained(staging)
            save_torch_state_dict(
                weights, staging, max_shard_size="4GB",
                shared_tensors_to_discard=learner.network._tied_weights_keys,
            )
            staging.rename(root / name)
        key = str(night)
        previous = completed.get(key)
        completed[key] = name
        write_json(index, completed)
        if previous is not None and Path(previous).name == previous and previous.startswith(f"night-{night:04d}-"):
            shutil.rmtree(root / previous)
    learner.parallel.barrier()

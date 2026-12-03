"""Exercise eight-rank OLMo 2 training and recovery on synthetic input."""

from dataclasses import replace
import json
import os
from pathlib import Path
import sys

from safetensors.torch import load_file
import torch
from transformers import Olmo2Config

from dreaming_transformer.checkpoints import run_lock, write_json
from dreaming_transformer.data import Stream, fixture_stream
from dreaming_transformer.models import ModelFamily, load_learner
from dreaming_transformer.parallel import parallel_session
from dreaming_transformer.schedule import TINY
from dreaming_transformer.trainer import RunOptions, Trainer


def train(root: Path, end: int, resume: bool) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    family = replace(ModelFamily.create("tiny", None), config=Olmo2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=512,
        bos_token_id=None, eos_token_id=63, tie_word_embeddings=False,
    ))
    protocol = replace(TINY, batch_size=16, windows=80, holdout=16, dreams=103, held_dreams=16, base_dreams=16)
    stream = fixture_stream(protocol, family.vocab)
    rng = torch.Generator().manual_seed(17)
    evaluation = {
        name: torch.randint(63, (16, protocol.text_length + 1), dtype=torch.int32, generator=rng)
        for name in stream.data.evaluation
    }
    stream = Stream(protocol, replace(stream.data, evaluation=evaluation), stream.days)
    options = RunOptions(
        "day_whole_ema_2day", 0, 3e-5, 4, 1, validate_cache=True, snapshot_nights=(0, 2),
    )
    with parallel_session("cuda") as parallel, run_lock(root, parallel):
        if parallel.size != 8:
            raise ValueError("The smoke test requires eight CUDA ranks")
        learner = load_learner(
            family, parallel, bfloat16=True, initialization_seed=0, checkpoint_activations=True,
        )
        Trainer(learner, stream, root, options).run(end, resume_existing=resume)


def audit(root: Path) -> None:
    runs = [root / "uninterrupted", root / "resumed"]
    records = [json.loads((run / "records.json").read_text()) for run in runs]
    fields = ("eval", "drift", "kl_bed", "sameday", "midday", "dream_stats", "dream_kinds",
              "dream_hashes", "held_hash", "losses", "grad_norm_mean")
    for rows in records:
        assert [row["night"] for row in rows] == [0, 1, 2]
        for row in rows[1:]:
            assert len(row["memory_by_rank"]) == 8
            assert sum(row["day"]["pools"]) == 103
    for left, right in zip(*records, strict=True):
        for key in fields:
            assert left.get(key) == right.get(key), (left["night"], key, left.get(key), right.get(key))
    caches = []
    exported_states = []
    for run in runs:
        latest = json.loads((run / "checkpoints/latest.json").read_text())["directory"]
        assert latest.startswith("night-0002-")
        assert (run / "checkpoints" / latest / ".metadata").is_file()
        cache = json.loads((run / "cache_check.json").read_text())
        assert cache["max_tv"] < 0.01
        caches.append(cache)
        paths = json.loads((run / "snapshots/index.json").read_text())
        assert sorted(paths) == ["0", "2"]
        weights = load_file(run / "snapshots" / paths["2"] / "model.safetensors")
        assert weights and all(value.dtype == torch.bfloat16 for value in weights.values())
        exported_states.append(weights)
    first, second = exported_states
    assert first.keys() == second.keys()
    assert all(torch.equal(first[key], second[key]) for key in first)
    report = {
        "passed": True,
        "world_size": 8,
        "nccl_p2p_disabled": os.environ["NCCL_P2P_DISABLE"] == "1",
        "model": "synthetic 2-layer OLMo 2",
        "checkpoint_night": 1,
        "comparison_through": 2,
        "matched_fields": fields,
        "snapshot_weights_equal": True,
        "cache_checks": caches,
    }
    write_json(root / "comparison.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if sys.argv[2] == "audit":
        audit(root)
    else:
        train(root, int(sys.argv[2]), "--resume" in sys.argv[3:])

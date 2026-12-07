"""Measure useful repeat training and retention in a three-lesson, held-out OSFT diagnostic."""

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import time

import torch
from torch import nn
from transformers.pytorch_utils import Conv1D

from dreaming_transformer.checkpoints import write_json
from dreaming_transformer.demand_replay import text_update
from dreaming_transformer.evaluation import cross_entropy
from run_7b_pilot import read_json
from stream_355m import ArchivedStudy

RESULT = Path("/result")
SGD_LR = .01


@contextmanager
def precise():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


def constrain(model, example) -> dict:
    """Check the GPT-2 projection orientation and unchanged predictions when attaching OSFT."""
    from peft import OSFConfig, get_peft_model
    from importlib.metadata import version
    with torch.no_grad(), precise():
        original = model.network(example, use_cache=False).logits
        layers = [(name, layer) for name, layer in model.network.named_modules() if isinstance(layer, Conv1D)]
        for name, layer in layers:
            parent, _, field = name.rpartition(".")
            inputs, outputs = layer.weight.shape
            linear = nn.Linear(inputs, outputs, device=layer.weight.device, dtype=layer.weight.dtype)
            linear.weight.copy_(layer.weight.T)
            linear.bias.copy_(layer.bias)
            setattr(model.network.get_submodule(parent), field, linear)
        converted = model.network(example, use_cache=False).logits
        conversion_error = (original - converted).abs().max().item()
    if len(layers) != 4 * model.family.config.n_layer or conversion_error > .001:
        raise ValueError(f"Incorrect GPT-2 projection conversion, {len(layers)} modules, {conversion_error=}")
    del layers
    config = OSFConfig(target_modules=["c_attn", "c_proj", "c_fc"], effective_rank=.5)
    model.network = get_peft_model(model.network, config).eval()
    with torch.no_grad(), precise():
        adapted = model.network(example, use_cache=False).logits
        error = (original - adapted).abs().max().item()
    if error > .001:
        raise ValueError(f"OSFT changed initial FP32 logits by {error}")
    return {"peft_version": version("peft"), "converted_layers": 4 * model.family.config.n_layer,
            "trainable_parameters": sum(p.numel() for p in model.network.parameters() if p.requires_grad),
            "max_conversion_logit_error": conversion_error, "max_adapter_logit_error": error}


@torch.no_grad()
def check_displacement(model) -> dict:
    """Measure actual factor motion into the protected left and right directions of the first projection."""
    layer = next(layer for layer in model.network.modules() if hasattr(layer, "osf_svd_params"))
    factors = layer.osf_svd_params["default"]
    info = {}
    with precise():
        for axis in ("U", "V"):
            low = getattr(layer, f"_osf_{axis}_low_init")["default"]
            high = getattr(layer, f"_osf_{axis}_high")
            before = low if axis == "U" else low.T
            change = factors[f"{axis}_low"] - low
            change = change if axis == "U" else change.T
            if "default" in high:
                basis = high["default"] if axis == "U" else high["default"].T
                protected = basis.T @ change
            else:
                protected = change - before @ (before.T @ change)
            norm = change.norm().item()
            residue = protected.norm().item() / max(norm, 1e-12)
            if norm == 0 or residue > .02:
                raise ValueError(f"OSFT displacement check failed on {axis}: {norm=}, {residue=}")
            info[axis] = {"displacement_norm": norm, "protected_fraction": residue}
    return info


def scores(model, heldout: dict) -> dict:
    return {name: cross_entropy(model, rows, 16) for name, rows in heldout.items()}


def audit_inputs(study, lessons: tuple, heldout: dict) -> dict:
    """Check exact passage contents across development training, development scoring and official evaluation."""
    def hashes(rows):
        return {sha256(row.numpy().tobytes()).digest() for row in rows}
    train = set.union(*(hashes(day.train) for day in lessons))
    dev = set.union(*(hashes(rows) for rows in heldout.values()))
    official = set.union(*(hashes(rows) for rows in study.stream.data.evaluation.values()))
    if len(dev) != 64 or len(train) != 1_824 or train & dev or official & dev or train & official:
        raise ValueError("Duplicate or overlapping development passages")
    return {"input_hashes": len(study.original["data_hashes"]), "dev_unique": len(dev), "training_unique": len(train),
            "development_training_overlap": 0, "development_official_overlap": 0, "training_official_overlap": 0}


def train_pass(model, optimizer, rows) -> float:
    """Read the same 608 passages once, in their archived order, and time all 38 updates."""
    model.parallel.synchronize()
    start = time.monotonic()
    for batch in rows.split(16):
        text_update(model, optimizer, batch.to(model.parallel.device))
    model.parallel.synchronize()
    return time.monotonic() - start


def run() -> None:
    """Probe one, three and the affordable number of passes before a common second German lesson."""
    study = ArchivedStudy.load()
    dutch, german, following = (study.day(n) for n in (20, 36, 37))
    heldout = {"Dutch": dutch.holdout, "German": german.holdout}
    write_json(RESULT / "input-audit.json", audit_inputs(study, (dutch, german, following), heldout))
    model = study.model()
    budget = read_json(Path("/budget/uniform-budget.json"))
    clock = read_json(Path("/budget/calibration/usage.json"))[0]
    calibration = read_json(Path("/budget/calibration/records.json"))[1:]
    checkpoint_cost = max(0., clock["day_finished_seconds"]["6"] - clock["day_finished_seconds"]["5"]
                          - calibration[-1]["seconds_total"])
    fixed_daily = (clock["base_finished_seconds"] + clock["seconds"] - clock["day_finished_seconds"]["6"]
                   + 6 * checkpoint_cost) / 38
    report = {"method": "fixed-rank OSFT", "days_in_original_stream": [20, 36, 37],
              "german_learning_rate": SGD_LR, "optimizer": "SGD", "preserved_rank_fraction": .5,
              "day_budget_seconds": budget["target_seconds"] / 38, "fixed_daily_seconds_estimate": fixed_daily,
              "holdout_count_per_subject": 32, "original": scores(model, heldout), "passes": [], "following_lesson": {}}
    def publish():
        write_json(RESULT / "probe.json", report)
    publish()
    print(f"Live development scores in {RESULT}/probe.json. Teaching one Dutch lesson (three passes).", flush=True)
    optimizer = torch.optim.Adam(model.network.parameters(), lr=study.original["options"]["learning_rate"])
    for _ in range(3):
        train_pass(model, optimizer, dutch.train)
    del optimizer
    report["after_dutch"] = scores(model, heldout)
    publish()
    print("Decomposing 96 projection matrices before the German switch", flush=True)
    start = time.monotonic()
    report["implementation"] = constrain(model, dutch.holdout[:1, :16].long().to(model.parallel.device))
    report["decomposition_and_install_seconds"] = time.monotonic() - start
    report["before_german"] = scores(model, heldout)
    if any(abs(report["after_dutch"][s] - report["before_german"][s]) > .01 for s in heldout):
        raise ValueError("Initializing OSFT materially changed held-out predictions")
    # Time one normal 1,024-passage evaluation using only development text.
    evaluation_text = torch.cat(tuple(heldout.values())).repeat(16, 1)
    start = time.monotonic()
    cross_entropy(model, evaluation_text, 16)
    report["evaluation_seconds"] = time.monotonic() - start
    available = (report["day_budget_seconds"] - fixed_daily - report["decomposition_and_install_seconds"]
                 - report["evaluation_seconds"])
    report["available_training_seconds"] = available
    publish()
    trainable = {name: p for name, p in model.network.named_parameters() if p.requires_grad}
    optimizer = torch.optim.SGD(trainable.values(), lr=SGD_LR)
    saved = {}
    total = 0.
    affordable = 0
    passes = 0
    while passes < 3 or total + report["passes"][-1]["train_seconds"] <= available:
        passes += 1
        duration = train_pass(model, optimizer, german.train)
        total += duration
        within = total <= available
        if passes in (1, 3) or within:
            if affordable not in (1, 3) and within:
                saved.pop(affordable, None)
            saved[passes] = {name: p.detach().cpu().clone() for name, p in trainable.items()}
        if within:
            affordable = passes
        result = {"count": passes, "train_seconds": duration, "cumulative_train_seconds": total,
                  "affordable": within, "heldout": scores(model, heldout)}
        if passes == 1:
            report["projection_check"] = check_displacement(model)
        report["passes"].append(result)
        publish()
        print(f"[{'#' * min(20, int(20*total/max(1., available))):<20}] German pass {passes}, "
              f"{max(0.,available-total):.1f}s of training budget left, held-out {result['heldout']}", flush=True)
    # The two branches get identical follow-up data, step count and preserved subspace.
    for n in sorted({3, affordable} if affordable and affordable != 3 else {1, 3}):
        with torch.no_grad():
            for name, p in trainable.items():
                p.copy_(saved[n][name])
        seconds = train_pass(model, optimizer, following.train)
        report["following_lesson"][str(n)] = {"heldout": scores(model, heldout), "train_seconds": seconds}
        publish()
    report.update(affordable_whole_passes=affordable, complete=True)
    publish()
    print("Complete. Both follow-up branches have held-out Dutch and German scores.", flush=True)


if __name__ == "__main__":
    run()

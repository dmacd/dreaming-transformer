"""Run the supplied Colab reference on the port's inputs and compare its metrics."""

import argparse
import ast
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import GPT2Model

from dreaming_transformer.checkpoints import write_json
from dreaming_transformer.data import DataBundle


def notebook_settings(path: Path) -> tuple[dict, list, int]:
    notebook = json.loads(path.read_text())
    module = ast.parse("".join(notebook["cells"][2]["source"]))
    assignments = {
        node.targets[0].id: node.value
        for node in module.body
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
    }
    settings = assignments["A"]
    if not isinstance(settings, ast.Call) or not isinstance(settings.func, ast.Name) or settings.func.id != "dict":
        raise ValueError("Unexpected Colab settings layout")
    config = {item.arg: ast.literal_eval(item.value) for item in settings.keywords}
    return config, ast.literal_eval(assignments["SCHEDULE"]), ast.literal_eval(assignments["T"])


def load_reference(path: Path):
    spec = importlib.util.spec_from_file_location("gpt2cap31", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Unable to load reference module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def differences(reference: list[dict], port: list[dict]) -> dict[str, float]:
    delta = {}
    for original, new in zip(reference, port, strict=True):
        night = original["night"]
        if night != new["night"]:
            raise ValueError("Reference and port night indexes differ")
        for name, metrics in original["eval"].items():
            delta[f"{night}/eval/{name}"] = abs(metrics["ce"] - new["eval"][name]["ce"])
        for field in ("sameday", "midday"):
            for mark, metrics in original.get(field, {}).items():
                for name, value in metrics.items():
                    delta[f"{night}/{field}/{mark}/{name}"] = abs(value - new[field][mark][name])
    return delta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--port", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--days", type=int, default=1)
    args = parser.parse_args()

    manifest = json.loads((args.port / "manifest.json").read_text())
    records = json.loads((args.port / "records.json").read_text())
    if manifest["profile"] != "colab" or manifest["world_size"] != 1:
        raise ValueError("Compare against an executed single-GPU Colab-profile run")
    if not 1 <= args.days < len(records):
        raise ValueError("Choose a day count covered by completed port records")
    records = records[:args.days + 1]
    bundle = DataBundle.load(args.data)
    if bundle.provenance != manifest["data"]:
        raise ValueError("The reference check must use the port run's data")

    module_path = args.reference / "gpt2cap31.py"
    notebook_path = args.reference / "pct_sleep_colab31.ipynb"
    original = load_reference(module_path)
    settings, schedule, length = notebook_settings(notebook_path)
    options = manifest["options"]
    original.AUTOCAST = manifest["precision"] == "bf16"
    torch.set_float32_matmul_precision("high")
    model = GPT2Model.from_pretrained(
        manifest["model"], revision=manifest["revision"], attn_implementation="sdpa",
        use_safetensors=True, dtype=torch.float32,
    ).to(original.DEV).eval().requires_grad_(False)
    schedule_of, kind_of = original.expand_schedule(schedule)
    settings.update(
        vocab=model.config.vocab_size, T=length, general="web", general2="c4", mixed_probe="pile",
        schedule_of=schedule_of[:len(records)], kind_of=kind_of[:len(records)],
        ft_lr=options["learning_rate"], gen_chunk=options["generation_batch"],
    )
    data = {
        "train": {key: value.long() for key, value in bundle.train.items()},
        "val": {key: value.long() for key, value in bundle.evaluation.items()},
        "general": bundle.general.long(),
    }
    if bundle.base_samples is not None:
        data["samples"] = bundle.base_samples.long()
    else:
        generator = torch.Generator(device=original.DEV).manual_seed(23)
        data["samples"] = original.write_dreams(
            original.original_expert(model), 512, length + 1, 16, settings["vocab"],
            generator, options["generation_batch"],
        )
    data["uni"] = original.unigram_tables(
        {"general": torch.cat([data["general"], data["samples"]]), **data["train"]}, settings["vocab"],
    )
    cache = original.cache_check(original.original_expert(model), data["val"]["code"][:4, :128])
    with TemporaryDirectory() as scratch:
        reference = original.run_arm(manifest["arm"], options["seed"], model, data, settings, scratch, ckpt_every=0)
    deltas = differences(reference, records)
    largest = max(deltas.values())
    output = {
        "reference_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in (module_path, notebook_path)},
        "arm": manifest["arm"], "model": manifest["model"], "seed": options["seed"],
        "max_ce_delta": largest, "ce_deltas": deltas, "kv_cache": cache, "reference": reference,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, output)
    print(f"Maximum reference/port CE delta {largest:.8f} nats")
    if largest > 0.002:
        raise SystemExit("Day-one reference tolerance exceeded")


if __name__ == "__main__":
    main()

"""Check one- and two-rank day-one metrics on identical text and dream windows."""

import argparse
from itertools import islice
import json
import os
from pathlib import Path
from unittest.mock import patch

from safetensors.torch import load_file, save_file
import torch
from transformers import AutoTokenizer

from dreaming_transformer.checkpoints import run_lock, write_json
from dreaming_transformer.data import DataBundle, DaySpec, Stream, token_windows
from dreaming_transformer.dreams import write_dreams
from dreaming_transformer.models import CausalModel, ModelFamily, load_learner
from dreaming_transformer.objectives import Targets
from dreaming_transformer.parallel import parallel_session
from dreaming_transformer.schedule import Protocol, TINY
from dreaming_transformer.trainer import RunOptions, Trainer


def fixture(path: Path, tokenizer, protocol: Protocol) -> Stream:
    bundle = DataBundle.load(path)
    source = AutoTokenizer.from_pretrained(bundle.provenance["model"], revision=bundle.provenance["revision"])

    def convert(windows: torch.Tensor, count: int, *, complete: bool = False) -> torch.Tensor:
        texts = source.batch_decode(windows[:2 * count].tolist(), skip_special_tokens=True)
        documents = (tokenizer.encode(text, add_special_tokens=False, verbose=False) for text in texts)
        rows = list(islice(token_windows(documents, protocol.text_length + 1), count))
        if complete and len(rows) != count or len(rows) < protocol.batch_size:
            raise ValueError("Fixture text did not provide the requested windows")
        return torch.tensor(rows[:len(rows) - len(rows) % protocol.batch_size], dtype=torch.int32)

    eval_count = 128 if protocol == Protocol() else 32
    data = DataBundle(
        {"code": convert(bundle.train["code"], protocol.windows, complete=True)},
        {name: convert(rows, eval_count) for name, rows in bundle.evaluation.items()},
        convert(bundle.general, eval_count),
        {},
    )
    return Stream(protocol, data, (DaySpec("code", "fixture", (("code", protocol.windows),)),))


class SerialReference(Trainer):
    """Reduce the two microbatches serially with one global Adam step."""

    def _optimize_batch(self, batch, targets, kind, night):
        microbatch = self.protocol.batch_size // 2
        self.optimizer.zero_grad(set_to_none=True)
        values = []
        for index, row in enumerate(batch.split(microbatch)):
            start = index * microbatch
            rows = slice(start, start + len(row))
            top = None if targets is None else Targets(targets.values[rows], targets.indices[rows])
            loss = self._loss(row, top)
            values.append(loss.detach())
            (loss * (len(row) / len(batch))).backward()
        mean = torch.stack(values).mean().item()
        self._check_loss(mean, kind, night)
        return self._apply_gradients(mean, kind)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--pool-fixture", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--full-day", action="store_true")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    args = parser.parse_args()

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    family = ModelFamily.create(args.model, args.revision)
    protocol = Protocol() if args.full_day else TINY
    stream = fixture(args.data, family.tokenizer, protocol)
    with parallel_session("cuda") as parallel, run_lock(args.output, parallel):
        if not parallel.sharded or parallel.size != (1 if args.reference is None else 2):
            raise ValueError("Use a one-rank torchrun to generate the pool fixture")
        create_pools = args.reference is None and not args.pool_fixture.exists()
        pools = {} if create_pools else load_file(args.pool_fixture)

        def fixture_writer(writer, count, length, burn, rng, batch_size, *, colab=False):
            name = f"{count}-{length}-{burn}"
            if name not in pools:
                if not create_pools:
                    raise ValueError(f"Reference is missing dream pool {name}")
                pools[name] = write_dreams(writer, count, length, burn, rng, batch_size, colab=colab).cpu()
            return parallel.local(pools[name]).to(parallel.device)

        learner = load_learner(
            family, parallel, bfloat16=args.precision == "bf16", initialization_seed=0, checkpoint_activations=True,
        )
        options = RunOptions("day_whole_morning_evening_dawn", 0, 3e-5, 128 if args.full_day else 16, 0)
        original_logits = CausalModel.logits
        forward_rows = protocol.batch_size // 2

        def matched_logits(model, windows):
            # Match forward shapes, then keep the same optimizer step and loss.
            if len(windows) <= forward_rows:
                return original_logits(model, windows)
            return torch.cat([original_logits(model, window) for window in windows.split(forward_rows)])

        with (
            patch("dreaming_transformer.trainer.write_dreams", fixture_writer),
            patch.object(CausalModel, "logits", matched_logits),
        ):
            runner = SerialReference if args.reference is None else Trainer
            records = runner(learner, stream, args.output, options).run(1, resume_existing=False)
        if not parallel.primary:
            return
        if args.reference is None:
            if create_pools:
                save_file(pools, args.pool_fixture)
            return

        reference = json.loads((args.reference / "records.json").read_text())
        one, two = reference[1], records[1]
        if one["dream_hashes"] != two["dream_hashes"] or one["held_hash"] != two["held_hash"]:
            raise ValueError("The runs did not use identical fixture windows")
        deltas = {f"eval/{k}": abs(row["ce"] - one["eval"][k]["ce"]) for k, row in two["eval"].items()}
        for field in ("sameday", "midday"):
            for mark, values in two[field].items():
                for name, value in values.items():
                    deltas[f"{field}/{mark}/{name}"] = abs(value - one[field][mark][name])
        maximum = max(deltas.values())
        write_json(args.output / "comparison.json", {
            "ce_deltas": deltas, "max_ce_delta": maximum, "forward_rows": forward_rows, "precision": args.precision,
        })
        print(f"One- versus two-rank day-one CE delta {maximum:.8f} nats", flush=True)
        if maximum > 0.002:
            raise SystemExit("Day-one sharding tolerance exceeded")


if __name__ == "__main__":
    main()

"""Compare rehearsal methods across a Dutch-to-German domain switch."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from time import perf_counter

import torch

from .checkpoints import Checkpoints, run_lock, write_json
from .data import DataBundle, DaySpec, Stream, deduplicate, tensor_sha256
from .dreams import DreamPool, fp16_writer_for, score_pool, write_dreams
from .models import ModelFamily, load_learner, writer_for
from .parallel import parallel_session
from .randomness import DayRandomness, generator
from .schedule import ARMS, Protocol, events
from .trainer import RunOptions, Trainer


GERMAN_DAYS = 2
MATCH_TOLERANCE = 0.02
PROBES = ("dutch", "german", "web")
METHODS = ("dream", "plain", "replay", "replay_interleaved")


def switch_days(cfg):
    return tuple(
        DaySpec(language, "new", ((language, cfg.windows),))
        for language in ("dutch", *("german",) * GERMAN_DAYS)
    )


def build_stream_data(baseline, dutch, cfg):
    for key in ("model", "revision", "colab"):
        if baseline.provenance[key] != dutch.provenance[key]:
            raise ValueError(f"Candidate and baseline differ on {key}")
    if dutch.provenance["candidate_domain"] != "dutch" or dutch.provenance["colab"]:
        raise ValueError("A PDF-profile Dutch candidate bundle is required")
    for name, tensor in baseline.evaluation.items():
        if name != "dutch" and not torch.equal(tensor, dutch.evaluation[name]):
            raise ValueError(f"The Dutch bundle changed the {name} evaluation windows")
    held = torch.cat(tuple(dutch.evaluation.values()))
    dutch_train = dutch.train["dutch"]
    if len(dutch_train) != cfg.windows or len(deduplicate(dutch_train, held, stride=1)) != cfg.windows:
        raise ValueError("Dutch acquisition windows failed the evaluation overlap audit")
    # Screen German against Dutch practice too, so copied passages cannot refresh Dutch.
    german = baseline.train["german"]
    eligible = deduplicate(german, torch.cat((held, dutch_train)), stride=1)
    train = {"dutch": dutch_train, "german": eligible[:GERMAN_DAYS * cfg.windows].contiguous()}
    provenance = {
        **dutch.provenance, "german_source": baseline.provenance.get("sources", {}).get("german"),
        "german_input_sha256": tensor_sha256(german), "german_removed": len(german) - len(eligible),
        "overlap_tokens": 32, "overlap_stride": 1,
    }
    bundle = DataBundle(train, dutch.evaluation, dutch.general, provenance)
    Stream(cfg, bundle, switch_days(cfg))
    return bundle


def text_order(cfg, seed, night):
    rng = generator(seed, night, "text")
    plan = events(cfg, ARMS["finetune_nodream"], lambda n: torch.randperm(n, generator=rng).tolist(), range)
    return torch.tensor([event.windows for event in plan if event.kind == "text"])


def historical_windows(stream, seed, night):
    # Each encountered training window enters the archive once. This short stream
    # stays below the 4,096-window reservoir capacity. Daily holdouts never enter.
    prior = [stream.day(day, generator(seed, day, "split")).train for day in range(1, night)]
    return torch.cat(prior)


def source_hash():
    digest = sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


class SwitchTrainer(Trainer):
    def probes(self):
        return {name: self._ce(name) for name in PROBES}

    def pool(self, rng):
        cfg = self.protocol
        materialize = fp16_writer_for if self.options.fp16_dreams else writer_for
        with materialize(self.learner) as sampler:
            local = write_dreams(sampler, cfg.dreams, cfg.dream_length, cfg.burn,
                                 rng.dream(0), self.options.generation_batch)
            tokens = self.parallel.collect(local, cfg.dreams)
        del sampler
        with writer_for(self.learner) as scorer:
            _, targets = score_pool(scorer, local, cfg.dreams, self.local_batch, top_k=cfg.top_k)
        return DreamPool(tokens, targets)

    def shared_elapsed(self, start):
        # Use one clock for stopping decisions. All ranks must take the same number of steps.
        self.parallel.synchronize()
        value = perf_counter() - start if self.parallel.primary else 0.0
        return self.parallel.reduce(torch.tensor(value, device=self.parallel.device, dtype=torch.float64)).item()

    def german_day(self, method, night, trace, target_seconds=None, replay_steps=None):
        cfg = self.protocol
        seed = self.options.seed
        replaying = method in ("replay", "replay_interleaved")
        if replaying and (target_seconds is None or not math.isfinite(target_seconds) or target_seconds <= 0):
            raise ValueError("Historical replay requires a measured dreaming time for this day and seed")
        rng = DayRandomness.create(seed, night, self.parallel.device, self.parallel.rank, colab=False, nightly=True)
        day = self.stream.day(night, rng.split)
        order = text_order(cfg, seed, night)
        if method == "replay_interleaved" and (not isinstance(replay_steps, int) or replay_steps < len(order)):
            raise ValueError("Interleaved replay needs the completed control's replay count")
        order_hash = tensor_sha256(day.train[order.flatten()])
        counts = Counter()
        replay_sources = Counter()
        replay_seconds = 0.
        replay_rng = generator(seed, night, "historical-replay")
        dream_rng = generator(seed, night, "dream-practice")
        self.loss_history["replay"] = [0., 0]
        self.parallel.synchronize()
        self.parallel.barrier()
        start = perf_counter()
        archive = historical_windows(self.stream, seed, night) if replaying else None
        pool = self.pool(rng) if method == "dream" else None
        pool_seconds = self.shared_elapsed(start) if pool is not None else 0.

        def step(kind, tokens, targets=None):
            loss, gradient = self._optimize_batch(tokens, targets, kind, night)
            counts[kind] += 1
            if self.parallel.primary:
                trace.write(f"{night},{kind},{counts[kind]},{loss:.9g},{gradient:.9g}\n")

        def practice():
            nonlocal replay_seconds
            if pool is not None:
                ids = torch.randperm(len(pool.tokens), generator=dream_rng)[:cfg.batch_size]
                local = self.parallel.local(ids).to(self.parallel.device)
                step("dream", pool.tokens[local], pool.targets.select(local))
            elif archive is not None:
                tick = perf_counter()
                ids = torch.randperm(len(archive), generator=replay_rng)[:cfg.batch_size]
                dutch = int((ids < cfg.training_windows).sum())
                replay_sources["dutch"] += dutch
                replay_sources["german"] += cfg.batch_size - dutch
                step("replay", archive[self.parallel.local(ids)].to(self.parallel.device))
                self.parallel.synchronize()
                replay_seconds += perf_counter() - tick

        for position, ids in enumerate(order, start=1):
            step("text", day.train[self.parallel.local(ids)].to(self.parallel.device))
            if method == "replay_interleaved":
                # Same historical minibatches as the time-matched control, in the same
                # order. Distribute the whole count across the fresh German updates.
                due = (position * replay_steps + len(order) // 2) // len(order)
                for _ in range(due - counts["replay"]):
                    practice()
            else:
                practice()
        if method == "dream":
            for _ in range(cfg.block_steps):
                practice()
        if method == "replay":
            # Finish with useful replay work to the nearest whole optimizer step.
            # Rank zero supplies both clock and estimated step cost to every rank.
            step_cost = self.parallel.reduce(torch.tensor(
                replay_seconds / counts["replay"] if self.parallel.primary else 0.,
                dtype=torch.float64, device=self.parallel.device,
            )).item()
            while self.shared_elapsed(start) + step_cost / 2 < target_seconds:
                practice()
        self.optimizer.zero_grad(set_to_none=True)
        training_seconds = self.shared_elapsed(start)
        if counts["text"] != 3 * cfg.arrivals:
            raise RuntimeError("A method missed fresh German updates")
        if method == "dream" and counts["dream"] != len(order) + cfg.block_steps:
            raise RuntimeError("The dreaming optimizer budget changed")
        row = {
            "night": night, "ce": self.probes(), "fresh_text_sha256": order_hash,
            "steps": dict(counts), "training_seconds": training_seconds,
            "training_gpu_hours": training_seconds * self.parallel.size / 3600,
            "pool_seconds": pool_seconds,
            "pool_windows": len(pool.tokens) if pool is not None else 0,
            "pool_sha256": tensor_sha256(pool.tokens) if pool is not None else None,
            "archive_windows": len(archive) if archive is not None else 0,
            "archive_sha256": tensor_sha256(archive) if archive is not None else None,
            "replayed_windows": dict(replay_sources), "target_seconds": target_seconds,
        }
        if replaying:
            row["relative_time_difference"] = training_seconds / target_seconds - 1
            row["within_time_tolerance"] = abs(row["relative_time_difference"]) <= MATCH_TOLERANCE
        return row


def run_switch(root, seed, method):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    output = root / f"seed-{seed}" / method
    acquisition = output.parent / "acquire"
    config = json.loads((acquisition / "manifest.json").read_text())
    data = DataBundle.load(root / "data")
    cfg = Protocol()
    stream = Stream(cfg, data, switch_days(cfg))
    if (config["profile"] != "pdf" or config["arm"] != "finetune_nodream" or
        config["first_day_domain"] != "dutch" or config["options"]["seed"] != seed or
        config["options"]["learning_rate"] != 3e-6 or config["protocol"] != asdict(cfg) or
        config["precision"] != "bf16" or not config["options"]["fp16_dreams"] or
        config["data_hashes"]["train/dutch"] != tensor_sha256(data.train["dutch"]) or
        any(config["data_hashes"][f"eval/{k}"] != tensor_sha256(v) for k, v in data.evaluation.items()) or
        any(config[k] != data.provenance[k] for k in ("model", "revision"))):
        raise ValueError("Acquisition and switch training inputs differ")
    targets = None
    blocked = None
    if method in ("replay", "replay_interleaved"):
        reference = json.loads((output.parent / "dream/result.json").read_text())
        targets = {row["night"]: row for row in reference["german_days"]}
    if method == "replay_interleaved":
        blocked = json.loads((output.parent / "replay/result.json").read_text())["german_days"]
    with parallel_session("cuda") as parallel, run_lock(output, parallel):
        if parallel.size != 8 or config["world_size"] != parallel.size:
            raise ValueError("The comparison requires the same eight GPUs as Dutch acquisition")
        if (output / "result.json").exists():
            raise FileExistsError(f"A completed comparison already exists at {output}")
        family = ModelFamily.create(config["model"], config["revision"])
        learner = load_learner(family, parallel, bfloat16=True, initialization_seed=seed, checkpoint_activations=True)
        arm = "finetune_free" if method == "dream" else "finetune_nodream"
        trainer = SwitchTrainer(learner, stream, output, RunOptions(arm, seed, 3e-6, 16, 0, fp16_dreams=True))
        checkpoint = Checkpoints(acquisition, parallel)
        restored = checkpoint.restore(learner.network, trainer.optimizer, None)
        records = restored["records"]
        if [row["night"] for row in records] != [0, 1] or records[-1]["domain"] != "dutch":
            raise ValueError("The starting checkpoint must follow one Dutch day")
        after_dutch = trainer.probes()
        discrepancy = max(abs(after_dutch[name] - records[1]["eval"][name]["ce"]) for name in PROBES)
        adam_steps = {int(state["step"].item()) for state in trainer.optimizer.state.values()}
        if discrepancy > .001 or adam_steps != {3 * cfg.arrivals}:
            raise RuntimeError(f"Restored predictions or Adam state differ: CE delta {discrepancy}, steps {adam_steps}")
        result = {
            "method": method, "seed": seed, "model": config["model"], "revision": config["revision"],
            "checkpoint": checkpoint.latest().name, "adam_step_at_switch": 3 * cfg.arrivals,
            "source_sha256": source_hash(), "data_manifest_sha256": sha256((root / "data/manifest.json").read_bytes()).hexdigest(),
            "image": config["image_id"], "gpu_model": config["device"], "world_size": parallel.size,
            "learning_rate": 3e-6, "match_tolerance": MATCH_TOLERANCE,
            "base_ce": {name: records[0]["eval"][name]["ce"] for name in PROBES},
            "after_dutch_ce": after_dutch, "restore_max_ce_difference": discrepancy, "german_days": [],
        }
        with (output / "steps.csv" if parallel.primary else Path(os.devnull)).open("w") as trace:
            trace.write("night,step,count,loss,gradient_norm\n")
            for night in range(2, 2 + GERMAN_DAYS):
                ref = targets[night] if targets is not None else None
                control = blocked[night - 2] if blocked is not None else None
                row = trainer.german_day(method, night, trace, ref["training_seconds"] if ref else None,
                                         control["steps"]["replay"] if control else None)
                if ref is not None and row["fresh_text_sha256"] != ref["fresh_text_sha256"]:
                    raise RuntimeError("Fresh German batches differ between dreaming and replay")
                if control is not None and any(row[key] != control[key] for key in (
                    "steps", "archive_sha256", "replayed_windows", "fresh_text_sha256",
                )):
                    raise RuntimeError("Changing replay timing changed its examples or optimizer budget")
                result["german_days"].append(row)
                if parallel.primary:
                    trace.flush()
                    write_json(output / "progress.json", result)
                    print(f"German day {night-1} {row['steps']} {row['training_seconds']:.1f}s CE {row['ce']}", flush=True)
        if parallel.primary:
            write_json(output / "result.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("output", type=Path)
    switch = commands.add_parser("switch")
    switch.add_argument("root", type=Path)
    switch.add_argument("seed", type=int)
    switch.add_argument("method", choices=METHODS)
    args = parser.parse_args()
    if args.command == "prepare":
        baseline = DataBundle.load(Path("/data/olmo2-7b-pdf"))
        dutch = DataBundle.load(Path("/data/novelty-candidates-1/dutch"))
        build_stream_data(baseline, dutch, Protocol()).save(args.output)
    else:
        run_switch(args.root, args.seed, args.method)


if __name__ == "__main__":
    main()

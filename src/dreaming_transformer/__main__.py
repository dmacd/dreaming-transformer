"""Plan, prepare data, and execute a configured arm."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
from random import Random
import re
import tomllib

from .schedule import ARMS, EXPERIMENT1_REPLAY_PPM, Protocol, TINY, events, historical_passages, replay_batch_count


def _model_arguments(parser: argparse.ArgumentParser, *, required: bool) -> None:
    parser.add_argument("--model", required=required, default=None if required else "tiny")
    parser.add_argument("--revision", required=required)


def _pinned_revision(model: str, revision: str | None) -> None:
    if model != "tiny" and (not revision or not re.fullmatch(r"[0-9a-f]{40}", revision)):
        raise ValueError("Specify the full Hugging Face model commit SHA with --revision")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dreaming-transformer", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="print the optimizer and pool counts for a simulated day")
    plan.add_argument("--arm", choices=ARMS, required=True)
    plan.add_argument("--tiny", action="store_true")
    plan.add_argument("--replay-ppm", type=int, help="historical fraction in millionths per new batch")

    data = commands.add_parser("build-data", help="tokenize pinned datasets into a verified bundle")
    _model_arguments(data, required=True)
    data.add_argument("--sources", type=Path, required=True)
    data.add_argument("--output", type=Path, required=True)
    data.add_argument("--colab", action="store_true", help="use the Run 31 reconstruction rules")

    cache = commands.add_parser("import-colab-cache", help="validate and hash an original GPT-2 cache")
    _model_arguments(cache, required=True)
    cache.add_argument("--cache", type=Path, required=True)
    cache.add_argument("--output", type=Path, required=True)

    run = commands.add_parser("run", help="run one arm and seed, or resume at the last completed checkpoint")
    _model_arguments(run, required=False)
    run.add_argument("--arm", choices=ARMS, required=True)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--profile", choices=("tiny", "colab", "pdf"), default="tiny")
    run.add_argument("--data", type=Path)
    run.add_argument("--dated-stream", type=Path, help="verified daily windows and frozen four-choice factual probes")
    run.add_argument("--reference-batches", type=Path, help="reference arrival traces for uniform replay")
    run.add_argument("--replay-ppm", type=int, help="precalibrated share of past passages in millionths per fresh arrival")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    run.add_argument("--precision", choices=("bf16", "fp32"))
    run.add_argument("--lr", type=float, default=3e-5)
    run.add_argument("--ema-tau", type=int, default=776, help="moving teacher time constant in optimizer steps")
    run.add_argument("--record-finite-spikes", action="store_true",
                     help="log finite loss spikes and stop training on nonfinite losses or gradients")
    run.add_argument("--days", type=int)
    run.add_argument("--until-night", type=int)
    run.add_argument("--first-day-domain", help="use a single-domain first day for a novelty probe")
    run.add_argument("--generation-batch", type=int)
    run.add_argument("--fp16-dream-generation", action="store_true", help="use FP16 only for cached dream sampling")
    run.add_argument("--checkpoint-every", type=int, default=6)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--checkpoint-workspace", type=Path, help="directory for a sequential campaign's rolling recovery slot")
    run.add_argument("--record-batches", action="store_true", help="record the source and ordered passage IDs of every update")
    run.add_argument("--checkpoint-activations", action="store_true")
    run.add_argument("--live-fixed-targets", action="store_true")
    run.add_argument("--reshard-after-forward", choices=("full", "retain", "four"), default="full")
    run.add_argument("--snapshot-nights", type=int, nargs="+", default=(), help="export selected BF16 weights")
    return parser


def _day_counts(arm: str, protocol: Protocol, recent_days: int, *, reservoir_size: int = 0) -> dict:
    """Count updates, generated passages and evaluations for a day of the given schedule."""
    events_in_day = list(events(
        protocol, ARMS[arm], range, range, recent_days=recent_days,
        reservoir_size=reservoir_size, replay_rng=Random(0),
    ))
    counts = Counter("block" if event.block else event.kind for event in events_in_day)
    return {
        "arm": arm, "events": counts,
        "held_dreams": sum(event.count for event in events_in_day if event.kind == "held"),
        "pool_sizes": [event.count for event in events_in_day if event.kind == "pool"],
        "probes": [event.mark for event in events_in_day if event.kind == "probe"],
    }


def _plan(arm: str, protocol: Protocol, ppm: int | None = None) -> None:
    if arm == "standard_replay":
        if ppm is None:
            raise ValueError("Specify --replay-ppm for the standard replay plan")
        counts = {"arm": arm, "fraction": ppm / 1_000_000, "fresh_per_update": protocol.batch_size,
                  "updates_per_day": protocol.arrivals,
                  "old_samples_on_last_arrival": {
                      days: historical_passages(days * protocol.training_windows - protocol.batch_size, ppm)
                      for days in (1, 14, 38, 180)}}
    elif ppm is not None:
        raise ValueError("An explicit plan fraction applies to standard replay")
    elif arm == "uniform_replay":
        counts = {"arm": arm, "fraction_of_previous_windows": 0.013734, "fresh_batches_per_day": protocol.arrivals,
                  "replay_batches_by_day": [sum(map(replay_batch_count, range(day * protocol.arrivals,
                      (day + 1) * protocol.arrivals))) for day in range(38)]}
    elif ARMS[arm].stored_replay:
        counts = {
            "day_1": _day_counts(arm, protocol, 0),
            "day_2_onward": _day_counts(arm, protocol, 0, reservoir_size=protocol.training_windows),
        }
    elif ARMS[arm].schedule == "rolling":
        counts = {phase: _day_counts(arm, protocol, age)
                  for age, phase in enumerate(("day_1", "day_2", "day_3_onward"))}
    else:
        counts = _day_counts(arm, protocol, 0)
    print(json.dumps(counts, indent=2))


def _run(args: argparse.Namespace) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    from .checkpoints import Checkpoints, run_lock, write_json
    from .data import DOMAINS, DataBundle, DaySpec, Stream, core_stream, fixture_stream, tensor_sha256
    from .models import ModelFamily, load_learner
    from .parallel import paired_session, parallel_session
    from .trainer import RunOptions, Trainer
    from .uniform_replay import ReplayArchive

    colab = args.profile == "colab"
    if colab:
        torch.set_float32_matmul_precision("high")
    else:
        torch.use_deterministic_algorithms(True, warn_only=True)
    protocol = TINY if args.profile == "tiny" else Protocol()
    batch = (512 if colab else 16) if args.generation_batch is None else args.generation_batch
    family = ModelFamily.create(args.model, args.revision)
    options = RunOptions(
        args.arm, args.seed, args.lr, batch, args.checkpoint_every,
        colab, args.live_fixed_targets, ema_tau=args.ema_tau, validate_cache=args.profile == "pdf" or args.fp16_dream_generation,
        snapshot_nights=tuple(sorted(set(args.snapshot_nights))),
        fp16_dreams=args.fp16_dream_generation,
        compensated_fp16=bool(args.dated_stream and args.fp16_dream_generation and family.config.model_type == "olmo2"),
        record_batches=args.record_batches,
        record_finite_spikes=args.record_finite_spikes,
        standard_replay_ppm=args.replay_ppm if args.arm == "standard_replay" else None,
    )
    if colab and family.config.model_type != "gpt2":
        raise ValueError("The Colab profile requires GPT-2")
    if args.data is not None:
        data = DataBundle.load(args.data)
        if (data.provenance.get("model"), data.provenance.get("revision")) != (args.model, args.revision):
            raise ValueError("The data bundle belongs to a different model or revision")
        if bool(data.provenance.get("colab")) != colab:
            raise ValueError("The window bundle uses a different reconstruction profile")
        stream_days = core_stream(protocol.windows)
    elif args.profile == "tiny":
        fixture = fixture_stream(protocol, family.vocab)
        data, stream_days = fixture.data, fixture.days
    else:
        raise ValueError("A verified window bundle is required for the full protocol")
    if args.first_day_domain is not None:
        domain = args.first_day_domain
        if domain not in DOMAINS or domain not in data.train:
            raise ValueError(f"The stream has no training corpus for {domain}")
        day = DaySpec(domain, "new", ((domain, protocol.windows),))
        stream_days = (day,)
    if args.dated_stream:
        from .dated import DatedStream
        if args.profile not in ("colab", "pdf") or not args.data or args.first_day_domain:
            raise ValueError("Dated runs require verified English references and the full daily stream")
        stream = DatedStream(args.dated_stream, protocol, data, family)
    else:
        stream = Stream(protocol, data, stream_days)
    days = len(stream.days) if args.days is None else args.days
    end = days if args.until_night is None else args.until_night
    if not 1 <= end <= days <= len(stream.days):
        raise ValueError(f"Choose nights within the {len(stream.days)}-day stream")
    if any(night < 0 or night > days for night in options.snapshot_nights):
        raise ValueError("Snapshot nights must lie within the planned run")
    if (args.arm == "uniform_replay") != (args.reference_batches is not None):
        raise ValueError("Uniform replay requires the reference run's batch directory")
    if args.replay_ppm is not None and args.arm not in ("uniform_replay", "standard_replay"):
        raise ValueError("A historical sampling fraction requires an archive replay schedule")
    if args.arm == "uniform_replay" and colab and args.replay_ppm is None:
        raise ValueError("Use the replay fraction calibrated on the Colab model")

    paired = bool(args.profile == "pdf" and ARMS[args.arm].adapter_rank)
    if paired and family.config.model_type != "olmo2":
        raise ValueError("The PDF adapter profile requires OLMo 2")
    session = paired_session if paired else parallel_session
    with session(args.device) as parallel, run_lock(args.output, parallel):
        if args.dated_stream and paired:
            raise ValueError("Use the full-weight learner for the dated comparison")
        path = args.output / "manifest.json"
        bf16 = parallel.device.type == "cuda" if args.precision is None else args.precision == "bf16"
        checkpoint_activations = args.checkpoint_activations or parallel.sharded or paired
        if paired and not bf16:
            raise ValueError("Paired OLMo adapters require BF16 learning")
        reshard = {"full": True, "retain": False, "four": 4}[args.reshard_after_forward]
        if args.reshard_after_forward == "four" and (parallel.size <= 4 or parallel.size % 4):
            raise ValueError("Resharding to four ranks requires a larger world size divisible by four")
        code = Path(__file__).parent
        code_hash = sha256()
        for file in sorted(code.glob("*.py")):
            code_hash.update(file.name.encode())
            code_hash.update(file.read_bytes())
        data_files = {**{f"train/{name}": tensor for name, tensor in stream.data.train.items()}, **{
            f"eval/{name}": tensor for name, tensor in stream.data.evaluation.items()
        }, "general": stream.data.general}
        if stream.data.base_samples is not None:
            data_files["base_samples"] = stream.data.base_samples
        identity = {
            "arm": args.arm, "profile": args.profile, "model": args.model, "revision": args.revision,
            "days": days, "world_size": parallel.size, "fsdp2": parallel.sharded,
            "first_day_domain": args.first_day_domain,
            "device": torch.cuda.get_device_name(parallel.device) if parallel.device.type == "cuda" else "cpu",
            "precision": "bf16" if bf16 else "fp32", "checkpoint_activations": checkpoint_activations,
            "reshard_after_forward": args.reshard_after_forward,
            "protocol": asdict(protocol),
            "options": {**asdict(options), "snapshot_nights": list(options.snapshot_nights)},
            "data": stream.data.provenance,
            "data_hashes": {name: tensor_sha256(tensor) for name, tensor in data_files.items()},
            "tokenizer": {"vocab": family.vocab, "bos": family.bos, "special": list(family.special)},
            "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "datasets", "accelerate")},
            "image_id": os.environ.get("DREAMING_IMAGE_ID"),
            "distributed_environment": {
                key: os.environ[key]
                for key in (
                    "CUDA_DEVICE_ORDER", "CUBLAS_WORKSPACE_CONFIG",
                    "NCCL_P2P_DISABLE", "NCCL_P2P_LEVEL", "NCCL_SHM_DISABLE", "NCCL_CUMEM_HOST_ENABLE",
                    "NCCL_ALGO", "NCCL_PROTO", "NCCL_SOCKET_IFNAME",
                )
                if key in os.environ
            },
            "source_sha256": code_hash.hexdigest(),
        }
        archive = None
        if ARMS[args.arm].adapter_rank:
            from .lora import PROJECTIONS
            if paired:
                from .paired_lora import PROJECTIONS
                identity["placement"] = {"data_replicas": parallel.size, "gpus_per_replica": 2,
                                         "layers_per_gpu": family.config.num_hidden_layers // 2}
            rank = ARMS[args.arm].adapter_rank
            identity["adapter"] = {"rank": rank, "alpha": rank, "dropout": 0, "projections": list(PROJECTIONS),
                                   "initialization": "A normal std=1/sqrt(fan_in), B zero",
                                   "teacher": "frozen bedtime factors on shared base" if ARMS[args.arm].anchor == "fixed" else None,
                                   "real_order": "Colab nightly dreaming" if colab else "PDF nightly dreaming"}
        if args.reference_batches is not None:
            ppm = EXPERIMENT1_REPLAY_PPM if args.replay_ppm is None else args.replay_ppm
            archive = ReplayArchive.load(stream, args.seed, days, args.reference_batches, colab=colab, ppm=ppm)
            identity["replay"] = {"fraction": ppm / 1_000_000, "sampling": "uniform_without_replacement_per_arrival",
                                  "rng": "python.random.Random", "arrivals_sha256": archive.arrivals_sha256}
        if args.resume:
            if json.loads(path.read_text()) != identity:
                raise ValueError("Resume configuration or inputs differ from the saved manifest")
        elif parallel.primary:
            if path.exists():
                raise FileExistsError(f"A run already exists at {args.output}. Use --resume or choose a new directory.")
            write_json(path, identity)
        parallel.barrier()
        if paired:
            from .paired_lora import load_paired_learner
            learner = load_paired_learner(family, parallel)
        else:
            learner = load_learner(
                family, parallel, bfloat16=bf16, initialization_seed=args.seed,
                checkpoint_activations=checkpoint_activations, reshard_after_forward=reshard,
            )
        trainer = Trainer(learner, stream, args.output, options, archive=archive)
        if args.checkpoint_workspace:
            trainer.checkpoints = Checkpoints(args.checkpoint_workspace, parallel)
        restore = args.resume
        available = (trainer.checkpoints.root / "latest.json").exists()
        if restore and available and args.checkpoint_workspace:
            saved = json.loads((trainer.checkpoints.latest() / "run.json").read_text())
            available = saved.get("output", str(args.output)) == str(args.output)
        if restore and not available:
            records_path = args.output / "records.json"
            completed = json.loads(records_path.read_text())[-1]["night"] if records_path.exists() else 0
            if not options.checkpoint_every:
                raise FileNotFoundError("This run did not enable recovery checkpoints")
            if completed >= options.checkpoint_every:
                raise FileNotFoundError("A previously published recovery checkpoint is missing")
            if parallel.primary:
                print("No night has a published recovery checkpoint yet; replaying from the frozen base.", flush=True)
            restore = False
        trainer.run(end, resume_existing=restore)


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    try:
        if args.command == "plan":
            _plan(args.arm, TINY if args.tiny else Protocol(), args.replay_ppm)
            return
        _pinned_revision(args.model, args.revision)
        if args.command == "run":
            _run(args)
            return

        from .data import Stream, build_bundle, core_stream, load_colab_cache

        protocol = Protocol()
        if args.command == "build-data":
            with args.sources.open("rb") as source:
                config = tomllib.load(source)
            data = build_bundle(config, args.model, args.revision, protocol, colab=args.colab)
        else:
            data = load_colab_cache(args.cache, args.model, args.revision)
        Stream(protocol, data, core_stream())
        data.save(args.output)
        print(f"Verified window bundle saved to {args.output}")
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

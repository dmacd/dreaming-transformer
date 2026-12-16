"""Execute the shared schedule on one rank or a sharded learner."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from itertools import chain
import json
import math
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from torch import Tensor
import torch.distributed as dist

from .checkpoints import Checkpoints, write_json
from .data import Day, Stream, tensor_sha256
from .dreams import DreamPool, cache_distance, fp16_writer_for, live_targets, score_pool, write_dreams
from .evaluation import DreamClassifier, KLReference, cross_entropy
from .lora import bedtime_snapshot, install_adapter
from .models import CausalModel, FrozenTeacher, writer_for
from .objectives import Targets, dream_cross_entropy, text_cross_entropy
from .parallel import PairedParallel
from .randomness import DayRandomness, day_split_generator, generator
from .reservoir import WindowReservoir
from .schedule import ARMS, Event, events, historical_passages, replay_batch_count
from .snapshots import snapshot
from .standard_replay import mixed_batches, rank_rows
from .uniform_replay import ReplayArchive


@dataclass(frozen=True)
class RunOptions:
    arm: str
    seed: int
    learning_rate: float
    generation_batch: int
    checkpoint_every: int
    colab: bool = False
    live_fixed_targets: bool = False
    ema_tau: int = 776
    validate_cache: bool = False
    snapshot_nights: tuple[int, ...] = ()
    fp16_dreams: bool = False
    record_batches: bool = False
    record_finite_spikes: bool = False
    standard_replay_ppm: int | None = None
    compensated_fp16: bool = False

    def __post_init__(self) -> None:
        if (self.arm == "standard_replay") != (self.standard_replay_ppm is not None):
            raise ValueError("Specify a historical sampling fraction for standard replay")
        if self.standard_replay_ppm is not None:
            historical_passages(0, self.standard_replay_ppm)
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("The learning rate must be positive and finite")
        if self.generation_batch < 1 or self.checkpoint_every < 0:
            raise ValueError("Invalid generation batch or checkpoint cadence")
        if self.ema_tau < 1:
            raise ValueError("The moving teacher needs a positive averaging time")
        if self.live_fixed_targets and ARMS[self.arm].anchor != "fixed":
            raise ValueError("Live fixed targets require a fixed-anchor arm")
        if self.fp16_dreams and self.colab:
            raise ValueError("FP16 dream generation is incompatible with the Colab profile")
        if ARMS[self.arm].adapter_rank and self.snapshot_nights:
            raise ValueError("Nightly adapters use adapter-only recovery checkpoints")


@dataclass
class DayRecord:
    pools: dict[int, DreamPool] = field(default_factory=dict)
    pool_sizes: dict[int, int] = field(default_factory=dict)
    pool_hashes: dict[str, str] = field(default_factory=dict)
    dream_stats: dict[str, dict] = field(default_factory=dict)
    dream_kinds: dict[str, dict] = field(default_factory=dict)
    held: KLReference | None = None
    held_hash: str = ""
    same_day: dict[str, dict] = field(default_factory=dict)
    web: dict[str, dict] = field(default_factory=dict)
    steps: Counter = field(default_factory=Counter)
    blocks: Counter = field(default_factory=Counter)
    timings: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    loss_sums: Counter = field(default_factory=Counter)
    gradient_sum: float = 0.0
    batches: list = field(default_factory=list)
    history_samples: int = 0
    physical_batches: int = 0
    fresh_computations: int = 0
    history_computations: int = 0


@dataclass(frozen=True)
class RetainedDay:
    """The real training passages admitted on one day, including their source identities."""
    night: int
    tokens: Tensor
    sources: Tensor
    rows: Tensor

    def checkpoint(self) -> dict:
        return {"night": self.night, "tokens": self.tokens.tolist(), "sources": self.sources.tolist(),
                "rows": self.rows.tolist()}

    @classmethod
    def restore(cls, saved: dict) -> "RetainedDay":
        """Restore the actual recent text from the same atomic checkpoint as the optimizer."""
        return cls(saved["night"], torch.tensor(saved["tokens"], dtype=torch.int32),
                   torch.tensor(saved["sources"], dtype=torch.int32), torch.tensor(saved["rows"], dtype=torch.int64))


class Trainer:
    def __init__(self, learner: CausalModel, stream: Stream, output: Path, options: RunOptions,
                 *, archive: ReplayArchive | None = None):
        self.learner = learner
        self.parallel = learner.parallel
        self.paired = isinstance(self.parallel, PairedParallel)
        self.stream = stream
        self.protocol = stream.protocol
        self.options = options
        self.fp16_writer = partial(fp16_writer_for, compensated=options.compensated_fp16)
        self.arm = ARMS[options.arm]
        if (self.arm.schedule == "uniform_replay") != (archive is not None):
            raise ValueError("The replay trainer needs the verified reference archive")
        self.archive = archive
        self.reservoir = WindowReservoir.empty(self.protocol.text_length + 1) if self.arm.stored_replay else None
        self.recent_days: tuple[RetainedDay, ...] = ()
        self.history_days: list[Tensor] = []
        self.output = output
        if self.protocol.batch_size % self.parallel.size or self.protocol.held_dreams % self.parallel.size:
            raise ValueError("Optimizer batches and held-KL windows must divide across ranks")
        if self.protocol.top_k > learner.family.vocab:
            raise ValueError("Teacher top-k exceeds the model vocabulary")
        if options.colab and self.parallel.sharded:
            raise ValueError("Colab validation uses one eager process")
        if self.arm.adapter_rank and not (options.colab or self.paired):
            raise ValueError("Adapter training requires a GPT-2 Colab run or paired OLMo 2 replicas")
        if options.fp16_dreams and (not learner.bfloat16 or self.parallel.device.type != "cuda"):
            raise ValueError("FP16 dream generation requires a BF16 CUDA learner")
        self.checkpoint_model = (install_adapter(learner, self.arm.adapter_rank, options.seed)
                                 if self.arm.adapter_rank else learner.network)
        self.params = [p for p in self.checkpoint_model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.Adam(self.params, lr=options.learning_rate, foreach=False if self.paired else None)
        self.ema = FrozenTeacher(learner, tau=options.ema_tau) if self.arm.anchor == "ema" else None
        self.checkpoints = Checkpoints(output, self.parallel)
        self.loss_history = {"text": [0.0, 0], "dream": [0.0, 0]}
        if self.archive is not None or self.arm.stored_replay:
            self.loss_history["replay"] = [0.0, 0]
        self.ref_dtype = torch.float32 if options.colab else torch.float16
        self.local_batch = self.protocol.batch_size // self.parallel.size
        self.drift_batch = max(1, self.local_batch // 2)

    @property
    def live_fixed(self) -> bool:
        return self.arm.anchor == "fixed" and (
            self.options.live_fixed_targets or (self.options.colab or self.paired) and self.arm.schedule == "night"
        )

    @contextmanager
    def _timer(self, record: DayRecord, component: str):
        self.parallel.synchronize()
        start = perf_counter()
        yield
        self.parallel.synchronize()
        record.timings[component] += perf_counter() - start

    @contextmanager
    def _writer(self, source: CausalModel, record: DayRecord, *, fp16: bool = False):
        nested = ("t_gen", "t_held_ref", "t_targets")
        before = sum(record.timings[name] for name in nested)
        materialize = self.fp16_writer if fp16 else writer_for
        with self._timer(record, "t_writer"):
            with materialize(source) as writer:
                yield writer
            del writer
        record.timings["t_writer"] -= sum(record.timings[name] for name in nested) - before

    def _base_samples(self, writer: CausalModel) -> Tensor:
        cfg = self.protocol
        data = self.stream.data
        if self.options.validate_cache:
            sources = self.stream.source_names if self.options.compensated_fp16 else ("code",)
            checks, counts = {}, {}
            for name in sources:
                windows = data.evaluation[name][:cfg.batch_size, :128]
                local = self.parallel.local(windows).to(self.parallel.device)
                checks[name] = cache_distance(writer, local)
                counts[name] = len(windows)
                if not all(math.isfinite(value) for value in checks[name].values()):
                    raise RuntimeError(f"Nonfinite total-variation distance in the {name} cache check")
            worst = max(checks, key=lambda name: checks[name]["max_tv"])
            maximum = checks[worst]["max_tv"]
            if self.parallel.primary:
                metadata = {"precision": "fp16", "attention": "math_sdpa"} if self.options.fp16_dreams else {}
                if self.options.compensated_fp16:
                    metadata.update(accumulation="two_fp16_products_fp32_output", by_source=checks)
                mean = sum(checks[k]["mean_tv"] * n for k, n in counts.items()) / sum(counts.values())
                write_json(self.output / "cache_check.json", {"max_tv": maximum, "mean_tv": mean, **metadata})
            if maximum >= 0.01:
                raise RuntimeError(f"{worst} cache maximum TV {maximum:.6g} exceeds the 0.01 tolerance")
        samples = data.base_samples
        if samples is None or len(samples) < cfg.base_dreams:
            rng = (
                torch.Generator(device=self.parallel.device).manual_seed(23) if self.options.colab
                else generator(0, 0, "base", rank=self.parallel.rank, device=self.parallel.device)
            )
            batch_size = min(64, self.options.generation_batch) if self.paired else self.options.generation_batch
            local = write_dreams(
                writer, cfg.base_dreams, cfg.text_length, cfg.burn, rng, batch_size,
                colab=self.options.colab,
            )
            samples = self.parallel.collect(local, cfg.base_dreams)
        return samples[:cfg.base_dreams]

    def prepare_baseline(self) -> tuple[KLReference, DreamClassifier]:
        cfg = self.protocol
        data = self.stream.data
        samples = None
        if self.options.fp16_dreams:
            with self.fp16_writer(self.learner) as writer:
                samples = self._base_samples(writer)
            del writer
        with writer_for(self.learner) as writer:
            if samples is None:
                samples = self._base_samples(writer)
            held = self.parallel.local(samples[:cfg.held_dreams]).to(self.parallel.device)
            reference = KLReference.capture(writer, held, self.drift_batch, self.ref_dtype)
        return reference, DreamClassifier.fit(
            data, samples, self.learner.family.vocab, alpha=0.5 if self.options.colab else 1.0,
        )

    def _ce(self, name: str) -> float:
        return cross_entropy(self.learner, self.stream.data.evaluation[name], self.protocol.batch_size)

    def _evaluate(self) -> dict:
        return {name: {"ce": self._ce(name)} for name in self.stream.data.evaluation}

    def _dated_holdout(self, night: int) -> dict:
        """Measure the date's real held-out passages separately for every available source."""
        return {
            name: {"ce": cross_entropy(self.learner, windows, self.protocol.batch_size), "windows": len(windows)}
            for name, windows in self.stream.daily_holdouts[night - 1].items()
        }

    def _draw(
        self, writer: CausalModel, event: Event, rng: DayRandomness, record: DayRecord,
    ) -> tuple[Tensor, Tensor]:
        with self._timer(record, "t_gen"):
            local = write_dreams(
                writer, event.count, self.protocol.dream_length, self.protocol.burn,
                rng.dream(None if event.kind == "held" else event.stretch),
                self.options.generation_batch, colab=self.options.colab,
            )
            return local, self.parallel.collect(local, event.count)

    def _score(
        self,
        writer: CausalModel,
        event: Event,
        local: Tensor,
        tokens: Tensor,
        record: DayRecord,
        classifier: DreamClassifier,
        samples,
        night: int,
    ) -> None:
        if event.kind == "held":
            with self._timer(record, "t_held_ref"):
                record.held = KLReference.capture(writer, local, self.local_batch, self.ref_dtype)
                record.held_hash = tensor_sha256(tokens)
            return

        with self._timer(record, "t_targets"):
            top_k = self.protocol.top_k if self.arm.anchor == "fixed" and not self.live_fixed else None
            # Use the live teacher's per-rank shape when saving top-k targets.
            scoring_batch = self.local_batch if top_k is not None or self.paired else self.protocol.batch_size
            health, targets = score_pool(writer, local, event.count, scoring_batch, top_k=top_k)
            key = str(event.stretch)
            record.pool_hashes[key] = tensor_sha256(tokens)
            stats, kinds = classifier.summarize(tokens, health)
            record.dream_stats[key] = stats
            record.dream_kinds[key] = {"free": kinds}
            record.pools[event.stretch] = DreamPool(tokens, targets)
            record.pool_sizes[event.stretch] = event.count
            if self.parallel.primary:
                samples.write(f"Night {night} pool {event.stretch}\n")
                for row in tokens[:3, :64].cpu():
                    samples.write(self.learner.family.decode(row) + "\n")

    def _write_events(
        self, source: CausalModel, pending: list[Event], rng: DayRandomness, record: DayRecord,
        classifier: DreamClassifier, samples, night: int,
    ) -> None:
        if self.options.fp16_dreams:
            with self._writer(source, record, fp16=True) as sampler:
                draws = [self._draw(sampler, event, rng, record) for event in pending]
            del sampler
            # Release the full FP16 replica before gathering the BF16 scoring replica.
            with self._writer(source, record) as writer:
                for event, (local, tokens) in zip(pending, draws, strict=True):
                    self._score(writer, event, local, tokens, record, classifier, samples, night)
            return
        with self._writer(source, record) as writer:
            for event in pending:
                local, tokens = self._draw(writer, event, rng, record)
                self._score(writer, event, local, tokens, record, classifier, samples, night)

    def _check_loss(self, mean: float, kind: str, night: int) -> None:
        previous_sum, previous_count = self.loss_history[kind]
        if not math.isfinite(mean):
            raise FloatingPointError(f"Night {night} {kind} loss {mean} violates the stability check")
        if not previous_count or mean <= 3 * previous_sum / previous_count:
            return
        if self.options.record_finite_spikes:
            if self.parallel.primary:
                event = {"night": night, "kind": kind, "batch_loss": mean, "prior_batches": previous_count,
                         "prior_mean": previous_sum / previous_count}
                with (self.output / "finite-loss-spikes.jsonl").open("a") as file:
                    print(json.dumps(event, allow_nan=False), file=file)
            return
        if kind == "replay" and self.reservoir is not None:
            # A single early draw can be an unrepresentative estimate of the fixed
            # pool. Check against its exact mean at the same weights before updating.
            start = perf_counter()
            pool = self.reservoir.tokens
            population = cross_entropy(self.learner, pool, self.protocol.batch_size)
            passes = math.isfinite(population) and mean <= 3 * population
            if self.parallel.primary:
                with (self.output / "stability-checks.jsonl").open("a") as file:
                    print(
                        json.dumps(
                            {
                                "night": night,
                                "batch_loss": mean,
                                "prior_batches": previous_count,
                                "prior_mean": previous_sum / previous_count,
                                "reservoir_windows": len(pool),
                                "population_mean": population if math.isfinite(population) else None,
                                "confirmed_stable": passes,
                                "seconds": perf_counter() - start,
                            }
                        ),
                        file=file,
                    )
            if passes:
                batch_equivalents = len(pool) / self.protocol.batch_size
                self.loss_history[kind] = [population * batch_equivalents, batch_equivalents]
                return
        raise FloatingPointError(f"Night {night} {kind} loss {mean} violates the stability check")

    def _apply_gradients(self, mean: float, kind: str) -> tuple[float, float]:
        gradient = self.parallel.clip_gradients(self.params, 1.0)
        self.optimizer.step()
        if self.ema is not None:
            self.ema.update()
        previous_sum, previous_count = self.loss_history[kind]
        self.loss_history[kind] = [previous_sum + mean, previous_count + 1]
        return mean, gradient

    def _loss(self, batch: Tensor, targets: Targets | None) -> Tensor:
        logits = self.learner.logits(batch)
        return text_cross_entropy(logits, batch) if targets is None else dream_cross_entropy(logits, targets)

    def _optimize_batch(self, batch: Tensor, targets: Targets | None, kind: str, night: int) -> tuple[float, float]:
        loss = self._loss(batch, targets)
        mean = self.parallel.reduce(loss.detach().clone()).item() / self.parallel.size
        self._check_loss(mean, kind, night)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        return self._apply_gradients(mean, kind)

    def _mixed_update(self, tokens: Tensor, event: Event, record: DayRecord, night: int) -> tuple[float, float]:
        """Accumulate the mean token loss over one combined batch, then clip and step once."""
        fresh, old = event.windows, event.history
        boundary = fresh[0]
        if any(i < 0 or i >= boundary for i in old):
            raise ValueError("Historical samples must precede the current arrival")
        denominator = len(fresh) + len(old)
        self.optimizer.zero_grad(set_to_none=True)
        mean = torch.zeros((), device=self.parallel.device)
        layout = []
        for chunk in mixed_batches(fresh, old):
            rows, masses, counts = rank_rows(chunk, self.parallel.rank, self.parallel.size)
            batch = tokens[rows].to(self.parallel.device)
            per_token = text_cross_entropy(self.learner.logits(batch), batch, reduction="none")
            per_window = per_token.view(len(rows), -1).mean(1)
            weights = per_window.new_tensor(masses)
            loss = (per_window * weights).sum() / denominator
            if self.parallel.size > 1:
                # FSDP averages gradients over ranks. Sum the global weighted example losses.
                loss = loss * self.parallel.size
            loss.backward()
            mean += loss.detach()
            layout.append(tuple(counts))
        value = self.parallel.reduce(mean).item() / self.parallel.size
        self._check_loss(value, "text", night)
        record.history_samples += len(old)
        record.physical_batches += len(layout)
        record.fresh_computations += sum(a for a, _ in layout)
        record.history_computations += sum(b for _, b in layout)
        if self.options.record_batches:
            record.batches.append(["mixed", list(fresh), list(old), layout])
        return self._apply_gradients(value, "text")

    def _update(
        self, training_tokens: Tensor, event: Event, rng: DayRandomness, record: DayRecord,
        teacher: CausalModel | None, night: int,
    ) -> tuple[float, float]:
        if self.options.standard_replay_ppm is not None:
            return self._mixed_update(training_tokens, event, record, night)
        if event.kind in ("text", "replay"):
            if self.options.record_batches and self.parallel.primary:
                record.batches.append(["block_replay" if event.block else event.kind, None, list(event.windows)])
            if event.kind == "replay":
                training_tokens = (self.reservoir.tokens if self.reservoir is not None
                                   else training_tokens[:event.stretch * self.protocol.batch_size])
            rows = self.parallel.local(torch.tensor(event.windows))
            batch = training_tokens[rows].to(self.parallel.device)
            if event.kind == "text" and ((self.arm.adapter_rank and self.arm.anchor == "none") or self.arm.stored_replay):
                # The nightly dreamer consumes this draw before shuffling the next real pass.
                torch.randperm(self.protocol.dreams, generator=rng.text)
            return self._optimize_batch(batch, None, event.kind, night)
        pool = record.pools[event.stretch]
        order = torch.randperm(len(pool.tokens), generator=rng.text)[:self.protocol.batch_size]
        if self.options.record_batches and self.parallel.primary:
            record.batches.append(["block_dream" if event.block else "dream", event.stretch, order.tolist()])
        rows = self.parallel.local(order).to(self.parallel.device)
        batch = pool.tokens[rows]
        if pool.targets is not None:
            targets = pool.targets.select(rows)
        else:
            assert teacher is not None
            targets = live_targets(teacher, batch, self.protocol.top_k)
        return self._optimize_batch(batch, targets, "dream", night)

    def _probe(self, record: DayRecord, day: Day, mark: str) -> None:
        with self._timer(record, "t_probe"):
            record.same_day[mark] = {name: self._ce(name) for name, _ in day.spec.quotas}
            record.web[mark] = {"web": self._ce("web")}

    def _assert_budget(self, record: DayRecord, night: int) -> None:
        cfg = self.protocol
        passes = 1 + len(self.recent_days) if self.arm.schedule == "rolling" else 3
        text = passes * cfg.arrivals
        if self.options.standard_replay_ppm is not None:
            text = cfg.arrivals
            starts = range((night - 1) * cfg.training_windows, night * cfg.training_windows, cfg.batch_size)
            expected = sum(historical_passages(n, self.options.standard_replay_ppm) for n in starts)
            if record.history_samples != expected:
                raise RuntimeError(f"Expected {expected} mixed historical samples on day {night}")
        if self.archive is not None:
            text = cfg.arrivals
            expected_replay = sum(replay_batch_count(n, self.archive.ppm) for n in range((night - 1) * text, night * text))
            if record.steps["replay"] != expected_replay:
                raise RuntimeError(f"Expected {expected_replay} replay updates on day {night}")
        if self.reservoir is not None:
            expected_replay = text + cfg.block_steps if self.reservoir.seen else 0
            if record.steps["replay"] != expected_replay:
                raise RuntimeError(f"Expected {expected_replay} stored-replay updates on day {night}")
        actual = (record.steps["text"], record.steps["dream"], record.steps["rem"], sum(record.pool_sizes.values()))
        expected = (text, 0, 0, 0) if self.arm.anchor == "none" else (text, text, cfg.block_steps, cfg.dreams)
        if actual != expected or record.held is None:
            raise RuntimeError(f"Budget mismatch, expected {expected}, observed {actual}")

    def run_day(self, night: int, base: KLReference, classifier: DreamClassifier, steps, samples) -> dict:
        start = perf_counter()
        if self.parallel.device.type == "cuda":
            for device in self.parallel.devices:
                torch.cuda.reset_peak_memory_stats(device)
        rng = DayRandomness.create(
            self.options.seed, night, self.parallel.device, self.parallel.rank,
            colab=self.options.colab, nightly=self.arm.schedule == "night",
        )
        day = self.stream.day(night, rng.split)
        if self.arm.schedule == "rolling" and tuple(d.night for d in self.recent_days) != tuple(range(night - 1, max(0, night - 3), -1)):
            raise ValueError(f"The recent training buffer does not cover the preceding days for night {night}")
        if self.options.standard_replay_ppm is not None:
            training_tokens = torch.cat([*self.history_days, day.train])
            plan = events(
                self.protocol, self.arm, range, range, prior_arrivals=(night - 1) * self.protocol.arrivals,
                replay_rng=Random(f"{self.options.seed}/{night}/standard-replay"),
                replay_ppm=self.options.standard_replay_ppm,
            )
        elif self.archive is not None:
            training_tokens = self.archive.tokens[:night * self.protocol.training_windows]
            plan = iter(self.archive.days[night - 1])
        else:
            training_tokens = (torch.cat((day.train, *(d.tokens for d in self.recent_days)))
                               if self.recent_days else day.train)
            plan = events(
                self.protocol, self.arm,
                lambda length: torch.randperm(length, generator=rng.text).tolist(),
                lambda length: torch.randperm(length, generator=rng.shuffle).tolist(),
                recent_days=len(self.recent_days),
                reservoir_size=len(self.reservoir.rows) if self.reservoir is not None else 0,
                replay_rng=Random(f"{self.options.seed}/{night}/draw") if self.reservoir is not None else None,
            )
        record = DayRecord()
        teacher = self.ema.model if self.ema is not None else None
        writer = self.learner
        if self.live_fixed:
            if self.arm.adapter_rank:
                teacher = writer = bedtime_snapshot(self.learner)
            else:
                teacher = FrozenTeacher(self.learner, tau=None).model
        pending = []
        for first_update in plan:
            if first_update.kind not in ("held", "pool"):
                break
            pending.append(first_update)
        self._write_events(writer, pending, rng, record, classifier, samples, night)
        check_targets = self.paired and teacher is not None and night == 1
        if check_targets:
            pool = next(iter(record.pools.values()))
            check_rows = self.parallel.local(pool.tokens[:self.protocol.batch_size])
            bedtime_targets = live_targets(self.learner, check_rows, self.protocol.top_k)
        for event in chain((first_update,), plan):
            if event.kind == "probe":
                self._probe(record, day, event.mark)
                continue
            if event.kind == "pool":
                assert self.ema is not None
                self.optimizer.zero_grad(set_to_none=True)
                self._write_events(self.ema.model, [event], rng, record, classifier, samples, night)
                continue
            with self._timer(record, "t_text" if event.kind in ("text", "replay") else "t_dreams"):
                loss, gradient = self._update(training_tokens, event, rng, record, teacher, night)
            if check_targets and event.kind == "text":
                fixed = live_targets(teacher, check_rows, self.protocol.top_k)
                changed = (fixed.indices != bedtime_targets.indices).sum()
                max_error = (fixed.values - bedtime_targets.values).abs().max()
                changed_indices = self.parallel.reduce(changed).item()
                max_error = self.parallel.reduce(max_error, dist.ReduceOp.MAX).item()
                if changed_indices or max_error != 0:
                    raise RuntimeError("The bedtime top-k targets changed after a learner update")
                if self.parallel.primary:
                    write_json(self.output / "target_check.json", {
                        "night": night, "rows": self.protocol.batch_size, "top_k": self.protocol.top_k,
                        "changed_indices": changed_indices, "max_probability_difference": max_error,
                    })
                check_targets = False
            key = "rem" if event.block and event.kind == "dream" else event.kind
            record.steps[key] += 1
            if event.block:
                record.blocks[event.stretch] += 1
            record.loss_sums[event.kind] += loss
            record.gradient_sum += gradient
            if self.parallel.primary:
                steps.write(f"{night},{key},{event.stretch},{loss:.9g},{gradient:.9g}\n")
                if (self.archive is not None and key == "text") or self.paired:
                    steps.flush()
        self.optimizer.zero_grad(set_to_none=True)
        self._assert_budget(record, night)
        with self._timer(record, "t_eval"):
            evaluation = self._evaluate()
            kl_bed = record.held.compare(self.learner, self.local_batch)
            drift = base.compare(self.learner, self.drift_batch)
        result = self._record(night, day, record, evaluation, kl_bed, drift, perf_counter() - start)
        if self.options.standard_replay_ppm is not None:
            self.history_days.append(day.train)
            result["standard_replay"] = {
                "fresh_samples": len(day.train), "historical_samples": record.history_samples,
                "physical_batches": record.physical_batches, "fresh_computations": record.fresh_computations,
                "history_computations": record.history_computations,
                "stored_windows": len(training_tokens),
                "stored_token_bytes": training_tokens.numel() * training_tokens.element_size(),
                "admitted_sha256": [tensor_sha256(t) for t in (day.train, day.train_sources, day.source_rows)],
            }
        if self.reservoir is not None:
            self.reservoir = self.reservoir.admit(day, Random(f"{self.options.seed}/{night}/admit"))
            result["reservoir"] = {"seen": self.reservoir.seen, "windows": len(self.reservoir.rows),
                                   "bytes": sum(t.numel() * t.element_size() for t in
                                                (self.reservoir.tokens, self.reservoir.sources, self.reservoir.rows))}
        if self.arm.schedule == "rolling":
            current = RetainedDay(night, day.train, day.train_sources, day.source_rows)
            self.recent_days = (current, *self.recent_days[:1])
        return result

    def _record(
        self, night: int, day: Day, record: DayRecord, evaluation: dict, kl_bed: float, drift: float, elapsed: float,
    ) -> dict:
        cuda = self.parallel.device.type == "cuda"
        keys = ("t_text", "t_dreams", "t_gen", "t_probe", "t_targets", "t_held_ref", "t_writer", "t_eval")
        local = [*(record.timings[name] for name in keys), elapsed]
        maxima = self.parallel.reduce(torch.tensor(local, device=self.parallel.device, dtype=torch.float64), dist.ReduceOp.MAX)
        timing = dict(zip((*keys, "seconds"), maxima.tolist(), strict=True))
        peaks = [[torch.cuda.max_memory_allocated(d), torch.cuda.max_memory_reserved(d)] if cuda else [0, 0]
                 for d in self.parallel.devices]
        values = torch.tensor(peaks, device=self.parallel.device, dtype=torch.int64)
        memory = self.parallel.collect(values, self.parallel.size * len(peaks)).tolist()
        counts = record.steps
        if self.options.record_batches and self.parallel.primary:
            directory = self.output / "batches"
            directory.mkdir(exist_ok=True)
            history = {}
            if self.options.standard_replay_ppm is not None:
                history["window_indexing"] = "zero-based positions in current_windows in arrival order across days"
                history["columns"] = ["update_type", "fresh_ids", "historical_ids", "physical_fresh_and_old_counts"]
            if self.archive is not None:
                history["window_indexing"] = "zero-based positions in all current_windows concatenated in day order"
            if self.reservoir is not None:
                history["reservoir_windows"] = [[self.stream.source_names[s], r] for s, r in
                                                zip(self.reservoir.sources.tolist(), self.reservoir.rows.tolist(), strict=True)]
            if self.arm.schedule == "rolling":
                history["revisit_days"] = [
                    {"night": d.night, "windows": [[self.stream.source_names[source], row] for source, row in
                                                    zip(d.sources.tolist(), d.rows.tolist(), strict=True)]}
                    for d in self.recent_days]
            write_json(directory / f"night-{night:04d}.json", {
                "night": night, "columns": ["update_type", "dream_pool", "window_ids"],
                "current_windows": [[self.stream.source_names[source], row] for source, row in
                                    zip(day.train_sources.tolist(), day.source_rows.tolist(), strict=True)],
                **history, "pool_sha256": record.pool_hashes, "updates": record.batches,
            })
        return {
            "night": night, "domain": day.spec.domain, "kind": day.spec.kind, "K": 1,
            "eval": evaluation, "drift": drift, "kl_bed": {"0": kl_bed},
            "sameday": record.same_day, "midday": record.web,
            "day": {
                "text": counts["text"], "dreams": counts["dream"], "rem": counts["rem"],
                "pools": list(record.pool_sizes.values()),
                "rems": [record.blocks[index] for index in record.pool_sizes],
                "cycles": len(record.pools), "arrivals": self.protocol.arrivals,
                **{name: timing[name] for name in keys if name != "t_eval"},
            },
            "text_batches": counts["text"], "dream_batches": counts["dream"], "rem_batches": counts["rem"],
            **({"replay_batches": counts["replay"]} if self.archive is not None or self.arm.stored_replay else {}),
            "dream_stats": record.dream_stats, "dream_kinds": record.dream_kinds,
            "dream_hashes": record.pool_hashes, "held_hash": record.held_hash,
            "seconds": timing["seconds"] - timing["t_eval"],
            "t_eval": timing["t_eval"], "seconds_total": timing["seconds"],
            "peak_mem_gb": max(row[0] for row in memory) / 1e9,
            "peak_reserved_gb": max(row[1] for row in memory) / 1e9,
            "memory_by_rank": [
                {"rank": rank, "allocated_bytes": row[0], "reserved_bytes": row[1]}
                for rank, row in enumerate(memory)
            ],
            "lr": {"0": self.options.learning_rate},
            "losses": {
                "text": record.loss_sums["text"] / counts["text"],
                "dream": record.loss_sums["dream"] / (counts["dream"] + counts["rem"]) if counts["dream"] else None,
            },
            "grad_norm_mean": record.gradient_sum / counts.total(),
        }

    def run(self, end: int, *, resume_existing: bool) -> list[dict]:
        base, classifier = self.prepare_baseline()
        ema = self.ema.model.network if self.ema is not None else None
        records = [{"night": 0, "domain": None, "kind": None, "K": 1, "eval": self._evaluate(), "drift": 0.0}]
        facts = self.stream.facts
        if facts is not None and not resume_existing:
            records[0]["fact_base"] = facts.score(self.learner, self.output, "base", 0)
            if facts.period == "pilot" and self.options.seed == 0:
                facts.time_scorer(self.learner, self.output)
        if resume_existing:
            metadata = self.checkpoints.restore(self.checkpoint_model, self.optimizer, ema)
            if metadata.get("output", str(self.output)) != str(self.output):
                raise ValueError("The recovery checkpoint belongs to a different run")
            records = metadata["records"]
            self.loss_history = metadata["loss_history"]
            if self.options.standard_replay_ppm is not None:
                for row in records[1:]:
                    n = row["night"]
                    admitted = self.stream.day(n, day_split_generator(self.options.seed, n, colab=self.options.colab))
                    hashes = [tensor_sha256(t) for t in (admitted.train, admitted.train_sources, admitted.source_rows)]
                    if hashes != row["standard_replay"]["admitted_sha256"]:
                        raise ValueError(f"Replay archive differs from its checkpoint on night {n}")
                    self.history_days.append(admitted.train)
            if self.arm.schedule == "rolling":
                self.recent_days = tuple(RetainedDay.restore(d) for d in metadata["recent_days"])
            if self.reservoir is not None:
                self.reservoir = WindowReservoir.restore(metadata["reservoir"], self.protocol.text_length + 1)
        elif 0 in self.options.snapshot_nights:
            snapshot(self.learner, self.output / "snapshots", 0)
        if self.parallel.primary:
            print(f"{self.options.arm} seed {self.options.seed} beginning after night {records[-1]['night']}", flush=True)
            write_json(self.output / "records.json", records)
        start = records[-1]["night"] + 1
        with (self.output / f"steps-from-{start:04d}.csv").open("w") if self.parallel.primary else open("/dev/null", "w") as steps:
            with (self.output / "dreams_sample.txt").open("a") if self.parallel.primary else open("/dev/null", "w") as samples:
                steps.write("night,step,stretch,loss,gradient_norm\n")
                for night in range(start, end + 1):
                    # Text loss changes scale when the stream changes domain.
                    if records[-1]["domain"] != self.stream.days[night - 1].domain:
                        self.loss_history["text"] = [0.0, 0]
                    # Yesterday's arrivals change the replay population, sometimes adding
                    # an entirely new language. Compare losses within one fixed reservoir.
                    if self.reservoir is not None:
                        self.loss_history["replay"] = [0.0, 0]
                    if facts is not None:
                        pre = facts.score(self.learner, self.output, "pre", night)
                    if self.stream.daily_holdouts:
                        pre_holdout = self._dated_holdout(night)
                    record = self.run_day(night, base, classifier, steps, samples)
                    if self.stream.daily_holdouts:
                        record["date_holdout"] = {"pre": pre_holdout, "post": self._dated_holdout(night)}
                        if self.options.standard_replay_ppm is not None and night == len(self.stream.days):
                            by_source = defaultdict(list)
                            for holdout in self.stream.daily_holdouts:
                                for source, windows in holdout.items():
                                    by_source[source].append(windows)
                            record["all_dates_holdout"] = {}
                            for source, parts in by_source.items():
                                windows = torch.cat(parts)
                                record["all_dates_holdout"][source] = {
                                    "ce": cross_entropy(self.learner, windows, self.protocol.batch_size),
                                    "windows": len(windows),
                                }
                    if facts is not None:
                        record["fact_pre"] = pre
                        record["fact_night"] = facts.score(self.learner, self.output, "night", night)
                    records.append(record)
                    if night in self.options.snapshot_nights:
                        snapshot(self.learner, self.output / "snapshots", night)
                    if self.options.checkpoint_every and night % self.options.checkpoint_every == 0:
                        metadata = {"records": records, "loss_history": self.loss_history, "output": str(self.output)}
                        if self.arm.schedule == "rolling":
                            metadata["recent_days"] = [d.checkpoint() for d in self.recent_days]
                        if self.reservoir is not None:
                            metadata["reservoir"] = self.reservoir.checkpoint()
                        self.checkpoints.save(
                            self.checkpoint_model, self.optimizer, ema,
                            metadata,
                        )
                    if self.parallel.primary:
                        steps.flush()
                        samples.flush()
                        write_json(self.output / "records.json", records)
                        web = record["eval"]["web"]["ce"]
                        eta = sum(row["seconds_total"] for row in records[start:]) / (night - start + 1) * (end - night)
                        print(
                            f"night {night:02d} {record['domain']} web CE {web:.5f} "
                            f"elapsed {record['seconds_total']:.2f}s [{night}/{end}, ETA {eta/60:.1f} min]", flush=True,
                        )
        return records

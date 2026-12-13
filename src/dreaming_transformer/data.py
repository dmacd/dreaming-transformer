"""Construct and verify token windows and the chronological stream."""

from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from safetensors.torch import load_file, save_file
import torch
from torch import Tensor

from .randomness import generator
from .schedule import Protocol


DOMAINS = ("code", "german", "dutch", "pubmed", "french")
EVAL_SETS = (*DOMAINS, "web", "c4", "pile")


@dataclass(frozen=True)
class DaySpec:
    domain: str
    kind: str
    quotas: tuple[tuple[str, int], ...]


def core_stream(windows: int = 640) -> tuple[DaySpec, ...]:
    if windows % 4:
        raise ValueError("The core stream needs quarter-day allocations")

    def days(domain: str, kind: str, count: int) -> list[DaySpec]:
        return [DaySpec(domain, kind, ((domain, windows),))] * count

    near = [
        DaySpec(
            f"german{100-dutch*25}+dutch{dutch*25}",
            "near",
            (("german", (4-dutch) * windows // 4), ("dutch", dutch * windows // 4)),
        )
        for dutch in range(1, 4)
    ]
    mixed = DaySpec("code50+pubmed50", "mixed", (("code", windows // 2), ("pubmed", windows // 2)))
    return (
        *days("code", "new", 6),
        *days("german", "new", 6),
        *days("code", "return", 2),
        *near,
        *days("dutch", "near", 3),
        *days("pubmed", "new", 6),
        *days("french", "new", 1),
        mixed,
        mixed,
        *days("code", "return", 6),
        *days("german", "return", 3),
    )


def window_needs(days: Iterable[DaySpec]) -> dict[str, int]:
    totals: Counter[str] = Counter()
    for spec in days:
        for name, size in spec.quotas:
            totals[name] += size
    return dict(totals)


def token_windows(documents: Iterable[list[int]], width: int) -> Iterator[list[int]]:
    """Pack consecutive whole windows and discard one residual tail."""
    tail: list[int] = []
    for doc in documents:
        packed = tail + doc
        end = len(packed) - len(packed) % width
        for start in range(0, end, width):
            yield packed[start : start + width]
        tail = packed[end:]


def _run_bytes(windows: Tensor, run: int, stride: int) -> Iterator[bytes]:
    # Token ids are canonical 32-bit integers for hashing and substring lookup.
    for window in windows.to(dtype=torch.int32, device="cpu").contiguous().numpy():
        raw = window.tobytes()
        for start in range(0, len(raw) - 4 * run + 1, 4 * stride):
            yield raw[start : start + 4 * run]


def deduplicate(train: Tensor, heldout: Tensor, *, run: int = 32, stride: int = 8) -> Tensor:
    held = set(_run_bytes(heldout, run, 1))
    kept = [
        not any(key in held for key in _run_bytes(window, run, stride))
        for window in train.split(1)
    ]
    return train[torch.tensor(kept, dtype=torch.bool)]


def tensor_sha256(tensor: Tensor) -> str:
    canonical = tensor.to(dtype=torch.int32, device="cpu").contiguous().numpy().astype("<i4", copy=False)
    return sha256(canonical.tobytes()).hexdigest()


@dataclass(frozen=True)
class DataBundle:
    train: dict[str, Tensor]
    evaluation: dict[str, Tensor]
    general: Tensor
    provenance: dict
    base_samples: Tensor | None = None

    def save(self, destination: Path) -> None:
        if destination.exists():
            raise FileExistsError(f"Window bundle already exists at {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        tensors = {
            **{f"train/{name}": value for name, value in self.train.items()},
            **{f"eval/{name}": value for name, value in self.evaluation.items()},
            "general": self.general,
        }
        if self.base_samples is not None:
            tensors["base_samples"] = self.base_samples
        tensors = {key: value.to(dtype=torch.int32, device="cpu").contiguous() for key, value in tensors.items()}
        manifest = {
            "provenance": self.provenance,
            "tensors": {
                key: {"shape": list(value.shape), "sha256": tensor_sha256(value)}
                for key, value in tensors.items()
            },
        }
        with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as staged:
            directory = Path(staged)
            save_file(tensors, directory / "windows.safetensors")
            (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            directory.rename(destination)

    @classmethod
    def load(cls, directory: Path) -> "DataBundle":
        manifest = json.loads((directory / "manifest.json").read_text())
        tensors = load_file(directory / "windows.safetensors")
        if tensors.keys() != manifest["tensors"].keys():
            raise ValueError("Window tensors and manifest names differ")
        for name, value in tensors.items():
            entry = manifest["tensors"][name]
            if value.dtype != torch.int32 or list(value.shape) != entry["shape"]:
                raise ValueError(f"Unexpected shape or dtype for window tensor {name}")
            if tensor_sha256(value) != entry["sha256"]:
                raise ValueError(f"Window hash mismatch for {name}")
        return cls(
            {key[6:]: value for key, value in tensors.items() if key.startswith("train/")},
            {key[5:]: value for key, value in tensors.items() if key.startswith("eval/")},
            tensors["general"],
            manifest["provenance"],
            tensors.get("base_samples"),
        )


@dataclass(frozen=True)
class Day:
    spec: DaySpec
    train: Tensor
    holdout: Tensor
    train_sources: Tensor
    source_rows: Tensor


class Stream:
    source_names = DOMAINS
    facts = None
    daily_holdouts = ()

    def __init__(self, protocol: Protocol, data: DataBundle, days: tuple[DaySpec, ...]):
        self.protocol = protocol
        self.data = data
        self.days = days
        self.slices: list[tuple[tuple[str, slice], ...]] = []
        offsets: Counter[str] = Counter()
        for spec in days:
            if sum(count for _, count in spec.quotas) != protocol.windows:
                raise ValueError(f"Incorrect window count for {spec.domain}")
            day_slices = []
            for name, count in spec.quotas:
                start, end = offsets[name], offsets[name] + count
                offsets[name] = end
                day_slices.append((name, slice(start, end)))
            self.slices.append(tuple(day_slices))
        for name, count in offsets.items():
            tensor = self.data.train[name]
            if tensor.ndim != 2 or tensor.size(0) < count or tensor.size(1) != protocol.text_length + 1:
                raise ValueError(f"Expected at least {count} valid training windows for {name}")
        if set(self.data.evaluation) != set(EVAL_SETS):
            raise ValueError("All eight evaluation sets are required")
        for name, tensor in self.data.evaluation.items():
            if tensor.ndim != 2 or not tensor.size(0) or tensor.size(1) != protocol.text_length + 1:
                raise ValueError(f"Invalid evaluation windows for {name}")

    def day(self, number: int, split: torch.Generator) -> Day:
        if not 1 <= number <= len(self.days):
            raise IndexError(f"Day {number} lies outside the stream")
        windows = torch.cat([self.data.train[name][rows] for name, rows in self.slices[number - 1]])
        order = torch.randperm(self.protocol.windows, generator=split)
        shuffled = windows[order]
        cut = self.protocol.holdout
        spec = self.days[number - 1]
        sources = torch.cat([torch.full((n,), DOMAINS.index(name), dtype=torch.int32) for name, n in spec.quotas])
        source_rows = torch.cat([torch.arange(rows.start, rows.stop) for _, rows in self.slices[number - 1]])
        return Day(spec, shuffled[cut:], shuffled[:cut], sources[order[cut:]], source_rows[order[cut:]])


def _take_windows(documents: Iterator[list[int]], width: int, count: int) -> Tensor:
    rows = list(islice(token_windows(documents, width), count))
    return torch.tensor(rows, dtype=torch.int32).reshape(-1, width)


def build_bundle(
    config: dict, model: str, revision: str, protocol: Protocol, *, colab: bool = False,
    after: DataBundle | None = None,
) -> DataBundle:
    """Pack pinned documents, optionally starting after the verified original corpus."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    width = protocol.text_length + 1
    candidates: dict[str, Tensor] = {}
    evaluation: dict[str, Tensor] = {}
    quotas = window_needs(core_stream(protocol.windows))
    sources = config["sources"]
    general = None
    overlap_counts = {}
    skipped = {}
    seen: set[bytes] = set()
    if after is not None:
        if not colab or after.provenance["sources"] != sources:
            raise ValueError("Development requires the original Colab source revisions")
        seen.update(row.tobytes() for rows in (*after.train.values(), *after.evaluation.values())
                    for row in rows.numpy())
    for name in (*EVAL_SETS, "general"):
        if after is not None:
            print(f"Preparing development passages from {name}", flush=True)
            if name == "general":
                general = after.general  # Fixed classifier background, never presented to the learner.
                continue
        source = sources[name]
        if not re.fullmatch(r"[0-9a-f]{40}", source.get("revision", "")):
            raise ValueError(f"A pinned dataset revision is required for {name}")
        dataset = load_dataset(
            source["dataset"],
            source.get("config"),
            split=source["split"],
            revision=source["revision"],
            streaming=True,
        )
        with closing(iter(dataset)) as source_rows:
            docs = (row[source.get("field", "text")] for row in source_rows)
            wiki = name in ("web", "general")
            if wiki:
                docs = ("".join(chunk) for chunk in _line_chunks(docs, 500))
            ids = (tokenizer.encode(doc, add_special_tokens=False, truncation=False, verbose=False) for doc in docs)
            if not wiki:
                if tokenizer.eos_token_id is None:
                    raise ValueError("A tokenizer EOS id is required")
                ids = (tokens + [tokenizer.eos_token_id] for tokens in ids)
            if name == "general":
                general = _take_windows(ids, width, 1024)
                if general.size(0) != 1024:
                    raise ValueError("Too few WikiText training windows for the classifier")
                continue
            if after is not None:
                prior = _take_windows(ids, width, 128)
                if not torch.equal(prior, after.evaluation[name]):
                    raise ValueError(f"{name} did not reproduce the archived evaluation passages")
                if name in quotas:
                    prior_candidates = _training_candidates(ids, width, quotas[name], prior, name, colab)
                    prior_rows = {row.tobytes() for row in prior_candidates.numpy()}
                    if any(row.tobytes() not in prior_rows for row in after.train[name].numpy()):
                        raise ValueError(f"{name} did not reproduce the archived training source")
                    skipped[name] = len(prior_candidates)
                # Finishing each token_windows iterator discards the final document's tail.
                fresh = []
                for row in token_windows(ids, width):
                    key = torch.tensor(row, dtype=torch.int32).numpy().tobytes()
                    if key not in seen:
                        seen.add(key)
                        fresh.append(row)
                    if len(fresh) == 128:
                        break
                evaluation[name] = torch.tensor(fresh, dtype=torch.int32)
            else:
                evaluation[name] = _take_windows(ids, width, 128)
            if evaluation[name].size(0) != 128:
                raise ValueError(f"Too few evaluation windows for {name}")
            if name in quotas:
                candidates[name] = _training_candidates(ids, width, quotas[name], evaluation[name], name, colab)

    held = torch.cat(tuple(evaluation.values()))
    train = {}
    for name, need in quotas.items():
        reference = evaluation[name] if colab and after is None else held
        strided = deduplicate(candidates[name], reference)
        filtered = strided if colab else deduplicate(strided, reference, stride=1)
        if after is not None:
            unique = []
            for index, row in enumerate(filtered.numpy()):
                key = row.tobytes()
                if key not in seen:
                    unique.append(index)
                    seen.add(key)
            filtered = filtered[unique]
        if len(filtered) < need:
            raise ValueError(f"Too few deduplicated training windows for {name}")
        order = torch.randperm(len(filtered), generator=torch.Generator().manual_seed(23))
        train[name] = filtered[order[:need]]
        overlap_counts[name] = {"stride_8": len(candidates[name]) - len(strided), "additional": len(strided) - len(filtered)}
    assert general is not None
    return DataBundle(
        train, evaluation, general,
        {"model": model, "revision": revision, "sources": sources, "colab": colab, "overlap_filter": overlap_counts,
         **({"development_after_original": skipped, "shared_classifier_background": True} if after is not None else {})},
    )


def _training_candidates(
    ids: Iterator[list[int]], width: int, need: int, held: Tensor, name: str, colab: bool,
) -> Tensor:
    ask = need + need // 4 + 256
    rows = token_windows(ids, width)
    fetched: list[list[int]] = []
    for _ in range(6):
        fetched.extend(islice(rows, ask - len(fetched)))
        if len(fetched) < ask:
            raise ValueError(f"Source for {name} ran out while collecting {ask} candidates")
        choices = torch.tensor(fetched, dtype=torch.int32)
        if len(deduplicate(choices, held, stride=8 if colab else 1)) >= need:
            return choices
        ask = int(ask * 1.5)
    raise ValueError(f"Could not fill the required deduplicated windows for {name}")


def load_colab_cache(path: Path, model: str, revision: str) -> DataBundle:
    cache = torch.load(path, map_location="cpu", weights_only=True)
    expected_base = model.rsplit("/", 1)[-1]
    samples = cache.get("samples") if cache.get("samples_of") == expected_base else None
    provenance = {
        "model": model,
        "revision": revision,
        "colab": True,
        "cache": path.name,
        "cache_sha256": sha256(path.read_bytes()).hexdigest(),
        "sources": cache.get("sources", {}),
    }
    return DataBundle(
        {name: cache["train"][name] for name in DOMAINS},
        {name: cache["val"][name] for name in EVAL_SETS},
        cache["general"],
        provenance,
        samples,
    )


def _line_chunks(lines: Iterable[str], size: int) -> Iterator[list[str]]:
    source = iter(lines)
    while chunk := list(islice(source, size)):
        yield chunk


def fixture_stream(protocol: Protocol, vocab: int) -> Stream:
    """Deterministic synthetic windows for Phase 0 tests."""
    names = ("code", "german", "code", "dutch", "pubmed", "french", "code", "german")
    days = tuple(DaySpec(name, "synthetic", ((name, protocol.windows),)) for name in names)
    rng = generator(0, 0, "fixture")

    def windows(count: int) -> Tensor:
        return torch.randint(0, vocab-1, (count, protocol.text_length + 1), generator=rng, dtype=torch.int32)

    train = {name: windows(size) for name, size in window_needs(days).items()}
    evaluation = {name: windows(4) for name in EVAL_SETS}
    return Stream(protocol, DataBundle(train, evaluation, windows(8), {"fixture": True}), days)

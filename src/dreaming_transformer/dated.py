"""A versioned UTC-day stream with document-isolated training and evaluation banks."""

from collections import Counter
import datetime
import gzip
from hashlib import sha256
import json

from safetensors.torch import load_file
import torch

from .data import DataBundle, Day, DaySpec, tensor_sha256
from .facts import FactBank


class DatedStream:
    def __init__(self, root, protocol, original, family):
        manifest_path = root / "stream.json"
        manifest = json.loads(manifest_path.read_text())
        self.calendar = manifest["dates"]
        days = [datetime.date.fromisoformat(d) for d in self.calendar]
        if any((b - a).days != 1 for a, b in zip(days, days[1:])):
            raise ValueError("The dated stream must be chronological and contiguous")
        if (manifest["model"], manifest["revision"]) != (family.identifier, family.revision):
            raise ValueError("The dated stream has a different tokenizer")
        for name, digest in manifest["files"].items():
            if sha256((root / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Changed dated corpus file: {name}")
        self.protocol = protocol
        self.source_names = tuple(manifest["sources"])
        self.tensors = load_file(str(root / "windows.safetensors"))
        starting = Counter()
        self.offsets = {}
        self.days = []
        self.daily_holdouts = []
        for date in self.calendar:
            counts = manifest["volume"][date]
            for split, want in (("train", protocol.training_windows), ("holdout", protocol.holdout)):
                if sum(v[split] for v in counts.values()) != want:
                    raise ValueError(f"Incorrect {date}/{split} volume")
                for s in self.source_names:
                    t = self.tensors.get(f"{split}/{date}/{s}")
                    n = counts[s][split]
                    if (t is None and n) or (
                        t is not None and tuple(t.shape) != (n, protocol.text_length + 1)
                    ):
                        raise ValueError(f"Incorrect windows in {date}/{split}/{s}")
            self.offsets[date] = starting.copy()
            self.daily_holdouts.append(
                {
                    s: self.tensors[f"holdout/{date}/{s}"]
                    for s in self.source_names
                    if f"holdout/{date}/{s}" in self.tensors
                }
            )
            starting.update({s: counts[s]["train"] for s in self.source_names})
            self.days.append(
                DaySpec(
                    date,
                    "dated",
                    tuple(
                        (s, v["train"] + v["holdout"]) for s, v in counts.items() if v["train"] + v["holdout"]
                    ),
                )
            )
        by_id = {}
        doc_roles = {}
        with gzip.open(root / "windows.jsonl.gz", "rt") as f:
            for w in map(json.loads, f):
                key = w["id"]
                if key in by_id or tensor_sha256(self.tensors[w["key"]][w["row"]]) != key:
                    raise ValueError("Repeated or misidentified dated window")
                by_id[key] = (w["date"], w["role"])
                for span in w["spans"]:
                    if (
                        span["date"] != w["date"]
                        or doc_roles.setdefault((w["source"], span["family"]), w["role"]) != w["role"]
                    ):
                        raise ValueError("A source family or passage crosses exposure groups")
        self.facts = FactBank(root, self.calendar, by_id, family.tokenizer, family.config.max_position_embeddings)
        monthly = {k: v for k, v in self.tensors.items() if k.startswith("month/")}
        evaluation = {
            **monthly,
            **{
                s: torch.cat([v for k, v in monthly.items() if k.endswith("/" + s)])
                for s in self.source_names
            },
            **{k: original.evaluation[k] for k in ("web", "c4", "pile")},
        }
        # The unigram classifier only labels generated text for diagnostics. Its fixed
        # domain references are held-out monthly samples and never enter the optimizer.
        ref = {s: evaluation[s] for s in self.source_names}
        self.data = DataBundle(
            ref,
            evaluation,
            original.general,
            {
                "stream_sha256": sha256(manifest_path.read_bytes()).hexdigest(),
                "facts_sha256": self.facts.sha256,
                "core": original.provenance,
            },
            original.base_samples,
        )

    def day(self, number, split):
        if not 1 <= number <= len(self.days):
            raise IndexError(number)
        date = self.calendar[number - 1]
        train, held, sources, rows = [], [], [], []
        for i, s in enumerate(self.source_names):
            t = self.tensors.get(f"train/{date}/{s}")
            if t is not None:
                train.append(t)
                sources.append(torch.full((len(t),), i, dtype=torch.int32))
                start = self.offsets[date][s]
                rows.append(torch.arange(start, start + len(t)))
            h = self.tensors.get(f"holdout/{date}/{s}")
            if h is not None:
                held.append(h)
        order = torch.randperm(self.protocol.training_windows, generator=split)
        return Day(
            self.days[number - 1],
            torch.cat(train)[order],
            torch.cat(held),
            torch.cat(sources)[order],
            torch.cat(rows)[order],
        )

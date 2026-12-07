"""Shared model, admission checks, and evaluation for the archived Run 31 baselines."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import torch

from dreaming_transformer.data import DOMAINS, DataBundle, Day, Stream, core_stream
from dreaming_transformer.evaluation import cross_entropy
from dreaming_transformer.models import CausalModel, ModelFamily, load_learner
from dreaming_transformer.parallel import Parallel
from dreaming_transformer.randomness import day_split_generator
from dreaming_transformer.schedule import Protocol


@dataclass(frozen=True)
class ArchivedStudy:
    stream: Stream
    original: dict
    family: ModelFamily
    parallel: Parallel

    @classmethod
    def load(cls) -> "ArchivedStudy":
        """Read the frozen inputs and check every tensor against the original dreaming manifest."""
        directory = Path("/data")
        original = json.loads(Path("/dream/manifest.json").read_text())
        bundle = DataBundle.load(directory)
        hashes = {k: v["sha256"] for k, v in json.loads((directory / "manifest.json").read_text())["tensors"].items()}
        if hashes != original["data_hashes"] or original["options"]["seed"] != 0:
            raise ValueError("Data bundle or seed differs from the historical dreamer")
        protocol = Protocol(**original["protocol"])
        stream = Stream(protocol, bundle, core_stream(protocol.windows))
        torch.manual_seed(0)
        torch.set_float32_matmul_precision("high")
        return cls(stream, original, ModelFamily.create(original["model"], original["revision"]),
                   Parallel(torch.device("cuda", 0)))

    def model(self) -> CausalModel:
        return load_learner(self.family, self.parallel, bfloat16=True, initialization_seed=0)

    def day(self, number: int) -> Day:
        """Verify the exact order of the day's admitted source-row pairs before using them."""
        day = self.stream.day(number, day_split_generator(0, number, colab=True))
        trace = json.loads((Path("/order") / f"night-{number:04d}.json").read_text())
        ids = [[DOMAINS[s], i] for s, i in zip(day.train_sources.tolist(), day.source_rows.tolist(), strict=True)]
        if trace["night"] != number or ids != trace["current_windows"]:
            raise ValueError(f"Run 31 admissions differ on day {number}")
        return day

    def eval(self, model: CausalModel) -> dict:
        """Read out the same held-out next-token losses as the archived dreaming worker."""
        return {name: {"ce": cross_entropy(model, rows, self.stream.protocol.batch_size)}
                for name, rows in self.stream.data.evaluation.items()}

    def audit_text(self) -> dict:
        """Count distinct complete training passages and exact overlaps with each held-out set."""
        def hashes(rows):
            return {sha256(row.numpy().tobytes()).digest() for row in rows}
        counts = self.stream.protocol.training_windows * len(self.stream.days)
        seen = set.union(*(hashes(self.day(n).train) for n in range(1, len(self.stream.days) + 1)))
        return {"admitted_rows": counts, "unique_full_token_sequences": len(seen),
                "exact_train_eval_overlap_by_set": {s: len(seen & hashes(rows))
                                                    for s, rows in self.stream.data.evaluation.items()}}


if __name__ == "__main__":
    print(json.dumps(ArchivedStudy.load().audit_text(), indent=2))

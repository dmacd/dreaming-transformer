"""Frozen campaign rules. Chunk numbers exposed to the learner count from one."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean
import string
import os

DATA_REV = "0bbc4b3877eae5f9335f07c5e485aabf1d9136e9"
CODE_REV = "c1a76e66b5b2276973ee8ee3de7063721e22a88f"
DATA_SHA = "9e5c700464d0a1c7aff7b1a6a3e745a73f3e82de91b29116a7e7f9248decf31a"
MODELS = {"gpt2": ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e"),
          "qwen": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775")}
CUTOFFS = (4, 8, 16, 24, 32)
ANSWER_CAP = 16
CONTEXT = 1024
WARM_STEPS = 256
WARM_SEED = 1729
START = int(os.environ.get("DT_ECON_START_EPOCH", "1796252697"))
CAMPAIGN = os.environ.get("DT_ECON_CAMPAIGN", "oaks-babi-001")


def digest(raw: bytes) -> str:
    return sha256(raw).hexdigest()


def stable_id(value: str) -> int:
    return int.from_bytes(sha256(value.encode()).digest()[:8], "big")


def save_json(path: Path, value) -> None:
    """Publish a complete JSON document atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(path.suffix + ".partial")
    staged.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    staged.replace(path)


def read_json(path: Path):
    return json.loads(path.read_bytes())


def normalize(value: str) -> str:
    """Apply the pinned OAKS-B scorer's lowercasing, ASCII punctuation, articles and whitespace rules."""
    unpunctuated = str(value).lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", unpunctuated).split())


def extract(text: str) -> str:
    # OAKS extracts after the last explicit Answer marker. Internal text remains part of the answer.
    parts = re.split(r"(?:[\"'*#]*|###\s+)answer[\"'*#]*\s*:", text, flags=re.IGNORECASE)
    return normalize(parts[-1].strip())


@dataclass(frozen=True)
class Arrival:
    world: str
    cutoff: int
    text: str

    @property
    def header(self) -> str:
        return f"World {self.world}, source chunk {self.cutoff}\n"


@dataclass(frozen=True)
class Query:
    world: str
    cutoff: int
    text: str

    def prompt(self, evidence: str = "") -> str:
        """Use the same cutoff syntax for historical and current questions."""
        return ("Use the source record through the requested chunk. Facts persist until changed. "
                "Answer briefly. If the evidence is unavailable, answer Unknown.\n"
                + (evidence.rstrip() + "\n" if evidence else "")
                + f"According to world {self.world} through source chunk {self.cutoff}, {self.text}\nAnswer:")


@dataclass(frozen=True)
class Question:
    key: str
    text: str
    kind: str
    answers: tuple[tuple[str, ...], ...]

    def accepted(self, cutoff: int) -> frozenset[str]:
        if not 1 <= cutoff <= len(self.answers):
            raise ValueError(f"Invalid cutoff {cutoff}")
        return frozenset(map(normalize, self.answers[cutoff - 1]))

    def known(self, cutoff: int) -> bool:
        return self.accepted(cutoff).isdisjoint({"unknown", "na", "n/a"})

    def changed(self, before: int, cutoff: int) -> bool:
        """Include intermediate transitions even when the answer changes back."""
        previous = self.accepted(before) if before else None
        for step in range(before + 1, cutoff + 1):
            current = self.accepted(step)
            if previous is None:
                if self.known(step):
                    return True
            elif current != previous:
                return True
            previous = current
        return False

    def target(self, cutoff: int) -> str:
        return str(self.answers[cutoff - 1][0]) if self.known(cutoff) else "Unknown"


@dataclass(frozen=True)
class AuditWorld:
    """Only the evaluator holds this object. Methods receive Arrival and Query values."""
    key: str
    arrivals: tuple[Arrival, ...]
    questions: tuple[Question, ...]
    facts: tuple[tuple[str, ...], ...]

    def evidence(self, stage: int) -> str:
        """Give every annotated source event up to stage to the diagnostic reader."""
        return "\n".join(self.arrivals[i].header + " ".join(self.facts[i])
                         for i in range(stage) if self.facts[i])


def load_worlds(path: Path) -> tuple[dict[str, AuditWorld], dict]:
    """Verify the pinned raw record and hash-split worlds before constructing panels."""
    raw = path.read_bytes()
    if digest(raw) != DATA_SHA:
        raise ValueError("OAKS-BABI input checksum mismatch")
    records = json.loads(raw)
    ids = [record["meta"]["bid"] for record in records]
    order = sorted(ids, key=lambda key: sha256(("dt-economics-v1/" + key).encode()).digest())
    if len(set(ids)) != len(ids) or len(ids) < 5:
        raise ValueError("Need disjoint preparation, tuning and two confirmation worlds")
    splits = {"confirmation": order[:2], "tuning": order[2:4], "preparation": order[4:]}
    worlds = {}
    for record in records:
        meta, data = record["meta"], record["data"]
        key = meta["bid"]
        indices = [str(i) for i in range(meta["num_chunks"])]
        if set(indices) != set(data["chunks"]) or len(data["qas"]) != meta["num_qas"]:
            raise ValueError(f"{key} counts or chunk keys differ from metadata")
        arrivals = tuple(Arrival(key, i + 1, data["chunks"][idx]) for i, idx in enumerate(indices))
        questions = tuple(Question(row["question_id"], text, row["question_type"],
                                   tuple(tuple(str(a) for a in row["chunk_to_answer"][idx]) for idx in indices))
                          for text, row in data["qas"].items())
        worlds[key] = AuditWorld(key, arrivals, questions, tuple(tuple(data["facts"].get(i, ())) for i in indices))
    manifest = {"raw_sha256": DATA_SHA, "code_revision": CODE_REV, "data_revision": DATA_REV, "splits": splits,
                "worlds": {key: {"chunks": len(w.arrivals), "questions": len(w.questions),
                                 "record_sha256": digest(json.dumps(next(r for r in records if r["meta"]["bid"] == key),
                                                                    sort_keys=True).encode())}
                           for key, w in worlds.items()}}
    return worlds, manifest


def cohort(world: AuditWorld, cutoff: int, before: int, changed: bool = False) -> tuple[Question, ...]:
    return tuple(q for q in world.questions if q.known(cutoff) and (not changed or q.changed(before, cutoff)))


def qualification(reference: float, control: float) -> str:
    if control >= .80 and reference - control < .10 - 1e-12:
        return "retention-only"
    return "qualified" if reference >= .30 and reference - control >= .10 - 1e-12 else "unqualified"


def phase_scores(labels, hits) -> dict[str, float]:
    """Partition a question's stream into correct, first-acquisition, distraction and missed intervals."""
    if not hits or len(hits) != len(labels):
        raise ValueError("A complete nonempty prediction series is required")
    counts = dict(accuracy=sum(hits), acquisition_latency=0, distraction=0, phase_miss=0)
    start = 0
    for stop in range(1, len(hits) + 1):
        if stop < len(hits) and labels[stop] == labels[start]:
            continue
        phase = list(hits[start:stop])
        if any(phase):
            first = phase.index(True)
            counts["acquisition_latency"] += first
            counts["distraction"] += phase[first:].count(False)
        else:
            counts["phase_miss"] += len(phase)
        start = stop
    return {key: count / len(hits) for key, count in counts.items()}


def operational(world: AuditWorld, stage: int, seed: int) -> tuple[tuple[str, Question, int], ...]:
    """Prescribe a prediction-independent, shared 16 current and 16 dated query load."""
    cutoffs = [c for c in CUTOFFS if c <= stage] or [stage]
    result = []
    for role in ("current", "historical"):
        ordered = sorted(world.questions, key=lambda q: stable_id(f"{seed}/{world.key}/{stage}/{role}/{q.key}"))
        for i in range(16):
            cutoff = stage if role == "current" else cutoffs[(16 * (stage - 1) + i) % len(cutoffs)]
            result.append((role, ordered[i % len(ordered)], cutoff))
    return tuple(result)

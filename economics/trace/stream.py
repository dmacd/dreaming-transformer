"""Chronology and evaluator-owned panels for the recurring TRACE-500 experiment."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import unicodedata
from zipfile import ZipFile

from economics.protocol import stable_id

ARCHIVE_SHA = "11152d50f8a093b1fc9c6c924ec207915d173b9e2d715396ec8f8a837e2668a8"
SOURCES = ("C-STANCE", "FOMC", "MeetingBank", "Py150", "ScienceQA", "NumGLUE-cm", "NumGLUE-ds", "20Minuten")
ARRIVALS = 50
SIZE = 20
VISITS = (1, 3, 6, 7)
FULL = (0, 8, 24, 48, 50)
DEV_SEED = 17
CONFIRM = (101, 202)
ZIP = Path("/inputs/trace-001/TRACE-Benchmark.zip")


def prompt_id(text):
    canonical = unicodedata.normalize("NFC", text.replace("\r\n", "\n")).strip()
    return sha256(canonical.encode()).hexdigest()


@dataclass(frozen=True)
class Group:
    id: str
    prompt: str
    answers: tuple


@dataclass(frozen=True)
class Visit:
    stage: int
    source: str
    visit: int
    rows: tuple


def collect(rows, blocked):
    groups = {}
    for row in rows:
        key = prompt_id(row["prompt"])
        if key not in blocked:
            p, answers = groups.setdefault(key, (row["prompt"], []))
            if row["answer"] not in answers:
                answers.append(row["answer"])
    return tuple(Group(k, p, tuple(a)) for k, (p, a) in sorted(groups.items()))


class Stream:
    def __init__(self, archive=ZIP, split="eval"):
        if split not in {"eval", "test"}:
            raise ValueError(split)
        if sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA:
            raise ValueError("TRACE archive digest differs from the registered release")
        self.train, self.panels, self.service = {}, {}, {}
        with ZipFile(archive) as z:
            def read(source, part):
                return json.loads(z.read(f"TRACE-Benchmark/LLM-CL-Benchmark_500/{source}/{part}.json"))
            self.train = {s: read(s, "train") for s in SOURCES}
            train_ids = {prompt_id(x["prompt"]) for rows in self.train.values() for x in rows}
            # Only prompt hashes are used to exclude test items from development.
            test_ids = {prompt_id(r["prompt"]) for s in SOURCES for r in read(s, "test")}
            for s in SOURCES:
                self.service[s] = collect(read(s, "eval"), train_ids | test_ids)
                self.panels[s] = self.service[s] if split == "eval" else collect(read(s, "test"), train_ids)
        self.small = {s: tuple(sorted(g, key=lambda q: stable_id(f"fixed/{s}/{q.id}"))[:32])
                      for s, g in self.panels.items()}

    def schedule(self, seed):
        rng = Random(stable_id(f"source-order/{seed}"))
        queues = {}
        for s in SOURCES:
            order = list(range(len(self.train[s])))
            Random(stable_id(f"rows/{seed}/{s}")).shuffle(order)
            queues[s] = order
        visits, out = Counter(), []
        while len(out) < ARRIVALS:
            order = list(SOURCES)
            rng.shuffle(order)
            while out and order[0] == out[-1].source:
                rng.shuffle(order)
            for s in order:
                offset = visits[s] * SIZE
                visits[s] += 1
                out.append(Visit(len(out)+1, s, visits[s], tuple(queues[s][offset:offset+SIZE])))
                if len(out) == ARRIVALS:
                    break
        return tuple(out)

    def deployed(self, schedule, stage, seed):
        rng = Random(stable_id(f"service/{seed}/{stage}"))
        active = schedule[stage-1].source
        prior = sorted({v.source for v in schedule[:stage-1]} - {active})
        chosen = [(active, q) for q in rng.sample(self.service[active], 16 if prior else 32)]
        if prior:
            rng.shuffle(prior)
            counts = Counter(prior[i % len(prior)] for i in range(16))
            for source, n in counts.items():
                chosen.extend((source, q) for q in rng.sample(self.service[source], n))
        return chosen

    def audits(self, schedule, stage):
        visit = schedule[stage-1] if stage else None
        needed = {v.source for v in schedule[:min(len(schedule), stage+1)]}
        if stage in FULL:
            needed = set(SOURCES)
        return {s: self.panels[s] if stage in FULL or (visit and visit.source == s and visit.visit in VISITS)
                else self.small[s] for s in SOURCES if s in needed}


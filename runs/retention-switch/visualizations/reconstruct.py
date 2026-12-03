"""Reconstruct example indices along the recorded optimizer trace without loading a model."""

from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
ROOT = RUN.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dreaming_transformer.randomness import generator
from dreaming_transformer.schedule import ARMS, Protocol, events

cfg = Protocol()
METHODS = ("plain", "dream", "replay", "replay_interleaved")
KINDS = {"text": "t", "dream": "d", "replay": "r"}
SOURCES = ("fresh_dutch_wikipedia", "fresh_german_wikipedia", "model_generated", "stored_dutch_day_1", "stored_german_day_2")


def read(path):
    return json.loads(path.read_text())


def digest(rows):
    return sha256(np.ascontiguousarray(rows, dtype="<i4").tobytes()).hexdigest()


def training_windows():
    archive = (RUN / "data/windows.safetensors").read_bytes()
    header_len, = struct.unpack_from("<Q", archive)
    header = json.loads(archive[8:8 + header_len])
    entries = read(RUN / "data/manifest.json")["tensors"]
    arrays = []
    for name in ("train/dutch", "train/german"):
        meta = header[name]
        assert meta["dtype"] == "I32"
        start, end = meta["data_offsets"]
        values = np.frombuffer(archive, dtype="<i4", count=(end - start) // 4, offset=8 + header_len + start)
        values = values.reshape(meta["shape"])
        assert list(values.shape) == entries[name]["shape"] and digest(values) == entries[name]["sha256"]
        arrays.append(values)
    return np.concatenate(arrays)


def rows(path, night):
    with path.open() as f:
        return [r for r in csv.DictReader(f) if int(r["night"]) == night]


def draws(pool, count, rng):
    return [pool[torch.randperm(len(pool), generator=rng)[:cfg.batch_size].numpy()].tolist() for _ in range(count)]


def fresh_batches(seed, night, available):
    rng = generator(seed, night, "text")
    plan = events(cfg, ARMS["finetune_nodream"], lambda n: torch.randperm(n, generator=rng).tolist(), range)
    batches = [available[list(e.windows)].tolist() for e in plan if e.kind == "text"]
    assert len(batches) == 3 * cfg.arrivals
    for start in range(0, len(batches), cfg.arrivals):
        one_pass = np.ravel(batches[start:start + cfg.arrivals])
        assert np.array_equal(np.sort(one_pass), np.sort(available))
    return batches


def label(kind, night, index):
    if kind == "d":
        return f"dream-{night}-{index + 1}"
    return f"NL-{index + 1}" if index < cfg.windows else f"DE-{index - cfg.windows + 1}"


def build():
    windows = training_windows()
    result = {}
    ledger = []
    for seed in (0, 1):
        folder = RUN / f"seed-{seed}"
        runs = {m: read(folder / m / "result.json") for m in METHODS}
        manifest = read(folder / "acquire/manifest.json")
        assert manifest["protocol"]["batch_size"] == cfg.batch_size
        assert manifest["data_hashes"]["train/dutch"] == digest(windows[:cfg.windows])
        history = []
        result[seed] = {}
        for night in (1, 2, 3):
            offset = (night - 1) * cfg.windows
            perm = torch.randperm(cfg.windows, generator=generator(seed, night, "split")).numpy()
            held = perm[:cfg.holdout] + offset
            available = perm[cfg.holdout:] + offset
            assert not np.intersect1d(available, held).size
            batch = {"t": fresh_batches(seed, night, available)}
            ordering = {}
            methods = ("shared",) if night == 1 else METHODS
            if night > 1:
                archive_ids = np.concatenate(history)
                blocked = runs["replay"]["german_days"][night - 2]
                assert digest(windows[archive_ids]) == blocked["archive_sha256"]
                batch["r"] = draws(archive_ids, blocked["steps"]["replay"], generator(seed, night, "historical-replay"))
                batch["d"] = draws(np.arange(cfg.dreams), runs["dream"]["german_days"][night - 2]["steps"]["dream"],
                                   generator(seed, night, "dream-practice"))
            for method in methods:
                if method == "shared":
                    trace = rows(folder / "acquire/steps-from-0001.csv", night)
                    assert len(trace) == 114 and set(r["step"] for r in trace) == {"text"}
                else:
                    stored = runs[method]["german_days"][night - 2]
                    trace = rows(folder / method / "steps.csv", night)
                    assert Counter(r["step"] for r in trace) == stored["steps"]
                    assert digest(windows[np.ravel(batch["t"])]) == stored["fresh_text_sha256"]
                    if method.startswith("replay"):
                        dutch = int(np.count_nonzero(np.ravel(batch["r"]) < cfg.windows))
                        assert stored["replayed_windows"] == {"dutch": dutch, "german": 16 * len(batch["r"]) - dutch}
                        assert stored["archive_sha256"] == digest(windows[archive_ids])
                sequence = "".join(KINDS[r["step"]] for r in trace)
                ordering[method] = sequence
                counters = Counter()
                for update, k in enumerate(sequence, 1):
                    ids = batch[k][counters[k]]
                    counters[k] += 1
                    assert len(set(ids)) == cfg.batch_size
                    counts = [0] * len(SOURCES)
                    if k == "t":
                        counts[0 if night == 1 else 1] = len(ids)
                    elif k == "d":
                        counts[2] = len(ids)
                    else:
                        counts[3] = sum(i < cfg.windows for i in ids)
                        counts[4] = cfg.batch_size - counts[3]
                    ledger.append((seed,night,method,update,trace[update-1]["step"],*counts,
                                   " ".join(label(k, night, i) for i in ids)))
            result[seed][night] = {"order": ordering, "batches": batch}
            history.append(available)
    assert len(ledger) == 5552 and all(sum(r[5:10]) == 16 for r in ledger)
    with (ROOT / "docs/retention-batch-schedule.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("seed", "day", "condition", "optimizer_update_in_day", "update_type",
                         *SOURCES, "ordered_window_ids"))
        writer.writerows(ledger)
    (HERE / "schedule-data.json").write_text(json.dumps(result, separators=(",", ":")))
    for seed, days in result.items():
        for night in (2, 3):
            data = days[night]["batches"]
            old = np.ravel(data["r"])
            print(seed, night, "distinct dreams", len(np.unique(data["d"])),
                  "distinct old NL / DE", len(np.unique(old[old < cfg.windows])), len(np.unique(old[old >= cfg.windows])))


if __name__ == "__main__":
    build()

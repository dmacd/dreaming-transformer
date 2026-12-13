"""Closed-book correct-answer likelihood, measured without changing the learner."""

from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch

from .checkpoints import write_json


def answer_tokens(tokenizer, question, options):
    prompt = f"Question: {question.strip()}\nAnswer:"
    context = tokenizer.encode(prompt, add_special_tokens=False)
    pairs = []
    for answer in options:
        joined = tokenizer.encode(prompt + " " + answer.strip(), add_special_tokens=False)
        if joined[: len(context)] != context or not len(context) < len(joined) <= 1024:
            raise ValueError("Invalid complete answer continuation")
        pairs.append((joined, len(context)))
    return pairs


@torch.inference_mode()
def score_choices(model, examples, *, batch_size=128):
    """Sum conditional token log likelihoods only on complete answer continuations."""
    device = model.parallel.device
    pairs = [(i, j, ids, cut) for i, options in enumerate(examples) for j, (ids, cut) in enumerate(options)]
    pairs.sort(key=lambda x: len(x[2]))
    result = torch.empty((len(examples), 4), dtype=torch.float64)
    network = model.network
    for k in range(0, len(pairs), batch_size):
        batch = pairs[k : k + batch_size]
        width = len(batch[-1][2]) - 1
        tokens = torch.zeros((len(batch), width), dtype=torch.long)
        row_ids, positions, targets, ends = [], [], [], []
        for n, (_, _, ids, cut) in enumerate(batch):
            tokens[n, : len(ids) - 1] = torch.tensor(ids[:-1])
            positions.extend(range(cut - 1, len(ids) - 1))
            targets.extend(ids[cut:])
            row_ids.extend([n] * (len(ids) - cut))
            ends.append(len(targets))
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=model.bfloat16):
            hidden = network.transformer(tokens.to(device), use_cache=False).last_hidden_state
            selected = hidden[torch.tensor(row_ids, device=device), torch.tensor(positions, device=device)]
            logits = network.lm_head(selected)
        nll = torch.nn.functional.cross_entropy(
            logits.float(), torch.tensor(targets, device=device), reduction="none"
        )
        values = (-nll).double().cpu()
        start = 0
        for (i, j, _, _), end in zip(batch, ends, strict=True):
            result[i, j] = values[start:end].sum()
            start = end
    return result


class FactBank:
    def __init__(self, root, calendar, windows, tokenizer):
        receipt = json.loads((root / "probes.json").read_text())
        bank = root / "probes.jsonl.gz"
        if (
            sha256(bank.read_bytes()).hexdigest() != receipt["sha256"]
            or sha256((root / "stream.json").read_bytes()).hexdigest() != receipt["stream_sha256"]
        ):
            raise ValueError("The fact bank does not belong to this stream")
        self.sha256 = receipt["sha256"]
        self.by_night = defaultdict(list)
        self.questions = []
        self.encoded = []
        self.period = json.loads((root / "stream.json").read_text())["period"]
        seen = set()
        with gzip.open(bank, "rt") as f:
            for q in map(json.loads, f):
                if q["id"] in seen or windows.get(q["window"]) != (q["date"], q["split"]):
                    raise ValueError("Fact references the wrong exposure group or has a repeated ID")
                seen.add(q["id"])
                self.by_night[calendar.index(q["date"]) + 1].append(len(self.questions))
                self.questions.append(q)
                self.encoded.append(answer_tokens(tokenizer, q["question"], q["options"]))
        for night in range(1, len(calendar) + 1):
            splits = [self.questions[i]["split"] for i in self.by_night[night]]
            if len(splits) != 40 or splits.count("train") != 20 or splits.count("holdout") != 20:
                raise ValueError(f"Day {night} needs 20 trained and 20 held-out questions")

    def score(self, model, output: Path, phase, night):
        if phase == "pre":
            ids = self.by_night[night]
        elif phase == "night":
            ids = [i for day in range(1, night + 1) for i in self.by_night[day]]
        else:
            ids = list(range(len(self.questions)))
        folder = output / "facts"
        folder.mkdir(exist_ok=True)
        start = perf_counter()
        scores = score_choices(model, [self.encoded[i] for i in ids])
        prob = scores.log_softmax(-1)
        predictions = scores.argmax(-1).tolist()
        name = f"{phase}-{night:04d}"
        tmp = folder / (name + ".tmp")
        with tmp.open("wb") as file, gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as out:
            for j, i in enumerate(ids):
                q = self.questions[i]
                row = {
                    "id": q["id"],
                    "ll": scores[j].tolist(),
                    "gold_logp": prob[j, q["gold"]].item(),
                    "correct": int(predictions[j] == q["gold"]),
                }
                out.write((json.dumps(row, allow_nan=False) + "\n").encode())
        tmp.replace(folder / (name + ".jsonl.gz"))
        return {"questions": len(ids), "seconds": perf_counter() - start}

    def time_scorer(self, model, output):
        measurements = []
        for size in (40, 7200):
            # Time the exact scoring path on pilot inputs. Only this timing repeats prompts.
            examples = [self.encoded[i % len(self.encoded)] for i in range(size)]
            score_choices(model, examples[:32])
            model.parallel.synchronize()
            elapsed = []
            for _ in range(3):
                start = perf_counter()
                score_choices(model, examples)
                model.parallel.synchronize()
                elapsed.append(perf_counter() - start)
            measurements.append({"questions": size, "seconds": elapsed})
        write_json(output / "scorer-timing.json", measurements)

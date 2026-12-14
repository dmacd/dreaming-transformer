"""Score one exported causal language model against immutable harness requests."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import time

from lm_eval.api.instance import Instance
from lm_eval.filters.extraction import RegexFilter
from lm_eval.models.huggingface import HFLM
import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def mc_score(model, rows):
    reqs = [
        Instance("loglikelihood", {}, tuple(pair), i) for row in rows for i, pair in enumerate(row["pairs"])
    ]
    values = iter(model.loglikelihood(reqs, disable_tqdm=True))
    for row in rows:
        ll = np.array([next(values)[0] for _ in row["pairs"]], dtype=float)
        pred = int(np.argmax(ll / row["lengths"] if row["task"] in ("arc_challenge", "hellaswag") else ll))
        yield {
            "id": row["id"],
            "shots": row["shots"],
            "ll": ll.tolist(),
            "gold": row["gold"],
            "pred": pred,
            "correct": int(pred == row["gold"]),
        }


def normalize_gsm(text):
    for pattern in (",", r"\$", r"(?s).*#### ", r"\.$"):
        text = re.sub(pattern, "", text)
    return text.strip().lower()


@torch.inference_mode()
def greedy(network, tok, rows, batch_size):
    """Keep the entire question. Finish short prompts past a longer neighbor's context limit."""
    pending = []
    for row in rows:
        ids = tok.encode(row["prompt"], add_special_tokens=False)
        pending.append((row, ids, []))
    pad = tok.eos_token_id
    while pending:
        pending.sort(key=lambda x: len(x[1]) + len(x[2]), reverse=True)
        again = []
        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            width = max(len(prompt) + len(old) for _, prompt, old in batch)
            budget = min(network.config.max_position_embeddings - width,
                         min(r["max_new"] - len(old) for r, _, old in batch))
            if budget <= 0:
                raise ValueError("Empty generation budget for a scoreable item")
            inputs = torch.full((len(batch), width), pad, device=network.device, dtype=torch.long)
            mask = torch.zeros_like(inputs)
            for i, (_, prompt, old) in enumerate(batch):
                values = prompt + old
                inputs[i, -len(values) :] = torch.as_tensor(values, device=network.device)
                mask[i, -len(values) :] = 1
            out = network.generate(
                inputs,
                attention_mask=mask,
                max_new_tokens=budget,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad,
                tokenizer=tok,
                stop_strings=batch[0][0]["until"],
                disable_compile=True,
            )[:, width:].tolist()
            for (r, prompt, old), ids in zip(batch, out, strict=True):
                ended = pad in ids
                if ended:
                    ids = ids[: ids.index(pad)]
                generated = old + ids
                answer = tok.decode(generated, skip_special_tokens=False)
                edges = [i for s in r["until"] if (i := answer.find(s)) >= 0]
                if edges:
                    answer = answer[: min(edges)]
                if edges or ended or len(generated) >= r["max_new"]:
                    yield r, answer, len(generated)
                else:
                    again.append((r, prompt, generated))
        pending = again


def generated_scores(model, tok, rows, batch_size):
    extract = RegexFilter(regex_pattern=r"(-?[$0-9.,]{2,})|(-?[0-9]+)", group_select=-1)
    for row, answer, n in greedy(model, tok, rows, batch_size):
        result = {"id": row["id"], "shots": row["shots"], "response": answer, "generated_tokens": n}
        if row["task"] == "gsm8k":
            pred = extract.apply([[answer]], [{}])[0][0]
            gold = normalize_gsm(row["target"])
            result.update(pred=pred, gold=gold, correct=int(normalize_gsm(pred) == gold))
        yield result


@torch.inference_mode()
def check_reload(network, weights, reduced, tokenizer):
    """Re-score the original held-out passages from exported BF16 weights at their indexed night."""
    night = int(weights.name.split("-")[1])
    records = json.loads(Path("/reference/records.json").read_text())
    original = records[night]["eval"]
    result = {}
    with safe_open("/reference/windows.safetensors", framework="pt") as tensors:
        for key in tensors.keys():
            if not key.startswith("eval/"):
                continue
            name = key.split("/", 1)[1]
            if reduced and name not in ("web", "c4", "pile"):
                continue
            windows = tensors.get_tensor(key)
            total = 0.0
            for batch in windows.split(16):
                batch = batch.to(network.device, dtype=torch.long)
                inputs = batch[:, :-1]
                if tokenizer.num_special_tokens_to_add(pair=False):
                    if tokenizer.build_inputs_with_special_tokens([1, 2]) != [tokenizer.bos_token_id, 1, 2]:
                        raise ValueError("Unexpected prefix in the reference scoring protocol")
                    prefix = inputs.new_full((len(inputs), 1), tokenizer.bos_token_id)
                    inputs = torch.cat((prefix, inputs), dim=1)
                logits = network(inputs, use_cache=False).logits[:, -(batch.shape[1]-1):].float()
                loss = torch.nn.functional.cross_entropy(
                    logits.flatten(0, 1), batch[:, 1:].reshape(-1), reduction="sum"
                )
                total += loss.item()
                del logits
            fresh = total / (len(windows) * (windows.shape[1] - 1))
            result[name] = {
                "exported": fresh,
                "training_record": original[name]["ce"],
                "delta": fresh - original[name]["ce"],
            }
    return result


def weight_digests(weights):
    shards = weights / "model.safetensors.index.json"
    names = sorted(set(json.loads(shards.read_text())["weight_map"].values())) if shards.exists() else ["model.safetensors"]
    result = {}
    for name in names:
        if Path(name).name != name:
            raise ValueError(f"Invalid weight shard name in {weights}")
        digest = sha256()
        with (weights / name).open("rb") as f:
            for block in iter(lambda: f.read(8 << 20), b""):
                digest.update(block)
        result[name] = digest.hexdigest()
    return result


def evaluate(weights, bank, output, reduced, batch_size):
    output.mkdir(parents=True, exist_ok=True)
    paths = sorted(bank.glob("*.jsonl.gz"))
    if len(paths) != 66:
        raise ValueError(f"Expected 57 MMLU subjects plus 9 other tasks; found {len(paths)}")
    tok = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    network, loading = AutoModelForCausalLM.from_pretrained(
        weights,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda"},
        output_loading_info=True,
    )
    network.eval()
    if any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Incomplete capability snapshot reload: {loading}")
    limit = network.config.max_position_embeddings
    if max(tok.get_vocab().values()) >= network.config.vocab_size:
        raise ValueError("Tokenizer contains IDs outside the model vocabulary")
    model = HFLM(
        pretrained=network,
        tokenizer=tok,
        batch_size=batch_size,
        max_length=limit,
        device="cuda",
        backend="causal",
    )
    shards = weight_digests(weights)
    digest = next(iter(shards.values())) if len(shards) == 1 else sha256(json.dumps(shards, sort_keys=True).encode()).hexdigest()
    settings = {
        "snapshot": weights.name,
        "weights_sha256": digest, "shards_sha256": shards, "context": limit,
        "batch_size": batch_size,
        "precision": "bf16",
        "reduced": reduced,
        "reload": loading,
        "evaluator_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    saved = output / "checkpoint.json"
    if saved.exists() and json.loads(saved.read_text()) != settings:
        raise ValueError("A different checkpoint or evaluator previously wrote this output")
    atomic(saved, settings)
    atomic(output / "reload-losses.json", check_reload(network, weights, reduced, tok))
    selected = [
        f for f in paths if not reduced or f.name.split(".")[0] in ("hellaswag", "pubmedqa", "humaneval")
    ]
    job_start = time.monotonic()
    print(f"Writing item scores under {output} for {len(selected)} task files", flush=True)
    for completed, f in enumerate(selected, 1):
        name = f.name.split(".")[0]
        target = output / f.name
        if (output / (name + ".json")).exists():
            continue
        start = time.monotonic()
        with gzip.open(f, "rt") as reader:
            data = reader.read()
        receipt = json.loads((bank / (name + ".json")).read_text())
        if receipt["context"] != limit or sha256(data.encode()).hexdigest() != receipt["prompt_sha256"]:
            raise ValueError(f"Prompt bank changed for {name}")
        # U+0085 occurs inside four MMLU management prompt strings. JSON Lines
        # uses LF as its record delimiter and preserves that character as data.
        rows = list(map(json.loads, data.removesuffix("\n").split("\n")))
        fit = [r for r in rows if r["fits"]]
        skipped = [
            {"id": r["id"], "shots": r["shots"], "reason": "question exceeds context"}
            for r in rows
            if not r["fits"]
        ]
        if name in ("gsm8k", "humaneval"):
            scores = generated_scores(network, tok, fit, batch_size)
        else:
            scores = mc_score(model, fit)
        tmp = target.with_suffix(".part")
        with tmp.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as out:
            n = 0
            for score in scores:
                out.write((json.dumps(score, allow_nan=False) + "\n").encode())
                n += 1
            for score in skipped:
                out.write((json.dumps(score) + "\n").encode())
        if n != len(fit):
            raise ValueError(f"Incomplete {name}: {n}/{len(fit)}")
        tmp.replace(target)
        atomic(
            output / (name + ".json"),
            {
                "n": n,
                "skipped": len(skipped),
                "seconds": time.monotonic() - start,
                "prompt_sha256": receipt["prompt_sha256"],
            },
        )
        eta = (time.monotonic() - job_start) * (len(selected) - completed) / completed
        print(
            f"Scored {name}: {n} in {time.monotonic() - start:.1f}s [{completed}/{len(selected)}, "
            f"ETA {eta / 60:.1f} min at mean task time]",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("weights", "bank", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--reduced", action="store_true")
    parser.add_argument("--batch-size", type=int, default=24)
    args = parser.parse_args()
    evaluate(args.weights, args.bank, args.output, args.reduced, args.batch_size)

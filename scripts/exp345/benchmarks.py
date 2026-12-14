"""Freeze the harness requests and complete-item context budgets for all checkpoints."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
from zipfile import ZipFile

from datasets import Dataset, DatasetDict
from huggingface_hub import hf_hub_download
import lm_eval
from lm_eval.api.task import ConfigurableTask
from lm_eval.utils import load_yaml_config
from transformers import AutoConfig, AutoTokenizer


REVISIONS = {
    "cais/mmlu": "c30699e8356da336a370243923dbaf21066bb9fe",
    "allenai/ai2_arc": "210d026faf9955653af8916fad021475a3f00453",
    "Rowan/hellaswag": "218ec52e09a7e7462a5400043bb9a69a41d06b76",
    "allenai/winogrande": "01e74176c63542e6b0bcb004dcdea22d94fb67b5",
    "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "facebook/belebele": "c8e56b6fb6e58e7000e648ffb8828375ac7c059b",
    "openai/openai_humaneval": "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
    "bigbio/pubmed_qa": "15578e80ef02c2c9636d33fdd7eb6b05b987ba60",
}
TASKS = Path(lm_eval.__file__).parent / "tasks"
MODEL = "openai-community/gpt2-medium"
REVISION = "6dcaa7a952f72f9298047fd5137cd6e4f05f41da"


def frozen_file(repo, name):
    return hf_hub_download(repo, name, repo_type="dataset", revision=REVISIONS[repo])


class FrozenTask(ConfigurableTask):
    """Use the wheel's prompts, examples and preprocessing on immutable source files."""

    def download(self, *args, **kwargs):
        cfg = self.config
        repo, name = cfg.dataset_path, cfg.dataset_name
        splits = {
            s
            for s in (cfg.training_split, cfg.validation_split, cfg.test_split, cfg.fewshot_config.split)
            if s
        }
        if repo == "bigbio/pubmed_qa":
            files = {
                "train": "pqal_fold0/train_set.json",
                "validation": "pqal_fold0/dev_set.json",
                "test": "pqal_test_set.json",
            }
            with ZipFile(frozen_file(repo, "pqal.zip")) as archive:
                self.dataset = DatasetDict(
                    {s: Dataset.from_list(list(json.loads(archive.read(files[s])).values())) for s in splits}
                )
        elif repo == "facebook/belebele":
            path = frozen_file(repo, f"data/{name}.jsonl")
            with open(path) as file:
                self.dataset = DatasetDict(test=Dataset.from_list([json.loads(line) for line in file]))
        else:
            folder = name or "data"
            self.dataset = DatasetDict(
                {
                    s: Dataset.from_parquet(frozen_file(repo, f"{folder}/{s}-00000-of-00001.parquet"))
                    for s in sorted(splits)
                }
            )


def task_files():
    files = [
        ("arc_challenge", TASKS / "arc/arc_challenge.yaml", 0),
        ("hellaswag", TASKS / "hellaswag/hellaswag.yaml", 0),
        ("winogrande", TASKS / "winogrande/default.yaml", 5),
        ("gsm8k", TASKS / "gsm8k/gsm8k.yaml", 5),
        ("pubmedqa", TASKS / "pubmedqa/pubmedqa.yaml", 0),
    ]
    files.extend(
        (f"belebele_{lang}", TASKS / f"belebele/belebele_{lang}.yaml", 0)
        for lang in ("deu_Latn", "nld_Latn", "fra_Latn")
    )
    files.extend(
        (p.stem, p, 5)
        for p in sorted((TASKS / "mmlu/default").glob("mmlu_*.yaml"))
        if "dataset_name" in p.read_text()
    )
    return files


def length(tok, text):
    return len(tok.encode(text, add_special_tokens=False, verbose=False))


def items(task, name, shots, tok, context_limit):
    for i, doc in enumerate(task.eval_docs):
        for k in range(shots, -1, -1):
            # Python sample() produces the same prefix at these small k; resetting also
            # keeps each item's examples independent of previous items' overflow.
            task.set_fewshot_seed(1234 + i)
            context = task.fewshot_context(doc, k)
            requests = task.construct_requests(doc, context)
            entry = {"id": f"{name}/{i}", "task": name, "requested": shots, "shots": k}
            if name == "gsm8k":
                ctx, kwargs = requests.args
                size = length(tok, ctx)
                entry.update(
                    kind="generate",
                    prompt=ctx,
                    target=task.doc_to_target(doc),
                    until=kwargs["until"],
                    max_new=256,
                    prompt_tokens=size,
                )
                fits = size + 256 <= context_limit
            else:
                pairs = [r.args for r in requests]
                size = max(length(tok, a + b) for a, b in pairs)
                choices = task.doc_to_choice(doc)
                gold = task.doc_to_text(doc) if task.multiple_input else task.doc_to_target(doc)
                if isinstance(gold, str):
                    gold = choices.index(gold) if gold in choices else int(gold)
                entry.update(
                    kind="mc",
                    pairs=pairs,
                    lengths=[len(s) for s in choices],
                    gold=int(gold),
                    prompt_tokens=size,
                )
                fits = size <= context_limit
            if fits or k == 0:
                entry["fits"] = fits
                yield entry
                break


def humaneval(tok, context_limit):
    repo = "openai/openai_humaneval"
    data = Dataset.from_parquet(frozen_file(repo, "openai_humaneval/test-00000-of-00001.parquet"))
    for doc in data:
        size = length(tok, doc["prompt"])
        yield {
            "id": doc["task_id"],
            "task": "humaneval",
            "kind": "generate",
            "requested": 0,
            "shots": 0,
            "prompt": doc["prompt"],
            "until": ["\nclass", "\ndef", "\n#", "\nif", "\nprint"],
            "prompt_tokens": size,
            "max_new": min(1024, context_limit - size),
            "fits": size < context_limit,
            "entry_point": doc["entry_point"],
            "test": doc["test"],
        }


def freeze(name, source, shots, rows, root, model, revision, context_limit):
    path = root / f"{name}.jsonl.gz"
    receipt = root / f"{name}.json"
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if (saved["tokenizer_revision"], saved["context"]) != (revision, context_limit):
            raise ValueError(f"Prompt bank was created for a different model: {receipt}")
        return
    hist = Counter()
    digest = sha256()
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as file, gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0) as out:
        for row in rows:
            line = (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode()
            digest.update(line)
            out.write(line)
            hist[str(row["shots"]) if row["fits"] else "unscorable"] += 1
    tmp.replace(path)
    result = {
        "task": name,
        "dataset": source,
        "revision": REVISIONS[source],
        "requested_shots": shots,
        "harness": importlib.metadata.version("lm_eval"),
        "context": context_limit,
        "counts": hist,
        "tokenizer": model,
        "tokenizer_revision": revision,
        "prompt_sha256": digest.hexdigest(),
    }
    tmp = receipt.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(receipt)
    print(f"Froze {name}: {dict(hist)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--group", choices=("mmlu", "other"), required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    kwargs = dict(revision=args.revision, cache_dir="/cache/hub", local_files_only=True)
    tok = AutoTokenizer.from_pretrained(args.model, **kwargs)
    context_limit = AutoConfig.from_pretrained(args.model, **kwargs).max_position_embeddings
    settings = (root, args.model, args.revision, context_limit)
    if args.group == "other":
        freeze("humaneval", "openai/openai_humaneval", 0, humaneval(tok, context_limit), *settings)
    for name, path, shots in task_files():
        if name.startswith("mmlu_") != (args.group == "mmlu"):
            continue
        if (root / f"{name}.json").exists():
            saved = json.loads((root / f"{name}.json").read_text())
            if (saved["tokenizer_revision"], saved["context"]) != (args.revision, context_limit):
                raise ValueError(f"Stale prompt bank for {name}")
            continue
        config = load_yaml_config(yaml_path=str(path))
        task = FrozenTask(config=config)
        freeze(name, config["dataset_path"], shots, items(task, name, shots, tok, context_limit), *settings)


if __name__ == "__main__":
    main()

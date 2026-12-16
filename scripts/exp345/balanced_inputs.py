"""Build either tokenizer's four-category stream with parallel, deterministic candidate sampling."""

from concurrent.futures import ProcessPoolExecutor
import json
import sys

from collect_balanced import ROOT
from corpus import dates


def prepare(args):
    from windows import candidates
    date, source = args
    candidates(destination, date, source, tokenizer)


def build(period, scale):
    from audit import audit
    from balance import SOURCES
    from transformers import AutoTokenizer
    from windows import MODEL, REVISION, freeze

    global tokenizer, destination
    if scale == "355m":
        destination = ROOT / "study/inputs"
        model, revision = MODEL, REVISION
    elif scale == "7b":
        destination = ROOT / "study/olmo7/inputs"
        model, revision = "allenai/OLMo-2-1124-7B", "7df9a82518afdecae4e8c026b27adccc8c1f0032"
    else:
        raise ValueError(scale)
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, cache_dir="/cache/hub",
                                              local_files_only=True)
    identity = destination / "candidate-tokenizer.json"
    expected = {"model": model, "revision": revision}
    if identity.exists() and json.loads(identity.read_text()) != expected:
        raise ValueError("Mismatched tokenizer")
    identity.write_text(json.dumps(expected, indent=2) + "\n")
    with ProcessPoolExecutor(12) as pool:
        jobs = [(d, s) for d in dates(period) for s in SOURCES]
        for n, _ in enumerate(pool.map(prepare, jobs), 1):
            if n % 40 == 0 or n == len(jobs):
                print(f"{scale} {period} candidate batches {n}/{len(jobs)}", flush=True)
    freeze(period, destination, tokenizer, model, revision)
    audit(destination / period)


if __name__ == "__main__":
    build(*sys.argv[1:])

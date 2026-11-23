"""Construct and audit one-day source bundles for the OLMo 2 novelty probes."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from dreaming_transformer.data import DataBundle, DaySpec, Stream, deduplicate, tensor_sha256, token_windows
from dreaming_transformer.schedule import Protocol


DOMAINS = ("code", "dutch", "pubmed", "french")


def encoded_windows(documents, tokenizer, width: int) -> torch.Tensor:
    def encoded():
        for row in documents:
            pieces = tokenizer.encode(row["text"], add_special_tokens=False, verbose=False)
            if pieces:
                yield [*pieces, tokenizer.eos_token_id]

    rows = list(token_windows(encoded(), width))
    return torch.unique(torch.tensor(rows, dtype=torch.int32).reshape(-1, width), dim=0)


def sample(windows: torch.Tensor, count: int) -> torch.Tensor:
    order = torch.randperm(len(windows), generator=torch.Generator().manual_seed(23))
    return windows[order[:count]].contiguous()


def build(domain: str, raw: Path, baseline: DataBundle, tokenizer, protocol: Protocol) -> DataBundle:
    compressed = raw.read_bytes()
    snapshot = json.loads(gzip.decompress(compressed))
    ordered = sorted(snapshot["documents"], key=lambda row: sha256(row["id"].encode()).digest())
    ids = [row["id"] for row in ordered]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{domain} snapshot contains duplicate document IDs")
    cut = len(ordered) // 5
    width = protocol.text_length + 1
    reserve = len(baseline.evaluation[domain])
    held_candidates = encoded_windows(ordered[:cut], tokenizer, width)
    if len(held_candidates) < reserve:
        raise ValueError(f"{domain} needs {reserve} held-out windows, found {len(held_candidates)}")
    evaluation = {**baseline.evaluation, domain: sample(held_candidates, reserve)}
    held = torch.cat(tuple(evaluation.values()))
    training = encoded_windows(ordered[cut:], tokenizer, width)
    clean = deduplicate(training, held, stride=1)
    if len(clean) < protocol.windows:
        raise ValueError(f"{domain} needs {protocol.windows} training windows, found {len(clean)} after filtering")
    selected = sample(clean, protocol.windows)
    provenance = {
        "model": baseline.provenance["model"],
        "revision": baseline.provenance["revision"],
        "colab": False,
        "candidate_domain": domain,
        "candidate_source": snapshot["source"],
        "raw_snapshot_sha256": sha256(compressed).hexdigest(),
        "document_split": {
            "rule": "SHA-256 document-ID order, first fifth reserved for evaluation",
            "ordered_id_sha256": sha256(json.dumps(ids, ensure_ascii=False).encode()).hexdigest(),
            "evaluation_documents": cut,
            "training_documents": len(ids) - cut,
        },
        "window_counts": {
            "evaluation_candidates": len(held_candidates),
            "training_candidates": len(training),
            "removed_by_overlap_filter": len(training) - len(clean),
        },
    }
    return DataBundle({domain: selected}, evaluation, baseline.general, provenance)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = DataBundle.load(args.baseline)
    if baseline.provenance["colab"]:
        raise ValueError("A PDF-profile baseline bundle is required")
    tokenizer = AutoTokenizer.from_pretrained(baseline.provenance["model"], revision=baseline.provenance["revision"])
    if tokenizer.eos_token_id is None:
        raise ValueError("The tokenizer must define EOS")
    protocol = Protocol()
    for domain in DOMAINS:
        destination = args.output / domain
        raw = args.raw / f"{domain}.json.gz"
        if not destination.exists():
            build(domain, raw, baseline, tokenizer, protocol).save(destination)
        bundle = DataBundle.load(destination)
        Stream(protocol, bundle, (DaySpec(domain, "new", ((domain, protocol.windows),)),))
        if bundle.provenance["raw_snapshot_sha256"] != sha256(raw.read_bytes()).hexdigest():
            raise ValueError(f"{domain} bundle and raw source differ")
        for name, values in baseline.evaluation.items():
            if name != domain and not torch.equal(bundle.evaluation[name], values):
                raise ValueError(f"{domain} changed the {name} comparison set")
        selected = bundle.train[domain]
        if len(deduplicate(selected, torch.cat(tuple(bundle.evaluation.values())), stride=1)) != protocol.windows:
            raise ValueError(f"{domain} failed the evaluation-overlap audit")
        counts = bundle.provenance["document_split"]
        print(
            f"{domain} {len(selected)} training windows, {len(bundle.evaluation[domain])} evaluation windows, "
            f"{counts['training_documents']} training docs, {counts['evaluation_documents']} evaluation docs, "
            f"train SHA-256 {tensor_sha256(selected)}",
            flush=True,
        )


if __name__ == "__main__":
    main()

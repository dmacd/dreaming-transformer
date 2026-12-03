"""Expand the learnable Dutch source while keeping the pilot evaluation documents fixed."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from build_novelty_candidates import encoded_windows, sample
from dreaming_transformer.data import DataBundle, Stream, core_stream, deduplicate, tensor_sha256, window_needs
from dreaming_transformer.schedule import Protocol


def archive(path):
    """Read an archived set of Dutch first revisions and fingerprint the compressed source."""
    raw = path.read_bytes()
    content = json.loads(gzip.decompress(raw))
    docs = {row["id"]: row for row in content["documents"]}
    if len(docs) != len(content["documents"]) or content["source"]["language"] != "nl":
        raise ValueError(f"Invalid Dutch article archive {path}")
    return docs, content["source"], sha256(raw).hexdigest()


def build(baseline, candidate, original_raw, expanded_raw):
    """Select the full Dutch quota and audit all five training sources against the frozen evaluation set."""
    original, _, original_sha = archive(original_raw)
    expanded, source, expanded_sha = archive(expanded_raw)
    if original_sha != candidate.provenance["raw_snapshot_sha256"]:
        raise ValueError("The original Dutch archives and probe bundle differ")
    for key in ("model", "revision", "colab"):
        if baseline.provenance[key] != candidate.provenance[key]:
            raise ValueError(f"The source bundles differ on {key}")
    if any(not torch.equal(v, candidate.evaluation[k]) for k, v in baseline.evaluation.items() if k != "dutch"):
        raise ValueError("The seven comparison sets changed")
    for key in original.keys() & expanded.keys():
        if original[key]["revision"] != expanded[key]["revision"] or original[key]["text"] != expanded[key]["text"]:
            raise ValueError(f"Conflicting first revisions for Dutch article {key}")
    ordered = sorted(original, key=lambda s: sha256(s.encode()).digest())
    cut = len(ordered) // 5
    held_ids = set(ordered[:cut])
    articles = {**original, **expanded}
    train_ids = sorted(articles.keys() - held_ids, key=lambda s: sha256(s.encode()).digest())
    cfg = Protocol()
    tokenizer = AutoTokenizer.from_pretrained(baseline.provenance["model"], revision=baseline.provenance["revision"])
    width = cfg.text_length + 1
    dutch_held = candidate.evaluation["dutch"]
    reproduced = sample(encoded_windows([original[k] for k in ordered[:cut]], tokenizer, width), len(dutch_held))
    if not torch.equal(reproduced, dutch_held):
        raise ValueError("The original held-out Dutch windows could not be reproduced")
    held = torch.cat(tuple(candidate.evaluation.values()))
    need = window_needs(core_stream(cfg.windows))
    candidates = encoded_windows([articles[k] for k in train_ids], tokenizer, width)
    clean = deduplicate(candidates, held, stride=1)
    if len(clean) < need["dutch"]:
        raise ValueError(f"Found only {len(clean)} clean Dutch windows for {need['dutch']} required")
    train = {**baseline.train, "dutch": sample(clean, need["dutch"])}
    for domain, rows in train.items():
        if len(rows) != need[domain] or len(deduplicate(rows, held, stride=1)) != len(rows):
            raise ValueError(f"{domain} failed the quota or the 32-token held-out overlap check")
    provenance = {
        **baseline.provenance,
        "sources": {**baseline.provenance["sources"], "dutch": source},
        "experiment1_dutch": {
            "original_archive_sha256": original_sha, "expanded_archive_sha256": expanded_sha,
            "evaluation_documents": cut, "training_documents": len(train_ids),
            "training_ids_sha256": sha256(json.dumps(train_ids).encode()).hexdigest(),
            "training_candidates": len(candidates), "clean_candidates": len(clean),
            "selected_windows": need["dutch"], "evaluation_sha256": tensor_sha256(dutch_held),
            "heldout_rule": "The same complete documents and the same 128 evaluation windows as the novelty probe.",
            "overlap_audit": "All five training sources checked against all eight evaluation sets at stride 1, 32 tokens.",
        },
    }
    result = DataBundle(train, candidate.evaluation, baseline.general, provenance, baseline.base_samples)
    Stream(cfg, result, core_stream())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "candidate", "original_raw", "expanded_raw", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = build(DataBundle.load(args.baseline), DataBundle.load(args.candidate), args.original_raw, args.expanded_raw)
    result.save(args.output)
    verified = DataBundle.load(args.output)
    print(json.dumps(verified.provenance["experiment1_dutch"], indent=2), flush=True)

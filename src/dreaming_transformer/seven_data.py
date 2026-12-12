"""Match source passages and update order across two native tokenizers."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from .data import DataBundle
from .schedule import Protocol

MODELS = {
    "7b": ("allenai/OLMo-2-1124-7B", "7df9a82518afdecae4e8c026b27adccc8c1f0032"),
    "22b": ("mistralai/Codestral-22B-v0.1", "28b1c1a51dabe9d86ca8c41420ada1984632498f"),
}
DAYS = (7, 8, 18, 19, 21, 22, 36)
DOMAINS = ("german", "german", "dutch", "dutch", "pubmed", "pubmed", "german")
LR = 3e-6


def model_snapshot(scale, cache=None):
    name, revision = MODELS[scale]
    return snapshot_download(name, revision=revision, cache_dir=cache, local_files_only=True)


def digest(path):
    """Return a file's SHA-256 without reading its full contents into memory."""
    h = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def decode(tokenizer, ids):
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def shared_cut(text, ids, tokenizers):
    """Find a common decoded prefix so both learners predict the same UTF-8 suffix."""
    ends = [{}, {}]
    for count in range(1, max(map(len, ids))):
        for i, tokens in enumerate(ids):
            if count >= len(tokens):
                continue
            prefix = decode(tokenizers[i], tokens[:count])
            if prefix and text.startswith(prefix) and len(prefix) < len(text):
                ends[i].setdefault(prefix, count)
        common = ends[0].keys() & ends[1].keys()
        if common:
            prefix = min(common, key=len)
            return [end[prefix] for end in ends], len(text[len(prefix):].encode())
    raise ValueError("No shared prediction suffix in a held-out passage")


def prepare(source, traces, output, caches):
    """Publish both inputs together after checking each passage in both tokenizers."""
    if output.exists():
        raise FileExistsError(output)
    data = DataBundle.load(source)
    tokenizers = [
        AutoTokenizer.from_pretrained(model_snapshot(scale, cache), local_files_only=True)
        for scale, cache in zip(MODELS, caches, strict=True)
    ]
    prepared = {scale: {"days": [], "evaluation": {}, "model": name, "revision": revision}
                for scale, (name, revision) in MODELS.items()}
    text_hash = sha256()
    lengths = {scale: [] for scale in MODELS}
    replacements = 0

    def encode(rows, evaluation=False):
        nonlocal replacements
        result, cuts, byte_counts = [[], []], [[], []], []
        for row in rows:
            original = row.tolist()
            text = decode(tokenizers[0], original)
            # SentencePiece may consume one leading space as its dummy prefix.
            for prefix in ("", " "):
                converted = tokenizers[1].encode(prefix + text, add_special_tokens=False)
                if decode(tokenizers[1], converted) == text:
                    break
            else:
                raise ValueError(f"Codestral cannot reproduce the source passage {text[:80]!r}")
            ids = [original, converted]
            if min(map(len, ids)) < 2:
                raise ValueError("Empty prediction passage")
            raw = text.encode()
            text_hash.update(len(raw).to_bytes(8, "little"))
            text_hash.update(raw)
            replacements += int("\ufffd" in text)
            if evaluation:
                positions, byte_count = shared_cut(text, ids, tokenizers)
                byte_counts.append(byte_count)
                for cut, position in zip(cuts, positions, strict=True):
                    cut.append(position)
            for index, (scale, values) in enumerate(zip(MODELS, ids, strict=True)):
                lengths[scale].append(len(values))
                result[index].append(values)
        return result, cuts, byte_counts

    for day, domain in zip(DAYS, DOMAINS, strict=True):
        file = traces / f"night-{day:04d}.json"
        trace = json.loads(file.read_text())
        source_rows = trace["current_windows"]
        kinds = [step[0] for step in trace["updates"]]
        if (len(source_rows) != Protocol().training_windows or any(k != domain for k, _ in source_rows)
                or [kinds.count(k) for k in ("text", "dream", "block_dream")] != [114, 114, 160]
                or len(kinds) != 388):
            raise ValueError(f"Archived curriculum mismatch on source day {day}")
        encoded, _, _ = encode([data.train[k][i] for k, i in source_rows])
        for scale, rows in zip(MODELS, encoded, strict=True):
            prepared[scale]["days"].append({"source_day": day, "domain": domain, "source_rows": source_rows,
                                            "trace_sha256": digest(file), "updates": trace["updates"], "rows": rows})
    for name, rows in sorted(data.evaluation.items()):
        if len(rows) != 128:
            raise ValueError(f"Wrong number of held-out passages for {name}")
        ids, cuts, counts = encode(rows, evaluation=True)
        for scale, tokens, cut in zip(MODELS, ids, cuts, strict=True):
            prepared[scale]["evaluation"][name] = {"rows": tokens, "common_start": cut, "common_bytes": counts}

    with TemporaryDirectory(dir=output.parent, prefix=".matched-") as tmp:
        folder = Path(tmp)
        for scale, content in prepared.items():
            (folder / f"{scale}.json").write_text(json.dumps(content, separators=(",", ":")))
        manifest = {
            "source_manifest": digest(source / "manifest.json"), "source_days": DAYS, "seed": 0,
            "train_passages": len(DAYS) * Protocol().training_windows,
            "eval_passages": sum(map(len, data.evaluation.values())), "text_sha256": text_hash.hexdigest(),
            "retokenized_olmo_ids": 0, "normalized_unicode_passages": 0,
            "passages_containing_replacement_character": replacements,
            "native_length_range": {m: [min(v), max(v)] for m, v in lengths.items()},
            "native_total_tokens": {m: sum(v) for m, v in lengths.items()},
            "files": {m: digest(folder / f"{m}.json") for m in MODELS},
        }
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        folder.rename(output)
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    import sys
    prepare(*map(Path, sys.argv[1:4]), sys.argv[4:6])

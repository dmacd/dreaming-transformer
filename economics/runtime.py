"""Single-GPU model routines shared by qualification and online methods."""

from contextlib import nullcontext
from dataclasses import dataclass
import math
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation import GenerationConfig

from .protocol import ANSWER_CAP, CONTEXT, MODELS, Arrival


@dataclass(frozen=True)
class Example:
    tokens: tuple[int, ...]
    labels: tuple[int, ...]


def model_location(name: str) -> Path:
    staged=Path("/inputs")/name
    if name == "qwen" or (staged/"model.safetensors").is_file():
        return staged
    ident, rev = MODELS[name]
    return Path("/cache/hub") / ("models--" + ident.replace("/", "--")) / "snapshots" / rev


def tokenizer_for(name: str):
    tok = AutoTokenizer.from_pretrained(model_location(name), local_files_only=True)
    tok.pad_token = tok.eos_token
    return tok


def model_for(name: str, checkpoint: Path | None = None):
    """Load FP32 master weights and disable dropout for all model families."""
    return AutoModelForCausalLM.from_pretrained(checkpoint or model_location(name), local_files_only=True,
                                                dtype=torch.float32, attn_implementation="sdpa").cuda().eval()


def amp():
    return torch.autocast("cuda", dtype=torch.bfloat16)


def raw_windows(arrival: Arrival, tok) -> tuple[Example, ...]:
    """Score every raw token once in 257-token windows, with masked public source headers."""
    header = tok.encode(arrival.header, add_special_tokens=False)
    raw = tok.encode(arrival.text, add_special_tokens=False, verbose=False)
    stride = 257 - len(header)
    if stride <= 0 or not raw:
        raise ValueError("Invalid raw window or header")
    return tuple(Example(tuple(header + raw[i:i + stride]), tuple([-100] * len(header) + raw[i:i + stride]))
                 for i in range(0, len(raw), stride))


def supervised(prompt: str, answer: str, tok) -> Example | None:
    """Score only the short answer and newline in a preparation-world QA demonstration."""
    inputs = tok.encode(prompt, add_special_tokens=False)
    target = tok.encode(" " + answer + "\n", add_special_tokens=False)
    if len(inputs) + len(target) > CONTEXT:
        return None
    return Example(tuple(inputs + target), tuple([-100] * len(inputs) + target))


def update(model, opt, examples: list[Example], pad: int) -> tuple[float, tuple[int, int], int]:
    """Train a next-token minibatch with header and padding excluded from loss."""
    width = max(len(e.tokens) for e in examples)
    ids = torch.tensor([list(e.tokens) + [pad] * (width - len(e.tokens)) for e in examples], device="cuda")
    labels = torch.tensor([list(e.labels) + [-100] * (width - len(e.labels)) for e in examples], device="cuda")
    opt.zero_grad(set_to_none=True)
    with amp():
        loss = model(input_ids=ids, labels=labels, use_cache=False).loss
    if not torch.isfinite(loss).item():
        raise FloatingPointError("Nonfinite training loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    return loss.item(), (len(examples), width), sum(sum(y != -100 for y in e.labels) for e in examples)


@torch.inference_mode()
def generate(model, tok, encoded: list[list[int]]) -> tuple[list[str], tuple[int, int, int]]:
    """Greedily decode a left-padded batch through newline/EOS or the fixed cap."""
    width = max(map(len, encoded))
    if width + ANSWER_CAP > CONTEXT:
        raise ValueError("Complete prompt exceeds the frozen context")
    pad = tok.pad_token_id
    ids = torch.tensor([[pad] * (width - len(x)) + x for x in encoded], device="cuda")
    attention = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in encoded], device="cuda")
    newline = tok.encode("\n", add_special_tokens=False)
    stop_ids = [tok.eos_token_id] + (newline if len(newline) == 1 else [])
    config = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=ANSWER_CAP,
                              pad_token_id=pad, eos_token_id=stop_ids, use_cache=True)
    with amp():
        result = model.generate(input_ids=ids, attention_mask=attention, generation_config=config,
                                use_model_defaults=False, do_sample=False, num_beams=1, repetition_penalty=1.0)
    generated = result[:, width:]
    return tok.batch_decode(generated, skip_special_tokens=True), (len(encoded), width, generated.shape[1])


def fit_pass(model, opt, items, batch: int, rng, pad: int):
    ordered = list(items)
    rng.shuffle(ordered)
    return [update(model, opt, ordered[i:i + batch], pad) for i in range(0, len(ordered), batch)]


def progress(stage: str, completed: int, total: int, started: float) -> None:
    elapsed = time.monotonic() - started
    eta = elapsed * (total - completed) / max(1, completed)
    print(f"{stage} [{'#' * (20 * completed // total):20}] {completed}/{total}, ETA {eta:.0f}s", flush=True)

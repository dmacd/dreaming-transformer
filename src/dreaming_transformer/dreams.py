"""Temperature-one generation and time-of-write target capture."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .models import CausalModel, writer_for
from .objectives import Targets, teacher_top


class CompensatedLinear(nn.Module):
    """Project FP32 activations through frozen FP16 weights using two FP16 products."""

    def __init__(self, layer: nn.Linear):
        super().__init__()
        self.weight, self.bias = layer.weight, layer.bias
        self.in_features, self.out_features = layer.in_features, layer.out_features

    def forward(self, inputs: Tensor) -> Tensor:
        flat = inputs.reshape(-1, self.in_features).float()
        high = flat.half()
        residual = (flat - high.float()).half()
        weights = self.weight.T
        output = torch.mm(high, weights, out_dtype=torch.float32)
        output += torch.mm(residual, weights, out_dtype=torch.float32)
        if self.bias is not None:
            output += self.bias
        return output.reshape(*inputs.shape[:-1], self.out_features)


@contextmanager
def fp16_writer_for(source: CausalModel, *, compensated: bool = False):
    """Apply the validated FP16 math policy for sampling and its cache check."""
    matmul = torch.backends.cuda.matmul
    previous = matmul.allow_fp16_reduced_precision_reduction
    matmul.allow_fp16_reduced_precision_reduction = False
    try:
        with sdpa_kernel(SDPBackend.MATH), writer_for(source, dtype=torch.float16) as writer:
            if compensated:
                # Only the temporary sampling replica changes. Residual connections and
                # attention retain FP32 activations between the FP16 matrix products.
                writer.network.get_input_embeddings().register_forward_hook(
                    lambda _module, _args, output: output.float()
                )
                for name, layer in list(writer.network.named_modules()):
                    if isinstance(layer, nn.Linear):
                        writer.network.set_submodule(name, CompensatedLinear(layer))
            yield writer
    finally:
        matmul.allow_fp16_reduced_precision_reduction = previous


def sample_next(logits: Tensor, rng: torch.Generator) -> Tensor:
    return torch.multinomial(F.softmax(logits.float(), dim=-1), 1, generator=rng)


@torch.no_grad()
def cache_distance(writer: CausalModel, tokens: Tensor) -> dict[str, float]:
    """Compare incremental logits with a forward over the complete sequence."""
    inputs = writer.with_bos(tokens)
    prefix = max(1, inputs.shape[1] // 2)
    complete = F.softmax(writer.forward(inputs).logits[:, prefix - 1:].float(), dim=-1)
    result = writer.forward(inputs[:, :prefix], cache=True)
    distances = []
    for position in range(prefix - 1, inputs.shape[1]):
        if position >= prefix:
            step = inputs[:, position : position + 1]
            result = writer.forward(step, past=result.past_key_values, cache=True)
        cached = F.softmax(result.logits[:, -1].float(), dim=-1)
        distances.append(0.5 * (cached - complete[:, position - prefix + 1]).abs().sum(-1))
    tv = torch.stack(distances)
    maximum = writer.parallel.reduce(tv.max(), dist.ReduceOp.MAX).item()
    totals = torch.tensor([tv.sum().item(), tv.numel()], device=tv.device, dtype=torch.float64)
    total, count = writer.parallel.reduce(totals).tolist()
    return {"max_tv": maximum, "mean_tv": total / count}


@torch.no_grad()
def write_dreams(
    writer: CausalModel,
    count: int,
    length: int,
    burn: int,
    rng: torch.Generator,
    batch_size: int,
    *,
    colab: bool = False,
) -> Tensor:
    """Write length+1 stored tokens per dream, using an explicit KV cache."""
    device = writer.parallel.device
    first_ids = tuple(range(writer.family.vocab)) if colab else writer.family.allowed_start
    allowed = torch.tensor(first_ids, dtype=torch.long, device=device)
    local = writer.parallel.sizes(count)[writer.parallel.rank]
    tokens = torch.empty((local, length + 1), dtype=torch.int32, device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=writer.bfloat16):
        for start in range(0, local, batch_size):
            stop = min(start + batch_size, local)
            rows = stop - start
            choices = torch.randint(len(allowed), (rows, 1), device=device, generator=rng)
            current = allowed[choices]
            generated = [current]
            current = writer.with_bos(current)
            past = None
            for _ in range(burn + length):
                output = writer.forward(current, past=past, cache=True)
                past = output.past_key_values
                current = sample_next(output.logits[:, -1], rng)
                generated.append(current)
            stored = torch.cat(generated, dim=1)[:, burn:]
            tokens[start:stop].copy_(stored)
    return tokens


@torch.no_grad()
def live_targets(teacher: CausalModel, tokens: Tensor, top_k: int) -> Targets:
    if teacher.parallel.device.type != "cpu":
        return teacher_top(teacher.logits(tokens), top_k)
    # CPU attention rounding can differ with batch order. Score each window
    # identically when checking bitwise live versus cached target parity.
    targets = [teacher_top(teacher.logits(window), top_k) for window in tokens.split(1)]
    return Targets(torch.cat([t.values for t in targets]), torch.cat([t.indices for t in targets]))


@torch.no_grad()
def score_pool(
    writer: CausalModel, local_tokens: Tensor, count: int, batch_size: int, *, top_k: int | None,
) -> tuple[Tensor, Targets | None]:
    if writer.parallel.device.type == "cpu" and top_k is not None:
        batch_size = 1
    length = local_tokens.shape[1] - 1
    health = torch.empty((len(local_tokens), 4), device=local_tokens.device, dtype=torch.float32)
    if top_k is not None:
        values = torch.empty((len(local_tokens), length, top_k), device=local_tokens.device, dtype=torch.float32)
        indices = torch.empty_like(values, dtype=torch.int32)
    for start in range(0, len(local_tokens), batch_size):
        batch = local_tokens[start : start + batch_size]
        rows = slice(start, start + len(batch))
        logits = writer.logits(batch)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        entropy = -(log_probs.exp() * log_probs).sum(-1)
        surprisal = -log_probs.gather(-1, batch[:, 1:, None].long()).squeeze(-1)
        health[rows, 0] = entropy.mean(-1)
        health[rows, 1] = surprisal.mean(-1)
        health[rows, 2] = (surprisal - entropy).abs().mean(-1)
        ordered = batch.sort(dim=-1).values
        health[rows, 3] = (1 + (ordered[:, 1:] != ordered[:, :-1]).sum(-1)) / batch.shape[-1]
        if top_k is not None:
            result = teacher_top(logits, top_k)
            values[rows].copy_(result.values)
            indices[rows].copy_(result.indices)
    targets = None
    if top_k is not None:
        targets = Targets(writer.parallel.collect(values, count), writer.parallel.collect(indices, count))
    return writer.parallel.collect(health, count), targets


@dataclass
class DreamPool:
    tokens: Tensor
    targets: Targets | None


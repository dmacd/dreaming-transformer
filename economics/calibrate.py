"""Measure a common BF16 GPT-2 forward and profile arithmetic outside the timed repetitions."""

import json
from pathlib import Path
from statistics import median
import sys
import time

import torch
from torch.utils.flop_counter import FlopCounterMode
import transformers
from .runtime import amp, model_for
from .protocol import save_json


def main() -> None:
    label, gpu = sys.argv[1:]
    model = model_for("gpt2")
    ids = torch.arange(32 * 256, device="cuda").reshape(32, 256) % model.config.vocab_size
    with torch.inference_mode(), amp():
        for _ in range(8):
            model(ids, use_cache=False)
        torch.cuda.synchronize()
        samples = []
        for _ in range(35):
            tick = time.perf_counter()
            result = model(ids, use_cache=False).logits
            torch.cuda.synchronize()
            samples.append(time.perf_counter() - tick)
            del result
        with FlopCounterMode(display=False) as counter:
            model(ids, use_cache=False)
    ops = int(counter.get_total_flops())
    components = {str(op): int(value) for op, value in counter.get_flop_counts()["Global"].items()}
    if ops <= 0:
        raise ValueError("Reference arithmetic counter returned zero")
    save_json(Path("/results/calibration") / f"{label}-gpu-{gpu}.json",
              dict(gpu=gpu, hardware=torch.cuda.get_device_name(0), torch=torch.__version__,
                   transformers=transformers.__version__, cuda=torch.version.cuda,
                   reference_seconds_per_sequence=median(samples)/32, arithmetic_per_sequence=ops/32,
                   batch_seconds=samples, counted_operators=components,
                   description="FP32 checkpoint with BF16 autocast, full uncached logits, B32 x L256",
                   coverage="PyTorch registered FLOP operators, FMA=2; elementwise and memory omitted",
                   system_cache="warm weights, kernel and page caches; method caches initially empty"))


if __name__ == "__main__":
    main()

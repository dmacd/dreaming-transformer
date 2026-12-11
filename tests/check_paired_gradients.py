"""Opt-in cluster check. Run with torchrun, one process per pair of GPUs."""

import torch

from dreaming_transformer.parallel import paired_session


if __name__ == "__main__":
    with paired_session("cuda") as parallel:
        factors = [torch.nn.Parameter(torch.ones(4, device=d)) for d in parallel.devices]
        for factor in factors:
            factor.grad = torch.full_like(factor, float(parallel.rank + 1))
        norm = parallel.clip_gradients(factors, 100)
        mean = (parallel.size + 1) / 2
        values = [p.grad.tolist() for p in factors]
        assert abs(norm - mean * 8**0.5) < 1e-4, (parallel.rank, norm, mean, values)
        assert all((p.grad == mean).all().item() for p in factors), values
        local = torch.tensor([parallel.rank], device=parallel.device)
        assert parallel.collect(local, parallel.size).tolist() == list(range(parallel.size))
        parallel.barrier()
        if parallel.primary:
            print("Verified both stages of every data replica", flush=True)

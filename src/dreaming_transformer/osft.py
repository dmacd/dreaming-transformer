"""Install, verify and materialize fixed-rank orthogonal subspace fine-tuning on GPT-2."""

from contextlib import contextmanager
from importlib.metadata import version

import torch
from torch import nn
from transformers.pytorch_utils import Conv1D

from .models import CausalModel

SGD_LR = .01


@contextmanager
def precise():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


def constrain(model: CausalModel, example: torch.Tensor) -> dict:
    """Check the GPT-2 projection orientation and unchanged predictions when attaching OSFT."""
    from peft import OSFConfig, get_peft_model
    with torch.no_grad(), precise():
        original = model.network(example, use_cache=False).logits
        layers = [(name, layer) for name, layer in model.network.named_modules() if isinstance(layer, Conv1D)]
        for name, layer in layers:
            parent, _, field = name.rpartition(".")
            inputs, outputs = layer.weight.shape
            linear = nn.Linear(inputs, outputs, device=layer.weight.device, dtype=layer.weight.dtype)
            linear.weight.copy_(layer.weight.T)
            linear.bias.copy_(layer.bias)
            setattr(model.network.get_submodule(parent), field, linear)
        converted = model.network(example, use_cache=False).logits
        conversion_error = (original - converted).abs().max().item()
    if len(layers) != 4 * model.family.config.n_layer or conversion_error > .001:
        raise ValueError(f"Incorrect GPT-2 projection conversion, {len(layers)} modules, {conversion_error=}")
    del layers
    config = OSFConfig(target_modules=["c_attn", "c_proj", "c_fc"], effective_rank=.5)
    model.network = get_peft_model(model.network, config).eval()
    with torch.no_grad(), precise():
        adapted = model.network(example, use_cache=False).logits
        error = (original - adapted).abs().max().item()
    if error > .001:
        raise ValueError(f"OSFT changed initial FP32 logits by {error}")
    return {"peft_version": version("peft"), "converted_layers": 4 * model.family.config.n_layer,
            "trainable_parameters": sum(p.numel() for p in model.network.parameters() if p.requires_grad),
            "max_conversion_logit_error": conversion_error, "max_adapter_logit_error": error}


@torch.no_grad()
def check_displacement(model: CausalModel) -> dict:
    """Measure actual factor motion into the protected left and right directions of the first projection."""
    layer = next(layer for layer in model.network.modules() if hasattr(layer, "osf_svd_params"))
    factors = layer.osf_svd_params["default"]
    info = {}
    with precise():
        for axis in ("U", "V"):
            low = getattr(layer, f"_osf_{axis}_low_init")["default"]
            high = getattr(layer, f"_osf_{axis}_high")
            before = low if axis == "U" else low.T
            change = factors[f"{axis}_low"] - low
            change = change if axis == "U" else change.T
            if "default" in high:
                basis = high["default"] if axis == "U" else high["default"].T
                protected = basis.T @ change
            else:
                protected = change - before @ (before.T @ change)
            norm = change.norm().item()
            residue = protected.norm().item() / max(norm, 1e-12)
            if norm == 0 or residue > .02:
                raise ValueError(f"OSFT displacement check failed on {axis}: {norm=}, {residue=}")
            info[axis] = {"displacement_norm": norm, "protected_fraction": residue}
    return info


@torch.no_grad()
def materialize(model: CausalModel, example: torch.Tensor) -> float:
    """Merge learned factors into standard GPT-2 weights and check predictions across the transition."""
    with precise():
        reference = model.network(example, use_cache=False).logits
        dense = model.network.merge_and_unload(safe_merge=True)
        # GPT-2's original Conv1D stores its projection weights transposed relative to nn.Linear.
        layers = [(name, layer) for name, layer in dense.named_modules()
                  if isinstance(layer, nn.Linear) and name.endswith((".c_attn", ".c_proj", ".c_fc"))]
        if len(layers) != 4 * model.family.config.n_layer:
            raise ValueError("Incomplete OSFT merge")
        for name, layer in layers:
            parent, _, field = name.rpartition(".")
            with torch.device("meta"):
                restored = Conv1D(layer.out_features, layer.in_features)
            restored.weight = nn.Parameter(layer.weight.detach().T.contiguous(), requires_grad=False)
            restored.bias = nn.Parameter(layer.bias.detach(), requires_grad=False)
            setattr(dense.get_submodule(parent), field, restored)
        model.network = dense.eval()
        result = dense(example, use_cache=False).logits
        error = (reference - result).abs().max().item()
    if not 0 <= error <= .001:
        raise ValueError(f"Merging OSFT changed FP32 logits by {error}")
    return error

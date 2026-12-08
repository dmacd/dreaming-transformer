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


@torch.no_grad()
def double_logits(network: nn.Module, example: torch.Tensor) -> torch.Tensor:
    """Evaluate a short prefix in FP64 without modifying the learner's parameters or buffers."""
    state = {name: value.double() for name, value in (*network.named_parameters(), *network.named_buffers())
             if value.is_floating_point()}
    return torch.func.functional_call(network, state, (example,), {"use_cache": False}).logits


def check_predictions(before, after, before_double, network, example) -> tuple[float, float, float]:
    """Check token distributions and use FP64 to resolve an FP32 logit discrepancy against the same limit."""
    raw = (before - after).abs().max().item()
    tv = .5 * (before.double().softmax(-1) - after.double().softmax(-1)).abs().sum(-1).max().item()
    verified = raw if raw <= .001 else (before_double - double_logits(network, example)).abs().max().item()
    if not (0 <= verified <= .001 and 0 <= tv <= .0001):
        raise ValueError(f"OSFT prediction mismatch: FP32 error {raw}, checked error {verified}, maximum TV {tv}")
    return raw, verified, tv


def constrain(model: CausalModel, example: torch.Tensor) -> dict:
    """Check the GPT-2 projection orientation and unchanged predictions when attaching OSFT."""
    from peft import OSFConfig, get_peft_model
    with torch.no_grad(), precise():
        original = model.network(example, use_cache=False).logits
        original_double = double_logits(model.network, example)
        layers = [(name, layer) for name, layer in model.network.named_modules() if isinstance(layer, Conv1D)]
        for name, layer in layers:
            parent, _, field = name.rpartition(".")
            inputs, outputs = layer.weight.shape
            linear = nn.Linear(inputs, outputs, device=layer.weight.device, dtype=layer.weight.dtype)
            linear.weight.copy_(layer.weight.T)
            linear.bias.copy_(layer.bias)
            if not (torch.equal(linear.weight.T, layer.weight) and torch.equal(linear.bias, layer.bias)):
                raise ValueError(f"GPT-2 projection was copied incorrectly: {name}")
            setattr(model.network.get_submodule(parent), field, linear)
        converted = model.network(example, use_cache=False).logits
        conversion = check_predictions(original, converted, original_double, model.network, example)
    if len(layers) != 4 * model.family.config.n_layer:
        raise ValueError(f"Incorrect GPT-2 projection count: {len(layers)}")
    del layers
    config = OSFConfig(target_modules=["c_attn", "c_proj", "c_fc"], effective_rank=.5)
    model.network = get_peft_model(model.network, config).eval()
    with torch.no_grad(), precise():
        for layer in (layer for layer in model.network.modules() if hasattr(layer, "osf_svd_params")):
            factors = layer.osf_svd_params["default"]
            if any(not torch.equal(factors[f"{axis}_low"], getattr(layer, f"_osf_{axis}_low_init")["default"])
                   for axis in ("U", "S", "V")):
                raise ValueError("OSFT factors differ from their frozen copies before the first update")
        adapted = model.network(example, use_cache=False).logits
        adapter = check_predictions(original, adapted, original_double, model.network, example)
    return {"peft_version": version("peft"), "converted_layers": 4 * model.family.config.n_layer,
            "trainable_parameters": sum(p.numel() for p in model.network.parameters() if p.requires_grad),
            "max_conversion_logit_error": conversion[0], "checked_conversion_logit_error": conversion[1],
            "max_conversion_tv": conversion[2], "max_adapter_logit_error": adapter[0],
            "checked_adapter_logit_error": adapter[1], "max_adapter_tv": adapter[2]}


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
def materialize(model: CausalModel, example: torch.Tensor) -> tuple[float, float, float]:
    """Merge learned factors into standard GPT-2 weights and check predictions across the transition."""
    with precise():
        reference = model.network(example, use_cache=False).logits
        reference_double = double_logits(model.network, example)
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
        return check_predictions(reference, result, reference_double, dense, example)

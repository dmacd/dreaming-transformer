"""Pretrained OLMo 2 adapters with two decoder stages per data replica."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from safetensors import safe_open
import torch
from torch import nn
from transformers import AutoModel

from .lora import AdaptedProjection, LowRankUpdate
from .models import CausalModel


PROJECTIONS = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)


class FrozenWeights:
    """Share the same parameters and their exact, memory-mapped source across bedtime copies."""

    def __init__(self):
        self.tensors = []

    def __deepcopy__(self, memo):
        return self

    @torch.no_grad()
    def load_dtype(self, dtype):
        for parameter, original in self.tensors:
            parameter.data = original.to(device=parameter.device, dtype=dtype)


class PairedOlmo(nn.Module):
    def __init__(self, config, directory: Path, devices, dtype=torch.bfloat16):
        super().__init__()
        if config.model_type != "olmo2" or config.tie_word_embeddings or config.attention_dropout:
            raise ValueError("Expected an untied, dropout-free OLMo 2 decoder")
        self.devices = devices
        cfg = deepcopy(config)
        split = cfg.num_hidden_layers // 2
        if split == 0 or 2 * split != cfg.num_hidden_layers:
            raise ValueError("Expected an even number of decoder blocks")
        cfg.num_hidden_layers = split
        with init_empty_weights(include_buffers=False):
            self.stages = nn.ModuleList(AutoModel.from_config(
                deepcopy(cfg), dtype=dtype, attn_implementation="sdpa") for _ in devices)
            self.head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.stages[0].norm = nn.Identity()
        self.stages[1].embed_tokens = nn.Identity()
        # Every published tensor must be assigned once, with exactly the published shape.
        locations = {"lm_head.weight": (self.head, "weight", devices[1])}
        for index, (stage, device) in enumerate(zip(self.stages, devices, strict=True)):
            for path, module in stage.named_modules():
                original = path.split(".")
                if original[0] == "layers" and len(original) > 1:
                    original[1] = str(int(original[1]) + index * split)
                for name, _ in module.named_parameters(recurse=False):
                    key = ".".join(["model", *original, name])
                    locations[key] = module, name, device
                for name, value in module.named_buffers(recurse=False):
                    setattr(module, name, value.to(device))
            stage.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        index_file = directory / "model.safetensors.index.json"
        if index_file.is_file():
            weight_map = json.loads(index_file.read_text())["weight_map"]
        else:
            with safe_open(directory / "model.safetensors", framework="pt") as archive:
                weight_map = dict.fromkeys(archive.keys(), "model.safetensors")
        if weight_map.keys() != locations.keys():
            raise ValueError(f"OLMo checkpoint key mismatch: {weight_map.keys() ^ locations.keys()}")
        self.base_weights = FrozenWeights()
        for filename in sorted(set(weight_map.values())):
            with safe_open(directory / filename, framework="pt", device="cpu") as archive:
                for key in archive.keys():
                    module, name, device = locations[key]
                    value = archive.get_tensor(key)
                    if value.shape != getattr(module, name).shape or not value.is_floating_point():
                        raise ValueError(f"OLMo tensor shape or dtype mismatch for {key}")
                    parameter = nn.Parameter(value.to(device=device, dtype=dtype), requires_grad=False)
                    setattr(module, name, parameter)
                    self.base_weights.tensors.append((parameter, value))
        self.eval()

    def install_adapter(self, rank, seed):
        rng = torch.Generator().manual_seed(1_000_000 + seed)
        factors = nn.ModuleDict()
        blocks = (*self.stages[0].layers, *self.stages[1].layers)
        for index, block in enumerate(blocks):
            for path in PROJECTIONS:
                base = block.get_submodule(path)
                update = LinearUpdate(base.in_features, base.out_features, rank, rng).to(base.weight.device)
                factors[f"block{index}_{path.replace('.', '_')}"] = update
                parent, name = path.rsplit(".", 1)
                setattr(block.get_submodule(parent), name, AdaptedProjection(base, update))
        return factors

    def forward(self, input_ids, past_key_values=None, use_cache=False, return_dict=True):
        learning = torch.is_grad_enabled() and not use_cache
        if self.training != learning:
            self.train(learning)
        caches = past_key_values if past_key_values is not None else (None, None)
        first = self.stages[0](input_ids=input_ids.cpu().to(self.devices[0]), past_key_values=caches[0],
                               use_cache=use_cache)
        # L40S pairs on this node communicate through host memory. Both copies preserve autograd.
        hidden = first.last_hidden_state.cpu().to(self.devices[1])
        last = self.stages[1](inputs_embeds=hidden, past_key_values=caches[1], use_cache=use_cache)
        return SimpleNamespace(logits=self.head(last.last_hidden_state),
                               past_key_values=(first.past_key_values, last.past_key_values) if use_cache else None)


class LinearUpdate(LowRankUpdate):
    def forward(self, inputs):
        # Adam keeps both factors in FP32. Sampling and training each use the selected base dtype.
        return (inputs @ self.a.to(inputs.dtype)) @ self.b.to(inputs.dtype)


def load_paired_learner(family, parallel):
    directory = Path(snapshot_download(family.identifier, revision=family.revision, local_files_only=True))
    model = PairedOlmo(family.config, directory, parallel.devices)
    return CausalModel(model, family, parallel, bfloat16=True)


@contextmanager
def paired_writer(source, dtype):
    if dtype is None or dtype == torch.bfloat16:
        yield source
        return
    if dtype != torch.float16:
        raise ValueError("Paired OLMo writers support BF16 and FP16")
    base = source.network.base_weights
    try:
        base.load_dtype(torch.float16)
        yield replace(source, bfloat16=False)
    finally:
        base.load_dtype(torch.bfloat16)

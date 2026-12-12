"""Model/tokenizer conventions, learner sharding, and frozen writers."""

from contextlib import contextmanager
from dataclasses import dataclass

from accelerate import init_empty_weights
from torch import Tensor, nn
from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GPT2Config

from .parallel import PairedParallel, Parallel


@dataclass
class ModelFamily:
    identifier: str
    revision: str | None
    config: object
    tokenizer: object | None
    bos: int | None
    special: tuple[int, ...]
    allowed_start: tuple[int, ...]

    @classmethod
    def create(cls, name: str, revision: str | None) -> "ModelFamily":
        if name == "tiny":
            cfg = GPT2Config(
                vocab_size=64, n_embd=32, n_layer=2, n_head=4, n_inner=64,
                n_positions=512, bos_token_id=None, eos_token_id=63,
            )
            return cls(name, None, cfg, None, None, (63,), tuple(range(63)))
        if not revision:
            raise ValueError("A pretrained model revision must be supplied")
        config = AutoConfig.from_pretrained(name, revision=revision)
        tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        plain = tokenizer.encode("A short example.", add_special_tokens=False)
        wrapped = tokenizer.encode("A short example.", add_special_tokens=True)
        bos = None
        if wrapped != plain:
            bos = tokenizer.bos_token_id
            if bos is None or wrapped != [bos, *plain]:
                raise ValueError("Tokenizer inserts a sequence other than a single BOS")
        specials = tuple(sorted(set(tokenizer.all_special_ids) | set(tokenizer.get_added_vocab().values())))
        allowed = tuple(sorted(set(tokenizer.get_vocab().values()) - set(specials)))
        if not allowed or allowed[-1] >= config.vocab_size:
            raise ValueError("Tokenizer vocabulary and model outputs disagree")
        return cls(name, revision, config, tokenizer, bos, specials, allowed)

    @property
    def vocab(self) -> int:
        return self.config.vocab_size

    def decode(self, row: Tensor) -> str:
        tokens = row.tolist()
        if self.tokenizer is None:
            return " ".join(map(str, tokens))
        return self.tokenizer.decode(tokens)

    def from_weights(self, initialization_seed: int) -> nn.Module:
        if self.identifier == "tiny":
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(initialization_seed)
                return AutoModelForCausalLM.from_config(self.config, dtype=torch.float32)
        return AutoModelForCausalLM.from_pretrained(
            self.identifier, revision=self.revision, dtype=torch.float32, use_safetensors=True,
        )

    def empty(self, dtype: torch.dtype) -> nn.Module:
        with init_empty_weights(include_buffers=False):
            model = AutoModelForCausalLM.from_config(self.config, dtype=dtype)
        model.tie_weights()
        return model


@dataclass
class CausalModel:
    network: nn.Module
    family: ModelFamily
    parallel: Parallel
    bfloat16: bool

    def with_bos(self, inputs: Tensor) -> Tensor:
        if self.family.bos is None:
            return inputs
        bos = inputs.new_full((len(inputs), 1), self.family.bos)
        return torch.cat((bos, inputs), dim=1)

    def forward(self, inputs: Tensor, *, past=None, cache: bool = False):
        with torch.autocast(self.parallel.device.type, dtype=torch.bfloat16, enabled=self.bfloat16):
            return self.network(
                input_ids=inputs.long(), past_key_values=past, use_cache=cache, return_dict=True,
            )

    def logits(self, windows: Tensor) -> Tensor:
        inputs = self.with_bos(windows[:, :-1])
        logits = self.forward(inputs).logits
        return logits if self.family.bos is None else logits[:, 1:]


def _blocks(model: nn.Module):
    base = model.base_model
    if hasattr(base, "layers"):
        return base.layers
    if hasattr(base, "h"):
        return base.h
    raise ValueError(f"Unsupported transformer block layout for {model.config.model_type}")


def _prepare(
    model: nn.Module,
    parallel: Parallel,
    bfloat16: bool,
    checkpoint_activations: bool,
    reshard_after_forward: bool | int,
    offload_policy=None,
) -> None:
    mesh = init_device_mesh("cuda", (parallel.size,)) if parallel.sharded else None
    placement = {} if offload_policy is None else {"offload_policy": offload_policy}
    policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16 if bfloat16 else None, reduce_dtype=torch.float32,
        # OLMo 2 applies rotary positions in FP32 before narrowing queries and keys.
        cast_forward_inputs=model.config.model_type != "olmo2",
    )
    blocks = _blocks(model)
    for index, block in enumerate(blocks):
        if checkpoint_activations:
            block = blocks[index] = checkpoint_wrapper(block)
        if mesh is not None:
            fully_shard(block, mesh=mesh, mp_policy=policy, reshard_after_forward=reshard_after_forward, **placement)
    if mesh is not None:
        fully_shard(model, mesh=mesh, mp_policy=policy, reshard_after_forward=True, **placement)
    model.eval()


def _materialize(model: nn.Module, device: torch.device) -> None:
    # Positional and causal buffers can be non-persistent in the model state dict.
    buffers = dict(model.named_buffers())
    model.to_empty(device=device)
    for name, previous in buffers.items():
        model.get_buffer(name).copy_(previous)


def load_learner(
    family: ModelFamily,
    parallel: Parallel,
    *,
    bfloat16: bool,
    initialization_seed: int,
    checkpoint_activations: bool = False,
    reshard_after_forward: bool | int = True,
) -> CausalModel:
    if not parallel.sharded:
        model = family.from_weights(initialization_seed).to(parallel.device)
        _prepare(model, parallel, bfloat16, checkpoint_activations, reshard_after_forward)
    else:
        model = family.empty(torch.float32)
        _prepare(model, parallel, bfloat16, checkpoint_activations, reshard_after_forward)
        _materialize(model, parallel.device)
        state = family.from_weights(initialization_seed).state_dict() if parallel.primary else {}
        options = StateDictOptions(full_state_dict=True, broadcast_from_rank0=True)
        set_model_state_dict(model, state, options=options)
    return CausalModel(model, family, parallel, bfloat16)


def _parameters(model: nn.Module) -> dict[str, nn.Parameter]:
    return {
        name.replace("._checkpoint_wrapped_module.", "."): parameter
        for name, parameter in model.named_parameters()
    }


def _parameter_pairs(destination: nn.Module, source: nn.Module):
    left, right = _parameters(destination), _parameters(source)
    if list(left) != list(right):
        raise ValueError("Replica and learner parameter names or ordering differ")
    for name, value in left.items():
        if value.shape != right[name].shape:
            raise ValueError(f"Replica and learner shapes differ at {name}")
        yield value, right[name]


@contextmanager
def writer_for(source: CausalModel, *, dtype: torch.dtype | None = None):
    """Borrow an eager source or materialize a frozen replica."""
    if isinstance(source.parallel, PairedParallel):
        from .paired_lora import paired_writer

        with paired_writer(source, dtype) as writer:
            yield writer
        return
    if dtype is None:
        if not source.parallel.sharded:
            yield source
            return
        dtype = torch.bfloat16 if source.bfloat16 else torch.float32
    replica = source.family.empty(dtype)
    _materialize(replica, source.parallel.device)
    replica.tie_weights()
    with torch.no_grad():
        for destination, parameter in _parameter_pairs(replica, source.network):
            destination.copy_(parameter.full_tensor() if isinstance(parameter, DTensor) else parameter)
    replica.eval().requires_grad_(False)
    yield CausalModel(replica, source.family, source.parallel, dtype == torch.bfloat16)


def _local(value: Tensor) -> Tensor:
    return value.to_local() if isinstance(value, DTensor) else value


class FrozenTeacher:
    """A frozen teacher or a float32 EMA with the learner's sharding layout."""

    def __init__(self, learner: CausalModel, *, tau: int | None):
        if tau is not None and tau < 1:
            raise ValueError("The EMA time constant must be positive")
        self.tau = tau
        model = learner.family.empty(torch.float32)
        _prepare(model, learner.parallel, learner.bfloat16, False, True)
        _materialize(model, learner.parallel.device)
        if not learner.parallel.sharded:
            model.tie_weights()
        model.requires_grad_(False)
        self.model = CausalModel(model, learner.family, learner.parallel, learner.bfloat16)
        pairs = list(_parameter_pairs(model, learner.network))
        # Resolve local views on each update, after FSDP has resharded both models.
        self._names = tuple(_parameters(model))
        self._learner = learner.network
        with torch.no_grad():
            for target, source in pairs:
                _local(target).copy_(_local(source))

    @torch.no_grad()
    def update(self) -> None:
        if self.tau is None:
            return
        targets = _parameters(self.model.network)
        learner = _parameters(self._learner)
        torch._foreach_lerp_(
            [_local(targets[name]) for name in self._names],
            [_local(learner[name]) for name in self._names],
            1 / self.tau,
        )

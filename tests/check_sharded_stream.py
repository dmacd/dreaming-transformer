"""Opt-in two-process check of the dated scorer and loss on small, uneven OLMo 2 batches."""

import os

import torch
import torch.distributed as dist
from transformers import Olmo2Config, Olmo2ForCausalLM

from dreaming_transformer.evaluation import cross_entropy
from dreaming_transformer.facts import score_choices
from dreaming_transformer.models import CausalModel, ModelFamily
from dreaming_transformer.parallel import Parallel


if __name__ == "__main__":
    dist.init_process_group("gloo")
    try:
        torch.manual_seed(123)
        device = torch.device("cpu")
        parallel = Parallel(device, int(os.environ["RANK"]), dist.get_world_size(), sharded=True)
        cfg = Olmo2Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=48,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=1,
            max_position_embeddings=256,
        )
        cfg._attn_implementation = "eager"
        family = ModelFamily("tiny-olmo", None, cfg, None, None, (), tuple(range(64)))
        network = Olmo2ForCausalLM(cfg).eval()
        model = CausalModel(network, family, parallel, False)
        reference = CausalModel(network, family, Parallel(device), False)
        questions = [[([2, 4, 6, 7 + i, 8 + i], 3) for i in range(4)], [([2, 9, 5 + i], 2) for i in range(4)]]
        actual = score_choices(model, questions, batch_size=7)
        torch.testing.assert_close(actual, score_choices(reference, questions), rtol=0, atol=2e-6)
        windows = torch.randint(64, (5, 12))
        for n in (1, 3, 5):
            assert abs(cross_entropy(model, windows[:n], 4) - cross_entropy(reference, windows[:n], 4)) < 2e-6
        if parallel.primary:
            print("Two ranks preserved all four answer likelihoods and all unpadded test tokens.")
    finally:
        dist.destroy_process_group()

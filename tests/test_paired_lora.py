"""Compare the two-stage decoder and its recovery state to known weights."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from transformers import AutoModelForCausalLM, Olmo2Config

from dreaming_transformer.checkpoints import Checkpoints
from dreaming_transformer.lora import bedtime_snapshot
from dreaming_transformer.models import CausalModel, ModelFamily
from dreaming_transformer.objectives import teacher_top
from dreaming_transformer.paired_lora import PairedOlmo, paired_writer
from dreaming_transformer.parallel import PairedParallel


class PairedOlmoTest(unittest.TestCase):
    def test_logits_cache_bedtime_precision_and_adam_recovery(self):
        torch.set_num_threads(1)
        torch.manual_seed(12)
        cfg = Olmo2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                          num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=False)
        full = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa").eval()
        cpu = torch.device("cpu")
        parallel = PairedParallel(cpu, first=cpu)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            full.save_pretrained(root, max_shard_size="40KB")
            network = PairedOlmo(cfg, root, (cpu, cpu), dtype=torch.float32)
            family = ModelFamily("fixture", None, cfg, None, None, (), tuple(range(64)))
            model = CausalModel(network, family, parallel, False)
            adapters = network.install_adapter(4, 0)
            x = torch.randint(64, (3, 9))
            with torch.no_grad():
                expected = full(x).logits
                torch.testing.assert_close(model.forward(x).logits, expected)
                prefix = model.forward(x[:, :-1], cache=True)
                cached = model.forward(x[:, -1:], past=prefix.past_key_values, cache=True)
                torch.testing.assert_close(cached.logits[:, -1], expected[:, -1])
                teacher = bedtime_snapshot(model)
                target = teacher_top(teacher.logits(x), 8)
            opt = torch.optim.Adam(adapters.parameters())
            model.logits(x).square().mean().backward()
            self.assertTrue(all(p.grad is not None for p in adapters.parameters()))
            opt.step()
            with torch.no_grad():
                torch.testing.assert_close(teacher.forward(x).logits, expected)
                fixed = teacher_top(teacher.logits(x), 8)
                self.assertTrue(torch.equal(target.indices, fixed.indices) and torch.equal(target.values, fixed.values))
                self.assertFalse(torch.equal(model.forward(x).logits, expected))
                network.base_weights.load_dtype(torch.bfloat16)
                before = [p.clone() for p, _ in network.base_weights.tensors]
                with paired_writer(teacher, torch.float16) as sampling:
                    self.assertEqual(sampling.forward(x).logits.dtype, torch.float16)
                self.assertTrue(all(torch.equal(p, copy) for (p, _), copy in zip(network.base_weights.tensors, before)))
            checkpoints = Checkpoints(root, parallel)
            checkpoints.save(adapters, opt, None, {"records": [{"night": 1}]})
            expected = [p.clone() for p in adapters.parameters()]
            moments = [opt.state[p]["exp_avg"].clone() for p in adapters.parameters()]
            with torch.no_grad():
                for p in adapters.parameters():
                    p.zero_()
            restored = torch.optim.Adam(adapters.parameters())
            self.assertEqual(checkpoints.restore(adapters, restored, None)["records"][0]["night"], 1)
            for p, saved, moment in zip(adapters.parameters(), expected, moments, strict=True):
                self.assertTrue(torch.equal(p, saved) and torch.equal(restored.state[p]["exp_avg"], moment))


if __name__ == "__main__":
    unittest.main()

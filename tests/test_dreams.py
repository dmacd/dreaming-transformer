import unittest

from scipy.stats import chisquare
import torch
from torch.nn import functional as F

from dreaming_transformer.dreams import CompensatedLinear, cache_distance, live_targets, sample_next, score_pool, write_dreams
from dreaming_transformer.models import FrozenTeacher, ModelFamily, load_learner
from dreaming_transformer.objectives import Targets, dream_cross_entropy, dream_target, text_cross_entropy
from dreaming_transformer.parallel import Parallel


class DreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def learner(self, *, device="cpu", bf16=False):
        family = ModelFamily.create("tiny", None)
        return load_learner(
            family, Parallel(torch.device(device)), bfloat16=bf16, initialization_seed=0,
        )

    def test_dream_target_retains_teacher_head_and_detaches_tail(self):
        logits = torch.tensor([[1.2, 0.3, -0.5, -1.0]], requires_grad=True)
        log_probs = F.log_softmax(logits, dim=-1)
        top = Targets(torch.tensor([[0.4, 0.25]]), torch.tensor([[1, 3]], dtype=torch.int32))
        target = dream_target(log_probs, top)
        self.assertFalse(target.requires_grad)
        torch.testing.assert_close(target.sum(), torch.tensor(1.0))
        torch.testing.assert_close(target[:, [1, 3]], top.values)
        torch.testing.assert_close(target[0, 0] / target[0, 2], (log_probs[0, 0] - log_probs[0, 2]).exp())
        dream_cross_entropy(logits, top).backward()
        torch.testing.assert_close(logits.grad, log_probs.detach().exp() - target)

    def test_t3_fixed_teacher_and_ema_have_expected_weights(self):
        learner = self.learner()
        fixed = FrozenTeacher(learner, tau=None)
        ema = FrozenTeacher(learner, tau=8)
        optimizer = torch.optim.Adam(learner.network.parameters(), lr=3e-5)
        inputs = torch.tensor([[2, 5, 4, 3, 2], [7, 3, 5, 9, 2]])
        start = [p.detach().clone() for p in learner.network.parameters()]
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            text_cross_entropy(learner.logits(inputs), inputs).backward()
            optimizer.step()
            before = [p.detach().clone() for p in ema.model.network.parameters()]
            ema.update()
            for old, current, target in zip(before, learner.network.parameters(), ema.model.network.parameters(), strict=True):
                torch.testing.assert_close(target, torch.lerp(old, current.detach(), 1 / 8), rtol=0, atol=0)
        for initial, current, teacher in zip(start, learner.network.parameters(), fixed.model.network.parameters(), strict=True):
            self.assertFalse(torch.equal(initial, current))
            torch.testing.assert_close(initial, teacher, rtol=0, atol=0)

    def test_t4_precomputed_matches_live(self):
        learner = self.learner()
        frozen = FrozenTeacher(learner, tau=None)
        dreams = write_dreams(learner, 4, 5, 2, torch.Generator().manual_seed(13), 2)
        _, stored = score_pool(learner, dreams, 4, 2, top_k=4)
        live_input = dreams[[3, 0]]
        live = live_targets(frozen.model, live_input, 4)
        exact = stored.select(torch.tensor([3, 0]))
        torch.testing.assert_close(live.values, exact.values, rtol=0, atol=0)
        torch.testing.assert_close(live.indices, exact.indices, rtol=0, atol=0)

    @torch.no_grad()
    def test_t7_cache_matches_full_pass(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        learner = self.learner(device=device, bf16=device == "cuda")
        tokens = torch.tensor([[5, 2, 3, 7, 2, 1], [0, 4, 2, 7, 9, 1]], device=device)
        self.assertLess(cache_distance(learner, tokens)["max_tv"], 0.01)

    @unittest.skipUnless(torch.cuda.is_available(), "FP16 matrix products with FP32 output require CUDA")
    @torch.no_grad()
    def test_compensated_sampler_projection_retains_small_activation_differences(self):
        layer = torch.nn.Linear(64, 32, device="cuda", dtype=torch.float16)
        generator = torch.Generator(device="cuda").manual_seed(17)
        layer.weight.copy_(torch.randn(32, 64, device="cuda", generator=generator) / 8)
        inputs = torch.randn(3, 5, 64, device="cuda", generator=generator)
        expected = F.linear(inputs.double(), layer.weight.double(), layer.bias.double()).float()
        projection = CompensatedLinear(layer)
        self.assertIs(projection.weight, layer.weight)
        torch.testing.assert_close(projection(inputs), expected, rtol=1e-5, atol=3e-6)
        torch.testing.assert_close(projection(inputs[:, 1:2]), expected[:, 1:2], rtol=1e-5, atol=3e-6)

    def test_t8_fixed_prefix_samples_softmax(self):
        learner = self.learner()
        with torch.no_grad():
            logits = learner.forward(torch.tensor([[0, 9, 2, 7]])).logits[0, -1]
        draws = sample_next(logits.expand(10_000, -1), torch.Generator().manual_seed(20261117))
        counts = torch.bincount(draws.flatten(), minlength=len(logits)).double()
        probabilities = F.softmax(logits.double(), dim=0)
        self.assertGreater(chisquare(counts.numpy(), (probabilities * 10_000).numpy()).pvalue, 0.01)

    def test_pdf_excludes_special_starts(self):
        learner = self.learner()
        learner.family.allowed_start = (2,)
        tokens = write_dreams(learner, 4, 5, 0, torch.Generator().manual_seed(42), 2)
        self.assertEqual(tuple(tokens.shape), (4, 6))
        self.assertTrue(torch.all(tokens[:, 0] == 2))

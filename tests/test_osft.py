from importlib.util import find_spec
import unittest

import torch

from dreaming_transformer.demand_replay import text_update
from dreaming_transformer.models import ModelFamily, load_learner
from dreaming_transformer.osft import SGD_LR, check_displacement, check_predictions, constrain, double_logits, materialize
from dreaming_transformer.parallel import Parallel


@unittest.skipUnless(find_spec("peft"), "requires the OSFT optional dependency")
class OSFTTests(unittest.TestCase):
    def test_probability_check_distinguishes_a_common_offset_from_a_prediction_change(self):
        model = load_learner(ModelFamily.create("tiny", None), Parallel(torch.device("cpu")),
                             bfloat16=False, initialization_seed=0)
        prefix = torch.tensor([[2, 5, 8, 7]])
        before = model.network(prefix, use_cache=False).logits.detach()
        accurate = double_logits(model.network, prefix)
        raw, verified, tv = check_predictions(before, before + .002, accurate, model.network, prefix)
        self.assertGreater(raw, .001)
        self.assertEqual(verified, 0)
        self.assertLess(tv, 1.e-6)
        perturbed = before.clone()
        perturbed[..., 2] += 1.
        with self.assertRaises(ValueError):
            check_predictions(before, perturbed, accurate, model.network, prefix)

    def test_two_days_of_merges_restore_vanilla_gpt2(self):
        torch.set_num_threads(2)
        family = ModelFamily.create("tiny", None)
        parallel = Parallel(torch.device("cpu"))
        model = load_learner(family, parallel, bfloat16=False, initialization_seed=0)
        reader = load_learner(family, parallel, bfloat16=False, initialization_seed=0)
        rows = torch.randint(0, 63, (4, 17), generator=torch.Generator().manual_seed(9))
        for _ in range(2):
            baseline = model.logits(rows).detach()
            constrain(model, rows[:1, :8])
            optimizer = torch.optim.SGD((p for p in model.network.parameters() if p.requires_grad), lr=SGD_LR)
            text_update(model, optimizer, rows)
            check_displacement(model)
            trained = model.logits(rows).detach()
            self.assertGreater((baseline - trained).abs().max().item(), 1.e-5)
            materialize(model, rows[:1, :8])
            reader.network.load_state_dict(model.network.state_dict(), strict=True)
            torch.testing.assert_close(reader.logits(rows), trained, rtol=0., atol=1.e-5)

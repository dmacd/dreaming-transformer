from importlib.util import find_spec
import unittest

import torch

from dreaming_transformer.demand_replay import text_update
from dreaming_transformer.models import ModelFamily, load_learner
from dreaming_transformer.osft import SGD_LR, check_displacement, constrain, materialize
from dreaming_transformer.parallel import Parallel


@unittest.skipUnless(find_spec("peft"), "requires the OSFT optional dependency")
class OSFTTests(unittest.TestCase):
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

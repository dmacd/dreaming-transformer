import unittest
from random import Random

import torch

from dreaming_transformer.demand_replay import DemandReplay, passage_losses
from dreaming_transformer.models import ModelFamily, load_learner
from dreaming_transformer.parallel import Parallel


class DemandReplayTests(unittest.TestCase):
    def test_two_references_and_joint_selection_without_required_new_rows(self):
        torch.set_num_threads(2)
        family = ModelFamily.create("tiny", None)
        device = Parallel(torch.device("cpu"))
        learner, specialist, base = [load_learner(family, device, bfloat16=False, initialization_seed=0) for _ in range(3)]
        optimizer = lambda model: torch.optim.Adam(model.network.parameters(), lr=3e-4)
        policy = DemandReplay(learner, optimizer(learner), specialist, optimizer(specialist), base, Random(0), [], [])
        rows = torch.arange(36).reshape(4, 9)
        initial = passage_losses(base, rows[:2])
        fresh_ref, old_ref = policy.admit(rows[:2])
        self.assertTrue(torch.equal(initial, old_ref))
        self.assertTrue(torch.equal(initial, passage_losses(learner, rows[:2])))
        self.assertFalse(torch.equal(fresh_ref, old_ref))
        first = policy.select_and_train(rows[:2], fresh_ref)
        self.assertEqual(first["old_candidates"], [])
        self.assertEqual(set(first["selected"]), {0, 1})
        policy.archive(rows[:2], old_ref)
        # Give unreplayed examples a large negative reducible loss, then a large positive loss.
        for shift, expected in ((100, {0, 1}), (-100, {2, 3})):
            fresh = rows[2:]
            result = policy.select_and_train(fresh, passage_losses(learner, fresh) + shift)
            self.assertEqual(set(result["old_candidates"]), {0, 1})
            self.assertEqual(set(result["selected"]), expected)
        self.assertEqual(policy.pretrained_losses, old_ref.tolist())
        self.assertTrue(torch.equal(initial, passage_losses(base, rows[:2])))

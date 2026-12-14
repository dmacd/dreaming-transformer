"""Opt-in CUDA check of FSDP mixed gradients, factual scoring, and short evaluation banks."""

from pathlib import Path
import torch

from dreaming_transformer.data import fixture_stream
from dreaming_transformer.evaluation import cross_entropy
from dreaming_transformer.facts import score_choices
from dreaming_transformer.models import ModelFamily, load_learner
from dreaming_transformer.parallel import Parallel, parallel_session
from dreaming_transformer.schedule import Event, TINY
from dreaming_transformer.trainer import Trainer, RunOptions, DayRecord
from scripts.exp345.pooled_iid import load_best, primary_seconds, save_best


if __name__ == "__main__":
    with parallel_session("cuda") as parallel:
        family = ModelFamily.create("tiny", None)
        stream = fixture_stream(TINY, family.vocab)
        opts = RunOptions("standard_replay", 0, 3e-5, 8, 0, standard_replay_ppm=2000)
        sharded = Trainer(
            load_learner(family, parallel, bfloat16=False, initialization_seed=0), stream, Path("/tmp"), opts
        )
        eager = Trainer(
            load_learner(family, Parallel(parallel.device), bfloat16=False, initialization_seed=0),
            stream,
            Path("/tmp"),
            opts,
        )
        tokens = torch.randint(family.vocab, (40, 9), generator=torch.Generator().manual_seed(12))
        for history in ((0,), tuple(range(17))):
            event = Event("text", windows=(30, 31), history=history)
            mixed, _ = sharded._mixed_update(tokens, event, DayRecord(), 1)
            expected, _ = eager._optimize_batch(
                tokens[list(event.windows + history)].to(parallel.device), None, "text", 1
            )
            assert abs(mixed - expected) < 2e-5, (mixed, expected)
            for a, b in zip(sharded.params, eager.params, strict=True):
                torch.testing.assert_close(a.grad.full_tensor(), b.grad, rtol=2e-4, atol=3e-6)
        options = [[([3, 6, 7, 8 + i], 2) for i in range(4)], [([1, 4, 5 + i], 1) for i in range(4)]]
        actual = score_choices(sharded.learner, options, batch_size=7)
        torch.testing.assert_close(actual, score_choices(eager.learner, options), rtol=1e-4, atol=5e-5)
        for n in (1, 3, 5):
            assert (
                abs(
                    cross_entropy(sharded.learner, tokens[:n], 4)
                    - cross_entropy(eager.learner, tokens[:n], 4)
                )
                < 2e-5
            )
        save_best(sharded, 2)
        reference = sharded.params[0].full_tensor().detach().clone()
        batch = tokens[parallel.local(torch.arange(4))].to(parallel.device)
        sharded._optimize_batch(batch, None, "text", 1)
        assert not torch.equal(reference, sharded.params[0].full_tensor())
        load_best(sharded, 2)
        torch.testing.assert_close(reference, sharded.params[0].full_tensor(), rtol=0, atol=0)
        assert primary_seconds(parallel, 10 + parallel.rank) == 10
        if parallel.primary:
            print(
                "FSDP matched joint gradients, distributions and short banks. The pooled checkpoint restored exact FP32 weights.",
                flush=True,
            )

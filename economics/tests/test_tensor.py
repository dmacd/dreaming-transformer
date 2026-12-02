import importlib.util
import unittest

HAS_RUNTIME=all(importlib.util.find_spec(n) is not None for n in ("torch","transformers","accelerate"))


@unittest.skipUnless(HAS_RUNTIME,"Run tensor acceptance in the pinned experiment container")
class TensorTests(unittest.TestCase):
    def test_detached_tail_clamp_is_finite(self):
        import torch
        from dreaming_transformer.objectives import Targets,dream_target,dream_cross_entropy
        logits=torch.tensor([[[90.,-90.,-90.]]],requires_grad=True)
        targets=Targets(torch.tensor([[[.6]]]),torch.tensor([[[0]]],dtype=torch.int32))
        result=dream_target(logits.log_softmax(-1),targets)
        self.assertTrue(torch.isfinite(result).all())
        self.assertGreaterEqual(result.min().item(),0.)
        dream_cross_entropy(logits,targets).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_header_padding_and_causal_retrieval(self):
        from economics.methods import Retrieval,Setting
        from economics.protocol import Arrival,Query
        from economics.runtime import raw_windows
        class Tokenizer:
            def encode(self,text,**kw):
                return list(text.encode())
            def decode(self,tokens):
                return bytes(tokens).decode()
        tok=Tokenizer()
        one=Arrival("W",1,"quiet past fact "*45)
        two=Arrival("W",2,"future exclusively visible later")
        windows=raw_windows(one,tok)
        self.assertEqual([t for e in windows for t in e.labels if t!=-100],list(one.text.encode()))
        self.assertTrue(all(e.tokens[:len(one.header)]==tuple(one.header.encode()) for e in windows))
        index=Retrieval(Setting("retrieval",passage=32,evidence=192))
        index.ingest(one,tok)
        q=Query("W",1,"Where is the future?")
        prior=index.context(q,tok)
        index.ingest(two,tok)
        self.assertEqual(index.context(q,tok),prior)
        self.assertNotIn("future",prior)

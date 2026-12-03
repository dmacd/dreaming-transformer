"""Match teacher forward shapes and verify fixed-target lifetime and response-only projection."""
from pathlib import Path
from statistics import median
import time
import torch
import torch.nn.functional as F

from dreaming_transformer.dreams import live_targets
from dreaming_transformer.objectives import dream_cross_entropy
from economics.accounting import Ledger
from economics.methods import Setting
from economics.protocol import read_json,save_json
from economics.runtime import amp
from .model import base_model,supervised_step
from .policy import TracePolicy
from .stream import Stream

ROOT=Path("/results")


def elapsed(fn):
    torch.cuda.synchronize()
    tick=time.perf_counter()
    result=fn()
    torch.cuda.synchronize()
    return result,time.perf_counter()-tick


def main():
    precision=read_json(ROOT/"preflight/dt.json")["writer_precision"]
    pol=TracePolicy(Setting("dt"),43,Ledger(ROOT,"parity"),precision)
    stream=Stream()
    rows=stream.train["FOMC"][:8]
    pool=pol._dreams(1,8)
    ids,cached=pool
    stamp=(cached.indices.clone(),cached.values.clone())
    def live():
        t=live_targets(pol.causal,ids,32)
        return dream_cross_entropy(pol.causal.logits(ids),t)
    def hit():
        return dream_cross_entropy(pol.causal.logits(ids),cached)
    with torch.no_grad():
        v,w=live(),hit()
        torch.testing.assert_close(v,w,atol=0,rtol=0)
        dt,ct=[],[]
        for i in range(6):
            calls=((live,dt),(hit,ct)) if i%2==0 else ((hit,ct),(live,dt))
            for fn,output in calls:
                _,seconds=elapsed(fn);output.append(seconds)
    items=[pol.fmt.training(r) for r in rows[:2]]
    width=max(len(x.tokens) for x in items)
    tok=torch.tensor([e.tokens+(pol.tok.pad_token_id,)*(width-len(e.tokens)) for e in items],device="cuda")
    lab=torch.tensor([e.labels+(-100,)*(width-len(e.labels)) for e in items],device="cuda")
    with torch.no_grad(),amp():
        ref=pol.model(tok,labels=lab,use_cache=False).loss
        model=base_model(pol.model)
        b,p=torch.where(lab[:,1:]!=-100)
        hidden=model.model(tok,use_cache=False).last_hidden_state
        sparse=F.cross_entropy(model.lm_head(hidden[b,p]).float(),lab[b,p+1])
    # Slightly different GEMM shapes under BF16 can round logits differently.
    loss_error=float((sparse-ref).abs().item())
    if loss_error>.02:
        raise ValueError(f"Sparse response projection loss differs by {loss_error}")
    supervised_step(pol,items,"current_training")
    updated=live_targets(pol.causal,ids,32)
    assert torch.equal(stamp[0],cached.indices) and torch.equal(stamp[1],cached.values)
    assert not cached.values.requires_grad
    if torch.equal(updated.indices,cached.indices) and torch.equal(updated.values,cached.values):
        raise ValueError("The supervised step did not move the teacher at arrival rollover")
    save_json(ROOT/"preflight/dt-shape-parity.json",dict(batch=list(ids.shape),top_k=32,cached_predictions=cached.values.numel(),
              both_loss=float(w),cache_seconds=ct,live_seconds=dt,cache_median=median(ct),live_median=median(dt),
              sparse_dense_loss_difference=loss_error,anchor_immutable=True,next_teacher_changed=True,writer=precision))


if __name__=="__main__":
    main()

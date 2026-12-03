"""Interrupt after one labeled arrival and verify the next update and predictions after restore."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import gc
import sys
import torch

from dreaming_transformer.parallel import Parallel
from economics.accounting import Ledger
from economics.methods import Setting
from economics.protocol import read_json,save_json
from economics.trial import save_boundary,restore_boundary
from .policy import TracePolicy
from .stream import Stream

ROOT=Path("/results")


def run(family):
    stream=Stream()
    rows=stream.train["FOMC"][:16]
    prompts=[r["prompt"] for r in stream.train["FOMC"][16:20]]
    cfg=Setting(family,written_ratio=.8,practice_ratio=.8,replay_ratio=.5,rank=.5)
    precision=read_json(ROOT/"preflight/dt.json")["writer_precision"] if family=="dt" else "bf16"
    par=Parallel(torch.device("cuda"))
    def fresh():
        torch.manual_seed(29)
        return TracePolicy(cfg,29,Ledger(ROOT,"resume-"+family),precision)
    def advance(p):
        p.ledger.rows.clear()
        trace=p.ingest_examples(2,rows[8:])
        preds=p.answers(prompts,"deployed")
        names=[(e["arrival"],e["component"],e["ledger"]) for e in p.ledger.rows]
        return dict(trace=trace,predictions=preds,credits=p.credit.copy(),exposures=dict(p.exposures),events=names)
    with TemporaryDirectory(dir=ROOT,prefix="resume-test-") as tmp:
        dest=Path(tmp)
        pol=fresh()
        pol.ingest_examples(1,rows[:8])
        save_boundary(dest,pol,1,{"campaign":"trace-resume","family":family},par)
        first=advance(pol)
        del pol
        gc.collect()
        torch.cuda.empty_cache()
        pol=fresh()
        assert restore_boundary(dest,pol,{"campaign":"trace-resume","family":family},par)==1
        if pol.index is not None:
            pol.index.rebuild()
        pol.publish_reader()
        second=advance(pol)
        if first!=second:
            raise ValueError([k for k in first if first[k]!=second[k]])
    save_json(ROOT/"preflight"/f"resume-{family}.json",dict(status="passed",events=len(first["events"]),
              predictions=first["predictions"],credits=first["credits"],trace=first["trace"]))


if __name__=="__main__":
    run(sys.argv[1])


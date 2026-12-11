"""Manually invoked production-checkpoint regression on a small synthetic causal stream."""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

from dreaming_transformer.parallel import Parallel
from .accounting import Ledger
from .evaluate import lines
from .methods import Policy,Setting
from .protocol import Arrival,AuditWorld,Question,read_json,save_json
from .trial import ROOT,execute


def main():
    family=sys.argv[1]
    case=Setting(family,written_ratio=2.,practice_ratio=2.,replay_ratio=1.)
    key="resume-fixture"
    w=AuditWorld(key,tuple(Arrival(key,i+1,("A moved to the garden. B visited the park. "*12))
                              for i in range(3)),
                 tuple(Question(str(i),f"Where is traveller {i}?","tracking",(("garden",),)*3) for i in range(16)),
                 ((),(),()))
    identity=dict(setting=asdict(case),test="resume-3")
    precision=read_json(ROOT/"preflight/gpt2/dt.json")["writer_precision"]
    p=Parallel(torch.device("cuda"))
    def run(dest,limit):
        dest.mkdir(exist_ok=True)
        model=Policy(case,"gpt2",17,ROOT/"gpt2/warm",Ledger(ROOT,"resume-test"),precision)
        execute(dest,model,w,17,limit,identity,p,publish_at=())
        digest=sha256()
        for param in model.model.parameters():
            digest.update(param.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()
    with TemporaryDirectory(prefix="resume-check-",dir=ROOT) as scratch:
        direct=Path(scratch)/"direct"
        resumed=Path(scratch)/"resumed"
        full=run(direct,3)
        run(resumed,1)
        restored=run(resumed,3)
        if full!=restored:
            raise AssertionError("Uninterrupted and restored weights differ")
        totals=[]
        for dest in (direct,resumed):
            fields=[]
            for t in (1,2,3):
                folder=dest/f"stage-{t:03d}"
                fields.append((list(lines(folder/"predictions.jsonl")),read_json(folder/"batch-trace.json"),
                              [(r["ledger"],r["component"],r["arithmetic"]) for r in read_json(folder/"cost.json")]))
            totals.append(fields)
        if totals[0]!=totals[1]:
            raise AssertionError("Resume changed predictions, presentation order or logical cost counters")
    save_json(ROOT/"acceptance"/f"resume-{family}.json",dict(status="passed",family=family,stages=3,
              prediction_rows=sum(len(r[0]) for r in totals[0]),state_sha256=full,
              checks=["raw outputs","weights","all ordered batches","arithmetic work","no duplicated cost events"]))


if __name__=="__main__":
    main()

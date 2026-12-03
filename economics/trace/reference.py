"""Measure source-only learning and time full-length TRACE responses."""
from dataclasses import asdict
from pathlib import Path
import sys
import time

import torch

from economics.accounting import Ledger
from economics.methods import Policy, Setting
from economics.protocol import save_json
from .model import Format, generate, supervised_step
from .stream import SOURCES, VISITS, Stream

ROOT = Path("/results")


def audit(policy, fmt, groups, size=32):
    preds = []
    for start in range(0,len(groups),size):
        group = groups[start:start+size]
        with policy.ledger.component("reference_generation","reference") as event:
            texts, lengths, shape = generate(policy.model,fmt,[fmt.prompt(x.prompt) for x in group])
            event.update(shape=shape,arithmetic=policy.math.generation(shape))
        preds.extend(dict(id=q.id,text=t,tokens=n) for q,t,n in zip(group,texts,lengths))
    return preds


def run(source, split, seed, lr):
    stream = Stream(split=split)
    visits = [v for v in stream.schedule(seed) if v.source==source]
    path = ROOT/"references"/split/str(seed)/str(lr)/source
    if (path/"complete.json").exists():
        return
    path.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    ledger = Ledger(ROOT, f"ref-{split}-{seed}-{source}-{lr}")
    policy = Policy(Setting("replay",lr=lr,replay_ratio=0), "qwen", seed, None, ledger)
    fmt = Format(policy.tok)
    if not (path/"v0.json").exists():
        save_json(path/"v0.json",audit(policy,fmt,stream.panels[source]))
    print("baseline completed",source,flush=True)
    start=time.monotonic()
    for v in visits:
        ledger.stage=v.stage
        rows=[stream.train[source][i] for i in v.rows]
        samples=[fmt.training(r) for r in rows]
        for i in range(0,len(samples),4):
            supervised_step(policy,samples[i:i+4],"reference_update")
        if v.visit in VISITS:
            pred=audit(policy,fmt,stream.panels[source])
            save_json(path/f"v{v.visit}.json",pred)
        if v.visit == 1:
            save_json(path/"coverage.json",[fmt.lengths(r) for r in stream.train[source]])
        save_json(path/"progress.json",dict(visit=v.visit,stage=v.stage,seconds=time.monotonic()-start))
        print("completed",source,v.visit,round(time.monotonic()-start,1),flush=True)
    save_json(path/"complete.json",dict(source=source,seed=seed,lr=lr,split=split,visits=list(map(asdict,visits)),
              costs=ledger.rows,peak_bytes=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    source, split, seed, lr=sys.argv[1:]
    run(source,split,int(seed),float(lr))


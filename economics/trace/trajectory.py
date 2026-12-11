"""Resumable TRACE trajectories with exactly 32 measured deployed answers per arrival."""
from dataclasses import asdict
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys
import time

import torch

from dreaming_transformer.checkpoints import run_lock
from dreaming_transformer.parallel import Parallel
from economics.accounting import Ledger
from economics.protocol import read_json, save_json
from economics.trial import restore_boundary, save_boundary
from .policy import TracePolicy
from .settings import setting
from .stream import ARCHIVE_SHA, ARRIVALS, Stream

ROOT=Path("/results")


def write_stage(path,data):
    tmp=path.with_suffix(".partial")
    with gzip.open(tmp,"wt",encoding="utf8",compresslevel=3) as f:
        json.dump(data,f,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    tmp.replace(path)


def read_stage(path):
    with gzip.open(path,"rt",encoding="utf8") as f:
        return json.load(f)


def questions(policy,requests,role,size):
    records=[]
    for i in range(0,len(requests),size):
        rr=requests[i:i+size]
        answers=policy.answers([q.prompt for _,q in rr],role)
        records.extend(dict(source=s,id=q.id,text=text,tokens=n) for (s,q),(text,n) in zip(rr,answers))
    return records


def run(phase,family,number,seed,through):
    split="test" if phase=="confirmation" else "eval"
    if not 1<=through<=ARRIVALS:
        raise ValueError(through)
    if phase=="confirmation":
        freeze=read_json(ROOT/"frozen.json")
        if freeze["selected"][family]!=number or seed not in (101,202):
            raise ValueError("Confirmation policy or seed differs from the frozen manifest")
    stream=Stream(split=split)
    schedule=stream.schedule(seed)
    config=setting(family,number)
    path=ROOT/"trajectories"/phase/f"{family}-{number}"/str(seed)
    path.mkdir(parents=True,exist_ok=True)
    precision=read_json(ROOT/"preflight/dt.json")["writer_precision"] if family=="dt" else "bf16"
    release={f:sha256((Path(__file__).parent/f).read_bytes()).hexdigest()
             for f in ("model.py","policy.py","settings.py","stream.py","trajectory.py")}
    identity=dict(archive=ARCHIVE_SHA,release=release,family=asdict(config),number=number,seed=seed,
                  split=split,precision=precision,protocol="trace-001-50")
    parallel=Parallel(torch.device("cuda"))
    with run_lock(path,parallel):
        status=path/"committed.json"
        if status.exists() and read_json(status)["identity"]!=identity:
            raise ValueError("Existing trajectory belongs to a different release")
        if status.exists() and read_json(status)["stage"]>=through:
            return
        torch.manual_seed(seed)
        ledger=Ledger(ROOT,f"{phase}/{family}-{number}/{seed}")
        policy=TracePolicy(config,seed,ledger,precision)
        last=restore_boundary(path,policy,identity,parallel)
        if last:
            if policy.index is not None:
                policy.index.rebuild()
            policy.publish_reader()
            ledger.rows.clear()
        else:
            save_json(path/"start.json",dict(identity=identity,events=ledger.rows,
                      baseline="common frozen Qwen predictions measured by the source-only reference at visit 0",
                      schedule=[asdict(v) for v in schedule]))
            ledger.rows.clear()
        for stage in range(last+1,through+1):
            tick=time.monotonic()
            visit=schedule[stage-1]
            trace=policy.ingest_examples(stage,[stream.train[visit.source][i] for i in visit.rows])
            service=questions(policy,stream.deployed(schedule,stage,seed),"deployed",8)
            panels=stream.audits(schedule,stage)
            pred=[]
            for s,groups in panels.items():
                pred.extend(questions(policy,[(s,q) for q in groups],"audit",32))
            data=dict(stage=stage,source=visit.source,visit=visit.visit,rows=visit.rows,trace=trace,
                      service=service,audits=pred,events=ledger.rows,seconds=time.monotonic()-tick,
                      peak_bytes=torch.cuda.max_memory_allocated())
            write_stage(path/f"stage-{stage:02d}.json.gz",data)
            ledger.rows.clear()
            if stage in {2,8,16,24,32,40,48,50,through}:
                save_boundary(path,policy,stage,identity,parallel)
                save_json(status,dict(stage=stage,identity=identity))
            print(phase,family,number,seed,stage,"of",through,round(time.monotonic()-tick,2),"s",flush=True)


if __name__=="__main__":
    phase,family,number,seed,through=sys.argv[1:]
    run(phase,family,int(number),int(seed),int(through))


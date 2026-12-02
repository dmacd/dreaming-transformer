"""Run one frozen policy trajectory, keeping operational service and scientific audits separate."""

from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

from dreaming_transformer.checkpoints import Checkpoints, run_lock, write_json
from dreaming_transformer.parallel import Parallel
from .accounting import Ledger
from .methods import Policy, Setting
from .protocol import (CAMPAIGN, CUTOFFS, Query, cohort, extract, load_worlds, operational, read_json, save_json)
from .runtime import progress

ROOT = Path("/results")


def requests_at(world, stage):
    native = [("native",q,stage) for q in world.questions]
    historical = [("historical",q,u) for u in CUTOFFS if u <= stage for q in world.questions if q.known(u)]
    return native + historical


def answer_stage(policy, world, stage: int, seed: int, out) -> None:
    """Serve the prescribed queries, then score the immutable policy with no correctness feedback."""
    served = {}
    def predict(batch, purpose):
        return policy.predict([Query(world.key,u,q.text) for _,q,u in batch], purpose)
    def record(role,q,u,raw,origin):
        answer = extract(raw)
        row = dict(world=world.key,question_id=q.key,question_type=q.kind,stage=stage,cutoff=u,role=role,
                   raw=raw,normalized=answer,correct=answer in q.accepted(u),origin=origin)
        print(json.dumps(row),file=out)
    work = operational(world,stage,seed)
    for i in range(0,len(work),8):
        batch = work[i:i+8]
        for (role,q,u),raw in zip(batch,predict(batch,"deployed"),strict=True):
            record("operational-"+role,q,u,raw,"prescribed")
            served[q.key,u] = raw
    audit = requests_at(world,stage)
    pending = {}
    for role,q,u in audit:
        if (q.key,u) not in served:
            pending[q.key,u] = (role,q,u)
    fresh = list(pending.values())
    # All four policies have read-only inference. Greedy decoding creates only a call-local KV cache.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        for i in range(0,len(fresh),8):
            batch = fresh[i:i+8]
            for (_,q,u),raw in zip(batch,predict(batch,"audit"),strict=True):
                served[q.key,u] = raw
    for role,q,u in audit:
        record(role,q,u,served[q.key,u],"external-audit" if (q.key,u) in pending else "prescribed")


def save_boundary(directory, policy, stage, identity, parallel):
    """Publish method side state and the original library's atomic checkpoint as one restart boundary."""
    side = dict(stage=stage,identity=identity,credit=policy.credit,
                archive=[[s,i,list(e.tokens),list(e.labels)] for s,i,e in policy.archive],
                exposures=[[s,i,n] for (s,i),n in policy.exposures.items()],
                index=[] if not policy.index else [[p.cutoff,p.offset,list(p.tokens),dict(p.words)] for p in policy.index.passages],
                world=policy.index.world if policy.index else None)
    if policy.opt is None:
        write_json(directory/"retrieval-state.json",side)
    else:
        Checkpoints(directory,parallel).save(policy.model,policy.opt,None,dict(records=[dict(night=stage)],side=side))


def restore_boundary(directory, policy, identity, parallel) -> int:
    """Restore the most recently committed arrival, including fractional resource credits."""
    from .methods import Passage
    from .runtime import Example
    if (directory/"retrieval-state.json").exists():
        side = read_json(directory/"retrieval-state.json")
    elif (directory/"checkpoints/latest.json").exists():
        side = Checkpoints(directory,parallel).restore(policy.model,policy.opt,None)["side"]
    else:
        return 0
    if side["identity"] != identity:
        raise ValueError("Cannot resume a trajectory with different data, seed, release or policy")
    policy.credit = side["credit"]
    policy.archive = [(s,i,Example(tuple(x),tuple(y))) for s,i,x,y in side["archive"]]
    policy.exposures = Counter({(s,i):n for s,i,n in side["exposures"]})
    if policy.index is not None:
        policy.index.world=side["world"]
        policy.index.passages=[Passage(s,i,tuple(tokens),Counter(ws)) for s,i,tokens,ws in side["index"]]
    return side["stage"]


def execute(directory, policy, world, seed, through, identity, parallel, publish_at=CUTOFFS):
    ledger = policy.ledger
    start = time.monotonic()
    last = restore_boundary(directory,policy,identity,parallel)
    if last==0:
        save_json(directory/"initial-cost.json",ledger.rows)
    ledger.rows.clear()
    for stage in range(last+1,through+1):
        path = directory / f"stage-{stage:03d}"
        path.mkdir(exist_ok=True)
        policy.ingest(world.arrivals[stage-1])
        with (path/"predictions.partial").open("w",buffering=1) as out:
            answer_stage(policy,world,stage,seed,out)
        (path/"predictions.partial").replace(path/"predictions.jsonl")
        save_json(path/"cost.json",ledger.rows)
        save_json(path/"batch-trace.json",policy.traces[-1] if policy.traces else dict(arrival=stage))
        policy.traces.clear()
        ledger.rows.clear()
        if stage in publish_at or stage==through:
            tick = time.monotonic()
            save_boundary(directory,policy,stage,identity,parallel)
            save_json(path/"benchmark-checkpoint.json",dict(seconds=time.monotonic()-tick,ledger="audit"))
        if stage in CUTOFFS or stage==through:
            progress(f"{policy.cfg.family} {world.key}",stage,through,start)
    save_json(directory/"completed-prefix.json",dict(through=max(last,through),identity=identity))


def main() -> None:
    mode, name, wkey, seed, through, run_key, setting_json = sys.argv[1:]
    seed, through = int(seed), int(through)
    if not all(part.replace("-","").replace("_","").isalnum() for part in (run_key,name,wkey)):
        raise ValueError("Invalid trial identifier")
    worlds,manifest=load_worlds(Path("/inputs/oaks-babi.json"))
    if mode not in ("preparation","tuning","confirmation") or wkey not in manifest["splits"][mode]:
        raise ValueError("World and phase mismatch")
    cfg = Setting(**json.loads(setting_json))
    if mode!="preparation":
        freeze = read_json(ROOT/"protocol-freeze.json")
        if not freeze["qualified"] or name!=freeze["model"] or through>freeze["horizon"]:
            raise ValueError("The requested campaign has no qualified frozen protocol")
        if mode=="confirmation":
            selection=read_json(ROOT/"policy-freeze.json")
            if selection["selected"][cfg.family]["setting"] != asdict(cfg):
                raise ValueError("Confirmation requires the selected development policy")
    directory=ROOT/"trajectories"/mode/run_key/wkey
    parallel = Parallel(torch.device("cuda"))
    with run_lock(directory,parallel):
        smoke=read_json(ROOT/"preflight"/name/"dt.json") if cfg.family=="dt" else {}
        checkpoint=ROOT/name/"warm"
        precision=smoke.get("writer_precision","bf16")
        identity=dict(model=name,seed=seed,setting=asdict(cfg),world=wkey,
                      release=hashlib.sha256((Path(__file__).parent/"methods.py").read_bytes()).hexdigest(),
                      raw_sha256=manifest["raw_sha256"],writer_precision=precision,
                      warm=read_json(checkpoint/"complete.json"))
        policy=Policy(cfg,name,seed,checkpoint,Ledger(ROOT,run_key),precision)
        execute(directory,policy,worlds[wkey],seed,through,identity,parallel)


if __name__=="__main__":
    main()

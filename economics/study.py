"""Orchestrate the campaign's measured capacity gate, bounded family search, and sealed confirmation."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import heapq
import itertools
import json
from pathlib import Path
from statistics import mean
import sys
import time

from .cluster import PROJECT, RESULTS, pool, run_job
from .evaluate import reference_tables
from .protocol import CUTOFFS, START, load_worlds, read_json, save_json


def settings(family):
    # Keep pure-host orchestration independent of the PyTorch container.
    default=dict(family=family,passes=1,lr=3e-5,written_ratio=1.,practice_ratio=1.,final_fraction=.5,
                 replay_ratio=.5,recency=False,rank=.5,passage=128,evidence=512,recent_only=False)
    if family=="dt":
        variants=[dict(written_ratio=.25,practice_ratio=.25,final_fraction=0),
                  dict(passes=3,written_ratio=1.68,practice_ratio=1.2,final_fraction=.58),
                  dict(passes=8,written_ratio=4.,practice_ratio=4.,lr=1e-4,final_fraction=1.),
                  dict(passes=2,written_ratio=.25,practice_ratio=1.),dict(passes=3,written_ratio=1.,practice_ratio=.25),
                  dict(written_ratio=2.,practice_ratio=2.,final_fraction=1.),
                  dict(passes=2,lr=1e-5,practice_ratio=2.),dict(passes=3,lr=1e-4,final_fraction=0)]
    elif family=="replay":
        variants=[dict(replay_ratio=0),dict(passes=3,replay_ratio=2.),dict(passes=8,replay_ratio=4.,lr=1e-4),
                  dict(replay_ratio=.125),dict(replay_ratio=.5,recency=True),dict(passes=2,replay_ratio=1.),
                  dict(passes=3,replay_ratio=.125,lr=1e-5,recency=True),dict(passes=2,replay_ratio=1.,lr=1e-4,recency=True)]
    elif family=="osft":
        variants=[dict(rank=.25,lr=.001),dict(rank=.5,passes=3,lr=.003),dict(rank=.75,passes=8,lr=.01),
                  dict(rank=.75,lr=.001),dict(rank=.5,passes=2,lr=.01),dict(rank=.25,passes=3,lr=.003),
                  dict(rank=.5,passes=3,lr=.0001),dict(rank=.75,passes=2,lr=.003)]
    else:
        variants=[dict(recent_only=True,evidence=128),dict(passage=128,evidence=896),dict(passage=64,evidence=896),
                  dict(passage=256,evidence=896),dict(passage=64,evidence=256),dict(passage=128,evidence=384,recency=True),
                  dict(passage=256,evidence=512,recency=True),dict(recent_only=True,evidence=896)]
    return [default | v for v in variants]


FAMILIES=("dt","replay","osft","retrieval")


def trial_job(mode,name,w,seed,rung,key,setting):
    label=f"{mode}-{name}-{key}-{w}-{rung}"
    return label,"economics.trial",mode,name,w,seed,rung,key,json.dumps(setting,sort_keys=True)


def makespan(durations, workers=8):
    slots=[0.]*workers
    for duration in sorted(durations,reverse=True):
        end=heapq.heappop(slots)
        heapq.heappush(slots,end+duration)
    return max(slots)


def pilot(name,worlds,manifest,horizon,families=FAMILIES):
    world=manifest["splits"]["preparation"][0]
    key_for=lambda family: f"pilot-{name}-{family}"+(f"-{horizon}" if horizon!=32 else "")
    jobs=[trial_job("preparation",name,world,37,horizon,key_for(f),settings(f)[1]) for f in families]
    result=pool(jobs,90)
    path=RESULTS/name/f"pilot-{horizon}.json"
    if path.exists() and set(families)!=set(FAMILIES):
        result += [r for r in read_json(path) if not any(f"-pilot-{name}-{f}-" in r["label"] for f in families)]
    save_json(RESULTS/name/f"pilot-{horizon}.json",result)
    return result


def freeze(name,worlds,manifest):
    assessment=reference_tables(RESULTS,name,worlds,manifest["splits"]["tuning"])
    save_json(RESULTS/name/"qualification.json",assessment)
    if not assessment["qualifies"]:
        value=dict(qualified=False,model=name,reason="development model qualification failed",time=time.time())
        save_json(RESULTS/"protocol-freeze.json",value)
        return value
    for h in (32,16):
        path=RESULTS/name/f"pilot-{h}.json"
        records=read_json(path) if path.exists() else pilot(name,worlds,manifest,h)
        if any(r["status"]!="complete" for r in records):
            continue
        raw=reference_tables(RESULTS,name,worlds,manifest["splits"]["tuning"],h)
        if not raw["qualifies"]:
            continue
        lr,passes=raw["selected"]["recipe"].split("/")
        fits=[]
        for c in (c for c in CUTOFFS if c<=h):
            costs=[read_json(RESULTS/name/w/f"prefix-{c:02d}-lr-{float(lr):g}"/"complete.json")["seconds"]
                   for w in manifest["splits"]["tuning"]]
            fits.extend([max(costs)*1.35+12]*2)
        reader=max(read_json(RESULTS/name/w/"reader/complete.json")["seconds"] for w in manifest["splits"]["tuning"])
        costs=[r["seconds"] for r in records]
        schedule=makespan([t*1.35+12 for t in costs for _ in range(2)]+fits+[reader*1.35+12]*2)
        if schedule<=75*60 and max(costs)*8<=5*3600:
            value=dict(qualified=True,model=name,horizon=h,cutoffs=[c for c in CUTOFFS if c<=h],
                       recipe=raw["selected"]["recipe"],reference_seconds_high=fits,trial_seconds=costs,
                       projected_confirmation_seconds_high=schedule,time=time.time(),split=manifest["splits"],
                       bounds=dict(P=.90,F=.05),queries_per_arrival=32)
            save_json(RESULTS/"protocol-freeze.json",value)
            return value
    value=dict(qualified=False,model=name,reason="neither common horizon fits measured complete workload",time=time.time())
    save_json(RESULTS/"protocol-freeze.json",value)
    return value


def candidate_order(result):
    finals=[r["final"] for r in result]
    feasible=all(r["feasible"] for r in finals)
    unresolved=any(r["unresolved"] for r in finals)
    plasticity=min((r["P"] for r in finals if r["P"] is not None),default=-1.)
    forgetting=max(r["F"] for r in finals)
    floor=min((r["retention_floor_margin"] for r in finals if r["retention_floor_margin"] is not None),default=0.)
    cost=sum(r["online_inclusive_fpe"] for r in finals)
    violation=max(0.,.90-plasticity,forgetting-.05,-floor)
    return (not feasible,unresolved,violation,cost)


def search_family(family,index,freeze_info,worlds,split):
    from .performance import performance
    name,h=freeze_info["model"],freeze_info["horizon"]
    dest=RESULTS/"search"/family
    dest.mkdir(parents=True,exist_ok=True)
    configs=settings(family)
    # Subtract method-specific engineering, failed smokes and complete workload pilots.
    previous=[read_json(p) for p in (RESULTS/"jobs").glob("*.json")]
    prior=sum(r["seconds"] for r in previous if r["label"].startswith(("smoke-","preparation-","tuning-")) and
              (r["label"].endswith("-"+family) or "-"+family+"-" in r["label"]))
    allowed=max(0.,5*3600-prior)
    limits=min(START+240*60,time.time()+max(0.,allowed/2-5))
    def lane(i):
        rows=[]
        for number in range(i,len(configs),2):
            cfg=configs[number]
            key=f"{name}-{family}-{number:02d}"
            for rung in (r for r in (4,8,16,32) if r<=h):
                if time.time()>=limits:
                    break
                records=[run_job(2*index+i,trial_job("tuning",name,w,seed,rung,key,cfg),limits)
                         for seed,w in enumerate(split,11)]
                row=dict(setting=cfg,key=key,rung=rung,attempts=records)
                if all(rec["status"]=="complete" for rec in records):
                    metrics=[performance(RESULTS/"trajectories"/"tuning"/key/w,worlds[w],
                                         RESULTS/name,freeze_info["recipe"],rung) for w in split]
                    row["order"]=candidate_order(metrics)
                    row["finals"]=[r["final"] for r in metrics]
                rows.append(row)
                save_json(dest/f"lane-{i}.json",rows)
                if "order" not in row:
                    break
                # Keep near-threshold candidates and the two endpoint settings at every rung.
                if number>=2 and rung<h and not row["order"][1] and row["order"][2]>.30:
                    row["prune_reason"]="registered bound missed by more than .30 on development"
                    save_json(dest/f"lane-{i}.json",rows)
                    break
        return rows
    with ThreadPoolExecutor(max_workers=2) as ex:
        rows=[r for batch in ex.map(lane,(0,1)) for r in batch]
    finals=[r for r in rows if "order" in r and r["rung"]==h]
    if not finals:
        return None
    # Refine a dominant measured expenditure near the best feasible resource setting.
    best=min(finals,key=lambda r:r["order"])
    cfg=best["setting"].copy()
    if family=="dt":
        component=best["finals"][0]["components"]
        knob="practice_ratio" if component.get("interleaved_dream_training",0)+component.get("final_consolidation",0)>=component.get("dream_writing",0) else "written_ratio"
        cfg[knob]*=.75
    elif family=="replay":
        cfg["replay_ratio"]*=.75
    elif family=="osft":
        cfg["rank"]=min(.9,cfg["rank"]+.125)
    else:
        cfg["evidence"]=max(32,3*cfg["evidence"]//4)
    if cfg!=best["setting"] and time.time()<limits:
        key=f"{name}-{family}-refine"
        records=pool_local_pair(index,[trial_job("tuning",name,w,seed,h,key,cfg) for seed,w in enumerate(split,11)],limits)
        if all(r["status"]=="complete" for r in records):
            result=[performance(RESULTS/"trajectories"/"tuning"/key/w,worlds[w],RESULTS/name,freeze_info["recipe"],h) for w in split]
            finals.append(dict(key=key,setting=cfg,rung=h,order=candidate_order(result),finals=[r["final"] for r in result]))
        save_json(dest/"refinement.json",dict(setting=cfg,attempts=records))
    # Compare complete policies on the worst development-world competence and summed worker cost.
    eligible=[r for r in finals if all(f["P"] is not None and not f["unresolved"] for f in r["finals"])]
    axes={r["key"]:(r["order"][-1],-min(f["P"] for f in r["finals"]),max(f["F"] for f in r["finals"]))
          for r in eligible}
    frontier=[key for key,x in axes.items() if not any(other!=key and all(a<=b for a,b in zip(y,x))
              and any(a<b for a,b in zip(y,x)) for other,y in axes.items())]
    save_json(dest/"pareto.json",dict(axes=["summed_cost","negative_worst_acquisition","worst_forgetting"],
              candidates=axes,nondominated=frontier))
    save_json(dest/"finalists.json",finals)
    return min(finals,key=lambda r:r["order"])


def pool_local_pair(index,jobs,limit):
    with ThreadPoolExecutor(max_workers=2) as ex:
        fut=[ex.submit(run_job,2*index+i,j,limit) for i,j in enumerate(jobs)]
        return [f.result() for f in fut]


def main():
    phase,name=sys.argv[1:3]
    worlds,manifest=load_worlds(PROJECT/"inputs/oaks-babi.json")
    if phase=="pilot":
        pilot(name,worlds,manifest,int(sys.argv[3]),sys.argv[4:] or FAMILIES)
        return
    if phase=="freeze":
        print(freeze(name,worlds,manifest),flush=True)
        return
    frozen=read_json(RESULTS/"protocol-freeze.json")
    if not frozen["qualified"] or frozen["model"]!=name:
        raise ValueError("Campaign qualification did not authorize scientific search or confirmation")
    if phase=="search":
        with ThreadPoolExecutor(max_workers=4) as ex:
            tasks={f:ex.submit(search_family,f,i,frozen,worlds,manifest["splits"]["tuning"]) for i,f in enumerate(FAMILIES)}
            selected={f:x.result() for f,x in tasks.items()}
        save_json(RESULTS/"policy-freeze.json",dict(time=time.time(),selected={f:s for f,s in selected.items() if s}))
    elif phase=="confirm":
        selection=read_json(RESULTS/"policy-freeze.json")["selected"]
        jobs=[]
        for w,seed in zip(manifest["splits"]["confirmation"],(101,202),strict=True):
            jobs.append((f"final-reader-{w}","economics.confirm_reference",name,w,"reader"))
            for u in frozen["cutoffs"]:
                jobs.append((f"final-ref-{w}-{u}","economics.confirm_reference",name,w,u))
            jobs += [trial_job("confirmation",name,w,seed,frozen["horizon"],v["key"],v["setting"]) for v in selection.values()]
        result=pool(jobs,315)
        save_json(RESULTS/"confirmation-jobs.json",result)
    else:
        raise ValueError(phase)


if __name__=="__main__":
    main()

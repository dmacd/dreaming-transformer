"""Project both confirmation schedules using complete measured eight-arrival workloads."""
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
from statistics import mean

from economics.protocol import read_json
from .stream import CONFIRM, DEV_SEED, SOURCES, Stream

def quantile(vals,p):
    if not vals:
        raise ValueError("Cannot project an unmeasured component")
    s=sorted(vals)
    return s[math.ceil((len(s)-1)*p)]


def end_of_queue(durations,workers=8):
    queues=[0.]*workers
    for x in sorted(durations,reverse=True):
        j=queues.index(min(queues));queues[j]+=x
    return max(queues)


def estimate(results,archive,now,deadline):
    stream=Stream(archive,"eval")
    dev=stream.schedule(DEV_SEED)
    attempts=[read_json(f) for f in (results/"jobs").glob("*.json")]
    ref_times={s:max(r["seconds"] for r in attempts if r["status"]=="complete" and
                     r["label"].startswith(f"ref-{s}-eval-")) for s in SOURCES}
    # Test panel counts are public split metadata. No held-out responses enter timing.
    registry=read_json(Path(__file__).with_name("campaign.json"))
    test_sizes={s:registry["counts"][s]["test"] for s in SOURCES}
    refs={s:ref_times[s]*max(1,test_sizes[s]/len(stream.panels[s])) for s in SOURCES}
    reference_seconds=1.30*end_of_queue([t*1.25 for t in refs.values() for _ in CONFIRM])+120
    profiles={}
    charges=defaultdict(float)
    for f in ("dt","replay","osft","retrieval"):
        for c in (0,1):
            directory=results/"trajectories"/"development"/f"{f}-{c}"/str(DEV_SEED)
            samples=defaultdict(list)
            updates={}
            service=[]
            internal=0.
            for t in range(1,9):
                with gzip.open(directory/f"stage-{t:02d}.json.gz","rt") as fp:
                    data=json.load(fp)
                internal+=data["seconds"]
                events=data["events"]
                runs=[e["occupied_seconds"] for e in events if e["component"]=="reader_inference" and e["ledger"]=="audit"]
                lookup=sum(e["occupied_seconds"] for e in events if e["component"]=="archive_lookup" and e["ledger"]=="audit")
                order=stream.audits(dev,t)
                start=0
                for s,panel in order.items():
                    batches=math.ceil(len(panel)/32)
                    samples[s].extend(x+lookup/max(1,len(runs)) for x in runs[start:start+batches])
                    start+=batches
                if start!=len(runs):
                    raise ValueError("Measured audit batches differ from registry")
                service.append(sum(e["occupied_seconds"] for e in events if e["ledger"]=="deployed" and
                                   e["component"] in ("query_overhead","reader_inference","prompt_encoding","archive_lookup")))
                updates[data["source"]]=sum(e["occupied_seconds"] for e in events if e["ledger"]=="deployed" and
                                   e["component"] not in ("query_overhead","reader_inference","prompt_encoding","archive_lookup"))
            jobs=[r for r in attempts if r["label"]==f"pilot-{f}-{c}"]
            charges[f]+=sum(r["seconds"] for r in jobs)
            successful=next(r for r in reversed(jobs) if r["status"]=="complete")
            publication=max(10.,successful["seconds"]-internal)
            proj={}
            for seed in CONFIRM:
                seq=stream.schedule(seed)
                seconds=4*publication
                for v in seq:
                    seconds+=updates[v.source]+quantile(service[3:],.80)
                    for s,groups in stream.audits(seq,v.stage).items():
                        n=test_sizes[s] if len(groups)>32 else 32
                        seconds+=math.ceil(n/32)*quantile(samples[s],.80)
                proj[str(seed)]=round(seconds)
            profiles[f"{f}-{c}"]=dict(pilot_seconds=successful["seconds"],per_seed_seconds=proj,
                                      source_batch_seconds={s:quantile(x,.8) for s,x in samples.items()},
                                      query_seconds=quantile(service[3:],.8))
    predicted=max(t for d in profiles.values() for t in d["per_seed_seconds"].values())
    confirmation_seconds=predicted*1.30+600
    analysis_reserve=50*60
    search_end=deadline-analysis_reserve-reference_seconds-confirmation_seconds
    # No family may exceed this aggregate occupied search allowance, including the initial pilots.
    cap=max(0,2*(search_end-now)+min(charges.values()))
    return dict(measured_at=now,deadline=deadline,profiles=profiles,reference_worker_seconds=ref_times,
                references_reserve_seconds=reference_seconds,confirmation_reserve_seconds=confirmation_seconds,
                search_end_epoch=search_end,analysis_reserve_seconds=analysis_reserve,
                family_worker_seconds_cap=cap,pilot_worker_seconds=charges)


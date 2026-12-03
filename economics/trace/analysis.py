"""Score TRACE prompt groups and jointly resample paired measurements within each source."""
from collections import Counter
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from economics.protocol import read_json, save_json, stable_id
from .scoring import score
from .stream import FULL, SOURCES, VISITS, Stream


def raw_stage(path):
    with gzip.open(path,"rt",encoding="utf8") as f:
        return json.load(f)


class Analysis:
    def __init__(self,root,archive,split,seed,draws=0):
        self.root,self.split,self.seed=Path(root),split,seed
        self.stream=Stream(archive,split)
        self.schedule=self.stream.schedule(seed)
        self.draws=draws
        self.groups={s:{q.id:q for q in self.stream.panels[s]} for s in SOURCES}
        self.ids={s:tuple(self.groups[s]) for s in SOURCES}
        self.small={s:tuple(q.id for q in self.stream.small[s]) for s in SOURCES}
        self.index={s:{k:i for i,k in enumerate(self.ids[s])} for s in SOURCES}
        self.weights={}
        for s in SOURCES:
            rng=np.random.default_rng(stable_id(f"bootstrap/{split}/{seed}/{s}"))
            n=len(self.ids[s])
            weights=np.ones((draws+1,n))
            little=np.array([self.index[s][i] for i in self.small[s]])
            for which in (little,np.setdiff1d(np.arange(n),little)):
                if draws and len(which):
                    weights[1:,which]=rng.multinomial(len(which),np.full(len(which),1/len(which)),size=draws)
            self.weights[s]=weights
        self.reference_cache={}

    def native(self,source,rows):
        groups=self.groups[source]
        out={}
        for r in rows:
            g=groups[r["id"]]
            if g.id in out:
                raise ValueError("An audit group was scored twice")
            out[g.id]=score(source,g.prompt,r["text"],g.answers)
        return out

    def scores(self,s,data,small=False):
        keys=self.small[s] if small else self.ids[s]
        indices=[self.index[s][k] for k in keys]
        v=np.array([data[k] for k in keys])
        return np.einsum("ij,j->i",self.weights[s][:,indices],v)/len(keys)

    def reference(self,rate):
        key=str(float(rate))
        if key in self.reference_cache:
            return self.reference_cache[key]
        sources={}
        for s in SOURCES:
            directory=self.root/"references"/self.split/str(self.seed)/key/s
            complete=read_json(directory/"complete.json")
            data={}
            for k in [0]+[v["visit"] for v in complete["visits"] if v["visit"] in VISITS]:
                pred=read_json(directory/f"v{k}.json")
                data[k]=self.native(s,pred)
                if set(data[k])!=set(self.ids[s]):
                    raise ValueError(f"Incomplete reference {s} visit {k}")
            sources[s]=data
        self.reference_cache[key]=sources
        return sources

    def qualify(self,rates):
        all_scores={}
        for r in rates:
            refs=self.reference(r)
            all_scores[str(r)]=mean(mean(self.scores(s,rows)[0] for k,rows in visits.items() if k)
                                    for s,visits in refs.items())
        rate=float(max(all_scores,key=lambda r:(all_scores[r],-float(r))))
        refs=self.reference(rate)
        cells={}
        for s,by_visit in refs.items():
            base=self.scores(s,by_visit[0])
            for k,rows in by_visit.items():
                if k==0:
                    continue
                after=self.scores(s,rows)
                gain=after-base
                lower=float(np.quantile(gain[1:],.05)) if self.draws else float(gain[0])
                cells[f"{s}/{k}"]=dict(base=float(base[0]),ref=float(after[0]),gain=float(gain[0]),
                                        lower95=lower,required=lower>1e-9)
        return dict(rate=rate,rate_scores=all_scores,cells=cells,
                    required=[key for key,d in cells.items() if d["required"]],draws=self.draws)

    def trajectory(self,phase,family,number,through,qualification):
        refs=self.reference(qualification["rate"])
        path=self.root/"trajectories"/phase/f"{family}-{number}"/str(self.seed)
        start=read_json(path/"start.json")
        status=read_json(path/"committed.json")
        if status["stage"]<through:
            raise ValueError(f"Requested {through} arrivals, committed {status['stage']} in {path}")
        base={s:self.scores(s,r[0]) for s,r in refs.items()}
        prior={s:self.scores(s,r[0],True) for s,r in refs.items()}
        best,departure={},{}
        shape=self.draws+1
        acq=np.full(shape,np.inf)
        drop=np.zeros(shape)
        seen=set()
        required=set(qualification["required"])
        acquisition_cells=0
        missing=[]
        first=None
        first_bound=None
        first_gap=None
        details=[]
        costs=Counter()
        fpe=arithmetic=0.
        incoming=0
        source_exposure=Counter()
        previous_stage={}
        def add_events(events):
            nonlocal fpe,arithmetic
            for e in events:
                if e["ledger"]=="deployed":
                    costs[e["component"]]+=e["occupied_seconds"]
                    fpe+=e["inclusive_fpe"]
                    arithmetic+=e["arithmetic_fpe"]
        add_events(start["events"])
        for t in range(1,through+1):
            v=self.schedule[t-1]
            data=raw_stage(path/f"stage-{t:02d}.json.gz")
            if (data["stage"],data["source"],data["visit"],tuple(data["rows"]))!=(t,v.source,v.visit,v.rows):
                raise ValueError("Stream identity mismatch")
            expected_service=self.stream.deployed(self.schedule,t,self.seed)
            if [(r["source"],r["id"]) for r in data["service"]]!=[(s,q.id) for s,q in expected_service]:
                raise ValueError("Service requests differ from the frozen workload")
            add_events(data["events"])
            incoming+=data["trace"]["incoming_tokens"]
            source_exposure[v.source]+=data["trace"]["incoming_tokens"]
            seen.add(v.source)
            panels=self.stream.audits(self.schedule,t)
            observed={s:[] for s in panels}
            for row in data["audits"]:
                observed[row["source"]].append(row)
            row_scores={}
            cell=f"{v.source}/{v.visit}"
            before=prior[v.source]
            transfer=None
            current_acq=None
            retention_miss=None
            acquisition_miss=None
            for s,panel in panels.items():
                values=self.native(s,observed[s])
                if set(values)!={q.id for q in panel}:
                    missing.append(f"arrival {t} {s}: missing audit")
                    if first_gap is None:
                        first_gap=dict(arrival=t,source=s,reason="missing audit")
                    continue
                little=self.scores(s,values,True)
                full=self.scores(s,values) if len(panel)==len(self.ids[s]) else None
                row_scores[s]=dict(small=float(little[0]),full=None if full is None else float(full[0]))
                if s in seen:
                    for kind,scores in (("small",little),("full",full)):
                        if scores is None:
                            continue
                        prev=best.get((s,kind))
                        if prev is not None:
                            losses=prev-scores
                            drop=np.maximum(drop,losses)
                            if first_bound is None and losses[0]>5.+1e-9 and (
                                    retention_miss is None or losses[0]>retention_miss["drop"]):
                                retention_miss=dict(arrival=t,source=s,reason="retention",panel=kind,
                                                    best=float(prev[0]),score=float(scores[0]),drop=float(losses[0]))
                        best[s,kind]=scores.copy() if prev is None else np.maximum(prev,scores)
                if s==v.source:
                    transfer=dict(pre=float(before[0]),post=float(little[0]),change=float(little[0]-before[0]),
                                  absent_delta=None if s not in departure else float(before[0]-departure[s][0]),
                                  forward_delta=float(before[0]-self.scores(s,refs[s][0],True)[0]) if v.visit==1 else None,
                                  intervening_tokens=None if s not in previous_stage else incoming-data["trace"]["incoming_tokens"]-previous_stage[s])
                    previous_stage[s]=incoming
                    departure[s]=little.copy()
                    if v.visit in VISITS:
                        ref=self.scores(s,refs[s][v.visit])
                        gain=ref-base[s]
                        lower=float(np.quantile(gain[1:],.05)) if self.draws else float(gain[0])
                        margin=full-base[s]-.9*gain
                        current_acq=dict(required=cell in required,gain=float(gain[0]),ref_lower=lower,margin=float(margin[0]))
                        if cell in required:
                            acquisition_cells+=1
                            acq=np.minimum(acq,margin)
                            if lower<=1e-9:
                                missing.append(f"arrival {t} {cell}: unresolved reference")
                                if first_gap is None:
                                    first_gap=dict(arrival=t,source=s,visit=v.visit,reason="unresolved reference")
                            elif first_bound is None and margin[0]<-1e-9:
                                acquisition_miss=dict(arrival=t,source=s,visit=v.visit,reason="acquisition",
                                                      score=float(full[0]),target=float(full[0]-margin[0]))
                prior[s]=little
            if first_bound is None:
                first_bound=acquisition_miss or retention_miss
            bad=(acq[0]<-1e-9 or drop[0]>5.+1e-9 or missing)
            if bad and first is None:
                first=dict(arrival=t,source=v.source,reason=missing[-1] if missing else
                           ("acquisition" if acq[0]<-1e-9 else "retention"))
            details.append(dict(arrival=t,source=v.source,visit=v.visit,incoming_tokens=incoming,source_tokens=source_exposure[v.source],
                                scores=row_scores,transfer=transfer,acquisition=current_acq,
                                worst_acquisition=None if not math.isfinite(acq[0]) else float(acq[0]),
                                worst_retention=float(drop[0]),seconds=sum(costs.values()),inclusive_fpe=fpe,arithmetic_fpe=arithmetic,
                                component_seconds=dict(costs)))
        if not acquisition_cells:
            missing.append("no qualified acquisition visit observed")
            if first_gap is None:
                first_gap=dict(arrival=through,source=None,reason="no qualified acquisition visit")
        joint=np.minimum(acq,5.-drop)
        lower=float(np.quantile(joint[1:],.05)) if self.draws else None
        feasible=not missing and joint[0]>=-1e-9
        return dict(phase=phase,family=family,candidate=number,seed=self.seed,through=through,required_cells=acquisition_cells,
                    feasible=bool(feasible),uncertainty_supported=bool(feasible and lower is not None and lower>=-1e-9),
                    joint_lower95=lower,joint_margin=float(joint[0]),violation_points=max(0.,float(-joint[0])),
                    unresolved=missing,first_violation=first,first_bound_miss=first_bound,first_measurement_gap=first_gap,
                    seconds=sum(costs.values()),inclusive_fpe=fpe,
                    arithmetic_fpe=arithmetic,costs=dict(costs),details=details)


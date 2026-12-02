"""Paired uncertainty for developmental reference gains on the fixed, non-independent question trajectories."""

import numpy as np

from .evaluate import reader_and_references
from .protocol import CUTOFFS,cohort


def intervals(root,name,worlds,split,qualification,draws=2000):
    results=[]
    selected=qualification["selected"]["recipe"]
    for world_index,wkey in enumerate(split):
        world=worlds[wkey]
        position={q.key:i for i,q in enumerate(world.questions)}
        raw=reader_and_references(root/name/wkey)
        rng=np.random.default_rng(4107+world_index)
        # Same draw for every condition, role, question panel and cutoff within a world.
        counts=rng.multinomial(len(position),np.full(len(position),1/len(position)),size=draws)
        margins={role:[] for role in ("reader","prefix-reference")}
        for i,stage in enumerate(CUTOFFS):
            for probe in ("answerable","changed"):
                questions=cohort(world,stage,CUTOFFS[i-1] if i else 0,probe=="changed")
                for role,recipe in (("reader","common"),("prefix-reference",selected)):
                    rows=[(q,raw.get((role,recipe,stage,stage,q.key)),raw.get(("closed-control","common",stage,stage,q.key))) for q in questions]
                    rows=[(q,r,b) for q,r,b in rows if r is not None and b is not None and r["correct"] is not None]
                    if not rows:
                        continue
                    weight=counts[:,[position[q.key] for q,r,b in rows]]
                    size=weight.sum(axis=1)
                    with np.errstate(divide="ignore",invalid="ignore"):
                        a=weight@np.array([float(r["correct"]) for q,r,b in rows])/size
                        b=np.maximum(weight@np.array([float(ctl["correct"]) for q,r,ctl in rows])/size,
                                     weight@np.array([float("unknown" in q.accepted(stage)) for q,r,ctl in rows])/size)
                    diff=a-b
                    low,high=np.nanquantile(diff,[.025,.975])
                    results.append(dict(model=name,world=wkey,cutoff=stage,probe=probe,role=role,
                                        available=len(rows),gain_low=float(low),gain_high=float(high),
                                        nonpositive_gain_draws=int(np.sum(diff<=0)),draws=draws))
                    margin=np.minimum(a-.30,diff-.10)
                    margins[role].append(np.where((b>=.8)&(diff<.10),np.inf,margin))
        for role,cells in margins.items():
            if cells:
                worst=np.min(np.stack(cells),axis=0)
                finite=worst[np.isfinite(worst)]
                results.append(dict(model=name,world=wkey,role=role,draws=draws,statistic="joint worst qualification margin",
                                    supported_draws=int(np.sum((worst>=0)&np.isfinite(worst))),
                                    unresolved_draws=int((~np.isfinite(worst)).sum()),
                                    low=float(np.quantile(finite,.025)) if len(finite) else None,
                                    high=float(np.quantile(finite,.975)) if len(finite) else None))
    return results

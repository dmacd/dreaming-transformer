"""Qualification, native phase metrics and paired trajectory inference on evaluator-owned records."""

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import mean


from .protocol import CUTOFFS, cohort, extract, normalize, load_worlds, phase_scores, qualification, read_json, save_json


def lines(path: Path):
    with path.open() as src:
        for line in src:
            yield json.loads(line)


def canonical_prediction(row, accepted=None):
    """Rescore immutable raw text with the released scorer, preserving the worker's original flag."""
    accepted = sorted({normalize(a) for a in (row["accepted"] if accepted is None else accepted)})
    parsed = extract(row["raw"]) if row["raw"] is not None else None
    return dict(row, worker_correct=row["correct"], accepted=accepted, normalized=parsed,
                correct=(bool(parsed) and parsed in accepted) if parsed is not None else None)


def reader_and_references(directory: Path):
    """Index complete attempts only and reject repeated physical predictions inside an attempt."""
    rows = {}
    for path in sorted(directory.glob("*/predictions.jsonl")):
        if not path.with_name("complete.json").exists():
            continue
        for r in lines(path):
            key = (r["role"],r["recipe"],r["stage"],r["cutoff"],r["question_id"])
            if key in rows:
                raise ValueError(f"Duplicate development prediction {key}")
            rows[key] = canonical_prediction(r)
    return rows


def reference_tables(root: Path, name: str, worlds, split, horizon=32) -> dict:
    """Apply frozen reference gates independently to every cutoff, probe type and tuning world."""
    all_rows, reader, historic = [], [], []
    missing = []
    for key in split:
        world = worlds[key]
        pred = reader_and_references(root/name/key)
        for i, stage in enumerate(c for c in CUTOFFS if c<=horizon):
            prev = CUTOFFS[i-1] if i else 0
            for changed in (False,True):
                questions = cohort(world,stage,prev,changed)
                probe = "changed" if changed else "answerable"
                controls = [pred.get(("closed-control","common",stage,stage,q.key)) for q in questions]
                if not questions or any(r is None or r["correct"] is None for r in controls):
                    missing.append([key,stage,probe,"control"])
                    continue
                b = max(mean(r["correct"] for r in controls), mean("unknown" in q.accepted(stage) for q in questions))
                common = dict(world=key,cutoff=stage,probe=probe,n=len(questions),control=b,
                              warmed_control=mean(r["correct"] for r in controls),
                              always_unknown=mean("unknown" in q.accepted(stage) for q in questions),
                              score_increment=1/len(questions))
                evidence = [pred.get(("reader","common",stage,stage,q.key)) for q in questions]
                eligible = [i for i,row in enumerate(evidence) if row is not None and row["correct"] is not None]
                ref = mean(evidence[j]["correct"] for j in eligible) if eligible else None
                b_e = max(mean(controls[j]["correct"] for j in eligible),
                          mean("unknown" in questions[j].accepted(stage) for j in eligible)) if eligible else None
                reader.append(dict(**common, available=len(eligible),reference=ref,paired_control=b_e,
                                   status=qualification(ref,b_e) if eligible else "unavailable"))
                for lr in (3e-5,1e-4):
                    for passes in (1,3,8,16):
                        recipe = f"{lr:g}/{passes}"
                        refs = [pred.get(("prefix-reference",recipe,stage,stage,q.key)) for q in questions]
                        if any(r is None or r["correct"] is None for r in refs):
                            missing.append([key,stage,probe,recipe])
                            continue
                        a = mean(r["correct"] for r in refs)
                        all_rows.append(dict(**common,recipe=recipe,reference=a,gain=a-b,
                                             margin=min(a-.30,a-b-.10),status=qualification(a,b)))
            if prev:
                for role in ("reader","closed-control","prefix-reference"):
                    recipes = ("common",) if role!="prefix-reference" else tuple(f"{lr:g}/{p}" for lr in (3e-5,1e-4) for p in (1,3,8,16))
                    for recipe in recipes:
                        for panel in ("all-known","different-today","integration"):
                            group = [q for q in world.questions if q.known(prev)
                                     and (panel!="different-today" or q.accepted(prev)!=q.accepted(stage))
                                     and (panel!="integration" or "bridge" in q.kind or "comparison" in q.kind)]
                            rr = [pred.get((role,recipe,stage,prev,q.key)) for q in group]
                            measured = [r for r in rr if r is not None and r["correct"] is not None]
                            baseline = [pred[("closed-control","common",stage,prev,r["question_id"])]["correct"] for r in measured]
                            historic.append(dict(world=key,stage=stage,cutoff=prev,panel=panel,role=role,recipe=recipe,
                                                 n=len(group),available=len(measured),
                                                 paired_control=mean(baseline) if baseline else None,
                                                 reference=mean(r["correct"] for r in measured) if measured else None))
    selections = []
    for recipe in sorted({r["recipe"] for r in all_rows}):
        subset = [r for r in all_rows if r["recipe"]==recipe]
        if len(subset)!=len(split)*sum(c<=horizon for c in CUTOFFS)*2:
            continue
        margins = [r["margin"] for r in subset if r["status"]!="retention-only"]
        if not margins:
            continue
        qualified = [r for r in subset if r["status"]=="qualified"]
        ok = all(r["status"]!="unqualified" for r in subset) and all(
            len({r["cutoff"] for r in qualified if r["world"]==key})>=2 for key in split)
        selections.append(dict(recipe=recipe,min_margin=min(margins),mean_margin=mean(margins),
                               qualified_cohorts=len(qualified),passes=ok))
    selections.sort(key=lambda r:(-r["min_margin"],-r["mean_margin"],int(r["recipe"].split("/")[1]),r["recipe"]))
    selected = selections[0] if selections else None
    reader_ok = bool(reader) and all(r["status"] in ("qualified","retention-only","unavailable") for r in reader) and all(
        len({r["cutoff"] for r in reader if r["status"]=="qualified" and r["world"]==key})>=2 for key in split)
    # Dated questions must have actual complete-evidence and closed-book observations, including
    # questions whose target has since changed. Report the historical gate on the paired subsets.
    history_checks=[]
    for key in split:
        for role,recipe in (("reader","common"),("prefix-reference",selected["recipe"] if selected else "")):
            for panel in ("all-known","different-today"):
                cells=[r for r in historic if r["world"]==key and r["role"]==role and r["recipe"]==recipe
                       and r["panel"]==panel and r["available"]]
                n=sum(r["available"] for r in cells)
                a=sum(r["available"]*r["reference"] for r in cells)/n if n else None
                b=sum(r["available"]*r["paired_control"] for r in cells)/n if n else None
                history_checks.append(dict(world=key,role=role,panel=panel,available=n,accuracy=a,control=b,
                                           status=qualification(a,b) if n else "unavailable"))
    history_ok=all(r["status"] in ("qualified","retention-only") for r in history_checks)
    return dict(model=name,horizon=horizon,selected=selected,reader_passes=reader_ok,
                parametric_passes=bool(selected and selected["passes"]),missing=missing,
                historical_gate=history_checks,historical_passes=history_ok,
                qualifies=bool(reader_ok and selected and selected["passes"] and history_ok and not missing),
                reader=reader,recipes=selections,cohorts=all_rows,historical_diagnostics=historic)


def trajectory_metrics(scores, controls, refs, cohorts, horizon, weights=None) -> dict:
    """Recompute both extrema on complete question trajectories for an original or resampled world."""
    gains, drops, ceiling = [], [], []
    missing = False
    for (u,probe), qids in cohorts.items():
        ids = [q for q in qids for _ in range(weights.get(q,0))] if weights is not None else list(qids)
        if not ids:
            missing = True
            continue
        try:
            b = max(mean(controls[u,q][0] for q in ids),mean(controls[u,q][1] for q in ids))
            a = mean(refs[u,q] for q in ids)
            current = mean(scores[u,u,q] for q in ids)
            status = qualification(a,b)
            if status=="qualified" and a>b:
                gains.append((current-b)/(a-b))
            elif status=="retention-only":
                ceiling.append(current-(b-.05))
            else:
                missing = True
            if probe=="answerable" or status=="retention-only":
                best = current
                for t in range(u+1,horizon+1):
                    value = mean(scores[t,u,q] for q in ids)
                    if probe=="answerable":
                        drops.append(best-value)
                    best = max(best,value)
                    if status=="retention-only":
                        ceiling.append(value-(b-.05))
        except KeyError:
            missing = True
    p = min(gains) if gains else None
    f = max([0.,*drops])
    return dict(P=p,F=f,retention_floor_margin=min(ceiling,default=None),pending=not cohorts,unresolved=missing or (bool(cohorts) and p is None),
                feasible=(not missing and p is not None and p>=.90 and f<=.05+1e-12
                          and min(ceiling,default=0.)>=-1e-12))


def paired_interval(scores, controls, refs, cohorts, horizon, seed=211, samples=1000) -> dict:
    """Resample whole question-ID trajectories jointly across predictions and controls, retaining unresolved draws."""
    from collections import Counter
    import numpy as np
    rng = np.random.default_rng(seed)
    ids = sorted(set(q for questions in cohorts.values() for q in questions))
    margins = []
    for _ in range(samples):
        counts = Counter(rng.choice(ids,len(ids),replace=True))
        m = trajectory_metrics(scores,controls,refs,cohorts,horizon,counts)
        margin = None if m["unresolved"] else min(m["P"]-.9,.05-m["F"],m["retention_floor_margin"]
                                                  if m["retention_floor_margin"] is not None else float("inf"))
        margins.append(margin)
    valid = [v for v in margins if v is not None]
    # Count every unresolved sample as adverse for the lower support bound.
    lower = sorted([float("-inf") if v is None else v for v in margins])[int(.05*samples)]
    return dict(samples=samples,unresolved=samples-len(valid),joint_lower_margin=lower if np.isfinite(lower) else None,
                supported=bool(np.isfinite(lower) and lower>=0))


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("model")
    args = parser.parse_args()
    worlds, manifest = load_worlds(args.data)
    result = reference_tables(args.root,args.model,worlds,manifest["splits"]["tuning"])
    save_json(args.root / args.model / "qualification.json",result)
    print(json.dumps({k:result[k] for k in ("model","qualifies","reader_passes","parametric_passes","selected","missing")}))


if __name__ == "__main__":
    main()

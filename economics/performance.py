"""Reduce raw, causal predictions to fixed-bound metrics for a particular trajectory."""

from collections import defaultdict
from pathlib import Path
from statistics import mean

from .evaluate import canonical_prediction, lines, paired_interval, reader_and_references, trajectory_metrics
from .protocol import CUTOFFS, cohort, phase_scores, read_json


def performance(directory: Path, world, reference_root: Path, recipe: str, horizon: int, uncertainty=False):
    raw = reader_and_references(reference_root/world.key)
    questions_by_id = {q.key:q for q in world.questions}
    current_hits = defaultdict(list)
    scores, controls, refs, cohorts = {},{},{},{}
    components = defaultdict(float)
    arithmetic = 0.
    for r in read_json(directory/"initial-cost.json"):
        components[r["component"]] += r["inclusive_fpe"]
        arithmetic += r["arithmetic_fpe"]
    curve = []
    first_missing_audit = None
    for stage in range(1,horizon+1):
        folder=directory/f"stage-{stage:03d}"
        pred_file=folder/"predictions.jsonl"
        stage_native=set()
        if not pred_file.exists() or not (folder/"cost.json").exists():
            first_missing_audit=first_missing_audit or stage
        for r in lines(pred_file) if pred_file.exists() else ():
            q,u = r["question_id"],r["cutoff"]
            r = canonical_prediction(r,questions_by_id[q].accepted(u))
            if r["role"] in ("historical","native"):
                scores[stage,u,q] = r["correct"]
            if r["role"]=="native":
                stage_native.add(q)
                current_hits[q].append(r["correct"])
        if stage_native!=set(questions_by_id):
            first_missing_audit=first_missing_audit or stage
        for r in read_json(folder/"cost.json") if (folder/"cost.json").exists() else ():
            if r["ledger"]=="deployed":
                components[r["component"]] += r["inclusive_fpe"]
                arithmetic += r["arithmetic_fpe"]
        if stage in CUTOFFS:
            prev = max((c for c in CUTOFFS if c<stage),default=0)
            for label in ("answerable","changed"):
                questions=cohort(world,stage,prev,label=="changed")
                cohorts[stage,label]=[q.key for q in questions]
                for q in questions:
                    control=raw.get(("closed-control","common",stage,stage,q.key))
                    reference=raw.get(("prefix-reference",recipe,stage,stage,q.key))
                    if control and control["correct"] is not None:
                        controls[stage,q.key]=(control["correct"],"unknown" in q.accepted(stage))
                    if reference and reference["correct"] is not None:
                        refs[stage,q.key]=reference["correct"]
        metrics=trajectory_metrics(scores,controls,refs,cohorts,stage)
        if first_missing_audit is not None:
            metrics.update(feasible=False,unresolved=True)
        marginal=sum(components.values())
        curve.append(dict(arrival=stage,online_inclusive_fpe=marginal,online_arithmetic_fpe=arithmetic,
                          native_accuracy=mean(current_hits[q][-1] for q in stage_native) if stage_native==set(questions_by_id) else None,
                          first_missing_audit=first_missing_audit,
                          components=dict(components),**metrics))
    partitions={}
    for kind in ["all",*sorted({q.kind for q in world.questions})]:
        group=[phase_scores([q.accepted(t) for t in range(1,horizon+1)],current_hits[q.key])
               for q in world.questions if (kind=="all" or q.kind==kind) and len(current_hits[q.key])==horizon]
        partitions[kind]={name:mean(item[name] for item in group) for name in group[0]} if group else {}
    result=dict(curve=curve,final=curve[-1],native_phase_scores=partitions)
    if uncertainty:
        result["paired_uncertainty"]=paired_interval(scores,controls,refs,cohorts,horizon)
        if first_missing_audit is not None:
            result["paired_uncertainty"].update(supported=False,first_missing_audit=first_missing_audit)
    return result

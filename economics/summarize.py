"""Build the public measured records from immutable worker outputs, including superseded attempts."""

from collections import Counter,defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import mean,median

from .bootstrap import intervals
from .diagnostics import native_pilot,timing_scenarios
from .evaluate import canonical_prediction,lines,reference_tables
from .protocol import CAMPAIGN,CUTOFFS,Query,load_worlds,read_json,save_json


def table(path, rows):
    if not rows:
        return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def extra_osft(row,factors):
    """Leading arithmetic for PEFT 0.22's rank-2r forward, backward hooks, and initial bidiagonalization."""
    kind=row["component"]
    if kind=="method_initialization":
        # Leading real bidiagonal-reduction cost only. Iterative singular-vector solver work is unspecified.
        return sum(4*max(f["out"],f["inputs"])*min(f["out"],f["inputs"])**2-
                   4/3*min(f["out"],f["inputs"])**3 for f in factors)
    if kind not in ("reader_inference","current_training"):
        return 0
    shape=row["shape"]
    positions=shape[0]*(shape[1]+shape[2]-1) if len(shape)==3 else shape[0]*shape[1]
    calls=shape[2] if len(shape)==3 else 1
    forward=sum(4*positions*f["trained_rank"]*(f["out"]+f["inputs"])+
                calls*3*f["out"]*f["trained_rank"] for f in factors)
    if kind=="reader_inference":
        return forward
    gradients=sum(4*f["trained_rank"]*(f["out"]*f["u_projection"]+f["inputs"]*f["v_projection"])
                  for f in factors)
    return 3*forward+gradients


def export_predictions(root,out,worlds):
    qmap={w:{q.key:q for q in data.questions} for w,data in worlds.items()}
    changes=Counter()
    counts=Counter()
    with gzip.open(out/"raw-predictions.jsonl.gz","wt",compresslevel=5) as sink:
        for file in sorted(root.rglob("predictions.jsonl")):
            if "resume-check-" in str(file):
                continue
            path=file.relative_to(root).as_posix()
            disposition="superseded" if "superseded/" in path else "current"
            for row in lines(file):
                q=qmap[row["world"]][row["question_id"]]
                verified=canonical_prediction(row,q.accepted(row["cutoff"]))
                if verified["correct"]!=row["correct"]:
                    changes[disposition]+=1
                counts[disposition]+=1
                sink.write(json.dumps(dict(source=path,disposition=disposition,**verified),separators=(",",":"))+"\n")
    return dict(counts=dict(counts),worker_flags_changed_by_official_normalization=dict(changes))


def export_events(root,out,fref):
    counts=Counter()
    with gzip.open(out/"cost-events.jsonl.gz","wt",compresslevel=5) as sink:
        for file in sorted(root.rglob("*.json")):
            path=file.relative_to(root).as_posix()
            if file.name in ("initial-cost.json","cost.json"):
                rows=read_json(file)
            elif file.parent.parent.name=="preflight":
                rows=read_json(file).get("events",[])
            else:
                continue
            for r in rows:
                counts[r["ledger"]]+=1
                sink.write(json.dumps(dict(source=path,**r),separators=(",",":"))+"\n")
    with gzip.open(out/"training-steps.jsonl.gz","wt",compresslevel=5) as sink:
        for file in sorted(root.rglob("steps.jsonl")):
            for r in lines(file):
                sink.write(json.dumps(dict(source=file.relative_to(root).as_posix(),**r),separators=(",",":"))+"\n")
    with gzip.open(out/"batch-traces.jsonl.gz","wt",compresslevel=5) as sink:
        for file in sorted(root.rglob("batch-trace.json")):
            sink.write(json.dumps(dict(source=file.relative_to(root).as_posix(),**read_json(file)),separators=(",",":"))+"\n")
    return dict(counts)


def warm_arithmetic(root,name):
    profile=read_json(root/"acceptance"/f"arithmetic-{name}.json")["form"]
    from .accounting import ModelArithmetic
    math=ModelArithmetic(**profile)
    return sum(math.train(r["shape"]) for r in lines(root/name/"warm/steps.jsonl"))


# Preserve the published floating-point sum across Python hash seeds.
QUERY_COMPONENTS=("archive_lookup","prompt_encoding","reader_inference","query_overhead")


def costs(directory,root,name,family,tau,fref):
    """Recover disjoint deployed components and both common-offset and online cumulative curves."""
    warm=read_json(root/name/"warm/complete.json")
    profile=read_json(root/"acceptance"/f"arithmetic-{name}.json")
    forms=profile["osft_factors"] if family=="osft" else []
    common=warm["seconds"]/tau
    common_arithmetic=warm_arithmetic(root,name)/fref
    components=defaultdict(float)
    arithmetic=0.
    audit=0.
    curve=[]
    raw_tokens=0
    for r in read_json(directory/"initial-cost.json"):
        components[r["component"]]+=r["inclusive_fpe"]
        arithmetic+=r["arithmetic_fpe"]+extra_osft(r,forms)/fref if forms else r["arithmetic_fpe"]
    for path in sorted(directory.glob("stage-*/cost.json")):
        rows=read_json(path)
        trace=read_json(path.parent/"batch-trace.json")
        raw_tokens+=trace.get("raw_tokens",0)
        for r in rows:
            if r["ledger"]=="audit":
                audit+=r["inclusive_fpe"]
            elif r["ledger"]=="deployed":
                components[r["component"]]+=r["inclusive_fpe"]
                arithmetic+=r["arithmetic_fpe"]+(extra_osft(r,forms)/fref if forms else 0)
        queries=sum(components[k] for k in QUERY_COMPONENTS)
        online=sum(components.values())
        curve.append(dict(arrival=rows[0]["arrival"],raw_tokens=raw_tokens or None,
                          warmup_fpe=common,initialization_fpe=components["method_initialization"],
                          update_only_fpe=online-queries-components["method_initialization"],
                          update_and_initialization_fpe=online-queries,operational_query_fpe=queries,
                          inclusive_online_fpe=online,inclusive_total_fpe=common+online,
                          arithmetic_online_fpe=arithmetic,arithmetic_total_fpe=common_arithmetic+arithmetic,
                          audit_fpe=audit,components=dict(components)))
    return curve


def job_kind(label):
    for prefix,kind in (("cal-","FPE calibration"),("warm-","shared warm-up"),("reader-","reader and controls"),
                        ("ref-","prefix references"),("smoke-","method smoke checks"),("resume-","resume checks"),
                        ("arithmetic-","arithmetic profiling"),("preparation-","preparation timing"),
                        ("tuning-","development search"),("confirmation-","confirmation"),("final-","final references")):
        if label.startswith(prefix):
            return kind
    return "acceptance"


def summarize(root: Path,data: Path,out: Path):
    from .performance import performance
    worlds,manifest=load_worlds(data)
    out.mkdir(parents=True,exist_ok=True)
    assessment={}
    boot=[]
    cohort_rows=[]
    history_rows=[]
    recipes=[]
    for name in ("gpt2","qwen"):
        if not (root/name/"warm/complete.json").exists():
            continue
        result=reference_tables(root,name,worlds,manifest["splits"]["tuning"])
        if result["missing"]:
            raise ValueError(f"Incomplete {name} reference matrix")
        assessment[name]=result
        ci=intervals(root,name,worlds,manifest["splits"]["tuning"],result)
        boot.extend(ci)
        bykey={(r["role"],r["world"],r["cutoff"],r["probe"]):r for r in ci if "probe" in r}
        for role,rows in (("prefix-reference",result["cohorts"]),("reader",result["reader"])):
            for row in rows:
                extra=bykey.get((role,row["world"],row["cutoff"],row["probe"]),{}) if role=="reader" or row["recipe"]==result["selected"]["recipe"] else {}
                cohort_rows.append(dict(model=name,role=role,**row,**{k:v for k,v in extra.items()
                                             if k in ("gain_low","gain_high","nonpositive_gain_draws")}))
        history_rows.extend(dict(model=name,**r) for r in result["historical_diagnostics"])
        recipes.extend(dict(model=name,**r) for r in result["recipes"])
    table(out/"qualification-cohorts.csv",cohort_rows)
    table(out/"reference-recipes.csv",recipes)
    sensitivity=[]
    for model, result in assessment.items():
        for a,g in ((.30,.10),(.20,.10),(.30,.05),(.20,.05)):
            for recipe in result["recipes"]:
                rows=[r for r in result["cohorts"] if r["recipe"]==recipe["recipe"]]
                screened=[r for r in rows if r["control"]<.8 or r["gain"]>=g-1e-12]
                valid=[r for r in screened if r["reference"]>=a and r["gain"]>=g-1e-12]
                sensitivity.append(dict(model=model,accuracy_floor=a,gain_floor=g,recipe=recipe["recipe"],
                                   selected_under_registered_rule=recipe["recipe"]==result["selected"]["recipe"],
                                   qualified=len(valid),total=len(rows),retention_only=len(rows)-len(screened),
                                   qualified_in_each_world={w:sum(r["world"]==w for r in valid) for w in manifest["splits"]["tuning"]},
                                   explored_after_qualification=(a,g)!=(.30,.10)))
    table(out/"qualification-sensitivity.csv",sensitivity)
    table(out/"historical-diagnostics.csv",history_rows)
    table(out/"paired-bootstrap.csv",boot)
    start=[read_json(p) for p in sorted((root/"calibration").glob("start-gpu-*.json"))]
    end=[read_json(p) for p in sorted((root/"calibration").glob("end-gpu-*.json"))]
    if len(start)!=8 or len(end)!=8:
        raise ValueError("Start and end worker denominators are required for delivery")
    tau=median(r["reference_seconds_per_sequence"] for r in start)
    fref=start[0]["arithmetic_per_sequence"]
    jobs=[read_json(p) for p in sorted((root/"jobs").glob("*.json"))]
    invalid=read_json(root/"attempt-dispositions.json") if (root/"attempt-dispositions.json").exists() else {}
    tally=defaultdict(float)
    with (out/"trial-attempts.jsonl").open("w") as sink:
        for r in jobs:
            key=r["worker"] if "worker" in r else r["label"]
            r["disposition"]=invalid.get(key,r["status"])
            r["category"]=job_kind(r["label"])
            tally[r["category"]]+=r["seconds"]
            sink.write(json.dumps(r)+"\n")
    pilots={}
    conf={}
    phase=root/"protocol-freeze.json"
    decision=read_json(phase)
    selection=read_json(root/"policy-freeze.json") if (root/"policy-freeze.json").exists() else None
    for mode,dest in (("preparation",pilots),("confirmation",conf)):
        for file in sorted((root/"trajectories"/mode).glob("*/*/completed-prefix.json")):
            meta=read_json(file)
            if mode=="preparation" and meta["through"]!=32:
                continue
            ident=meta["identity"]
            family=ident["setting"]["family"]
            name=ident["model"]
            key=family if mode=="preparation" else f"{family}-{file.parent.name}"
            curve=costs(file.parent,root,name,family,tau,fref)
            if not curve or curve[-1]["arrival"]!=meta["through"]:
                raise ValueError("An incomplete trajectory reached the report")
            # The frozen reader observes the same arrivals; record comparable tokenizer counts for the chart.
            result=dict(family=family,model=name,world=file.parent.name,setting=ident["setting"],curve=curve,
                        writer_precision=ident["writer_precision"],method_source_sha256=ident["release"])
            if mode=="preparation":
                result.update(native_pilot(file.parent,worlds[file.parent.name],meta["through"]))
            if mode=="confirmation":
                result.update(performance(file.parent,worlds[file.parent.name],root/name,decision["recipe"],
                                          meta["through"],uncertainty=True))
                result["cost_curve"]=curve
            dest[key]=result
    for result in pilots.values():
        if result["family"]=="retrieval" and "dt" in pilots:
            for row,source in zip(result["curve"],pilots["dt"]["curve"],strict=True):
                row["raw_tokens"]=source["raw_tokens"]
    table(out/"preparation-cost-curves.csv",[dict(family=f,**{k:v for k,v in r.items() if k!="components"})
                                            for f,v in pilots.items() for r in v["curve"]])
    table(out/"preparation-native-scores.csv",[dict(family=f,world=item["world"],question_type=qtype,**metrics)
              for f,item in pilots.items() for qtype,metrics in item["native_phase_scores"].items()])
    references=[dict(source=p.relative_to(root).as_posix(), model=p.parent.parent.parent.name,
                     world=p.parent.parent.name,**{k:v for k,v in read_json(p).items() if k!="stats"})
                for p in sorted(root.glob("*/*/prefix-*/complete.json"))]
    table(out/"prefix-fits.csv",references)
    projections=timing_scenarios(root,decision["model"],manifest["splits"]["tuning"],
                    assessment[decision["model"]]["selected"]["recipe"]) if pilots else None
    predictions=export_predictions(root,out,worlds)
    events=export_events(root,out,fref)
    acceptance={p.stem:read_json(p) for p in (root/"acceptance").glob("*.json")}
    smoke={f"{p.parent.name}/{p.stem}":{k:v for k,v in read_json(p).items() if k not in ("traces","events","answers")}
           for p in (root/"preflight").glob("*/*.json")}
    summary=dict(campaign=Path(read_json(root/"campaign-complete.json")["campaign_root"]).name,clock=read_json(root/"clock.json"),decision=decision,selection=selection,
                 dataset=manifest,sensitivity=sensitivity,source_protocol=read_json(Path(__file__).with_name("campaign.json")),
                 common_checkpoints=read_json(root/"checkpoint-catalog.json"),qualification=assessment,
                 calibration=dict(tau_seconds=tau,arithmetic_per_sequence=fref,start=start,end=end),
                 hardware=read_json(root/"hardware-start.json"),attempts=len(jobs),total_worker_seconds=sum(tally.values()),
                 worker_seconds_by_category=dict(tally),predictions=predictions,cost_events=events,
                 bootstrap=[b for b in boot if "statistic" in b],preparation_pilots=pilots,
                 sources=read_json(Path(__file__).parent/"references/provenance.json"),
                 model_files=read_json(root/"input-provenance.json") if (root/"input-provenance.json").exists() else {},
                 prompts=dict(query=Query("{world}","{cutoff}","{question}").prompt("{optional evidence}"),
                              greedy=True,output_cap=16,context=1024),
                 projected_capacity=projections,confirmed=conf,acceptance=acceptance,preflight=smoke,
                 observed_stages={name:read_json(root/name/"warm/complete.json") for name in assessment})
    search_root=root/"search"
    summary["search_records"]={p.relative_to(search_root).as_posix():read_json(p) for p in sorted(search_root.rglob("*.json"))}
    if conf:
        ratios=[]
        for w in manifest["splits"]["confirmation"]:
            eligible=[r for r in conf.values() if r["world"]==w and r["final"]["feasible"]]
            for left in eligible:
                for right in eligible:
                    if left["family"]>=right["family"]:
                        continue
                    a=left["cost_curve"][-1]["inclusive_total_fpe"]
                    b=right["cost_curve"][-1]["inclusive_total_fpe"]
                    ratios.append(dict(world=w,numerator=left["family"],denominator=right["family"],ratio=a/b,
                                  joint_support=left["paired_uncertainty"]["supported"] and right["paired_uncertainty"]["supported"]))
        summary["feasible_cost_ratios"]=ratios
    save_json(out/"manifest.json",summary)
    return summary

"""Publish the selected TRACE trajectories, all attempts, raw predictions and native metrics."""
import argparse
from collections import Counter,defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tarfile
from statistics import median
from statistics import mean

from economics.protocol import read_json,save_json
from .analysis import raw_stage
from .stream import CONFIRM,SOURCES,ZIP,Stream,prompt_id
from .scoring import score
from .plots import NAMES
from .report import render_report


def table(path,rows):
    if not rows:
        return
    fields=dict.fromkeys(k for row in rows for k in row)
    opener=gzip.open if path.suffix==".gz" else open
    with opener(path,"wt",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader();w.writerows(rows)


def pack(out,root,files):
    with tarfile.open(out,"w:gz",compresslevel=4) as tar:
        for f in sorted(files):
            if f.is_file():
                tar.add(f,arcname=f.relative_to(root),recursive=False)


def publish(root,out,archive=ZIP):
    from .report_example import token_example

    out.mkdir(exist_ok=True,parents=True)
    settled=read_json(root/"outcome.json")
    if settled["status"]!="complete":
        raise ValueError(f"Confirmation is incomplete: {settled}")
    freeze=read_json(root/"frozen.json")
    release=Path(__file__).resolve().parents[2]
    code=[*list((release/"src").rglob("*.py")),*list((release/"economics").glob("*.py")),
          *[p for p in (release/"economics/trace").rglob("*") if p.is_file() and "__pycache__" not in p.parts],
          release/"AGENTS.md",release/"STYLE.md",release/"economics/README.md",release/"economics/PLAN.md",release/"economics/references/provenance.json",
          release/"economics/references/economics-brief.md",
          *[release/"economics/references/scaling"/n for n in ("phase1_pilot.md","experiment1.md","retention_comparison.md")]]
    pack(out/"executable-release.tar.gz",release,code)
    save_json(out/"release-files.json",{str(f.relative_to(release)):sha256(f.read_bytes()).hexdigest() for f in code if f.is_file()})
    res=[]
    for family,n in freeze["selected"].items():
        for seed in CONFIRM:
            p=root/"analysis/confirmation"/f"{family}-{n}"/str(seed)/"through-50-draws-2000.json"
            r=read_json(p)
            if r["through"]!=50 or len(r["details"])!=50:
                raise ValueError(p)
            start=read_json(root/"trajectories/confirmation"/f"{family}-{n}"/str(seed)/"start.json")
            r["setting"]=start["identity"]["family"]
            res.append(r)
    for name in ("frozen.json","qualification.json","budget.json","selected-checkpoints.json","search-lanes.json","outcome.json"):
        shutil.copy2(root/name,out/name)
    jobs=[read_json(p) for p in sorted((root/"jobs").glob("*.json"))]
    cpus=[read_json(p) for p in sorted((root/"analysis-jobs").glob("*.json"))]
    table(out/"physical-attempts.csv",[{k:r.get(k) for k in ("label","gpu","start","end","seconds","status","exit_code","phase_deadline","invocation")} for r in jobs])
    table(out/"cpu-scoring-attempts.csv",cpus)
    configurations=[]
    audit_seconds={"development":0.,"confirmation":0.}
    stream=Stream(archive)
    dev_groups={(s,q.id):q for s,groups in stream.panels.items() for q in groups}
    agreement=defaultdict(Counter)
    target_exposure={}
    replay_rows=[]
    events_path=out/"cost-events.jsonl.gz"
    with gzip.open(events_path,"wt",encoding="utf8",compresslevel=4) as events:
        def ledger(id,stage,records,checkpoint_committed=True):
            for i,e in enumerate(records):
                events.write(json.dumps(dict(event_id=f"{id}/{stage}/{i}",checkpoint_committed=checkpoint_committed,**e),
                                        separators=(",",":"))+"\n")
        for control in sorted((root/"references").rglob("complete.json")):
            d=read_json(control);ledger(str(control.relative_to(root)),0,d["costs"])
        for phase in ("development","confirmation"):
            for family in NAMES:
                members=[]
                for start in sorted((root/"trajectories"/phase).glob(f"{family}-*/*/start.json")):
                    path=start.parent;run=str(path.relative_to(root));d=read_json(start)
                    schedule=d["schedule"]
                    counts=Counter()
                    label_tokens=Counter()
                    status=read_json(path/"committed.json") if (path/"committed.json").is_file() else {"stage":0}
                    configscores=sorted((root/"analysis"/phase/path.parent.name/path.name).glob("through-*-draws-*.json"))
                    scores=[read_json(p) for p in configscores]
                    longest=max(scores,key=lambda x:(x["through"],x["joint_lower95"] is not None)) if scores else {}
                    configurations.append(dict(phase=phase,family=family,candidate=d["identity"]["number"],
                               seed=d["identity"]["seed"],setting=d["identity"]["family"],committed=status["stage"],
                               analyzed=longest.get("through"),feasible=longest.get("feasible"),violation_points=longest.get("violation_points")))
                    ledger(run,0,d["events"])
                    members.extend([start,path/"committed.json",*configscores])
                    for file in sorted(path.glob("stage-*.json.gz")):
                        stage=raw_stage(file)
                        committed=stage["stage"]<=status["stage"]
                        ledger(run,stage["stage"],stage["events"],checkpoint_committed=committed)
                        audit_seconds[phase]+=sum(e["occupied_seconds"] for e in stage["events"] if e["ledger"]=="audit")
                        if committed:
                            if phase=="development":
                                audited={(r["source"],r["id"]):r["text"] for r in stage["audits"]}
                                for r in stage["service"]:
                                    key=(r["source"],r["id"])
                                    if key in audited:
                                        group=dev_groups[key];a,b=r["text"],audited[key]
                                        delta=score(key[0],group.prompt,a,group.answers)-score(key[0],group.prompt,b,group.answers)
                                        agreement[key[0]].update(dict(matches=int(a==b),observations=1,signed_points=delta,absolute_points=abs(delta)))
                            label_tokens[stage["source"]]+=sum(x[3] for x in stage["trace"]["lengths"])
                            if phase=="confirmation":
                                target_exposure[family,d["identity"]["seed"],stage["stage"]]=label_tokens[stage["source"]]
                            if family=="replay":
                                ages=[]
                                unique=set()
                                for old,index,age in stage["trace"]["replay"]:
                                    prior=schedule[old-1]
                                    record=stream.train[prior["source"]][prior["rows"][index]]
                                    key=prompt_id(record["prompt"]);counts[key]+=1;unique.add(key);ages.append(age)
                                replay_rows.append(dict(phase=phase,candidate=d["identity"]["number"],seed=d["identity"]["seed"],
                                    arrival=stage["stage"],old_presentations=len(ages),distinct_old_prompts=len(unique),
                                    cumulative_distinct=len(counts),cumulative_max_presentations=max(counts.values(),default=0),
                                    presentations_per_prompt_histogram=json.dumps(dict(Counter(counts.values())),separators=(",",":")),
                                    ages_json=json.dumps(dict(Counter(ages)),separators=(",",":"))))
                        members.append(file)
                pack(out/f"raw-{phase}-{family}.tar.gz",root,members)
    save_json(out/"configurations.json",configurations)
    comparisons=[dict(source=s,matched_prompts=v["observations"],generation_agreement=v["matches"]/v["observations"],
                      mean_signed_score_gap=v["signed_points"]/v["observations"],mean_absolute_score_gap=v["absolute_points"]/v["observations"])
                 for s,v in sorted(agreement.items())]
    table(out/"service-audit-agreement.csv",comparisons)
    table(out/"replay-presentations.csv.gz",replay_rows)
    coverage=[]
    for s in SOURCES:
        m=read_json(root/"references/eval/17"/str(freeze["reference"]["rate"])/s/"coverage.json")
        total=[sum(row[i] for row in m) for i in range(4)]
        coverage.append(dict(source=s,training_rows=len(m),prompt_tokens_total=total[0],prompt_tokens_kept=total[1],
            answer_tokens_total=total[2],answer_tokens_kept=total[3],prompt_coverage=total[1]/total[0],answer_coverage=total[3]/total[2]))
    table(out/"token-coverage.csv",coverage)
    pack(out/"raw-source-references.tar.gz",root,(root/"references").rglob("*.json"))
    pack(out/"runtime-records.tar.gz",root,[*list((root/"jobs").glob("*")),*list((root/"preflight").glob("*.json")),
          *list((root/"calibration").glob("*.json")),*list((root/"analysis-jobs").glob("*")),*list(root.glob("hardware-*.json"))])
    native=[];transfer=[];curves=[];bounds=[];matched=[]
    for r in res:
        seen=set()
        for row in r["details"]:
            common=dict(seed=r["seed"],family=r["family"],candidate=r["candidate"],arrival=row["arrival"])
            seen.add(row["source"])
            all_full=[v["full"] for v in row["scores"].values() if v["full"] is not None]
            full_mean=mean(all_full) if len(all_full)==len(SOURCES) else None
            if row["arrival"] in (48,50):
                r[f"macro_full_{row['arrival']}"]=full_mean
            curves.append(dict(**common,incoming_tokens=row["incoming_tokens"],seconds=row["seconds"],inclusive_fpe=row["inclusive_fpe"],
                               arithmetic_fpe=row["arithmetic_fpe"],worst_acquisition=row["worst_acquisition"],worst_retention=row["worst_retention"],
                               sources_seen=len(seen),macro_seen_frequent=mean(row["scores"][src]["small"] for src in seen if src in row["scores"]),
                               macro_all_full=full_mean))
            for source,v in row["scores"].items():
                native.append(dict(**common,source=source,**v))
            change=row["transfer"] or {}
            received=target_exposure[r["family"],r["seed"],row["arrival"]]
            transfer.append(dict(**common,source=row["source"],visit=row["visit"],source_tokens=row["source_tokens"],
                                 source_examples=20*row["visit"],source_target_content_tokens=received,**change))
            if (cell:=row.get("acquisition")) is not None:
                gain=cell["gain"]
                value=row["scores"][row["source"]]["full"]
                gap=cell["margin"]-.1*gain
                matched.append(dict(**common,source=row["source"],visit=row["visit"],source_examples=20*row["visit"],
                    source_target_content_tokens=received,intervening_tokens=change.get("intervening_tokens"),
                    mixed_score=value,source_only=value-gap,mixed_minus_source_only=gap,required=cell["required"]))
        for frac in (.80,.90,.95):
            for points in (2.5,5.,10.):
                margins=[cell["margin"]+(.9-frac)*cell["gain"] for d in r["details"] if (cell:=d["acquisition"]) and cell["required"]]
                bounds.append(dict(seed=r["seed"],family=r["family"],reference_fraction=frac,retention_points=points,
                           feasible=bool(margins and min(margins)>=-1e-9 and r["details"][-1]["worst_retention"]<=points+1e-9 and not r["unresolved"])))
    table(out/"cost-curves.csv",curves)
    table(out/"native-scores.csv",native)
    table(out/"transfer.csv",transfer)
    query_parts={"reader_inference","archive_lookup","prompt_encoding","query_overhead"}
    init_parts={"method_initialization","trace_initialization"}
    breakdown=[]
    for r in res:
        init=sum(v for k,v in r["costs"].items() if k in init_parts)
        queries=sum(v for k,v in r["costs"].items() if k in query_parts)
        updates=sum(v for k,v in r["costs"].items() if k not in query_parts|init_parts)
        breakdown.append(dict(seed=r["seed"],family=r["family"],shared_preparation_seconds=0.,initialization_seconds=init,
                              update_only_seconds=updates,query_service_seconds=queries,preparation_inclusive_seconds=r["seconds"],
                              preparation_inclusive_fpe=r["inclusive_fpe"]))
    table(out/"deployment-breakdown.csv",breakdown)
    table(out/"matched-exposure.csv",matched)
    table(out/"bounds-sensitivity.csv",bounds)
    calib=[read_json(p) for p in (root/"calibration").glob("start-gpu-*.json")]
    final=[read_json(p) for p in (root/"calibration").glob("end-gpu-*.json")]
    if len(calib)!=8 or len(final)!=8:
        raise ValueError("Eight starting and ending calibrations required for delivery")
    feasible=[f for f in NAMES if all(r["feasible"] for r in res if r["family"]==f)]
    ratios=[]
    for i,a in enumerate(feasible):
        for b in feasible[i+1:]:
            for seed in CONFIRM:
                cost={r["family"]:r["seconds"] for r in res if r["seed"]==seed}
                ratios.append(dict(seed=seed,numerator=a,denominator=b,ratio=cost[a]/cost[b]))
    phases={}
    for r in jobs:
        label=r["label"]
        if label.startswith("ref-"):
            phase="confirmation references" if "-test-" in label else "development references"
        elif label.startswith(("pilot-","tune-")):
            phase="development policies"
        elif label.startswith("confirm-"):
            phase="confirmation policies"
        elif label.startswith("cal-"):
            phase="calibration"
        else:
            phase="preflight and recovery tests"
        phases[phase]=phases.get(phase,0.)+r["seconds"]/3600
    summary=dict(campaign=freeze["campaign"]["id"],release=freeze["campaign"],frozen_epoch=freeze["epoch"],
            phase_gpu_hours=phases,audit_worker_hours={p:v/3600 for p,v in audit_seconds.items()},token_coverage=coverage,
            service_audit_agreement=comparisons,
            completion_epoch=settled["epoch"],physical_jobs=len(jobs),gpu_worker_hours=sum(r["seconds"] for r in jobs)/3600,
            cpu_scoring_hours=sum(r["seconds"] for r in cpus)/3600,failed_jobs=[r["label"] for r in jobs if r["status"]!="complete"],
            tau_start=median(r["reference_seconds_per_sequence"] for r in calib),tau_end=median(r["reference_seconds_per_sequence"] for r in final),
            reference_gain_cells=freeze["reference"]["required"],feasible_both=feasible,ratios=ratios,
            search_allowance_hours=freeze["search_budget"]["family_worker_seconds_cap"]/3600,
            development_coverage={f:dict(attempted=sum(c["phase"]=="development" and c["family"]==f for c in configurations),
                                         full_horizon=sum(c["phase"]=="development" and c["family"]==f and c["analyzed"]==50 for c in configurations))
                                  for f in NAMES},
            search_hours={f:sum(r["seconds"] for r in jobs if r["label"].startswith((f"tune-{f}-",f"pilot-{f}-")))/3600 for f in NAMES},
            trajectories=[{k:v for k,v in r.items() if k!="details"} for r in res])
    save_json(out/"summary.json",summary)
    save_json(out/"stream-example.json",token_example(root,Stream(archive,"test")))
    render_report(out)
    inventory={}
    for f in sorted(out.iterdir()):
        if f.is_file() and f.name!="SHA256SUMS":
            digest=sha256()
            with f.open("rb") as fp:
                for buf in iter(lambda:fp.read(1024*1024),b""):
                    digest.update(buf)
            inventory[f.name]=digest.hexdigest()
    (out/"SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n,h in inventory.items()))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("run",type=Path);ap.add_argument("out",type=Path)
    ap.add_argument("--archive",type=Path,default=ZIP)
    args=ap.parse_args()
    publish(args.run,args.out,args.archive)

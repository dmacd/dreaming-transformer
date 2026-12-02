"""Verify the released scorer against every archived answer and audit the campaign's physical records."""

import ast
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

from .protocol import CODE_REV,extract,normalize,read_json,save_json


def scorer_check(artifact: Path, source: Path, data: Path):
    """Execute only the three inspected pure functions from the pinned public scorer."""
    raw=source.read_bytes()
    checksum=sha256(raw).hexdigest()
    expected=read_json(Path(__file__).parent/"references/provenance.json")["upstream_scorer_sha256"]
    if checksum!=expected:
        raise ValueError("Upstream scorer checksum mismatch")
    names={"extract_answer","_normalize_answer","exact_match_score"}
    functions=[n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name in names]
    definitions={"re":re}
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions,type_ignores=[])),str(source),"exec"),definitions)
    original=json.loads(data.read_bytes())
    gold={(record["meta"]["bid"],q["question_id"]):q["chunk_to_answer"] for record in original
          for q in record["data"]["qas"].values()}
    checked=set()
    counts=Counter()
    with gzip.open(artifact/"raw-predictions.jsonl.gz","rt") as src:
        for line in src:
            row=json.loads(line)
            if row["raw"] is None:
                counts["complete_evidence_unavailable"]+=1
                continue
            counts["evaluated"]+=1
            text=row["raw"]
            answers=gold[row["world"],row["question_id"]][str(row["cutoff"]-1)]
            unique=(text,tuple(answers))
            if unique not in checked:
                parsed=definitions["extract_answer"](text)
                correct=bool(parsed) and definitions["exact_match_score"](parsed,answers)
                if definitions["_normalize_answer"](parsed)!=row["normalized"] or correct!=row["correct"]:
                    raise AssertionError(f"Released scoring mismatch for {unique}")
                checked.add(unique)
    result=dict(source_revision=CODE_REV,source_sha256=checksum,distinct_output_and_gold_pairs=len(checked),
                **counts,mismatches=0)
    save_json(artifact/"scorer-parity.json",result)
    return result


def records_check(root,artifact,data_path):
    """Check every development fit, full pilot audit, query budget, accepted interval and sealed test world."""
    from .evaluate import lines
    from .protocol import load_worlds,CUTOFFS
    meta=read_json(artifact/"manifest.json")
    worlds,_=load_worlds(data_path)
    counts=Counter()
    for name,result in meta["qualification"].items():
        if len(result["recipes"])!=8 or len(result["cohorts"])!=160 or result["missing"]:
            raise ValueError("Incomplete qualification grid")
        counts["development_prefix_fits"]+=20
        for world in meta["dataset"]["splits"]["tuning"]:
            for p in (root/name/world).glob("prefix-*/complete.json"):
                summary=read_json(p)
                if {t["recipe"].split("/")[1] for t in summary["stats"]}!={"1","3","8","16"}:
                    raise ValueError("Missing reference checkpoint")
    if not meta["decision"]["qualified"]:
        if meta["confirmed"] or meta["selection"] or any((root/m/w).exists() for m in meta["qualification"]
                                                    for w in meta["dataset"]["splits"]["confirmation"]):
            raise ValueError("Failed qualification accessed a confirmation trajectory")
    for d in (root/"trajectories/preparation").glob("*/*"):
        data=read_json(d/"completed-prefix.json")
        if data["through"] not in (16,32):
            raise ValueError("A delivered pilot is missing arrivals")
        for p in sorted(d.glob("stage-*/predictions.jsonl")):
            roles=Counter(r["role"] for r in lines(p))
            stage=int(p.parent.name.split("-")[1])
            if roles["operational-current"]!=16 or roles["operational-historical"]!=16 or roles["native"]!=meta["dataset"]["worlds"][d.name]["questions"]:
                raise ValueError(f"Invalid prescribed or native panel size {p}")
            world=worlds[d.name]
            expected={(u,q.key) for u in CUTOFFS if u<=stage for q in world.questions if q.known(u)}
            observed=[(r["cutoff"],r["question_id"]) for r in lines(p) if r["role"]=="historical"]
            if len(observed)!=len(expected) or set(observed)!=expected:
                raise ValueError(f"Incomplete dated audit at {p}")
            if any(r["cutoff"]>stage for r in lines(p)):
                raise ValueError("Future cutoff in predictions")
            counts["pilot_arrivals"]+=1
            counts["prescribed_pilot_queries"]+=32
    for family,run in meta["preparation_pilots"].items():
        for row in run["curve"]:
            total=row["initialization_fpe"]+row["update_only_fpe"]+row["operational_query_fpe"]+row["warmup_fpe"]
            if abs(total-row["inclusive_total_fpe"])>1e-6:
                raise ValueError("Deployment ledger does not reconcile")
        if family=="dt":
            folder=next((root/"trajectories/preparation").glob(f"pilot-{run['model']}-dt/{run['world']}"))
            setting=run["setting"]
            tokens=written=trained=final=0
            for stage in sorted(folder.glob("stage-*")):
                trace=read_json(stage/"batch-trace.json")
                tokens+=trace["raw_tokens"]
                written+=trace["dreams_written"]*128
                trained+=trace["dream_presentations"]*128
                final+=sum(r.get("target_tokens",0) for r in read_json(stage/"cost.json") if r["component"]=="final_consolidation")
                for demand,delivered in ((tokens*setting["written_ratio"],written),(tokens*setting["practice_ratio"],trained),
                                         (trained*setting["final_fraction"],final)):
                    if not -1e-8<=demand-delivered<128+1e-8:
                        raise ValueError("DT did not honor the independent cumulative token budgets")
            counts["dream_tokens_written"]=written
            counts["dream_tokens_trained"]=trained
            counts["dream_tokens_in_final_consolidation"]=final
    for family in ("dt","replay","osft","retrieval"):
        if meta["acceptance"][f"resume-{family}"]["status"]!="passed":
            raise ValueError("Missing restart acceptance")
    save_json(artifact/"record-checks.json",dict(**counts,confirmation_worlds_scored=len({v["world"] for v in meta["confirmed"].values()}),
                                                resume_families_verified=4))

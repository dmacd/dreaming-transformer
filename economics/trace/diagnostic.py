"""Deliver a measured partial result if the absolute deadline prevents complete confirmation."""
import csv
import gzip
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate,Paragraph,Image,Spacer

from economics.protocol import read_json,save_json
from .analysis import raw_stage
from .plots import NAMES,COLORS
from .publication import pack,table
from .stream import CONFIRM


def publish(root,out):
    out.mkdir(exist_ok=True,parents=True)
    fixed=read_json(root/"frozen.json") if (root/"frozen.json").exists() else {}
    status=read_json(root/"outcome.json") if (root/"outcome.json").exists() else {"status":"deadline"}
    attempts=[read_json(f) for f in (root/"jobs").glob("*.json")]
    summary=dict(status=status,selected=fixed.get("selected",{}),trajectories=[],physical_jobs=len(attempts),
                 worker_hours=sum(r["seconds"] for r in attempts)/3600)
    costs=[]
    fig,axes=plt.subplots(1,2,figsize=(9,3.7),sharey=True,layout="constrained")
    for ax,seed in zip(axes,CONFIRM):
        for family,n in fixed.get("selected",{}).items():
            p=root/"trajectories/confirmation"/f"{family}-{n}"/str(seed)
            commit=read_json(p/"committed.json")["stage"] if (p/"committed.json").exists() else 0
            start=read_json(p/"start.json") if (p/"start.json").exists() else {}
            occupied=sum(e["occupied_seconds"] for e in start.get("events",[]) if e["ledger"]=="deployed")
            seconds=[occupied]
            for t in range(1,commit+1):
                d=raw_stage(p/f"stage-{t:02d}.json.gz")
                occupied+=sum(e["occupied_seconds"] for e in d["events"] if e["ledger"]=="deployed")
                seconds.append(occupied);costs.append(dict(seed=seed,family=family,stage=t,seconds=occupied))
            metric=root/"analysis/confirmation"/f"{family}-{n}"/str(seed)/"through-50-draws-2000.json"
            result=read_json(metric) if metric.exists() else {}
            first=result.get("first_violation") or ({"arrival":commit+1,"reason":"first missing arrival"} if commit<50 else None)
            summary["trajectories"].append(dict(family=family,seed=seed,committed=commit,first=first,analysis_complete=bool(result)))
            ax.plot(range(len(seconds)),seconds,label=NAMES[family],color=COLORS[family])
            if first:
                i=first["arrival"];ax.scatter(i,seconds[min(i,commit)],color=COLORS[family],marker="s",s=18)
        ax.set_title(f"Seed {seed}");ax.set_xlabel("Arrival");ax.set_xlim(0,51);ax.grid(alpha=.2)
    axes[0].set_ylabel("Measured cumulative worker seconds")
    if fixed:
        axes[0].legend(fontsize=7)
    fig.savefig(out/"measured-prefixes.png",dpi=160);plt.close(fig)
    save_json(out/"summary.json",summary)
    table(out/"observed-costs.csv",costs)
    table(out/"physical-attempts.csv",[{k:r.get(k) for k in ("label","gpu","status","seconds","start","end")} for r in attempts])
    for phase in ("development","confirmation"):
        pack(out/f"raw-{phase}.tar.gz",root,(root/f"trajectories/{phase}").rglob("stage-*.json.gz"))
    pack(out/"raw-references.tar.gz",root,(root/"references").rglob("*.json"))
    for name in ("qualification.json","budget.json","frozen.json"):
        if (root/name).exists():save_json(out/name,read_json(root/name))
    st=getSampleStyleSheet()
    body=[Paragraph("Recurring TRACE-500 · measured progress",st["Title"]),
          Paragraph(f"Campaign outcome: {status['status']}. The full comparison requires eight 50-arrival trajectories and sixteen matched source-only reference fits. "
                    f"The physical ledger contains {len(attempts)} attempts and {summary['worker_hours']:.2f} occupied GPU-hours.",st["BodyText"]),Spacer(1,12),
          Image(str(out/"measured-prefixes.png"),width=490,height=200),
          Paragraph("Squares mark the first recorded violation or missing arrival. A policy without confirmation scores has unresolved feasibility. "
                    "The raw files give the measured prefixes, references and physical cost.",st["BodyText"])]
    for r in summary["trajectories"]:
        body.append(Paragraph(f"{NAMES[r['family']]}, seed {r['seed']} · {r['committed']}/50 arrivals committed.",st["BodyText"]))
    SimpleDocTemplate(str(out/"report.pdf"),pagesize=letter).build(body)


if __name__=="__main__":
    publish(Path(sys.argv[1]),Path(sys.argv[2]))

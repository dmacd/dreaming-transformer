"""Typeset the completed overnight comparison using its measured artifacts."""
from datetime import datetime,timezone
from pathlib import Path
from zoneinfo import ZoneInfo
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import Image,PageBreak,Paragraph,SimpleDocTemplate,Spacer,Table,TableStyle

from .plots import NAMES
from .stream import CONFIRM,SOURCES

NAVY="#233452"
TEAL="#24635e"
GRAY="#526171"
PST=ZoneInfo("America/Los_Angeles")


def time_label(epoch):
    return datetime.fromtimestamp(epoch,PST).strftime("%b %d, %H:%M %Z")


def policy_description(config):
    family=config["family"]
    if family=="retrieval":
        order="Most recent" if config["recent_only"] else "BM25-ranked"
        return f"{order} demonstrations, {config['passage']} tokens per passage, {config['evidence']} evidence tokens."
    passes=config["passes"]
    training=f"{passes} current pass{'es' if passes!=1 else ''}, learning rate {config['lr']:.0e}."
    if family=="dt":
        return (f"{training} Write {config['written_ratio']:g} and train on {config['practice_ratio']:g} dream tokens "
                f"per incoming token. Use {config['final_fraction']:.0%} of dream practice in final consolidation.")
    if family=="replay":
        if not config["replay_ratio"]:
            return f"{training} Zero archived examples replayed."
        sampling="recency-weighted" if config["recency"] else "uniform"
        return f"{training} Replay {config['replay_ratio']:g} archived examples per incoming example with {sampling} sampling."
    return f"{training} Preserve {config['rank']:.0%} of the projection rank."


def report(out,summary,runs,freeze):
    doc=SimpleDocTemplate(str(out/"report.pdf"),pagesize=letter,rightMargin=42,leftMargin=42,topMargin=39,bottomMargin=42,
                          title="Recurring TRACE-500 | Continual-learning economics",author="Dreaming Transformer economics series")
    styles={name:ParagraphStyle(name,fontName=font,fontSize=size,leading=lead,textColor=colors.HexColor(color),spaceAfter=space)
            for name,font,size,lead,color,space in [("title","Helvetica-Bold",23,27,NAVY,11),("head","Helvetica-Bold",17,21,NAVY,9),
               ("sub","Helvetica-Bold",11,15,TEAL,5),("body","Helvetica",10,14,NAVY,7),("note","Helvetica",8.4,11,GRAY,6)]}
    story=[]
    def para(text,style="body"):
        story.append(Paragraph(text,styles[style]))
    def tab(headers,rows,widths):
        cell=ParagraphStyle("tab",fontName="Helvetica",fontSize=8.5,leading=10.7,textColor=colors.HexColor(NAVY))
        hdr=ParagraphStyle("hdr",parent=cell,fontName="Helvetica-Bold",textColor=colors.white)
        data=[[Paragraph(escape(str(v)),hdr) for v in headers]]+[[Paragraph(escape(str(v)),cell) for v in row] for row in rows]
        t=Table(data,colWidths=widths,repeatRows=1,hAlign="LEFT")
        t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor(NAVY)),
                ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f0f4f6")]),
                ("VALIGN",(0,0),(-1,-1),"MIDDLE"),("LEFTPADDING",(0,0),(-1,-1),5),
                ("RIGHTPADDING",(0,0),(-1,-1),5),("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4)]))
        story.extend([t,Spacer(1,8)])
    def img(file,w,h):
        story.append(Image(str(out/file),width=w,height=h))
    by={(r["family"],r["seed"]):r for r in runs}
    para("The cost of continual instruction learning","title")
    para("Recurring TRACE-500 · 50 arrivals · Two paired confirmation schedules","sub")
    count=len(summary["feasible_both"])
    if count:
        para(f"{count} of four frozen policies met the registered acquisition and retention bounds on both confirmation schedules. "
             f"The feasible families were {', '.join(NAMES[f] for f in summary['feasible_both'])}.")
    else:
        para("Each frozen policy completed both 50-arrival schedules. No policy established feasibility on both schedules. "
             "The curves establish the measured cost and performance of the attempted policies. A paired cost ratio at the required competence remains unestimated.")
    para("Deployment outcomes","sub")
    rows=[]
    for seed in CONFIRM:
        for f in NAMES:
            r=by[f,seed]
            miss,gap=r["first_bound_miss"],r["first_measurement_gap"]
            status="Fail + gap" if miss and gap else "Fail" if miss else "Unresolved" if gap else "Pass"
            first=min((x for x in (miss,gap) if x),key=lambda x:x["arrival"],default=None)
            label="—" if first is None else f"{first['arrival']} · {first['reason']} · {first['source'] or 'all'}"
            rows.append([seed,NAMES[f],f"{r['seconds']/60:.1f}",f"{r['inclusive_fpe']/1e6:.3f}",
                         " / ".join(f"{r[k]:.1f}" if r.get(k) is not None else "—" for k in ("macro_full_48","macro_full_50")),
                         status,label])
    tab(["Seed","Frozen policy","Worker min","Million FPE","Mean at 48 / 50","Bounds","First failure / gap and affected source"],rows,[34,99,55,55,74,63,142])
    para("The cost includes one initialization, all 1,000 labeled training examples and 1,600 operational answers per trajectory. "
         "Each arrival contains 20 examples from one source. Six full rotations finish at arrival 48. "
         "A seventh visit goes to NumGLUE-cm and Py150 for seed 101, and C-STANCE and NumGLUE-cm for seed 202. The mean weights all eight full native task scores equally.")
    para("Policies frozen after development","sub")
    selected=[]
    for f in NAMES:
        d=freeze["development"][f]
        result="Passed" if d["feasible"] else f"Missed by {d['violation_points']:.1f} points"
        selected.append([NAMES[f],policy_description(by[f,CONFIRM[0]]["setting"]),result])
    tab(["Family","Selected setting","Development bounds"],selected,[95,310,117])
    para("Selection used the longest scored development horizon in each family. Among resolved candidates, the lowest-cost feasible policy took priority, followed by the policy with the smallest worst bound violation.","note")
    para(f"The experiment recorded {summary['physical_jobs']} physical GPU-worker attempts and {summary['gpu_worker_hours']:.2f} occupied GPU-hours. "
         f"Confirmation and final analysis finished {time_label(summary['completion_epoch'])}. The delivery deadline was Dec 03, 06:00 PST.","note")
    story.append(PageBreak())
    para("Deployment cost over time","head")
    img("cost-by-arrivals.png",520,206)
    img("cost-by-tokens.png",520,206)
    para("Each line is one frozen method on one held-out schedule. A cross marks its first measured competence miss. An open square marks its first unresolved reference or missing audit. "
         "The dotted line at arrival 48 marks equal exposure of 120 examples per source. The final two visits add 40 examples.","note")
    para(f"One forward-pass equivalent (FPE) measured {1000*summary['tau_start']:.4f} ms per unpadded 256-token GPT-2 sequence at the start "
         f"and {1000*summary['tau_end']:.4f} ms at the end. The comparison uses synchronized worker time, including method-dependent CPU work. "
         "The separate arithmetic counts cover dense forward and gradient operations and describe their gaps in the event ledger.","note")
    for seed in CONFIRM:
        story.append(PageBreak())
        para(f"Retention through 50 arrivals · seed {seed}","head")
        img(f"source-scores-{seed}.png",505,460)
        para("Each line tracks the same 32 held-out prompt groups from a source as the sequence advances. Gray vertical lines indicate that source's own arrivals. "
             "The first visit measures acquisition, a later visit measures relearning, and intervening training can help or harm the absent source. "
             "The full disjoint panels also enter the registered acquisition and retention checks.","note")
        rows=[]
        for f in NAMES:
            details=by[f,seed]["details"]
            def macro(field,test):
                means=[]
                for source in SOURCES:
                    values=[r["transfer"][field] for r in details if r["source"]==source and test(r)
                            and r.get("transfer") and r["transfer"].get(field) is not None]
                    if values:
                        means.append(sum(values)/len(values))
                return f"{sum(means)/len(means):+.1f}" if means else "—"
            rows.append([NAMES[f],macro("forward_delta",lambda r:r["visit"]==1),
                         macro("change",lambda r:r["visit"]==1),macro("absent_delta",lambda r:r["visit"]>1),
                         macro("change",lambda r:r["visit"]>1)])
        tab(["Policy","Before first visit¹","First visit gain","While absent","Return visit gain"],rows,[110,100,92,91,119])
        para("¹ Change from the public model before first exposure. The other columns give the change over the corresponding interval. "
             "Each source receives equal weight. Values are native-score points.","note")
    story.append(PageBreak())
    para("Acquisition, retention and uncertainty","head")
    para("Acquisition requires 90% of a resolved source-only gain immediately after a registered visit. Retention allows a five-point drop from the best earlier post-exposure score on the same panel. "
         "All scores are on a 0–100 scale. A positive acquisition margin clears that cell. Smaller retention drops are better.")
    rows=[]
    for seed in CONFIRM:
        for f in NAMES:
            r=by[f,seed];last=r["details"][-1]
            margin=last["worst_acquisition"]
            rows.append([seed,NAMES[f],r["required_cells"],"—" if margin is None else f"{margin:+.1f}",
                        f"{last['worst_retention']:.1f}",f"{r['joint_lower95']:+.1f}","Yes" if r["uncertainty_supported"] else "No"])
    tab(["Seed","Frozen policy","Acq. cells","Worst acq. margin","Worst retention drop","Joint lower 95%","Supported"],rows,[32,105,53,80,87,84,81])
    para("The worst joint margin is the smaller of the worst acquisition margin and the remaining retention allowance. "
         "The one-sided 95% bound comes from 2,000 paired prompt-group resamples, preserving the frequent-panel stratum within each source. "
         "Each draw recalculates references, earlier bests and all required outcomes together. Each seed represents a single sequence of examples and task orders.")
    unresolved=[(f,s,len(by[f,s]["unresolved"])) for f in NAMES for s in CONFIRM if by[f,s]["unresolved"]]
    if unresolved:
        para("Some development-qualified gains had an unresolved denominator on confirmation. The results tables retain those cells and the per-trajectory reason. "
             "A missing or unresolved comparison precludes a feasibility claim.","note")
    if summary.get("service_audit_agreement"):
        pairs=summary["service_audit_agreement"]
        worst=max(abs(p["mean_signed_score_gap"]) for p in pairs)
        para(f"On {sum(p['matched_prompts'] for p in pairs):,} development queries observed in both service and audit batches at identical model state, "
             f"the largest absolute source-average native score difference was {worst:.2f} points. Greedy outputs can vary with batch shape. "
             "The raw agreement table also gives the absolute item-level differences.","note")
    if summary["ratios"]:
        para("Feasible policy cost ratios","sub")
        tab(["Seed","Numerator","Denominator","Cost ratio"],[[r["seed"],NAMES[r["numerator"]],NAMES[r["denominator"]],f"{r['ratio']:.3f}"] for r in summary["ratios"]],[50,145,145,115])
    if (out/"matched-exposure.png").is_file():
        img("matched-exposure.png",504,197)
        para("At each registered return visit, the mixed and source-only models have received identical examples from the active source. "
             "The horizontal axis counts incoming tokens from intervening sources. The vertical difference measures the cost or benefit in native score of learning those sources as well.","note")
    story.append(PageBreak())
    para("Source-only learning and campaign cost","head")
    q=freeze["reference"]; eligible=sum(v["required"] for v in q["cells"].values())
    para(f"Development selected a common reference learning rate of {q['rate']:.0e}. The reference started from the same public Qwen2.5-0.5B-Instruct model, then trained only on that source's arrived examples. "
         f"Positive paired lower bounds qualified {eligible} of {len(q['cells'])} registered development cells.")
    tab(["Source","Base","Visit six","Gain","Lower 95%","Required at visit six"],
        [[s,*[f"{q['cells'][s+'/6'][k]:.1f}" for k in ("base","ref","gain","lower95")],
          "Yes" if q["cells"][s+"/6"]["required"] else "No"] for s in SOURCES],[96,57,65,58,75,120])
    para("Search and service","sub")
    service_keys={"reader_inference","archive_lookup","prompt_encoding","query_overhead"}
    init_keys={"method_initialization","trace_initialization"}
    coverage=summary["development_coverage"]
    tab(["Family","Settings at 50 / tried","Search GPU-h","Allowance GPU-h","Init min¹","Update min¹","Service min¹"],
        [[NAMES[f],f"{coverage[f]['full_horizon']} / {coverage[f]['attempted']}",f"{summary['search_hours'][f]:.2f}",f"{summary['search_allowance_hours']:.2f}",
          f"{sum(sum(v for k,v in by[f,s]['costs'].items() if k in init_keys) for s in CONFIRM)/120:.2f}",
          f"{sum(sum(v for k,v in by[f,s]['costs'].items() if k not in service_keys|init_keys) for s in CONFIRM)/120:.2f}",
          f"{sum(sum(v for k,v in by[f,s]['costs'].items() if k in service_keys) for s in CONFIRM)/120:.2f}"] for f in NAMES],[98,62,68,76,59,74,76])
    overrun=max(0.,max(summary["search_hours"].values())-summary["search_allowance_hours"])*3600
    para(f"¹ Mean of the two held-out trajectories. Search costs include worker shutdown. The largest measured excess over the family allowance was {overrun:.0f} seconds. "
         "Query service uses batches of eight. Extra evaluations run with disposable query state. "
         "The 7B scaling study informed fixed-anchor dreaming, fresh top-32 targets and interleaved replay. All throughput and performance figures here were measured on TRACE with one L40S per trajectory.","note")
    phases=summary.get("phase_gpu_hours",{})
    if phases:
        para("Device occupancy in GPU-hours · "+", ".join(f"{name} {val:.2f}" for name,val in sorted(phases.items()))+". "
             f"Research audits inside completed stages occupied {sum(summary['audit_worker_hours'].values()):.2f} of those hours. "
             "All methods started from the public checkpoint with zero additional shared training.","note")
    if summary.get("token_coverage"):
        c=next(v for v in summary["token_coverage"] if v["source"]=="MeetingBank")
        para(f"The common 2,048-token input envelope retained {100*c['prompt_coverage']:.1f}% of MeetingBank training prompt tokens. "
             "Answers were capped at 512 generated tokens. Native exact-match gains can include learning the requested answer format. "
             "Both schedules use the same benchmark test prompts.","note")
    para("The release includes frozen configurations, stage-level transfer and native scores, bounds sensitivity, raw predictions, all physical attempts, synchronized timing events and a checksum index for the selected cluster checkpoints.","note")
    def footer(c,document):
        c.setStrokeColor(colors.HexColor("#cbd2da"));c.line(42,30,570,30)
        c.setFillColor(colors.HexColor(GRAY));c.setFont("Helvetica",8)
        c.drawString(42,17,"Dreaming Transformer economics  /  TRACE-001")
        c.drawRightString(570,17,f"{document.page}")
    doc.build(story,onFirstPage=footer,onLaterPages=footer)

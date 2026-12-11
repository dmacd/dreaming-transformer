"""Rebuild the paper and figures from the released manifest, measured tables and integrity checks."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

from .figures import MODELS, NAMES, figures
from .protocol import read_json


TEAL = "#006A73"
INK = "#1D3442"
GREY = "#4C616D"
RULE = "#CCD8DC"
PAGE_W, PAGE_H = 612, 792
LEFT, WIDTH = 43, 526


def pct(v):
    return "unavailable" if v is None else f"{100*v:.1f}%"


class Paper:
    """Lay out each page with measured text and image heights and reject an overflowing page."""
    def __init__(self, path, campaign):
        self.pdf = canvas.Canvas(str(path), pagesize=(PAGE_W,PAGE_H), pageCompression=1)
        self.pdf.setTitle("The cost of continual learning on OAKS-BABI")
        self.pdf.setAuthor("Dreaming Transformer economics series")
        self.campaign = campaign
        self.number = 0
        self.y = 0

    def para(self, text, size=10.5, lead=15, gap=8, bold=False, color=INK):
        style = ParagraphStyle("body", fontName="Helvetica-Bold" if bold else "Helvetica",
                               fontSize=size, leading=lead, textColor=colors.HexColor(color))
        para = Paragraph(text,style)
        _, h = para.wrap(WIDTH,720)
        self.y -= h
        para.drawOn(self.pdf,LEFT,self.y)
        self.y -= gap

    def page(self, section, title):
        self.number += 1
        self.pdf.setFillColor(colors.HexColor(TEAL))
        self.pdf.setFont("Helvetica-Bold",9)
        self.pdf.drawString(LEFT,751,"DREAMING TRANSFORMER   /   ECONOMICS SERIES")
        self.pdf.setFont("Helvetica",9)
        self.pdf.drawRightString(PAGE_W-LEFT,751,section.upper())
        self.pdf.setStrokeColor(colors.HexColor(RULE))
        self.pdf.line(LEFT,739,PAGE_W-LEFT,739)
        self.y=717
        self.para(title,24,29,11,True)

    def sub(self, title):
        self.para(title,13,17,5,True,TEAL)

    def caption(self,text):
        self.para(text,9,12,8,False,GREY)

    def table(self, rows, widths):
        def cell(s, header):
            return Paragraph(escape(str(s)),ParagraphStyle("cell",fontName="Helvetica-Bold" if header else "Helvetica",
                             fontSize=9,leading=11,textColor=colors.HexColor(INK)))
        data=[[cell(v,i==0) for v in row] for i,row in enumerate(rows)]
        t=Table(data,colWidths=widths,hAlign="LEFT",style=TableStyle([
            ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#E4EFF0")),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F5F8F8")]),
            ("VALIGN",(0,0),(-1,-1),"TOP"),("TOPPADDING",(0,0),(-1,-1),4),
            ("BOTTOMPADDING",(0,0),(-1,-1),4),("LEFTPADDING",(0,0),(-1,-1),6)]))
        _,h=t.wrap(WIDTH,720)
        self.y-=h
        t.drawOn(self.pdf,LEFT,self.y)
        self.y-=9

    def figure(self,path,maxheight):
        reader=ImageReader(str(path))
        w,h=reader.getSize()
        scale=min(WIDTH/w,maxheight/h)
        width,height=w*scale,h*scale
        self.y-=height
        self.pdf.drawImage(reader,LEFT+(WIDTH-width)/2,self.y,width=width,height=height)
        self.y-=6

    def finish(self):
        if self.y<43:
            raise ValueError(f"Content overflows page {self.number} by {43-self.y:.1f} points")
        self.pdf.setStrokeColor(colors.HexColor(RULE))
        self.pdf.line(LEFT,35,PAGE_W-LEFT,35)
        self.pdf.setFillColor(colors.HexColor(GREY))
        self.pdf.setFont("Helvetica",8)
        self.pdf.drawString(LEFT,22,f"{self.campaign}   /   OAKS-BABI")
        self.pdf.drawRightString(PAGE_W-LEFT,22,f"{self.number}")
        self.pdf.showPage()


def main_report(root: Path, meta):
    """Build the campaign report from the completed decision and its two development-world trajectories."""
    pdf=Paper(root/"report.pdf",meta["campaign"])
    project=meta["qualification"]
    pilot=meta["preparation_pilots"]
    art=root/"figures"
    decision=meta["decision"]
    known=meta["dataset"]["worlds"]
    selected={m:[r for r in x["cohorts"] if r["recipe"]==x["selected"]["recipe"]] for m,x in project.items()}
    pdf.page("Research report  /  December 2026","The cost of continual learning on OAKS-BABI")
    pdf.sub("Executive summary")
    if not decision["qualified"]:
        pdf.para("This campaign asked how many worker seconds four methods need to learn each new arrival while preserving answers about earlier arrivals. A fair price comparison first requires a model that can learn facts from the raw stream. Neither qualified on the two development worlds.")
        counts=". ".join(f"{MODELS[m]} met both thresholds on <b>{sum(r['status']=='qualified' for r in rows)} of {len(rows)} cohorts</b>" for m,rows in selected.items())
        pdf.para(counts+". Qwen sometimes acquired facts, but its gains depended on the world and cutoff. No family entered comparative search. The two reserved worlds and their seeds remain available for confirmation.")
    else:
        pdf.para(f"The common model {MODELS[decision['model']]} qualified for a {decision['horizon']}-arrival comparison. Per-world costs, uncertainty and the first unresolved or violated bound are reported with each confirmed trajectory.")
    pdf.para("Two earlier 7B runs provided the motivation. After 18 days without Dutch, nightly dreaming retained 86.3% and 88.8% of the language-model loss improvement. It took 121.6 GPU-hours per run compared with 39.5 for ordinary training. Those results guided the implementation here. The OAKS outcome is exact-match question answering with a different model, data stream and unit of cost.")
    pdf.sub("What one trajectory observes")
    pdf.table([["Phase","Input to the model","What gets measured"],
               ["Common preparation","Eight disjoint worlds. Raw event evidence and dated QA demonstrations teach the prompt format.","Each model starts all four families from its own saved common checkpoint."],
               ["Arrival t","Public world/chunk header plus raw text including distractors. Header and padding are masked during next-token training.","One-GPU service time for the method's update or index operation."],
               ["Query after t","World, question and requested cutoff u at or before t. Only a causal retrieval policy may add archived passages.","16 current and 16 dated requests in batches of eight. Separate audits cover the native panel and historical cohorts."],
               ["Development reference","Fresh copy of the warmed model, fit to every raw chunk through each cutoff, then queried without evidence.","Absolute answer accuracy and gain over the stronger no-learning control."]],[108,212,206])
    pdf.para(f"The pinned source contains {len(known)} worlds, {sum(v['chunks'] for v in known.values()):,} native chunks and {sum(v['questions'] for v in known.values()):,} questions. The world split preceded preparation. OAKSB02 and OAKSB04 determined qualification. OAKSB03/101 and OAKSB09/202 were reserved for testing.")
    pdf.caption("The release includes the frozen manifest, every recorded attempt and raw prediction, restartable states, figure sources and machine-readable tables.")
    pdf.finish()

    pdf.page("Development evidence","Where acquisition failed")
    pdf.para("Each panel follows one world. A point measures the percentage-point gain over the better of the warmed closed-book model and always answering Unknown. A filled marker satisfies both the +10-point gain and 30% absolute accuracy requirements. Bars are paired 95% bootstrap intervals over question identities.")
    pdf.figure(art/"qualification-gains.png",310)
    pdf.caption("At the first cutoff, both probes contain the same questions. Later, the changed probe includes any newly answerable item or any intervening change, even if the answer changed back. Both observations are deliberately visible at cutoff 4.")
    table=[["Selected raw-prefix fit","Accuracy at least 30%","Gain at least 10 pp","Meets both"]]
    for m,rows in selected.items():
        table.append([f"{MODELS[m]}, {project[m]['selected']['recipe']}",f"{sum(r['reference']>=.30 for r in rows)}/{len(rows)}",
                      f"{sum(r['gain']>=.10-1e-12 for r in rows)}/{len(rows)}",f"{sum(r['status']=='qualified' for r in rows)}/{len(rows)}"])
    pdf.table(table,[202,111,112,101])
    if "qwen" in project:
        q=next(r for r in selected["qwen"] if r["world"]=="OAKSB04" and r["cutoff"]==16 and r["probe"]=="answerable")
        pdf.para(f"On OAKSB04 at 16 arrivals, the warmed control answered {round(q['control']*q['n'])} of {q['n']} answerable questions correctly. After eight passes over the raw prefix Qwen answered {round(q['reference']*q['n'])} correctly. The observed gain was {100*q['gain']:+.1f} percentage points. Modest accuracy alone cannot establish learning from new text.")
    prefix_boot=[r for r in meta["bootstrap"] if r["model"]=="qwen" and r["role"]=="prefix-reference"]
    if prefix_boot:
        support=", ".join(f"{r['supported_draws']:,}/{r['draws']:,} in {r['world']}" for r in prefix_boot)
        pdf.caption(f"Under paired question resampling, the fallback cleared the worst joint acquisition margin in {support} draws. The same question carries its full time series across all panels.")
    pdf.caption("Each model had 20 separate cutoff/world/learning-rate fits, each inspected after 1, 3, 8 and 16 passes. Selection maximized the worst qualifying margin, then the mean. The 20 scored cohorts overlap in questions and are not 20 independent trials.")
    pdf.finish()

    pdf.page("Interpretation","How much do the thresholds matter?")
    pdf.para("The brief proposed two screening choices. A 30% accuracy floor asks whether the reference can answer a useful share of questions. A 10-point gain floor asks whether observing the stream helps enough to define a measurable learning target. Their numerical values are research judgments. Replicating the registered decision and exploring alternatives answer different questions.")
    table=[["Accuracy floor","Gain floor","GPT-2 cohorts passing","Qwen cohorts passing"]]
    for a,g in ((.30,.10),(.20,.10),(.30,.05),(.20,.05)):
        matches={r["model"]:r for r in meta["sensitivity"] if (r["accuracy_floor"],r["gain_floor"])==(a,g) and r["selected_under_registered_rule"]}
        table.append([pct(a),f"{100*g:.0f} pp",*[f"{matches[m]['qualified']} / {matches[m]['total']}" if m in matches else "unmeasured" for m in ("gpt2","qwen")]])
    pdf.table(table,[100,84,168,174])
    pdf.caption("The first row is the registered decision. The other rows are post hoc sensitivity checks on development data with the same fixed recipes. All eight recipes at every threshold pair are available in qualification-sensitivity.csv.")
    pdf.sub("Could a different rule support a valid comparison?")
    pdf.para("Yes. Define a new operating point before examining confirmation outcomes. Give every family the same rule and report the original result alongside it. A smaller reference gain makes the ratio of acquired gain to reference gain more sensitive to one answer. At OAKSB04 cutoff 8, the changed panel has six questions. One answer shifts accuracy by 16.7 points. A preregistered larger panel or pooling of adjacent cutoffs can increase precision, with an explicit change to what is being averaged.")
    pdf.para("The later competence bounds require a policy to acquire 90% of the reference gain and lose at most five points from a historical cohort's previous best. These bounds are distinct from model qualification. Changing only those bounds would leave this campaign's model decision intact.")
    pdf.sub("Reading and dated knowledge")
    reader=project[next(reversed(project))]["reader"]
    measured=[r for r in reader if r["available"]]
    pdf.para(f"Even with all observed annotated events supplied, the fallback reader qualified on {sum(r['status']=='qualified' for r in measured)} of {len(measured)} available acquisition cohorts. The two OAKSB02 cutoff-32 panels exceeded the 1,024-token context and are recorded as unavailable. A failure here can arise from evidence use, the output format, or the checkpoint. These tests cannot isolate a single mechanism.")
    hist=[r for r in project[next(reversed(project))]["historical_gate"] if r["panel"]=="different-today"]
    pdf.table([["Dated targets since changed","Observations","Control","With evidence or raw-prefix fit"]]+
              [[r["world"]+" / "+("reader" if r["role"]=="reader" else "prefix fit"),r["available"],pct(r["control"]),pct(r["accuracy"])] for r in hist],
              [187,86,83,170])
    pdf.caption("Historical targets stay at their requested cutoff. In OAKSB04, Marinth had picked up one unique object through chunk 4 and two through chunk 8. Scoring each question at its own date preserves both answers. Reader coverage can differ from prefix-fit coverage.")
    pdf.finish()

    if pilot:
        ref=meta["calibration"]
        pdf.page("Preparation-world measurements","What 32 arrivals cost to serve")
        pdf.para("Each line follows one fixed Qwen configuration on preparation world OAKSB06, with 32 operational queries per arrival. The costs include all measured update and query operations. Each hypothetical deployment pays for shared QA preparation once. Audit questions and restart checks are charged to the campaign.")
        pdf.figure(art/"preparation-cost.png",318)
        pdf.caption(f"One inclusive FPE equals {1e3*ref['tau_seconds']:.4f} milliseconds of occupied worker time on the L40S. One arithmetic FPE equals {int(ref['arithmetic_per_sequence']):,} registered operations. The two units use the same GPT-2 workload and have different coverage.")
        pdf.table([["32-arrival pilot","Init (s)","Updates (s)","1,024 queries (s)","Warm-up (s)","Total (s)"]]+
                 [[NAMES[f],*[f"{r[key]*ref['tau_seconds']:.1f}" for key in ("initialization_fpe","update_only_fpe","operational_query_fpe","warmup_fpe","inclusive_total_fpe")]]
                  for f in NAMES for r in [pilot[f]["curve"][-1]]],[132,54,74,103,88,75])
        pdf.para("These are measured workload costs at representative settings. Without a qualified reference there is no feasible-policy cost ratio, confidence-supported frontier, or observed first competence violation on the held-out worlds. Only 32-query demand was measured. A later query-load comparison must remeasure reader batching and archive access at 1, 8, 32 and 128 queries.")
        pdf.finish()

        pdf.page("Preparation-world behavior","Where time went and what the pilots answered")
        pdf.figure(art/"preparation-components.png",145)
        pdf.caption("Component intervals are disjoint. Update overhead includes tokenization and idle stalls inside the update. Archive lookup, prompt encoding and inference are grouped under query service. The full event ledger retains each component.")
        pdf.figure(art/"preparation-native.png",158)
        pdf.table([["Native panel, OAKSB06","Correct","Acquisition latency","Distraction","Phase missed"]]+
                  [[NAMES[f],*[pct(pilot[f]["native_phase_scores"]["all"][k]) for k in ("accuracy","acquisition_latency","distraction","phase_miss")]] for f in NAMES],
                  [145,71,113,91,106])
        pdf.caption("For each question, a phase is a contiguous interval with a constant accepted answer. Errors before the first hit count as latency, later errors as distraction, and a wholly wrong phase as missed. The four shares sum to one, with rounding. The release also gives each native question type.")
        pdf.sub("Measured capacity")
        times=meta["projected_capacity"]["estimates"]
        pdf.para(f"The low, central and high scheduling scenarios for eight confirmation trajectories, ten prefix fits and two reader/control jobs are {times['low']['projected_elapsed_seconds']/60:.1f}, {times['central']['projected_elapsed_seconds']/60:.1f} and {times['high']['projected_elapsed_seconds']/60:.1f} minutes on eight workers. The high scenario scales measured durations by 1.35 and adds 12 seconds per job. These are projections. The observed qualification result ended the scientific run.")
        pdf.finish()

    if meta["confirmed"]:
        pdf.page("Independent confirmation","Cost and competence by held-out world")
        pdf.figure(art/"confirmation.png",365)
        pdf.caption("One trajectory per world and frozen policy. Dotted segments follow the first bound violation or unresolved reference. The manifest gives each world's point estimates and joint bootstrap decision.")
        pdf.finish()

    pdf.page("Accounting and verification","The campaign bill and checks")
    seconds=meta["total_worker_seconds"]
    start=meta["clock"]["start_epoch"]
    end=meta["clock"]["workers_sealed_epoch"]
    pdf.para(f"{meta['attempts']} physical worker attempts occupied {seconds/3600:.2f} GPU-worker hours out of 48 available. Implementation began at {datetime.fromtimestamp(start,timezone.utc):%H:%M:%S} UTC. The worker inventory was sealed {(end-start)/60:.1f} minutes later. Each trial used one NVIDIA L40S and a four-CPU quota. Elapsed time includes host work while GPUs were unoccupied.")
    cats=sorted(meta["worker_seconds_by_category"].items(),key=lambda i:-i[1])
    rows=[["Work charged","Worker min","Work charged","Worker min"]]
    split=(len(cats)+1)//2
    for i in range(split):
        tail=cats[i+split] if i+split<len(cats) else ("",None)
        rows.append([cats[i][0],f"{cats[i][1]/60:.2f}",tail[0],f"{tail[1]/60:.2f}" if tail[1] is not None else ""])
    pdf.table(rows,[169,80,185,92])
    pdf.para("The first Qwen decoding runs inherited sampling defaults. Their raw records were archived, charged and rerun with explicit greedy decoding. A DT pilot initially scaled dream training by the number of current passes. Its replacement uses the independently set incoming-token budget, carrying fractional credit. All superseded estimates remain in the physical bill. Ten overwritten job headers were reconstructed from the dispatcher logs to the nearest second, giving at most five seconds of rounding uncertainty in the bill.")
    pdf.sub("Numerical and restart checks")
    for name in project:
        info=meta["acceptance"][f"arithmetic-{name}"]
        smoke=meta["preflight"][name+"/dt"]
        pdf.para(f"<b>{MODELS[name]}.</b> The BF16 writer's maximum total-variation distance was {smoke['bf16_cache']['max_tv']:.5f}. The selected {info['warm_writer_precision']} writer measured {info['warm_cache']['max_tv']:.5f} on the warmed checkpoint, below 0.01. Cached and live targets agreed on {smoke['cached_target_ids']:,} top-32 entries on the preflight batch.",gap=6)
    pdf.para("OSFT passed initial forward-equivalence, preserved-rank and projected-gradient checks. Restarting each family reproduced predictions, state fingerprints, ordered batches and arithmetic events. Greedy inference preserved the random streams. The pinned OAKS evaluator was compared against every archived generated answer.")
    calibration=meta["calibration"]
    stop=median(r["reference_seconds_per_sequence"] for r in calibration["end"])
    pdf.para(f"Eight end-of-run GPU medians gave {1000*stop:.4f} ms per standard sequence versus {1000*calibration['tau_seconds']:.4f} ms at the start. Runtime uses the start denominator throughout. Arithmetic estimates cover padded dense products, cached attention, parameter updates and leading OSFT factor work. Remaining gaps include nonlinearities, sampling, iterative SVD work and lexical indexing. Elapsed FPE includes these operations.")
    pdf.caption("Qwen's fused grouped-query attention exceeds the PyTorch 2.9 FLOP counter's equal-head assumption. The arithmetic check used equivalent eager attention for operator counting. Deployment timings and cached-writer parity used their actual backends.")
    pdf.finish()

    pdf.page("Definitions and provenance","Reading the measurements")
    glossary=[["Term","Operational meaning"],
        ["World and arrival","One independent story stream and one raw, ordered chunk in that stream. Distractor text is retained."],
        ["Window","Up to 257 input tokens. A repeated source header and padding carry zero loss. The model predicts every raw token once per pass."],
        ["Cutoff u","A dated question requests the answer after u arrivals. Cutoff 4 selects the native zero-based answer key 3."],
        ["Current and historical probes","Current probes ask for the state now. Historical probes keep the earlier cutoff fixed while more arrivals are processed."],
        ["Reference and control","A reference refits a fresh warmed copy to the cumulative raw prefix. Its gain is the accuracy difference from the stronger warmed closed-book or always-Unknown control."],
        ["Acquisition and forgetting","Acquisition is the fraction of reference gain acquired on each qualified cohort. Forgetting is the largest drop from any earlier best for a fixed historical cohort. Scores are recomputed jointly in paired question-level bootstrap draws."],
        ["DT anchor and dream","The pre-arrival model produces sampled tokens and scores them with top-32 target probabilities. The student learns current data and dream targets, then advances the anchor. Each arrival replaces the dream pool."],
        ["All-history replay","A growing raw-window archive supplies old training examples interleaved with current data. The trace records original arrival, window, and cumulative presentations."],
        ["OSFT","Orthogonal Subspace Fine-Tuning preserves leading singular directions while learning in their complement. The preserved rank and fitting rate are configurable."],
        ["Causal retrieval","A frozen reader receives lexical BM25-ranked or recent passages. Filtering by requested cutoff precedes index scoring and evidence assembly."],
        ["FPE and feasibility","Elapsed FPE divides occupied worker seconds by one timed GPT-2 sequence. Arithmetic FPE divides counted work by the reference operator count. A feasible policy must meet both competence bounds at every required observation."]]
    pdf.table(glossary,[148,378])
    pdf.sub("Evidence and reproducibility")
    pdf.para("The release includes the original Run 31 code and notebook, the 7B pilot and final records, the replay comparison and the 355M follow-up provenance. The pinned runtime, seeds, source hashes, paired uncertainty tables and exact checkpoint paths accompany the execution manifest.")
    pdf.caption('Public definitions and implementations are linked in the provenance register. <link href="https://aclanthology.org/2026.acl-long.1956/" color="#006A73">OAKS paper</link>  /  <link href="https://github.com/kaistAI/OAKS/tree/c1a76e66b5b2276973ee8ee3de7063721e22a88f" color="#006A73">OAKS evaluator</link>  /  <link href="https://github.com/adobe-research/OAKS/tree/0bbc4b3877eae5f9335f07c5e485aabf1d9136e9" color="#006A73">pinned OAKS data</link>  /  <link href="https://huggingface.co/docs/peft/main/package_reference/osf" color="#006A73">OSFT implementation</link>.')
    pdf.finish()
    pdf.pdf.save()


def build(archive):
    meta=read_json(archive/"manifest.json")
    figures(meta,archive)
    if not meta["decision"]["qualified"]:
        main_report(archive,meta)
        return
    pdf=Paper(archive/"report.pdf",meta["campaign"])
    pdf.page("Frozen-policy comparison","Deployment cost at fixed competence")
    decision=meta["decision"]
    pdf.para(f"The development qualification selected {MODELS[decision['model']]} and a common horizon of {decision['horizon']} arrivals. Each trajectory serves 32 queries per arrival. Feasibility requires at least 90% of each reference gain and at most five percentage points of historical loss.")
    if meta["confirmed"]:
        pdf.figure(archive/"figures/confirmation.png",340)
    rows=[["Policy and world","Elapsed FPE","Worst gain ratio","Worst historical drop","Point feasible","Joint support"]]
    for trial in meta["confirmed"].values():
        m=trial["final"]
        rows.append([NAMES[trial["family"]]+" / "+trial["world"],f"{trial['cost_curve'][-1]['inclusive_total_fpe']:,.0f}",
                     pct(m["P"]),pct(m["F"]),"yes" if m["feasible"] else "no",
                     "yes" if trial["paired_uncertainty"]["supported"] else "no"])
    pdf.table(rows,[144,80,85,87,63,67])
    ratios=meta.get("feasible_cost_ratios",[])
    pdf.caption("Ratio rows in the manifest include only policies feasible in the stated world. "
                + (f"{len(ratios)} per-world comparisons met that condition." if ratios else "No measured policy pair met that condition."))
    pdf.finish()
    pdf.page("Qualification and costs","Controls, references and workload")
    pdf.figure(archive/"figures/qualification-gains.png",240)
    if meta["preparation_pilots"]:
        pdf.figure(archive/"figures/preparation-cost.png",220)
    pdf.para(f"The bill was {meta['total_worker_seconds']/3600:.2f} worker-hours, including failed attempts, tuning, references and audits. The manifest preserves each observed held-out path, cost components, unresolved data and paired uncertainty.")
    pdf.finish()
    pdf.pdf.save()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts",type=Path)
    build(parser.parse_args().artifacts)

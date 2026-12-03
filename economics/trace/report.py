"""Typeset the completed overnight comparison using its measured artifacts."""
import argparse
import csv
import json
import tarfile
from hashlib import sha256
from tempfile import TemporaryDirectory
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Image,PageBreak,Paragraph,SimpleDocTemplate,Spacer,Table,TableStyle

from .plots import NAMES, figures, matched_exposure_plot
from .report_diagrams import chronology, dream_graph, token_routing
from .report_glossary import GLOSSARY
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
    training=f"{passes} current pass{'es' if passes!=1 else ''}, learning rate {config['lr']:g}."
    if family=="dt":
        return (f"{training} Write {config['written_ratio']:g} and train on {config['practice_ratio']:g} dream tokens "
                f"per incoming token. Use {config['final_fraction']:.0%} of dream practice in final consolidation.")
    if family=="replay":
        if not config["replay_ratio"]:
            return f"{training} Zero archived examples replayed."
        sampling="recency-weighted" if config["recency"] else "uniform"
        unit = "example" if config["replay_ratio"] == 1 else "examples"
        return f"{training} Replay {config['replay_ratio']:g} archived {unit} per incoming example with {sampling} sampling."
    return f"{training} Preserve {config['rank']:.0%} of the projection rank."


def report(out, summary, runs, freeze, example):
    doc=SimpleDocTemplate(str(out/"report.pdf"),pagesize=letter,rightMargin=42,leftMargin=42,topMargin=39,bottomMargin=42,
                          invariant=1, title="The cost of continual instruction learning on TRACE",author="Dreaming Transformer economics series")
    styles={name:ParagraphStyle(name,fontName=font,fontSize=size,leading=lead,textColor=colors.HexColor(color),spaceAfter=space)
            for name,font,size,lead,color,space in [("title","Helvetica-Bold",23,27,NAVY,11),("head","Helvetica-Bold",17,21,NAVY,9),
               ("sub","Helvetica-Bold",11,15,TEAL,5),("body","Helvetica",10,14,NAVY,7),("note","Helvetica",9,12,GRAY,6), ("code","Courier",8.6,11,NAVY,5)]}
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
    para("The cost of continual learning on TRACE","title")
    para("Executive summary","head")
    para("Can a model reduce the cost of learning a stream of new instructions by practicing on text it generates for itself? In two earlier 38-day experiments, nightly dreaming with a seven-billion-parameter model preserved 86.3% and 88.8% of its improvement on Dutch after 18 days without Dutch. It used an average of 121.6 GPU-hours per run, compared with 39.5 for ordinary training. Those results concerned next-token prediction. Here we test whether dreaming can deliver a specified level of instruction following and retention at a lower total cost.")
    para("We started four methods from the same Qwen2.5-0.5B-Instruct checkpoint. Each received 50 arrivals of 20 labeled examples, rotating among eight TRACE datasets. A Dreaming Transformer (DT) practiced on its own generated text. Replay revisited labeled examples. Orthogonal Subspace Fine-Tuning (OSFT) protected selected weight directions. Retrieval supplied earlier examples to a frozen reader. Each method paid for its initialization, updates and 32 prescribed answers per arrival.")
    para("We set two requirements before searching. On tasks with a measurable reference gain, a method had to achieve at least 90% of what a model learned from the same examples of that task alone. After learning a task, the method could lose at most five native-score points from its earlier best on the same test panel. We tuned each family separately, froze one setting per family and tested all four on two held-out schedules.")
    para("All eight runs finished. Every method missed a requirement by the third arrival on both schedules. DT first lost an earlier skill. The other methods first fell short of the new skill's acquisition target. At arrival 50 OSFT had the highest average task score on both schedules. That average conceals the early failures. Since no method satisfied the requirements across the measured horizon, these runs cannot establish which method costs least at equal competence.")
    para("What the comparison measures","sub")
    para("The cost curves show what each attempted policy spent, including the work of answering queries. The source trajectories show where learning on another task helped, where earlier performance fell, and how much returned after further exposure. The two schedules share a test set and use different training examples and orders. They describe two observed histories of this benchmark.", "body")
    story.append(PageBreak())
    para("Data and the two training schedules","head")
    para("A source is one of the eight TRACE datasets below. We used the authors' 500-training-row edition. Each seed independently shuffles the training rows within a source and the source order in each rotation. The harness keeps source IDs for measurement. The learner receives the original instructions, their answers and the common arrival boundary. It uses one policy across the stream.")
    metrics = {"C-STANCE":"Chinese stance · label accuracy","FOMC":"US monetary policy · label accuracy",
               "MeetingBank":"Meeting summary · ROUGE-L F1","Py150":"Python completion · edit similarity",
               "ScienceQA":"Science question · choice accuracy","NumGLUE-cm":"Common numerical reasoning · exact match",
               "NumGLUE-ds":"Domain numerical reasoning · exact match","20Minuten":"German simplification · SARI"}
    counts = freeze["campaign"]["counts"]
    tab(["Source","Task and native measure","Unique train","Dev groups","Test groups"],
        [[name, metrics[name], counts[name]["unique_train"], counts[name]["dev"], counts[name]["test"]] for name in SOURCES],
        [87,221,73,69,72])
    para("Across the eight sources there are 4,000 labeled training rows, 3,724 distinct training prompts counted within source, 717 development groups and 767 test groups. We remove training prompts from both evaluation sets and exclude test prompts from development. Repeated evaluation prompts share one group and its accepted answers.")
    img("arrival-timeline.png",477,318)
    para("Figure 1. Read each seed left to right across a row, then down. Each cell is one 20-example arrival. Sta = C-STANCE, Fed = FOMC, Mtg = MeetingBank, Py = Py150, Sci = ScienceQA, CM and DS = the two NumGLUE sources, DE = 20Minuten. The outlined cell supplies the worked example on the next page. Arrival 48 ends equal exposure at 120 examples per source.","note")
    story.append(PageBreak())
    para("What the model sees at one arrival","head")
    para("After the 20 labeled rows, service answers 16 prompts from the current source and 16 from sources already seen, in batches of eight. All 32 come from the current source on the first arrival. An independent audit then compares generated text with held-out answers.")
    img("train-test-tokens.png",485,237)
    para("Figure 2. Each lane is one sequence. P opens the system and user turns, H ends the user turn and opens the assistant turn. Training right-pads separate rows in batches of up to four. Inference left-pads with an attention mask. The model sees at most 2,048 input tokens. Oversized questions retain their beginning and end. Training uses up to 511 answer tokens plus END. Greedy decoding stops by 512 generated tokens.","note")
    def literal(value):
        return escape(value).replace("\n", "<br/>")
    train, test, retrieved = example["train"], example["test"], example["retrieval"]
    para(f"A recorded example · seed {example['seed']}, arrival {example['arrival']}, {escape(example['source'])}","sub")
    para(f"Training row {train['row']}, printed as supplied.","note")
    para(literal(train["prompt"]), "code")
    active = [x for x in train["labels"] if x != -100]
    para(f"The {len(train['ids'])}-token training sequence has {len(train['ids'])-len(active)} masked prompt positions. The supervised IDs {active} encode the gold answer {escape(train['answer'])} followed by END. END and PAD share ID {example['stop']}. Their masks distinguish their roles. P and H occupy {len(example['prefix_ids'])} and {len(example['suffix_ids'])} tokens.")
    para("The literal P and H strings below use a visible backslash-n for a newline. Within the user turn retrieval concatenates Example, the clipped training question, Answer, the clipped training answer and two newlines per demonstration. The best-ranked fitting demonstration sits nearest the query.", "note")
    para(literal("P = " + repr(example["prefix"]) + "\nH = " + repr(example["suffix"])), "code")
    para(literal(test["prompt"]), "code")
    para(f"On this {len(test['ids'])}-token held-out query the reference answer was <b>{escape(test['answers'][0])}</b>. DT generated <b>{escape(test['generated']['dt'])}</b>. Retrieval added {retrieved['evidence_tokens']} tokens from {len(retrieved['blocks'])} available demonstrations, all from this NumGLUE-cm arrival, and generated <b>{escape(repr(test['generated']['retrieval']))}</b>. Both received zero exact-match credit. The accompanying stream-example.json records the full inputs and demonstration origins.","note")
    story.append(PageBreak())
    para("How the four policies learn and answer","head")
    para("Earlier seven-billion-parameter tests shaped the implementation. On the matched pilot day, cached anchor targets took 1,465 seconds and 20.39 GB per GPU. Live targets took 1,679 seconds and 25.48 GB. Fresh scoring reproduced all 524,288 checked probabilities and IDs. A separate replay study found that interleaving old and new examples helped relative to putting the same old batches at the end. On the 355M model, spacing rereads improved initial learning. We tested these schedules again with the TRACE reader, tokenizer and workload.")
    img("dream-state-flow.png",505,179)
    para("Figure 3. The learner starts from the anchor. DT holds that anchor fixed during the arrival. A key/value cache accelerates generation. The writer discards the first 16 sampled tokens, then the anchor scores the retained sequences in fresh forward passes. Each token position has 32 cached teacher probabilities and a residual probability mass. Practice can revisit the same position. The updated model supplies the next anchor and the next arrival replaces the pool.","note")
    para("On the actual Qwen model, the BF16 writer reached a maximum total-variation distance of 0.0451 from full forwards. The FP16 math-attention writer reached 0.00818, within the registered 0.01 tolerance, and the teacher scored in BF16. Fractional writing and practice quotas carry forward. Shuffled additional current passes and interleaved practice precede final consolidation.")
    para("Replay samples labeled rows from the growing archive of past arrivals and interleaves them with current rows. The archive then gains all 20 current rows. OSFT protects leading singular directions in attention and feed-forward projections, trains the remaining components with SGD, and materializes a dense reader for queries. DT and replay use Adam. The frozen retrieval reader indexes rows observed through the current arrival, ranks demonstrations by BM25 token overlap, and prepends the selected examples before the query.")
    para("Policies frozen after development","sub")
    selected=[]
    for f in NAMES:
        d=freeze["development"][f]
        result="Passed" if d["feasible"] else f"Missed by {d['violation_points']:.1f} points"
        selected.append([NAMES[f],policy_description(by[f,CONFIRM[0]]["setting"]),result])
    tab(["Family","Selected setting","Development bounds"],selected,[96,313,113])
    story.append(PageBreak())
    para("What happened on confirmation","head")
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
    para("We audited every source on its full panel before training and after arrivals 8, 24, 48 and 50. At other arrivals we audited the sources already seen and the next source on fixed 32-group panels. The active source also received a full audit on visits 1, 3, 6 and 7. The confirmation curves follow the same test prompts over time. Development used separate prompts for policy selection.")
    para("DT first lost retention at arrival 3 on both schedules. On seed 101 its ScienceQA panel fell from 11 correct of 32 to eight. On seed 202 its C-STANCE panel fell from 12 of 32 to zero. Since each correct classification on a 32-group panel contributes 3.125 points, two fewer correct answers already exceed the five-point allowance.")
    para("Replay first missed acquisition on FOMC for seed 101 and NumGLUE-cm for seed 202. OSFT and retrieval first missed MeetingBank on seed 101 and NumGLUE-cm on seed 202. OSFT came close on the latter, scoring 7.41 against a target of 7.78. Its later scores could improve the final average while these earlier losses still counted.")
    para("Every method also encountered one unresolved 20Minuten reference gain on each schedule, at arrival 19 for seed 101 and arrival 42 for seed 202. The earlier measured failures already establish that each policy missed the registered bounds.")
    para("Selection used the longest scored development horizon in each family. Among resolved candidates, the lowest-cost feasible policy took priority, followed by the policy with the smallest worst bound violation.","note")
    para(f"The experiment recorded {summary['physical_jobs']} physical GPU-worker attempts and {summary['gpu_worker_hours']:.2f} occupied GPU-hours. "
         f"Confirmation and final analysis finished {time_label(summary['completion_epoch'])}. The delivery deadline was Dec 03, 06:00 PST.","note")
    story.append(PageBreak())
    para("Deployment cost over time","head")
    img("cost-by-arrivals.png",510,230)
    img("cost-by-tokens.png",510,230)
    para("Each line is one frozen method on one held-out schedule. A cross marks its first measured competence miss. An open square marks its first unresolved reference or missing audit. "
         "The dotted line at arrival 48 marks equal exposure of 120 examples per source. The final two visits add 40 examples.","note")
    para(f"One forward-pass equivalent (FPE) measured {1000*summary['tau_start']:.4f} ms per unpadded 256-token GPT-2 sequence at the start "
         f"and {1000*summary['tau_end']:.4f} ms at the end. The comparison uses synchronized worker time, including method-dependent CPU work. "
         "The separate arithmetic counts cover dense forward and gradient operations and describe their gaps in the event ledger.","note")
    for seed in CONFIRM:
        story.append(PageBreak())
        para(f"Retention through 50 arrivals · seed {seed}","head")
        img(f"source-scores-{seed}.png",505,443)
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
        img("matched-exposure.png",480,222)
        para("At each registered return visit, the mixed and source-only models have received identical examples from the active source. "
             "The horizontal axis counts incoming tokens from intervening sources. The vertical difference measures the cost or benefit in native score of learning those sources as well.","note")
    story.append(PageBreak())
    para("Source-only learning and campaign cost","head")
    q=freeze["reference"]; eligible=sum(v["required"] for v in q["cells"].values())
    para(f"Development selected a common reference learning rate of {q['rate']:.0e}. Each reference started from the public Qwen model and made one supervised pass through each arrival of its source, in the same order as the mixed learner. "
         f"Positive paired lower bounds qualified {eligible} of {len(q['cells'])} registered development cells across seven sources. All eight sources entered the retention checks.")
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
    story.append(PageBreak())
    para("Interpretation and limits","head")
    para("A method can learn rapidly from a new source and still lose ground before that source returns. Across sources, DT gained 16.5 and 17.5 points on the first visit in the two schedules. Its average change while a source was absent was -6.5 and -4.3 points. Replay averaged +0.2 and +2.2 points over those absences. The worst decline matters for the registered retention rule, even when a source later recovers or the average change is positive.")
    para("Changing the acceptance rule changes the scientific question. The sensitivity table recomputes the point estimates at 80%, 90% and 95% of the reference gain and at retention allowances of 2.5, 5 and 10 points. Even ten points falls below every trajectory's observed worst decline. Relaxing the acquisition fraction alone therefore cannot produce a feasible policy on these runs. The unresolved references also prevent a complete comparison at those cells.")
    para("The tasks measure different behaviors on a common 0–100 display scale. For example, an exact-format numeric answer and a better German simplification earn credit in different ways. Truncation also varies by source. Only 36.5% of MeetingBank prompt tokens and 65.5% of Py150 prompt tokens survived the common input limit on the measured training rows. The two seeds change both examples and order, so the effect of order alone remains unknown.")
    para("The pilot used next-token prediction on unlabeled text. A preceding OAKS campaign tested acquisition of dated raw facts and its evidence readers cleared zero of 18 measurable acquisition cohorts. TRACE instead supplies labeled instructions and task-native scorers. The present results concern the four selected recipes, the observed horizon and this query load. Only the settings with time to complete the registered search entered the final selection.")
    para("Sources and reproducibility","sub")
    para('Wang and colleagues. <a href="https://arxiv.org/abs/2310.06762" color="#175e63">TRACE benchmark and native evaluations</a>. Task definitions, dataset splits and scorers come from the <a href="https://github.com/BeyonderXX/TRACE/tree/462e39f616134f4f819efeb3baea8638c03c7db4" color="#175e63">pinned TRACE revision</a>. The stream order, competence requirements and cost accounting are specific to this experiment.',"note")
    para('The common reader is the <a href="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775" color="#175e63">pinned Qwen checkpoint</a>. The <a href="https://huggingface.co/docs/peft/main/package_reference/osf" color="#175e63">PEFT OSF reference</a> describes protection of leading singular directions. The executable release fixes the exact parameter settings and implementation.',"note")
    para("Earlier measurements are recorded in economics/references/scaling/phase1_pilot.md, experiment1.md and retention_comparison.md. The 355M results are in the primary project roadmap. The preceding qualification study is in economics/artifacts/oaks-babi-001/report.pdf.","note")
    para("The TRACE artifact directory contains the frozen manifest, raw predictions, references, timing events, replay counts and all attempted settings. SHA256SUMS covers the release files. To reproduce these figures and this paper from the checked-in measurements, run the following from the economics worktree.","note")
    para("python -m economics.trace.report", "code")
    for section, entries in GLOSSARY:
        story.append(PageBreak())
        para("Glossary","head")
        para(section,"sub")
        for term, definition in entries:
            para(f"<b>{escape(term)}</b> &nbsp; {escape(definition)}")
    def footer(c,document):
        c.setStrokeColor(colors.HexColor("#cbd2da"));c.line(42,30,570,30)
        c.setFillColor(colors.HexColor(GRAY));c.setFont("Helvetica",8)
        c.drawString(42,17,"Dreaming Transformer economics  /  TRACE-001")
        c.drawRightString(570,17,f"{document.page}")
    doc.build(story,onFirstPage=footer,onLaterPages=footer)


def publish_render(staged: Path, destination: Path) -> None:
    """Replace rendered files and update only their entries in an existing release inventory."""
    files = sorted(staged.iterdir())
    inventory = destination / "SHA256SUMS"
    if inventory.is_file():
        sums = {name: digest for digest, name in (line.split("  ", 1) for line in inventory.read_text().splitlines())}
        sums.update({file.name: sha256(file.read_bytes()).hexdigest() for file in files})
        (staged / inventory.name).write_text("".join(f"{sums[name]}  {name}\n" for name in sorted(sums)))
    for file in files:
        file.replace(destination / file.name)
    if (staged / inventory.name).exists():
        (staged / inventory.name).replace(inventory)


def render_report(out: Path) -> None:
    """Rebuild the publication from the frozen, checked-in experimental record."""
    summary = json.loads((out / "summary.json").read_text())
    frozen = json.loads((out / "frozen.json").read_text())
    example = json.loads((out / "stream-example.json").read_text())
    runs = []
    for family, choice in frozen["selected"].items():
        with tarfile.open(out / f"raw-confirmation-{family}.tar.gz", "r:gz") as archive:
            for seed in CONFIRM:
                member = f"analysis/confirmation/{family}-{choice}/{seed}/through-50-draws-2000.json"
                record = json.load(archive.extractfile(member))
                item = next(r for r in summary["trajectories"] if (r["family"], r["seed"]) == (family, seed))
                if item["candidate"] != choice or [v["arrival"] for v in record["details"]] != list(range(1, 51)):
                    raise ValueError(f"Confirmation record disagrees with frozen schedule for {family}, seed {seed}")
                runs.append(dict(item, details=record["details"]))
    with (out / "matched-exposure.csv").open(newline="") as handle:
        points = [dict(row, seed=int(row["seed"]), intervening_tokens=int(row["intervening_tokens"]) if row["intervening_tokens"] else None,
                       mixed_minus_source_only=float(row["mixed_minus_source_only"])) for row in csv.DictReader(handle)]
    with TemporaryDirectory(dir=out) as scratch:
        staged = Path(scratch)
        figures(staged, runs)
        matched_exposure_plot(staged, points)
        chronology(staged, runs, example)
        token_routing(staged)
        dream_graph(staged)
        report(staged, summary, runs, frozen, example)
        publish_render(staged, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=render_report.__doc__)
    parser.add_argument("artifact_dir", nargs="?", type=Path,
                        default=Path(__file__).resolve().parents[1] / "artifacts" / "trace-001")
    render_report(parser.parse_args().artifact_dir)

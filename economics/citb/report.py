"""Render the short scientific report from the measured confirmation records."""

from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

from .files import CONFIG, ROOT, file_hash, read
from .figures import NAMES, curves, frontier_plot
from .publication import export, publish_answers


def signed(x):
    return f"{x:+.1f}".replace("-", "−")


def interval(m):
    return f"{signed(m['value'])} [{signed(m['low'])}, {signed(m['high'])}]"


def paper(output, manifest, studies):
    """Render the paper from the frozen development decision and paired confirmation runs."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.platypus import Paragraph, Table, TableStyle

    fonts = Path("/usr/share/fonts/truetype/dejavu")
    for name, filename in (
        ("Body", "DejaVuSans.ttf"),
        ("Bold", "DejaVuSans-Bold.ttf"),
        ("Display", "DejaVuSerif.ttf"),
    ):
        pdfmetrics.registerFont(TTFont(name, str(fonts / filename)))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="Bold")
    c = Canvas(str(output / "report.pdf"), pagesize=letter, invariant=1)
    finished = datetime.fromtimestamp(manifest["complete"]["completed_epoch"], timezone.utc)
    c.setDateFormatter(lambda *_: finished.strftime("D:%Y%m%d%H%M%S+00'00'"))
    c.setTitle("Dreaming on continual instruction tasks at 124M parameters")
    c.setAuthor("Dreaming Transformer research project")
    margin, width = 46, 520
    ink, muted, accent = ("#1c2e35", "#486067", "#22646a")
    page = 0

    def label(x, y, s, color=muted, size=8.3, font="Body"):
        c.setFillColor(colors.HexColor(color))
        c.setFont(font, size)
        c.drawString(x, y, s)

    def paragraph(y, s, *, size=10, leading=15, font="Body", color=ink, x=margin, w=width):
        style = ParagraphStyle(
            "p", fontName=font, fontSize=size, leading=leading, textColor=colors.HexColor(color)
        )
        box = Paragraph(s, style)
        _, height = box.wrap(w, 680)
        if y - height < 37:
            raise ValueError(f"Report page {page} overflow: {s[:65]}")
        box.drawOn(c, x, y - height)
        return y - height - 9

    def top(title):
        nonlocal page
        if page:
            c.showPage()
        page += 1
        label(margin, 758, "Dreaming Transformers   /   continual instruction learning", accent, 8.5, "Bold")
        c.setStrokeColor(colors.HexColor("#b3c6c6"))
        c.line(margin, 746, margin + width, 746)
        label(margin, 24, "GPT-2 124M   ·   CITB pilot", muted, 8)
        c.setFont("Body", 8)
        c.drawRightString(margin + width, 24, str(page))
        return paragraph(727, title, size=22, leading=27, font="Display") - 3

    def sub(y, s):
        return paragraph(y, s, size=12.2, leading=16, font="Bold", color=accent)

    def draw_table(y, rows, widths):
        table = Table(rows, colWidths=widths, hAlign="LEFT", repeatRows=1)
        table.setStyle(
            TableStyle(
                [
                    ("FONTNAME", (0, 0), (-1, 0), "Bold"),
                    ("FONTNAME", (0, 1), (-1, -1), "Body"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.3),
                    ("LEADING", (0, 0), (-1, -1), 11),
                    ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(ink)),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfeceb")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6f5")]),
                    ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 4.2),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4.2),
                ]
            )
        )
        _, h = table.wrap(width, 650)
        if y - h < 37:
            raise ValueError("Report table exceeds page")
        table.drawOn(c, margin, y - h)
        return y - h - 13

    def figure(y, filename):
        img = ImageReader(str(output / filename))
        iw, ih = img.getSize()
        height = width * ih / iw
        c.drawImage(img, margin, y - height, width, height, mask="auto")
        return y - height - 10

    def study(h, o):
        return next(s for s in studies if s["horizon"] == h and s["order"] == o)

    def ends(h, p):
        return [study(h, o)["series"][p][-1] for o in (2, 3)]

    def paired_text(h, p, k):
        return " and ".join(interval(v["versus_sequential"][k]) for v in ends(h, p))

    def direct(h, method, control, metric):
        return " and ".join(
            interval(
                next(
                    r[metric]
                    for r in study(h, order)["paired_policies"]
                    if r["method"] == method and r["control"] == control and r["stage"] == h
                )
            )
            for order in (2, 3)
        )

    def two(segments, fmt):
        return " and ".join(fmt(s) for s in segments)

    gate = manifest["complete"]["gate"]
    h = 19
    retention = [r["versus_sequential"]["BWT"] for r in ends(h, "dream-quarter")]
    replicated = sum(r["low"] > 0 for r in retention)
    opening_result = {
        0: "The two held-out orders left a retention advantage for quarter-dose dreaming unconfirmed.",
        1: "The paired interval resolved a retention benefit from quarter-dose dreaming on one held-out order.",
        2: "Quarter-dose dreaming reduced mean forgetting on both held-out orders.",
    }[replicated]
    y = top("Does dreaming preserve instruction learning at 124M parameters?")
    y = paragraph(
        y,
        "Nightly dreaming previously reduced mean forgetting on text prediction from 0.2713 to 0.0690 nats per token at this model size. Here the model must generate a useful answer from an instruction. We trained the same GPT-2 initialization on 19 successive dialogue tasks and compared six ways of spending additional compute.",
    )
    y = paragraph(
        y,
        f"{opening_result} Its backward transfer improved by <b>{paired_text(h, 'dream-quarter', 'BWT')}</b> ROUGE-L points relative to sequential fine-tuning on orders 2 and 3. The mean score immediately after a task’s own lesson changed by {direct(h, 'dream-quarter', 'sequential', 'attained_gain')} points. The final mean score differences were {paired_text(h, 'dream-quarter', 'AR')}. Brackets give paired 95% prompt intervals.",
    )
    y = sub(y, "Held-out results after 19 tasks")
    table_rows = [
        [
            "Practice",
            "ROUGE-L\norder 2 / 3",
            "Forward transfer\norder 2 / 3",
            "Backward transfer\norder 2 / 3",
            "Update minutes\norder 2 / 3",
        ]
    ]
    for p in CONFIG["policies"]:
        pair = ends(h, p)
        table_rows.append(
            [
                NAMES[p],
                " / ".join(f"{v['AR']['value']:.1f}" for v in pair),
                " / ".join(f"{v['FWT']['value']:.1f}" for v in pair),
                " / ".join(signed(v["BWT"]["value"]) for v in pair),
                " / ".join(f"{v['cumulative_update_seconds'] / 60:.2f}" for v in pair),
            ]
        )
    y = draw_table(y, table_rows, [124, 84, 100, 111, 101])
    y = paragraph(
        y,
        "ROUGE-L measures overlap with a reference answer. Forward transfer is the raw score just before first exposure. Backward transfer is the change on earlier tasks since their own lessons. Update time includes model startup, learning and consolidation.",
        size=9,
        leading=13,
        color=muted,
    )
    seq, dt = (ends(h, p) for p in ("sequential", "dream-full"))
    y = sub(y, "What the extra compute bought")
    ratios = [d["cumulative_update_seconds"] / s["cumulative_update_seconds"] for d, s in zip(dt, seq)]
    y = paragraph(
        y,
        f"Full-dose dreaming used {ratios[0]:.1f}× and {ratios[1]:.1f}× the update time of sequential training. Raising dreaming from quarter to full dose changed the final mean score by {direct(h, 'dream-full', 'dream-quarter', 'AR')} points. At the higher replay budget, storing earlier real examples changed the score by {direct(h, 'replay-full', 'dream-full', 'AR')} points relative to full-dose dreaming.",
    )
    decision = "qualified the 38-task extension" if gate["advance"] else "stopped the study at 19 tasks"
    y = paragraph(
        y,
        f"The development rule {decision}. Isolated fine-tuning gained {interval(gate['reference_gain'])} points and sequential backward transfer was {interval(gate['sequential_BWT'])}. Page 3 shows which combinations of acquisition and retention had a measured cost.",
    )

    y = top("Transfer and update cost as tasks arrive")
    y = figure(y, "resource-and-transfer-19.png")
    y = paragraph(
        y,
        "Figure 1. Each column follows one held-out order. Rows show mean answer score on learned tasks, change since each earlier task’s lesson, cumulative learning time and cumulative scoring time. The time axes use minutes on one L40S.",
        size=9,
        leading=13,
        color=muted,
    )
    y = sub(y, "Learning a new task")
    y = paragraph(
        y,
        f"Full-dose DT changed the mean gain during a lesson by {paired_text(19, 'dream-full', 'lesson_gain')} points versus sequential training. Its change in forward transfer relative to sequential was {paired_text(19, 'dream-full', 'forward_gain')} points. Forward transfer uses the model immediately before it receives that task’s training examples.",
    )
    larger = [
        next(r for r in study(19, o)["expanded_summary"] if r["policy"] == "dream-full" and r["stage"] == 19)
        for o in (2, 3)
    ]
    y = paragraph(
        y,
        f"Full-dose dreaming changed backward transfer by {paired_text(19, 'dream-full', 'BWT')} points on the primary panel. With all {larger[0]['rows']:,} reserved test prompts at the milestone, the corresponding differences were {two(larger, lambda v: interval(v['versus_sequential']['BWT']))} points.",
        size=9.5,
        leading=14,
    )

    y = top("The cost of sustaining competence")
    y = figure(y, "competence-cost-19.png")
    y = paragraph(
        y,
        "Figure 2. Each cell asks whether any single fixed policy met both bounds at every boundary from the start. Each number is the lowest measured cost among qualifying policies. A question mark marks insufficient reference precision. Development used separate prompts from orders 2 and 3.",
        size=9,
        leading=13,
        color=muted,
    )
    y = sub(y, "Benchmark decision")
    hits = [
        sum(f["status"] == "measured" for f in study(19, o)["frontier"] if f["stage"] == 19)
        for o in (1, 2, 3)
    ]
    opening = study(19, 1)["references"][0]
    y = paragraph(
        y,
        f"At task 19, {hits[0]} of 9 targets had a measured cost in development. The two held-out orders yielded {hits[1]} and {hits[2]}. Over the development stream, the approximate differences detectable at 80% power were {gate['reference_gain']['detectable_80']:.1f} points for mean reference learning and {gate['sequential_BWT']['detectable_80']:.1f} for mean backward transfer.",
    )
    for order in (2, 3):
        example = [r for r in study(19, order)["frontier"] if r["acquisition"] == 0.75 and r["loss"] == 10]
        if all(r["status"] == "measured" for r in example):
            minutes = ", ".join(f"{r['seconds'] / 60:.2f}" for r in example)
            policy_note = (
                " Lower-budget real replay supplied all three observed minima."
                if all(r["cheapest"] == "replay-quarter" for r in example)
                else ""
            )
            y = paragraph(
                y,
                f"On order {order}, sustaining 75% of isolated learning with at most 10 points of mean loss cost {minutes} cumulative GPU minutes at 5, 10 and 19 tasks, respectively.{policy_note}",
                size=9.5,
                leading=13,
            )
    y = paragraph(
        y,
        f"The opening development task was {escape(opening['task'].split('_', 1)[1].replace('_', ' ').replace('pubmedqa', 'PubMedQA'))}. Its isolated reference gained {interval(opening['gain'])} points on {opening['primary_rows']} prompts. Using all {opening['expanded_rows']} reserved prompts gave {interval(opening['expanded_gain'])}. The approximate detectable difference fell from {opening['gain']['detectable_80']:.1f} to {opening['expanded_gain']['detectable_80']:.1f} points. Fixing the isolated reference at exactly three passes gave {interval(opening['three_pass_gain'])} on the primary panel.",
    )
    if not gate["advance"]:
        development = study(19, 1)
        unresolved = sum(f["status"] == "unresolved" for f in development["frontier"] if f["stage"] == 19)
        early = next(
            (r["stage"] - 1 for r in development["series"]["sequential"] if r.get("acquisition_fraction")), 19
        )
        y = paragraph(
            y,
            f"The mean isolated gain was unresolved through the first {early} development lessons. By task 19, {9 - hits[0] - unresolved} targets had a clear miss and {unresolved} remained unresolved. CITB distinguished learning and forgetting on this stream. Establishing how the cost of preserving competence grows would require a target with a measured price at successive horizons. The 38-task stream remains unmeasured.",
        )
    y = sub(y, "How to interpret an unresolved target")
    y = paragraph(
        y,
        "Acquisition divides the average gain after each task’s own lesson by the average isolated-reference gain over the frozen warm-up. A prefix whose reference interval includes zero has no reliable acquisition fraction. A later clear miss still establishes that a policy failed to sustain the target. All 50%, 75% and 90% targets use the same raw measurements.",
    )

    y = top("Where the time and storage went")
    records = study(19, 2)["series"]
    y = paragraph(
        y,
        "The same 1,900 new examples arrived in each 19-task run. The learner bill includes initialization from the shared checkpoint and the work that changes or preserves its model. The audit runs a separate set of held-out queries after every task. The table follows released order 2.",
    )
    resources = [["Practice", "Update\nminutes", "Audits\nminutes", "Retained real\nMiB", "Peak update\nGiB"]]
    for name in CONFIG["policies"]:
        history = records[name]
        last = history[-1]
        resources.append(
            [
                NAMES[name],
                f"{last['cumulative_update_seconds'] / 60:.2f}",
                f"{last['cumulative_audit_seconds'] / 60:.2f}",
                f"{last['archive_bytes'] / 2**20:.2f}",
                f"{max(x['peak_gpu_bytes'] for x in history) / 2**30:.2f}",
            ]
        )
    y = draw_table(y, resources, [160, 83, 83, 99, 95])
    full = records["dream-full"]
    last = full[-1]
    writing = sum(x["component_seconds"].get("dream_writing", 0) for x in full)
    scoring, interleaved, consolidation = (
        sum(x["component_seconds"].get(k, 0) for x in full) / 60
        for k in ("teacher_scoring", "interleaved_dreams", "final_consolidation")
    )
    y = paragraph(
        y,
        f"At full dose, writing dreams took {writing / 60:.2f} minutes ({100 * writing / last['cumulative_update_seconds']:.0f}% of update time). Teacher scoring took {scoring:.2f} minutes, interleaved practice {interleaved:.2f} and final consolidation {consolidation:.2f}. The model drew {last['cumulative_generated_dream_tokens']:,} tokens including burn-in and practiced {last['cumulative_dream_practice_tokens']:,} dream positions. Its largest temporary dream pool used {max(x['pool_bytes'] for x in full) / 2**20:.1f} MiB. For all methods, weights occupied {last['model_bytes'] / 2**20:.1f} MiB and Adam state {last['optimizer_bytes'] / 2**20:.1f} MiB.",
    )
    data_manifest = read(ROOT / "data-manifest.json")
    short_tasks = set(study(19, 1)["tasks"])
    training = [r for r in data_manifest["truncation"] if r["role"] == "train" and r["task"] in short_tasks]
    prompt_tokens = sum(r["input_tokens"] for r in training)
    answer_tokens = sum(r["answer_tokens"] for r in training)
    y = paragraph(
        y,
        f"The 19 arrivals contained {prompt_tokens:,} prompt tokens and {answer_tokens:,} answer tokens including EOS. Both count toward the dream allowance. Across three supervised passes, full dose practiced {last['cumulative_dream_practice_tokens'] / (3 * answer_tokens):.1f} dream positions per current answer position. The prompt and answer caps clipped {sum(r['query_clipped'] for r in training)} training query and {sum(r['answer_clipped'] for r in training)} training answers.",
        size=9.3,
        leading=13,
    )
    y = sub(y, "Which skills changed")

    def task_differences(order):
        cells = study(19, order)["matrix"]
        return {
            r["task"]: r["retention_vs_sequential"]
            for r in cells
            if r["stage"] == 19 and r["policy"] == "dream-full" and r["age_tasks"] > 0
        }

    d2, d3 = task_differences(2), task_differences(3)
    shared = sorted(set(d2) & set(d3))
    ranked = sorted(shared, key=lambda task: d2[task]["value"])
    best, worst = ranked[-1], ranked[0]
    y = paragraph(
        y,
        "The examples below are the largest positive and smallest full-dose DT differences from sequential training in order 2 among tasks with a later lesson in both orders. The quantity is the change after that task’s own lesson. Each row compares the same held-out questions.",
    )
    subset = [["Earlier task", "Order 2 difference", "Order 3 difference"]]
    for t in (best, worst):
        title = t.replace("_", " ")
        subset.append([title[:48], interval(d2[t]), interval(d3[t])])
    y = draw_table(y, subset, [260, 130, 130])
    ext = study(19, 2)["external"]

    def external_delta(panel, policy):
        per_task = [r["end"] - r["base"] for r in ext if r["policy"] == policy and r["panel"] == panel]
        return sum(per_task) / len(per_task)

    y = paragraph(
        y,
        f"On the fixed initialization and unseen panels, full-dose DT changed mean scores by {signed(external_delta('initialization', 'dream-full'))} and {signed(external_delta('unseen', 'dream-full'))} points from the shared warm-up. Sequential training changed them by {signed(external_delta('initialization', 'sequential'))} and {signed(external_delta('unseen', 'sequential'))}. Task-level scores for both confirmation orders accompany the report.",
    )

    for horizon in manifest["complete"]["horizons"]:
        if horizon == 19:
            continue
        y = top("The 38-task InstrDialog++ extension")
        y = figure(y, f"resource-and-transfer-{horizon}.png")
        y = paragraph(
            y,
            f"Figure 3. Released long orders each restart from the same warm-up. Full-dose dreaming changed backward transfer by {paired_text(horizon, 'dream-full', 'BWT')} points relative to ordinary training. Its change in final mean score was {paired_text(horizon, 'dream-full', 'AR')} points. Task ages in the supplementary matrix use both intervening tasks and incoming tokens.",
        )
        y = top("Sustained competence through 38 tasks")
        y = figure(y, "competence-cost-38.png")
        y = paragraph(
            y,
            "The additional checkpoints at 28 and 38 tasks use the same bounds and frozen practice budgets. Each number is an observed minimum over complete tested policies. Both the task mix and the order change across the short and long releases.",
        )
        for o in (1, 2, 3):
            feasible = [f for f in study(38, o)["frontier"] if f["stage"] == 38 and f["status"] == "measured"]
            y = paragraph(
                y,
                f"At the 38-task endpoint, order {o} supported {len(feasible)} of the nine registered targets.",
            )

    y = top("What the learner saw and what we measured")
    bank = read(ROOT / "bank.json.gz")
    first = study(19, 1)["tasks"][0]
    uid = bank["tasks"][first]["train"][0]
    sample = bank["examples"][uid]
    warm = manifest["warmup"]
    warm_minutes = sum(epoch["wall_seconds"] for epoch in warm["history"]) / 60
    scarce = sorted(min(100, counts["train"]) for counts in data_manifest["roles"].values())[:2]
    y = paragraph(
        y,
        f"The shared warm-up took {warm_minutes:.2f} GPU minutes over {len(warm['history'])} epochs. Training used 8,831 inputs from 94 tasks. Development chose epoch {warm['best_epoch']} on 1,127 disjoint prompts. Six released initialization tasks also occur in InstrDialog++ and were excluded. Each dialogue task supplied 100 training examples. The two smallest extension splits supplied {scarce[0]} and {scarce[1]} after duplicate and demonstration checks.",
    )
    # The rows below show the actual nesting of instances, updates and audits.
    x = margin
    diagram = [
        ("Shared initialization", "94 tasks → one frozen starting checkpoint"),
        ("Each task arrival", "definition + demonstrations + query → labeled answer and EOS"),
        ("Learning", "three shuffled passes, plus the policy’s supplemental practice"),
        ("After each arrival", "generate on held-out prompts → score against all references"),
    ]
    for name, detail in diagram:
        c.setFillColor(colors.HexColor("#eef3f2"))
        c.roundRect(x, y - 21, width, 20, 3, fill=1, stroke=0)
        label(x + 7, y - 14, name, accent, 8.5, "Bold")
        label(x + 127, y - 14, detail, ink, 8.2)
        y -= 23
    y -= 5
    ans = escape(sample["refs"][0][:70])
    y = paragraph(
        y,
        f"Order 1 begins with {escape(first.split('_', 1)[0])}. Its first selected prompt had {len(sample['prompt'])} tokens and ended in {sample['prompt'][-6:]}. The supervised answer was “{ans}” followed by EOS, encoded as {sample['answer'][:12]}. Only answer positions contribute to supervised loss.",
        size=9,
        leading=13,
    )
    y = sub(y, "Measurement glossary")
    lines = [
        (
            "Forward and backward transfer",
            "Forward uses a task’s score just before first exposure. Backward is the change from immediately after its lesson to a later checkpoint. Positive values indicate better scores.",
        ),
        (
            "Single-task reference",
            "An independent copy learns one task from the shared warm-up. Its development loss selects the reference epoch. Its gain supplies the acquisition denominator.",
        ),
        (
            "Nightly practice",
            "A frozen pre-task model generates text unconditionally and records its 32 most probable next tokens at each position. The learner practices those predictions between supervised batches and again at consolidation. Quarter dose writes and practices one fourth as many positions.",
        ),
        (
            "Replay and extra current passes",
            "Replay samples earlier labeled examples uniformly. Extra current practice reshuffles only the current task. Development calibrated the two replay budgets and the extra-pass budget to measured supplemental GPU time.",
        ),
        (
            "Costs and intervals",
            "Synchronized update time includes method overhead. Orders 2 and 3 use paired training seeds 101 and 202. The 95% intervals pair 2,000 within-task prompt resamples across methods and time, conditional on each order and seed.",
        ),
    ]
    for term, desc in lines:
        y = paragraph(y, f"<b>{term}.</b> {desc}", size=8.8, leading=12.5)
    fixed = study(19, 1)["three_pass_reference_gain"]
    y = paragraph(
        y,
        f"With exactly three passes, isolated tasks gained {interval(fixed)} points on development. The registered gate uses the checkpoint with the lowest task development loss. Both sets of answers and both competence tables are available. Primary matrices use 25 prompts per task, with greedy generation to EOS or 128 tokens. External panels use five prompts from each of 94 initialization and 119 unseen tasks.",
        size=8.8,
        leading=12.5,
    )
    checks = manifest["preflight"]
    writer_error = checks["cache"][checks["writer"]]["max_tv"]
    precision = {"fp32-math": "FP32", "fp16": "FP16"}[checks["writer"]]
    y = paragraph(
        y,
        f"Before the streams ran, the scorer matched the upstream fixtures, cached dream loss matched live targets, and both policies passed a four-example next-task restart test. The selected {precision} writer’s maximum total-variation distance from uncached predictions was {writer_error:.2g} (limit 0.01). A second audit reproduced a full 100-example lesson’s weights, optimizer state, losses and generated answers after a restart for both DT and replay.",
        size=8.8,
        leading=12.5,
    )
    batch_check = read(ROOT / "generation-batch-check.json")
    y = paragraph(
        y,
        f"With weights held fixed, evaluating the opening task of order 3 inside the stream batch changed {batch_check['differing_answers']} of {batch_check['primary_rows']} greedy answers relative to decoding that task alone. Its mean score changed by {batch_check['stream_minus_isolated_score']:+.2f} points. All six streaming methods used the same batches at each boundary.",
        size=8.6,
        leading=12,
    )
    y = paragraph(
        y,
        f"The physical campaign used {manifest['study_gpu_hours']:.2f} L40S worker-hours across {manifest['attempts']} recorded CPU and GPU attempts, including checks and retries. The run manifest, prompt-level answers and score tables accompany this report. CITB was released by Zhang et al. in Findings of EMNLP 2023 (doi:10.18653/v1/2023.findings-emnlp.633).",
        size=8.2,
        leading=11.4,
        color=muted,
    )
    c.save()


def publish(output):
    """Publish answers, uncertainty, resource records, figures and a checked artifact index."""
    manifest, studies = export(output)
    print("Writing prompt-level observations", flush=True)
    publish_answers(output, studies)
    print("Rendering transfer, cost and competence figures", flush=True)
    for h in manifest["complete"]["horizons"]:
        curves(output, studies, h)
        frontier_plot(output, studies, h)
    paper(output, manifest, studies)
    checksum = "".join(
        f"{file_hash(p)}  {p.name}\n"
        for p in sorted(output.iterdir())
        if p.is_file() and p.name != "SHA256SUMS"
    )
    (output / "SHA256SUMS").write_text(checksum)
    print(f"Published {output.resolve()}", flush=True)

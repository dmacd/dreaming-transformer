"""Write a short comparison of acquisition, retention and cost for the two nested training samples."""

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .figures import NAMES
from .files import CONFIG


def draw(output, manifest, studies, summary, pairs, tasks, data_manifest):
    """Render four pages of measurements and definitions with identical-denominator comparisons."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    fonts = Path("/usr/share/fonts/truetype/dejavu")
    for name, file in (
        ("Study", "DejaVuSans.ttf"),
        ("StudyBold", "DejaVuSans-Bold.ttf"),
        ("StudyTitle", "DejaVuSerif.ttf"),
        ("StudyMono", "DejaVuSansMono.ttf"),
    ):
        pdfmetrics.registerFont(TTFont(name, str(fonts / file)))
    pdfmetrics.registerFontFamily("Study", normal="Study", bold="StudyBold")
    ink, muted, teal = "#203546", "#425764", "#006c75"
    styles = {
        name: ParagraphStyle(
            name,
            fontName=font,
            fontSize=size,
            leading=leading,
            spaceAfter=space,
            textColor=colors.HexColor(color),
        )
        for name, font, size, leading, space, color in [
            ("title", "StudyTitle", 23, 28, 9, ink),
            ("h", "StudyBold", 14, 19, 5, ink),
            ("p", "Study", 10, 15, 7, ink),
            ("small", "Study", 8.6, 12.7, 6, muted),
            ("kicker", "StudyBold", 8.7, 12.8, 4, teal),
            ("mono", "StudyMono", 8.4, 13, 3, ink),
        ]
    }
    flow = []

    def para(copy, style="p"):
        flow.append(Paragraph(copy, styles[style]))

    def grid(header, rows, widths):
        tb = Table([header, *rows], colWidths=widths, hAlign="LEFT", repeatRows=1)
        tb.setStyle(
            TableStyle(
                [
                    ("FONTNAME", (0, 0), (-1, -1), "Study"),
                    ("FONTNAME", (0, 0), (-1, 0), "StudyBold"),
                    ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(ink)),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8efed")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f8f6")]),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        flow.extend([tb, Spacer(1, 8)])

    def img(name, width, height):
        flow.append(Image(str(output / name), width=width, height=height, hAlign="CENTER"))

    def ci(value):
        return f"{value['value']:+.1f} [{value['low']:+.1f}, {value['high']:+.1f}]"

    lookup = {(r["order"], r["policy"], r["metric"]): r for r in pairs}

    def score(cap, method):
        return sum(lookup[o, method, "final"][f"cap{cap}_value"] for o in (2, 3)) / 2

    def best(cap, family):
        return max((p for p in CONFIG["policies"] if p.startswith(family)), key=lambda p: score(cap, p))

    def signed_change(o, p):
        r = lookup[o, p, "final"]
        return f"{r['change_value']:+.1f} [{r['change_low']:+.1f}, {r['change_high']:+.1f}]"

    dream, replay = [best(500, f) for f in ("dream-", "replay-")]
    replay_name = "lower-budget real replay" if replay == "replay-quarter" else "higher-budget real replay"
    plan = manifest["protocol"]
    token_count = summary["2"]["endpoints"]["sequential"]["cumulative_incoming_tokens"]
    capcounts = Counter(r["train"] for r in data_manifest["exposure"]["per_task"].values())
    confirmed = {o: summary[str(o)]["endpoints"] for o in (2, 3)}
    front = [
        {
            (r["acquisition"], r["loss"])
            for r in s["frontier"]
            if r["status"] == "measured" and r["stage"] == 38
        }
        for s in studies
    ]
    common = set.intersection(*front)
    policies = plan["policies"]
    para("CONTINUAL LEARNING  /  GPT-2 124M  /  INSTRDIALOG++", "kicker")
    para("What changed with more training examples?", "title")
    para("Executive summary", "h")
    para(
        f"The 100-example experiment showed that a stable mean could hide substantial forgetting on individual tasks. "
        f"We repeated all six methods on the same three 38-task orders, adding {data_manifest['exposure']['distinct_train'] - data_manifest['exposure']['original_distinct_train']:,} distinct training examples "
        f"while holding the evaluation prompts, warm-up weights and optimizer settings fixed. At the higher cap, "
        f"{NAMES[dream]} averaged {score(500, dream):.2f} on the final confirmation panels, "
        f"{replay_name} averaged {score(500, replay):.2f}, and sequential fine-tuning averaged {score(500, 'sequential'):.2f}. "
        "Scores are mean generated-answer ROUGE-L points."
    )
    para("DT at 124M", "h")
    dt_deltas = [ci(confirmed[o][dream]["expanded"]["versus_sequential"]["AR"]) for o in (2, 3)]
    para(
        f"For {NAMES[dream]}, the paired final differences from sequential fine-tuning were {dt_deltas[0]} on order 2 "
        f"and {dt_deltas[1]} on order 3. Brackets give 95% prompt-bootstrap intervals. "
        "The descriptive winner in each family is selected by the mean of the two final expanded scores."
    )
    para("Final scores and the effect of raising the sample cap", "h")
    grid(
        ["Method", "100 mean", "500 mean", "Δ on order 2 [95%]", "Δ on order 3 [95%]"],
        [
            [
                NAMES[p],
                f"{score(100, p):.2f}",
                f"{score(500, p):.2f}",
                signed_change(2, p),
                signed_change(3, p),
            ]
            for p in policies
        ],
        [135, 64, 64, 120, 120],
    )
    para(
        "Each mean gives equal weight to 38 tasks and two confirmation orders. Differences pair the same prompts across caps within an order. "
        "The intervals condition on the observed tasks, order and seed. Variation over new orders and training seeds remains unmeasured.",
        "small",
    )
    para("CITB as an economics benchmark", "h")
    para(
        f"Through task 38, the experiment measured a cost for {len(front[0])} of nine targets on order 1, "
        f"{len(front[1])} on order 2 and {len(front[2])} on order 3. "
        + (
            f"The {len(common)} targets common to every order admit a cost comparison over the observed horizon."
            if common
            else "The cross-order cost of sustained competence remains unidentified. The frontier table distinguishes targets the policies missed from early specialist gains the prompts could not resolve."
        )
    )
    flow.append(PageBreak())
    para("TASK COMPETENCE", "kicker")
    para("Seeing what the mean leaves out", "title")
    para(
        "The companion heatmaps follow each task from the shared warm-up through every arrival, including the period before its own lesson. "
        "Each cell uses the same 25 prompts. The 38-row line figures overlay the selected dreaming and replay trajectories on that same panel."
    )
    para("One task across the two training caps", "h")
    para(
        "AG News was the fifth lesson in confirmation order 2. The enlarged evaluation panel below includes the 25 prompts in the heatmap plus its reserved milestone prompts. "
        "The two practice methods shown here were the winners in their respective families at the 100-example cap."
    )
    results = [r for r in tasks if r["order"] == 2 and r["task"].startswith("task379_")]
    grid(
        ["Training cap", "Method", "Before lesson", "After lesson", "After 38"],
        [
            [
                str(cap),
                NAMES[p],
                *[
                    f"{next(r for r in results if r['policy'] == p)[f'{field}_{cap}']:.1f}"
                    for field in ("before", "after", "final")
                ],
            ]
            for cap in (100, 500)
            for p in ("sequential", best(100, "dream-"), best(100, "replay-"))
        ],
        [86, 165, 92, 80, 80],
    )
    para("Retention across tasks at the larger cap", "h")
    grid(
        ["Method", "Post, order 2", "Post, order 3", "BWT order 2", "BWT order 3"],
        [
            [
                NAMES[p],
                *[f"{lookup[o, p, 'after']['cap500_value']:.1f}" for o in (2, 3)],
                *[f"{lookup[o, p, 'backward']['cap500_value']:+.1f}" for o in (2, 3)],
            ]
            for p in policies
        ],
        [140, 93, 93, 88, 89],
    )
    para(
        "The two post-lesson columns give the average of the 38 scores immediately after each task’s own lesson, in orders 2 and 3 respectively. "
        "Backward transfer (BWT) follows the first 37 tasks from the end of their own lessons to arrival 38. Negative values measure forgetting.",
        "small",
    )
    para("What contributes to the sequential mean?", "h")
    parts = []
    for order in (2, 3):
        values = {
            k: lookup[order, "sequential", k]["cap500_value"]
            for k in ("final", "before", "before_minus_warm", "lesson_gain", "backward")
        }
        forward = values["before_minus_warm"]
        warm = values["before"] - forward
        later = values["backward"] * 37 / 38
        if abs(warm + forward + values["lesson_gain"] + later - values["final"]) > 1e-8:
            raise ValueError("The sequential final score does not reconcile with its task trajectories")
        parts.append(
            f"Order {order} began at {warm:.1f} from warm-up. Changes before each task arrived "
            f"contributed {forward:+.1f} points, its own lesson {values['lesson_gain']:+.1f}, and "
            f"subsequent lessons {later:+.1f}, yielding {values['final']:.1f} at arrival 38."
        )
    para(" ".join(parts))
    flow.append(PageBreak())
    para("RESOURCE MEASUREMENTS", "kicker")
    para("Learning time and evaluation time", "title")
    para(
        f"The larger run occupied {manifest['study_gpu_hours']:.2f} L40S GPU-hours, including specialist training, preflight, checkpoint and worker overhead. "
        f"Each trajectory received {token_count:,} incoming tokens once before the three common passes. "
        f"The selected warm-up checkpoint was reused. Its original selection cost was {manifest['shared_warm_hours'] * 60:.2f} minutes."
    )
    img("resource-and-transfer-38.png", 494, 406)
    para(
        "The first row averages scores on tasks seen so far. The second row follows older tasks from their own lessons. The lower panels charge learning and evaluation separately. "
        "The resource ledger also reports incoming tokens, supplemental tokens, peak device memory and retained replay storage at every arrival.",
        "small",
    )
    para("Prices at a fixed level of competence", "h")
    para(
        "At 5, 10, 19, 28 and 38 arrivals, each price is the least cumulative update time among the six fixed policies that has met both targets at every prior boundary. "
        "An unresolved isolated reference gain leaves acquisition unidentified. A target that all policies miss has no observed price. The accompanying frontier table records each case."
    )
    flow.append(PageBreak())
    para("STUDY DESIGN", "kicker")
    para("What the learner saw", "title")
    para(
        f"The original bank used 3,689 distinct stream examples. The enlarged bank contains {sum(n * k for n, k in capcounts.items()):,}, "
        f"including {capcounts[500]} tasks at 500 examples. Eight tasks retain 100 and the other four have 42, 47, 207 and 293. "
        "Additional examples exclude every previously assigned query and every eligible demonstration input. "
        "Keeping three passes per task made the higher cap an increase in both data and learning time."
    )
    para("Nested training and evaluation timeline", "h")
    for line in (
        "Warm-up on 94 tasks → shared checkpoint → evaluate all 38 tasks",
        "  For each arrival k = 1 … 38",
        "    Learn task k for three shuffled passes + assigned practice",
        "      Prompt   definition | up to 2 demonstrations | query",
        "      Target   answer tokens | EOS",
        "    Evaluate checkpoint k on tasks 1 … 38, including future tasks",
        "      Prompt   same template | query  →  greedy answer  →  score",
    ):
        para(line.replace("  ", "&nbsp;&nbsp;"), "mono")
    para(
        "The 1,024-token context reserves 128 tokens for the answer. Only answer tokens and the end-of-sequence token contribute to the supervised loss. "
        "Row IDs and task labels stay in the evaluation harness. All streams restart from the same warm-up.",
        "small",
    )
    para("Glossary", "h")
    for title, body in (
        (
            "ROUGE-L",
            "A generated answer receives its best stemmed longest-common-subsequence F-score across the released references, in points from 0 to 100. It gives partial credit on free text.",
        ),
        (
            "Order and seed",
            "A released order permutes the same 38 tasks. Its seed controls the training shuffles and random draws. Orders 1, 2 and 3 use seeds 17, 101 and 202.",
        ),
        (
            "Dreaming (DT)",
            "The frozen pre-lesson model generates unconditional token sequences. The learner rehearses top-32 teacher predictions between real minibatches and during final consolidation. Both doses reset Adam’s first moment just before that final phase.",
        ),
        (
            "Real replay and extra passes",
            "Replay samples earlier labeled examples uniformly from its growing archive. Extra passes rehearse the arriving examples. The token ratios retain the original GPU-time calibration. The resource ledger reports the actual costs.",
        ),
        (
            "Forward transfer and lesson gain",
            "Forward transfer is the score just before first exposure, averaged over tasks after the first. Subtract the warm-up score to measure prior learning’s contribution. Lesson gain subtracts the score just before a lesson from the score just after it.",
        ),
        (
            "Acquisition and retention targets",
            "Acquisition requires 50%, 75% or 90% of the independently trained specialist gain above warm-up. The retention limit allows 2, 5 or 10 points of mean loss since the older lessons.",
        ),
    ):
        para(f"<b>{title}.</b> {body}", "small")

    def foot(c, doc):
        c.setFont("Study", 8)
        c.setFillColor(colors.HexColor(muted))
        c.drawString(54, 30, "GPT-2 124M  /  InstrDialog++  /  training exposure")
        c.drawRightString(558, 30, str(doc.page))

    doc = SimpleDocTemplate(
        str(output / "report.pdf"),
        pagesize=letter,
        leftMargin=53,
        rightMargin=53,
        topMargin=43,
        bottomMargin=46,
        title="What changed with more training examples?",
        author="Dreaming Transformer study",
    )
    timestamp = datetime.fromtimestamp(manifest["complete"]["completed_epoch"], timezone.utc)

    def canvas(*args, **kwargs):
        kwargs["invariant"] = 1
        result = Canvas(*args, **kwargs)
        result.setDateFormatter(lambda *_: timestamp.strftime("D:%Y%m%d%H%M%S+00'00'"))
        return result

    doc.build(flow, onFirstPage=foot, onLaterPages=foot, canvasmaker=canvas)

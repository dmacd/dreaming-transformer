"""Publish the shareable day-34 report from the two runs and their original clock receipts."""

from datetime import datetime
import hashlib
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from report_uniform_replay import METHODS, figures, read, task_endpoints, verify_days
from run_uniform_replay import NAME, REFERENCE


def publish(repository: Path) -> Path:
    """Check all 34 days, render the observed losses and write a self-contained two-page PDF."""
    day = 34
    reference = repository / "runs/experiment1"
    study = repository / "runs/experiment1-uniform-replay"
    evidence = study / "interim-day-34"
    rows = verify_days(reference, study, day)
    endpoint = task_endpoints(rows)
    calendar = read(reference / "daily-source-counts.json")["0"]
    point_plot, curves = figures(evidence, rows, calendar, endpoint)
    clocks = read(evidence / "timing.json")
    hours = []
    for method, folder, name in zip(METHODS, (reference, study), (REFERENCE, NAME)):
        clock = clocks[method]
        trace = folder / name / f"batches/night-{day:04d}.json"
        job = next(x for x in read(folder / "usage.json") if x["run"] == name)
        if hashlib.sha256(trace.read_bytes()).hexdigest() != clock["trace_sha256"] or job["started_at"] != clock["job_started_utc"]:
            raise ValueError(f"The timing receipt differs from the {method} run")
        stop, start = (datetime.fromisoformat(clock[k]) for k in ("day34_trace_written_utc", "job_started_utc"))
        hours.append((stop - start).total_seconds() * clock["gpu_count"] / 3600)
    target = next(x for x in read(reference / "usage.json") if x["run"] == REFERENCE)["seconds"] * 8 / 3600

    out = repository / "docs/experiment1-uniform-replay/interim-day-34.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(out), pagesize=letter, leftMargin=45, rightMargin=45, topMargin=36,
                            bottomMargin=39, title="Dreaming and replay in a 7B language model | Day 34",
                            subject="Interim comparison of held-out losses across five subjects")
    ink, muted, rule = (colors.HexColor(c) for c in ("#182936", "#425965", "#c5d1d5"))
    def p(text, size=10.3, leading=13.6, *, font="Helvetica", space=5, color=ink):
        style = ParagraphStyle("paragraph", fontName=font, fontSize=size, leading=leading, textColor=color,
                               alignment=TA_LEFT, spaceAfter=space)
        return Paragraph(text, style)

    def footer(canvas, document):
        canvas.setStrokeColor(rule)
        canvas.line(50, 32, 562, 32)
        canvas.setFillColor(muted)
        canvas.setFont("Helvetica", 8)
        canvas.drawString(50, 20, "7B retention study  /  Interim results through day 34  /  4 December 2026")
        canvas.drawRightString(562, 20, str(document.page))

    d, r = rows
    _, dream_mean, replay_mean = endpoint[-1]
    counts = sum(row["text_batches"] for row in r[1:]) * 16
    table = Table([["Subject", *METHODS], *[[name, f"{a:.4f}", f"{b:.4f}"] for name, a, b in endpoint]],
                  colWidths=[207, 140, 141], rowHeights=[16] * 7, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
        ("TEXTCOLOR", (0, 0), (-1, -1), ink), ("FONTSIZE", (0, 0), (-1, -1), 9.6),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, rule), ("LINEABOVE", (0, -1), (-1, -1), 0.6, rule),
    ]))
    story = [
        p("INTERIM REPORT  /  DAY 34 OF 38  /  4 DECEMBER 2026", 8.7, 11, font="Helvetica-Bold", color=muted, space=7),
        p("Dreaming and replay in a 7B language model", 24, 27, font="Times-Bold", space=9),
        p("When a language model moves from one subject to the next, does rereading old passages help it "
          "remember as well as practising on text it generates itself? We compared these two approaches in "
          "copies of the same seven-billion-parameter OLMo 2 model. Both started with identical predictions "
          "and received the same new passages in the same order."),
        p(f"After <b>{counts:,} new passages</b>, the model that practised on its own generated text, called "
          f"<b>nightly dreaming</b>, predicted held-out passages better on <b>all five subjects</b>. Its mean "
          f"loss was <b>{dream_mean:.4f}</b>, compared with <b>{replay_mean:.4f}</b> for uniform replay. "
          f"That is a difference of {replay_mean - dream_mean:.4f} nats per token. Lower loss means better prediction."),
        p(f"The two models have reached the same data cutoff with different compute totals. Dreaming had used "
          f"<b>{hours[0]:.2f} GPU-hours</b> and replay <b>{hours[1]:.2f}</b>. Replay does more work as its "
          f"history grows. Its day-38 budget was set in advance to match the completed dreaming run's "
          f"<b>{target:.2f} GPU-hours</b>. Four days remain before that comparison."),
        Image(str(point_plot), width=433, height=194.4), Spacer(1, 3), table, Spacer(1, 9),
        p("<b>How to read the scores.</b> Each score measures average next-token surprise on the same 128 unseen "
          "passages per subject. A passage contains 257 tokens and supplies 256 predictions. A nat is a natural-log "
          "unit. The mean gives each subject equal weight. One GPU-hour is one processor occupied for one hour.", 9.3, 12.1),
        p("<b>Scope.</b> Each method ran once, with the same data order, learning rate and eight L40S GPUs. "
          "Interim time runs from each job's launch through its day-34 scoring trace, including earlier evaluations "
          "and checkpoints. The final comparison uses total time through job exit.", 9.3, 12.1),
        PageBreak(),
        p("What happened when the subject changed", 21, 24, font="Times-Bold", space=5),
        p("Each point follows 608 more fresh passages, apart from day zero, which is the shared starting model. "
          "Green shading marks days when that subject supplied new text. Lower is better, and each panel has its own loss scale.",
          9.8, 12.8, space=5),
        Image(str(curves), width=468, height=490.3), Spacer(1, 5),
        p(f"<b>Dutch shows the retention difference.</b> Day 20 brought the last fresh Dutch passages. Over the next "
          f"14 days, dreaming's Dutch loss went from {d[20]['eval']['dutch']['ce']:.3f} to {d[day]['eval']['dutch']['ce']:.3f}. "
          f"Replay went from {r[20]['eval']['dutch']['ce']:.3f} to {r[day]['eval']['dutch']['ce']:.3f}, "
          "even though its stored Dutch passages remained available for practice.", 9.5, 12.2),
        p(f"<b>Replay could learn a new subject quickly.</b> Immediately after the only French lesson on day 27, "
          f"replay scored {r[27]['eval']['french']['ce']:.3f} and dreaming {d[27]['eval']['french']['ce']:.3f}. "
          f"After the switch to Python and biomedical abstracts the next day, their French losses were "
          f"{r[28]['eval']['french']['ce']:.3f} and {d[28]['eval']['french']['ce']:.3f}, respectively.", 9.5, 12.2),
        p("<b>What each model practised.</b> Dreaming trained on each new passage three times and practised "
          "predictions on self-generated text. Replay trained once on each new batch of 16. Just before it arrived, "
          "replay sampled 1.3734% of previously admitted passages uniformly, rounded to whole batches. It could "
          "select a passage again before a later arrival. Days mark when both models were scored.", 9.5, 12.2, space=0),
    ]
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return out


if __name__ == "__main__":
    print(publish(Path(__file__).resolve().parents[1]))

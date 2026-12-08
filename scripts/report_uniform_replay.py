"""Verify both runs and report final task losses and their daily evolution."""

import csv
import hashlib
import json
import math
from pathlib import Path
from random import Random
from statistics import mean
import sys

from experiment1_transfer import subject_phases
from run_experiment1 import recovery_owner, snapshot_shapes
from run_uniform_replay import FROZEN_ARRIVALS, NAME, REFERENCE


SUBJECTS = {"code": "Python", "german": "German", "dutch": "Dutch", "pubmed": "Biomedical abstracts", "french": "French"}
METHODS = ("Nightly dreaming", "Uniform replay")
COLORS = ("#315c91", "#ab481c")


def read(path: Path):
    return json.loads(path.read_text())


def verify_days(reference: Path, study: Path, through: int) -> tuple[list, list]:
    """Verify the shared starting model and reconstruct every real-text update through the cutoff."""
    if not 1 <= through <= 38:
        raise ValueError("Use a scored day between 1 and 38")
    dream, replay = reference / REFERENCE, study / NAME
    original, manifest = (read(path / "manifest.json") for path in (dream, replay))
    keys = ("model", "revision", "data_hashes", "protocol", "precision", "world_size", "device", "packages",
            "image_id", "fsdp2", "checkpoint_activations", "reshard_after_forward", "tokenizer")
    if any(original[k] != manifest[k] for k in keys) or manifest["replay"]["arrivals_sha256"] != FROZEN_ARRIVALS:
        raise ValueError("The replay model, data or computing configuration differs")
    a, b = (read(path / "records.json") for path in (dream, replay))
    if through < 38:
        a, b = a[:through + 1], b[:through + 1]
    if any([r["night"] for r in records] != list(range(through + 1)) for records in (a, b)) or a[0]["eval"] != b[0]["eval"]:
        raise ValueError("Incomplete daily measurements or a different starting model")
    if not all(math.isfinite(r["eval"][s]["ce"]) for records in (a, b) for r in records for s in SUBJECTS):
        raise ValueError("Nonfinite task loss")
    fresh, replayed = verify_replay_updates(replay / "batches", dream / "batches", b, through, 13_734)
    if through == 38 and (fresh, replayed) != (1444, 14307):
        raise ValueError("Final update totals differ")
    return a, b


def verify_replay_updates(traces: Path, admissions: Path, records: list, through: int, ppm: int) -> tuple[int, int]:
    """Reconstruct each fixed-fraction seed-0 draw from strictly earlier passages and check its update."""
    rng = Random(0)
    fresh, replayed = 0, 0
    for day in range(1, through + 1):
        name = f"night-{day:04d}.json"
        trace = read(traces / name)
        if trace["current_windows"] != read(admissions / name)["current_windows"]:
            raise ValueError(f"New arrivals differ on day {day}")
        updates = iter(trace["updates"])
        before = replayed
        for _ in range(38):
            old_steps = (ppm * fresh + 500_000) // 1_000_000
            old = rng.sample(range(16 * fresh), 16 * old_steps)
            for start in range(0, len(old), 16):
                if next(updates, None) != ["replay", None, old[start:start + 16]]:
                    raise ValueError(f"Replay draw differs before arrival {fresh + 1}")
            if next(updates, None) != ["text", None, list(range(fresh * 16, (fresh + 1) * 16))]:
                raise ValueError(f"Fresh data differs at arrival {fresh + 1}")
            replayed += old_steps
            fresh += 1
        row = records[day]
        if next(updates, None) is not None or (row["text_batches"], row["replay_batches"], row["dream_batches"],
                                                row["rem_batches"]) != (38, replayed - before, 0, 0):
            raise ValueError(f"Unexpected updates on day {day}")
    return fresh, replayed


def verify(reference: Path, study: Path) -> tuple[list, list]:
    """Verify all 38 scored days, exported weights, optimizer recovery and the completed job ledger."""
    rows = verify_days(reference, study, 38)
    dream, replay = reference / REFERENCE, study / NAME
    if recovery_owner(study) != f"/pilot/{NAME}":
        raise ValueError("Wrong recovery owner")
    slot = study / "recovery/checkpoints"
    if read(slot / read(slot / "latest.json")["directory"] / "run.json")["records"][-1]["night"] != 36:
        raise ValueError("Missing day-36 optimizer checkpoint")
    weights = read(replay / "snapshots/index.json")
    original_index = read(dream / "snapshots/index.json")
    shapes = snapshot_shapes(dream / "snapshots" / original_index["38"], exported=True)
    if set(weights) != {"12", "26", "38"} or any(
            snapshot_shapes(replay / "snapshots" / folder, exported=True) != shapes for folder in weights.values()):
        raise ValueError("Missing or truncated scheduled weight export")
    usage = read(study / "usage.json")
    if usage[-1]["exit_code"] != 0 or any(entry["exit_code"] is None for entry in usage):
        raise ValueError("Worker usage ledger is incomplete")
    return rows


def task_endpoints(rows: tuple[list, ...]) -> list:
    """Read paired absolute losses at the last common day and give each subject equal weight."""
    endpoint = [(name, *(rr[-1]["eval"][domain]["ce"] for rr in rows)) for domain, name in SUBJECTS.items()]
    return [*endpoint, ("Five-subject mean", *(mean(scores) for scores in zip(*(r[1:] for r in endpoint))))]


def figures(output: Path, rows: tuple[list, ...], calendar: list, endpoint: list,
            methods: tuple[str, ...] = METHODS) -> tuple[Path, Path]:
    """Draw a paired endpoint plot and a shared-day learning curve for each subject."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    last = rows[0][-1]["night"]
    colors = (*COLORS, "#177865", "#793a86")[:len(methods)]
    markers = ("o", "s", "^", "D")[:len(methods)]
    styles = ("-", "--", "-.", ":")[:len(methods)]
    offsets = [(i - (len(methods) - 1) / 2) * .10 for i in range(len(methods))] if len(methods) > 2 else (0., 0.)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#262e36", "text.color": "#262e36"})
    handles = [Line2D([], [], marker=marker, color=color, label=method, lw=0)
               for method, marker, color in zip(methods, markers, colors, strict=True)]
    fig, ax = plt.subplots(figsize=(7.35, 3.3), layout="constrained")
    for y, (label, *scores) in enumerate(endpoint):
        ax.plot((min(scores), max(scores)), (y, y), color="#b7bdc1", zorder=1)
        for x, marker, color, offset in zip(scores, markers, colors, offsets, strict=True):
            ax.scatter(x, y + offset, marker=marker, color=color, s=42, zorder=2)
    ax.set_yticks(range(len(endpoint)), [row[0] for row in endpoint])
    ax.axhline(4.5, lw=0.7, color="#c5c9ca")
    ax.invert_yaxis()
    ax.set_xlabel(f"Day-{last} held-out loss (nats per token, lower is better)")
    ax.grid(axis="x", color="#dde0e2", linewidth=0.6)
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1), ncol=len(methods), frameon=False)
    endpoint_file = output / "endpoint.png"
    fig.savefig(endpoint_file, dpi=185)
    plt.close(fig)

    phases = subject_phases(calendar[:last])
    fig, axes = plt.subplots(5, 1, figsize=(7.35, 7.7), sharex=True, layout="constrained")
    for ax, (domain, name) in zip(axes, SUBJECTS.items()):
        for start, end in phases.get(domain, []):
            ax.axvspan(start - 0.5, end + 0.5, color="#e4eee0", linewidth=0)
        for records, color, style in zip(rows, colors, styles, strict=True):
            ax.plot(range(last + 1), [r["eval"][domain]["ce"] for r in records], color=color, ls=style, lw=1.8)
        ax.set_title(name, loc="left", fontsize=10, weight="bold", pad=2)
        ax.grid(axis="y", linewidth=0.45, alpha=0.55)
        ax.set_xlim(-0.25, last + 0.5)
    axes[-1].set_xticks([*(d for d in (0, 6, 12, 18, 24, 30) if d < last), last])
    axes[-1].set_xlabel("Days of new data received")
    fig.supylabel("Held-out loss (nats per token)", fontsize=10)
    lines = [Line2D([], [], color=c, ls=ls, label=m) for c, ls, m in zip(colors, styles, methods, strict=True)]
    fig.legend(handles=[*lines, Patch(color="#e4eee0", label="New text in subject")],
               loc="outside upper center", ncol=3 if len(methods) == 4 else len(methods)+1, frameon=False, fontsize=9,
               columnspacing=1.1, handletextpad=.5)
    curve_file = output / "learning-curves.png"
    fig.savefig(curve_file, dpi=185)
    plt.close(fig)
    return endpoint_file, curve_file


def report(reference: Path, study: Path) -> None:
    """Publish the requested two figures and a short narrative with the actual all-in GPU times."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    rows = verify(reference, study)
    calendar = read(reference / "daily-source-counts.json")["0"]
    output = study / "report"
    output.mkdir(exist_ok=True)
    endpoint = task_endpoints(rows)
    with (output / "daily-losses.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("day", "subject", *METHODS))
        writer.writerows((day, label, *(rr[day]["eval"][subject]["ce"] for rr in rows))
                         for day in range(39) for subject, label in SUBJECTS.items())
    dream_hours = sum(job["seconds"] for job in read(reference / "usage.json") if job["run"] == REFERENCE) * 8 / 3600
    replay_hours = sum(job["seconds"] for job in read(study / "usage.json")) * 8 / 3600
    summary = {"fresh_updates": 1444, "replay_updates": 14307, "replay_fraction": 0.013734,
               "gpu_hours": dict(zip(METHODS, (dream_hours, replay_hours))),
               "day38_loss": {label: dict(zip(METHODS, scores)) for label, *scores in endpoint},
               "replay_records_sha256": hashlib.sha256((study / NAME / "records.json").read_bytes()).hexdigest()}
    (output / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    endpoint_file, curves_file = figures(output, rows, calendar, endpoint)
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(output / "report.pdf"), pagesize=letter, leftMargin=44, rightMargin=44,
                            topMargin=34, bottomMargin=32, title="Remembering five subjects with a 7B model")
    def para(text, style="BodyText"):
        return Paragraph(text, styles[style])

    def footer(canvas, document):
        canvas.setFillColor(colors.HexColor("#425965"))
        canvas.setFont("Helvetica", 8)
        canvas.drawString(50, 20, "7B retention study  /  Final results through day 38  /  4 December 2026")
        canvas.drawRightString(562, 20, str(document.page))

    _, dreaming, replay = endpoint[-1]
    winner = METHODS[int(replay < dreaming)]
    wins = sum((r[2] < r[1]) if winner == METHODS[1] else (r[1] < r[2]) for r in endpoint[:-1])
    subjects_won = "all five subjects" if wins == len(SUBJECTS) else f"{wins} of the five subjects"
    body = [para("Remembering five subjects with a 7B model", "Title"),
            para("As a language model moves from one subject to the next, does rereading old passages help it "
                 "remember as well as dreaming? Two copies of the same seven-billion-parameter OLMo 2 model "
                 "received the same 23,104 new passages in the same order. One read each passage three times "
                 "and practised on text it generated each night. The other read each passage once and reread "
                 "a random sample of past passages before each new batch."),
            para(f"After 38 days, <b>{winner.lower()}</b> predicted unseen text better on <b>{subjects_won}</b>. "
                 f"Mean loss was <b>{dreaming:.3f} for dreaming</b> and <b>{replay:.3f} for "
                 f"replay</b>, a difference of {abs(dreaming - replay):.3f} nats per token. Lower is better."),
            para(f"Total GPU time differed by <b>{abs(replay_hours / dream_hours - 1):.3%}</b>. Dreaming used "
                 f"{dream_hours:.2f} GPU-hours and replay used {replay_hours:.2f}. Both clocks ran from launch to "
                 "exit on eight L40S GPUs, counting all passes through real text, dream generation and training, "
                 "evaluation and checkpoints. This result compares the two complete training schedules in one "
                 "run per method, with one shared data order."),
            Spacer(1, 10), Image(str(endpoint_file), width=490, height=220)]
    table = Table([["Day 38", *METHODS], *[[s, f"{d:.4f}", f"{r:.4f}"] for s, d, r in endpoint]],
                  colWidths=[180, 135, 120], hAlign="LEFT")
    table.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                               ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
                               ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                               ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.grey),
                               ("LINEABOVE", (0, -1), (-1, -1), 0.6, colors.grey)]))
    dutch = [(rr[20]["eval"]["dutch"]["ce"], rr[38]["eval"]["dutch"]["ce"]) for rr in rows]
    french = [(rr[27]["eval"]["french"]["ce"], rr[28]["eval"]["french"]["ce"]) for rr in rows]
    body += [table, Spacer(1, 8), para("<b>Reading the scores.</b> A passage contains 257 tokens. Task loss is the "
             "average surprise of the next-token prediction on 128 held-out passages per subject, measured in natural "
             "log units (nats). Lower is better. Each subject contributes equally to the five-subject mean."),
             PageBreak(), para("What happened as the subjects changed", "Heading1"),
             para(f"Dutch last supplied fresh text on day 20. Across the next 18 days, dreaming's Dutch loss went "
                  f"from <b>{dutch[0][0]:.3f} to {dutch[0][1]:.3f}</b>, and replay's went from "
                  f"<b>{dutch[1][0]:.3f} to {dutch[1][1]:.3f}</b>. Old Dutch passages remained eligible for replay. "
                  "Each day brought 608 new passages. Shading marks when that subject supplied new text. "
                  "Each panel has its own loss scale."),
             Spacer(1, 8), Image(str(curves_file), width=480, height=503),
             para(f"French had a single lesson on day 27. Immediately afterward replay scored {french[1][0]:.3f} "
                  f"and dreaming scored {french[0][0]:.3f}. After the switch to Python and biomedical abstracts "
                  f"the next day, their French losses were {french[1][1]:.3f} and {french[0][1]:.3f}, respectively."),
             para("<b>How the models practised.</b> Before training each night, the dreaming model wrote its own "
                  "passages and recorded how it predicted the next token. As it trained on the day's real text, "
                  "it also practised reproducing those predictions. Uniform replay trained once on "
                  "each fresh batch of 16. Before its arrival, the model sampled 1.3734% of all earlier passages, "
                  "rounded to whole batches, without replacement within that draw. It made 1,444 fresh and 14,307 "
                  "replay updates. The fraction was fixed before training and the compute target applied at day 38.")]
    doc.build(body, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    report(*(Path(arg) for arg in sys.argv[1:]))

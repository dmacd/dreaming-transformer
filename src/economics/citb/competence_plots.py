"""Plot the score of every task at every arrival, including scores before first exposure."""

import csv
from datetime import datetime, timezone
from pathlib import Path
import sys

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

from .figures import NAMES
from .files import file_hash, read, save


LABELS = {
    82: "bAbI · supporting-fact questions",
    294: "StoryCommonsense · motivation",
    298: "StoryCloze · ending",
    301: "ReCoRD · question generation",
    306: "Jeopardy · Double Jeopardy answers",
    347: "HybridQA · incorrect answer",
    379: "AG News · topic",
    459: "MATRES · temporal relation",
    565: "Circa · answer generation",
    573: "AirDialogue · classification",
    574: "AirDialogue · generation",
    576: "Curiosity Dialogs · answers",
    598: "CUAD · contract answers",
    611: "MuTual · dialogue response",
    636: "Extract and sort unique letters",
    639: "MultiWOZ · user utterance",
    766: "Craigslist Bargains · decision",
    848: "PubMedQA · classification",
    864: "ASDiv · arithmetic answers",
    927: "Yelp · sentiment rewriting",
    967: "RuleTaker · incorrect fact",
    1151: "Swap maximum and minimum",
    1203: "ATOMIC · reaction class",
    1360: "NumerSense · multiple choice",
    1384: "Deal or No Deal · classification",
    1427: "Country · world region",
    1500: "DSTC3 · classification",
    1501: "DSTC3 · answers",
    1549: "WIQA · missing step",
    1553: "CNN/DailyMail · summarization",
    1590: "Diplomacy · generation",
    1600: "SMCalFlow · generation",
    1603: "SMCalFlow · generation",
    1607: "ETHOS · text classification",
    1713: "ConvAI3 · generation",
    1714: "ConvAI3 · generation",
    1729: "PersonaChat · generate next",
    1730: "PersonaChat · choose next",
}
INK = "#203546"
DREAM = "#b84921"
REPLAY = "#036c85"
LEFT, RIGHT, BOTTOM, TOP = 0.345, 0.967, 0.067, 0.878


def task_label(task):
    number = int(task.split("_", 1)[0][4:])
    return f"{LABELS[number]}  ·  {number:03d}"


def load_scores(source):
    """Read the complete fixed-panel matrix and rank each family on the expanded confirmation endpoint."""
    manifest = read(source / "run-manifest.json")
    policies = manifest["protocol"]["policies"]
    orders = {
        int(k.split("-")[1]): tasks for k, tasks in manifest["per_order_tasks"].items() if k.startswith("38-")
    }
    if set(orders) != {1, 2, 3} or any(len(set(tasks)) != 38 for tasks in orders.values()):
        raise ValueError("Expected the three complete, released 38-task orders")
    with (source / "score-matrices.csv").open() as handle:
        rows = [r for r in csv.DictReader(handle) if r["horizon"] == "38"]
    matrices = {}
    for order, tasks in orders.items():
        for policy in policies:
            series = sorted(
                (r for r in rows if int(r["order"]) == order and r["policy"] == policy),
                key=lambda r: int(r["stage"]),
            )
            if [int(r["stage"]) for r in series] != list(range(39)):
                raise ValueError(f"Missing or duplicate time point in {order}, {policy}")
            matrix = np.array([[float(row[t]) for row in series] for t in tasks])
            if not np.isfinite(matrix).all() or matrix.min() < -1e-8 or matrix.max() > 100 + 1e-8:
                raise ValueError("Invalid generated-answer score")
            matrices[order, policy] = matrix.clip(0, 100)
            if not np.allclose(matrix[:, 0], matrices[order, policies[0]][:, 0], atol=1e-8, rtol=0):
                raise ValueError("Methods disagree before training")
    with (source / "milestone-transfer.csv").open() as handle:
        expanded = [
            r
            for r in csv.DictReader(handle)
            if r["horizon"] == "38" and r["stage"] == "38" and r["order"] in ("2", "3")
        ]
    scores = {}
    for policy in policies:
        pair = [r for r in expanded if r["policy"] == policy]
        if sorted(r["order"] for r in pair) != ["2", "3"]:
            raise ValueError(f"Missing final confirmation endpoint for {policy}")
        scores[policy] = float(np.mean([float(r["AR_value"]) for r in pair]))
    # Exact ties keep the lower budget, the first policy in each registered family.
    winners = [
        max((p for p in policies if p.startswith(family)), key=scores.__getitem__)
        for family in ("dream-", "replay-")
    ]
    return manifest, orders, matrices, scores, winners


def canvas(title, order, cap):
    """Lay out the common title, sample cap, order, and score-panel notes."""
    fig = plt.figure(figsize=(12, 16))
    sample = "development" if order == 1 else "confirmation"
    fig.text(
        0.035,
        0.970,
        f"GPT-2 124M   /   InstrDialog++   /   Up to {cap} training examples per task",
        color="#447176",
        size=11,
    )
    fig.text(0.035, 0.941, title, color=INK, size=23, weight="semibold")
    fig.text(
        0.035,
        0.920,
        f"Released order {order} ({sample})  ·  25 fixed prompts per task  ·  Column 0 is the shared warm-up",
        color="#435969",
        size=11,
    )
    fig.text(
        0.035,
        0.020,
        "Scores to the left of a task’s arrival are evaluations before training on that task.",
        size=9.7,
        color="#435969",
    )
    return fig


def time_ticks(ax):
    ticks = [0, 1, 5, 10, 15, 19, 24, 28, 33, 38]
    ax.set_xticks(ticks, [str(v) for v in ticks], fontsize=9.6)
    ax.set_xlabel("Arrival time  ·  number of tasks learned", fontsize=11, labelpad=7)


def heatmap(matrix, tasks, order, cap, policy):
    """Draw absolute scores over all arrivals and mark the lesson for each task."""
    fig = canvas(NAMES[policy], order, cap)
    ax = fig.add_axes([LEFT, BOTTOM, RIGHT - LEFT, TOP - BOTTOM])
    im = ax.imshow(matrix, aspect="auto", interpolation="nearest", vmin=0, vmax=100, cmap="viridis")
    x = np.arange(1, len(tasks) + 1)
    ax.scatter(x, x - 1, s=28, facecolors="none", edgecolors="#18252d", linewidths=2)
    ax.scatter(x, x - 1, s=28, facecolors="none", edgecolors="white", linewidths=0.9)
    ax.set_yticks(np.arange(len(tasks)), [task_label(t) for t in tasks], fontsize=9.3)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.set_xlim(-0.5, 38.5)
    time_ticks(ax)
    fig.text(0.036, 0.892, "Ring = task’s own lesson", color=INK, size=10.2)
    fig.text(0.495, 0.892, "Mean ROUGE-L", color=INK, size=10.2, ha="right")
    cax = fig.add_axes([0.515, 0.902, 0.449, 0.009])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 25, 50, 75, 100])
    cb.ax.tick_params(labelsize=8.2, length=2, pad=1)
    cb.outline.set_visible(False)
    return fig


def overlay(matrices, tasks, order, cap, winners):
    """Trace the two selected policies on the same time and score scales for each task."""
    fig = canvas("Dreaming and real replay on each task", order, cap)
    fig.legend(
        [Line2D([0], [0], color=DREAM, lw=2), Line2D([0], [0], color=REPLAY, lw=2, ls=(0, (4, 2)))],
        [NAMES[p] for p in winners],
        loc="center left",
        bbox_to_anchor=(0.027, 0.894),
        ncol=2,
        frameon=False,
        handlelength=3,
        fontsize=10.3,
    )
    fig.text(
        0.435,
        0.894,
        "Each row spans 0–100 ROUGE-L. Dotted guide = 50. Vertical band = own lesson.",
        va="center",
        fontsize=9.1,
        color=INK,
    )
    axes = fig.subplots(len(tasks), 1, sharex=True)
    fig.subplots_adjust(left=LEFT, right=RIGHT, bottom=BOTTOM, top=TOP, hspace=0.035)
    x = np.arange(39)
    for j, (ax, t) in enumerate(zip(axes, tasks, strict=True)):
        ax.axvspan(j + 0.5, j + 1.5, facecolor="#e3ddd1", zorder=0)
        ax.axhline(50, color="#c0cbd1", ls=":", lw=0.7, zorder=0)
        ax.plot(x, matrices[order, winners[0]][j], color=DREAM, lw=1.45, clip_on=False)
        ax.plot(x, matrices[order, winners[1]][j], color=REPLAY, lw=1.35, ls=(0, (4, 2)), clip_on=False)
        ax.set_ylim(-3, 103)
        ax.set_yticks([50], [task_label(t)], fontsize=9.3)
        ax.tick_params(axis="y", length=0, pad=7)
        ax.tick_params(axis="x", length=0)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#d9e0e1")
        ax.spines["bottom"].set_linewidth(0.55)
    axes[-1].set_xlim(-0.5, 38.5)
    time_ticks(axes[-1])
    return fig


def publish(source, output):
    """Save six separate heatmaps and a matched small-multiple overlay per order plus a vector PDF."""
    manifest, orders, matrices, scores, winners = load_scores(source)
    cap = manifest["protocol"]["train_rows"]
    output.mkdir(exist_ok=True, parents=True)
    fixed_time = datetime.fromtimestamp(manifest["complete"]["completed_epoch"], timezone.utc)
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#8e9ea3",
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    policies = manifest["protocol"]["policies"]
    metadata = {
        "Title": f"Task competence through 38 arrivals · up to {cap} examples",
        "CreationDate": fixed_time,
        "ModDate": fixed_time,
    }
    with PdfPages(output / "task-competence.pdf", metadata=metadata) as pdf:
        for order in (2, 3, 1):
            folder = output / f"order-{order}"
            folder.mkdir(exist_ok=True)
            for p in [*policies, "dreaming-vs-replay"]:
                fig = (
                    overlay(matrices, orders[order], order, cap, winners)
                    if p == "dreaming-vs-replay"
                    else heatmap(matrices[order, p], orders[order], order, cap, p)
                )
                pdf.savefig(fig)
                fig.savefig(folder / (p + ".png"), dpi=135)
                plt.close(fig)
            print(f"Rendered order {order}: six heatmaps and 38 shared-axis line plots.", flush=True)
    save(
        output / "plot-data.json",
        dict(
            train_cap=cap,
            orders=orders,
            task_labels={t: task_label(t) for t in orders[2]},
            primary_panel_prompts_per_task=25,
            times=list(range(39)),
            heatmap_color_limits=[0, 100],
            score="Mean multi-reference generated-answer ROUGE-L in points.",
            selected_policies=winners,
            selection_rule="Highest mean final expanded ROUGE-L across orders 2 and 3 within each family; ties use lower budget.",
            final_expanded_confirmation_means=scores,
            sources={
                n: file_hash(source / n)
                for n in ("run-manifest.json", "score-matrices.csv", "milestone-transfer.csv")
            },
            source_directory=str(source.name),
            script_sha256=file_hash(Path(__file__)),
            matrix_cells=38 * 39 * len(policies) * len(orders),
            pre_exposure_cells=len(policies) * len(orders) * sum(range(1, 39)),
        ),
    )
    return winners


if __name__ == "__main__":
    publish(*map(Path, sys.argv[1:]))

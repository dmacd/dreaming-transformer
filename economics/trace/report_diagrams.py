"""Draw the recorded TRACE chronology and the two places where sequences enter the model."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from .stream import CONFIRM

INK = "#213545"
TEAL = "#17635b"
EDGE = "#91a2ab"
PAPER = "#f2f5f6"
TRAIN = "#ddefe8"
FIXED = "#dde8f6"
ANSWER = "#f9e5c9"
TASKS = {
    "C-STANCE": ("Sta", "#dce9f4"), "FOMC": ("Fed", "#f6e4ca"),
    "MeetingBank": ("Mtg", "#e3e7f6"), "Py150": ("Py", "#e4e8e9"),
    "ScienceQA": ("Sci", "#d9ece5"), "NumGLUE-cm": ("CM", "#f6e4df"),
    "NumGLUE-ds": ("DS", "#f3edd2"), "20Minuten": ("DE", "#e9e1ef"),
}


def chronology(out: Path, runs: list[dict], example: dict) -> None:
    """Show every observed arrival in order, with an outline around the worked example."""
    figure, axes = plt.subplots(2, 1, figsize=(7.35, 4.9), layout="constrained")
    for axis, seed in zip(axes, CONFIRM):
        rows = next(r["details"] for r in runs if r["seed"] == seed and r["family"] == "dt")
        axis.set(xlim=(-1.35, 8.05), ylim=(7.06, -.85))
        axis.axis("off")
        axis.text(-1.32, -.56, f"Seed {seed}", weight="bold", fontsize=11, color=INK, va="center")
        for column in range(8):
            axis.text(column + .46, -.50, str(column + 1), ha="center", va="center", fontsize=9, color=INK)
        for rotation in range(7):
            begin = 8 * rotation + 1
            axis.text(-.14, rotation + .43, f"{begin}–{min(begin + 7, len(rows))}",
                      ha="right", va="center", fontsize=9.5, color=INK)
        for row in rows:
            rotation, column = divmod(row["arrival"] - 1, 8)
            label, color = TASKS[row["source"]]
            selected = (seed, row["arrival"]) == (example["seed"], example["arrival"])
            axis.add_patch(Rectangle((column, rotation), .93, .87, facecolor=color,
                                     edgecolor=INK if selected else "#c8d2d8", lw=2.0 if selected else .6))
            axis.text(column + .465, rotation + .43, label, ha="center", va="center",
                      fontsize=10, color=INK, weight="bold" if selected else "normal")
    figure.savefig(out / "arrival-timeline.png", dpi=200, facecolor="white")
    plt.close(figure)


def _box(axis, x, y, width, height, label, color, size=10):
    axis.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.018,rounding_size=0.05",
                                  lw=.8, facecolor=color, edgecolor=EDGE, zorder=2))
    axis.text(x + width / 2, y + height / 2, label, va="center", ha="center",
              fontsize=size, linespacing=1.2, color=INK, zorder=3)


def _arrow(axis, start, end):
    axis.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", color=TEAL, mutation_scale=11,
                                   linewidth=1.15, shrinkA=1, shrinkB=1, zorder=1))


def token_routing(out: Path) -> None:
    """Show nested arrival phases, supervised labels, retrieval evidence and evaluator-only answers."""
    fig, ax = plt.subplots(figsize=(7.35, 3.6), layout="constrained")
    ax.set(xlim=(0, 10.07), ylim=(-.05, 4.62))
    ax.axis("off")
    phases = ((.05, 2.68, "Update on 20 rows"), (3.12, 2.95, "Serve 32 development prompts"),
              (6.50, 3.45, "Audit on held-out test prompts"))
    for x, width, label in phases:
        _box(ax, x, 4.0, width, .52, label, PAPER, 9.5)
    _arrow(ax, (2.76, 4.26), (3.10, 4.26))
    _arrow(ax, (6.10, 4.26), (6.48, 4.26))
    lanes = [
        (3.50, "Training · one row", [("P", 1.05, FIXED), ("current question", 2.15, FIXED),
          ("H", .75, FIXED), ("gold answer", 1.85, TRAIN), ("END", 1.00, TRAIN), ("right PAD", 1.62, PAPER)]),
        (2.53, "Service or test · DT, replay, OSFT", [("left PAD", 1.20, PAPER), ("P", .75, FIXED),
          ("query", 1.67, FIXED), ("H", .70, FIXED), ("generated answer", 3.00, ANSWER)]),
        (1.56, "Service or test · retrieval", [("left PAD", 1.20, PAPER), ("P", .75, FIXED),
          ("demonstrations", 2.12, TRAIN), ("query", 1.25, FIXED), ("H", .65, FIXED), ("generated answer", 2.45, ANSWER)]),
    ]
    for y, label, segments in lanes:
        ax.text(.06, y + .05, label, size=10, color=INK, weight="bold")
        x = .07
        for word, width, color in segments:
            _box(ax, x, y - .53, width, .43, word, color, 9)
            x += width + .10
    _box(ax, .07, .10, 2.15, .45, "Held-out gold answer", PAPER, 9.1)
    _box(ax, 3.02, .10, 2.08, .45, "Task scorer", PAPER, 9.1)
    _box(ax, 6.1, .10, 3.28, .45, "Generated test answer", ANSWER, 9.1)
    _arrow(ax, (2.26, .32), (2.97, .32))
    _arrow(ax, (6.06, .32), (5.15, .32))
    fig.savefig(out / "train-test-tokens.png", dpi=205, facecolor="white")
    plt.close(fig)


def dream_graph(out: Path) -> None:
    """Show the pre-arrival teacher, the lifetime of the target cache and the learner updates."""
    fig, ax = plt.subplots(figsize=(7.35, 2.6), layout="constrained")
    ax.set(xlim=(0, 10), ylim=(-.02, 3.55))
    ax.axis("off")
    xs = (.04, 2.61, 5.18, 7.75)
    width, height = 2.17, .85
    rows = [
        (2.29, ["Pre-arrival model\n(fixed anchor)", "FP16 writer\nsamples tokens",
                "Anchor rescores\nkept tokens in BF16", "Dream pool\ntokens + top 32"], [FIXED] * 4),
        (.22, ["20 current\nlabeled examples", "Train learner on\nrows and dreams",
               "Final dream\nconsolidation", "Updated model\nnext arrival’s anchor"], [TRAIN] * 4),
    ]
    for y, labels, colors in rows:
        for x, label, color in zip(xs, labels, colors):
            _box(ax, x, y, width, height, label, color, 9.6)
        for x, nxt in zip(xs, xs[1:]):
            _arrow(ax, (x + width + .02, y + height / 2), (nxt - .03, y + height / 2))
    bus = 1.48
    origin = xs[3] + width / 2
    ax.plot([origin, origin, xs[1] + width / 2], [2.27, bus, bus], color=TEAL, lw=1.15)
    for target in xs[1:3]:
        center = target + width / 2
        _arrow(ax, (center, bus + .02), (center, .22 + height + .02))
    ax.text(5.9, bus + .11, "Fixed targets for both practice phases", ha="center", fontsize=9, color=TEAL)
    fig.savefig(out / "dream-state-flow.png", dpi=205, facecolor="white")
    plt.close(fig)

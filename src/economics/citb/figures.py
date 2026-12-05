"""Publication figures drawn from the paired confirmation trajectories."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .files import CONFIG

NAMES = {
    "sequential": "Sequential",
    "dream-quarter": "DT ¼×",
    "dream-full": "DT 1×",
    "replay-quarter": "Replay, lower budget",
    "replay-full": "Replay, higher budget",
    "extra-current": "Extra current passes",
}
COLORS = {
    "sequential": "#242d3b",
    "dream-quarter": "#dc8154",
    "dream-full": "#a13b28",
    "replay-quarter": "#62a8b0",
    "replay-full": "#176783",
    "extra-current": "#77579a",
}
STYLES = {
    "sequential": "-",
    "dream-quarter": "--",
    "dream-full": "-",
    "replay-quarter": "--",
    "replay-full": "-",
    "extra-current": ":",
}


def curves(output, studies, h):
    """Plot paired held-out transfer, learning time and audit time as tasks arrive."""
    studies = sorted((s for s in studies if s["horizon"] == h and s["order"] > 1), key=lambda s: s["order"])
    plt.rcParams.update(
        {
            "font.size": 9,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#252d36",
            "axes.edgecolor": "#aeb6ba",
            "axes.titleweight": "semibold",
            "savefig.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(4, 2, figsize=(9, 7.4), sharex="col", sharey="row")
    for col, study in enumerate(studies):
        axes[0, col].set_title(f"Released order {study['order']}", loc="left")
        for p, history in study["series"].items():
            time = [r["stage"] for r in history]
            vals = (
                [r["AR"]["value"] for r in history],
                [r.get("BWT", {}).get("value", np.nan) for r in history],
                [r["cumulative_update_seconds"] / 60 for r in history],
                [r["cumulative_audit_seconds"] / 60 for r in history],
            )
            for ax, y in zip(axes[:, col], vals, strict=True):
                ax.plot(time, y, color=COLORS[p], ls=STYLES[p], lw=1.65)
                ax.grid(axis="y", alpha=0.18)
        axes[1, col].axhline(0, color="#8c979e", lw=0.8, zorder=0)
        axes[-1, col].set_xticks([1] + [v for v in CONFIG["milestones"] if v <= h])
        axes[-1, col].set_xlabel("Tasks learned")
    for ax, label in zip(
        axes[:, 0],
        (
            "Mean ROUGE-L",
            "Backward transfer\n(points)",
            "Cumulative update\n(minutes)",
            "Cumulative audit\n(minutes)",
        ),
        strict=True,
    ):
        ax.set_ylabel(label)
    handles = [
        Line2D([0], [0], color=COLORS[p], linestyle=STYLES[p], linewidth=2, label=NAMES[p])
        for p in CONFIG["policies"]
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=(0, 0.085, 1, 1))
    fig.savefig(output / f"resource-and-transfer-{h}.png", dpi=175)
    plt.close(fig)


def frontier_plot(output, studies, h):
    """Draw the observed minimum cost or reason for its absence at each registered target."""
    panels = sorted((s for s in studies if s["horizon"] == h), key=lambda s: s["order"])
    milestones = [t for t in CONFIG["milestones"] if t <= h]
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 4.1), sharey=True)
    labels = [
        (a, loss_limit) for a in CONFIG["acquisition_targets"] for loss_limit in CONFIG["retention_limits"]
    ]
    from matplotlib.patches import Rectangle

    for ax, study in zip(axes, panels, strict=True):
        rows = {(f["stage"], f["acquisition"], f["loss"]): f for f in study["frontier"]}
        for j, t in enumerate(milestones):
            for i, (a, loss_limit) in enumerate(labels):
                row = rows[t, a, loss_limit]
                color = {"measured": "#beded0", "unreached": "#f1dfce", "unresolved": "#dbe2e5"}[
                    row["status"]
                ]
                ax.add_patch(
                    Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=color, edgecolor="white", linewidth=1.2)
                )
                s = (
                    f"{row['seconds'] / 60:.1f}"
                    if row["seconds"] is not None
                    else ("×" if row["status"] == "unreached" else "?")
                )
                ax.text(j, i, s, ha="center", va="center", fontsize=9, color="#203139")
        ax.set(
            xlim=(-0.5, len(milestones) - 0.5),
            ylim=(len(labels) - 0.5, -0.5),
            xticks=range(len(milestones)),
            xticklabels=milestones,
            xlabel="Tasks learned",
        )
        ax.set_title(f"Order {study['order']} · {study['split']}", fontsize=10)
        ax.tick_params(length=0, pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_yticks(range(len(labels)), [f"{a:.0%}   /   {loss_limit} pt" for a, loss_limit in labels])
    axes[0].set_ylabel("Acquisition / allowed loss")
    fig.text(
        0.5,
        0.015,
        "Numbers give the least measured update time in minutes.    ×  Target missed      ?  Reference unresolved",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(output / f"competence-cost-{h}.png", dpi=175)
    plt.close(fig)

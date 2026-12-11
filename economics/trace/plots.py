"""Figures for the paired TRACE schedules, with common axes and method keys."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .stream import CONFIRM, SOURCES

NAMES = {"dt": "Dreaming Transformer", "replay": "All-history replay", "osft": "OSFT", "retrieval": "Causal retrieval"}
COLORS = {"dt": "#294d91", "replay": "#a14d18", "osft": "#197057", "retrieval": "#76458f"}
LINES = {"dt": "-", "replay": "--", "osft": "-.", "retrieval": ":"}
MARKS = {"dt": "o", "replay": "s", "osft": "^", "retrieval": "D"}
STYLE = {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9ba7b0",
         "axes.labelcolor": "#233747", "axes.titlesize": 11, "legend.fontsize": 9, "figure.facecolor": "white"}


def _save(figure, first_axis, destination):
    handles, labels = first_axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, columnspacing=2.0)
    figure.savefig(destination, dpi=195)
    plt.close(figure)


def matched_exposure_plot(out: Path, points: list[dict]) -> None:
    """Compare full-panel scores after equal exposure to the active source."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.35), sharey=True, layout="constrained")
        for ax, seed in zip(axes, CONFIRM):
            for family, name in NAMES.items():
                rows = [r for r in points if r["seed"] == seed and r["family"] == family and r["intervening_tokens"] is not None]
                ax.scatter([r["intervening_tokens"] / 1000 for r in rows], [r["mixed_minus_source_only"] for r in rows],
                           label=name, color=COLORS[family], marker=MARKS[family], s=21, alpha=.78)
            ax.axhline(0, color="#5a6770", lw=.85)
            ax.grid(axis="y", alpha=.19)
            ax.set_title(f"Seed {seed}", loc="left")
            ax.set_xlabel("Intervening tokens (thousands)")
        axes[0].set_ylabel("Mixed minus source-only score (points)")
        _save(fig, axes[0], out / "matched-exposure.png")


def _cost_figure(out, runs, unit):
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.12), sharey=True, layout="constrained")
    for ax, seed in zip(axes, CONFIRM):
        for result in (r for r in runs if r["seed"] == seed):
            family = result["family"]
            stages = result["details"]
            x = [v["arrival"] if unit == "arrivals" else v["incoming_tokens"] / 1000 for v in stages]
            y = [v["inclusive_fpe"] / 1e6 for v in stages]
            ax.plot(x, y, color=COLORS[family], linestyle=LINES[family], label=NAMES[family], lw=1.7)
            for field, marker in (("first_bound_miss", "X"), ("first_measurement_gap", "s")):
                event = result[field]
                if event:
                    i = event["arrival"] - 1
                    ax.scatter(x[i], y[i], marker=marker, facecolors="none" if marker == "s" else COLORS[family],
                               edgecolors=COLORS[family] if marker == "s" else "white", linewidth=.9,
                               s=51 if marker == "s" else 49, zorder=5)
        ax.set_title(f"Seed {seed}", loc="left")
        ax.set_xlabel("Completed arrivals" if unit == "arrivals" else "Incoming tokens (thousands)")
        ax.grid(axis="y", alpha=.19)
        ax.set_ylim(bottom=0)
        if unit == "arrivals":
            ax.set_xlim(0, 51)
            ax.axvline(48, color="#72787c", lw=.7, ls=":")
    axes[0].set_ylabel("Cumulative cost (million FPE)")
    _save(fig, axes[0], out / f"cost-by-{unit}.png")


def _source_figure(out, runs, seed):
    fig, axes = plt.subplots(4, 2, figsize=(7.25, 6.35), sharex=True, layout="constrained")
    for ax, source in zip(axes.flat, SOURCES):
        for result in (r for r in runs if r["seed"] == seed):
            family = result["family"]
            details = result["details"]
            first = next(v for v in details if v["source"] == source)
            baseline = first["transfer"]["pre"] - first["transfer"]["forward_delta"]
            visits = [v for v in details if source in v["scores"]]
            ax.plot([0] + [v["arrival"] for v in visits], [baseline] + [v["scores"][source]["small"] for v in visits],
                    label=NAMES[family], color=COLORS[family], linestyle=LINES[family], lw=1.4)
            if family == "dt":
                for v in details:
                    if v["source"] == source:
                        ax.axvline(v["arrival"], color="#82909a", lw=.60, alpha=.54, zorder=0)
        ax.set(title=source, ylim=(-2, 102), xlim=(0, 51), yticks=[0, 50, 100])
        ax.grid(axis="y", alpha=.17)
    for ax in axes[-1]:
        ax.set_xlabel("Completed arrivals")
    for ax in axes[:, 0]:
        ax.set_ylabel("Score")
    _save(fig, axes[0, 0], out / f"source-scores-{seed}.png")


def figures(out: Path, runs: list[dict]) -> None:
    """Plot both cost denominators and the eight source trajectories for each held-out seed."""
    with plt.rc_context(STYLE):
        for unit in ("arrivals", "tokens"):
            _cost_figure(out, runs, unit)
        for seed in CONFIRM:
            _source_figure(out, runs, seed)

"""Draw the study schedule, observed learning curves, and paired capability changes."""

from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np


ARMS = {
    "finetune_free": "Nightly dreams",
    "finetune_nodream": "Ordinary night",
    "day_whole_morning_evening_dawn": "Daytime repeats",
    "day_whole_morning_evening_once": "Evening review + dreams",
    "day_whole_ema_2day": "Moving teacher",
    "once_nodream": "Evening review alone",
    "replay_stored": "Stored replay*",
    "day_whole_ema_rolling": "Rolling teacher",
}
COLORS = {
    "finetune_free": "#105b77",
    "day_whole_morning_evening_once": "#429a85",
    "once_nodream": "#a65d2b",
    "replay_stored": "#7d5390",
    "finetune_nodream": "#785333",
    "day_whole_ema_2day": "#788c35",
    "day_whole_ema_rolling": "#788c35",
    "day_whole_morning_evening_dawn": "#545f7a",
}
TASKS = {
    "mmlu": "MMLU",
    "hellaswag": "HellaSwag",
    "arc_challenge": "ARC-C",
    "winogrande": "WinoGrande",
    "gsm8k": "GSM8K",
    "humaneval": "HumanEval",
    "belebele_deu_Latn": "German",
    "belebele_nld_Latn": "Dutch",
    "belebele_fra_Latn": "French",
    "pubmedqa": "PubMedQA",
}
SOURCES = {"news": "#3389a0", "science": "#de9e48", "code": "#8064a6"}
LONG_METHODS = (
    "finetune_free",
    "finetune_nodream",
    "day_whole_morning_evening_once",
    "day_whole_ema_rolling",
    "replay_stored",
)


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(fig, path):
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)


def timeline(out, period="pilot"):
    """Show daily window supply and exactly when the closed-book probes are scored."""
    stream = json.loads((out / f"inputs/{period}-stream.json").read_text())
    dates = stream["dates"]
    n = len(dates)
    long = period == "dated"
    marks = [1, 31, 60, 91, 121, 152, 180] if long else list(range(1, n + 1))
    fig, axes = plt.subplots(2, 1, figsize=(8.3, 5.4), layout="constrained", height_ratios=[1, 1.65])
    days = np.arange(1, len(dates) + 1)
    bottom = np.zeros(len(days))
    for s in ("code", "news", "science"):
        values = np.array([stream["volume"][d][s]["train"] for d in dates])
        axes[0].bar(
            days,
            values,
            bottom=bottom,
            color=SOURCES[s],
            width=1.0 if long else 0.81,
            label={"news": "VOA", "science": "Europe PMC", "code": "Rust"}[s],
        )
        bottom += values
    axes[0].set(ylabel="Training windows", xticks=marks, xlim=(0.35, n + 0.65), ylim=(0, 670), yticks=[0, 300, 608])
    axes[0].legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.36))
    span = "January–June" if long else "December"
    axes[0].set_title(f"A   Each {span} UTC date supplies 608 training windows", loc="left", fontsize=11)
    nights = np.arange(n + 1)
    grid = np.zeros((n, n + 1), dtype=int)
    for i in range(n):
        grid[i, 0] = 1
        grid[i, i + 1] = 2
        grid[i, i + 2 :] = 3
    ax = axes[1]
    ax.imshow(
        grid,
        aspect="auto",
        interpolation="nearest",
        cmap=ListedColormap(["#f4f4f1", "#9daab9", "#cc8641", "#397f78"]),
        vmin=0,
        vmax=3,
    )
    ax.set(
        xlabel="Checkpoint night (0 is the shared pretrained model)",
        ylabel="Date of source windows",
        xticks=[0, 30, 60, 90, 120, 150, 180] if long else nights,
        yticks=[0, 30, 59, 90, 120, 151, 179] if long else [0, 3, 6, 9, 13],
        yticklabels=["Jan 1", "Jan 31", "Feb 29", "Mar 31", "Apr 30", "May 31", "Jun 28"] if long else ["Dec 1", "Dec 4", "Dec 7", "Dec 10", "Dec 14"],
    )
    ax.set_title("B   Every row contains 20 training and 20 held-out questions", loc="left", fontsize=11)
    if long:
        ax.plot(days, days - 1, color="#cc8641", linewidth=1.0)
        for night in range(30, 181, 30):
            ax.axvline(night, color="#ffffff", linewidth=0.65, alpha=0.7)
    else:
        ax.set_xticks(np.arange(-0.5, 15), minor=True)
        ax.set_yticks(np.arange(-0.5, 14), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.75)
        ax.tick_params(which="minor", length=0)
    for tone, label in (
        ("#9daab9", "Base"),
        ("#cc8641", "Pre- and post-lesson"),
        ("#397f78", "Nightly retention"),
    ):
        ax.scatter([], [], c=tone, marker="s", s=58, label=label)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, frameon=False)
    save(fig, out / f"{period}-timeline.png")


def core_curves(out):
    """Show same-seed trajectories on first acquisition, delayed retention and general English."""
    rows = csv_rows(out / "daily-losses.csv")
    pairs = ("finetune_free", "replay_stored", "day_whole_morning_evening_once", "once_nodream")
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6), sharex=True, layout="constrained")
    for ax, (subject, title) in zip(
        axes.flat,
        (("code", "Code"), ("dutch", "Dutch"), ("french", "French"), ("web", "General English (WikiText)")),
    ):
        for arm in pairs:
            traces = []
            for seed in ("0", "1"):
                r = sorted(
                    (v for v in rows if v["arm"] == arm and v["seed"] == seed), key=lambda v: int(v["night"])
                )
                traces.append([float(v[subject]) for v in r])
            a, b = np.array(traces)
            ax.fill_between(range(39), np.minimum(a, b), np.maximum(a, b), color=COLORS[arm], alpha=0.10)
            ax.plot(range(39), (a + b) / 2, color=COLORS[arm], lw=1.85, label=ARMS[arm])
        ax.set_title(title, loc="left", fontsize=12)
        ax.set(xticks=[0, 6, 12, 20, 26, 32, 38], xlim=(0, 38), ylabel="Nats per token")
        ax.grid(axis="y", alpha=0.18)
    for ax in axes[-1]:
        ax.set_xlabel("Night")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
    save(fig, out / "core-learning.png")


def capabilities(out):
    """Display item-paired changes from the shared base at all 15 trained checkpoints."""
    rows = csv_rows(out / "core-capabilities.csv")
    arms = (
        "finetune_free",
        "finetune_nodream",
        "day_whole_morning_evening_dawn",
        "day_whole_morning_evening_once",
        "day_whole_ema_2day",
    )
    values = {
        (r["arm"], int(r["night"]), r["task"]): 100 * float(r["delta"])
        for r in rows
        if r["coverage"] == "all"
    }
    labels = [f"{ARMS[a]} · {n}" for n in (12, 26, 38) for a in arms]
    data = np.array([[values[a, n, t] for t in TASKS] for n in (12, 26, 38) for a in arms])
    limit = max(1, np.max(np.abs(data)))
    fig, ax = plt.subplots(figsize=(10.1, 6.8), layout="constrained")
    obj = ax.imshow(data, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    for i in range(len(labels)):
        for j in range(len(TASKS)):
            ax.text(
                j,
                i,
                f"{data[i, j]:+.1f}",
                ha="center",
                va="center",
                fontsize=8.7,
                color="white" if abs(data[i, j]) > 0.57 * limit else "#16252d",
            )
    ax.set(
        yticks=range(len(labels)), yticklabels=labels, xticks=range(len(TASKS)), xticklabels=TASKS.values()
    )
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", rotation=38)
    for i in (4.5, 9.5):
        ax.axhline(i, color="white", lw=2)
    fig.colorbar(obj, ax=ax, shrink=0.7, label="Percentage points from base")
    save(fig, out / "capability-changes.png")


def facts(out, period):
    """Show gold-answer likelihood changes by exposure age, with both training seeds."""
    long = period == "dated"
    chosen = LONG_METHODS if long else ("finetune_nodream",)
    groups = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    with (out / f"{period}-by-exposure-day.csv").open() as file:
        for r in csv.DictReader(file):
            if r["phase"] == "night":
                cell = groups[r["arm"], r["seed"], r["split"]][int(r["age"])]
                cell[0] += float(r["delta_pre_logp"])
                cell[1] += 1
    fig, axes = plt.subplots(
        2 if long else 1,
        3 if long else 1,
        figsize=(8.6, 4.65) if long else (7.6, 3.4),
        squeeze=False,
        sharey=True,
        sharex=long,
        layout="constrained",
    )
    for i, (ax, arm) in enumerate(zip(axes.flat, chosen)):
        for split, color in (("train", "#246775"), ("holdout", "#ad6d35")):
            for seed, style in (("0", "-"), ("1", "--")):
                group = groups[arm, seed, split]
                ages = sorted(group)
                ax.plot(
                    ages,
                    [group[a][0] / group[a][1] for a in ages],
                    style,
                    color=color,
                    lw=1.6,
                    label=f"{split}, seed {seed}",
                )
        ax.axhline(0, color="#363b40", lw=0.9)
        ax.set_title(ARMS[arm], fontsize=10 if long else None)
        if not long or i >= 3:
            ax.set_xlabel("Nights after lesson")
        if long:
            ax.set(xlim=(-2, 181), xticks=(0, 60, 120, 180))
        ax.grid(axis="y", alpha=0.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if long:
        fig.supylabel("Gold-answer log probability minus pre-lesson value (nats)", fontsize=10)
        axes[-1, -1].axis("off")
        axes[-1, -1].legend(handles, labels, loc="center left", frameon=False)
    else:
        axes[0, 0].set_ylabel("Gold-answer log probability\nminus pre-lesson value (nats)")
        fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    save(fig, out / f"{period}-retention.png")


def dated_capabilities(out):
    """Compare the same three capability tests at six successive 30-night milestones."""
    rows = csv_rows(out / "dated-capabilities.csv")
    fig, axes = plt.subplots(3, 1, figsize=(8.1, 6.4), sharex=True, layout="constrained")
    for ax, task in zip(axes, ("hellaswag", "pubmedqa", "humaneval")):
        for arm in LONG_METHODS:
            points = defaultdict(list)
            for r in rows:
                if (r["arm"], r["task"], r["coverage"]) == (arm, task, "all"):
                    points[int(r["night"])].append(100 * float(r["delta"]))
            nights = sorted(points)
            if nights != list(range(30, 181, 30)) or any(len(v) != 2 for v in points.values()):
                raise ValueError(f"Incomplete 30-night series: {arm}/{task}")
            ax.plot(
                [0, *nights], [0, *[np.mean(points[n]) for n in nights]],
                color=COLORS[arm], label=ARMS[arm], lw=1.6, marker="o", markersize=3,
            )
        ax.axhline(0, color="#646767", linewidth=0.7)
        ax.set_ylabel("Change (pp)")
        ax.set_title(TASKS[task], loc="left", fontsize=10)
        ax.grid(axis="y", alpha=0.2)
    axes[-1].set(xlabel="Training night", xticks=range(0, 181, 30))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    save(fig, out / "dated-capabilities.png")


def acquisition(out, period):
    """Display exposure-specific lesson gains over the calendar, with dates paired before averaging."""
    pilot = period == "pilot"
    chosen = ("finetune_nodream",) if pilot else LONG_METHODS
    lessons = defaultdict(dict)
    with (out / f"{period}-by-exposure-day.csv").open() as file:
        for r in csv.DictReader(file):
            if r["phase"] == "night" and r["age"] == "0":
                lessons[r["arm"], int(r["seed"]), r["date"]][r["split"]] = np.array(
                    [float(r["delta_pre_logp"]), 100 * float(r["delta_pre_acc"])]
                )
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.2), sharex=True, layout="constrained")
    for arm in chosen:
        groups = defaultdict(list)
        for (method, seed, date), pair in lessons.items():
            if method == arm:
                label = date[-2:] if pilot else date[:7]
                groups[seed, label].append(pair["train"] - pair["holdout"])
        labels = sorted({label for _, label in groups})
        observed = np.array([[np.mean(groups[seed, label], axis=0) for label in labels] for seed in (0, 1)])
        x = np.arange(len(labels))
        for metric, ax in enumerate(axes):
            series = observed[:, :, metric]
            ax.fill_between(x, series.min(0), series.max(0), color=COLORS[arm], alpha=0.12)
            ax.plot(x, series.mean(0), color=COLORS[arm], label=ARMS[arm], lw=1.6, marker="o", markersize=3)
    for ax, label in zip(axes, ("Log probability (nats)", "Accuracy (pp)")):
        ax.axhline(0, color="#646767", linewidth=0.8)
        ax.grid(axis="y", alpha=0.18)
        ax.set_ylabel(label)
    axes[-1].set(xticks=x, xticklabels=labels, xlabel="December lesson date" if pilot else "UTC lesson month")
    if not pilot:
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    save(fig, out / f"{period}-acquisition.png")


def main(out):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    timeline(out)
    if (out / "inputs/dated-probe-audit.json").exists():
        timeline(out, "dated")
    if (out / "daily-losses.csv").exists():
        core_curves(out)
    if (out / "core-capabilities.csv").exists():
        capabilities(out)
    if (out / "dated-capabilities.csv").exists():
        dated_capabilities(out)
    for period in ("pilot", "dated"):
        if (out / f"{period}-by-exposure-day.csv").exists():
            facts(out, period)
            acquisition(out, period)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

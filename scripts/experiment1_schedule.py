"""Draw the core curriculum and optimizer order directly from the experiment scheduler."""

from collections import Counter
from itertools import groupby
from pathlib import Path

from dreaming_transformer.data import DOMAINS, core_stream
from dreaming_transformer.schedule import ARMS, Protocol, events
from run_7b_pilot import CORE


def schedule_figure():
    """Render the 38-day curriculum and the optimizer updates within one day of each condition."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, (stream, updates) = plt.subplots(2, 1, figsize=(12, 7.2), gridspec_kw={"height_ratios": [1, 1.55]})
    fig.subplots_adjust(left=.20, right=.97, bottom=.16, top=.88, hspace=.82)
    fig.suptitle("Experiment 1 training schedule", x=.035, y=.98, ha="left", fontsize=20)
    colors = dict(zip(DOMAINS, ("#2474a6", "#e39536", "#29836d", "#8a68a1", "#bb5665"), strict=True))
    names = ("Python code", "German", "Dutch", "PubMed", "French")
    stream.set_title("Fresh passages supplied on each simulated day", loc="left", fontsize=13)
    for n, spec in enumerate(core_stream(), 1):
        bottom = 0
        for domain, amount in spec.quotas:
            stream.bar(n, amount, bottom=bottom, width=.96, color=colors[domain], linewidth=0)
            bottom += amount
    stream.set_xlim(.45, 38.55)
    stream.set_xticks([1, 6, 7, 12, 15, 17, 20, 26, 29, 35, 38])
    stream.set_yticks([0, 320, 640])
    stream.set_ylabel("Passages")
    stream.legend(handles=[Patch(color=colors[k], label=v) for k, v in zip(DOMAINS, names, strict=True)],
                  loc="upper left", bbox_to_anchor=(0, -.19), ncols=5, frameon=False, fontsize=9)
    updates.set_title("Order of optimizer updates within one simulated day", loc="left", fontsize=13)
    cfg = Protocol()
    types = {"text1": "#164761", "text2": "#3884a1", "text3": "#8cbec6", "dream": "#e1ab5f", "block": "#846b9e"}
    for pos, arm in enumerate(CORE):
        steps, seen = [], Counter()
        for event in events(cfg, ARMS[arm], range, range):
            if event.kind == "text":
                seen.update(event.windows)
                steps.append(f"text{seen[event.windows[0]]}")
            elif event.kind == "dream":
                steps.append("block" if event.block else "dream")
        start = 0
        for kind, group in groupby(steps):
            length = sum(1 for _ in group)
            updates.broken_barh([(start, length)], (pos - .31, .62), facecolors=types[kind], linewidth=0)
            start += length
        updates.text(start + 3, pos, str(start), va="center", fontsize=9)
    updates.set_yticks(range(len(CORE)), ("Ordinary training", "Nightly dreaming", "Daytime repeats",
                                          "Single daytime pass", "Moving teacher"))
    updates.set_ylim(len(CORE) - .45, -.6)
    updates.set_xlim(0, 410)
    updates.set_xticks((0, 38, 76, 114, 160, 228, 300, 388))
    updates.set_xlabel("Optimizer update in sequence  ·  16 passages per update")
    updates.vlines(2 * cfg.arrivals, 3 - .37, 3 + .37, colors="black", linewidth=1.4)
    updates.text(2 * cfg.arrivals + 3, 3 - .36, "Evening passes start", va="bottom", fontsize=8)
    updates.legend(handles=[Patch(color=types[k], label=name) for k, name in
                            (("text1", "Text · first"), ("text2", "Text · second"), ("text3", "Text · third"),
                             ("dream", "Interleaved dream"), ("block", "Dream block"))],
                   loc="upper left", bbox_to_anchor=(0, -.24), ncols=5, frameon=False, fontsize=9)
    for axes in (stream, updates):
        axes.spines[["top", "right"]].set_visible(False)
        axes.tick_params(length=3)
    fig.text(.035, .026, "Each day supplies 640 passages. A seeded shuffle sets aside 32. "
             "Every condition trains on the remaining 608 three times.", fontsize=10)
    return fig


def daily_counts(stream, seed):
    """Count the real examples supplied, withheld, and presented in each day of a specific seed."""
    from dreaming_transformer.randomness import generator
    counts = []
    for n, spec in enumerate(stream.days, 1):
        day = stream.day(n, generator(seed, n, "split"))
        trained = Counter(DOMAINS[i] for i in day.train_sources.tolist())
        counts.append({"day": n, "sources": {domain: {"supplied": supplied, "withheld": supplied - trained[domain],
                       "trained_once": trained[domain], "total_text_presentations": 3 * trained[domain]}
                       for domain, supplied in spec.quotas}})
    return counts


def write_schedule(study):
    """Publish the figure and exact per-seed source counts alongside the study's records."""
    from dreaming_transformer.data import DataBundle, Stream
    from run_7b_pilot import write_json
    bundle = DataBundle.load(study / "data")
    stream = Stream(Protocol(), bundle, core_stream())
    write_json(study / "daily-source-counts.json", {s: daily_counts(stream, s) for s in (0, 1)})
    schedule_figure().savefig(study / "training-schedule.png", dpi=160)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    write_schedule(parser.parse_args().study)

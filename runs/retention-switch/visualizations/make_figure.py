"""Draw a standalone overview of the recorded Dutch-to-German training schedule."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "docs/retention-training-schedule.png"
records = json.loads((HERE / "schedule-data.json").read_text())
fig = plt.figure(figsize=(13.5, 8.7), dpi=145, facecolor="white")
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(780, 0))
ax.axis("off")
ink, secondary, grid = "#192D36", "#41535C", "#D9E1E4"
colors = {"t": "#176494", "d": "#27744B", "r": "#954716"}
letters = {"t": "G", "d": "D", "r": "R"}


def text(x, y, value, size=13, color=ink, weight="normal", align="left"):
    return ax.text(x, y, value, fontsize=size, fontfamily="Lato", color=color, weight=weight,
                   va="center", ha=align, linespacing=1.14)


def line(y):
    ax.plot([28, 1172], [y, y], color=grid, linewidth=0.9)


def inputs(x, day, source, selection):
    text(x, 93, day, 13, secondary, "bold")
    text(x, 119, source, 18, ink, "bold")
    text(x, 144, selection, 13, secondary)


text(28, 33, "What each model trained on, in order", 28, weight="bold")
text(28, 61, "Dutch-to-German retention experiment    ·    One optimizer update trains on 16 passages together.", 14, secondary)
inputs(28, "DAY 1   /   SHARED CHECKPOINT", "Dutch Wikipedia", "608 passages from newly created articles")
inputs(444, "DAY 2   /   FIRST GERMAN DAY", "German Wikipedia", "608 passages from the first German set")
inputs(836, "DAY 3   /   SECOND GERMAN DAY", "German Wikipedia", "608 further passages from the same source")
for x in (399, 796):
    ax.annotate("", xy=(x + 15, 119), xytext=(x - 12, 119),
                arrowprops={"arrowstyle": "->", "color": secondary, "lw": 1.3})
text(28, 179, "Every day, the 608 current passages are shuffled three times. Each condition gets the same 1,824 current-text presentations.", 14)
line(201)
text(28, 231, "Batch order on each German day", 22, weight="bold")
for x, key, label in ((28, "t", "Fresh German"), (237, "d", "Model-generated dream"), (539, "r", "Replay of stored text")):
    ax.add_patch(Rectangle((x, 251), 24, 21, color=colors[key], linewidth=0))
    text(x + 12, 261, letters[key], 12, "white", "bold", "center")
    text(x + 33, 261, label, 13)
text(28, 298, "Condition", 13, secondary, "bold")
text(226, 298, "First 8 updates  →", 13, secondary, "bold")
text(535, 298, "Whole day, in sequence", 13, secondary, "bold")
line(315)

conditions = [
    ("plain", "Ordinary training", "114 German batches", "1,824 fresh German presentations"),
    ("dream", "Dreaming", "114 German → dream pairs, then 160 more dream batches",
     "1,824 fresh German + 4,384 dream presentations"),
    ("replay", "Replay with\na final block", "114 German → replay pairs, then 186 or 187 more replay batches",
     "1,824 fresh German + 4,800 (seed 0) or 4,816 (seed 1) replay presentations"),
    ("replay_interleaved", "Evenly interleaved\nreplay", "After each of 114 German batches, take two or three replay batches",
     "Same examples and totals as final-block replay, in a different order"),
]
for index, (name, title, rule, totals) in enumerate(conditions):
    top = 315 + index * 59
    text(28, top + 29, title, 15, weight="bold")
    sequence = records["0"]["2"]["order"][name][:8]
    assert all(records[s][d]["order"][name][:8] == sequence for s in records for d in ("2", "3"))
    for j, code in enumerate(sequence):
        x = 226 + 33 * j
        ax.add_patch(Rectangle((x, top + 15), 29, 28, linewidth=0, facecolor=colors[code]))
        text(x + 14.5, top + 29, letters[code], 13, "white", "bold", "center")
    text(535, top + 20, rule, 14, weight="bold")
    text(535, top + 40, totals, 12.7, secondary)
    line(top + 59)

text(28, 580, "Which sources filled the replay batches?", 21, weight="bold")
text(28, 609, "Both replay conditions used the same stored batches in the same relative order.", 14, secondary)
text(28, 640, "Repeat", 13, secondary, "bold")
text(226, 640, "Day 2  ·  608 Dutch passages available", 13, secondary, "bold")
text(692, 640, "Day 3  ·  608 Dutch + 608 earlier German available", 13, secondary, "bold")
line(654)
for seed in (0, 1):
    day2 = records[str(seed)]["2"]["batches"]["r"]
    day3 = records[str(seed)]["3"]["batches"]["r"]
    dutch = sum(value < 640 for batch in day3 for value in batch)
    german = len(day3) * 16 - dutch
    y = 673 + seed * 30
    text(28, y, f"Seed {seed}", 14, weight="bold")
    text(226, y, f"{len(day2) * 16:,} Dutch presentations", 14)
    text(692, y, f"{dutch:,} Dutch + {german:,} earlier German presentations", 14)
line(723)
text(28, 751, "Dreaming starts each German day by generating a new pool of 2,048 passages, then samples that pool for its 4,384 presentations.", 13.5)
fig.savefig(OUT, facecolor="white", metadata={"Title": "Training schedule for the Dutch-to-German retention experiment"})

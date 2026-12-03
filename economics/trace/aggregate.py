"""Post hoc eight-task TRACE score from the frozen confirmation records."""
import csv
from dataclasses import asdict, dataclass, fields
import json
from math import inf, isclose
from pathlib import Path
from statistics import mean
import tarfile

from economics.trace.plots import COLORS, MARKS, NAMES
from matplotlib import pyplot as plt
from economics.trace.stream import CONFIRM, SOURCES


@dataclass(frozen=True)
class Observation:
    seed: int
    family: str
    arrival: int
    full_score: float | None = None
    source_only_score: float | None = None
    acquisition_target: float | None = None
    percent_of_reference_gain: float | None = None
    full_drop_from_best: float | None = None
    frequent_score: float | None = None
    frequent_drop_from_best: float | None = None


def trajectory(seed: int, family: str, details: list[dict], references: dict,
               campaign: dict) -> list[Observation]:
    """Compare eight simultaneous task scores with references at each task's actual exposure."""
    # Each matched source-only score minus its archived gain recovers the public checkpoint score.
    base_scores = {}
    for stage in details:
        cell = stage["acquisition"]
        if cell is not None:
            source = stage["source"]
            base = references[source, stage["visit"]] - cell["gain"]
            if not isclose(base, base_scores.setdefault(source, base), abs_tol=1e-9):
                raise ValueError(f"Inconsistent baseline for {source}, seed {seed}")
    baseline = mean(base_scores[source] for source in SOURCES)
    rows = [Observation(seed, family, 0, full_score=baseline, source_only_score=baseline)]
    visits = {}
    full_peak = frequent_peak = -inf
    for stage in details:
        arrival = stage["arrival"]
        visits[stage["source"]] = stage["visit"]
        if len(visits) < len(SOURCES):
            continue
        scores = stage["scores"]
        frequent = mean(scores[s]["small"] for s in SOURCES)
        frequent_peak = max(frequent_peak, frequent)
        full = reference = target = percent = full_drop = None
        if arrival in campaign["full_audits"]:
            full = mean(scores[s]["full"] for s in SOURCES)
            reference = mean(references[s, visits[s]] for s in SOURCES)
            gain = reference - baseline
            if gain <= 0:
                raise ValueError(f"Nonpositive benchmark reference gain at arrival {arrival}, seed {seed}")
            target = baseline + campaign["acquisition_floor"] * gain
            percent = 100 * (full - baseline) / gain
            full_peak = max(full_peak, full)
            full_drop = full_peak - full
        rows.append(Observation(seed, family, arrival, full, reference, target, percent,
                                full_drop, frequent, frequent_peak - frequent))
    return rows


def read_confirmation(root: Path, frozen: dict) -> dict[tuple[int, str], list[Observation]]:
    """Use saved native scores and matched source-only references from the same confirmation seed."""
    with (root / "matched-exposure.csv").open(newline="") as handle:
        references = {seed: {} for seed in CONFIRM}
        for row in csv.DictReader(handle):
            seed = int(row["seed"])
            cell = row["source"], int(row["visit"])
            score = float(row["source_only"])
            if not isclose(score, references[seed].setdefault(cell, score), abs_tol=1e-9):
                raise ValueError(f"Methods disagree on reference {cell}, seed {seed}")
    runs = {}
    for family, candidate in frozen["selected"].items():
        with tarfile.open(root / f"raw-confirmation-{family}.tar.gz") as archive:
            for seed in CONFIRM:
                path = f"analysis/confirmation/{family}-{candidate}/{seed}/through-50-draws-2000.json"
                audit = json.load(archive.extractfile(path))
                runs[seed, family] = trajectory(seed, family, audit["details"], references[seed], frozen["campaign"])
    return runs


def draw(runs: dict, campaign: dict, destination: Path) -> None:
    """Plot simultaneous full-panel means and the worst later loss on either unchanged panel."""
    ink = "#203344"
    muted = "#516170"
    figure = plt.figure(figsize=(10.3, 6.8), facecolor="white")
    grid = figure.add_gridspec(2, 2, height_ratios=[1.5, 1], left=.092, right=.972,
                               bottom=.105, top=.805, hspace=.67, wspace=.13)
    figure.text(.09, .945, "One TRACE score across eight tasks", fontsize=21, weight="bold", color=ink)
    figure.text(.092, .906, "Each task counts equally. The dashed target adds 90% of the source-only gain to the starting score.",
                fontsize=11, color=muted)
    labels = {"dt": "DT", "replay": "Replay", "osft": "OSFT", "retrieval": "Retrieval"}
    axes = []
    for column, seed in enumerate(CONFIRM):
        axis = figure.add_subplot(grid[0, column], sharey=axes[0] if axes else None)
        axes.append(axis)
        for family in NAMES:
            full = [r for r in runs[seed, family] if r.full_score is not None]
            axis.plot([r.arrival for r in full], [r.full_score for r in full], marker=MARKS[family],
                      color=COLORS[family], lw=2, ms=5.2, label=labels[family], zorder=3)
        targets = [r for r in runs[seed, "dt"] if r.acquisition_target is not None]
        axis.plot([r.arrival for r in targets], [r.acquisition_target for r in targets],
                  "--", color=ink, lw=1.8, label="90% acquisition target", zorder=2)
        axis.set_title(f"Seed {seed}", fontsize=13, weight="bold", loc="left", color=ink, pad=6)
        axis.set(xlim=(-1, 52), ylim=(10, 50), xticks=campaign["full_audits"], yticks=[10, 20, 30, 40, 50],
                 xlabel="Full-audit arrival")
        axis.get_xticklabels()[-2].set_ha("right")
        axis.get_xticklabels()[-1].set_ha("left")
    axes[0].set_ylabel("Mean TRACE score (0–100)")
    axes[1].tick_params(labelleft=False)
    figure.legend(*axes[0].get_legend_handles_labels(), ncol=5, frameon=False, fontsize=10,
                  loc="center left", bbox_to_anchor=(.085, .861), borderaxespad=0,
                  handlelength=2.1, columnspacing=1.7)

    loss_axis = figure.add_subplot(grid[1, :])
    loss_axis.set_title("Largest drop from an earlier eight-task score", loc="left",
                        fontsize=13, weight="bold", color=ink, pad=8)
    limit = campaign["retention_points"]
    for i, family in enumerate(NAMES):
        for seed, offset, marker in zip(CONFIRM, (-.13, .13), ("o", "s")):
            drops = [value for row in runs[seed, family] for value in
                     (row.frequent_drop_from_best, row.full_drop_from_best) if value is not None]
            worst = max(drops)
            loss_axis.scatter(i + offset, worst, marker=marker, s=51, zorder=3,
                              color=COLORS[family], facecolors=COLORS[family] if seed == CONFIRM[0] else "white",
                              linewidths=1.7)
            loss_axis.annotate(f"{worst:.1f}", (i + offset, worst), xytext=(0, 7 if worst > limit else -7),
                               textcoords="offset points", ha="center", va="bottom" if worst > limit else "top",
                               color=ink, fontsize=10)
    loss_axis.axhline(limit, ls="--", lw=1.5, color=ink)
    loss_axis.text(-.49, limit + .6, f"{limit:g}-point limit", color=ink, fontsize=9, ha="left")
    for seed, marker, fill in zip(CONFIRM, ("o", "s"), (ink, "white")):
        loss_axis.plot([], [], linestyle="none", marker=marker, markeredgecolor=ink,
                       markerfacecolor=fill, markeredgewidth=1.5, label=f"Seed {seed}")
    loss_axis.legend(ncol=2, loc="upper right", frameon=False, fontsize=10, handletextpad=.15)
    loss_axis.set(xticks=range(len(labels)), xticklabels=[labels[f] for f in NAMES], xlim=(-.52, 3.53),
                  ylim=(0, 23), yticks=[0, 5, 10, 15, 20], ylabel="Drop (points)")
    for axis in [*axes, loss_axis]:
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#dce2e5", lw=.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#9ca9b0")
        axis.tick_params(length=3, color="#9ca9b0", labelcolor=ink, labelsize=10)
    figure.text(.092, .032, "Retention checks full panels and the same 32 prompts per task at every arrival from 8 to 50.",
                fontsize=9.5, color=muted)
    figure.savefig(destination, dpi=180, facecolor="white")
    plt.close(figure)


def build(root: Path, out: Path) -> None:
    """Create the post hoc plot and the underlying eight-task measurements from the tracked release."""
    frozen = json.loads((root / "frozen.json").read_text())
    runs = read_confirmation(root, frozen)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[field.name for field in fields(Observation)], lineterminator="\n")
        writer.writeheader()
        for seed in CONFIRM:
            for family in NAMES:
                writer.writerows(asdict(row) for row in runs[seed, family])
    draw(runs, frozen["campaign"], out / "trace-aggregate.png")


if __name__ == "__main__":
    release = Path(__file__).resolve().parents[1] / "artifacts" / "trace-001"
    build(release, release / "aggregate")

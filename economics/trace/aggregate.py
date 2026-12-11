"""Post hoc eight-task TRACE score from the frozen confirmation records."""
import csv
from dataclasses import asdict, dataclass, fields
import json
from math import inf, isclose
from operator import attrgetter, itemgetter
from pathlib import Path
from statistics import mean
import tarfile

from economics.trace.plots import COLORS, NAMES
from matplotlib.lines import Line2D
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


@dataclass(frozen=True)
class RetentionDrop:
    panel: str
    peak_arrival: int | None
    peak_score: float | None
    later_arrival: int | None
    later_score: float | None
    drop_points: float


def peak_to_later_drop(rows: list[Observation], panel: str) -> RetentionDrop:
    """Locate both ends of the largest recorded loss on one fixed panel after all tasks appeared."""
    points = [(r.arrival, getattr(r, f"{panel}_score"), loss)
              for r in rows if (loss := getattr(r, f"{panel}_drop_from_best")) is not None]
    later_arrival, later_score, loss = max(points, key=itemgetter(2))
    if loss == 0:
        return RetentionDrop(panel, None, None, None, None, 0.0)
    peak_arrival, peak_score, _ = max((p for p in points if p[0] <= later_arrival), key=itemgetter(1))
    return RetentionDrop(panel, peak_arrival, peak_score, later_arrival, later_score, loss)


def draw(runs: dict, drops: dict, campaign: dict, destination: Path) -> None:
    """Show the full and frequent scores together and mark the two observations used for each loss."""
    ink, muted = "#203344", "#526170"
    names = {"dt": "DT", "replay": "Replay", "osft": "OSFT", "retrieval": "Retrieval"}
    limit = campaign["retention_points"]
    groups = len(SOURCES) * campaign["small_panel"]
    full_groups = sum(source["test"] for source in campaign["counts"].values())
    reference_series = next(iter(runs.values()))
    post_exposure = [r.arrival for r in reference_series if r.frequent_score is not None]
    figure, axes = plt.subplots(len(NAMES), len(CONFIRM), figsize=(10.8, 9.3), sharex=True, sharey=True)
    figure.subplots_adjust(left=.085, right=.976, bottom=.1, top=.775, hspace=.55, wspace=.115)
    figure.text(.085, .958, "Where the aggregate TRACE score fell", fontsize=21, weight="bold", color=ink)
    figure.text(.085, .925, f"Each task counts equally. Retention allows a fall of {limit:g} points from an earlier best on the same panel.",
                fontsize=10.8, color=muted)
    figure.text(.085, .897, f"The colored line follows the same {groups} prompt groups at each arrival from {post_exposure[0]} to {post_exposure[-1]}. Headings show scores at the marked arrivals.",
                fontsize=10.8, color=muted)
    legend = [
        Line2D([], [], color=ink, lw=1.7, label=f"{groups}-group score"),
        Line2D([], [], marker="s", linestyle="none", markerfacecolor="white", markeredgecolor=ink,
               label=f"{full_groups}-group full score"),
        Line2D([], [], color=muted, lw=1.4, ls="--", label="Full-score acquisition target"),
        Line2D([], [], marker="o", linestyle="none", color=ink, markerfacecolor="white", label="Earlier peak"),
        Line2D([], [], marker="v", linestyle="none", color=ink, label="Later low"),
    ]
    figure.legend(handles=legend, loc="center left", bbox_to_anchor=(.08, .856), ncol=5, frameon=False,
                  handlelength=1.6, columnspacing=1.45, handletextpad=.45, fontsize=9.4, borderaxespad=0)
    for column, seed in enumerate(CONFIRM):
        figure.text(axes[0, column].get_position().x0, .812, f"Seed {seed}", fontsize=13,
                    color=ink, weight="bold")
    for row, family in enumerate(NAMES):
        for column, seed in enumerate(CONFIRM):
            axis = axes[row, column]
            series = runs[seed, family]
            frequent = [r for r in series if r.frequent_score is not None]
            full = [r for r in series if r.full_score is not None]
            targets = [r for r in full if r.acquisition_target is not None]
            loss = max(drops[seed, family], key=attrgetter("drop_points"))
            color = COLORS[family]
            axis.plot([r.arrival for r in targets], [r.acquisition_target for r in targets],
                      ls="--", lw=1.2, color="#76828a", zorder=2)
            axis.plot([r.arrival for r in frequent], [r.frequent_score for r in frequent],
                      color=color, lw=1.85, zorder=3)
            axis.scatter([r.arrival for r in full], [r.full_score for r in full], marker="s",
                         s=29, edgecolors=ink, facecolors="white", linewidths=1.1, zorder=4)
            axis.set_title(f"{names[family]}  ·  {loss.drop_points:.2f}-point drop", loc="left",
                           fontsize=10.8, weight="bold", color=color, pad=5)
            if loss.drop_points > 0:
                axis.scatter(loss.peak_arrival, loss.peak_score, s=56, marker="o", edgecolors=color,
                             facecolors="white", linewidths=2, zorder=5)
                axis.scatter(loss.later_arrival, loss.later_score, s=58, marker="v", color=color, zorder=6)
                endpoints = f"{loss.peak_score:.3f} at {loss.peak_arrival} → {loss.later_score:.3f} at {loss.later_arrival}"
                axis.set_title(endpoints, loc="right", fontsize=9.1, color=muted, pad=5)
            axis.set(xlim=(-1, 52), ylim=(10, 51), xticks=[0, 8, 16, 24, 32, 40, 50], yticks=[10, 20, 30, 40, 50])
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#dce2e5", lw=.7)
            axis.spines[["top", "right"]].set_visible(False)
            axis.spines[["left", "bottom"]].set_color("#a1aeb5")
            axis.tick_params(length=3, color="#a1aeb5", labelcolor=ink, labelsize=9)
    figure.supylabel("Mean TRACE score (0–100)", x=.015, y=.445, fontsize=11, color=ink)
    figure.supxlabel("Completed arrivals", y=.048, fontsize=11, color=ink)
    audit_arrivals = ", ".join(map(str, campaign["full_audits"]))
    figure.text(.085, .017, f"Squares mark full audits at arrivals {audit_arrivals}. The acquisition target is evaluated at the four post-training full audits.",
                fontsize=9.2, color=muted)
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
    drops = {key: [peak_to_later_drop(series, panel) for panel in ("frequent", "full")]
             for key, series in runs.items()}
    with (out / "retention-drops.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["seed", "family", "panel", "peak_arrival", "peak_score",
                                                   "later_arrival", "later_score", "drop_points", "largest_for_run"],
                                lineterminator="\n")
        writer.writeheader()
        for seed in CONFIRM:
            for family in NAMES:
                pair = drops[seed, family]
                maximum = max(d.drop_points for d in pair)
                for d in pair:
                    writer.writerow({"seed": seed, "family": family, **asdict(d),
                                     "largest_for_run": d.drop_points == maximum})
    draw(runs, drops, frozen["campaign"], out / "trace-aggregate.png")


if __name__ == "__main__":
    release = Path(__file__).resolve().parents[1] / "artifacts" / "trace-001"
    build(release, release / "aggregate")

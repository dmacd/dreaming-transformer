"""Verify and report the effect of adapter rank on dreaming on the same GPT-2 stream."""

from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from experiment1_transfer import subject_phases
from report_uniform_replay import SUBJECTS, read, task_endpoints


REPO = Path(__file__).resolve().parents[1]
REFERENCE = REPO / "runs/phase0-evidence/colab/gpt2-medium/finetune_free"
OUTPUT = REPO / "docs/lora-r8-355m"
RANKS = (8, 16, 32, 64)
RATES = (0.00003, 0.0001, 0.0004, 0.001)
DENSE = "Full-weight dreams"
ARMS = {f"lora{rank}_{arm}": (rank, dreams, f"Rank-{rank} {label}")
        for rank in RANKS for arm, dreams, label in (("free", True, "dreams"), ("nodream", False, "text only"))}
METHODS = (DENSE, *(method for _, _, method in ARMS.values()))
ENDS = dict(zip(SUBJECTS, (6, 12, 20, 26, 27), strict=True))
MATCH = ("model", "revision", "tokenizer", "protocol", "world_size", "precision", "image_id", "device")
DREAM = {rank: ARMS[f"lora{rank}_free"][2] for rank in RANKS}
TEXT = {rank: ARMS[f"lora{rank}_nodream"][2] for rank in RANKS}
PROJECTED = ["attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"]


def seconds(folder: Path) -> float:
    """Sum the measured single-GPU wall time across worker attempts."""
    attempts = read(folder / "usage.json")
    if attempts[-1]["exit_code"] != 0 or any(a["exit_code"] is None for a in attempts):
        raise ValueError(f"Unfinished worker at {folder}")
    return sum(a["seconds"] for a in attempts)


def development(study: Path, arm: str, selection: dict, official: dict, dev_anchor: dict, orders: list) -> list[dict]:
    """Recompute the independent rate decision from all 38-day development fits and their input fingerprints."""
    if read(study / "development" / arm / "selection.json") != selection:
        raise ValueError(f"Combined and independent rate locks differ for {arm}")
    scores = {float(rate): value for rate, value in selection["scores"].items()}
    best_initial = min(RATES, key=lambda rate: (scores[rate], rate))
    edge = {RATES[0]: 0.00001, RATES[-1]: 0.003}.get(best_initial)
    if set(scores) != set(RATES) | ({edge} if edge else set()):
        raise ValueError(f"Unexpected learning-rate grid for {arm}")
    best = min(scores, key=lambda rate: (scores[rate], rate))
    if best != selection["rate"] or best != official["options"]["learning_rate"]:
        raise ValueError(f"Incorrect official rate for {arm}")
    fits = []
    for rate, score in sorted(scores.items()):
        folder = study / "development" / arm / f"{rate:g}"
        history = read(folder / "records.json")
        manifest = read(folder / "manifest.json")
        if (manifest["arm"] != arm or manifest["adapter"] != official["adapter"] or
                any(manifest[key] != dev_anchor[key] for key in (*MATCH, "data_hashes")) or
                (manifest["options"]["seed"], manifest["options"]["learning_rate"]) != (1, rate) or
                [row["night"] for row in history] != list(range(39)) or
                score != mean(history[-1]["eval"][s]["ce"] for s in SUBJECTS)):
            raise ValueError(f"Development fit disagrees with the recorded protocol or score at {folder}")
        check_schedule(folder, history, orders, ARMS[arm][1])
        fits.append({"rate": rate, "day38": score, "gpu_minutes": seconds(folder) / 60})
    return fits


def check_schedule(folder: Path, records: list, orders: list, dreams: bool) -> list[dict]:
    """Check every admission, real batch, practice step and generated pool against the archived protocol."""
    calendar = []
    required = ["text", "dream"] * 114 + ["block_dream"] * 160 if dreams else ["text"] * 114
    for day, order in enumerate(orders, 1):
        trace = read(folder / f"batches/night-{day:04d}.json")
        batches = [batch for kind, _, batch in trace["updates"] if kind == "text"]
        for key, values in (("admissions", trace["current_windows"]), ("real_minibatches", batches)):
            if sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest() != order[key]:
                raise ValueError(f"{folder} changed the recorded {key} on day {day}")
        if ([update[0] for update in trace["updates"]] != required or
                records[day]["day"]["pools"] != ([2048] if dreams else [])):
            raise ValueError(f"{folder} changed the dream schedule on day {day}")
        calendar.append({"day": day, "sources": dict(Counter(name for name, _ in trace["current_windows"]))})
    if len(calendar) != 38 or any(sum(day["sources"].values()) != 608 for day in calendar):
        raise ValueError(f"Incomplete training calendar at {folder}")
    return calendar


def resources(rows: list, wall_seconds: float, parameters: int, dreams: bool) -> dict:
    """Measure each component and distinguish active tensor memory, allocator reservation and trainable state."""
    fields = (("real_update_minutes", "t_text"), ("dream_update_minutes", "t_dreams"),
              ("generation_minutes", "t_gen"), ("pool_scoring_minutes", "t_targets"))
    return {"gpu_minutes": wall_seconds / 60, "peak_allocated_gb": max(r["peak_mem_gb"] for r in rows[1:]),
            "peak_reserved_gb": max(r["peak_reserved_gb"] for r in rows[1:]),
            **{name: sum(r["day"][field] for r in rows[1:]) / 60 for name, field in fields},
            "trainable_parameters": parameters, "trainable_weight_bytes": 4 * parameters,
            "adam_moments_bytes": 8 * parameters, "additional_bedtime_weight_bytes": 4 * parameters if dreams else 0}


def summarize(root: Path, reference: Path, reference_seconds: float):
    """Verify all learners and compute endpoint, acquisition, retention and resource evidence."""
    studies = {rank: root / f"lora-r{rank}-355m" for rank in RANKS}
    official = {DENSE: reference, **{name: studies[rank] / "official" / arm for arm, (rank, _, name) in ARMS.items()}}
    records = {name: read(path / "records.json") for name, path in official.items()}
    manifests = {name: read(path / "manifest.json") for name, path in official.items()}
    dense = records[DENSE]
    if any([r["night"] for r in run] != list(range(39)) or run[0]["eval"] != dense[0]["eval"] for run in records.values()):
        raise ValueError("Missing official daily measurements or a different starting model")
    audit = read(studies[8] / "input-audit.json")
    dev_anchor = read(studies[8] / "development/lora8_free/0.0001/manifest.json")
    selected, tuning, teacher, recovery, checks_minutes, device = {}, {}, {}, {}, {}, {}
    for rank, study in studies.items():
        rates = read(study / "rates.json")
        expected_arms = {a for a, (r, _, _) in ARMS.items() if r == rank}
        if set(rates) != expected_arms or read(study / "complete.json") != {"official_seed": 0, "official_nights": 38, "rates": rates}:
            raise ValueError(f"Incomplete campaign for rank {rank}")
        if read(study / "input-audit.json") != audit:
            raise ValueError(f"Official or development admissions, eval sets or real batch order differ for rank {rank}")
        selected.update(rates)
        teacher[rank] = read(study / "teacher-audit.json")
        recovery[rank] = read(study / "checks/recovery-audit.json")
        if (teacher[rank]["trainable_parameters"] != 393_216 * rank or
                teacher[rank]["zero_max_logit_change"] != 0 or
                teacher[rank]["frozen_base_parameter_version_changes"] != 0 or
                teacher[rank]["frozen_teacher_max_logit_change_after_update"] != 0 or
                min(teacher[rank][k] for k in ("adapted_cached_logit_change", "adapted_top32_probability_change")) <= 0 or
                not recovery[rank]["identical_adapter_and_adam_tensors"] or not recovery[rank]["real_order_verified"]):
            raise ValueError(f"Teacher or recovery checks failed for rank {rank}")
        checks_minutes[rank] = sum(seconds(study / "checks" / s) / 60 for s in ("continuous", "resumed", "text"))
        with (study / "official-device-memory.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                counter = device.setdefault(row["arm"], {"samples": 0, "peak_mib": 0})
                counter["samples"] += 1
                counter["peak_mib"] = max(counter["peak_mib"], int(row["device_memory_mib"]))
    if set(device) != set(ARMS):
        raise ValueError("Missing per-process device-memory observations")
    costs = {DENSE: resources(dense, reference_seconds, teacher[8]["base_parameters"], True)}
    for arm, (rank, dreams, name) in ARMS.items():
        manifest, rows, folder = manifests[name], records[name], official[name]
        adapter = manifest["adapter"]
        if (any(manifest[k] != manifests[DENSE][k] for k in (*MATCH, "data_hashes")) or
                manifest["arm"] != arm or manifest["options"]["seed"] != 0 or
                (adapter["rank"], adapter["alpha"], adapter["dropout"], adapter["projections"]) != (rank, rank, 0, PROJECTED) or
                rows[1]["held_hash"] != dense[1]["held_hash"] or
                (dreams and rows[1]["dream_hashes"] != dense[1]["dream_hashes"])):
            raise ValueError(f"Model, data, adapter or first-night samples differ at {folder}")
        costs[name] = resources(rows, seconds(folder), teacher[rank]["trainable_parameters"], dreams)
        costs[name]["whole_process_sampled_peak_gb"] = device[arm]["peak_mib"] * 2**20 / 1e9
        if not read(folder / "checkpoints/latest.json")["directory"].startswith("night-0038-"):
            raise ValueError(f"Missing endpoint checkpoint at {folder}")
        calendar = check_schedule(folder, rows, audit["official_orders"], dreams)
        tuning[arm] = development(studies[rank], arm, selected[arm], manifest, dev_anchor, audit["development_orders"])
    endpoints = task_endpoints(tuple(records.values()))
    scores = {label: dict(zip(METHODS, values, strict=True)) for label, *values in endpoints}
    subjects = {}
    for name, rows in records.items():
        subjects[name] = {}
        for subject, day in ENDS.items():
            initial, first, final = (rows[n]["eval"][subject]["ce"] for n in (0, day, 38))
            subjects[name][subject] = {"pretrained": initial, "first_phase_day": day, "first_phase_end": first,
                                       "day38": final, "change_since_first": final - first,
                                       "gain_kept_at_day38": initial - final}
    by_rank = {rank: sum(x["gpu_minutes"] for arm, (r, _, _) in ARMS.items() if r == rank for x in tuning[arm])
               for rank in RANKS}
    comparisons = {}
    for label, score in scores.items():
        differences = {f"dream_benefit_rank{r}": score[TEXT[r]] - score[DREAM[r]] for r in RANKS}
        differences.update({f"rank{r}_dream_gap_to_full": score[DREAM[r]] - score[DENSE] for r in RANKS})
        for narrow, wide in zip(RANKS, RANKS[1:]):
            differences[f"rank{wide}_gain_dreams"] = score[DREAM[narrow]] - score[DREAM[wide]]
            differences[f"rank{wide}_gain_text_only"] = score[TEXT[narrow]] - score[TEXT[wide]]
        comparisons[label] = differences
    data = {"model": manifests[DENSE]["model"], "revision": manifests[DENSE]["revision"], "seed": 0, "endpoint": scores,
            "subjects": subjects, "comparisons": comparisons, "resources": costs, "selection": selected,
            "development": tuning, "calibration_gpu_minutes_by_rank": by_rank, "calibration_gpu_minutes": sum(by_rank.values()),
            "recovery_check_gpu_minutes_by_rank": checks_minutes, "recovery_check_gpu_minutes": sum(checks_minutes.values()),
            "teacher_audits": teacher, "recovery_audits": recovery, "whole_process_device_samples": device,
            "first_night_sampling": {"dream_pools": {n: r[1]["dream_hashes"]["0"] for n, r in records.items() if r[1]["dream_hashes"]},
                                     "held_diagnostics": {n: r[1]["held_hash"] for n, r in records.items()}},
            "data_audit": {k: v for k, v in audit.items() if not k.endswith("_orders")}, "calendar": calendar,
            "input_audit_sha256": {rank: sha256((folder / "input-audit.json").read_bytes()).hexdigest()
                                   for rank, folder in studies.items()},
            "records_sha256": {n: sha256((p / "records.json").read_bytes()).hexdigest() for n, p in official.items()}}
    return tuple(records.values()), endpoints, data


def figures(output: Path, rows: tuple, calendar: list, scores: dict) -> tuple[Path, Path]:
    """Show all endpoints together and give dreaming and text-only curves a shared scale for each subject."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    colors = {8: "#ae5421", 16: "#077369", 32: "#315ea2", 64: "#8b365d"}
    styles = {8: "--", 16: "-.", 32: (0, (5, 1.8)), 64: "-"}
    dense_color, dreams_color, text_color = "#424951", "#08736b", "#9a4626"
    background = "#e2edda"
    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#a8b5ba", "axes.labelcolor": "#2c414c",
                         "text.color": "#203844", "xtick.color": "#344852", "ytick.color": "#344852"})
    fig, axes = plt.subplots(2, 3, figsize=(8, 4.0), sharex=True)
    fig.subplots_adjust(left=.10, right=.985, top=.812, bottom=.16, hspace=.72, wspace=.37)
    for ax, (label, values) in zip(axes.flat, scores.items(), strict=True):
        ax.axhline(values[DENSE], color=dense_color, ls=":", lw=1.9)
        for methods, color, marker, style in ((DREAM, dreams_color, "o", "-"), (TEXT, text_color, "s", "--")):
            ax.plot(range(len(RANKS)), [values[methods[r]] for r in RANKS], color=color, ls=style,
                    marker=marker, mfc=color if marker=="o" else "white", ms=4.8, lw=1.7)
        ax.margins(x=.09, y=.17)
        ax.set_xticks(range(len(RANKS)), RANKS)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
        ax.yaxis.set_major_formatter("{x:.2f}")
        ax.tick_params(labelsize=9, length=2)
        ax.grid(axis="y", color="#dce3e3", lw=.6)
        ax.set_axisbelow(True)
        ax.set_title(label, loc="left", fontsize=10.3, weight="bold", pad=2)
    fig.legend(handles=[Line2D([], [], color=dreams_color, marker="o", label="Adapter with dreams"),
                        Line2D([], [], color=text_color, marker="s", mfc="white", ls="--", label="Adapter with text only"),
                        Line2D([], [], color=dense_color, ls=":", lw=2, label="Full-weight dreams")],
               loc="upper center", ncol=3, frameon=False, handletextpad=.5, columnspacing=1.2)
    fig.supxlabel("Adapter rank (each step doubles)", fontsize=10, y=.017)
    fig.supylabel("Day-38 loss (nats per token)", fontsize=10, x=.015)
    endpoint = output / "endpoint.png"
    fig.savefig(endpoint, dpi=190)
    plt.close(fig)

    by_name = dict(zip(METHODS, rows, strict=True))
    phases = subject_phases(calendar)
    fig, grid = plt.subplots(5, 2, figsize=(8, 7.9), sharex=True, sharey="row")
    fig.subplots_adjust(left=.11, right=.98, bottom=.080, top=.883, wspace=.10, hspace=.52)
    for (subject, label), axes in zip(SUBJECTS.items(), grid, strict=True):
        for ax, methods in zip(axes, (DREAM, TEXT), strict=True):
            for start, end in phases[subject]:
                ax.axvspan(start - .5, end + .5, color=background, linewidth=0)
            if methods is DREAM:
                ax.plot(range(39), [row["eval"][subject]["ce"] for row in by_name[DENSE]],
                        color=dense_color, ls=":", lw=2)
            for rank, name in methods.items():
                series = [row["eval"][subject]["ce"] for row in by_name[name]]
                ax.plot(range(39), series, color=colors[rank], ls=styles[rank], lw=1.6)
            ax.grid(axis="y", lw=.55, color="#c7d2d3")
            ax.set_xlim(-.4, 38.5)
            ax.tick_params(axis="both", length=2.5, labelsize=9.5)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
        axes[0].set_title(label, loc="left", pad=2, fontsize=10.5, weight="bold")
    for ax in grid[-1]:
        ax.set_xticks((0, 6, 12, 18, 24, 30, 38))
    fig.text(.316, .929, "With dreaming", ha="center", weight="bold", fontsize=12)
    fig.text(.773, .929, "Text only", ha="center", weight="bold", fontsize=12)
    handles = [Line2D([], [], color=colors[r], ls=styles[r], label=f"Rank {r}", lw=2) for r in RANKS]
    fig.legend(handles=[Line2D([], [], color=dense_color, ls=":", label="Full weights", lw=2), *handles,
                        Patch(color=background, label="New text")], ncol=6, loc="upper center",
               bbox_to_anchor=(.52, .998), frameon=False, fontsize=9.7, columnspacing=.85, handlelength=1.8)
    fig.supxlabel("Day of training", fontsize=10.5, y=.015)
    fig.supylabel("Held-out loss (nats per token)", fontsize=10.5, x=.01)
    curves = output / "learning-curves.png"
    fig.savefig(curves, dpi=190)
    plt.close(fig)
    return endpoint, curves


def lower_or_higher(delta: float) -> str:
    return "lower" if delta >= 0 else "higher"


def decimal_rate(rate: float) -> str:
    return f"{rate:.5f}".rstrip("0")


def report(root: Path = REPO / "runs", reference: Path = REFERENCE, output: Path = OUTPUT) -> None:
    """Build the combined report and publish its underlying daily and endpoint measurements."""
    from reportlab import rl_config
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    clock = read(REPO / "docs/experiment1-355m/results.json")["total_seconds_on_one_l40s"]["Nightly dreaming"]
    rows, _, data = summarize(root, reference, clock)
    output.mkdir(exist_ok=True, parents=True)
    (output / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    with (output / "daily-losses.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("day", "subject", "new_passages", *METHODS))
        writer.writerows((day, label, data["calendar"][day-1]["sources"].get(subject, 0) if day else 0,
                          *(r[day]["eval"][subject]["ce"] for r in rows))
                         for day in range(39) for subject, label in SUBJECTS.items())
    endpoint, curves = figures(output, rows, data["calendar"], data["endpoint"])
    title = "Can a wider adapter help GPT-2 remember?"
    rl_config.useA85 = False
    doc = SimpleDocTemplate(str(output / "report.pdf"), pagesize=letter, leftMargin=44, rightMargin=44,
                            topMargin=36, bottomMargin=38, title=title, author="Dreaming Transformer project")
    ink = colors.HexColor("#203741")
    body = ParagraphStyle("body", fontName="Helvetica", fontSize=10.6, leading=14.7, spaceAfter=8, textColor=ink)
    head = ParagraphStyle("head", parent=body, fontName="Helvetica-Bold", fontSize=23, leading=26.5, spaceAfter=12)
    sub = ParagraphStyle("sub", parent=body, fontName="Helvetica-Bold", fontSize=13, leading=16, spaceAfter=6, spaceBefore=7)
    note = ParagraphStyle("note", parent=body, fontSize=9.6, leading=13.2, spaceAfter=7)

    def p(text, style=body):
        return Paragraph(text, style)

    def table(values, widths, *, summary=False, align="RIGHT"):
        t = Table(values, colWidths=widths, hAlign="LEFT")
        rules = [("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 9.4),
                 ("LEADING", (0, 0), (-1, -1), 11.5), ("TEXTCOLOR", (0, 0), (-1, -1), ink),
                 ("ALIGN", (1, 0), (-1, -1), align), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                 ("LINEBELOW", (0, 0), (-1, 0), .65, colors.HexColor("#93a3a7")),
                 ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                 ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
        if summary:
            rules.extend([("LINEABOVE", (0, -1), (-1, -1), .5, colors.HexColor("#b4c5c7")),
                          ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold")])
        t.setStyle(TableStyle(rules))
        return t

    def footer(canvas, document):
        canvas.setFont("Helvetica", 8.3)
        canvas.setFillColor(ink)
        canvas.drawString(48, 22, "GPT-2 medium   /   Five subjects over 38 days   /   Official seed 0")
        canvas.drawRightString(564, 22, str(document.page))

    final = data["endpoint"]["Five-subject mean"]
    differences = data["comparisons"]["Five-subject mean"]
    costs = data["resources"]
    subjects = data["subjects"]
    first = {m: mean(s["first_phase_end"] for s in subjects[m].values()) for m in METHODS}
    dutch = {m: scores["dutch"] for m, scores in subjects.items()}
    dense = final[DENSE]
    best = min(RANKS, key=lambda r: final[DREAM[r]])
    gap_field = f"rank{best}_dream_gap_to_full"
    largest_gaps = sorted(((s, data["comparisons"][s][gap_field]) for s in SUBJECTS.values()),
                          key=lambda pair: pair[1], reverse=True)[:2]
    closed = (final[DREAM[8]] - final[DREAM[64]]) / (final[DREAM[8]] - dense)
    gains = {r: differences[f"dream_benefit_rank{r}"] for r in RANKS}
    summary = [["Trainable weights", "With dreams", "Text only", "Dream benefit", "Dream gap to full"],
               *[[f"Rank {r}", f"{final[DREAM[r]]:.4f}", f"{final[TEXT[r]]:.4f}", f"{gains[r]:+.4f}",
                  f"{final[DREAM[r]]-dense:+.4f}"] for r in RANKS],
               ["Full weights", f"{dense:.4f}", "-", "-", "0.0000"]]
    calendar = data["calendar"]
    def arrivals(day):
        return ", ".join(f"{n} {SUBJECTS[s]}" for s, n in calendar[day-1]["sources"].items())
    schedule = table([["Days", "Real passages admitted each day, before the three passes"],
                     ["1-6 / 7-12 / 13-14", "608 Python / 608 German / 608 Python"],
                     ["15 / 16 / 17", " / ".join(arrivals(i) for i in (15,16,17))],
                     ["18-20 / 21-26 / 27","608 Dutch / 608 biomedical abstracts / 608 French"],
                     ["28 / 29"," / ".join(arrivals(i) for i in (28,29))], ["30-35 / 36-38","608 Python / 608 German"]],
                    [119, 386], align="LEFT")
    story = [p(title, head),
             p("GPT-2 learned five subjects in sequence. Before each day's lessons, the dreaming learner wrote "
               "its own passages. It practiced predicting the next token on real text and reproducing its bedtime "
               "predictions on the dreams. This helped earlier learners remember using only a small set of "
               "trainable weights, called an adapter. Here we doubled its size from rank 16 to 32 and again to "
               "64, keeping the same adapter throughout all 38 days."),
             p(f"After 38 days, <b>rank-32 dreaming scored {final[DREAM[32]]:.4f}</b> on unseen passages and rank-32 text "
               f"only scored {final[TEXT[32]]:.4f}. <b>Rank-64 dreaming scored {final[DREAM[64]]:.4f}</b> and rank-64 "
               f"text only scored {final[TEXT[64]]:.4f}. Lower loss means better predictions. Dreaming finished ahead "
               "on all five subjects at both ranks."),
             p(f"Rank 16 scored {final[DREAM[16]]:.4f} with dreams. Doubling its rank moved loss "
               f"{abs(differences['rank32_gain_dreams']):.4f} nats {lower_or_higher(differences['rank32_gain_dreams'])}. "
               f"The next doubling moved it {abs(differences['rank64_gain_dreams']):.4f} {lower_or_higher(differences['rank64_gain_dreams'])}. "
               f"Rank {best} had the lowest dreaming-adapter loss. Full-weight dreaming scored "
               f"<b>{dense:.4f}</b>. Moving from rank 8 to rank 64 {'closed' if closed >= 0 else 'widened'} "
               f"<b>{abs(closed):.1%}</b> of the original rank-8 gap. All nine learners read the same passages in the "
               "same order. Dreaming added 10,412 practice updates. With 25.17 million trainable weights, the "
               f"rank-64 dreamer took {costs[DREAM[64]]['gpu_minutes']:.1f} L40S minutes, versus "
               f"{costs[DREAM[8]]['gpu_minutes']:.1f} at rank 8. The official comparison uses one seed."),
             Image(str(endpoint), width=492, height=246),
             table(summary, [116, 85, 81, 99, 119], summary=True), Spacer(1, 7),
             p("Each of the five subjects contributes equally to the mean day-38 loss. Dream benefit is the "
               "reduction from text only at the same rank. Each small plot uses its own vertical scale.", note),
             PageBreak(), p("Learning through the subject switches", head),
             p("Each row follows one subject. Green shading marks days with new real passages in that subject. "
               "Read across to compare dreaming with text alone on the same vertical scale. Day 0 is pretrained "
               "GPT-2. A rising line after the lessons end measures how much the learner has forgotten."),
             Image(str(curves), width=468, height=468 * 7.9 / 8), Spacer(1, 6),
             p("Dutch had no new text for the final 18 days. French had one lesson on day 27 and none over the "
               "final 11 days. The table gives actual training admissions, before the three shuffled passes.", note),
             schedule, PageBreak(), p("What each learner knew", head)]

    subject_header = ["Learner", "Python", "German", "Dutch", "Biomedical", "French", "Mean"]
    subject_widths = [117, 60, 62, 58, 74, 66, 65]
    def subject_table(field, signed=False):
        fmt = "+.3f" if signed else ".4f"
        values = [subject_header]
        for name in METHODS:
            losses = [subjects[name][s][field] for s in SUBJECTS]
            values.append([name, *(format(x, fmt) for x in (*losses, mean(losses)))])
        return table(values, subject_widths)

    story += [p("Day 38 is the same endpoint for every subject. Python and German returned near the end of "
                "training, while Dutch and French had been absent for many days. Each score uses 128 held-out "
                "passages in the named subject. All losses are nats per next-token prediction."),
              p("Loss on day 38", sub), subject_table("day38"),
              Spacer(1, 8), p("Loss at the end of the first lessons", sub),
              p("We also scored each subject when its first teaching period ended. These readings come from "
                "days 6 (Python), 12 (German), 20 (Dutch), 26 (biomedical abstracts) and 27 (French)."),
              subject_table("first_phase_end"), Spacer(1, 9),
              p(f"Across those five points, dreaming scored {first[DREAM[8]]:.4f}, {first[DREAM[16]]:.4f}, "
                f"{first[DREAM[32]]:.4f} and {first[DREAM[64]]:.4f} at ranks 8, 16, 32 and 64. The "
                f"full-weight dreamer averaged {first[DENSE]:.4f}. The corresponding text-only means were "
                + ", ".join(f"{first[TEXT[r]]:.4f}" for r in RANKS[:-1]) + f" and {first[TEXT[64]]:.4f}."),
              p(f"At day 38, the two largest remaining gaps between the rank-{best} dreamer and full weights "
                f"were in {largest_gaps[0][0]} ({largest_gaps[0][1]:.3f} nats) and "
                f"{largest_gaps[1][0]} ({largest_gaps[1][1]:.3f} nats). German already benefited during its "
                f"first six lessons. At the same learning rate, loss fell from "
                f"{subjects[DREAM[8]]['german']['first_phase_end']:.3f} at rank 8 to "
                f"{subjects[DREAM[64]]['german']['first_phase_end']:.3f} at rank 64. Wider dreaming adapters "
                "improved the German and Dutch endpoints most. Python and biomedical loss both rose slightly "
                "from rank 16 to 64."),
              PageBreak(), p("What survived after a subject switch?", head),
              p("The table subtracts loss at the end of the first lessons from loss on day 38. A positive value "
                "means predictions got worse. For Python, German and biomedical text, the change includes both "
                "forgetting and later relearning. Dutch and French received no further real lessons."),
              subject_table("change_since_first", signed=True), Spacer(1, 9),
              p("Dutch after 18 days without a new passage", sub),
              p(f"All learners began at a Dutch loss of {dutch[DENSE]['pretrained']:.4f}. The gain at day 20 "
                "measures how much they learned from the lessons. The gain left at day 38 measures what survived. "
                "The fraction kept depends on how much each learner acquired."),
              table([["Learner", "Day 20 loss", "Day 38 loss", "Initial gain", "Gain left", "Kept"],
                     *[[name, f"{d['first_phase_end']:.3f}", f"{d['day38']:.3f}",
                        f"{d['pretrained']-d['first_phase_end']:.3f}", f"{d['gain_kept_at_day38']:.3f}",
                        f"{d['gain_kept_at_day38']/(d['pretrained']-d['first_phase_end']):.1%}"] for name,d in dutch.items()]],
                    [135, 76, 76, 76, 75, 62]), Spacer(1, 9),
              p(f"The rank-64 dreamer finished the Dutch lessons "
                f"{dutch[DREAM[16]]['first_phase_end']-dutch[DREAM[64]]['first_phase_end']:.3f} nats ahead of "
                f"rank 16 and kept a {dutch[DREAM[16]]['day38']-dutch[DREAM[64]]['day38']:.3f}-nat lead at day 38. "
                "The advantage came from learning more during the lessons. Once Dutch stopped, loss rose "
                f"{dutch[DREAM[16]]['change_since_first']:.3f} at rank 16, {dutch[DREAM[32]]['change_since_first']:.3f} "
                f"at rank 32 and {dutch[DREAM[64]]['change_since_first']:.3f} at rank 64. Full-weight dreaming "
                f"gave back {dutch[DENSE]['change_since_first']:.3f} nats over the same interval."),
              p(f"French had only one day of real lessons. The rank-64 learners ended it almost even, at "
                f"{subjects[DREAM[64]]['french']['first_phase_end']:.3f} with dreams and "
                f"{subjects[TEXT[64]]['french']['first_phase_end']:.3f} with text alone. Over the next 11 days "
                f"their losses rose by {subjects[DREAM[64]]['french']['change_since_first']:.3f} and "
                f"{subjects[TEXT[64]]['french']['change_since_first']:.3f} respectively."),
              PageBreak(), p("The lessons and their GPU cost", head)]
    story += [p("The same 38-day stream supplied 640 passages of 257 tokens per day. Each learner set aside 32 and "
                "read the remaining 608 in three shuffled passes with batches of 16. Each learner "
                "received 23,104 distinct training passages and made 69,312 real-passage presentations."),
              p("<b>With dreams.</b> Before the lesson, the frozen bedtime model wrote 2,048 passages. After each of "
                "114 real updates, the learner took one update on 16 dreams with 128 prediction positions each. "
                "Another 160 dream updates followed the third pass. <b>Text only.</b> These learners took the same "
                "114 real updates in the same order and zero dream updates. All learners generated 64 diagnostic "
                "samples each night."),
              p("Minutes on one L40S per official learner", sub)]
    time_fields = ("real_update_minutes", "generation_minutes", "dream_update_minutes", "pool_scoring_minutes", "gpu_minutes")
    story += [table([["Learner", "Real updates", "Generation", "Dream updates", "Pool scoring", "Total"],
                     *[[m, *(f"{costs[m][k]:.2f}" for k in time_fields)] for m in METHODS]],
                    [114, 82, 72, 91, 81, 63]), Spacer(1, 6),
              p("Total time includes setup, held-out evaluation and checkpoints. Dream updates include teacher scoring. "
                "The adapter learners saved a checkpoint nightly. The full-weight learner saved one every sixth night, "
                "and its total includes container startup and exit.", note),
              p("Memory per official learner", sub)]
    story += [table([["Learner", "Trainable\nMiB", "Bedtime\nMiB", "Adam\nMiB", "Live\nGB", "Reserved\nGB", "Sampled\nGB"],
                     *[[m, *(f"{costs[m][k]/2**20:,.0f}" for k in ("trainable_weight_bytes","additional_bedtime_weight_bytes",
                                                                       "adam_moments_bytes")),
                        f"{costs[m]['peak_allocated_gb']:.2f}", f"{costs[m]['peak_reserved_gb']:.2f}",
                        f"{costs[m]['whole_process_sampled_peak_gb']:.2f}" if "whole_process_sampled_peak_gb" in costs[m] else "-"]
                       for m in METHODS]], [117, 71, 65, 61, 53, 67, 69]), Spacer(1, 5),
              p("Live and reserved are nightly PyTorch peaks. Sampled is the peak whole-process GPU memory observed "
                "once per second. The full-weight run archived only the PyTorch measurements. MiB uses powers of "
                "two, and GB is decimal.", note),
              p("At rank 64, one 96 MiB adapter carries learning across all 38 nights. During training, the bedtime "
                "copy and Adam add 288 MiB. Generating and scoring dreams still runs the entire GPT-2 backbone. "
                f"Peak live memory was {costs[DREAM[64]]['peak_allocated_gb']:.2f} GB with the rank-64 dreamer and "
                f"{costs[DENSE]['peak_allocated_gb']:.2f} GB with full weights.", note),
              PageBreak(), p("How learning rates were selected", head),
              p("Each adapter condition tried four rates on a separate 38-day development stream (seed 1) with "
                "the same subject order and fresh training and evaluation passages. An edge winner triggered one "
                "further rate in that direction. The lowest final five-subject loss won. Official training restarted "
                "from pretrained GPT-2 on the archived stream (seed 0).")]
    grid = sorted({r["rate"] for fit in data["development"].values() for r in fit})
    grid_rows = [["Learner", *(decimal_rate(r) for r in grid), "Selected"]]
    for arm, (_, _, name) in ARMS.items():
        fit = {r["rate"]: r["day38"] for r in data["development"][arm]}
        selected = data["selection"][arm]["rate"]
        grid_rows.append([name, *[f"{fit[r]:.4f}" if r in fit else "-" for r in grid], decimal_rate(selected)])
    matched_rate_comparisons = []
    for r in RANKS:
        dream, text = (data["selection"][f"lora{r}_{kind}"]["scores"] for kind in ("free", "nodream"))
        common = dream.keys() & text.keys()
        matched_rate_comparisons.extend(dream[rate] < text[rate] for rate in common)
    story += [table(grid_rows, [114, *([320/len(grid)]*len(grid)), 68]), Spacer(1, 6),
              p("Cells show development loss at the stated rate. A dash marks an untested rate. Across the four "
                f"ranks, dreaming beat text only in {sum(matched_rate_comparisons)} of "
                f"{len(matched_rate_comparisons)} comparisons at a common rate. "
                "Full-weight dreaming used its archived rate of 0.00003.", note)]
    tuning_clock = data["calibration_gpu_minutes_by_rank"]
    checks_clock = data["recovery_check_gpu_minutes_by_rank"]
    story += [p("Calibration and single-night recovery checks", sub),
              table([["Rank", "Development fits", "Calibration (GPU-hours)", "Recovery checks (GPU-min)"],
                     *[[r, sum(len(data["development"][a]) for a, (k, _, _) in ARMS.items() if k == r),
                        f"{tuning_clock[r]/60:.2f}", f"{checks_clock[r]:.2f}"] for r in RANKS]],
                    [62, 105, 162, 174]), Spacer(1, 7),
              p("GPU-hours add across parallel fits. All four dreamers independently selected 0.0001. "
                "Text only selected 0.00001 at ranks 8 and 16, then 0.0001 at ranks 32 and 64. The text-only "
                "comparison from rank 16 to 32 therefore changes both adapter size and step size."),
              p("Terms and verification", sub),
              p("<b>Loss, acquisition and forgetting.</b> A token is one vocabulary item. Loss is the average "
                "surprise of the correct next token in nats, using natural logarithms. Acquisition is measured at "
                "the end of the first lessons. Forgetting is the loss of earlier gains after a subject disappears.", note),
              p("<b>Rank and adapter.</b> Low-rank adaptation (LoRA) freezes the pretrained backbone. A pair of "
                "smaller matrices learns a change to each of four attention and feed-forward projections in all "
                "24 blocks. Rank is the shared inner dimension. At ranks 8, 16, 32 and 64 respectively, the "
                "adapter trains 3.15, 6.29, 12.58 and 25.17 million weights. Alpha equals rank, so the scale is "
                "one throughout. Adapter dropout is zero.", note),
              p("<b>Bedtime teacher and dream practice.</b> A frozen copy of the student adapter shares the backbone "
                "and both writes and labels the dreams. The learner matches the teacher's top 32 next-token "
                "probabilities and their remaining mass. Both use BF16 arithmetic with FP32 weights and Adam "
                "optimizer state, clipping the gradient norm to one.", note),
              p("Zero adapters matched pretrained predictions. Changed teacher adapters affected generation and targets. "
                "Student updates left the backbone and teacher fixed. A day-one restart reproduced day-two samples, "
                "losses, adapter and Adam tensors at all four ranks.", note)]
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    report()

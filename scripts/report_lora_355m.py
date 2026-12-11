"""Verify and report how rank eight and rank sixteen affect dreaming on the same GPT-2 stream."""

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
RANKS = (8, 16)
RATES = (0.00003, 0.0001, 0.0004, 0.001)
DENSE = "Full-weight dreams"
ARMS = {f"lora{rank}_{arm}": (rank, dreams, f"Rank-{rank} {label}")
        for rank in RANKS for arm, dreams, label in (("free", True, "dreams"), ("nodream", False, "text only"))}
METHODS = (DENSE, *(method for _, _, method in ARMS.values()))
ENDS = dict(zip(SUBJECTS, (6, 12, 20, 26, 27), strict=True))
MATCH = ("model", "revision", "tokenizer", "protocol", "world_size", "precision", "image_id", "device")
SHORT = ("Full weights\ndreams", "Rank 8\ndreams", "Rank 8\ntext only", "Rank 16\ndreams", "Rank 16\ntext only")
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
    """Verify the five learners and compute endpoint, acquisition, retention and resource evidence."""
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
        if read(study / "complete.json") != {"official_seed": 0, "official_nights": 38, "rates": rates}:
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
    comparisons = {label: {"dream_benefit_rank8": v[METHODS[2]] - v[METHODS[1]],
                           "dream_benefit_rank16": v[METHODS[4]] - v[METHODS[3]],
                           "rank16_gain_dreams": v[METHODS[1]] - v[METHODS[3]],
                           "rank16_gain_text_only": v[METHODS[2]] - v[METHODS[4]],
                           "rank16_dream_gap_to_full": v[METHODS[3]] - v[DENSE]} for label, v in scores.items()}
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


def figures(output: Path, rows: tuple, calendar: list, endpoints: list) -> tuple[Path, Path]:
    """Show all endpoints together and give dreaming and text-only curves a shared scale for each subject."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    colors = ("#374e69", "#ad5424", "#ad5424", "#087469", "#087469")
    markers = ("D", "o", "s", "o", "s")
    faces = (colors[0], colors[1], "white", colors[3], "white")
    styles = (":", "--", "--", "-", "-")
    background = "#e2edda"
    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#a8b5ba", "axes.labelcolor": "#2c414c",
                         "text.color": "#203844", "xtick.color": "#344852", "ytick.color": "#344852"})
    fig, ax = plt.subplots(figsize=(8, 3.65))
    fig.subplots_adjust(left=.218, right=.98, top=.79, bottom=.17)
    for y, (_, *values) in enumerate(endpoints):
        ax.plot((min(values), max(values)), (y, y), color="#c9d0d3", lw=1)
        for x, color, face, marker, offset in zip(values, colors, faces, markers, (-.23, -.11, 0, .11, .23), strict=True):
            ax.plot(x, y + offset, lw=0, marker=marker, ms=6.5, color=color, mfc=face, mew=1.5)
    ax.set_yticks(range(len(endpoints)), [e[0] for e in endpoints])
    ax.tick_params(axis="y", length=0)
    ax.get_yticklabels()[-1].set_weight("bold")
    ax.set_ylim(len(endpoints) - .48, -.5)
    ax.axhline(4.52, color="#bdc9cb", lw=.8)
    ax.grid(axis="x", color="#dce3e3", lw=.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Day-38 held-out loss (nats per token, lower is better)")
    legend = [Line2D([], [], marker=marker, color=color, mfc=face, mew=1.5, lw=0, label=label)
              for marker, color, face, label in zip(markers, colors, faces, METHODS, strict=True)]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.55, .99), frameon=False, ncol=3,
               fontsize=10, handletextpad=.25, columnspacing=1.0)
    endpoint = output / "endpoint.png"
    fig.savefig(endpoint, dpi=190)
    plt.close(fig)

    phases = subject_phases(calendar)
    fig, grid = plt.subplots(5, 2, figsize=(8, 7.9), sharex=True, sharey="row")
    fig.subplots_adjust(left=.11, right=.98, bottom=.080, top=.883, wspace=.10, hspace=.52)
    for (subject, label), axes in zip(SUBJECTS.items(), grid, strict=True):
        for ax, indices in zip(axes, ((0, 1, 3), (2, 4)), strict=True):
            for start, end in phases[subject]:
                ax.axvspan(start - .5, end + .5, color=background, linewidth=0)
            for i in indices:
                series = [row["eval"][subject]["ce"] for row in rows[i]]
                ax.plot(range(39), series, color=colors[i], ls=styles[i], lw=1.9)
            ax.grid(axis="y", lw=.55, color="#c7d2d3")
            ax.set_xlim(-.4, 38.5)
            ax.tick_params(axis="both", length=2.5, labelsize=9.5)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
        axes[0].set_title(label, loc="left", pad=2, fontsize=10.5, weight="bold")
    for ax in grid[-1]:
        ax.set_xticks((0, 6, 12, 18, 24, 30, 38))
    fig.text(.316, .929, "With dreaming", ha="center", weight="bold", fontsize=12)
    fig.text(.773, .929, "Text only", ha="center", weight="bold", fontsize=12)
    handles = [Line2D([], [], color=colors[i], ls=styles[i], label=label, lw=2)
               for i, label in ((0, "Full weights"), (1, "Rank 8"), (3, "Rank 16"))]
    fig.legend(handles=[*handles, Patch(color=background, label="New text in subject")], ncol=4,
               loc="upper center", bbox_to_anchor=(.52, .998), frameon=False, fontsize=10, columnspacing=1.15)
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
    rows, endpoints, data = summarize(root, reference, clock)
    output.mkdir(exist_ok=True, parents=True)
    (output / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    with (output / "daily-losses.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("day", "subject", "new_passages", *METHODS))
        writer.writerows((day, label, data["calendar"][day-1]["sources"].get(subject, 0) if day else 0,
                          *(r[day]["eval"][subject]["ce"] for r in rows))
                         for day in range(39) for subject, label in SUBJECTS.items())
    endpoint, curves = figures(output, rows, data["calendar"], endpoints)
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

    dense, dream8, text8, dream16, text16 = endpoints[-1][1:]
    differences = data["comparisons"]["Five-subject mean"]
    benefit = differences["dream_benefit_rank16"]
    change = differences["rank16_gain_dreams"]
    text_change = differences["rank16_gain_text_only"]
    gap = dream16 - dense
    fraction = abs(change / (dream8 - dense))
    direction = "closed" if change >= 0 else "widened"
    wins = sum(s["dream_benefit_rank16"] > 0 for k, s in data["comparisons"].items() if k != "Five-subject mean")
    subject_wins = "all five subjects" if wins == 5 else f"{wins} of five subjects"
    costs = [data["resources"][name] for name in METHODS]
    first = [mean(s["first_phase_end"] for s in data["subjects"][m].values()) for m in METHODS]
    story = [p(title, head),
             p("A language model can practise old predictions using text it writes for itself before each new lesson. "
               "In the original 38-day experiment, this helped GPT-2 remember earlier subjects even when it could change "
               "only a small adapter. We doubled the adapter from rank 8 to rank 16, giving it 6.29 million trainable "
               "weights. Could that extra capacity close the gap to a model that could change all 355 million?"),
             p(f"On unseen passages after day 38, <b>rank-16 dreaming scored {dream16:.4f} and rank-16 text only "
               f"scored {text16:.4f}</b>. Lower loss means better predictions. The dreamer finished ahead on {subject_wins}, "
               f"and its average loss was <b>{abs(benefit):.4f} nats {lower_or_higher(benefit)}</b> than text only. "
               f"At rank 8, dreaming lowered loss on all five, from {text8:.4f} to {dream8:.4f} on average "
               f"(a {text8-dream8:.4f}-nat gain). Dreamers received "
               "10,412 extra practice updates over the 38 days."),
             p(f"Doubling the rank brought the dreamer's loss {abs(change):.4f} nats {lower_or_higher(change)} and the "
               f"text-only learner's loss {abs(text_change):.4f} {lower_or_higher(text_change)}. The full-weight "
               f"dreamer still provides the reference at <b>{dense:.4f}</b>. Rank-16 dreaming finished {abs(gap):.4f} "
               f"nats {'above' if gap >= 0 else 'below'} it. Doubling the rank {direction} the rank-8 gap by "
               f"<b>{fraction:.1%}</b>. These are separately tuned learners on one official sequence, with the same "
               "real passages presented in exactly the same order."),
             Image(str(endpoint), width=490, height=490 * 3.65 / 8),
             table([["Day-38 loss", *SHORT], *[[s, *(f"{v:.4f}" for v in values)] for s, *values in endpoints]],
                   [125, 77, 71, 71, 77, 77], summary=True),
             Spacer(1, 8), p("Each subject contributes one fifth of the mean. Every daily score uses the same 128 unseen "
                              "passages per subject. Loss is next-token surprise in nats.", note),
             PageBreak(), p("Learning through the subject switches", head),
             p("Day 0 is pretrained GPT-2. Green bands mark days when a learner received real passages in that subject. "
               "Read across a row to compare dreaming with text alone on the same vertical scale. A falling line means "
               "learning, and a rise after a subject disappears means the learner lost some of its earlier gain."),
             Image(str(curves), width=487, height=487 * 7.9 / 8),
             Spacer(1, 6), p("Dutch offers 18 uninterrupted days without a new Dutch passage after day 20. French offers "
                             "11 days after its single lesson. Python, German and biomedical text all return later in the sequence.", note),
             PageBreak(), p("What did each learner acquire and keep?", head)]
    dutch = [data["subjects"][m]["dutch"] for m in METHODS]
    story += [p(f"On the last day of each subject's first teaching period, loss averaged <b>{first[3]:.4f}</b> "
                f"with rank-16 dreams and <b>{first[4]:.4f}</b> with text only. At rank 8 the same averages were "
                f"{first[1]:.4f} and {first[2]:.4f}. Full-weight dreaming reached {first[0]:.4f}."),
              table([["Loss at end of first lessons", *SHORT],
                     *[[f"{label} (day {ENDS[s]})", *(f"{data['subjects'][m][s]['first_phase_end']:.3f}" for m in METHODS)]
                       for s, label in SUBJECTS.items()], ["Five-subject mean", *(f"{x:.3f}" for x in first)]],
                    [145, 74, 66, 66, 74, 74], summary=True),
              Spacer(1, 9), p("The table below subtracts that first-period loss from day-38 loss. Positive numbers "
                              "mean predictions got worse. Where a subject returned, the change also includes relearning.", note),
              table([["Loss change to day 38", *SHORT],
                     *[[label, *(f"{data['subjects'][m][s]['change_since_first']:+.3f}" for m in METHODS)]
                       for s, label in SUBJECTS.items()],
                     ["Five-subject mean", *(f"{e-f:+.3f}" for e, f in zip(endpoints[-1][1:], first, strict=True))]],
                    [145, 74, 66, 66, 74, 74], summary=True),
              Spacer(1, 9), p("Dutch after the last real lesson", sub),
              p(f"Pretrained Dutch loss was {dutch[0]['pretrained']:.3f}. By day 20 the rank-16 dreamer had reduced it "
                f"to {dutch[3]['first_phase_end']:.3f}, and text alone to {dutch[4]['first_phase_end']:.3f}. The table "
                "shows how much of that improvement survived to day 38. A learner can retain a large percentage of a "
                "small initial gain, so the absolute gain matters."),
              table([["Dutch, relative to pretrained", *SHORT],
                     ["Gain on day 20 (nats)", *(f"{d['pretrained']-d['first_phase_end']:.3f}" for d in dutch)],
                     ["Gain left on day 38 (nats)", *(f"{d['gain_kept_at_day38']:.3f}" for d in dutch)],
                     ["Fraction of initial gain left", *(f"{d['gain_kept_at_day38'] / (d['pretrained'] - d['first_phase_end']):.0%}"
                                                         for d in dutch)]],
                    [145, 74, 66, 66, 74, 74])]
    rank_effects = {label: data["comparisons"][label]["rank16_gain_dreams"] for label in SUBJECTS.values()}
    first_subject, second_subject = sorted(rank_effects, key=lambda label: abs(rank_effects[label]), reverse=True)[:2]
    story += [Spacer(1, 8),
              p(f"The largest day-38 gains from doubling the dreamer's rank were in {first_subject} "
                f"({rank_effects[first_subject]:.3f} nats) and {second_subject} ({rank_effects[second_subject]:.3f}). "
                f"Most of the Dutch advantage was already present when teaching stopped. The wider dreamer started "
                f"{dutch[1]['first_phase_end']-dutch[3]['first_phase_end']:.3f} nats ahead, then gave back "
                f"{dutch[3]['change_since_first']:.3f} nats versus {dutch[1]['change_since_first']:.3f} at rank 8. "
                f"Across subjects, its advantage was {first[1]-first[3]:.3f} at first acquisition and {change:.3f} at day 38."),
              p(f"Text alone also learned more Dutch at rank 16 ({dutch[4]['first_phase_end']:.3f} versus "
                f"{dutch[2]['first_phase_end']:.3f} at the last lesson). By day 38 that advantage had disappeared "
                f"({dutch[4]['day38']:.3f} versus {dutch[2]['day38']:.3f}).")]
    cal = data["calendar"]
    blend = lambda day: ", ".join(f"{n} {SUBJECTS[s]}" for s, n in cal[day-1]["sources"].items())
    story += [PageBreak(), p("The same real lessons, with or without dreams", head),
              p("Each day the stream supplied 640 passages of 257 tokens. After 32 were set aside, each learner read "
                "the remaining 608 three times in shuffled batches of 16. All five learners therefore received 23,104 "
                "distinct training passages, made 69,312 real-passage presentations and took 4,332 real-text updates."),
              table([["Days", "New passages admitted per day before the three passes"],
                     ["1-6 / 7-12 / 13-14", "608 Python / 608 German / 608 Python"],
                     ["15 / 16 / 17", " / ".join(blend(day) for day in (15, 16, 17))],
                     ["18-20 / 21-26 / 27", "608 Dutch / 608 biomedical abstracts / 608 French"],
                     ["28 / 29", " / ".join(blend(day) for day in (28, 29))],
                     ["30-35 / 36-38", "608 Python / 608 German"]], [120, 385], align="LEFT"),
              Spacer(1, 6), p("<b>Dreaming.</b> Before seeing the new text, each learner froze its own bedtime teacher "
                "and used it to write 2,048 passages. Each of the night's 114 real-text updates was followed by one "
                "dream update. A final block of 160 dream updates brought the total to 274. Each update used 16 dreams "
                "and 128 next-token predictions per dream. The teacher supplied the targets for every dream update."),
              p("<b>Text only.</b> These learners made the same 114 real-text updates in the same order. All conditions "
                "also generated 64 short diagnostic samples each night. Text-only learners made zero dream updates."),
              p("What the official runs cost", sub)]
    fields = (("Real-text updates (min)", "real_update_minutes"), ("Generation incl. diagnostics (min)", "generation_minutes"),
              ("Dream updates incl. teacher (min)", "dream_update_minutes"), ("Dream pool scoring (min)", "pool_scoring_minutes"),
              ("Whole worker (L40S min)", "gpu_minutes"), ("Peak live GPU tensors (GB)", "peak_allocated_gb"),
              ("Peak PyTorch reservation (GB)", "peak_reserved_gb"), ("Sampled whole GPU (GB)", "whole_process_sampled_peak_gb"))
    story += [table([["One L40S per fit", *SHORT],
                     *[[label, *(f"{cost[key]:.2f}" if key in cost else "-" for cost in costs)] for label, key in fields]],
                    [172, 69, 63, 63, 68, 68]),
              Spacer(1, 7), p(f"Doubling the rank doubled each adapter from 12 to 24 MiB, its two Adam moments from "
                "24 to 48 MiB, and the extra bedtime copy from 12 to 24 MiB in the dreaming arms. Full-weight dreaming "
                "used 1.32 GiB for trainable weights, 2.64 GiB for the moments and 1.32 GiB for its bedtime copy."),
              p("Worker time includes evaluation and checkpoints as well as the timed components. Adapter fits saved "
                "nightly. The older full-weight clock includes container startup and exit and saved every sixth night. "
                "Live tensors and reserved blocks are PyTorch nightly peaks. The last row is once-per-second driver "
                "sampling over the whole worker. That trace was unavailable for full weights.", note),
              PageBreak(), p("Learning rates and what rank can tell us", head),
              p("We tuned each adapter condition independently on the same separate 38-day development stream (seed 1). "
                "It used new passages from the pinned sources and its own held-out sets. The winner had the lowest "
                "mean day-38 loss across the five subjects. When the best of the four initial rates was an endpoint, "
                "we tested one additional rate in that direction. We then restarted from pretrained GPT-2 at the "
                "selected rates and ran once on the archived official sequence (seed 0).")]
    fits = [{row["rate"]: row for row in data["development"][arm]} for arm in ARMS]
    grid = sorted(set().union(*fits))
    chosen = [data["selection"][arm]["rate"] for arm in ARMS]
    if chosen[:2] == chosen[2:]:
        rate_comparison = (f"Both ranks independently selected <b>{decimal_rate(chosen[2])}</b> for dreaming and "
                           f"<b>{decimal_rate(chosen[3])}</b> for text only. The rank comparison therefore holds step size fixed.")
    else:
        rate_comparison = (f"Dreaming and text only selected {decimal_rate(chosen[0])} and {decimal_rate(chosen[1])} at rank 8, "
                           f"and {decimal_rate(chosen[2])} and {decimal_rate(chosen[3])} at rank 16.")
    shared = [sorted(d.keys() & t.keys()) for d, t in ((fits[0], fits[1]), (fits[2], fits[3]))]
    same_rate_wins = [sum(d[r]["day38"] < t[r]["day38"] for r in rates)
                      for (d, t), rates in zip(((fits[0], fits[1]), (fits[2], fits[3])), shared, strict=True)]
    grid_rows = [["Adam learning rate", *SHORT[1:]]]
    for rate in grid:
        cells = []
        for fit, selected in zip(fits, chosen, strict=True):
            if rate not in fit:
                cells.append("-")
            else:
                cells.append(f"{fit[rate]['day38']:.4f}" + (" *" if rate == selected else ""))
        grid_rows.append([decimal_rate(rate), *cells])
    story += [table(grid_rows, [118, 96, 96, 96, 96]),
              Spacer(1, 5), p("Cells give development loss. An asterisk marks the winner within a column. A dash "
                               "means the planned selection rule did not call for that trial. At identical rates, "
                               f"dreaming beat text only in {same_rate_wins[0]} of {len(shared[0])} development comparisons at "
                               f"rank 8 and {same_rate_wins[1]} of {len(shared[1])} at rank 16. Full weights used 0.00003.", note),
              p(f"{rate_comparison} Both text-only winners were the smallest rate tested. "
                f"Calibration took {data['calibration_gpu_minutes_by_rank'][8]/60:.2f} GPU-hours at rank 8 and "
                f"{data['calibration_gpu_minutes_by_rank'][16]/60:.2f} at rank 16, summed across fits. Restart and "
                f"real-order checks took another {data['recovery_check_gpu_minutes_by_rank'][8]:.1f} and "
                f"{data['recovery_check_gpu_minutes_by_rank'][16]:.1f} GPU-minutes, respectively."),
              p("What this says about scaling", sub)]
    story += [p(f"The rank-8 and rank-16 learners updated 0.89% and 1.77% as many weights as full GPT-2. One "
                "persistent adapter served every subject, so trainable storage stayed fixed as the stream grew. "
                "Generating every token still used the full backbone. The measured rank-16 dreamer took "
                f"{costs[3]['gpu_minutes']:.1f} L40S minutes versus {costs[0]['gpu_minutes']:.1f} for full weights. "
                "These measurements describe one model, one official seed and one subject order. A frontier-scale "
                "memory or retention claim would require measurements on a larger model."),
              p("Terms and verification", sub),
              p("<b>Token, passage and loss.</b> A token is one vocabulary item. A passage is a consecutive sequence "
                "of tokens. Loss is the average surprise of the correct next token, measured with natural logarithms "
                "in nats. Acquisition refers to the gain during the first lessons. Forgetting is a loss of that gain "
                "as other subjects are learned.", note),
              p("<b>LoRA and rank.</b> Low-rank adaptation freezes the pretrained backbone and trains two smaller "
                "matrices per projection. Their shared dimension is the rank. Both ranks used all four attention and "
                "feed-forward projections in all 24 blocks, a scale of one (alpha equal to rank) and zero adapter dropout.", note),
              p("<b>Bedtime teacher and update.</b> The teacher shares the backbone with the learner and freezes a copy "
                "of its adapter. Dream practice matches its 32 most likely next-token probabilities and the mass of the "
                "remaining tokens. Adam updates the trainable weights, with the global gradient norm clipped to one. "
                "Model calculations use BF16, a 16-bit format. Weights and optimizer state use 32-bit floats. "
                "GB is decimal, while MiB and GiB use powers of two.", note),
              p("At both ranks, zero adapters reproduced pretrained predictions. Changed teacher adapters affected both "
                "cached generation and target scoring. A student update left the backbone and bedtime teacher fixed. "
                "Restoring the first checkpoint reproduced the next night's samples, losses, adapter and Adam tensors.", note)]
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    report()

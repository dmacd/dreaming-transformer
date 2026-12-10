"""Publish the verified rank-eight learning, retention, and resource comparison."""

from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from report_uniform_replay import SUBJECTS, figures, read, task_endpoints


REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "runs/lora-r8-355m"
REFERENCE = REPO / "runs/phase0-evidence/colab/gpt2-medium/finetune_free"
OUTPUT = REPO / "docs/lora-r8-355m"
METHODS = ("Full-weight dreams", "Rank-8 dreams", "Rank-8 text only")
ARMS = ("lora8_free", "lora8_nodream")
ENDS = dict(zip(SUBJECTS, (6, 12, 20, 26, 27)))


def seconds(folder: Path) -> float:
    attempts = read(folder / "usage.json")
    if attempts[-1]["exit_code"] != 0:
        raise ValueError(f"Unfinished worker at {folder}")
    return sum(a["seconds"] for a in attempts)


def summarize(study: Path, reference: Path, reference_seconds: float):
    """Verify the locked rate choice, paired data and checkpoints before deriving report values."""
    completion = read(study / "complete.json")
    rates = read(study / "rates.json")
    if completion != {"official_seed": 0, "official_nights": 38, "rates": rates}:
        raise ValueError("Campaign completion and locked choices differ")
    official = [study / "official" / arm for arm in ARMS]
    folders = [reference, *official]
    records = tuple(read(folder / "records.json") for folder in folders)
    manifests = [read(folder / "manifest.json") for folder in folders]
    if any([r["night"] for r in run] != list(range(39)) for run in records):
        raise ValueError("Missing official daily measurements")
    for manifest, run in zip(manifests[1:], records[1:]):
        if any(manifest[k] != manifests[0][k] for k in ("data_hashes", "model", "revision", "tokenizer", "protocol",
                                                          "world_size", "precision", "image_id", "device")):
            raise ValueError("Official conditions differ from the dense anchor")
        if run[0]["eval"] != records[0][0]["eval"] or manifest["options"]["seed"] != 0:
            raise ValueError("Day zero or official seed differs")
    if (records[0][1]["dream_hashes"] != records[1][1]["dream_hashes"]
            or len({run[1]["held_hash"] for run in records}) != 1):
        raise ValueError("The initial bedtime teachers produced different samples")

    tuning = {}
    for arm, folder, manifest in zip(ARMS, official, manifests[1:], strict=True):
        if read(study / "development" / arm / "selection.json") != rates[arm]:
            raise ValueError(f"Combined and independent rate locks differ for {arm}")
        scores = {float(rate): value for rate, value in rates[arm]["scores"].items()}
        initial = (0.00003, 0.0001, 0.0004, 0.001)
        winner = min(initial, key=lambda r: (scores[r], r))
        edge = {initial[0]: 0.00001, initial[-1]: 0.003}.get(winner)
        if set(scores) != set(initial) | ({edge} if edge else set()):
            raise ValueError(f"Incomplete learning-rate grid for {arm}")
        if min(scores, key=lambda r: (scores[r], r)) != rates[arm]["rate"] or rates[arm]["rate"] != manifest["options"]["learning_rate"]:
            raise ValueError(f"Incorrect official rate for {arm}")
        fits = []
        for rate, score in sorted(scores.items()):
            dev = study / "development" / arm / f"{rate:g}"
            history = read(dev / "records.json")
            if [r["night"] for r in history] != list(range(39)) or score != mean(history[-1]["eval"][s]["ce"] for s in SUBJECTS):
                raise ValueError(f"Missing or different development score at {dev}")
            fits.append({"rate": rate, "day38": score, "gpu_minutes": seconds(dev) / 60})
        tuning[arm] = fits
        if read(folder / "checkpoints/latest.json")["directory"].split("-")[1] != "0038":
            raise ValueError(f"Missing endpoint checkpoint for {arm}")

    audit = read(study / "input-audit.json")
    hashes = {key: sha256((folder / "records.json").read_bytes()).hexdigest()
              for key, folder in zip(METHODS, folders, strict=True)}
    calendar = []
    for n, order in enumerate(audit["official_orders"], 1):
        traces = [read(p / f"batches/night-{n:04d}.json") for p in official]
        for trace in traces:
            batches = [batch for kind, _, batch in trace["updates"] if kind == "text"]
            for key, value in (("admissions", trace["current_windows"]), ("real_minibatches", batches)):
                if sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest() != order[key]:
                    raise ValueError(f"Day {n} changed the recorded {key}")
        calendar.append({"day": n, "sources": dict(Counter(name for name, _ in traces[0]["current_windows"]))})
    endpoints = task_endpoints(records)
    subject_results, resources = {}, {}
    teacher = read(study / "teacher-audit.json")
    device_trace = study / "official-device-memory.csv"
    sampled = {}
    if device_trace.exists():
        with device_trace.open(newline="") as handle:
            for row in csv.DictReader(handle):
                values = sampled.setdefault(row["arm"], {"samples": 0, "peak_mib": 0})
                values["samples"] += 1
                values["peak_mib"] = max(values["peak_mib"], int(row["device_memory_mib"]))
    times = [reference_seconds, *(seconds(x) for x in official)]
    for label, rows, wall in zip(METHODS, records, times, strict=True):
        per_subject = {}
        for subject, night in ENDS.items():
            initial, first, final = (rows[n]["eval"][subject]["ce"] for n in (0, night, 38))
            per_subject[subject] = {"pretrained": initial, "first_phase_day": night, "first_phase_end": first,
                                    "day38": final, "change_since_first": final - first}
        subject_results[label] = per_subject
        resources[label] = {"gpu_minutes": wall / 60, "peak_allocated_gb": max(r["peak_mem_gb"] for r in rows[1:]),
                            "peak_reserved_gb": max(r["peak_reserved_gb"] for r in rows[1:]),
                            **{key: sum(r["day"][field] for r in rows[1:]) / 60
                               for key, field in (("real_update_minutes", "t_text"), ("dream_update_minutes", "t_dreams"),
                                                  ("generation_minutes", "t_gen"), ("pool_scoring_minutes", "t_targets"))}}
        parameters = teacher["base_parameters"] if label == METHODS[0] else teacher["trainable_parameters"]
        resources[label].update(trainable_parameters=parameters, trainable_weight_bytes=4 * parameters,
                                adam_moments_bytes=8 * parameters,
                                additional_bedtime_weight_bytes=0 if label == METHODS[2] else 4 * parameters)
    evidence = {"model": manifests[0]["model"], "revision": manifests[0]["revision"], "seed": 0,
                "endpoint": {label: dict(zip(METHODS, v, strict=True)) for label, *v in endpoints},
                "subjects": subject_results, "resources": resources, "selection": rates, "development": tuning,
                "calibration_gpu_minutes": sum(x["gpu_minutes"] for fit in tuning.values() for x in fit),
                "recovery_check_gpu_minutes": sum(seconds(study / "checks" / x) / 60 for x in ("continuous", "resumed", "text")),
                "teacher_audit": teacher, "recovery_audit": read(study / "checks/recovery-audit.json"),
                "first_night_sampling": {"dense_training_pool": records[0][1]["dream_hashes"]["0"],
                                         "adapter_training_pool": records[1][1]["dream_hashes"]["0"],
                                         "held_diagnostics": {name: run[1]["held_hash"]
                                                              for name, run in zip(METHODS, records, strict=True)}},
                "data_audit": {k: v for k, v in audit.items() if not k.endswith("_orders")},
                "calendar": calendar, "records_sha256": hashes, "whole_process_device_samples": sampled}
    return records, endpoints, evidence


def report(study: Path = STUDY, reference: Path = REFERENCE, output: Path = OUTPUT) -> None:
    """Render the endpoint, five daily loss trajectories, and a self-contained scientific report."""
    from reportlab import rl_config
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    clock = read(REPO / "docs/experiment1-355m/results.json")["total_seconds_on_one_l40s"]["Nightly dreaming"]
    rows, endpoints, data = summarize(study, reference, clock)
    output.mkdir(exist_ok=True, parents=True)
    (output / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    with (output / "daily-losses.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("day", "subject", "new_passages", *METHODS))
        writer.writerows((day, label, data["calendar"][day-1]["sources"].get(subject, 0) if day else 0,
                          *(r[day]["eval"][subject]["ce"] for r in rows))
                         for day in range(39) for subject, label in SUBJECTS.items())
    endpoint, curves = figures(output, rows, data["calendar"], endpoints, METHODS)
    rl_config.useA85 = False
    doc = SimpleDocTemplate(str(output / "report.pdf"), pagesize=letter, leftMargin=46, rightMargin=46,
                            topMargin=36, bottomMargin=34, title="Can GPT-2 dream with a rank-eight adapter?")
    ink = colors.HexColor("#243745")
    body = ParagraphStyle("body", fontName="Helvetica", fontSize=10.2, leading=14, spaceAfter=7, textColor=ink)
    head = ParagraphStyle("head", parent=body, fontName="Helvetica-Bold", fontSize=21, leading=25, spaceAfter=10)
    small = ParagraphStyle("note", parent=body, fontSize=9.2, leading=12.5)

    def p(text, style=body):
        return Paragraph(text, style)

    def table(values, widths):
        t = Table(values, colWidths=widths, hAlign="LEFT")
        t.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                               ("FONTSIZE", (0, 0), (-1, -1), 9.2), ("TEXTCOLOR", (0, 0), (-1, -1), ink),
                               ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                               ("LINEBELOW", (0, 0), (-1, 0), .65, colors.HexColor("#899ba3")),
                               ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
        return t

    def footer(canvas, doc):
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(ink)
        canvas.drawString(46, 20, "GPT-2 medium   /   38 days of continual learning   /   Official seed 0")
        canvas.drawRightString(565, 20, str(doc.page))

    dense, dream, text = endpoints[-1][1:]
    resources = [data["resources"][m] for m in METHODS]
    selected = [data["selection"][arm]["rate"] for arm in ARMS]
    benefit, gap = text - dream, dream - dense
    time_difference = resources[0]["gpu_minutes"] - resources[1]["gpu_minutes"]
    wins = sum(v[2] < v[3] for v in endpoints[:-1])
    comparison = "all five subjects" if wins == 5 else f"{wins} of the five subjects"
    first = [mean(s["first_phase_end"] for s in data["subjects"][m].values()) for m in METHODS]
    title = "Can GPT-2 dream with a rank-eight adapter?"
    story = [p(title, head),
             p("An earlier experiment found that dreaming helped full-weight GPT-2 remember Dutch after it switched "
               "subjects. Could it do the same while changing less than 1% of the model? We taught GPT-2 Python, "
               "German, Dutch, biomedical text and French. The dreaming learners wrote text before each lesson and "
               "practised their bedtime predictions on it. The text-only learner read the same real passages three times."),
             p(f"After 38 days, the rank-eight model that dreamed scored <b>{dream:.4f}</b> on unseen passages. "
               f"Its text-only counterpart scored <b>{text:.4f}</b> and the original full-weight dreamer scored "
               f"<b>{dense:.4f}</b>. Lower is better. With a learning rate chosen separately for each adapter, "
               f"dreaming {'lowered' if benefit >= 0 else 'raised'} the mean loss by <b>{abs(benefit):.4f} nats</b> "
               f"and finished ahead of text-only learning on {comparison}. Dream practice cost an additional "
               f"{resources[1]['gpu_minutes']-resources[2]['gpu_minutes']:.1f} GPU-minutes over text alone."),
             p(f"The adapter updated 0.89% of GPT-2. Its dreaming loss ended {abs(gap):.4f} nats "
               f"{'above' if gap >= 0 else 'below'} the full-weight reference and used {abs(time_difference):.1f} "
               f"{'fewer' if time_difference >= 0 else 'more'} L40S minutes. Peak live memory during the nights was "
               f"{resources[1]['peak_allocated_gb']:.1f} GB with adapters and {resources[0]['peak_allocated_gb']:.1f} GB "
               f"with full weights. The allocator reserved {resources[1]['peak_reserved_gb']:.1f} and "
               f"{resources[0]['peak_reserved_gb']:.1f} GB respectively. These results cover one official seed and one ordering of the data."),
             Image(str(endpoint), width=490, height=220),
             table([["Day-38 loss", *METHODS], *[[s, *(f"{v:.4f}" for v in values)] for s, *values in endpoints]],
                   [152, 112, 106, 120]),
             Spacer(1, 6), p("Loss is the mean surprise of the next-token prediction on 128 held-out passages per subject. "
                              "Each subject contributes one fifth of the overall score.", small),
             PageBreak(), p("What happened after each subject switch?", head)]
    dutch = list(zip(*(tuple(r[n]["eval"]["dutch"]["ce"] for n in (20, 38)) for r in rows)))
    pretrained_dutch = rows[0][0]["eval"]["dutch"]["ce"]
    retained = [(pretrained_dutch - end) / (pretrained_dutch - start) for start, end in zip(*dutch)]
    remaining_gain = [pretrained_dutch - end for end in dutch[1]]
    story += [p(f"At the end of each subject's first lessons, loss averaged {first[1]:.3f} with rank-eight dreams "
                f"and {first[2]:.3f} with text only. Dutch received no more lessons after day 20. By day 38, "
                f"rank-eight dreams kept {remaining_gain[1]:.3f} nats of improvement over pretrained GPT-2 "
                f"({retained[1]:.0%} of their original gain). Text only kept {remaining_gain[2]:.3f} nats "
                f"({retained[2]:.0%}). Full weights kept {remaining_gain[0]:.3f} nats ({retained[0]:.0%})."),
              Image(str(curves), width=415, height=435),
              p("Green shading marks days with new text in the subject. Each panel uses its own vertical scale. "
                "The table gives first-teaching-period loss and its change to day 38. Positive change means higher loss. "
                "Only Dutch and French had no further lessons.", small),
              table([["First loss / change to day 38", *METHODS],
                     *[[f"{label} (day {ENDS[s]})", *[f"{score['first_phase_end']:.3f} / {score['change_since_first']:+.3f}"
                        for score in (data["subjects"][m][s] for m in METHODS)]] for s, label in SUBJECTS.items()],
                     ["Five-subject mean", *(f"{f:.3f} / {e-f:+.3f}" for e, f in zip((dense,dream,text), first))]],
                    [162, 114, 106, 111]),
              PageBreak(), p("What each learner saw", head),
              p("Each simulated day brought 640 passages of 257 tokens and set aside 32. The remaining 608 "
                "entered training in groups of 16. Every learner read precisely the same three shuffled passes. "
                "By day 38 each had read 23,104 distinct passages and made 69,312 real-passage presentations."),
              table([["Training days", "Source of new text"], ["1–6 / 7–12 / 13–14", "Python / German / Python"],
                     ["15–17", "German and Dutch, with 25%, 50%, then 75% Dutch before holdout"],
                     ["18–20 / 21–26 / 27", "Dutch / biomedical abstracts / French"],
                     ["28–29 / 30–35 / 36–38", "Half Python and half biomedical / Python / German"]], [146, 346]),
              Spacer(1, 8), p("<b>One dreaming night.</b> Freeze the bedtime learner and generate 2,048 passages. "
                              "Read a real batch, then practise a batch of 16 dreams. Repeat the pair 38 times for each "
                              "of three real passes. Finish with 160 additional dream batches. Each dream has 128 "
                              "prediction positions. Real learning and dream practice each use a separate Adam update."),
              p("<b>One text-only night.</b> Read the same 114 real batches in the same order. This learner receives "
                "zero dream updates. The original evaluation protocol still generates a small diagnostic sample."),
              p("<b>How the adapter works.</b> The two low-rank factors for each projection modify the model's "
                "predictions. One set of factors learns every subject. A frozen copy of the factors shares the "
                "pretrained backbone and both writes and labels the night's dreams. The learner matches the bedtime "
                "probabilities for the 32 most likely next tokens and their remaining probability mass."),
              Spacer(1, 5), p("GPU time and memory", head)]
    fields = (("Real-text updates (min)", "real_update_minutes"), ("Writing dreams and diagnostic samples (min)", "generation_minutes"),
              ("Dream updates with teacher scoring (min)", "dream_update_minutes"), ("Pool scoring (min)", "pool_scoring_minutes"),
              ("Whole worker (min)", "gpu_minutes"), ("Peak allocated GPU memory (GB)", "peak_allocated_gb"),
              ("Peak reserved GPU memory (GB)", "peak_reserved_gb"))
    device_samples = data["whole_process_device_samples"]
    device_note = (" Once-per-second device samples across the entire worker reached "
                   f"{device_samples[ARMS[0]]['peak_mib'] * 2**20 / 1e9:.1f} GB with adapter dreams and "
                   f"{device_samples[ARMS[1]]['peak_mib'] * 2**20 / 1e9:.1f} GB with text only."
                   if all(arm in device_samples for arm in ARMS) else "")
    story += [table([["One L40S", *METHODS], *[[label, *(f"{r[field]:.2f}" for r in resources)] for label, field in fields]],
                    [204, 102, 89, 99]),
              Spacer(1, 6), p("Each fit uses one L40S. The two official adapter fits run concurrently on separate cards. "
                              "Their clocks include process setup, evaluation and nightly checkpoints. The archived "
                              "dense clock also includes container startup and exit, with checkpoints every sixth night. The nightly memory peaks "
                              "cover training and evaluation. Allocated memory counts live tensors. Reserved memory "
                              "also counts blocks kept by PyTorch for reuse." + device_note, small),
              PageBreak(), p("Choosing a learning rate before the official run", head),
              p("We first rebuilt the beginning of each pinned source and verified the archived passages. We then "
                "continued at fresh documents to construct a separate 38-day development stream, with its own "
                "128 held-out passages per subject. As soon as a method's development results identified its lowest "
                "day-38 five-subject loss, we locked its rate and restarted it from pretrained GPT-2. Development used seed 1 and the official runs "
                "used seed 0. Both kept the original BF16 model arithmetic, FP32 parameters and Adam state, and global "
                "gradient clipping at 1.0. The adapter scale was one and adapter dropout was zero."),
              p(f"The selected rates were <b>{format(selected[0], '.5f').rstrip('0')}</b> for dreams and "
                f"<b>{format(selected[1], '.5f').rstrip('0')}</b> for text only. "
                + ("The official gap includes this difference in step size. " if selected[0] != selected[1] else
                   "Both official adapters consequently used the same step size. ")
                + "The table gives every completed development endpoint. Text-only training selected the smallest "
                  "rate tested after the planned extension. The original full-weight learner used 0.00003.")]
    tuning = [{r["rate"]: r for r in data["development"][a]} for a in ARMS]
    grid = sorted(set(tuning[0]) | set(tuning[1]))
    shared_gaps = [tuning[1][rate]["day38"] - tuning[0][rate]["day38"] for rate in sorted(tuning[0].keys() & tuning[1].keys())]
    same_rate = (f"At all {len(shared_gaps)} shared rates, dreaming lowered development loss. Its advantage ranged from "
                 f"{min(shared_gaps):.3f} to {max(shared_gaps):.3f} nats at the same rate. "
                 if min(shared_gaps) > 0 else "")
    story += [table([["Adam rate", "Dreams loss", "Text-only loss", "Dreams min", "Text-only min"],
                     *[[f"{rate:.5f}".rstrip("0"), *(f"{t[rate][field]:.{digits}f}" if rate in t else "—"
                        for field, digits in (("day38",4), ("gpu_minutes",1)) for t in tuning)] for rate in grid]],
                    [98, 95, 100, 94, 100]),
              Spacer(1, 9), p(same_rate + f"Summed across the individual fits, calibration cost {data['calibration_gpu_minutes']/60:.2f} L40S GPU-hours. "
                f"The paired full-size restart and text-order runs used {data['recovery_check_gpu_minutes']:.1f} further "
                "GPU-minutes. The zero-effect adapter reproduced pretrained predictions exactly. Reloading the day-one "
                "checkpoint reproduced day-two losses, generated passages, adapter weights and Adam tensors."),
              p("<b>Scaling the method.</b> The full learner's FP32 weights occupy 1.32 GiB and its two Adam moment "
                "arrays occupy 2.64 GiB. Rank eight brings those figures to 12 MiB and 24 MiB. The extra bedtime "
                "weights also fall from 1.32 GiB to 12 MiB. These sizes stay fixed as subjects arrive. A measured 7B "
                "pilot is warranted for the savings in trainable state. The loss gap and the near-full L40S memory "
                "reservation make retention and peak device memory the important questions at the next scale."),
              p("Terms", head),
              p("<b>Token and loss.</b> A token is one vocabulary item. Nats measure next-token surprise using natural "
                "logarithms. <b>Acquisition</b> is held-out loss on the last day of a subject's first teaching period. "
                "<b>Forgetting</b> is a rise in that loss while the model learns later subjects.", small),
              p("<b>Backbone and LoRA.</b> The backbone is pretrained GPT-2. Low-rank adaptation (LoRA) trains two smaller "
                "matrices per projection. Rank eight means their shared inner dimension has size eight. The four "
                "projections in each of 24 blocks cover the combined attention queries, keys and values, the attention "
                "output, and both feed-forward transformations.", small),
              p("<b>Bedtime teacher and dreaming.</b> The teacher freezes the learner at the start of the night. "
                "Dreaming means generating text with that teacher and training the learner to reproduce its next-token "
                "probabilities. <b>Adam</b> uses its saved state to track recent gradients. Gradient clipping limits the "
                "size of the gradient before an update.", small),
              p("<b>Precision and storage.</b> BF16 is a 16-bit number format used in model calculations. FP32 stores "
                "weights and optimizer state in 32 bits per value. Device memory uses decimal GB. A MiB is 1,048,576 "
                "bytes and a GiB is 1,024 MiB.", small)]
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    report()

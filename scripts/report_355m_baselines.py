"""Audit the four 355M training histories and publish their losses, learning curves and GPU times."""

from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
from statistics import mean

from report_uniform_replay import SUBJECTS, figures, read, task_endpoints, verify_replay_updates
from run_355m_uniform_replay import ARRIVAL_HASH

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "runs/experiment1-355m"
DREAM = REPO / "runs/phase0-evidence/colab/gpt2-medium/finetune_free"
ORDER = REPO / "runs/experiment2-355m/tau-776/seed-0/batches"
OUTPUT = REPO / "docs/experiment1-355m"
METHODS = ("Nightly dreaming", "Uniform replay", "Streaming RoD", "Fixed-rank OSFT")


def archive_calendar() -> list:
    """Bind every day's source counts to the verified archive of distinct real passages."""
    digest, ids, calendar = sha256(), set(), []
    for d in range(1, 39):
        windows = read(ORDER / f"night-{d:04d}.json")["current_windows"]
        digest.update(json.dumps(windows, separators=(",", ":")).encode() + b"\n")
        if len(windows) != 608:
            raise ValueError(f"Wrong number of arrivals on day {d}")
        ids.update(map(tuple, windows))
        calendar.append({"day": d, "sources": dict(Counter(domain for domain, _ in windows))})
    if len(ids) != 23_104 or digest.hexdigest() != ARRIVAL_HASH:
        raise ValueError("The admission sequence differs from the archived stream")
    return calendar


def verify_demand(path: Path, records: list) -> dict:
    """Regenerate every historical candidate draw, verify joint rankings and count selected passages."""
    rng, digest = Random(0), sha256()
    cutoff = selections = old_total = 0
    for row in records[1:]:
        day, old, updates = row["night"], 0, 0
        trace = (path / "arrivals" / f"day-{day:02d}.jsonl").read_bytes()
        digest.update(trace)
        lines = trace.splitlines()
        if len(lines) != 38:
            raise ValueError(f"Incomplete RoD admission trace on day {day}")
        for line in lines:
            item = json.loads(line)
            if item["arrival"] != cutoff // 16 or not item["updates"]:
                raise ValueError("An arrival was skipped or processed twice")
            for key in ("fresh_specialist_ce", "fresh_pretrained_ce"):
                if len(item[key]) != 16 or not all(map(math.isfinite, item[key])):
                    raise ValueError("Invalid per-passage reference loss")
            fresh = list(range(cutoff, cutoff + 16))
            for step in item["updates"]:
                earlier = rng.sample(range(cutoff), min(16, cutoff))
                ids, gaps = fresh + earlier, step["loss_gaps"]
                if earlier != step["old_candidates"] or len(ids) != len(gaps) or not all(map(math.isfinite, gaps)):
                    raise ValueError(f"Incorrect candidates or gaps at arrival {item['arrival']}")
                selected = [ids[i] for i in sorted(range(len(ids)), key=gaps.__getitem__, reverse=True)[:16]]
                if selected != step["selected"] or not math.isfinite(step["learner_loss"]):
                    raise ValueError("Selected passages differ from the top 16 loss differences")
                old += sum(i < cutoff for i in selected)
                updates += 1
            cutoff += 16
        if (old, updates, row["specialist_updates"]) != (row["old_selected"], row["learner_updates"], 114):
            raise ValueError(f"RoD day {day} disagrees with the trace")
        old_total += old
        selections += 16 * updates
    return {"admitted": cutoff, "selected_passages": selections, "old_selections": old_total,
            "updates": selections // 16, "specialist_updates": sum(row["specialist_updates"] for row in records[1:]),
            "traces_sha256": digest.hexdigest()}


def verify_osft(path: Path, records: list, expected_trainable: int) -> dict:
    """Check every current-day pass, measured subspace displacement and dense-model merge."""
    digest = sha256()
    updates = 0
    for day in records[1:]:
        number = day["night"]
        trace = (path / "batches" / f"day-{number:02d}.jsonl").read_bytes()
        digest.update(trace)
        batches = [json.loads(line) for line in trace.splitlines()]
        count = len(batches)
        if count != day["learner_updates"] or count < 38 or day["fresh_available"] != 608:
            raise ValueError(f"Incomplete OSFT training on day {number}")
        if any(len(b["rows"]) != 16 or not math.isfinite(b["loss"]) for b in batches):
            raise ValueError(f"Invalid OSFT batch on day {number}")
        indices = [i for batch in batches for i in batch["rows"]]
        if indices[:608] != list(range(608)):
            raise ValueError(f"OSFT changed first-pass admissions on day {number}")
        for offset in range(608, len(indices), 608):
            order = indices[offset:offset + 608]
            if len(set(order)) != len(order) or any(not 0 <= i < 608 for i in order):
                raise ValueError(f"OSFT reread outside the current-day shuffle on day {number}")
        installed = day["implementation"]
        # The first 26 checkpoints recorded the FP32 gate. Recovery also recorded FP64 on an FP32 discrepancy.
        checked = [installed.get(f"checked_{stage}_logit_error", installed[f"max_{stage}_logit_error"])
                   for stage in ("adapter", "conversion")]
        checked.append(day.get("checked_merge_logit_error", day["max_merge_logit_error"]))
        variations = [installed[key] for key in ("max_adapter_tv", "max_conversion_tv") if key in installed]
        if "max_merge_tv" in day:
            variations.append(day["max_merge_tv"])
        if (installed["converted_layers"] != 96 or installed["trainable_parameters"] != expected_trainable
                or set(day["projection_check"]) != {"U", "V"}
                or any(not 0 <= v <= .001 for v in checked) or any(not 0 <= v <= .0001 for v in variations)
                or any(axis["protected_fraction"] > .02 or axis["displacement_norm"] <= 0
                       for axis in day["projection_check"].values())):
            raise ValueError(f"OSFT projection or merge differs on day {number}")
        updates += count
    admitted = sum(r["fresh_available"] for r in records[1:])
    return {"updates": updates, "new_passages": admitted, "passage_exposures": 16 * updates,
            "readings_per_new_passage": 16 * updates / admitted, "traces_sha256": digest.hexdigest(),
            "max_merge_logit_error": max(r["max_merge_logit_error"] for r in records[1:])}


def verify() -> tuple:
    """Reconcile common starting predictions, input fingerprints, compute ledgers and all daily updates."""
    uniform, demand, osft = (STUDY / folder for folder in ("uniform_replay", "demand_replay", "osft"))
    sources = (DREAM, uniform, demand, osft)
    calendar = archive_calendar()
    budget = read(STUDY / "uniform-budget.json")
    rows = tuple(read(p / "records.json") for p in sources)
    manifests = tuple(read(p / "manifest.json") for p in sources)
    for model in manifests[1:]:
        if any(model[k] != manifests[0][k] for k in ("model", "revision", "data_hashes")):
            raise ValueError("Mismatched weights or inputs")
    for key in ("image_id", "packages", "precision", "protocol", "tokenizer", "world_size"):
        if manifests[1][key] != manifests[0][key]:
            raise ValueError(f"The uniform worker differs from the archived setting on {key}")
    if not (manifests[1]["replay"]["arrivals_sha256"] == manifests[2]["arrival_sha256"] ==
            manifests[3]["arrival_sha256"] == budget["arrival_sha256"] == ARRIVAL_HASH):
        raise ValueError("Mismatched arrival order")
    if any([r["night"] for r in rr] != list(range(39)) or rr[0]["eval"] != rows[0][0]["eval"] for rr in rows):
        raise ValueError("Incomplete run or changed starting predictions")
    for rr in rows:
        if any(set(r["eval"]) != set(rr[0]["eval"]) or not all(math.isfinite(v["ce"]) for v in r["eval"].values())
               for r in rr):
            raise ValueError("Missing or nonfinite held-out measurement")
    fresh, replayed = verify_replay_updates(uniform / "batches", ORDER, rows[1], 38, budget["replay_ppm"])
    if (fresh, replayed) != (budget["fresh_updates"], budget["replay_updates"]):
        raise ValueError("Uniform counts differ from the frozen budget")
    rod = verify_demand(demand, rows[2])
    if rod["admitted"] != 23_104 or manifests[2]["target_seconds"] != budget["target_seconds"]:
        raise ValueError("The demand worker differs in stream coverage or time target")
    ledgers = [read(p / "usage.json") for p in (uniform, demand, osft, STUDY / "osft-probe")]
    if any(attempts[-1]["exit_code"] != 0 or any(a["exit_code"] is None for a in attempts) for attempts in ledgers):
        raise ValueError("Missing final worker usage")
    endpoint = task_endpoints(rows)
    timed = [sum(a["seconds"] for a in ledger) for ledger in ledgers]
    probe = read(STUDY / "osft-probe/probe.json")
    if not probe.get("complete") or len(probe["following_lesson"]) != 2:
        raise ValueError("OSFT diagnostic incomplete")
    if (manifests[3]["seed"] != 0 or manifests[3]["target_seconds"] != budget["target_seconds"]
            or manifests[3]["preserved_rank_fraction"] != probe["preserved_rank_fraction"]
            or manifests[3]["learning_rate"] != probe["german_learning_rate"]):
        raise ValueError("OSFT differs from the frozen stream, method settings or budget")
    osft_audit = verify_osft(osft, rows[3], probe["implementation"]["trainable_parameters"])
    input_audit = read(STUDY / "osft-probe/input-audit.json")
    if input_audit != {"input_hashes": 14, "dev_unique": 64, "training_unique": 1824,
                       "development_training_overlap": 0, "development_official_overlap": 0,
                       "training_official_overlap": 0}:
        raise ValueError("Development passages overlap or the source audit differs")
    summary = {"model": manifests[0]["model"], "revision": manifests[0]["revision"], "seed": 0,
               "archive_sha256": ARRIVAL_HASH, "uniform": budget, "demand": rod,
               "total_seconds_on_one_l40s": dict(zip(METHODS, (budget["target_seconds"], *timed[:3]), strict=True)),
               "day38_loss": {s: dict(zip(METHODS, v, strict=True)) for s, *v in endpoint},
               "pretrained_loss": {name: rows[0][0]["eval"][key]["ce"] for key, name in SUBJECTS.items()},
               "daily_training": [{"day": d, "new_passages_by_subject": calendar[d-1]["sources"],
                                   "dreaming_real_updates": rows[0][d]["text_batches"],
                                   "dreaming_generated_updates": rows[0][d]["dream_batches"] + rows[0][d]["rem_batches"],
                                   "uniform_old_updates": rows[1][d]["replay_batches"],
                                   "rod_learner_updates": rows[2][d]["learner_updates"],
                                   "rod_old_passages_selected": rows[2][d]["old_selected"],
                                   "osft_current_day_updates": rows[3][d]["learner_updates"]} for d in range(1, 39)],
               "osft": {**manifests[3], **osft_audit, "worker_attempts": ledgers[2]},
               "osft_development": {**probe, "total_worker_seconds": timed[3], "input_audit": input_audit},
               "records_sha256": {n: sha256((p / "records.json").read_bytes()).hexdigest()
                                  for n, p in zip(METHODS, sources, strict=True)}}
    text_audit = STUDY / "stream-input-audit.json"
    if text_audit.exists():
        summary["passage_overlap_audit"] = read(text_audit)
    return rows, calendar, endpoint, summary


def report() -> None:
    """Write a self-contained scientific report and the two requested plots from the verified measurements."""
    from reportlab import rl_config
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    rl_config.useA85 = False
    rows, calendar, endpoint, summary = verify()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    with (OUTPUT / "daily-losses.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("day", "subject", *METHODS))
        writer.writerows((d, name, *(rr[d]["eval"][s]["ce"] for rr in rows))
                         for d in range(39) for s, name in SUBJECTS.items())
    endpoints, curves = figures(OUTPUT, rows, calendar, endpoint, METHODS)
    title = "What does GPT-2 remember after 38 days?"
    doc = SimpleDocTemplate(str(OUTPUT / "report.pdf"), pagesize=letter, leftMargin=46, rightMargin=46,
                            topMargin=33, bottomMargin=34, title=title)
    ink = colors.HexColor("#263746")
    body = ParagraphStyle("body", fontName="Helvetica", fontSize=10.5, leading=14, spaceAfter=7, textColor=ink)
    heading = ParagraphStyle("heading", parent=body, fontName="Helvetica-Bold", fontSize=19, leading=23, spaceAfter=10)
    small = ParagraphStyle("small", parent=body, fontSize=9.2, leading=12.5)
    def p(text, style=body):
        return Paragraph(text, style)
    def table(data, widths):
        view = Table(data, colWidths=widths, hAlign="LEFT")
        view.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                                  ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("TEXTCOLOR", (0, 0), (-1,-1), ink),
                                  ("FONTSIZE", (0, 0), (-1, -1), 9.2), ("LEADING", (0, 0), (-1,-1), 11.5),
                                  ("BOTTOMPADDING", (0,0),(-1,-1),3), ("TOPPADDING", (0,0),(-1,-1),3),
                                  ("LINEBELOW", (0, 0), (-1, 0), .65, colors.HexColor("#79939b"))]))
        return view
    def footer(canvas, page):
        canvas.setFillColor(ink)
        canvas.setFont("Helvetica", 8)
        canvas.drawString(46, 20, "GPT-2 medium   /   38-day continual learning study   /   Seed 0   /   7 December 2026")
        canvas.drawRightString(566, 20, str(page.page))
    means = endpoint[-1][1:]
    steps = summary["osft"]["updates"]
    readings = summary["osft"]["readings_per_new_passage"]
    dutch_full_passes, dutch_extra_batches = divmod(rows[3][20]["learner_updates"], 38)
    clocks = summary["total_seconds_on_one_l40s"]
    clock_range = min(clocks.values()) / 60, max(clocks.values()) / 60
    dream_wins = sum(scores[0] < scores[3] for _, *scores in endpoint[:-1])
    paired = "all five subjects" if dream_wins == 5 else f"{dream_wins} of five subjects"
    base = mean(summary["pretrained_loss"].values())
    first_end = {"code": 6, "german": 12, "dutch": 20, "pubmed": 26, "french": 27}
    initial = [mean(rr[n]["eval"][subject]["ce"] for subject, n in first_end.items()) for rr in rows]
    dutch = [[rr[d]["eval"]["dutch"]["ce"] for d in (0, 20, 38)] for rr in rows]
    retained = [(base_loss - final) / (base_loss - learned) for base_loss, learned, final in dutch]
    study_subjects = "Python, German, Dutch, biomedical abstracts and French"
    clock_difference = clocks[METHODS[3]] - clocks[METHODS[0]]
    story = [p(title, heading),
             p(f"We taught a 355-million-parameter language model {study_subjects} in a sequence. "
               "Could it retain an earlier subject by restricting which parts of its weights can change? "
               "Orthogonal Subspace Fine-Tuning (OSFT) protected the strongest weight directions at the start "
               "of each day. We compared it with a model that practised on dreams and two that could reread old text."),
             p(f"On day 38, <b>OSFT scored {means[3]:.3f} and nightly dreaming scored {means[0]:.3f}</b> "
               f"in mean loss across the five subjects. Lower loss means better predictions on unseen text. "
               f"Dreaming finished below OSFT on {paired}. Streaming Replay on Demand (RoD) "
               f"scored {means[2]:.3f} and uniform replay scored {means[1]:.3f}. Before seeing any lessons, "
               f"all four models scored {base:.3f}."),
             p(f"The 38 days are lessons simulated in one run. All four methods began with the same GPT-2 "
               "medium weights and received the same 23,104 new passages in the same days. They occupied one "
               f"L40S GPU for {clock_range[0]:.2f} to {clock_range[1]:.2f} minutes each. We used "
               "one seed and one subject order. The 7B experiment also favoured dreaming over uniform replay. "
               "It used a different Dutch corpus and tokenizer."),
             Image(str(endpoints), width=470, height=211),
             table([["Held-out subject", *METHODS],
                    *[[label, *(f"{v:.4f}" for v in values)] for label, *values in endpoint]],
                   [122, 95, 85, 87, 94]),
             Spacer(1, 8),
             p("<b>Reading the results.</b> Each subject contributes equally to the five-subject mean. "
               "Loss averages the surprise of next-token predictions on 128 unseen passages per subject, "
               "measured in nats per token. A passage contains 257 tokens. An arrival releases 16 fresh "
               "passages, and 38 arrivals make up one day.", small),
             PageBreak(), p("Learning a subject and keeping it", heading),
             p(f"Dutch supplies the longest clean interval after a final lesson. Dreaming and OSFT ended Dutch "
               f"day 20 at {dutch[0][1]:.3f} and {dutch[3][1]:.3f}. After 18 days without new Dutch, "
               f"their losses were {dutch[0][2]:.3f} and {dutch[3][2]:.3f}. The pretrained model scored "
               f"{dutch[0][0]:.3f}. Dreaming kept {retained[0]:.0%} of its day-20 improvement over pretrained "
               f"and OSFT kept {retained[3]:.0%}. Shading marks days with new text from each subject."),
             Image(str(curves), width=455, height=477),
             p(f"Just after each subject's first teaching period, OSFT averaged {initial[3]:.3f} and dreaming "
               f"averaged {initial[0]:.3f}. The change through day 38 includes relearning when subjects returned. "
               "A smaller loss increase can reflect weaker initial learning.", small),
             table([["Training method", "After first lessons", "Day 38", "Change"],
                    *[[method, f"{learned:.3f}", f"{end:.3f}", f"{end-learned:+.3f}"]
                      for method, learned, end in zip(METHODS, initial, means, strict=True)]],
                   [147, 112, 87, 87]),
             PageBreak(), p("How the models used the hour", heading)]
    budget, rod, osft = summary["uniform"], summary["demand"], summary["osft_development"]
    final_old = 16 * ((1443 * budget["replay_ppm"] + 500_000) // 1_000_000)
    dutch_extra = f" and {16*dutch_extra_batches} passages from a final shuffle" if dutch_extra_batches else ""
    french_check = rows[3][27]["implementation"]
    recovery_note = ""
    if len(summary["osft"]["worker_attempts"]) > 1 and "checked_adapter_logit_error" in french_check:
        recovery_note = (f" Both attempts count. A diagnostic interrupted the run before training on French. "
                         f"The day-26 checkpoint reproduced all eight losses. On the same French prefix the "
                         f"FP32 logit difference of {french_check['max_adapter_logit_error']:.5f} fell below "
                         f"0.000001 in FP64, and the largest shift in next-token probability mass was "
                         f"{100*french_check['max_adapter_tv']:.5f}%.")
    story += [p(f"<b>Fixed-rank OSFT.</b> Before each day's training, a singular value decomposition ranked "
                "the weight directions in all 96 attention and feed-forward projection matrices. The model "
                "kept the leading half fixed and trained the remaining directions with projected gradient descent "
                "at a step size of 0.01. It folded the updates into a standard GPT-2 at the end of the day. The "
                "next day therefore began with the weights learned so far. The paper also describes an adaptive "
                "variant that chooses the protected fraction independently for each layer."),
              p(f"OSFT saw each new batch in its original order, then shuffled the current day's 608 passages for "
                f"further readings. It completed {steps:,} updates of 16 passages, an average of {readings:.2f} "
                f"readings per new passage. On Dutch day 20 this amounted to {dutch_full_passes} complete readings "
                f"of the day's 608 Dutch passages{dutch_extra}. All gradient updates used current-day text. The rule used day boundaries "
                f"and never consulted subject identities or test losses. Subspace setup, evaluation, merges "
                f"and daily checkpoints counted toward the budget. Its end-to-end time differed from dreaming's "
                f"by {abs(clock_difference):.2f} seconds.{recovery_note}"),
              p("<b>Nightly dreaming.</b> The model read each day's 608 passages three times in shuffled order. "
                "It also trained on its earlier predictions on text it generated. The measurements come from "
                "the archived GPT-2 run, including the daily evaluations."),
              p(f"<b>Uniform replay.</b> Before a batch of 16 new passages arrived, the model reread a random "
                f"{budget['replay_ppm']/10000:.4f}% of its available history, rounded to whole batches. It "
                f"then trained once on the new batch. Altogether it made {budget['replay_updates']:,} historical "
                f"updates. The final 16 new passages were preceded by {final_old:,} old passage exposures. "
                f"A separate {budget['calibration_seconds']/60:.2f}-minute timing run set the fraction in advance."),
              p(f"<b>Streaming Replay on Demand.</b> The latest 16 passages competed with 16 sampled from the "
                "past. The 16 with the largest excess loss relative to their reference received a training update. "
                "For new text the reference model had just read the new batch three times. For old text the reference "
                f"was pretrained GPT-2. Older passages won {rod['old_selections']} of "
                f"{rod['selected_passages']:,} slots. Most learner updates therefore repeated the current batch. "
                "The published method trains the new-text specialist on its full adaptation corpus."),
              p("What ordinary training tells us", heading),
              p(f"The historical 355M comparison included ordinary fine-tuning on three shuffled passes of each "
                f"day's text. Its two-seed mean rose from 2.949 after the first lessons to about 3.156 on day 38, "
                f"close to OSFT's {means[3]:.3f}. Its schedule, number of updates and seed count differ from "
                "OSFT's. Isolating the effect of the OSFT constraint would "
                "require giving ordinary training the same updates. The historical values come from "
                "<i>Dreaming Transformers at 7-8B</i>, Appendix A, Table 6."),
              PageBreak(), p("What the preliminary OSFT switch measured", heading),
              p("Before running the whole sequence, we tested whether extra training on a new lesson helped it "
                "survive a later lesson. A fresh GPT-2 read one Dutch lesson three times using ordinary fine-tuning, "
                "then learned two German lessons with fixed-rank OSFT. We used original days 20, 36 and 37 in "
                "isolation and separate 32-passage development sets for Dutch and German."),
              p(f"A dreaming day averaged {osft['day_budget_seconds']:.2f} GPU seconds. Installing the constraint "
                f"took {osft['decomposition_and_install_seconds']:.2f} seconds. With time reserved for ordinary "
                f"evaluation and overhead, {osft['affordable_whole_passes']} full passes fit on the first German day. "
                "The final two columns below follow one additional German lesson identical in both branches.")]
    follow = osft["following_lesson"]
    compare = sorted({1, 3, osft["affordable_whole_passes"]} - {0})
    measured = {r["count"]: r["heldout"] for r in osft["passes"]}
    entries = [["German passes", "Dutch now", "German now", "Dutch afterward", "German afterward"],
               ["Before switch", *(f"{osft['before_german'][s]:.3f}" for s in ("Dutch","German")), "-", "-"]]
    for n in compare:
        later = follow.get(str(n), {}).get("heldout", {})
        entries.append([str(n), *(f"{measured[n][s]:.3f}" for s in ("Dutch","German")),
                        *(f"{later[s]:.3f}" if later else "-" for s in ("Dutch","German"))])
    low, high = sorted(int(n) for n in follow)
    low_scores, high_scores = (follow[str(n)]["heldout"] for n in (low, high))
    overhead = osft["day_budget_seconds"] - osft["available_training_seconds"]
    switch_seconds = [overhead + osft["passes"][n-1]["cumulative_train_seconds"] for n in (low, high)]
    story += [table(entries, [100,77,83,109,110]), Spacer(1, 7),
              p(f"The {low}- and {high}-pass switch days cost an estimated {switch_seconds[0]:.0f} and "
                f"{switch_seconds[1]:.0f} seconds. After the common follow-up, their two-language means were "
                f"<b>{mean(low_scores.values()):.4f}</b> and <b>{mean(high_scores.values()):.4f}</b>. The extra "
                f"passes changed German loss by {high_scores['German']-low_scores['German']:+.3f} and Dutch loss by "
                f"{high_scores['Dutch']-low_scores['Dutch']:+.3f}. Extra training bought better German at an almost "
                "equal cost in Dutch retention on this switch. The full development test, including both follow-up "
                f"branches, used {osft['total_worker_seconds']/60:.1f} GPU minutes.", small),
              p('Method details appear in <link href="https://proceedings.iclr.cc/paper_files/paper/2026/file/'
                '22620cccae29bbb3f18d226ea0320ff5-Paper-Conference.pdf" color="#315c91"><i>Sculpting '
                'Subspaces</i> (Nayak et al., ICLR 2026)</link> and <link href="https://arxiv.org/html/2609.40089v1" '
                'color="#315c91"><i>Replay on Demand</i> (Appendix A.4)</link>.', small)]
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    report()

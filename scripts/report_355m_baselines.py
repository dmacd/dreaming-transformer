"""Audit the 355M arrival traces and publish the final losses, learning curves and OSFT diagnostic."""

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
METHODS = ("Nightly dreaming", "Uniform replay", "Streaming RoD")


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


def verify() -> tuple:
    """Reconcile common starting predictions, input fingerprints, compute ledgers and all daily updates."""
    uniform, demand = STUDY / "uniform_replay", STUDY / "demand_replay"
    calendar = archive_calendar()
    budget = read(STUDY / "uniform-budget.json")
    rows = tuple(read(p / "records.json") for p in (DREAM, uniform, demand))
    manifests = tuple(read(p / "manifest.json") for p in (DREAM, uniform, demand))
    for model in manifests[1:]:
        if any(model[k] != manifests[0][k] for k in ("model", "revision", "data_hashes")):
            raise ValueError("Mismatched weights or inputs")
    for key in ("image_id", "packages", "precision", "protocol", "tokenizer", "world_size"):
        if manifests[1][key] != manifests[0][key]:
            raise ValueError(f"The uniform worker differs from the archived setting on {key}")
    if not (manifests[1]["replay"]["arrivals_sha256"] == manifests[2]["arrival_sha256"] ==
            budget["arrival_sha256"] == ARRIVAL_HASH):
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
    ledgers = [read(p / "usage.json") for p in (uniform, demand, STUDY / "osft-probe")]
    if any(attempts[-1]["exit_code"] != 0 or any(a["exit_code"] is None for a in attempts) for attempts in ledgers):
        raise ValueError("Missing final worker usage")
    endpoint = task_endpoints(rows)
    timed = [sum(a["seconds"] for a in ledger) for ledger in ledgers]
    probe = read(STUDY / "osft-probe/probe.json")
    if not probe.get("complete") or len(probe["following_lesson"]) != 2:
        raise ValueError("OSFT diagnostic incomplete")
    input_audit = read(STUDY / "osft-probe/input-audit.json")
    if input_audit != {"input_hashes": 14, "dev_unique": 64, "training_unique": 1824,
                       "development_training_overlap": 0, "development_official_overlap": 0,
                       "training_official_overlap": 0}:
        raise ValueError("Development passages overlap or the source audit differs")
    summary = {"model": manifests[0]["model"], "revision": manifests[0]["revision"], "seed": 0,
               "archive_sha256": ARRIVAL_HASH, "uniform": budget, "demand": rod,
               "total_seconds_on_one_l40s": dict(zip(METHODS, (budget["target_seconds"], *timed[:2]), strict=True)),
               "day38_loss": {s: dict(zip(METHODS, v, strict=True)) for s, *v in endpoint},
               "pretrained_loss": {name: rows[0][0]["eval"][key]["ce"] for key, name in SUBJECTS.items()},
               "daily_training": [{"day": d, "new_passages_by_subject": calendar[d-1]["sources"],
                                   "dreaming_real_updates": rows[0][d]["text_batches"],
                                   "dreaming_generated_updates": rows[0][d]["dream_batches"] + rows[0][d]["rem_batches"],
                                   "uniform_old_updates": rows[1][d]["replay_batches"],
                                   "rod_learner_updates": rows[2][d]["learner_updates"],
                                   "rod_old_passages_selected": rows[2][d]["old_selected"]} for d in range(1, 39)],
               "osft_development": {**probe, "total_worker_seconds": timed[2], "input_audit": input_audit},
               "records_sha256": {n: sha256((p / "records.json").read_bytes()).hexdigest()
                                  for n, p in zip(METHODS, (DREAM, uniform, demand), strict=True)}}
    text_audit = STUDY / "stream-input-audit.json"
    if text_audit.exists():
        summary["passage_overlap_audit"] = read(text_audit)
    return rows, calendar, endpoint, summary


def report() -> None:
    """Write a self-contained scientific report and the two requested plots from the verified measurements."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    rows, calendar, endpoint, summary = verify()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    with (OUTPUT / "daily-losses.csv").open("w", newline="") as file:
        writer = csv.writer(file)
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
    _, *means = endpoint[-1]
    order = sorted(range(3), key=means.__getitem__)
    winner = METHODS[order[0]]
    wins = sum(scores[order[0]] == min(scores) for _, *scores in endpoint[:-1])
    clocks = summary["total_seconds_on_one_l40s"]
    seven = read(REPO / "docs/experiment1-uniform-replay/results.json")["day38_loss"]["Five-subject mean"]
    large_gap = seven["Uniform replay"] - seven["Nightly dreaming"]
    small_gap = means[1] - means[0]
    direction = "higher" if small_gap > 0 else "lower"
    baseline = summary["pretrained_loss"]
    improved = [sum(values[i] < baseline[subject] for subject, *values in endpoint[:-1]) for i in range(3)]
    demand = summary["demand"]
    counts = ("none", "one", "two", "three", "four", "all five")
    replay_note = (f" RoD selected older passages for just {demand['old_selections']:,} of its "
                   f"{demand['selected_passages']:,} learner training slots. Almost all its updates practised the "
                   "latest text.") if demand["old_selections"] < .01 * demand["selected_passages"] else ""
    story = [p(title, heading),
             p("A language model can learn German today and lose some of its Python tomorrow. In our OLMo 2 7B "
               "study, practising on generated text beat random rereading on all five subjects. We repeated the "
               "comparison in GPT-2 medium, with 355 million parameters, and added streaming Replay on Demand "
               "(RoD), which chooses passages by prediction error."),
             p(f"After 38 days, <b>{winner.lower()}</b> had the lowest loss on {wins} of five subjects. Streaming "
               f"RoD led on German, the last subject taught. Mean loss was <b>{means[0]:.3f}</b> with nightly dreaming, "
               f"<b>{means[1]:.3f}</b> with uniform replay and <b>{means[2]:.3f}</b> with streaming RoD. "
               "Lower loss means better next-token predictions on unseen text. Uniform replay's loss was "
               f"{abs(small_gap):.3f} {direction} than dreaming's at 355M and {large_gap:.3f} higher at 7B."),
             p(f"Pretrained GPT-2 averaged {mean(baseline.values()):.3f}. Dreaming improved on {counts[improved[0]]} "
               f"subjects, uniform replay on {counts[improved[1]]}, and RoD on {counts[improved[2]]}.{replay_note}"),
             p(f"All three started with the same weights and received the same 23,104 passages. The replay methods "
               "followed the archived batch order. Dreaming shuffled its readings within each day. One L40S GPU "
               f"ran the three methods for {clocks[METHODS[0]]/60:.2f}, {clocks[METHODS[1]]/60:.2f} and "
               f"{clocks[METHODS[2]]/60:.2f} minutes, including training, scoring and checkpoints. Each method used "
               "one seed. The 7B study used the same subject calendar with a different tokenizer and Dutch corpus."),
             Image(str(endpoints), width=450, height=202),
             table([["Held-out subject", *METHODS],
                    *[[label, *(f"{v:.4f}" for v in values)] for label, *values in endpoint]],
                   [139, 110, 105, 112]),
             Spacer(1, 7),
             p("<b>Glossary for the figures.</b> A <b>passage</b> contains 257 tokens. An <b>arrival</b> releases "
               "16 fresh passages. A <b>day</b> comprises 38 arrivals. <b>Held-out loss</b> averages the "
               "surprise of 256 next-token predictions on each of 128 unseen passages per subject, in natural "
               "logarithmic units (nats). Each subject contributes equally to the <b>five-subject mean</b>.", small),
             PageBreak(), p("What happened when new text stopped", heading)]
    dutch = [[rr[d]["eval"]["dutch"]["ce"] for d in (20,38)] for rr in rows]
    french = [[rr[d]["eval"]["french"]["ce"] for d in (27,28)] for rr in rows]
    story += [p(f"Dreaming and streaming RoD finished the last Dutch lesson on day 20 at the same loss to three "
                f"decimal places, {dutch[0][0]:.3f}. "
                f"Eighteen days later, their losses were {dutch[0][1]:.3f} and {dutch[2][1]:.3f}. Uniform replay "
                f"went from {dutch[1][0]:.3f} to {dutch[1][1]:.3f} over the same gap. Shading marks new text "
                "from each subject. The curves align by data received. GPU time is matched at day 38, and earlier "
                "days can use different amounts of compute. Each panel has its own vertical scale."),
              Image(str(curves), width=470, height=493), Spacer(1, 5),
              p(f"Streaming RoD had the best French loss ({french[2][0]:.3f}) just after the sole French lesson, "
                f"on day 27. After one day of Python and biomedical text, French loss had risen by "
                f"{french[0][1]-french[0][0]:.3f} nats per token with dreaming, {french[1][1]-french[1][0]:.3f} "
                f"with uniform replay and {french[2][1]-french[2][0]:.3f} with streaming RoD.", small),
              PageBreak(), p("How the models used the hour", heading)]
    budget, rod, osft = summary["uniform"], summary["demand"], summary["osft_development"]
    final_old = 16 * ((1443 * budget["replay_ppm"] + 500_000) // 1_000_000)
    story += [p("<b>Nightly dreaming.</b> The model read each day's 608 passages three times and practised reproducing "
                "its own earlier predictions on text it had generated. The comparison uses the original "
                "small-model run, including its daily evaluations."),
              p(f"<b>Uniform replay.</b> The model trained once on each fresh batch of 16. Before that batch arrived, "
                f"it reread a random {budget['replay_ppm']/10000:.4f}% of the earlier passages, rounded to whole "
                f"batches. Its first batch contained only new text. Before the final 16 arrived it reread {final_old} "
                f"old passages. Altogether it made {budget['replay_updates']:,} replay updates. "
                f"A separate {budget['calibration_seconds']/60:.1f}-minute timing run set the fraction beforehand."),
              p(f"<b>Streaming Replay on Demand.</b> At each step the newest 16 passages competed against 16 drawn "
                "uniformly from the past. The model trained on the 16 for which it was furthest behind a reference, "
                "drawing a new set of old candidates at each step before the next arrival. A fresh passage could "
                "be skipped entirely. "
                "For old text the reference was the pretrained GPT-2. For new text a separate GPT-2 trained "
                "continuously on arriving text and supplied its loss after three readings of the latest batch. "
                "An old passage can become harder after a switch and still score below zero if the "
                "learner continues to predict it better than the pretrained model. The published method fits its "
                "specialist on the whole adaptation corpus. Here "
                f"{rod['old_selections']:,} of {rod['selected_passages']:,} selected passage slots "
                f"({rod['old_selections']/rod['selected_passages']:.3%}) went to earlier arrivals. "
                "RoD spread its time across arrivals. Its comparison with uniform replay therefore includes both "
                "the choice of passages and when GPU time was spent."),
              p("Can OSFT make use of extra training?", heading),
              p("Orthogonal Subspace Fine-Tuning (OSFT) protects some directions in a model's weights as it learns "
                "new text. We tried the fixed-rank version that protects half of the singular directions in the "
                "attention and feed-forward projections and uses projected gradient descent with a 0.01 step size. "
                "The original algorithm can also choose ranks from data. "
                "A fresh copy of pretrained GPT-2 read one Dutch lesson "
                "three times, then learned from two German lessons. These were original days 20, 36 and 37. "
                "Only those three lessons entered the probe. Its scores used 32 held-out passages per language."),
              p(f"The average dreaming day allowed <b>{osft['day_budget_seconds']:.1f} seconds</b>. Installing the "
                f"constraint took {osft['decomposition_and_install_seconds']:.1f} seconds. After reserving the cost "
                f"of a normal evaluation and common overhead, <b>{osft['affordable_whole_passes']} complete German "
                "passes</b> fit on the day of the switch. The final column pair shows retention and learning after "
                "the same additional German lesson. Those follow-up branches shared the same protected directions.")]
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

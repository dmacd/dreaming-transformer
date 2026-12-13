"""Publish the 355M control, capability and factual-probe report from the archived measurements."""

from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean
import sys

from figures import ARMS, LONG_METHODS, TASKS, csv_rows, main as figures
from paired_facts import paired_effects

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from report_seven_comparison import Paper


CONTROL = ("finetune_free", "replay_stored", "day_whole_morning_evening_once", "once_nodream")
CORE = (
    "finetune_free",
    "finetune_nodream",
    "day_whole_morning_evening_dawn",
    "day_whole_morning_evening_once",
    "day_whole_ema_2day",
)
REPLAY_NOTE = "* Stored replay retains earlier real text and violates the paper’s no-stored-data constraint."


def fmt(value, n=3):
    return f"{float(value):.{n}f}"


def signed(value, n=3):
    return f"{float(value):+.{n}f}".replace("-", "−")


def ci(x):
    return f"{signed(x['mean'])} [{signed(x['low'])}, {signed(x['high'])}]"


def long_run_pages(p, out):
    """Report both seeds, both exposure groups, all requested ages, source losses and costs."""
    result = json.loads((out / "dated-summary.json").read_text())
    by = {(r["arm"], r["seed"], r["phase"], r["split"]): r["metrics"] for r in result["curves"]}
    audit = json.loads((out / "inputs/dated-probe-audit.json").read_text())
    stream = json.loads((out / "inputs/dated-stream.json").read_text())
    p.start("Experiment 5", "What each learner read and when it was tested")
    p.img(out / "dated-timeline.png", 278)
    p.cap(
        "The top panel shows the source of every date’s training windows. Each row in the lower panel is a 40-question set. The base scores all rows. The orange diagonal marks the pre- and post-lesson measurements, and the green region contains the subsequent nightly scores. Vertical lines mark the six capability checkpoints."
    )
    rows = []
    for date in ("2024-01-01", "2024-04-01", "2024-06-28"):
        volume = stream["volume"][date]
        rows.append([date, *[volume[source][split] for split in ("train", "holdout") for source in ("code", "news", "science")]])
    p.table(["UTC date", "Train Rust", "Train VOA", "Train abstracts", "Held Rust", "Held VOA", "Held abstracts"],
            rows, [83, 66, 67, 88, 65, 65, 86], size=9.1, pad=3)
    p.p(
        "Within a date, source and document-family split, consecutive GPT-2 tokens form 257-token windows. A training window supplies 256 next-token targets. The learner receives 608 training windows. Another 32 windows measure same-date loss, and 32 windows per source and month form fixed evaluation banks."
    )
    p.p(
        "Training and held-out probes share the same source counts within a date. On January 1 the daily holdout contained only Rust. Both groups’ 20 factual questions therefore came from Rust, while the learner also read news and science."
    )
    p.p(
        "The rolling teacher revisits each day’s passages on the next two days. Its age-1 result includes a scheduled rereading. Stored replay can present an old passage again at any age. Retention thus measures the memory available under each training schedule.",
        size=10.5, gap=5,
    )
    p.end("dated-timeline.png · dated-stream.json · dated-probe-audit.json · indexed source windows")

    p.start("Experiment 5", "Factual memory through 180 days")
    p.img(out / "dated-retention.png", 260)
    p.cap(
        "Each point is the average change from the same questions’ pre-lesson scores. Solid and dashed lines show seeds 0 and 1. The last point represents only the oldest lesson. " + REPLAY_NOTE
    )
    p.p(
        f"The ten learners read the same 109,440 real training windows from January 1 through June 28. The independent auditor located all {audit['verified_answers']:,} keyed answers in their selected windows. Each learner scored 3,600 trained and 3,600 held-out questions before their dates and on every subsequent night."
    )
    p.p(
        "Rust accounts for 91.5% of training windows. Its date identifies a crate release. Individual lines can be older. Across training dates, 20.5% of windows contain a 32-token span seen earlier. The protected splits shared zero such spans. Different documents can still express the same fact."
    )
    review = json.loads((out / "inputs/dated-question-review.json").read_text())
    quality = review["counts"]
    p.p(
        f"A separate reading of {review['checked']} official questions, one per month, source and exposure group, found {quality['supported and identifiable']} with identifiable, supported answers. "
        f"{quality['missing scope']} lacked identifying context, {quality['wording or relation']} had wording or relationship problems and {quality['incomplete visible evidence']} had incomplete window evidence. "
        "For example, one asked for the age range in an unnamed study. All questions enter the estimates. The scores measure preferences among the offered answers and include ambiguity of this kind.",
        size=10.4,
    )
    p.end("dated-by-exposure-day.csv · dated-summary.json · independent window and question reviews")

    p.start("Experiment 5", "Did later lessons still teach new facts?")
    p.img(out / "dated-acquisition.png", 248)
    p.cap(
        "Each date contributes the pre-to-post gain on trained questions minus the gain on held-out questions. Lines average dates within each month and the two seeds. Bands span the two observed seed means. A positive value favors the questions from documents read that day."
    )
    monthly = defaultdict(list)
    with (out / "dated-by-exposure-day.csv").open() as data:
        for r in csv.DictReader(data):
            if r["age"] == "0" and r["date"][:7] in ("2024-01", "2024-06"):
                key = r["arm"], r["date"][:7], r["split"], r["phase"]
                monthly[key].append(float(r["delta_base_logp"] if r["phase"] == "pre" else r["delta_pre_logp"]))
    rows = []
    for arm in LONG_METHODS:
        values = []
        for month in ("2024-01", "2024-06"):
            values.append(signed(mean(monthly[arm, month, "train", "pre"])))
            values.append(signed(mean(monthly[arm, month, "train", "night"]) - mean(monthly[arm, month, "holdout", "night"])))
        rows.append([ARMS[arm], *values])
    p.table(
        ["Schedule", "Jan pre − base", "Jan lesson difference", "Jun pre − base", "Jun lesson difference"],
        rows, [135, 90, 104, 90, 101], size=9.1, pad=3.4,
    )
    p.p(
        "Pre minus base measures earlier experience on a fact before its own document arrives. Lesson difference uses the date-matched held-out group. January and June contain different source material, so the change across months includes the changing stream and its interaction with training."
    )
    p.end("dated-acquisition.png · dated-by-exposure-day.csv · pre-lesson and post-lesson item scores")

    effects_path = out / "dated-paired-factual-effects.csv"
    effects = {
        (r["arm"], r["subtract_arm"], r["phase"], r["change_from"], r["metric"]): r
        for r in csv_rows(effects_path)
    }
    def paired(arm, phase, comparator=""):
        row = effects[arm, comparator, phase, "pre", "gold_logp"]
        return f"{signed(row['mean'], 2)} [{signed(row['low_95'], 2)}, {signed(row['high_95'], 2)}]"

    p.start("Experiment 5", "How much of the gain was specific to trained facts?")
    p.p(
        "Each entry subtracts the mean change on held-out-document questions from the mean change on trained-document questions for the same source mix, date and seed. Change is measured from the pre-lesson prediction. Positive values mean greater improvement on facts from text used for training."
    )
    p.table(
        ["Method", "End of lesson", "At age 90", "Final night"],
        [[ARMS[arm], *[paired(arm, phase) for phase in ("0", "90", "endpoint")]] for arm in LONG_METHODS],
        [127, 131, 131, 131], size=9.5, pad=4,
    )
    p.p(
        "Values are nats of correct-answer log probability averaged over the two seeds. The 95% intervals resample whole exposure dates 20,000 times, keeping the two seeds, exposure groups and methods paired. They describe variation across the observed dates at these checkpoints. The age-90 column uses the first 90 dates. The final-night column uses all 180."
    )
    p.head("Paired differences from ordinary nightly training")
    p.table(
        ["Method", "End of lesson", "At age 90", "Final night"],
        [[ARMS[arm], *[paired(arm, phase, "finetune_nodream") for phase in ("0", "90", "endpoint")]]
         for arm in LONG_METHODS if arm != "finetune_nodream"],
        [127, 131, 131, 131], size=9.5, pad=4,
    )
    lengths = audit["answer_length_and_position_by_source_split"].values()
    total = sum(r["questions"] for r in lengths)
    correct_length = sum(r["gold_tokens"] for r in lengths) / total
    other_length = sum(r["distractor_tokens"] for r in lengths) / (3 * total)
    p.cap(
        f"A positive difference means a method gained more evidence specific to trained documents than ordinary training did. Correct options averaged {correct_length:.2f} GPT-2 tokens and distractors {other_length:.2f}. Every within-question change compares the same four strings. The accompanying data include accuracy, both seeds and changes since the lesson. " + REPLAY_NOTE
    )
    p.p(
        f"Directly pairing stored replay with nightly dreaming gave an endpoint difference of {paired('replay_stored', 'endpoint', 'finetune_free')} nats, in the order replay minus dreams. This secondary interval was added after the first seed finished.",
        size=10.25, gap=4,
    )
    p.end("dated-paired-factual-effects.csv · dated-by-exposure-day.csv")

    p.start("Experiment 5", "What could the final models answer?")
    base_values = {}
    for split in ("train", "holdout"):
        m = by["finetune_free", 0, "endpoint", split]
        base_values[split] = m["gold_logp"] - m["from_base_logp"], m["accuracy"] - m["from_base_acc"]
    p.p(
        f"The shared base model assigned a mean gold log probability of {fmt(base_values['train'][0], 2)} on the 3,600 trained-document questions and {fmt(base_values['holdout'][0], 2)} on the 3,600 held-out questions. Its four-choice accuracies were {100*base_values['train'][1]:.1f}% and {100*base_values['holdout'][1]:.1f}%, respectively."
    )
    tab = []
    for arm in LONG_METHODS:
        for seed in (0, 1):
            pre = by[arm, seed, "pre", "train"]
            trained, held = [by[arm, seed, "endpoint", split] for split in ("train", "holdout")]
            tab.append([
                ARMS[arm], seed, signed(pre["from_base_logp"], 2), signed(trained["from_base_logp"], 2),
                fmt(trained["gold_logp"], 2), f"{100*trained['accuracy']:.1f}%",
                signed(held["from_base_logp"], 2), f"{100*held['accuracy']:.1f}%",
            ])
    p.table(
        ["Schedule", "Seed", "Train pre − base", "Train end − base", "Train end log prob.", "Train end correct", "Held end − base", "Held end correct"],
        tab, [122, 34, 61, 59, 62, 66, 61, 55], size=9.1, pad=3.8,
    )
    p.cap(
        "All likelihood columns are nats. Higher values assign more probability to the correct answer among the four choices. Absolute endpoint accuracy counts how often the correct continuation ranks first. The same bank and answer strings were used in every row. " + REPLAY_NOTE
    )
    def average(arm, phase, metric):
        return mean(by[arm, s, phase, "train"][metric] for s in (0, 1))
    p.p(
        f"Before exposure, stored replay averaged {signed(average('replay_stored', 'pre', 'from_base_logp'), 2)} nats relative to base on training-document questions. Its day-180 difference from base was {signed(average('replay_stored', 'endpoint', 'from_base_logp'), 2)}. For nightly dreaming the corresponding values were {signed(average('finetune_free', 'pre', 'from_base_logp'), 2)} and {signed(average('finetune_free', 'endpoint', 'from_base_logp'), 2)}. Replay gained more from its own starting point and ended with lower absolute correct-answer probabilities."
    )
    p.p(
        f"The rolling teacher had the largest endpoint gain over the shared base on trained questions, averaging {signed(average('day_whole_ema_rolling', 'endpoint', 'from_base_logp'), 2)} nats. It read each lesson over three dates. Its trained-question accuracy averaged {100 * average('day_whole_ema_rolling', 'endpoint', 'accuracy'):.1f}% on the four options."
    )
    p.end("dated-summary.json · frozen base, pre-exposure and night-180 per-item likelihoods")

    for metric, label, factor, digits in (
        ("logp", "Correct-answer log probability", 1, 3),
        ("acc", "Four-choice accuracy", 100, 1),
    ):
        unit = "nats" if metric == "logp" else "percentage points"
        p.start("Experiment 5", f"{label} by exposure and seed")
        p.p(
            f"All entries are changes in {unit}. The first two columns of measurements compare the pre-lesson score with base and the end-of-lesson score with pre. The age and endpoint columns compare with the same questions immediately after learning."
        )
        for side, subtitle in (("train", "Training-document questions"), ("holdout", "Held-out-document questions")):
            p.head(subtitle)
            tab = []
            for arm in LONG_METHODS:
                for seed in (0, 1):
                    def change(phase, ref):
                        return signed(factor * by[arm, seed, phase, side][f"from_{ref}_{metric}"], digits)
                    tab.append([
                        ARMS[arm], seed, change("pre", "base"), change("0", "pre"),
                        *[change(age, "post") for age in ("1", "7", "30", "90", "endpoint")],
                    ])
            p.table(
                ["Method", "Seed", "Pre − base", "Lesson", "Age 1", "Age 7", "Age 30", "Age 90", "Endpoint"],
                tab, [120, 34, 52, 53, 47, 47, 47, 50, 70], size=8.8, pad=2.25,
            )
        p.cap(
            "Each exposure group has 3,600 questions. Ages 1, 7, 30 and 90 include 179, 173, 150 and 90 lesson dates, with 20 questions per date. The endpoint includes all dates and mixes ages 0–179."
        )
        p.end("dated-summary.json · dated-by-exposure-day.csv · native four-option likelihoods")

    p.start("Experiment 5", "Which source supplied the retained gains?")
    source_rows = csv_rows(out / "dated-source-question-outcomes.csv")
    source_values = {(r["arm"], r["seed"], r["source"], r["split"]): r for r in source_rows}
    p.p(
        "Both exposure groups contain 1,501 Rust, 1,297 VOA and 802 Europe PMC questions. Rust supplied 91.5% of training windows and 41.7% of questions. The daily source match determines how many facts from each source enter the measurement."
    )
    for metric, label, scale, digits in (
        ("gold_logp", "Correct-answer log probability in nats", 1, 2),
        ("correct", "Four-choice accuracy in percentage points", 100, 1),
    ):
        p.head(label)
        tab = []
        for arm in LONG_METHODS:
            cols = []
            for source in ("code", "news", "science"):
                for phase in ("post", "endpoint"):
                    effects_by_seed = []
                    for seed in ("0", "1"):
                        def change(group):
                            r = source_values[arm, seed, source, group]
                            return float(r[f"{phase}_{metric}"]) - float(r[f"pre_{metric}"])
                        effects_by_seed.append(change("train") - change("holdout"))
                    cols.append(signed(scale * mean(effects_by_seed), digits))
            tab.append([ARMS[arm], *cols])
        p.table(
            ["Schedule", "Rust lesson", "Rust end", "VOA lesson", "VOA end", "Abstract lesson", "Abstract end"],
            tab, [128, 65, 59, 62, 53, 78, 75], size=9.3, pad=3.7,
        )
    p.cap(
        "Lesson and end are changes from each question’s own pre-lesson score, with the change on that source’s held-out questions subtracted. These source means weight each question equally within its source and average the two seeds. The companion table reports unrounded per-seed values and the number of dates for each source. " + REPLAY_NOTE
    )
    p.end("dated-source-question-outcomes.csv · dated-probe-audit.json")

    p.start("Experiment 5", "Capabilities at 30-night intervals")
    p.img(out / "dated-capabilities.png", 352)
    p.cap(
        "Points show the mean percentage-point change from base at the two training seeds. The paired item intervals and seed-specific values accompany all 60 checkpoints. " + REPLAY_NOTE
    )
    caps = csv_rows(out / "dated-capabilities.csv")
    end = {(r["arm"], int(r["seed"]), r["task"]): r for r in caps if r["night"] == "180" and r["coverage"] == "all"}
    for task in ("hellaswag", "pubmedqa", "humaneval"):
        a, b = [[100 * float(end[arm, seed, task]["delta"]) for seed in (0, 1)] for arm in LONG_METHODS[:2]]
        p.p(
            f"{TASKS[task]} changed by {signed(a[0], 1)} and {signed(a[1], 1)} points at the final nightly dreaming checkpoints. Ordinary training changed it by {signed(b[0], 1)} and {signed(b[1], 1)} points at the same seeds.",
            size=10.5, gap=5,
        )
    reloads = csv_rows(out / "dated-reload-validation.csv")
    largest = max(reloads, key=lambda r: abs(float(r["delta"])))
    p.cap(
        f"The 60 BF16 weight exports were checked against {len(reloads)} training-record losses. The largest difference was {abs(float(largest['delta'])):.4f} nats per token, on {largest['bank']} at night {largest['night']} for {ARMS[largest['arm']]} seed {largest['seed']}."
    )
    p.end("dated-capabilities.csv · dated-reload-validation.csv · isolated HumanEval grades")

    p.start("Experiment 5", "Source losses and compute at day 180")
    measurements = csv_rows(out / "dated-source-month-losses.csv")
    by_bank = {
        (r["arm"], int(r["seed"]), int(r["night"]), r["heldout_bank"]): float(r["nats_per_token"])
        for r in measurements if r["night"] in ("0", "180")
    }
    tab = []
    for arm in LONG_METHODS:
        for seed in (0, 1):
            runs = result["measured_cost"][f"{arm}/s{seed}"]
            tab.append([
                ARMS[arm], seed, *[fmt(by_bank[arm, seed, 180, k]) for k in ("code", "news", "science")],
                signed(by_bank[arm, seed, 180, "web"] - by_bank[arm, seed, 0, "web"]),
                fmt(runs["gpu_hours"], 2), fmt(runs["nightly_scoring_seconds"] / 3600, 2),
            ])
    p.table(
        ["Method", "Seed", "Rust", "VOA", "Europe PMC", "WikiText change", "GPU-h", "Nightly facts (h)"],
        tab, [124, 31, 47, 47, 62, 74, 54, 81], size=9.1, pad=3.7,
    )
    p.p(
        "The three source columns are final held-out loss in nats per token on fixed monthly banks. WikiText measures change in general-English loss from base. Lower is better. The accompanying date-by-date table includes each source and month, the same-date holdouts, WikiText, C4 and Pile."
    )
    p.p(
        "GPU-hours include training, ordinary evaluations, checkpoint publication and factual scoring within the fit. Nightly factual scoring is part of that total. External capability evaluation and question generation appear in the full campaign accounting."
    )
    resources = csv_rows(out / "dated-resources.csv")
    replays = csv_rows(out / "dated-paired-traces.csv")
    weight_bytes = sum(int(row["bytes"]) for row in csv_rows(out / "dated-checkpoint-index.csv"))
    p.p(
        f"The ten fits performed {sum(int(r['optimizer_updates']) for r in resources):,} optimizer updates. "
        f"The replay controls matched {sum(int(r['matching_current_batches']) for r in replays):,} current minibatches to their nightly-dreaming comparators. "
        f"All {sum(int(r['replay_batches_reconstructed']) for r in replays):,} prior-passage draws reproduced independently. "
        f"The workers logged {sum(int(r['recorded_finite_spikes']) for r in resources):,} finite spikes. "
        f"The rolling text buffer peaked at {max(int(r['max_scheduled_reread_windows']) for r in resources):,} passages ({max(int(r['max_scheduled_reread_tensor_bytes']) for r in resources)/2**20:.2f} MiB of tensors). The 60 retained capability weight files occupy {weight_bytes / 2**30:.1f} GiB."
    )
    p.end("dated-resources.csv · dated-paired-traces.csv · dated-source-month-losses.csv · costs.json")


def build(out):
    """Write a paper with per-seed controls, every capability checkpoint, and the factual gate."""
    figures(out)
    if (out / "dated-summary.json").exists():
        paired_effects(out / "dated-by-exposure-day.csv", out / "dated-paired-factual-effects.csv")
    conditions = csv_rows(out / "conditions.csv")
    by = {(r["arm"], int(r["seed"])): r for r in conditions}
    caps = csv_rows(out / "core-capabilities.csv")
    capability = {(r["arm"], int(r["night"]), r["task"], r["coverage"]): r for r in caps}
    pilot = json.loads((out / "pilot-summary.json").read_text())
    gate = json.loads((out / "pilot-gate.json").read_text())
    price = json.loads((out / "projected-cost.json").read_text())
    costs = json.loads((out / "costs.json").read_text())
    phases = {(r["arm"], r["seed"], r["phase"], r["split"]): r["metrics"] for r in pilot["curves"]}
    studydir = out.parent.parent
    historical = json.loads((studydir / "docs/experiment1-355m/results.json").read_text())
    score = gate["scores"]["logp"]
    avg = lambda a, k: mean(float(by[a, s][k]) for s in (0, 1))
    p = Paper(out / "report.pdf")
    p.c.setTitle("Replay, retained capabilities and factual acquisition in GPT-2 medium")
    p.c.setSubject("Experiments 3–5 on the reconstructed 355M continual-learning stream")
    p.start("Experiments 3–5 · GPT-2 medium", "What survives continual training at 355M?")
    p.p(
        "Earlier 355M experiments showed that self-generated dreams can preserve language-model performance across a sequence of subjects. They left two questions open. How much can a learner retain by rereading stored real text on the same update schedule? Does a change in next-token loss carry over to answering questions about individual facts?"
    )
    p.p(
        f"Over 38 nights, the nightly dreamer finished at <b>{fmt(avg('finetune_free', 'end'))}</b> nats per token across five subjects. The matched 4,096-passage replay control finished at <b>{fmt(avg('replay_stored', 'end'))}</b>. Their mean first-phase gains were {fmt(avg('finetune_free', 'acquisition'))} and {fmt(avg('replay_stored', 'acquisition'))} nats. Evening review finished at {fmt(avg('day_whole_morning_evening_once', 'end'))} with dreams and {fmt(avg('once_nodream', 'end'))} without. Values average the two separately reported training seeds. Lower endpoint loss means more accurate predictions."
    )

    def delta(arm, task):
        return 100 * float(capability[arm, 38, task, "all"]["delta"])

    p.p(
        f"On HellaSwag, the final nightly dreamer changed by {signed(delta('finetune_free', 'hellaswag'), 2)} percentage points from base and ordinary nightly training changed by {signed(delta('finetune_nodream', 'hellaswag'), 2)}. The dreamer’s labeled PubMedQA score changed by {signed(delta('finetune_free', 'pubmedqa'), 1)} points. It passed {capability['finetune_free', 38, 'humaneval', 'all']['correct']} of 164 HumanEval problems. Better retention of subject-text predictions thus coexisted with a decline on a common-sense completion test."
    )
    outcome = "met the criterion to proceed" if gate["passed"] else "missed the criterion to proceed"
    p.p(
        f"The December acquisition pilot <b>{outcome}</b>. Across 14 dates, trained-question improvement minus held-out improvement was {ci(score['difference'])} nats in correct-answer log probability. The same source mix was used on both sides of every date. These are closed-book scores on facts present in a window the learner actually read or in a separate held-out window."
    )
    if (out / "dated-summary.json").exists():
        effects = [r for r in csv_rows(out / "dated-paired-factual-effects.csv") if r["metric"] == "gold_logp"]
        final_gain = {r["arm"]: r["mean"] for r in effects if not r["subtract_arm"] and (r["phase"], r["change_from"]) == ("endpoint", "pre")}
        paired = {(r["phase"], r["change_from"]): r for r in effects
                  if (r["arm"], r["subtract_arm"]) == ("finetune_free", "finetune_nodream")}
        endpoint = paired["endpoint", "pre"]
        curves = json.loads((out / "dated-summary.json").read_text())["curves"]
        absolute = {
            a: mean(r["metrics"]["from_base_logp"] for r in curves if (r["arm"], r["phase"], r["split"]) == (a, "endpoint", "train"))
            for a in ("finetune_free", "replay_stored")
        }
        p.p(
            f"At day 180, trained-question improvement over pre-lesson exceeded matched held-out improvement by {fmt(final_gain['finetune_free'])} nats for nightly dreaming, {fmt(final_gain['finetune_nodream'])} for ordinary training and {fmt(final_gain['replay_stored'])} for stored replay. "
            f"Relative to ordinary training, the dreaming effect was {signed(paired['0', 'pre']['mean'], 2)} nats during acquisition and {signed(paired['endpoint', 'post']['mean'], 2)} on subsequent change. The endpoint difference was {signed(endpoint['mean'], 2)} nats [95% date interval {signed(endpoint['low_95'], 2)}, {signed(endpoint['high_95'], 2)}]."
        )
        p.p(
            f"Starting levels mattered. On trained questions, the final stored-replay models averaged {signed(absolute['replay_stored'], 2)} nats relative to the shared pretrained model. Nightly dreaming averaged {signed(absolute['finetune_free'], 2)}. Replay’s larger change during exposure coexisted with worse final predictions.",
            size=10.7, gap=6,
        )
    elif gate["passed"]:
        p.cap("The official January–June study is underway. This edition reports the completed 38-night comparisons and December pilot.")
    p.p(
        "The evidence directory contains native nightly records, real-passage orders, per-item likelihoods and generated responses. The inputs directory records the exact questions, demonstrations, document versions and token windows used."
    )
    p.end("Matched 38-night controls · checkpoint capabilities · factual acquisition and retention")

    p.start("Experiment 3", "What did the controls learn and forget?")
    p.p(
        "Acquisition is the mean improvement from just before a subject first appears to the end of its first teaching phase. Net loss afterward includes both forgetting and later relearning. Dutch has a clean 18-night gap after night 20. WikiText measures drift on general English."
    )
    data = []
    for arm in CONTROL:
        for seed in (0, 1):
            r = by[arm, seed]
            data.append(
                [
                    ARMS[arm],
                    seed,
                    fmt(r["acquisition"]),
                    fmt(r["learned"]),
                    signed(r["lost"]),
                    fmt(r["end"]),
                    signed(r["dutch_lost"]),
                    signed(r["web_rise"]),
                ]
            )
    p.table(
        [
            "Schedule",
            "Seed",
            "Acq. ↑",
            "After first phase ↓",
            "Net loss ↑ = worse",
            "Night 38 ↓",
            "Dutch loss",
            "WikiText rise",
        ],
        data,
        [129, 31, 48, 61, 67, 57, 64, 63],
        size=9.2,
        pad=3.5,
    )
    p.cap(REPLAY_NOTE + " All losses are nats per predicted token. The five subjects have equal weight.")
    p.head("What each independent comparison holds fixed")
    p.p(
        "For stored replay, the control and nightly dreamer saw the same 608 current passages in the same 114 minibatches every night. On nights 2–38 the control drew 16 passages from its earlier-day reservoir for each of the 114 interleaved and 160 final updates. The official first night had no prior real passages. Its comparator could already generate dreams."
    )
    p.p(
        "For evening review, the two schedules read each batch on arrival and completed the same two shuffled evening passes. Only the dreaming schedule received the additional optimizer updates. All four seed-specific pairings were reconstructed from the saved step traces."
    )
    old_mean = historical["day38_loss"]["Five-subject mean"]["Uniform replay"]
    p.cap(
        f"The earlier time-matched uniform replay reached {fmt(old_mean)} nats at seed 0. It made 1,444 fresh updates and 13,066 replay updates under a different archive, exposure order and compute-matching rule. Its original record is kept separately."
    )
    p.end("conditions.csv · subject-losses.csv · paired-traces.csv · earlier 355M replay report")

    p.start("Experiment 3", "The paths to the endpoint")
    p.img(out / "core-learning.png", 335)
    p.cap(
        "Each line averages the two training seeds. The narrow bands span their observed results. Dutch is taught on nights 15–20 and French first appears on night 27. "
        + REPLAY_NOTE
    )
    p.head("Acquisition and retention at fixed text exposure")
    p.p(
        f"Across the two seeds, stored replay changed Dutch loss by {signed(avg('replay_stored', 'dutch_lost'))} nats over the 18-night gap. Nightly dreaming changed it by {signed(avg('finetune_free', 'dutch_lost'))}. Evening review changed it by {signed(avg('day_whole_morning_evening_once', 'dutch_lost'))} with dreams and {signed(avg('once_nodream', 'dutch_lost'))} without."
    )
    p.p(
        f"Stored replay’s larger first-lesson gains came from a worse starting point. Its mean held-out loss before first exposure was {fmt(avg('replay_stored', 'learned') + avg('replay_stored', 'acquisition'))}, compared with {fmt(avg('finetune_free', 'learned') + avg('finetune_free', 'acquisition'))} for nightly dreaming. It still finished the first teaching phases at higher loss. On night 37 the seed-0 model predicted its stored passages at 0.132 nats per token, while its predictions on unseen subject text had deteriorated."
    )
    p.end("daily-losses.csv · subject-losses.csv · 38 paired nightly traces per condition")

    p.start("Experiment 4", "How did capabilities change from base?")
    p.img(out / "capability-changes.png", 395)
    p.cap(
        "Numbers are percentage-point changes on the same items from the shared base across the available complete-shot and reduced-shot strata. Blue denotes improvement. German, Dutch and French are the corresponding Belebele reading-comprehension tests. Every row is seed 0."
    )
    p.p(
        "HellaSwag and ARC-Challenge use character-length-normalized likelihood accuracy. GSM8K uses greedy generation and flexible final-number extraction. HumanEval uses one greedy completion with an isolated functional correctness test. Other tests use accuracy from the specified multiple-choice requests."
    )
    reloaded = csv_rows(out / "core-reload-validation.csv")
    p.p(
        f"All 16 exported checkpoints loaded with every expected weight. Across {len(reloaded)} checkpoint-by-bank checks, the largest difference between the BF16 export’s next-token loss and its training record was {max(abs(float(r['delta'])) for r in reloaded):.5f} nats per token."
    )
    p.end("core-capabilities.csv · item responses and likelihoods · frozen capability requests")

    p.start("Experiment 4", "Coverage within 1,024 tokens")
    coverage = csv_rows(out / "context-coverage.csv")
    base_arm = "finetune_free"
    table = []
    for key, label in TASKS.items():
        rows = [r for r in coverage if r["task"] == key or key == "mmlu" and r["task"].startswith("mmlu_")]
        specified = sum(int(r["items"]) for r in rows if r["shots_used"] == r["requested"])
        reduced = sum(int(r["items"]) for r in rows if r["shots_used"] not in (r["requested"], "unscorable"))
        skipped = sum(int(r["items"]) for r in rows if r["shots_used"] == "unscorable")
        base = capability[base_arm, 0, key, "all"]
        table.append(
            [
                label,
                rows[0]["requested"],
                specified,
                reduced,
                skipped,
                f"{100 * float(base['score']):.1f}%",
                f"{100 * float(base['score_low']):.1f}–{100 * float(base['score_high']):.1f}%",
            ]
        )
    p.table(
        ["Task", "Shots", "Specified fit", "Reduced fit", "No fit", "Base", "95% interval"],
        table,
        [116, 45, 76, 75, 53, 62, 93],
        size=9.6,
        pad=3.7,
    )
    p.p(
        "All checkpoints use identical examples, questions and answer options within a task. For overflowing MMLU and GSM8K items, the evaluator removes complete demonstrations. GSM8K reserves 256 tokens for an answer. HumanEval retains the full program prompt and permits up to the remaining context length. Labeled PubMedQA uses the 500-item official test split."
    )
    p.p(
        "The absolute intervals use the Wilson score method. The following pages give paired changes for each checkpoint. MMLU intervals resample questions within subject. All other intervals resample items within task. An unchanged score at zero can coexist with uncertainty about the population success rate."
    )
    mmlu = capability[base_arm, 0, "mmlu", "all"]
    code = capability[base_arm, 0, "humaneval", "all"]
    math = capability[base_arm, 0, "gsm8k", "all"]
    p.p(
        f"The base answered {mmlu['correct']} of {int(mmlu['items']):,} MMLU questions correctly "
        f"({100 * float(mmlu['score']):.1f}%, with 25% expected under uniform choice). Its greedy answers "
        f"passed {code['correct']} of {code['items']} programming tests and matched {math['correct']} "
        f"of {int(math['items']):,} grade-school math answers."
    )
    p.cap(
        "Context-coverage.csv retains the achieved shot count for every subject. Core-capabilities.csv reports specified-shot and reduced-shot estimates, denominators and paired intervals at every night."
    )
    p.end("context-coverage.csv · core-capabilities.csv · pinned lm-evaluation-harness 0.4.10")

    for n in (12, 26, 38):
        p.start("Experiment 4", f"Night {n} paired changes by schedule")
        tab = []
        for task, label in TASKS.items():
            cells = []
            for arm in CORE:
                r = capability[arm, n, task, "all"]
                cells.append(
                    f"{signed(100 * float(r['delta']), 1)}\n[{signed(100 * float(r['delta_low']), 1)}, {signed(100 * float(r['delta_high']), 1)}]"
                )
            tab.append([label, *cells])
        p.table(
            [
                "Task",
                "Nightly dreams",
                "Ordinary night",
                "Daytime repeats",
                "Evening + dreams",
                "Moving teacher",
            ],
            tab,
            [90, 86, 86, 86, 86, 86],
            size=9.1,
            pad=4.3,
        )
        p.cap(
            "Each cell is a percentage-point difference from the pretrained checkpoint and its paired 95% interval, using 20,000 item bootstrap draws. Identical predictions on every item give a degenerate paired difference interval. Intervals are descriptive across the registered suite and do not adjust for multiple comparisons."
        )
        p.p(
            "A positive value means that more items were answered correctly at this checkpoint. Two checkpoints may have the same total accuracy and still disagree on individual items. The native predictions and functional test outcomes allow that comparison."
        )
        p.end("core-capabilities.csv · seed 0 · paired item bootstrap")

    p.start("Experiment 5", "Which examples counted as exposure?")
    p.img(out / "pilot-timeline.png", 285)
    p.cap(
        "The green cells re-score all earlier questions. In the source-date column the same questions are scored immediately before training and just after it. Every question also has a frozen-base score. Independent monthly text banks supply language-model loss measurements."
    )
    p.p(
        "The pilot used December 1–14, 2023. Tokenize dated documents by source and exposure group, pack adjacent fragments with an end-of-text token and take complete 257-token windows. Learn 256 predictions per window. Source shortages are filled by documents from the same UTC date. Of 8,512 training windows, 7,730 were Rust, 495 VOA and 287 Europe PMC abstracts. Date and source are paired for the factual controls."
    )
    p.p(
        "VOA dates come from the versioned MOT release. Science text must match an eligible first-version preprint and its Europe PMC abstract. Rust uses immutable registry archives. The Rust date marks the package release. A file can contain code written earlier. The family split and 32-token overlap check apply across the entire stream."
    )
    p.p("The independent audit of the 180-day stream retokenized 109,440 training, 5,760 daily held-out and 576 monthly windows. Rust supplied 91.5% of training windows. Protected banks had zero shared 32-token spans. Within training, 22,441 windows (20.5%) shared a span with an earlier date. A later score can include relearning on subsequent releases.")
    p.end("pilot-stream.json · pilot-windows.tar.gz · independent token and provenance audit")

    p.start("Experiment 5", "Did the pilot detect factual learning?")
    p.p(
        "The primary measure scores each complete answer string after the question and normalizes its likelihood over all four alternatives. Higher correct-answer log probability means stronger relative evidence for that answer. Pre-exposure improvement is the pre-lesson score minus base. Acquisition is the post-lesson score minus pre-lesson."
    )
    data = []
    for s in (0, 1):
        for split in ("train", "holdout"):
            pre = phases["finetune_nodream", s, "pre", split]
            post = phases["finetune_nodream", s, "0", split]
            data.append(
                [
                    s,
                    split,
                    280,
                    signed(pre["from_base_logp"]),
                    signed(post["from_pre_logp"]),
                    f"{100 * post['accuracy']:.1f}%",
                    f"{100 * post['from_pre_acc']:+.1f} pp",
                ]
            )
    p.table(
        ["Seed", "Exposure", "Items", "Pre minus base", "Lesson gain", "Post accuracy", "Accuracy gain"],
        data,
        [32, 76, 48, 100, 82, 86, 96],
        size=9.5,
    )
    p.p(
        f"Trained gain was {ci(score['train'])} nats, and held-out gain was {ci(score['holdout'])}. The paired difference was {ci(score['difference'])}. Each resampled unit is an entire UTC date, with both exposure groups and both seeds kept together. The pilot {outcome}."
    )
    p.img(out / "pilot-retention.png", 215)
    p.cap(
        "Each age averages the dates old enough to contribute. Age 13 contains just the first date. The curves show all measured ages. The longer 30- and 90-night ages require an official 180-day trajectory."
    )
    p.end("pilot-gate.json · pilot-summary.json · pilot-by-exposure-day.csv")

    p.start("Experiment 5 pilot", "How consistent was acquisition across dates?")
    p.img(out / "pilot-acquisition.png", 267)
    p.cap(
        "Each point subtracts the held-out question gain from the trained question gain for the same UTC date. Positive values indicate a larger gain on trained-document questions. The line averages seeds and the band spans their measured values."
    )
    daily = defaultdict(dict)
    for r in csv_rows(out / "pilot-by-exposure-day.csv"):
        if r["phase"] == "night" and r["age"] == "0":
            daily[r["date"], r["seed"]][r["split"]] = float(r["delta_pre_logp"])
    dates = {d for d, _ in daily}
    positive = sum(mean(daily[d, s]["train"] - daily[d, s]["holdout"] for s in ("0", "1")) > 0 for d in dates)
    acc = gate["scores"]["accuracy"]
    p.p(
        f"The likelihood difference favored trained items on {positive} of {len(dates)} dates after averaging seeds. On four-choice accuracy, the trained-minus-held-out gain was {100 * acc['difference']['mean']:.2f} percentage points, with a paired day-clustered interval from {100 * acc['difference']['low']:.2f} to {100 * acc['difference']['high']:.2f}. The registered decision used log probability, which records shifts too small to change the winning option."
    )
    p.end("pilot-acquisition.png · pilot-by-exposure-day.csv · pilot-gate.json")

    p.start("Experiment 5", "How well do the questions identify a fact?")
    p.p(
        "The writer and verifier received the exact source fragment visible in the selected window. GPT-2 received only the question and candidate continuations. An independent audit located the quoted support for every keyed answer in the original tokenized document and verified the source match separately for each date."
    )
    review = json.loads((out / "inputs/pilot-final-review.json").read_text())
    p.p(
        f"In an early review of 18 candidates, five needed replacement. One question reversed a family relationship and another asked for a minister’s name but offered countries. The generator then screened every candidate for a unique, supported answer of the requested type. The final independent inspection covered {review['checked']} questions across both exposure groups and all three sources. {review['summary']}"
    )
    sources = csv_rows(out / "pilot-source-question-outcomes.csv")
    tab = []
    for source, label in (("code", "Rust"), ("news", "VOA"), ("science", "Europe PMC")):
        for split in ("train", "holdout"):
            rr = [r for r in sources if (r["source"], r["split"]) == (source, split)]
            if rr:
                tab.append(
                    [
                        label,
                        split,
                        rr[0]["questions"],
                        rr[0]["dates"],
                        signed(mean(float(r["acquisition_gold_logp"]) for r in rr)),
                        f"{100 * mean(float(r['post_correct']) for r in rr):.1f}%",
                    ]
                )
    p.table(
        ["Source", "Exposure", "Questions", "Dates", "Lesson gain (nats)", "Post accuracy"],
        tab,
        [100, 78, 75, 61, 111, 95],
        size=9.4,
        pad=3.4,
    )
    p.cap(
        "These source-specific descriptive means give each question equal weight and average the two seeds. The registered pilot decision pairs the exposure groups within each UTC date."
    )
    lengths = json.loads((out / "inputs/pilot-probe-audit.json").read_text())[
        "answer_length_and_position_by_source_split"
    ].values()
    questions = sum(v["questions"] for v in lengths)
    correct_tokens = sum(v["gold_tokens"] for v in lengths) / questions
    other_tokens = sum(v["distractor_tokens"] for v in lengths) / (3 * questions)
    shortest = sum(v["gold_tied_or_sole_shortest"] for v in lengths)
    p.p(
        f"Correct answers averaged {correct_tokens:.1f} GPT-2 tokens and distractors averaged {other_tokens:.1f}. "
        f"The correct answer was shortest or tied for shortest on {shortest} of {questions} questions. "
        "Summing token log likelihoods can favor short answers. Every pre-to-post comparison uses the same four strings."
    )
    base_by_split = {
        side: sum(int(r["questions"]) * float(r["base_gold_logp"]) for r in sources if r["split"] == side and r["seed"] == "0") / 280
        for side in ("train", "holdout")
    }
    p.p(
        f"The pretrained model assigned a mean gold log probability of {fmt(base_by_split['train'], 2)} on trained-document questions and {fmt(base_by_split['holdout'], 2)} on held-out questions. Date and source matching left different starting difficulty. A held-out document can also refer to a fact expressed in other words in training."
    )
    p.end("pilot-source-question-outcomes.csv · pilot-final-review.json · probe-audit.json")

    if gate["passed"] and (out / "dated-summary.json").exists():
        long_run_pages(p, out)

    p.start("Resources", "What did each comparison cost?")
    tab = []
    for a in CONTROL:
        r = by[a, 0]
        tab.append(
            [
                ARMS[a],
                f"{int(r['optimizer_updates']):,}",
                f"{int(r['current_target_tokens']) / 1e6:.2f}",
                f"{int(r['dream_target_tokens']) / 1e6:.2f}",
                f"{int(r['stored_target_tokens']) / 1e6:.2f}",
                fmt(avg(a, "all_attempt_gpu_hours"), 2),
                fmt(float(r["max_persistent_replay_bytes"]) / 2**20, 2),
            ]
        )
    p.table(
        [
            "Method",
            "Updates",
            "Current M tokens",
            "Dream M tokens",
            "Replay M tokens",
            "GPU-h / seed",
            "Archive MiB",
        ],
        tab,
        [132, 60, 69, 66, 64, 65, 64],
        size=9.1,
    )
    p.cap(
        REPLAY_NOTE
        + " Tokens are optimizer prediction targets. Replay updates predict 256 tokens per passage and dream updates predict 128. Persistent archive bytes include passage and source IDs. GPU-hours include restarts and the interrupted replay attempt that repeated seven nights."
    )
    reads = sum(int(by["replay_stored", s]["replay_diagnostic_reads"]) for s in (0, 1))
    seconds = sum(float(by["replay_stored", s]["replay_diagnostic_seconds"]) for s in (0, 1))
    p.p(
        f"Stored replay triggered {reads} full-pool diagnostic evaluations across the two final trajectories, occupying {seconds:.1f} seconds. These forward passes checked whether a batch exceeded three times the exact reservoir loss at the same weights. The learner received no optimizer updates from them.",
        size=10.25,
        gap=4,
    )
    repeated = sum(int(by["replay_stored", s]["reproduced_pre_stop_updates"]) for s in (0, 1))
    spikes = sum(int(by["replay_stored", s]["recorded_finite_spikes"]) for s in (0, 1))
    p.p(
        f"Seed 0 originally stopped on night 37 at a finite replay loss of 0.678, versus a 216-batch mean of 0.202 and a full-reservoir mean of 0.132. The study owner authorized continuing at 0.00003 through finite spikes. The rerun reproduced {repeated} pre-stop optimizer updates, with identical losses and gradient norms. The finite-spike count across the completed short controls was {spikes}.",
        size=10.25, gap=4,
    )
    p.end("conditions.csv · replay step traces · finite-spike decision and tests")
    p.start("Resources", "Measured cost and the pilot forecast")
    p.table(
        ["Completed allocation", "L40S GPU-hours"],
        [[stage.capitalize(), fmt(value, 2)] for stage, value in costs["gpu_hours"].items()],
        [345, 175], size=10.0, pad=3.5,
    )
    p.p(
        f"Total measured GPU allocation was <b>{costs['total_gpu_hours']:.2f} hours</b> through {costs['measured_at_utc'][:19].replace('T',' ')} UTC. Isolated CPU grading took {costs['cpu_grader_wall_hours']:.2f} worker-hours. Shared comparators are charged once. Training time includes routine loss measurements and checkpoint publication."
    )
    p.p(
        f"The scorer processed {price['early_questions_per_second']:.0f} questions/s at 40 questions and {price['late_questions_per_second']:.0f}/s at 7,200, cycling the frozen pilot questions for the larger timing test. The 6,516,000 nightly scores project to {price['nightly_scorer_gpu_hours']:.2f} GPU-hours. Pre-exposure and repeated base scores add {price['pre_exposure_scorer_gpu_hours'] + price['repeated_base_scorer_gpu_hours']:.2f} hours. The timing excludes score-file I/O."
    )
    if "projected_total_gpu_hours" in price:
        p.p(
            f"The full 180-day projection is {price['projected_total_gpu_hours']:.1f} L40S GPU-hours, including the 44-hour training estimate, {price['official_generator_projected_gpu_hours']:.1f} hours for the question writer and {price['official_reduced_suite_projected_gpu_hours']:.1f} hours for the 60 capability checkpoints.",
            size=10.25,
        )
    if (out / "dated-summary.json").exists():
        paid = costs["gpu_hours"]
        long_cost = sum(paid[k] for k in ("dated training", "180-day probe generation", "180-day capability evaluation"))
        fits = json.loads((out / "dated-summary.json").read_text())["measured_cost"].values()
        nightly = sum(r["nightly_scoring_seconds"] for r in fits) / 3600
        p.p(
            f"The official 180-day study occupied {long_cost:.2f} L40S GPU-hours across the ten fits, question generation and capability evaluation. "
            f"The 6,516,000 nightly question scores actually took {nightly:.2f} hours including their score-file writes.",
            size=10.25,
        )
    p.end("costs.json · conditions.csv · projected-cost.json")

    p.start("Interpretation", "Reconstruction and terms")
    history = csv_rows(out / "historical.csv")
    exact = [r for r in history if r["max_same_seed_ce_difference"] and r["metric"] == "learned"]
    if exact:
        p.p(
            f"The two earlier seed-0 histories provide all eight nightly loss banks for a direct check. The maximum absolute difference over the available nights and banks was {max(float(r['max_same_seed_ce_difference']) for r in exact):.8g} nats per token. The paper also reports two-seed reference means for all five schedules. Historical.csv keeps these comparisons separate from the same-seed reconstruction."
        )
    for term, description in (
        (
            "Window and night",
            "A real window contains 257 consecutive GPT-2 tokens. A night is one day’s complete training schedule followed by evaluation.",
        ),
        (
            "Dream",
            "A passage generated by the model. The learner matches a frozen teacher’s token predictions on that passage.",
        ),
        (
            "Daytime and evening schedules",
            "Daytime repeats revisit batches soon after arrival. Evening review makes two shuffled passes after one daytime reading. Ordinary nightly training makes three real-text passes at the end of the day.",
        ),
        (
            "Moving and rolling teachers",
            "The teacher takes an exponential average of learner weights with a 776-update time constant. The 38-night moving-teacher schedule rereads batches on their arrival date. The 180-day rolling schedule spreads the two rereadings over the following two dates.",
        ),
        (
            "Reservoir",
            "A uniform sample of previously admitted passages. Each earlier passage has the same chance of occupying one of the 4,096 slots.",
        ),
        (
            "Acquisition and forgetting",
            "For language-model loss, acquisition is the decrease during first exposure. Forgetting is a later rise from the end of that exposure. For factual probes the corresponding quantities use normalized answer log probability.",
        ),
        (
            "Probe age and forward transfer",
            "Age counts nights since a question’s source date. Its pre-lesson improvement over the frozen base estimates what earlier training already made answerable.",
        ),
        (
            "Paired uncertainty",
            "A capability bootstrap resamples the same items at both checkpoints. Factual-probe intervals resample whole exposure dates, keeping both seeds and both exposure groups together.",
        ),
    ):
        p.p(f"<b>{term}.</b> {description}", size=10.45, gap=6)
    p.cap(
        "Sources and immutable revisions are listed in README.md. Native records and the analysis scripts reproduce each figure and table."
    )
    p.end("8B specification §§8–9 and Appendix A · earlier 355M training archive · source manifests")
    p.c.save()


if __name__ == "__main__":
    build(Path(sys.argv[1]))

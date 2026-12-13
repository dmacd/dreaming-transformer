"""Publish the 355M control, capability and factual-probe report from the archived measurements."""

import json
from pathlib import Path
from statistics import mean
import sys

from figures import ARMS, TASKS, csv_rows, main as figures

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


def build(out):
    """Write a paper with per-seed controls, every capability checkpoint, and the factual gate."""
    figures(out)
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
        f"On the ten capability measures, the final nightly dreamer changed HellaSwag by {signed(delta('finetune_free', 'hellaswag'), 1)} percentage points, labeled PubMedQA by {signed(delta('finetune_free', 'pubmedqa'), 1)} points and greedy HumanEval by {signed(delta('finetune_free', 'humaneval'), 1)} points from the shared pretrained checkpoint. The full set includes the three language tests, all 15 trained checkpoints and paired item uncertainty."
    )
    outcome = "met the criterion to proceed" if gate["passed"] else "missed the criterion to proceed"
    p.p(
        f"The December acquisition pilot <b>{outcome}</b>. Across 14 dates, trained-question improvement minus held-out improvement was {ci(score['difference'])} nats in correct-answer log probability. The same source mix was used on both sides of every date. These are closed-book scores on facts present in a window the learner actually read or in a separate held-out window."
    )
    p.p(
        "The evidence directory contains native nightly records, real-passage orders, per-item likelihoods and generated responses. The inputs directory records the exact questions, demonstrations, document versions and token windows used."
    )
    p.end("Paired 38-night results, 16 capability checkpoints and the December factual pilot")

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
        "The starting losses for those gaps are in subject-losses.csv. A smaller rise can follow weaker first-phase learning. The acquisition and night-38 columns make the two effects visible separately."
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
    p.p(
        "A held-out document can still mention a fact that appears in different words in training. Improvements on held-out questions therefore measure transfer to other documents. Pre-exposure scores also capture facts and conventions already familiar to the learner."
    )
    p.end("pilot-source-question-outcomes.csv · pilot-final-review.json · probe-audit.json")

    if gate["passed"] and (out / "dated-summary.json").exists():
        p.start("Experiment 5", "Factual memory through 180 days")
        p.img(out / "dated-retention.png", 230)
        p.p(
            "The ten learners used the same frozen stream, the same 7,200 questions and two training seeds. Curves measure change from each question’s own pre-lesson score. A late score includes both retained learning and any subsequent transfer."
        )
        final = json.loads((out / "dated-summary.json").read_text())["curves"]
        tab = []
        for arm in (
            "finetune_free",
            "finetune_nodream",
            "day_whole_morning_evening_once",
            "day_whole_ema_rolling",
            "replay_stored",
        ):
            for seed in (0, 1):
                vals = {
                    (r["phase"], r["split"]): r["metrics"]
                    for r in final
                    if r["arm"] == arm and r["seed"] == seed
                }
                tab.append(
                    [
                        ARMS[arm],
                        seed,
                        *[
                            signed(vals[a, "train"]["from_pre_logp"])
                            for a in ("0", "1", "7", "30", "90", "endpoint")
                        ],
                    ]
                )
        p.table(
            ["Method", "Seed", "Lesson", "Age 1", "Age 7", "Age 30", "Age 90", "Endpoint"],
            tab,
            [142, 32, 61, 55, 55, 55, 55, 65],
            size=9,
            pad=2.8,
        )
        p.cap(
            REPLAY_NOTE + " The loss matrices and every-30-night capability comparisons accompany the report."
        )
        p.end("dated-summary.json · dated-by-exposure-day.csv · dated-capabilities.csv")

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
                fmt(avg(a, "gpu_hours"), 2),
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
        + " Tokens are optimizer prediction targets. Replay updates predict 256 tokens per passage and dream updates predict 128. Persistent archive bytes include passage and source IDs. GPU-hours include all attempts contributing to the final trajectory."
    )
    reads = sum(int(by["replay_stored", s]["replay_diagnostic_reads"]) for s in (0, 1))
    seconds = sum(float(by["replay_stored", s]["replay_diagnostic_seconds"]) for s in (0, 1))
    p.p(
        f"Stored replay triggered {reads} full-pool diagnostic evaluations across the two final trajectories, occupying {seconds:.1f} seconds. These forward passes checked whether a batch exceeded three times the exact reservoir loss at the same weights. The learner received no optimizer updates from them.",
        size=10.25,
        gap=4,
    )
    for stage, value in costs["gpu_hours"].items():
        p.p(
            f"{stage.capitalize()} used <b>{value:.2f} L40S GPU-hours</b> across the measured allocations.",
            size=10.4,
            gap=3,
        )
    p.p(
        f"Total measured GPU allocation was <b>{costs['total_gpu_hours']:.2f} hours</b>. Isolated CPU grading took {costs['cpu_grader_wall_hours']:.2f} worker-hours. Shared comparator runs are charged once. Training time includes routine loss measurements and checkpoint publication."
    )
    p.p(
        f"The pilot priced 6,516,000 nightly factual scores at {price['nightly_scorer_gpu_hours']:.2f} additional L40S GPU-hours. Pre-exposure and repeated base scoring add {price['pre_exposure_scorer_gpu_hours'] + price['repeated_base_scorer_gpu_hours']:.2f} hours. This estimate interpolates between measured 40- and 7,200-question banks and excludes generation, benchmark evaluation and score-file I/O."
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
            "Daytime repeats revisit batches soon after arrival. Evening review makes two shuffled passes after one daytime reading. The moving teacher averages the learner over 776 optimizer steps.",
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
            "A capability bootstrap resamples the same items at both checkpoints. The pilot bootstrap resamples whole dates and keeps both seeds and both exposure groups together.",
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

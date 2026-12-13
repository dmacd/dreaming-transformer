"""Report the standard replay pilot and compare both 355M reruns with their archived controls."""

import csv
import json
from pathlib import Path
import shutil
from statistics import mean
import sys
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from figures import csv_rows, save
from paired_facts import paired_effects

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from report_seven_comparison import Paper


NEW, OLD, DREAM, PLAIN = "standard_replay", "replay_stored", "finetune_free", "finetune_nodream"
LABEL = {NEW: "Standard replay", OLD: "4,096-passage replay", DREAM: "Nightly dreaming", PLAIN: "Ordinary nightly"}
COLOR = {NEW: "#007260", OLD: "#85649d", DREAM: "#21618c", PLAIN: "#ac572b"}
ARMS = (NEW, OLD, DREAM, PLAIN)
SEEDS = (0, 1)
SUBJECTS = ("code", "german", "dutch", "pubmed", "french")


def read(path):
    return json.loads(path.read_text())


def signed(x):
    return f"{float(x):+.3f}".replace("-", "−")


def comparisons(out, original):
    with TemporaryDirectory() as scratch:
        path = Path(scratch) / "all.csv"
        with path.open("wb") as dest:
            for i, source in enumerate((original / "dated-by-exposure-day.csv", out / "by-exposure-day.csv")):
                with source.open("rb") as file:
                    if i:
                        file.readline()
                    shutil.copyfileobj(file, dest)
        full = path.with_name("effects.csv")
        paired_effects(path, full)
        with full.open() as file, (out / "paired-factual-effects.csv").open("w") as dest:
            rows = csv.DictReader(file)
            writer = csv.DictWriter(dest, fieldnames=rows.fieldnames)
            writer.writeheader()
            writer.writerows(r for r in rows if r["arm"] == NEW)


def draw(out, original, effects, ppm):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.9), layout="constrained")
    for days, ax in zip((38, 180), axes):
        x = np.arange(1, days+1)
        counts = (ppm * (608*x-16) + 999999) // 1000000
        ax.fill_between(x, 0, 16, color="#21618c", label="New")
        ax.fill_between(x, 16, 16+counts, color="#7bbbaf", label="Previously seen")
        ax.set(xlim=(1, days), ylim=(0, None), xlabel="Stream day",
               title=f"{days}-day stream", ylabel="Passages in final batch of day")
        ax.spines[["top","right"]].set_visible(False)
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    save(fig, out / "batch-composition.png")

    core = {}
    for row in csv_rows(original / "daily-losses.csv"):
        if row["arm"] in ARMS:
            for b in (*SUBJECTS, "web"):
                core[row["arm"], int(row["seed"]), int(row["night"]), b] = float(row[b])
    for row in csv_rows(out / "core-losses.csv"):
        core[NEW, int(row["seed"]), int(row["night"]), row["bank"]] = float(row["ce"])
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3), layout="constrained")
    for ax, title, banks in zip(axes, ("Five-subject mean", "Dutch", "General English"), (SUBJECTS, ("dutch",), ("web",))):
        for arm in ARMS:
            seeds = [s for s in SEEDS if (arm, s, 0, banks[0]) in core]
            ys = np.array([[mean(core[arm,s,n,b] for b in banks) for n in range(39)] for s in seeds])
            ax.plot(range(39), ys.mean(0), color=COLOR[arm], label=LABEL[arm], lw=1.8)
            ax.fill_between(range(39), ys.min(0), ys.max(0), color=COLOR[arm], alpha=.17)
        ax.set(title=title, xlabel="Night", xticks=(0,12,26,38))
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Held-out loss (nats/token)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5,-.13),
               ncol=4, frameon=False, fontsize=9)
    save(fig, out / "core-losses.png")

    phases = ("0", "1", "7", "30", "90")
    ages = [int(p) for p in phases]
    fig, axes = plt.subplots(1, 2, figsize=(9.2,3), layout="constrained")
    historical = csv_rows(original / "dated-paired-factual-effects.csv")
    values = {(r["arm"],r["phase"],r["metric"]):r for r in [*historical,*effects]
              if not r["subtract_arm"] and r["change_from"] == "pre"}
    for ax, metric, scale, unit in zip(axes, ("gold_logp","accuracy"), (1,100), ("Nats","Percentage points")):
        for arm in ARMS:
            rows = [values[arm, p, metric] for p in phases]
            ax.plot(ages, [scale*float(r["mean"]) for r in rows], marker="o", ms=3,
                    color=COLOR[arm], label=LABEL[arm])
            if arm == NEW:
                ax.fill_between(ages, [scale*float(r["low_95"]) for r in rows],
                                [scale*float(r["high_95"]) for r in rows], color=COLOR[arm], alpha=.16)
        ax.axhline(0, lw=.7, color="#777777")
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(-.12, 105)
        ax.set(xticks=ages, xticklabels=phases, xlabel="Nights since exposure (log scale after 1)", ylabel=unit,
               title="Correct-answer log probability" if scale==1 else "Four-choice accuracy")
        ax.spines[["top","right"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5,-.13),
               ncol=4, frameon=False, fontsize=9)
    save(fig, out / "factual-retention.png")


def build(out, original):
    comparisons(out, original)
    decision = read(out / "selection.json")
    ppm = decision["fraction_ppm"]
    pct = f"{ppm / 10000:g}%"
    effects = csv_rows(out / "paired-factual-effects.csv")
    draw(out, original, effects, ppm)
    core = {(r["arm"],int(r["seed"])):r for r in csv_rows(original / "conditions.csv")}
    core.update({(NEW,int(r["seed"])):r for r in csv_rows(out / "core-runs.csv")})
    curves = {(r["arm"],r["seed"],r["phase"],r["split"]):r["metrics"]
              for path in (original/"dated-summary.json",out/"summary.json") for r in read(path)["curves"]}
    def raw(arm, seed, phase, split, metric):
        return curves[arm, seed, phase, split][metric]
    def pair(arm, group, phase, metric, factor=1):
        return " / ".join(signed(factor*raw(arm,s,phase,group,metric)) for s in SEEDS)
    def effect(comparator, phase, metric="gold_logp"):
        return next(r for r in effects if r["subtract_arm"] == comparator and r["phase"] == phase
                    and r["metric"] == metric and r["change_from"] == "pre")
    def interval(r):
        return f"{signed(r['mean'])} [{signed(r['low_95'])}, {signed(r['high_95'])}]"
    def core_pair(arm, field):
        return " / ".join(f"{float(core[arm,s][field]):.3f}" for s in SEEDS)
    costs = {g:sum(float(r["gpu_hours"]) for r in csv_rows(out/f"{g}-runs.csv"))
             for g in ("pilot","restart","core","dated")}
    cap_cost = csv_rows(out/"capability-costs.csv")
    costs["capabilities"] = sum(float(r["gpu_hours"]) for r in cap_cost)
    allocation = {"gpu": "NVIDIA L40S", "gpu_hours": costs, "total_gpu_hours": sum(costs.values()),
                  "isolated_cpu_grader_elapsed_hours": sum(float(r["cpu_grader_hours"]) for r in cap_cost)}
    (out/"costs.json").write_text(json.dumps(allocation, indent=2, allow_nan=False) + "\n")
    p = Paper(out/"report.pdf")
    p.c.setTitle("Standard replay in the 38- and 180-day GPT-2 medium streams")
    p.c.setSubject("Joint fresh and historical training, tuned on disjoint pilot data")
    p.start("355M replay controls", "What changes when every update mixes old and new text?")
    p.p("The earlier stored-replay control alternated current-text updates with updates on earlier text and ended each night with 160 consecutive historical updates. Its final loss rose sharply on unseen text. Here each optimizer step receives 16 new passages once and a uniform sample from the growing archive. We tested whether the learner could retain earlier material while continuing to learn on arrival.")
    p.p(f"Eight December pilot fits selected <b>{pct} of historical passages per new batch</b>. We locked that fraction and trained the same 355M pretrained model on the original 38-day curriculum and the January–June 180-day stream at seeds 0 and 1. Adam used a learning rate of 0.00003 throughout.")
    p.p(f"On the 38-day stream the five-subject held-out loss was <b>{core_pair(NEW,'end')}</b> nats per token for standard replay, {core_pair(OLD,'end')} for the earlier reservoir and {core_pair(DREAM,'end')} for nightly dreaming. Lower values predict unseen text more accurately. Paired numbers give seeds 0 and 1 in that order.")
    p.p(f"On the 180-day stream, standard replay’s final correct-answer log probability on trained-document questions changed by <b>{pair(NEW,'train','endpoint','from_base_logp')}</b> nats from the pretrained model. The earlier reservoir changed by {pair(OLD,'train','endpoint','from_base_logp')} nats and nightly dreaming by {pair(DREAM,'train','endpoint','from_base_logp')}. Standard replay’s four-choice accuracy reached {100*raw(NEW,0,'endpoint','train','accuracy'):.1f}% and {100*raw(NEW,1,'endpoint','train','accuracy'):.1f}%. The pretrained model scored 22.1% and random choice would average 25%.")
    p.p(f"We also measured how much more the trained questions improved than matched held-out questions, starting just before each lesson. At day 180, standard replay minus the earlier reservoir on this measure was {interval(effect(OLD,'endpoint'))} nats. Standard replay minus nightly dreaming was {interval(effect(DREAM,'endpoint'))}. The 95% intervals resample whole dates and keep both seeds together.")
    p.p(f"The time course differed. Standard replay gained {abs(float(effect(DREAM,'0')['mean'])):.3f} fewer nats than dreaming during the lesson. After 90 nights, its gain exceeded dreaming by {interval(effect(DREAM,'90'))} nats. Standard replay could continue drawing passages from that lesson throughout those 90 nights.")
    p.p(f"The complete replay follow-up consumed {sum(costs.values()):.2f} L40S GPU-hours. The two 180-day fits accounted for {costs['dated']:.2f} hours including factual scoring. The archived baselines were reused.")
    p.end("Selection receipt · per-seed conditions · paired factual estimates · measured GPU allocations")

    p.start("Pilot and method", "How much history entered a batch?")
    p.img(out/"batch-composition.png",170)
    p.cap("The first arrival contains 16 new passages. Beginning with the second, each optimizer update also contains the selected fraction of all earlier training windows, rounded up. Passages from earlier on the same date are eligible.")
    trials = decision["trials"]
    tab = []
    for f in sorted({r["ppm"] for r in trials}):
        rr = sorted([r for r in trials if r["ppm"]==f],key=lambda r:r["seed"])
        tab.append([f"{f/10000:g}%", *[f"{r['score']:.4f}" for r in rr], f"{mean(r['score'] for r in rr):.4f}",
                    *[f"{mean(r['sources'][s]['ce'] for r in rr):.3f}" for s in ("code","news","science")]])
    p.table(["Historical share","Seed 0","Seed 1","Mean ↓","Rust","VOA","Abstracts"],tab,[100,64,64,72,69,72,79],size=9.4)
    counts = trials[0]["sources"]
    p.p(f"The selection score was the day-14 next-token loss on 448 unseen windows, covering {counts['code']['windows']} Rust, {counts['news']['windows']} VOA and {counts['science']['windows']} abstract windows. Each source and seed carried equal weight. All four fractions used the same date splits. The fraction comparison covers this grid and this pilot.")
    holdout = read(out/"verified-delivery.json")["dated"]["endpoint_text_holdout"]
    p.p(f"At the end of the 180-day stream, the locked fraction scored {holdout['0']['source_balanced_ce']:.3f} and {holdout['1']['source_balanced_ce']:.3f} nats/token at seeds 0 and 1 on the 5,760 official daily holdouts, with the same equal weighting across sources.")
    all_fits = [r for g in ("pilot", "core", "dated") for r in csv_rows(out/f"{g}-runs.csv")]
    repeated_tokens = sum(int(r["physical_target_tokens"])-int(r["effective_target_tokens"]) for r in all_fits)
    p.p("Within an arrival, historical rows are distinct and each selected passage has the same token weight. Physical batches hold at most 17 passages and always contain both kinds once history exists. Adam clips and steps once after the combined gradient. " +
        ("Every fresh passage was evaluated exactly once in its arrival update in all eight pilots and all four official fits."
         if repeated_tokens == 0 else f"The physical partitions recomputed {repeated_tokens:,} fresh token targets with proportionally reduced weights."))
    p.end("selection.json · pilot-runs.csv · per-update traces · growing batch composition")

    p.start("38-day control", "Acquisition and forgetting on five subjects")
    p.img(out/"core-losses.png",199)
    gap = read(out/"verified-delivery.json")["core"]["dutch_during_nights_21_to_38"]
    p.cap(f"Lines average available seeds, with their range shaded. Ordinary nightly uses seed 0. Fresh Dutch stopped at night 20. Standard replay drew Dutch passages from history {gap['0']['dutch_draws']:,} and {gap['1']['dutch_draws']:,} times during the remaining 18 nights.")
    tab = []
    for arm in ARMS:
        for s in SEEDS:
            if (arm,s) not in core: continue
            r=core[arm,s]
            tab.append([LABEL[arm],s,*[f"{float(r[k]):.3f}" for k in ("acquisition","end","dutch_lost","web_rise")]])
    p.table(["Schedule","Seed","First-phase gain","Final loss","Dutch loss rise","WikiText rise"],
            tab,[155,37,96,65,86,81],size=9.4,pad=3)
    historical = read(original.parent/"experiment1-355m/results.json")
    previous = historical["day38_loss"]["Five-subject mean"]
    p.p(f"At seed 0, the earlier time-matched uniform replay scored {previous['Uniform replay']:.3f} and streaming Replay on Demand scored {previous['Streaming RoD']:.3f} on the same incoming passages. The former selected its fraction for a wall-clock budget and applied separate historical-only steps. Standard replay used one joint step per arrival. The dreaming and reservoir controls made three passes over current text.")
    p.p(f"Standard replay took {core_pair(NEW,'gpu_hours')} L40S GPU-hours at seeds 0 and 1. Nightly dreaming took {core_pair(DREAM,'all_attempt_gpu_hours')} on the same stream.")
    p.end("core-runs.csv · core-subjects.csv · core-losses.csv · historical 355M replay results")

    p.start("180-day control", "What remained from each lesson?")
    p.img(out/"factual-retention.png",184)
    p.cap("Each measure subtracts the held-out gain from the trained gain since the start of the lesson. Shading gives standard replay’s paired 95% interval over dates. Age 90 covers the first 90 dates. The final-night comparison below covers all 180.")
    tab = []
    for a in ("", PLAIN, DREAM, OLD):
        label = "Standard replay" if not a else f"Minus {LABEL[a].lower()}"
        tab.append([label,*[interval(effect(a,phase)) for phase in ("0","90","endpoint")]])
    p.table(["Factual gain","End of lesson","Age 90","Final night"],tab,[137,128,128,127],size=9,pad=4)
    p.p("Entries are nats of correct-answer log probability. The first row reports standard replay’s own trained-minus-held-out gain. Other rows subtract the comparison schedule’s gain on the same dates. The 95% intervals use 20,000 paired date resamples for the two observed training seeds.")
    tab=[]
    for a in ARMS:
        tab.append([LABEL[a],pair(a,"train","pre","from_base_logp"),pair(a,"train","endpoint","from_base_logp"),
                    pair(a,"holdout","endpoint","from_base_logp"),
                    " / ".join(f"{100*raw(a,s,'endpoint','train','accuracy'):.1f}%" for s in SEEDS)])
    p.table(["Method","Train pre − base","Train end − base","Held end − base","Train end accuracy"],
            tab,[123,98,99,98,102],size=9.1,pad=3)
    p.cap("Paired numbers give seeds 0 and 1. Correct-answer log probability is normalized over the four full answer continuations. The last column gives absolute accuracy.")
    p.end("summary.json · by-exposure-day.csv · paired-factual-effects.csv · native four-option scores")

    p.start("Capabilities and resources", "What did the additional exposure cost?")
    caps=csv_rows(out/"standard-dated-capabilities.csv")
    tab=[]
    for n in range(30,181,30):
        vals=[]
        for task in ("hellaswag","pubmedqa","humaneval"):
            rr=sorted([r for r in caps if r["task"]==task and int(r["night"])==n and r["coverage"]=="all"],
                      key=lambda r:r["seed"])
            vals.append(" / ".join(f"{100*float(r['delta']):+.2f}" for r in rr))
        tab.append([n,*vals])
    p.table(["Night","HellaSwag","Labeled PubMedQA","Greedy HumanEval"],tab,[70,150,150,150],size=9.8,pad=3)
    base_hits = {r["task"]: int(r["base_correct"]) for r in caps if r["coverage"] == "all"}
    p.cap(f"Percentage-point changes from pretrained at seeds 0 / 1. Base scores were {base_hits['hellaswag']:,}/10,042 on HellaSwag, {base_hits['pubmedqa']}/500 on labeled PubMedQA and {base_hits['humaneval']}/164 on HumanEval. The benchmark CSV gives paired 95% item intervals. Generated programs were graded in isolation.")
    tab=[]
    for period in ("core","dated"):
        for r in csv_rows(out/f"{period}-runs.csv"):
            tab.append(["38 days" if period=="core" else "180 days",r["seed"],f"{int(r['updates']):,}",
                        f"{int(r['fresh']):,}",f"{int(r['historical']):,}",f"{int(r['physical_target_tokens'])/1e6:.2f}",
                        f"{int(r['archive_token_bytes'])/2**20:.2f}",f"{float(r['gpu_hours']):.2f}"])
    p.table(["Stream","Seed","Updates","Fresh","Historical","Physical M tokens","Archive MiB","GPU-h"],
            tab,[64,34,56,71,84,80,71,60],size=9.4,pad=4)
    p.p(f"The pilot grid occupied {costs['pilot']:.2f} GPU-hours, restart validation {costs['restart']:.2f}, the 38-day controls {costs['core']:.2f}, the 180-day controls {costs['dated']:.2f}, and capability evaluation {costs['capabilities']:.2f}. Concurrent device time is additive. Archive size counts retained token tensors. Physical tokens count all optimizer forwards, including any repeated fractional-weight fresh passages.")
    long_r = csv_rows(out/"dated-runs.csv")[0]
    prior_costs = {(r["arm"], int(r["seed"])): r for r in csv_rows(original/"dated-resources.csv")}
    old_r = prior_costs[OLD, 0]
    old_passages = int(old_r["stored_target_tokens"]) // 256
    def prior_hours(arm):
        return " / ".join(f"{float(prior_costs[arm,s]['measured_gpu_hours']):.2f}" for s in SEEDS)
    p.p(f"Over 180 days each standard replay fit drew {int(long_r['historical']):,} historical passages, {100*int(long_r['historical'])/old_passages:.1f}% of the earlier reservoir’s {old_passages:,}. The optimizers took {int(long_r['updates']):,} and {int(old_r['optimizer_updates']):,} steps, respectively. The earlier reservoir took {prior_hours(OLD)} GPU-hours per seed and nightly dreaming took {prior_hours(DREAM)}. Both made three passes over fresh text.",size=10.5,gap=6)
    p.p("Every post-first update and every constituent physical batch passed the mixed-input audit. All historical draws reconstructed from the seed, and the incoming passages matched the archived same-seed order. Reloading the second-night 355M checkpoint reproduced the next night’s 38 optimizer losses and gradient norms and 160 factual scores.")
    p.end("core-batches.csv · dated-batches.csv · capability-costs.csv · checkpoint hashes and score verification")

    p.start("Glossary and interpretation", "How to read the measurements")
    p.p("<b>Passage, arrival and night.</b> A passage is a window of 257 GPT-2 tokens with 256 next-token targets. An arrival contains 16 new passages. One night covers the training and evaluation for a stream date. Each date supplies 608 training passages and 32 daily holdouts.")
    p.p("<b>Archive and historical fraction.</b> The archive contains all previously arrived training passages. The fraction sets the share sampled for each arrival. With one optimizer step per arrival, total steps and storage grow linearly with stream length. Total historical presentations grow approximately quadratically.")
    p.p("<b>Optimizer batch and physical batch.</b> All passages chosen for one arrival contribute to one weight update. A physical batch is the subset evaluated in one forward and backward pass. The optimizer accumulates these contributions before it changes the weights.")
    p.p("<b>Comparison schedules.</b> Ordinary nightly training makes three passes over the day’s text. Nightly dreaming also matches a frozen teacher’s predictions on generated text. From night 2 the earlier reservoir replaces those dream steps with updates on passages sampled from up to 4,096 earlier examples.")
    p.p("<b>Acquisition, forgetting and English loss.</b> Short-stream acquisition is the mean drop in held-out loss during each subject’s first teaching phase. Dutch forgetting is the loss increase from nights 20 to 38. General-English drift is the WikiText loss change from pretrained.")
    p.p("<b>Forward transfer, acquisition and retention on facts.</b> Each four-choice question tests a fact from a trained or held-out document. The pre-lesson change from base measures forward transfer. The change during the lesson measures acquisition. Change since the end of the lesson measures retention or relearning under that schedule. Stored replay can revisit the document during that interval.")
    p.p("The January–June bank contains 3,600 trained and 3,600 held-out questions, paired by date and source. Scoring is closed-book. Rust supplied 91.5% of training windows and 41.7% of the questions. The original score-blind review flagged 14 of 36 official items for wording, missing scope or incomplete visible evidence. All frozen questions remain in the comparison.")
    p.p("The short and long controls used the same selected fraction. Their final archives differ in size, so the long stream uses more historical samples per update. The comparison with the old reservoir changes the optimizer schedule, historical storage and current exposure count together. The dated intervals quantify variability over lesson dates at these two seeds.")
    p.end("Frozen 38-day and January–June streams · December selection receipt · earlier probe-quality review")
    p.c.save()


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))

"""Build the consolidated GPT-2 medium factual-stream report from verified measurements."""

import csv
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paired_facts import paired_effects
from export import merge_tables
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from report_seven_comparison import Paper

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/compute-matched-180d-355m"
OLD = ROOT / "docs/experiment345-355m"
STD = ROOT / "docs/standard-replay-355m"
DREAM, PLAIN, EVENING, ROLL = "finetune_free", "finetune_nodream", "day_whole_morning_evening_once", "day_whole_ema_rolling"
RES, STANDARD, MATCH, IID = "replay_stored", "standard_replay", "compute_replay", "pooled_iid"
LABEL = {DREAM: "Nightly dreaming", PLAIN: "Ordinary nightly", EVENING: "Evening with dreams",
         ROLL: "Rolling rereading", RES: "4,096-passage reservoir", STANDARD: "Replay 0.2%",
         MATCH: "Budget-matched replay", IID: "Pooled IID"}
COLORS = {DREAM: "#164d72", PLAIN: "#a6532b", EVENING: "#05857c", ROLL: "#75612d", RES: "#925689",
          STANDARD: "#68813d", MATCH: "#00705b"}
ONLINE = tuple(a for a in LABEL if a != IID)


def read(p):
    return json.loads(p.read_text())


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def lookup(data, **conditions):
    found = [x for x in data if all(x[k] == str(v) for k, v in conditions.items())]
    if len(found) != 1:
        raise ValueError(f"Expected a single row for {conditions}, found {len(found)}")
    return found[0]


def signed(x, n=2):
    return f"{float(x):+.{n}f}".replace("-", "−")


def pair(values, n=2):
    return " / ".join(f"{float(v):.{n}f}".replace("-", "−") for v in values)


def ci(row):
    return f"{signed(row['mean'])} [{signed(row['low_95'])}, {signed(row['high_95'])}]"


def cost_components(resources, selections):
    results = []
    for arm in LABEL:
        archive = OUT if arm in (MATCH, IID) else STD if arm == STANDARD else OLD
        for seed in (0, 1):
            prefix = f"seed-{seed}/{arm}"
            with tarfile.open(archive/"evidence/dated"/f"seed-{seed}-{arm}.tar.gz") as source:
                records = json.load(source.extractfile(prefix+"/records.json"))
            if arm == IID:
                selection = selections[str(seed)]
                training = selection["learning_seconds"]
                facts = sum(r["facts"]["seconds"] for r in records)
                memory = selection["peak_allocated_gpu_bytes"]/1e9
            else:
                training = sum(r["day"][t] for r in records[1:]
                               for t in ("t_text","t_dreams","t_gen","t_targets","t_writer"))
                facts = records[0]["fact_base"]["seconds"] + sum(
                    r[key]["seconds"] for r in records[1:] for key in ("fact_pre","fact_night"))
                memory = max(r["peak_mem_gb"] for r in records[1:])
            whole = float(lookup(resources, arm=arm, seed=seed)["fit_gpu_hours"])
            results.append({"arm":arm,"seed":seed,"whole_fit_gpu_hours":whole,
                            "learning_gpu_hours":training/3600,"in_fit_factual_scoring_gpu_hours":facts/3600,
                            "other_fit_gpu_hours":whole-(training+facts)/3600,"peak_allocated_gpu_gb":memory})
    with (OUT/"all-cost-components.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=results[0]);writer.writeheader();writer.writerows(results)
    return {a:pair(r["learning_gpu_hours"] for r in results if r["arm"]==a) for a in LABEL}


def plots(effects, selections, output):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), sharey=True, constrained_layout=True)
    ages = (0, 1, 7, 30, 90)
    for ax, arms in zip(axes, ([DREAM, PLAIN, EVENING, ROLL], [DREAM, RES, STANDARD, MATCH]), strict=True):
        for arm in arms:
            estimates = [lookup(effects, phase=p, change_from="pre", arm=arm, subtract_arm="", metric="gold_logp")
                         for p in ages]
            ax.plot(ages, [float(e["mean"]) for e in estimates], marker="o", ms=4, lw=1.8,
                    color=COLORS[arm], label=LABEL[arm])
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xticks(ages, [str(age) for age in ages]); ax.set_xlabel("Nights since the lesson")
        ax.legend(frameon=False, fontsize=8); ax.grid(axis="y", alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Trained minus held-out gain (nats)")
    fig.savefig(output / "retention.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.8, 2.8), constrained_layout=True)
    for s, marker, color in ((0, "o", "#14618a"), (1, "s", "#b45931")):
        selected = selections[str(s)]
        v = selected["validation"]
        ax.plot([p["updates"]/6840 for p in v], [p["loss"] for p in v], marker=marker, ms=3.5,
                color=color, lw=1.5, label=f"Seed {s}")
        best = selected["best"]
        ax.scatter(best["updates"]/6840, best["loss"], marker=marker, s=80, facecolors="none", edgecolors=color)
    ax.set_xlabel("Complete passes through the pooled training set"); ax.set_ylabel("Validation loss (nats/token)")
    ax.legend(frameon=False); ax.grid(axis="y",alpha=.18); ax.spines[["top","right"]].set_visible(False)
    fig.savefig(output / "iid-validation.png", dpi=180); plt.close(fig)


def build():
    with TemporaryDirectory() as scratch:
        combined = Path(scratch) / "online.csv"
        merge_tables([OLD/"dated-by-exposure-day.csv", STD/"by-exposure-day.csv", OUT/"by-exposure-day.csv"], combined)
        paired_effects(combined, OUT/"all-chronological-effects.csv")
    merge_tables([OLD/"dated-capabilities.csv", STD/"standard-dated-capabilities.csv", OUT/"matched-dated-capabilities.csv"],
          OUT/"all-capabilities.csv")
    for name in ("source-month-losses.csv", "source-question-outcomes.csv"):
        merge_tables([OLD/("dated-"+name), STD/name, OUT/name], OUT/("all-chronological-"+name))
    resources, ends, contrasts, effects, caps, tests, banks = [rows(OUT / f) for f in (
        "all-resources.csv","endpoint-facts.csv","endpoint-paired-changes-from-base.csv","all-chronological-effects.csv",
        "all-capabilities.csv","independent-heldout-by-month.csv","endpoint-evaluation-banks.csv")]
    selections, budget = read(OUT/"iid-selection.json"), read(OUT/"budget.json")
    learning = cost_components(resources, selections)
    shared = read(OLD/"costs.json")["gpu_hours"]["180-day probe generation"]
    tuning = read(STD/"costs.json")["gpu_hours"]["pilot"]
    official_cost = {k:sum(float(r[k]) for r in resources) for k in
                     ("fit_gpu_hours","capability_gpu_hours","independent_holdout_gpu_hours")}
    official_cost["shared_probe_generation_gpu_hours"] = shared
    official_cost["total_official_gpu_hours"] = sum(official_cost.values())
    official_cost["separate_14_day_replay_tuning_gpu_hours"] = tuning
    official_cost["scope"] = "Sixteen official fits, their recorded benchmark evaluations, independent daily-window tests and one shared official probe bank. The disjoint rate sweep, original acquisition pilot and 38-day study are outside the official total."
    (OUT/"official-costs.json").write_text(json.dumps(official_cost,indent=2)+"\n")
    curves = [r for path in (OLD/"dated-summary.json", STD/"summary.json", OUT/"summary.json")
              for r in read(path)["curves"]]
    def online(arm, phase, other="", ref="pre", metric="gold_logp"):
        return lookup(effects, arm=arm, phase=phase, subtract_arm=other, metric=metric, change_from=ref)
    def between(arm, other="", split="train"):
        return lookup(contrasts, arm=arm, subtract_arm=other, split=split, metric="correct_answer_logp")
    def resource(arm, field, n=2):
        return pair((lookup(resources, arm=arm, seed=s)[field] for s in (0,1)), n)
    def relative_cost(arm, comparator):
        return sum(float(lookup(resources, arm=arm, seed=s)["fit_gpu_hours"]) for s in (0,1)) / sum(
            float(lookup(resources, arm=comparator, seed=s)["fit_gpu_hours"]) for s in (0,1))
    def facts(arm, key, split="train", scale=1, n=2):
        return pair((float(lookup(ends, arm=arm, seed=s, split=split)[key])*scale for s in (0,1)), n)
    def base_accuracy(split):
        r = lookup(ends, arm=DREAM, seed=0, split=split)
        return 100 * (float(r["accuracy"]) - float(r["gain_accuracy_from_base"]))
    matched = all(abs(float(lookup(resources, arm=MATCH, seed=s)["difference_percent"])) <=
                  budget["whole_fit_relative_tolerance"]*100 for s in (0,1))
    plots(effects, selections, OUT)
    p = Paper(OUT/"report.pdf"); p.c.setTitle("Factual memory across 180 days on GPT-2 medium")
    p.c.setSubject("Eight schedules at 355M, including compute-matched replay and a pooled offline control")
    p.start("Executive summary", "Factual memory across 180 days")
    p.p("The earlier 38-day study found similar final subject loss for standard replay and nightly dreaming. "
        "Across 180 days, the amount of historical text that replay can revisit grows with its archive. "
        "We trained GPT-2 medium on news, abstracts and Rust releases and asked whether extra replay changes factual retention when the GPU budget matches dreaming. A pooled offline model had access to the entire training set from its first update.")
    p.p(f"At a fixed {budget['replay']['ppm']/10000:.4f}% of the growing archive, replay took "
        f"<b>{resource(MATCH,'fit_gpu_hours')} L40S hours</b> for seeds 0 and 1. Dreaming took {resource(DREAM,'fit_gpu_hours')}. "
        f"{'Both fits met' if matched else 'At least one fit missed'} the prespecified 2% tolerance. "
        f"On training-document questions, replay’s final mean correct-answer log probability changed by {facts(MATCH,'gain_logp_from_base')} nats from base. "
        f"Dreaming gained {facts(DREAM,'gain_logp_from_base')} nats. Replay minus dreaming was <b>{ci(between(MATCH,DREAM))} nats</b>. "
        f"The corresponding contrast after subtracting the gain on held-out questions was {ci(between(MATCH,DREAM,'trained_minus_heldout'))} nats.")
    p.table(["Schedule", "Fit GPU-hours\nseed 0 / 1", "Trained fact gain\nfrom base, nats", "Held-out fact gain\nfrom base, nats",
             "Trained accuracy\n%, seed 0 / 1"],
            [[LABEL[a],resource(a,"fit_gpu_hours"),facts(a,"gain_logp_from_base"),facts(a,"gain_logp_from_base","holdout"),
              facts(a,"accuracy",scale=100,n=1)] for a in LABEL], [122,88,98,108,104], size=9, pad=4)
    p.p(f"The offline model’s trained-fact gain differed from dreaming by {ci(between(IID,DREAM))} nats. "
        f"Its selected checkpoints came after {pair((selections[str(s)]['best']['updates']/6840 for s in (0,1)),1)} passes. "
        f"The pretrained model answered {base_accuracy('train'):.1f}% of training-document questions correctly. "
        f"The pooled checkpoints answered {facts(IID,'accuracy',scale=100,n=1)}% correctly, against a 25% chance level.")
    p.p(f"Ninety nights after a lesson, matched replay retained a larger trained-minus-held-out gain than dreaming by {ci(online(MATCH,'90',DREAM))} nats. This compares each method with its own pre-lesson predictions and allows earlier passages to be sampled again.")
    p.cap("All endpoint contrasts use 180 paired dates. Brackets give 95% date-bootstrap intervals with both seeds kept together. The estimates describe variation across these dates.")
    p.end("Endpoint item scores · paired changes from base · per-seed resources")

    p.start("Exposure and retention", "What survived after a lesson?")
    p.p("Each date contributed 20 training-passage questions and 20 source-matched held-out questions. For each set, measure the change from immediately before the lesson and subtract the held-out change from the trained change. Higher values indicate a larger advantage specific to the passages used in training.")
    p.img(OUT/"retention.png",245)
    p.cap("Each point averages both seeds. The five ages cover 180, 179, 173, 150 and 90 lessons. The time axis is logarithmic after night 1. Replay can revisit earlier lessons throughout these intervals.")
    p.table(["Online schedule","Pre-exposure gain¹","Lesson gain²","Age 90²","Endpoint²"],
            [[LABEL[a],pair([next(r["metrics"]["from_base_logp"] for r in curves if r["arm"]==a and r["seed"]==s and r["phase"]=="pre" and r["split"]=="train") for s in (0,1)]),
              *[pair(online(a,k)[f"seed_{s}"] for s in (0,1)) for k in ("0","90","endpoint")]] for a in ONLINE],
            [137,104,94,91,94], size=9, pad=3)
    p.cap("¹ Trained questions, pre-lesson minus pretrained log probability.  ² Trained minus held-out gain since pre-lesson. Values are nats and give seeds 0 / 1. The endpoint includes every lesson at ages 0–179.")
    best_age90 = max(ONLINE, key=lambda a: float(online(a,"90")["mean"]))
    p.p(f"{LABEL[best_age90]} had the largest mean trained-minus-held-out gain at age 90 ({ci(online(best_age90,'90'))} nats). "
        f"For matched replay minus dreaming, the lesson contrast was {ci(online(MATCH,'0',DREAM))} nats. "
        f"At age 90 it was {ci(online(MATCH,'90',DREAM))}, and on the last night it was {ci(online(MATCH,'endpoint',DREAM))}. "
        "The pooled schedule has no time before exposure to a particular date’s training pool.")
    p.end("Online by-exposure-day tables · all chronological effects · native nightly factual scores")

    p.start("Resource accounting", "How much work did each method use?")
    p.p("The target is the time each nightly dreamer occupied one L40S across all 180 dates. It includes the fit, in-place factual scoring and recovery writes. Separately dispatched benchmark and independent passage-test jobs have their own measured GPU time.")
    p.table(["Schedule","Updates per fit\nseed 0 / 1","Physical targets\nmillions, 0 / 1","Past or pooled text¹\nMB","Fit hours\n0 / 1","Other GPU-h²\n0 / 1"],
            [[LABEL[a],resource(a,"optimizer_updates",0),
              pair(float(lookup(resources,arm=a,seed=s)["physical_target_tokens"])/1e6 for s in (0,1)),
              f"{float(lookup(resources,arm=a,seed=0)['stored_passage_bytes'])/1e6:.2f}",
              resource(a,"fit_gpu_hours"),pair(sum(float(lookup(resources,arm=a,seed=s)[key]) for key in
                                    ("capability_gpu_hours","independent_holdout_gpu_hours")) for s in (0,1))]
             for a in LABEL], [121,85,92,75,66,81], size=8.5,pad=4)
    p.cap("¹ Peak reusable text and stored passage IDs. Pooled IID counts its full training pool. Model, teacher and optimizer storage are separate.  ² Frozen capability scoring and the independent endpoint test. Isolated HumanEval grading ran on CPUs.")
    p.head("Where the extra replay went")
    b=budget["replay"]
    p.p(f"A 14-day pilot selected 0.2% replay. Timing from both 180-day replay runs set the larger fraction. Each replay fit made 6,840 updates, one per fresh batch. Dreaming made three passes over each day’s fresh text. Historical replay draws increased from 751,854 to {b['historical_draws']:,}. The last arrival mixed 16 fresh passages with {b['final_update_historical']} earlier ones, compared with 219 at 0.2%.")
    p.p("All passages in an update have equal weight. Large batches split into smaller batches containing both sources. Repeated fresh rows share their original weight. "
        f"Training, generation and teacher computation took {learning[DREAM]} GPU-hours for dreaming, {learning[STANDARD]} for pilot-selected replay and {learning[MATCH]} for matched replay.")
    p.p(f"The pilot-selected fraction used {100*relative_cost(STANDARD,DREAM):.1f}% of dreaming’s GPU time. "
        f"Compared with that 0.2% fraction, the extra replay changed final trained-question improvement by "
        f"{ci(between(MATCH,STANDARD))} nats and the age-90 trained-minus-held-out gain by {ci(online(MATCH,'90',STANDARD))} nats.")
    p.cap(f"Replay deviations from same-seed dreaming were {resource(MATCH,'difference_percent')}%. The sixteen fits used {official_cost['fit_gpu_hours']:.2f} GPU-hours. The shared question bank cost {shared:.2f} once. Including external tests, the official total was {official_cost['total_official_gpu_hours']:.2f} GPU-hours. The separate replay-fraction pilot cost {tuning:.2f}.")
    p.end("Locked timing model · per-night batch audit · worker, benchmark and testing receipts")

    p.start("Offline control", "When did pooled training stop?")
    p.p("The offline learner shuffles every training window from all 180 dates before each epoch. A half epoch contains 3,420 optimizer updates of 16 passages. Each check averages the three sources’ validation losses with equal weights. Two successive checks above the best loss permit an early stop. The reported endpoint restores the checkpoint with the lowest observed validation loss.")
    p.img(OUT/"iid-validation.png",195)
    p.cap("Open markers show the selected checkpoints. Validation uses 576 monthly windows from separate document families. The independent passage test uses the 5,760 daily holdouts.")
    p.table(["Seed","Reason","Epochs run","Epoch selected","Best validation\nnats/token","Fit hours /\nbudget","Test windows\nseen in fit"],
            [[s, {"validation":"Validation rose","allocation_budget":"GPU budget"}[selections[str(s)]["reason"]],
              f"{selections[str(s)]['epochs_spent']:.2f}", f"{selections[str(s)]['best']['updates']/6840:.2f}",
              f"{selections[str(s)]['best']['loss']:.4f}",
              pair([lookup(resources,arm=IID,seed=s)["fit_gpu_hours"],budget["whole_fit_hours"][str(s)]]),"0"]
             for s in (0,1)], [33,100,70,76,85,82,74],size=9)
    p.p("The first shuffled epoch covered all 109,440 training passages at both seeds. "
        f"The pooled-minus-matched-replay contrast on trained questions was {ci(between(IID,MATCH))} nats. "
        "The two schedules differ both in data order and in when earlier and later material is available.")
    p.end("IID allocation rule · validation trajectory · pooled per-item scores and checkpoint indices")

    p.start("Generalization", "Unseen text and external benchmarks")
    p.p("Every model was tested on the same 5,760 unseen daily passages after training. The three source columns give per-token loss at the selected endpoint in nats. The WikiText column gives the change from the model before training. Lower values favor the model in all four columns.")
    p.table(["Schedule","VOA news","Europe PMC","Rust","WikiText change"],
            [[LABEL[a],*[pair(lookup(tests,arm=a,seed=s,month="all",source=source)["ce"] for s in (0,1)) for
                         source in ("news","science","code")],
              pair(lookup(banks,arm=a,seed=s,bank="web")["delta_ce"] for s in (0,1))] for a in LABEL],
            [145,93,95,91,96],size=9,pad=3)
    def endpoint_cap(a,s,t):
        n = selections[str(s)]["selected_index"] if a == IID else 180
        return lookup(caps,arm=a,seed=s,task=t,night=n,coverage="all")
    first = [endpoint_cap(DREAM,0,t) for t in ("hellaswag","pubmedqa","humaneval")]
    p.head("Correct answers at the endpoint")
    p.table(["Schedule",*[f"{name} / {int(r['items']):,}" for name,r in zip(("HellaSwag","PubMedQA","HumanEval"),first)]],
            [["Pretrained",*[r["base_correct"] for r in first]]]+[[LABEL[a],
              *[pair((endpoint_cap(a,s,t)["correct"] for s in (0,1)),0) for t in ("hellaswag","pubmedqa","humaneval")]]
              for a in LABEL],[145,145,120,110],size=9,pad=3)
    hellaswag = []
    for s in (0, 1):
        score = endpoint_cap(MATCH, s, "hellaswag")
        delta, low, high = (signed(100*float(score[k])) for k in ("delta", "delta_low", "delta_high"))
        hellaswag.append(f"{delta} [{low}, {high}]")
    p.p(f"Matched replay changed HellaSwag accuracy from base by {hellaswag[0]} percentage points at seed 0 "
        f"and {hellaswag[1]} at seed 1. The brackets give 95% intervals over paired questions.")
    p.cap("Entries give seeds 0 / 1. The accompanying all-capabilities table contains each observed milestone, paired changes from base, item counts, 95% intervals and separate requested-shot and reduced-shot results. HumanEval used greedy decoding and isolation for generated code.")
    p.end("Independent per-window scores · endpoint evaluation banks · all capability results")

    p.start("Methods and terms", "What the comparisons measure")
    p.img(OLD/"dated-timeline.png",183)
    p.p("The stream covers January 1 through June 28, 2024. Each day contributes 608 training and 32 test passages. Each passage predicts 256 tokens. Rust supplies 91.5% of training windows, VOA supplies 6,080 windows and Europe PMC supplies 3,257. Earlier material can recur in a new release. Across training, 20.5% of windows share at least 32 consecutive tokens with an earlier date. No protected partitions shared a 32-token span in the audit.")
    p.p("An offline Qwen model wrote questions from the actual windows. Each 3,600-question split contained 1,501 Rust, 1,297 VOA and 802 abstract questions. GPT-2 normalized the likelihoods of the four complete answer strings. "
        f"The pretrained model answered {base_accuracy('train'):.1f}% of trained and {base_accuracy('holdout'):.1f}% of held-out questions correctly. Uniform guesses average 25%. "
        "The December pilot’s trained-minus-held-out acquisition was 2.97 nats [2.21, 3.82]. A stratified review of 36 official items flagged 14 for scope, wording or incomplete visible support. All 7,200 stayed in the comparison.")
    p.head("Glossary")
    p.table(["Term","Meaning in this study"],[
        ["Lesson and age","One UTC date of training. Age counts subsequent nights after that date."],
        ["Ordinary nightly","Three shuffled passes over the day’s fresh training passages."],
        ["Nightly dreaming","The learner trains on the day’s text and on synthetic continuations with targets supplied by a pre-update teacher."],
        ["Evening with dreams","Read each arrival once, then reread it twice in the evening and train on dreams."],
        ["Rolling rereading","Revisit real passages from the last two days and use a moving teacher with a 776-update time constant."],
        ["Reservoir and mixed replay","The reservoir holds up to 4,096 past passages and has historical-only steps. Mixed replay samples the whole growing archive within each fresh update."],
        ["Pooled IID","Offline, globally shuffled epochs over the complete training partition. Each window occurs once per completed epoch."],
        ["Forward transfer and retention","Forward transfer measures pre-lesson improvement over base. Retention measures earlier lessons at later checkpoints."]],
            [140,380],size=8.7,left=(0,1),pad=3)
    p.end("Frozen manifests · pilot gate · independent corpus audit · stratified question review")
    p.c.save()


if __name__ == "__main__":
    build()

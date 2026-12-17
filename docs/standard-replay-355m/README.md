# Standard replay at 355M

Git LFS holds the per-question Parquet files and compressed daily records in [the dated evidence directory](evidence/dated/). For full verification and historical report rebuilds, [restore the original audit files](../../ARTIFACTS.md#restoring-the-original-audit-files) first.

The disjoint December pilot selected **0.2% of all previously arrived passages per new batch**. Both 38-day reruns finished within 0.004 nats/token of nightly dreaming. On the 180-day stream standard replay acquired less factual information during each lesson, then exceeded dreaming on the held-out-adjusted gain 90 nights later. Dreaming still assigned more probability to the correct answers at the final checkpoint. The comparison uses two training seeds. [Six-page report](report.pdf) · [Pilot measurements](selection.json) · [Acquisition and retention curves](factual-retention.png)

Each arrival brings 16 new training passages. If `H` passages have already arrived and `f` is the selected historical fraction, sample `ceil(f × H)` of those passages uniformly without replacement. Take one Adam step on the combined token loss of the fresh and sampled passages. Then admit the 16 new passages to history. The next arrival can draw from them, including on the same date. Training-only global row IDs identify the complete archive. The first update has an empty archive.

After `N` arrivals the archive holds `16N` passages and the model has taken `N` optimizer steps. The total number of historical presentations is the sum of `ceil(16fi)` for `i = 0 … N−1`, approximately `8fN(N−1)`. Keeping the fraction fixed therefore makes total replay work grow quadratically with stream length.

Gradient accumulation keeps every physical batch mixed after that first update. Each physical batch holds at most 17 passages, and each selected passage has unit total weight in the optimizer batch. When a large historical sample needs more than 16 physical batches, a fresh passage can be evaluated several times. Its loss weight is divided over those passes. The resource tables count effective and physically processed tokens separately. [Sampling schedule](../../src/dreaming_transformer/schedule.py) · [Mixed optimizer update](../../src/dreaming_transformer/trainer.py) · [Physical batch partition](../../src/dreaming_transformer/standard_replay.py)

## Pilot selection

The December 1–14, 2023 pilot compares historical fractions of 0.0125%, 0.05%, 0.2% and 0.8% at seeds 0 and 1. The decision uses the final next-token loss on all 448 daily holdout windows, with equal weights for Rust, VOA and Europe PMC, then equal weights for the two seeds. The smaller fraction wins an exact tie. The pilot uses the earlier frozen December corpus and question bank. Selection uses only the holdout text. [Pilot rule](../../scripts/exp345/standard_campaign.py) · [Frozen December stream](../experiment345-355m/inputs/pilot-stream.json)

Both seeds selected **0.2%**. The source means used 259 Rust, 129 VOA and 60 abstract holdouts. Relative to 0.05%, the selected fraction improved Rust by 0.027 nats/token and increased losses on VOA and abstracts by 0.003 and 0.005. The eight unrounded measurements and their training-record checksums were locked before any official fit started. [Selection receipt](selection.json)

| Historical fraction | Seed 0 loss | Seed 1 loss | Mean loss |
|---|---:|---:|---:|
| 0.0125% | 2.43909 | 2.43638 | 2.43774 |
| 0.05% | 2.43694 | 2.42995 | 2.43344 |
| 0.2% | **2.42865** | **2.42583** | **2.42724** |
| 0.8% | 2.47776 | 2.47531 | 2.47653 |

The independent audit reproduced all 4,256 optimizer batches across the eight pilot fits. A separate process exited after night 2 at seed 1 and reloaded its optimizer and reconstructed archive. On night 3 it reproduced all 38 losses and gradient norms, all nine evaluation-bank losses and all 160 factual scores. [Pilot samples, tokens and time](pilot-runs.csv) · [Pilot evidence archives](evidence/pilot/archives.json) · [Recovery comparison](restart.json)

## 38-day results

Standard replay and nightly dreaming ended within 0.004 nats/token of one another at each seed on the same five held-out subject banks. Dutch stopped arriving after night 20. Over the next 18 nights standard replay improved on unseen Dutch by another 0.109 and 0.108 nats, while nightly dreaming lost 0.204 and 0.182 nats. During that gap the replay learners drew older Dutch passages 3,824 and 3,850 times, covering 2,065 and 2,058 distinct training windows. Standard replay learned less during the first teaching phase and produced somewhat more general-English drift. Paired entries below give seeds 0 and 1. [Daily losses](core-losses.csv) · [Per-subject losses](core-subjects.csv) · [Archived comparison schedules](../experiment345-355m/conditions.csv)

| Schedule | First-phase gain ↑ | Day-38 loss ↓ | Dutch loss change, nights 20–38 ↓ | WikiText loss change ↓ |
|---|---:|---:|---:|---:|
| Standard replay | 0.688 / 0.705 | 2.8998 / 2.9029 | −0.109 / −0.108 | +0.125 / +0.118 |
| Nightly dreaming | 0.799 / 0.774 | 2.9033 / 2.9009 | +0.204 / +0.182 | +0.095 / +0.089 |
| Earlier 4,096-passage reservoir | 2.221 / 2.187 | 5.4959 / 5.5012 | +2.784 / +2.810 | +2.993 / +3.140 |

Each standard fit took 0.319 L40S GPU-hours. It used 1,444 optimizer steps, 23,104 fresh passages and 34,057 historical passages, with 14,633,216 target tokens processed. The final update contained 16 fresh and 47 historical passages. Each seed used 4,087 physical batches. The first contained the initial arrival, and the other 4,086 contained both fresh and historical passages. At seed 0 the earlier time-matched uniform replay and Replay on Demand scored 4.1114 and 3.1285 on the same incoming passage order. [Training counts and costs](core-runs.csv) · [Mixed batches by night](core-batches.csv) · [Native histories](evidence/core/archives.json) · [Earlier replay results](../experiment1-355m/results.json)

## 180-day factual results

Each day supplied 20 questions from training passages and 20 from date- and source-matched held-out documents. For each lesson, we subtracted the held-out change in correct-answer log probability from the trained change, both measured from just before that lesson. The first three numeric columns use that measure. Age 90 includes the first 90 lessons. The final night includes all 180 lessons, at ages 0–179. Values are nats and give seeds 0 / 1. [Frozen stream](../experiment345-355m/inputs/dated-stream.json) · [Frozen probe bank](../experiment345-355m/inputs/dated-probes.json) · [Per-date and per-age measurements (external)](../../ARTIFACTS.md#restoring-the-original-audit-files) (`by-exposure-day.csv`)

| Schedule | End of lesson | Age 90 | Final night | Final trained score minus pretrained |
|---|---:|---:|---:|---:|
| Standard replay | 0.620 / 0.619 | 1.768 / 1.810 | 1.387 / 1.388 | +1.251 / +1.224 |
| Nightly dreaming | 2.282 / 2.318 | 1.084 / 1.134 | 1.196 / 1.230 | +2.113 / +2.132 |
| Ordinary nightly training | 2.685 / 2.615 | 1.296 / 1.442 | 1.188 / 1.298 | +0.821 / +0.931 |
| Earlier 4,096-passage reservoir | 3.302 / 3.177 | 2.005 / 1.861 | 1.881 / 1.890 | −2.134 / −3.297 |

Compared with dreaming, standard replay acquired 1.681 fewer nats during the lesson (95% paired interval 1.570 to 1.794 fewer). At age 90 it retained or relearned 0.680 more nats (0.422 to 0.940 more). Across all lessons on the final night the difference was +0.174 nats (−0.042 to +0.398). The earlier reservoir shows why the reference point matters. It gained 0.498 nats more than standard replay by the final night on the held-out-adjusted measure, but its pre-lesson scores on trained questions already averaged 5.587 and 5.988 nats below pretrained. Standard replay began those lessons 0.537 and 0.499 nats above pretrained. Intervals use 20,000 paired resamples of whole dates with both seeds kept together. [Paired differences and 95% intervals](paired-factual-effects.csv) · [Earlier controls](../experiment345-355m/dated-summary.json)

At the final checkpoint, standard replay’s mean log probability of the correct answer on trained questions was −8.796 / −8.823, compared with −10.047 for the pretrained model. Accuracy was 890/3,600 (24.72%) and 887/3,600 (24.64%). The pretrained model answered 795/3,600 (22.08%) correctly and random choice would average 25%. On questions from held-out documents the final log-probability change from base was −0.297 / −0.296. Rust supplied 91.5% of training windows and 41.7% of questions. The original score-blind audit flagged wording, scope or supporting-evidence issues in 14 of 36 sampled official questions. [Absolute scores and forward transfer](summary.json) · [Outcomes by source](source-question-outcomes.csv) · [Question review](../experiment345-355m/inputs/dated-question-review.json)

On the 5,760 official text holdouts, the selected fraction scored 2.597 and 2.611 nats/token with equal weights for the three sources. Those holdouts included 3,504 Rust windows, 1,459 news windows and 797 abstract windows. The final general-English WikiText loss rose 0.674 / 0.707 nats/token from base. [Losses by source, month and night (external)](../../ARTIFACTS.md#restoring-the-original-audit-files) (`source-month-losses.csv`) · [Full held-out text measurements](verified-delivery.json) · [Long-run measurements](dated-runs.csv)

## Capabilities, compute and verification

Both seeds completed all six 30-night milestones on the same frozen benchmark items. At night 180 the following counts were correct. HellaSwag uses length-normalized accuracy, PubMedQA uses the labeled set, and HumanEval uses one greedy completion per problem. [All checkpoint changes and paired 95% intervals](standard-dated-capabilities.csv) · [Per-item benchmark answers and isolated grades](evidence/capabilities/archives.json)

| Benchmark | Pretrained | Standard replay, seed 0 | Standard replay, seed 1 |
|---|---:|---:|---:|
| HellaSwag | 3,949 / 10,042 | 4,047 / 10,042 | 4,122 / 10,042 |
| PubMedQA | 275 / 500 | 263 / 500 | 258 / 500 |
| HumanEval | 0 / 164 | 2 / 164 | 0 / 164 |

Each 180-day fit used 6,840 optimizer updates, 109,440 fresh passages, 751,854 historical draws and 220,491,264 target tokens. Its final update mixed 16 fresh passages with 219 historical ones, and its token archive occupied 107.29 MiB. This was 95.8% of the earlier reservoir’s historical presentations. The earlier control capped storage at 4,096 passages, presented fresh passages three times and took 69,566 optimizer steps. The two designs change replay timing, storage and fresh presentations together. [Nightly batch composition](dated-batches.csv) · [Earlier resource counts](../experiment345-355m/dated-resources.csv)

The follow-up consumed **9.716 L40S GPU-hours**. The eight pilot fits used 0.833, the restart check 0.033, the short fits 0.637, the long fits 7.753 and milestone evaluation 0.459. The long fits took 3.880 / 3.873 GPU-hours per seed, compared with 5.445 / 5.429 for the earlier reservoir and 5.387 / 5.396 for nightly dreaming. The isolated CPU graders used another 0.0174 hours of elapsed runner time. [Measured costs](costs.json) · [Benchmark costs by milestone](capability-costs.csv)

The independent batch audit reconstructed all 16,568 official optimizer updates and checked 115,990 physical batches. Only the first arrival in each fit had an empty archive. Every subsequent physical batch contained both populations, and each fresh passage appeared once in its arrival update. The returned evidence includes 1,303,200 nightly factual scores plus 14,400 base and 14,400 pre-exposure scores. Recomputing the correct-answer log probabilities from all four options agreed within 1.43 × 10⁻¹⁴ nats. All 128,472 benchmark item scores, 1,968 isolated HumanEval grades and twelve milestone weight hashes matched the frozen item and checkpoint inventories. Across 36 reloaded English-bank losses the largest absolute difference from training was 0.00244 nats/token. [Verification receipt](verified-delivery.json) · [Native training and factual scores](evidence/dated/archives.json) · [Short checkpoints](core-weights.csv) · [Long checkpoints](dated-weights.csv) · [Reload checks](standard-dated-reload-validation.csv)

## Reproducing the study

The training release is `244fe04`. The campaign script runs the eight trials, checks a real optimizer restart, locks the fraction, launches two 38-day and two 180-day controls and evaluates the twelve 30-night milestones. All fits use the project’s pinned GPT-2 medium checkpoint `6dcaa7a952f72f9298047fd5137cd6e4f05f41da`, the Colab profile, and learning rate `3e-5`. Frozen streams, factual questions, benchmark prompts and earlier comparison runs are shared with Experiments 3–5. The short stream at seed 0 also supplies the comparison with the earlier time-matched uniform replay and Replay on Demand. Both used the same incoming passages. [Original evidence and manifests](../experiment345-355m/README.md) · [Earlier replay study](../experiment1-355m/report.pdf)

The cluster study root is `/data/dreaming-gpt2-exp345`. The new runs are under `runs/standard-pilot`, `runs/standard-restart`, `runs/standard-core` and `runs/standard-dated`. The retained-weights tables contain paths relative to that root. The following commands use `STUDY` for its absolute path. Use the project’s pinned training image and frozen evaluation environment for the corresponding stages.

```bash
python scripts/exp345/standard_campaign.py
python scripts/exp345/fact_results.py "$STUDY" standard-dated
python scripts/exp345/capability_results.py "$STUDY" "$STUDY/results/standard-replay" standard-dated
for stage in pilot restart core dated capabilities; do
    python scripts/exp345/standard_results.py "$STUDY" "$stage"
done
python scripts/exp345/standard_delivery.py docs/standard-replay-355m docs/experiment345-355m
python scripts/exp345/standard_report.py docs/standard-replay-355m docs/experiment345-355m
```

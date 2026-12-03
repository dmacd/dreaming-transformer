# Dreaming through 38 days of changing subjects

Suppose a language model spends a week learning to predict German text and then moves on to Dutch and biomedical abstracts. How much German does it remember afterward? Experiment 1 trains five copies of OLMo 2 7B through the same sequence of subjects. One learns only from the day's reading. Four also practice predicting passages they generate themselves. Comparing those four tells us whether it matters *when* the model dreams and which version of the model teaches it.

Each condition runs twice, with seeds 0 and 1. Within each seed, every model starts from the same pretrained weights and receives the same 608 training passages each day. Each passage supplies 256 next-token predictions. We measure learning on separate passages from the same sources, and track general English to see what happens to a skill the model already had. [Experiment specification](Dreaming_Transformers_8B_Specification.pdf)

**Experiment 1 finished on November 29, 2026 at 4:09 p.m. Pacific.** After 18 days without fresh Dutch, nightly dreaming preserved 86.3% and 88.8% of the improvement over the pretrained model. Ordinary training lost its entire gain and ended below pretrained performance in both repeats. Across the five subjects, dreaming also reduced average forgetting and protected general English. [Final two-seed science report](experiment1-final-report.pdf) · [All nightly measurements](experiment1-final-measurements.csv) · [Full numerical tables](experiment1-final-tables.txt)

![Dutch loss in each repeat from night 14 to night 38. Shading marks the six days with Dutch. Nightly dreaming and evening review stay below the pretrained loss during the following 18 days, while ordinary training rises above it.](experiment1-final-dutch-retention.png)

## Which smaller-model findings held up?

| Comparison | Smaller-model reference | 7B seed 0 | 7B seed 1 |
| --- | --- | ---: | ---: |
| Ordinary training's forgetting divided by nightly dreaming's | 3.93× at 124M, 5.05× at 355M | 7.99× | 9.68× |
| Ordinary training's general English deterioration divided by nightly dreaming's | 2.71× at 124M, 3.67× at 355M | 3.55× | 3.46× |
| Gain usable by evening after one daytime pass and two evening passes, relative to learning at night | 99.1% at 355M | 101.0% | 93.8% |
| Extra loss from closely spaced repeats at the first teaching endpoints | +0.026 at 124M, +0.163 at 355M | +0.467 | +0.507 |
| Extra loss from the moving-teacher schedule at the same endpoints | +0.051 at 124M, +0.301 at 355M | +0.692 | +0.651 |

The planned protection target was at least twofold on both forgetting and English deterioration. Evening review also met its 90% first-day gain target and finished within 0.020 nats on each of initial learning, forgetting and final English. Its largest difference was 0.0055 nats in seed 0 and 0.0073 in seed 1. The moving teacher kept English close to the nightly result while learning the five subjects substantially less well. The numbers describe two repeats on one subject order. Model family, tokenizer, learning rate and Dutch source also changed across scales. [Historical results in Appendix A, Table 6](Dreaming_Transformers_8B_Specification.pdf)

The absolute saving in average forgetting was 0.129 and 0.136 nats per token at 7B, compared with 0.199 at 124M and 0.166 at 355M. Nightly dreaming used 121.6 GPU-hours per 38 days on average, versus 39.5 for ordinary training. The 38-day comparison included no equal-compute historical replay condition. [Nightly and per-run measurements](experiment1-final-measurements.csv)

One finding changed direction. Measured from just before to just after each subject’s first lessons, ordinary training improved more at 355M (0.968 nats versus 0.775 with nightly dreams). At 7B, nightly dreaming improved more (0.155 nats versus 0.077 for ordinary training). These values measure how much the lessons taught each model given what it already knew on arrival. [Smaller-model measurements](Dreaming_Transformers_8B_Specification.pdf) · [7B measurements](experiment1-final-tables.txt)

In the CSV, night 0 is each model's pretrained baseline. Columns beginning with `ce_` give the eight held-out prediction losses in nats per token. The five passage-count columns count unique passages supplied to training after the daily split, each seen three times. The `gain_` columns measure improvement since dawn on the day's subjects, weighted by each subject's share of the incoming text. Full job GPU-hours appear once on night 38. [Nightly data](experiment1-final-measurements.csv)

The following sections preserve the observations made during the first seed. [First complete seed](experiment1-seed0-report.pdf) · [November 25 interim report](experiment1-science-report.pdf)

## Three complete schedules in the first seed

**Nightly dreaming did the best job of learning the new subjects and remembering them.** Moving practice into the day and repeating each batch soon after it arrived changed the outcome. That model could predict a passage much better on its third reading, but what it learned often failed to carry over to unseen passages. After 38 days it finished behind both nightly dreaming and ordinary training on the five-subject average. It still protected general English better than ordinary training did.

| Seed 0, complete 38-day runs | Nightly dreaming | Daytime repeats | Ordinary training |
| --- | ---: | ---: | ---: |
| Mean loss at the first teaching endpoints | 2.1632 | 2.6302 | 2.4022 |
| Mean loss on those subjects on day 38 | **2.1816** | 2.6613 | 2.5495 |
| Mean forgetting between those measurements | 0.0184 | 0.0311 | 0.1473 |
| Rise in general English loss from pretrained | 0.0882 | 0.1477 | 0.3132 |
| Full run on eight L40S GPUs, GPU-hours | 121.54 | 125.95 | 39.54 |

Loss is measured in nats per predicted token, with lower values indicating better prediction. The small 0.0311 forgetting score for daytime repeats starts from a much weaker end-of-lesson score. Its final Dutch loss was 0.3807 worse than pretrained. Nightly dreaming finished 0.3464 better than pretrained on the same Dutch passages. In the last three days the models received German again. The daytime model’s German loss rose by 0.4716, while the nightly model improved by 0.0192 and ordinary training improved by 0.1286.

![Dutch and German loss over 38 days in all three completed conditions, with the arrival of real text from each language shaded.](experiment1-seed0-language-retention.png)

Shading marks the days when the model read real passages in that language. All three curves score the same unseen passages each night. The fourth condition ran each batch once during the day and moves its two repeats to shuffled evening passes. The amount of real and generated practice is the same as in the other dreaming conditions. [Daytime-repeat measurements](experiment1-seed0-daytime-repeats.csv) · [Nightly dreaming and ordinary measurements](experiment1-seed0-nightly-vs-ordinary.csv)

## What the first 38-day comparison found

**Nightly dreaming helped the first model remember Dutch after the lessons stopped.** The pilot showed that the model could learn from these Dutch articles in a day. The longer test asked what would survive 18 days of reading other things. Two copies read exactly the same real passages three times each. By the end of the Dutch lessons, both predicted unseen Dutch articles better than the pretrained model. Eighteen days later, the copy that dreamed still had **86% of its improvement**. The copy that practiced only the real text had lost its entire improvement and now predicted Dutch worse than it had before the experiment.

We measured how surprising each next token was to the model. The unit is a nat per token, and lower loss means better predictions. Both copies started at 2.7549 on Dutch. Across the six days that supplied Dutch, loss fell by 0.5352 with dreaming and 0.5025 with ordinary training. Much of the gap visible at the end of the lessons was already present when the lessons began. The following 18 days give a cleaner measure of forgetting because neither copy received another real Dutch passage.

| Seed 0 measurement | Nightly dreaming | Ordinary training |
| --- | ---: | ---: |
| Dutch loss at the end of its lessons, day 20 | 2.3535 | 2.6241 |
| Dutch loss after 18 days without Dutch, day 38 | 2.4085 | 2.9709 |
| Rise in Dutch loss during those 18 days | **0.0551** | **0.3468** |
| Mean rise from each of five subjects’ first teaching endpoint to day 38 | 0.0184 | 0.1473 |
| Rise in general English loss from pretrained to day 38 | 0.0882 | 0.3132 |
| GPU-hours for the complete run on eight L40S GPUs | 121.54 | 39.54 |

At the end, the dreaming copy predicted the held-out text better on all eight evaluation sets. The five-subject average includes subjects that returned later, which is why the uninterrupted Dutch gap is especially informative. The benefit took **3.07 times as much GPU time**. The other three conditions use the same allowance of dream practice and change when the learner practices or how the teacher is updated. The second seed subsequently reproduced the retention benefit.

![Training subjects across 38 days and changes in prediction loss for code, general English, German and Dutch under nightly dreaming and ordinary training.](experiment1-seed0-nightly-vs-ordinary.png)

The strip shows which real passages arrived on each day. The curves below it show the change from the pretrained model on the same unseen passages each night. The shared zero line marks pretrained performance. [All 38 nights for both copies and all eight evaluation sets](experiment1-seed0-nightly-vs-ordinary.csv) · [November 24 interim report on the four predictions and expected completion dates](experiment1-interim-2026-11-24.pdf)

## What happened when code practice moved into the day

The third copy of the model saw the same 3,648 Python passages over the first six days and had the same daily dream allowance as the nightly model. It practiced each batch when it arrived, then again two and four arrivals later. By the third reading it predicted the training passages much better than on the first. Yet on unseen Python passages its loss typically rose during the day. After 29 of the 38 batches had arrived, loss averaged 0.201 nats worse than that morning. By evening the average difference was only 0.017 worse. General English stayed within 0.001 nats of the morning score on average at all three daytime checks.

The fourth copy read each batch once as it arrived and saved the other two readings for shuffled passes in the evening. By the time 29 batches had arrived, this copy predicted unseen code better than it had that morning on all six days, by 0.0234 nats on average. The copy that repeated each batch soon after it arrived was 0.2005 worse at the same point. Both used 19.59 GPU-hours over the six days, including evaluation.

| After six days of Python, seed 0 | Loss on unseen Python | GPU-hours |
| --- | ---: | ---: |
| Single daytime pass, shuffled evening review | 1.8647 | 19.59 |
| Nightly dreaming | 1.8667 | 19.00 |
| Closely spaced daytime repeats | 1.9451 | 19.59 |
| Ordinary training | 2.1334 | 6.06 |

All four started at 1.8441. Every schedule ended the six days worse than pretrained on these Python passages. Evening review finished just 0.0020 nats ahead of nightly dreaming, and the two entered the German phase within 0.0002 nats of each other on unseen German. Python supplies one of the five subject scores in the planned test of evening review.

![Over six Python days, unseen code loss rises within the day with closely spaced repeats and falls with a single daytime pass. Evening review and nightly dreaming nearly overlap at each day's end. The lower panel tracks general English.](experiment1-seed0-first-code-phase.png)

The two daytime curves connect measurements after 10, 19 and 29 batches arrived and after the final dream block. The nightly dreaming and ordinary training markers show the scores after each night's practice. [Underlying measurements for all four conditions](experiment1-seed0-first-code-phase.csv)

### The first switch to German

All three dreaming models entered the German lessons within 0.0011 nats of each other on unseen German. After six lessons, evening review and nightly dreaming had improved by almost the same amount. Closely spaced repeats made the model worse at German than it was before the lessons. The two daytime schedules used almost exactly the same GPU time.

| After the same six German days, seed 0 | Nightly dreaming | Evening review | Closely spaced repeats | Ordinary training |
| --- | ---: | ---: | ---: | ---: |
| Unseen German loss before the lessons | 2.3028 | 2.3029 | 2.3038 | 2.3575 |
| Unseen German loss after the lessons | 2.1264 | **2.1220** | 2.6788 | 2.3180 |
| Change during the lessons, negative means improvement | −0.1763 | −0.1809 | +0.3750 | −0.0395 |
| Change on earlier Python passages, without fresh Python | +0.0083 | +0.0099 | −0.0488 | +0.0617 |
| GPU-hours for six days including evaluation | 19.03 | 19.69 | 19.69 | 6.06 |

When 29 of the 38 batches had arrived, the single-pass model predicted unseen German 0.0874 nats better than it had that morning, averaged over six days. It finished the evenings 0.0302 better than the mornings. With closely spaced repeats, the first ten batches also helped, by 0.0881 on average. By evening the model was 0.0625 worse, even as it got better at predicting the passages it actually practiced.

At the end of day 12, the first two subject endpoints, Python and German, put evening review 0.0032 nats ahead of nightly dreaming on average. On the first day of each of those two subjects, evening review achieved 91.2% of nightly dreaming’s average overnight gain by evening. The planned tests cover five subject endpoints and four first days respectively. General English loss after day 12 was 2.2752 with evening review and 2.2768 with nightly dreaming. [Evening-review nightly measurements](experiment1-seed0-evening-review.csv) · [Closely spaced repeat measurements](experiment1-seed0-daytime-repeats.csv)

### How much Dutch was available to remember

Evening review finished its Dutch lessons slightly ahead of nightly dreaming. Both had received the same 2,738 distinct Dutch passages, each presented three times. Evening review began the lessons with worse Dutch and made a larger improvement from its own starting point, **0.5876** compared with **0.5352** for nightly dreaming. Closely spaced repeats improved by only **0.0195** and finished the lessons worse than pretrained.

| Seed 0, unseen Dutch loss | Nightly dreaming | Evening review | Closely spaced repeats | Ordinary training |
| --- | ---: | ---: | ---: | ---: |
| Shared pretrained score | 2.7549 | 2.7549 | 2.7549 | 2.7549 |
| Before the first Dutch lesson, day 14 | 2.8886 | 2.9236 | 3.0543 | 3.1266 |
| After the last Dutch lesson, day 20 | 2.3535 | 2.3360 | 3.0348 | 2.6241 |
| After 4 days without Dutch, day 24 | 2.3679 | 2.3912 | 2.8886 | 2.9002 |
| After 18 days without Dutch, day 38 | 2.4085 | 2.4121 | 3.1356 | 2.9709 |
| GPU-hours over the six lessons, including evaluation | 19.02 | 19.87 | 19.84 | 6.08 |

After 4 biomedical days, evening review retained **86.8%** of its day-20 improvement over pretrained, compared with **96.4%** for nightly dreaming. Ordinary training had lost all of its improvement by then. Closely spaced repeats had no positive day-20 gain over pretrained from which to calculate a retention percentage. At the end of the 18-day gap, evening review retained 81.8% of its gain in seed 0 and 86.0% in seed 1.

![Dutch loss for all four schedules, with the six teaching days shaded and the evening-review line stopping at its latest completed evaluation.](experiment1-seed0-dutch-learning-and-retention.png)

The 128 unseen Dutch passages are the same in every evaluation. [Evening-review measurements through the latest reported day](experiment1-seed0-evening-review.csv) · [Closely spaced repeat measurements](experiment1-seed0-daytime-repeats.csv) · [Nightly dreaming and ordinary training measurements](experiment1-seed0-nightly-vs-ordinary.csv)

### The planned five-subject learning comparison

With the French lesson complete on day 27, we can score how well each schedule knew each subject at the end of its first teaching phase. In seed 0, **closely spaced daytime repeats finished 0.4670 nats behind nightly dreaming on average**, with higher loss on every subject. The reference gaps were 0.026 nats at 124M parameters and 0.163 at 355M. This comparison across model sizes also involves different model families, tokenizers and a change to the Dutch source.

| Unseen text at the end of its first lessons | Nightly dreaming | Daytime repeats | Ordinary training |
| --- | ---: | ---: | ---: |
| Python, day 6 | 1.8667 | 1.9451 | 2.1334 |
| German, day 12 | 2.1264 | 2.6788 | 2.3180 |
| Dutch, day 20 | 2.3535 | 3.0348 | 2.6241 |
| Biomedical abstracts, day 26 | 2.2123 | 2.6846 | 2.4890 |
| French, day 27 | 2.2571 | 2.8077 | 2.4465 |
| **Mean** | **2.1632** | **2.6302** | **2.4022** |

Prior training sometimes changed how well a model knew a subject before the lessons began. Comparing each model with its own score just before each subject arrived gives a second view. Across the five phases, unseen loss improved by 0.1549 nats on average with nightly dreaming and 0.0787 with ordinary training. With daytime repeats, it worsened by 0.2204. Training and evaluations through day 27 used 85.53, 27.27 and 88.60 GPU-hours respectively. The remaining eleven days follow earlier subjects as the stream returns to code, biomedical text and German. [Planned interpretation and earlier GPT-2 results](Dreaming_Transformers_8B_Specification.pdf)

## What the model reads

![Which subjects arrive each day and the order of text and dream updates in the five conditions](experiment1-training-schedule.png)

| Simulated days | New passages supplied **each day**, in chronological order |
| --- | --- |
| 1–6 | 640 Python code |
| 7–12 | 640 German Wikipedia |
| 13–14 | 640 Python code |
| 15 | 480 German and 160 Dutch Wikipedia |
| 16 | 320 German and 320 Dutch Wikipedia |
| 17 | 160 German and 480 Dutch Wikipedia |
| 18–20 | 640 Dutch Wikipedia |
| 21–26 | 640 PubMed abstracts |
| 27 | 640 French Wikipedia |
| 28–29 | 320 Python code and 320 PubMed abstracts |
| 30–35 | 640 Python code |
| 36–38 | 640 German Wikipedia |

The stream contains **24,320 passages**. On each day a seeded shuffle sets aside 32 of the 640. Training presents the remaining 608 passages three times in batches of 16. On a mixed day, the shuffle determines exactly how many passages from each source enter training and can mix the sources within a batch. Segments labeled “return” supply fresh passages from that subject.

For example, seed 0 receives 480 German and 160 Dutch passages on day 15. Its split keeps 458 German and 150 Dutch for training, so each condition presents German text 1,374 times and Dutch text 450 times that day. [Source counts for every day and both seeds](../runs/experiment1/daily-source-counts.json)

The Dutch passages come from first revisions of newer Wikipedia articles. This was the Dutch source on which both pilot seeds learned. The full run keeps the pilot's 128 Dutch evaluation passages from separate documents. The other four training sources and the other seven evaluation sets come from the original 7B bundle. The one-day pilot showed weak gains for code, PubMed and French. The full comparison therefore reports how much each subject was learned as well as how much was subsequently forgotten. [Source-selection results](candidate_novelty_results.md)

## What each condition does with a day

One **text update** presents 16 real passages. One **dream update** presents 16 generated passages, each with 128 next-token prediction targets supplied by the teacher model. Every dreaming condition generates 2,048 practice passages a day and draws from them repeatedly. Another 64 generated passages are reserved for measurement.

| Condition | Order of training | Real passage presentations per day | Dream passage presentations per day |
| --- | --- | ---: | ---: |
| Ordinary training | At night, make three independently shuffled passes over the 608 passages. | 1,824 | 0 |
| Nightly dreaming | Generate the pool before night training. On each of three shuffled text passes, follow every text update with one dream update. End with 160 consecutive dream updates. | 1,824 | 4,384 |
| Daytime repeats | Generate the pool at dawn. Practice each batch on arrival and again two and four arrival intervals later. Follow every text update with one dream update. End with 160 consecutive dream updates. | 1,824 | 4,384 |
| Single daytime pass | Generate the pool at dawn. Practice each batch on arrival once, then make two shuffled passes in the evening. Follow every text update with one dream update. End with 160 consecutive dream updates. | 1,824 | 4,384 |
| Moving teacher | Use the daytime repeat order. Split the day into ten stretches. Generate each stretch's dreams from a moving average of the learner's weights. Alternate text and dream updates and distribute the 160 extra dream updates across the stretch ends. | 1,824 | 4,384 |

The first three dreaming schedules use a fixed teacher for the day. The moving teacher changes after each optimizer update. Each dreaming condition takes **114 text updates and 274 dream updates** per day. The ordinary condition takes **114 text updates**. The learner and target scoring use BF16. The cached generator uses the approved FP16 setting. All five use a learning rate of 0.000003. [Pilot precision and rate measurements](phase1_pilot.md)

Each worker saves the actual sequence under `batches/night-NNNN.json`. Each entry in `updates` is one optimizer update, in order. A text entry's 16 IDs index `current_windows`, which identifies the source and zero-based row in the frozen data bundle. A dream entry identifies the generated pool and 16 rows within it. The pool hashes and nightly loss trace accompany the schedule.

## How to read the outcome

For each subject, compare the model's prediction loss when it finishes the first teaching phase with its loss on the same held-out passages on night 38. A rise means the model lost some of what it knew then. We report those changes alongside the initial gains, the final losses, and the change in general English. A method can appear to forget very little if it learned very little to begin with.

The first comparison is nightly dreaming against ordinary training. A second asks how soon daytime practice improves predictions. We test the daytime models after 10, 19 and 29 of the day's 38 batches have arrived. The evening measurement follows all the day's practice, including any evening passes and the final dream block. Nightly models receive their first update when the day’s reading is over. The daytime-repeat and moving-teacher conditions show how changing the timing of practice or refreshing the teacher affects learning and retention. Each result is reported separately for both seeds, with paired differences and the variation between seeds. [Planned comparisons](experiment_implementation_plan.md#experiment-1-core-replication)

Before a subject first appears, we compare the model's predictions on that subject with its pretrained predictions. This measures **forward transfer**. After a subject leaves the stream, we track its held-out loss until it returns or the stream ends. This measures **backward transfer** during a period without fresh practice on that subject. For both measures, starting loss minus ending loss is positive when predictions improve. The comparisons include measured GPU-hours because learning and retention can change with the amount of computation.

## Run and outputs

The detached controller on `snet-cluster` finished all five conditions for seed 0 followed by all five for seed 1. The ten full jobs used **141.77 eight-GPU node-hours**. Seed 0 has model weights for nights 12, 26 and 38 for every condition, plus the shared pretrained model. The cluster retains the nightly records, verification receipts and ordered batch traces under `~/dreaming-transformer-phase1/experiment1`. [Final report](experiment1-final-report.pdf) · [Run controller](../scripts/run_experiment1.py) · [Report generator](../scripts/report_experiment1.py)

From this repository, the status command shows the active condition, completed nights, held-out losses, remaining time estimate and measured node use. It appends the timestamped observation to `runs/experiment1/status-observations.jsonl`.

```bash
python3 scripts/experiment1_progress.py
```

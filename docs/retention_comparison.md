# Can dreaming compete with rereading old text?

After a language model learned from Dutch articles, we switched it to German. Could it hold on to Dutch while learning German? One copy practiced predictions it had written down on its own generated passages. Other copies used the same GPU time to reread actual passages from earlier training. In both repeats, dreaming improved predictions on unseen articles in both languages. Both ways of rereading old text left the model worse on both languages than it was at the switch.

[See the training schedule](#training-schedule) · [Explore any batch](retention-schedule.html)

## What happened

The stronger replay schedule mixed old passages throughout German training. Against this schedule, dreaming finished **1.21 nats per token better on Dutch and 0.48 better on German**, averaged across the two repeats. The Dutch advantages were 1.203 and 1.210 and the German advantages were 0.463 and 0.492. On the other replay schedule, which ended with a long block of old passages, dreaming's average advantages were 1.28 on Dutch and 0.64 on German. Ordinary training made a smaller gain on German and gave back the earlier Dutch improvement. [Paired measurements](../runs/retention-switch/summary_with_interleaved.json)

The table gives prediction loss on unseen passages, averaged across the two repeats. Lower values mean the model assigned more probability to the words that actually came next. The first row is the starting point for every method.

| Training stage or method | Dutch loss | German loss | General English loss | German-phase training GPU-hours per repeat |
| --- | ---: | ---: | ---: | ---: |
| Shared checkpoint just before the switch | 2.611 | 2.282 | 2.278 | — |
| Dreaming | 2.521 | 2.100 | 2.240 | 6.00 |
| Ordinary German training | 3.236 | 2.229 | 2.311 | 1.65 |
| Evenly interleaved historical replay | 3.727 | 2.578 | 2.548 | 6.00 |
| Historical replay with a final block | 3.800 | 2.736 | 2.581 | 6.00 |

On the first German day, replay trained on each of its 608 stored Dutch passages about eight more times on average. In both repeats, loss on those replay batches fell from about 1.05 nats over the first 25 updates to about 0.055 over the last 25. Predictions on unseen Dutch articles worsened. That is evidence of overfitting to this small archive. How the comparison changes with a larger, more varied history remains open. [First replay trace (external)](../ARTIFACTS.md#restoring-the-original-audit-files) (`../runs/retention-switch/seed-0/replay/steps.csv`) · [Second replay trace (external)](../ARTIFACTS.md#restoring-the-original-audit-files) (`../runs/retention-switch/seed-1/replay/steps.csv`)

## Training schedule

![The three-day stream, the first eight batches and remaining sequence for all four conditions, and the Dutch and German replay counts for both repeats.](retention-training-schedule.png)

Each repeat trained OLMo 2 7B once on Dutch and saved its weights and optimizer. All four conditions then started from that checkpoint. The Dutch source was the first revision of newly created Dutch Wikipedia articles from October 26 through November 19, 2026. Both German days used the November 2023 German Wikipedia snapshot, with a different set of passages each day. Within a repeat, every condition saw the same current passages in the same order at the same learning rate (0.000003). [Data manifest](../runs/retention-switch/data/manifest.json)

An **example** is one token window. A text example has 256 next-token predictions and a dream example has 128. Sixteen examples go into one optimizer update together. Each day contributed 640 current-text windows, with 32 set aside and 608 used for training. One shuffled pass took 38 updates. Three passes gave 114 updates and 1,824 current-text **presentations**, counting every time a window was shown. Evaluation used 128 separate passages per language. The German training windows were screened for 32-token sequences shared with Dutch training or any evaluation set.

| Condition and day | Current Wikipedia text | Generated dreams | Stored Dutch from day 1 | Stored German from day 2 | Total presentations |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared Dutch training, day 1 | 1,824 Dutch | 0 | 0 | 0 | 1,824 |
| Ordinary, each German day | 1,824 German | 0 | 0 | 0 | 1,824 |
| Dreaming, each German day | 1,824 German | 4,384 | 0 | 0 | 6,208 |
| Either replay schedule, day 2, seed 0 | 1,824 German | 0 | 4,800 | 0 | 6,624 |
| Either replay schedule, day 2, seed 1 | 1,824 German | 0 | 4,816 | 0 | 6,640 |
| Either replay schedule, day 3, seed 0 | 1,824 German | 0 | 2,363 | 2,437 | 6,624 |
| Either replay schedule, day 3, seed 1 | 1,824 German | 0 | 2,419 | 2,397 | 6,640 |

The dreaming model generated 2,048 passages before the first update of each German day and saved its own next-token predictions. Sampling from that pool produced the 4,384 dream presentations. In historical replay, day 3 mixed old languages **within** a batch. For example, the first stored batch in seed 0 contained three Dutch passages and thirteen passages from the previous German day. Both replay conditions used that batch at update 2. Their schedules diverged at update 3, when final-block replay returned to fresh German and evenly interleaved replay took another stored batch.

The explorer and the CSV cover all 5,552 optimizer updates from both repeats, with the shared Dutch day counted once per repeat. The order of update types comes from the saved step traces. The 16 window IDs in each batch were reconstructed from the saved seeds and sampler. The German training order, the ordered replay archives, and the daily replay source totals agree with the recorded hashes and counts. NL and DE IDs are one-based rows in the saved language tensors. Dream IDs refer to a generated pool within one repeat and day. [Interactive batch explorer](retention-schedule.html) · [Complete batch-by-batch CSV](retention-batch-schedule.csv)

## What counts as equal cost

For each seed and German day, the replay budget was the dreaming model's measured training time on the same eight L40S GPUs. The clock included dream generation, scoring, and all optimizer updates. Replay spent the saved generation and scoring time on real training. That bought 300 or 301 historical-text updates per day versus 274 dream updates. We specified a 2% tolerance in advance. The largest observed daily time difference across both replay schedules was **0.12%**. Counting model loading, checkpoint restore, and evaluation, the German phase averaged 6.19–6.20 GPU-hours per repeat for the three rehearsal methods. All methods shared the cost of the initial Dutch checkpoint. The ten jobs together occupied the eight-GPU machine for 5.47 hours. [Time and optimizer records](../runs/retention-switch/summary_with_interleaved.json) · [Job durations](../runs/retention-switch/usage.json)

The primary outcome is the change in Dutch prediction loss from the shared Dutch checkpoint to the end of German training. A smaller rise means better retention. We also measure how much German prediction loss falls during the same interval and track general English. Comparing Dutch alone could favor a method that simply learns less German. Differences are reported for each seed in nats per predicted token. The same Dutch evaluation set served in the earlier source-selection probes, and two training runs give an exploratory comparison.

The planned Experiment 3 replay control replaces each dream update with one historical-text update. The time-matched control here answers a different budget question because producing and scoring dreams also consumes GPU time. [Original experiment plan](experiment_implementation_plan.md#experiment-3-calibration-baselines)

## A second replay schedule

The first replay day's training and evaluation losses moved in opposite directions. That observation prompted the evenly interleaved comparison. We kept the archived minibatches, the fresh German minibatches, and their order within each group. We distributed the old passages across all 114 German updates, with two or three historical updates after each fresh one. Moving the same practice earlier improved replay's final Dutch loss by 0.073 nats and its German loss by 0.158, averaged across seeds. This scheduling check was added after seeing the first replay day. [Per-seed results and timing](../runs/retention-switch/summary_with_interleaved.json)

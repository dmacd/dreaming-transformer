# Seven-day dreaming benchmark

Can nightly dreaming preserve a skill through intervening training while the learner still acquires the next skill? This screen compares one dreamer with one text-only learner. It gives both an identical first lesson and prices the **whole paired comparison** against one 38-day dreamer. It draws on the completed Dutch-to-German retention test, which forked all conditions from one trained checkpoint, and on the German-to-Dutch transition in the 38-day experiment. [Retention test](retention_comparison.md) · [Full curriculum](experiment1.md)

Two unrelated lessons already exposed a retention difference in the 7B study. Over the first two PubMed days following Dutch, Dutch loss rose by 0.188 and 0.186 nats per token for the two text-only seeds. It changed by −0.003 and −0.008 for their paired dreamers. This motivates measuring the same two-day gap on a shorter history. [Seed 0 dreaming](../runs/experiment1/seed-0/finetune_free/records.json) · [Seed 0 text only](../runs/experiment1/seed-0/finetune_nodream/records.json) · [Seed 1 dreaming](../runs/experiment1/seed-1/finetune_free/records.json) · [Seed 1 text only](../runs/experiment1/seed-1/finetune_nodream/records.json)

## Stream

Use the original tokenized corpora, held-out sets and minibatch size. Select the following days from the full stream in chronological order. Begin from pretrained weights, run only the selected lessons, and initialize both branches from the same day-1 weights, adapter and Adam state. The learning rate, adapter rank, base revision and initialization seed are common to the two branches. For the 32B screen use rank 32 and the full run's fixed rate of 0.0001.

| Short day | Original day | Real text | Measurement |
| ---: | ---: | --- | --- |
| 1 | 7 | German | Shared text-only lesson. Record initial German acquisition and Dutch loss before the fork. |
| 2 | 8 | German | First day under each method. Measure Dutch immediately before its first real exposure. |
| 3–4 | 18, 19 | Dutch | Measure first-day and two-day Dutch acquisition, and German loss without German text. |
| 5–6 | 21, 22 | PubMed | Introduce an unrelated subject. Measure its acquisition and the loss of Dutch and German over the gap. |
| 7 | 36 | German | Measure German reacquisition and Dutch retention after a third day without Dutch. |

Read each lesson at its **original source offset**. For each seed take the original 640 windows, split off the original 32, and replay the ordered 114 real minibatches of the archived nightly dreamer for that source day in both branches. Use the original day number for the protocol's random streams, including sampling and dream minibatches. The branches share each real input and minibatch order. They generate fresh dreams from their actual current weights. Skipped lessons contribute zero updates. The evaluation bank has 128 document-disjoint passages for each of the eight original evaluation sets. [Source-day batches](../runs/experiment1/seed-0/finetune_free/batches) · [Stream and split](../src/dreaming_transformer/data.py)

Each branch sees 4,256 distinct real windows over its seven days. The dreamer uses the standard frozen bedtime teacher and top-32 targets. On each of its six experimental nights it generates 2,048 training dreams plus 64 held-out dreams, takes 114 text updates, interleaves 114 dream updates and finishes with 160 dream updates. The text-only learner takes the same 114 text updates each day. Charge the shared day once and log sampling, optimizer, evaluation, checkpoint and total eight-GPU wall time separately. [Protocol and schedule](../src/dreaming_transformer/schedule.py)

## Readouts

Measure held-out next-token cross-entropy in nats per token. Day 0 is the untouched pretrained model. Score the same passages at every endpoint and keep their individual losses.

| Question | Prespecified comparison |
| --- | --- |
| Does dreaming retain Dutch? | Primary outcome is the Dutch loss increase from day 4 to day 7, text only minus dreaming. A positive difference favors dreaming. Also report day 4 to day 6 to show retention before German returns. |
| Does it still learn new text? | Report Dutch gain from day 2 to day 4, PubMed gain from day 4 to day 6, and absolute endpoint losses in each branch. A flatter forgetting curve after weaker initial learning needs the acquisition numbers beside it. |
| Does earlier learning transfer forward? | Report pretrained Dutch loss minus day-2 Dutch loss, before any Dutch text. The difference between branches isolates the effect of their different German practice since the common checkpoint. Report the analogous pre-exposure PubMed contrast at day 4. |
| What survives until a subject returns? | For German, report day-6 loss minus day-2 loss after four days away. Report day-6 loss minus day-7 loss for reacquisition over identical returned text. |
| What happens to prior general ability? | Report every night's held-out WikiText, C4 and Pile loss, their individual changes from pretrained, and the mean across the three. Record held-dream KL and actual GPU-hours alongside them. |

For a direct check of the nightly mechanism, measure bedtime-to-morning KL on the 64 held-out dreams. Keep those dreams out of the 2,048-window training pool. Record pool entropy and the fraction of degenerate samples alongside the held-out text losses. This distinguishes preserving bedtime predictions from seeing little change because the learner barely adapted.

Use seed 0 for the screen. Pair passage-level differences across arms and report a paired bootstrap interval for each main contrast. That interval describes evaluation passages conditional on this training seed. Confirm a promising result with an independent paired seed before using the screen to rank methods. Report the actual Dutch acquisition even if either branch fails to improve at all. This screen measures a three-day retention gap. The full stream measures eighteen days without Dutch. A separate equal-GPU-time replay comparison can answer whether stored-text practice buys the same benefit. [Earlier equal-time replay comparison](retention_comparison.md)

## Time budget

On the recorded 7B seed-0 timings, summing the six selected dreaming nights gives **18.99 GPU-hours**. The shared German day plus the six text-only nights give **7.06 GPU-hours**. Together that is **26.05 GPU-hours**, or **3.26 wall-hours** on eight L40S GPUs. The 38 nightly records sum to 120.35 GPU-hours for the full dreamer, so the short pair uses **21.6%** on the same accounting. These are measured costs of the selected nights on the original trajectories. Startup, branch checkpoint reloads and any extra scoring must be charged when running the short form. The compressed learning trajectory still needs its own measurement. [Dreaming times](../runs/experiment1/seed-0/finetune_free/records.json) · [Text-only times](../runs/experiment1/seed-0/finetune_nodream/records.json)

The first pretrained 32B rank-32 night took 817.62 seconds on eight L40S GPUs, including sampling, precision changes and evaluation. Six such nights cost **1.36 wall-hours**. For the shared day and the text-only branch, the measured text updates, writer preparation and evaluation plus an estimated 20 seconds of held-dream sampling give **293 seconds per night**, or **0.57 hours** for seven. The held-sampling estimate uses the share of generation time spent on 64 held rows in the capacity probe. This gives **1.93 wall-hours for the pair before startup and checkpoint I/O**, or about **2–2¼ hours** with loads and checkpoints. Both branches can reuse the original pretrained baseline samples and distributions. The measured night used code and the control time is a projection. [Pretrained first night](../runs/olmo2-32b-lora/seed-0/lora32_free/records-through-night-1.json) · [Sampler timings](lora-capacity/midscale.json)

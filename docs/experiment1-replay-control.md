# Uniform replay versus nightly dreaming at 7B

At the same total GPU-time budget, which model better predicts held-out passages from the five subjects after 38 days? Compare the completed **seed-0 nightly dreaming** run from Experiment 1 (`finetune_free`) with **one** replay run. Start replay from the same pretrained OLMo 2 7B weights with the same optimizer, constant learning rate of 0.000003, BF16 training and eight L40S GPUs. [Reference run settings](../runs/experiment1/seed-0/finetune_free/manifest.json)

## What the replay model reads

Read `current_windows` from the 38 seed-0 batch traces in chronological order. Use their recorded source and row IDs, including the order within mixed-language days. Each day supplies 608 admitted training windows in 38 consecutive batches of 16. That gives **1,444 arrivals and 23,104 distinct windows**. The 32 windows set aside each day stay out of training. [Ordered arrivals](../runs/experiment1/seed-0/finetune_free/batches) · [Frozen data manifest](../runs/experiment1/data/manifest.json)

**Before each arrival, replay 1.3734% of the windows already seen**, rounded to the nearest minibatch of 16. Before fresh batch *j*, the archive holds `16 × (j − 1)` windows, so take `floor(0.013734 × (j − 1) + 0.5)` replay minibatches. Sample the required individual windows uniformly from the entire archive, without replacement within this arrival, using a dedicated seed-0 random stream. A passage can be selected again at later arrivals.

Finish those replay updates first. Then reveal the next 16 fresh windows, train on them once and append their IDs to the archive. Carry the archive and optimizer across the entire stream. Days mark when to score the model.

| Incoming batch | Past windows available | Old windows trained before arrival | Fresh windows trained next |
| ---: | ---: | ---: | ---: |
| 1 | 0 | 0 | 16 |
| 38 (first replay) | 592 | 16 | 16 |
| 361 | 5,760 | 80 | 16 |
| 723 | 11,552 | 160 | 16 |
| 1,444 | 23,088 | 320 | 16 |

## How the fraction was set before training

The **whole dreaming job** took **54,693.05 seconds on eight L40S GPUs, or 121.54 GPU-hours**. That clock includes all three passes over the real passages (4,332 updates), dream generation and scoring, 10,412 dream updates, evaluation and checkpointing. Use the same launch-to-exit clock for replay. [Job times](../runs/experiment1/usage.json) · [Dreaming records](../runs/experiment1/seed-0/finetune_free/records.json)

The archived seed-0 ordinary-training job gives the cost of a 16-window text update on this setup. Its 4,332 updates averaged **3.231432 seconds**. The rest of the job took **3,795.14 seconds**. Reuse its evaluation, logging and checkpoint routine for the replay run. Reserving that overhead and one update for each of the 1,444 fresh batches leaves room for **14,307 replay updates**, computed as `round((54,693.05 − 3,795.14) / 3.231432) − 1,444`. [Ordinary-training records](../runs/experiment1/seed-0/finetune_nodream/records.json) · [Job times](../runs/experiment1/usage.json)

Summing the per-arrival batch counts at **1.3734%** gives exactly 14,307 replay updates, or 228,912 replayed windows. About one quarter of those updates occur in the first half of the stream. At the archived speed the projected whole-job time is **54,693.42 seconds**, within one second of the dreaming run. Freeze the fraction before the first arrival and report the actual whole-job GPU-hours beside the day-38 losses so any timing difference is visible.

## What to compare

**Primary figure.** Plot the two day-38 losses side by side for each subject and show their equal-weight mean. Use the original 128 held-out windows per subject. Loss is average next-token cross-entropy in nats per token, with lower values better. The archived dreaming values are already known. [Nightly measurements](experiment1-final-measurements.csv)

| Day 38 | Python | German | Dutch | Biomedical abstracts | French | Five-subject mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nightly dreaming, seed 0 | 1.9142 | 2.1683 | 2.4085 | 2.1978 | 2.2194 | **2.1816** |

**Learning curves.** Make one panel per subject, each with a dreaming line and a replay line. Score replay before training and immediately after every 38th fresh update, through day 38. Overlay the archived dreaming scores at the same number of arrivals. Lightly shade the days on which that subject supplied new text so the reader can see what happened when it arrived, stopped or returned. [Daily source counts](../runs/experiment1/daily-source-counts.json)

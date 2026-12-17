# Factual memory across 180 days on GPT-2 medium

Git LFS holds the per-question Parquet files and compressed daily records in [the dated evidence directory](evidence/dated/). For full verification and historical report rebuilds, [restore the original audit files](../../ARTIFACTS.md#restoring-the-original-audit-files) first.

Eight schedules finished at two seeds on the same January–June 2024 stream. Increasing standard replay from 0.2% to **0.3246%** matched nightly dreaming’s GPU time at both seeds. The larger fraction finished below the pretrained model on training-document questions and on held-out questions. It nevertheless retained more of the trained passages’ advantage over held-out passages 90 nights after exposure. The early-stopped offline learner had the highest final mean correct-answer log probability on both factual probe sets. [Six-page report](report.pdf) · [Retention curves](retention.png) · [IID validation curve](iid-validation.png)

| Schedule | L40S fit hours, seeds 0 / 1 | Trained-question change from base, nats | Held-out-question change from base, nats |
|---|---:|---:|---:|
| Nightly dreaming | 5.387 / 5.396 | +2.11 / +2.13 | +0.67 / +0.64 |
| Ordinary nightly training | 2.344 / 2.341 | +0.82 / +0.93 | −0.43 / −0.45 |
| Evening review with dreams | 5.699 / 5.693 | +2.20 / +2.18 | +0.72 / +0.72 |
| Rolling rereading, 776-update teacher | 6.496 / 6.508 | +2.30 / +2.33 | +0.81 / +0.85 |
| Earlier 4,096-passage reservoir | 5.445 / 5.429 | −2.13 / −3.30 | −3.86 / −4.85 |
| Standard replay, 0.2% | 3.880 / 3.873 | +1.25 / +1.22 | −0.30 / −0.30 |
| Standard replay, 0.3246% | 5.405 / 5.381 | −0.46 / −0.71 | −2.11 / −2.19 |
| Pooled IID, validation-selected | 1.331 / 1.325 | +2.63 / +2.61 | +1.24 / +1.21 |

Each gain is the endpoint change in mean correct-answer log probability among four choices, on 3,600 questions per exposure group. At the endpoint, matched replay trailed dreaming by **2.71 nats** on trained questions (paired 95% interval 2.45 to 2.96) and by 2.81 nats on held-out questions (2.59 to 3.02). Subtracting the held-out change from the trained change gave a replay-minus-dreaming difference of +0.10 nats (−0.22 to +0.42). [Per-seed endpoints and accuracy](endpoint-facts.csv) · [Paired endpoint intervals](endpoint-paired-changes-from-base.csv)

The chronological comparison asks what changed *since just before the lesson*. On the lesson night, matched replay gained 1.69 fewer nats than dreaming after subtracting the held-out change (1.58 to 1.81). At age 90 it led dreaming by **0.91 nats** (0.58 to 1.23) and 0.2% replay by **0.23 nats** (0.03 to 0.42). Earlier passages remained eligible for replay. Intervals resample whole exposure dates with both seeds kept together. [All chronological comparisons](all-chronological-effects.csv) · [Outcomes by source](all-chronological-source-question-outcomes.csv)

## Compute and validation

Each mixed schedule made 6,840 optimizer updates. The larger fraction sampled 1,218,170 historical passages per seed, up from 751,854. Both schedules preserved the same fresh arrivals and mixed fresh and historical text in every physical batch after the first. Their full history occupied 112.50 MB at the endpoint. The measured deviations from same-seed dreaming were +0.34% and −0.27%, within the 2% tolerance. The pilot-selected fraction used 71.9% of dreaming’s GPU time. [Locked budget](budget.json) · [Per-night batch audit](dated-batches.csv) · [Per-seed compute and storage](all-resources.csv) · [Training and scoring times](all-cost-components.csv)

Pooled IID shuffled all 109,440 training passages each epoch. Both seeds restored the two-epoch weights after validation loss exceeded its minimum at 2.5 and 3 epochs. The three-epoch fits used 24.6% of the common dreaming allowance. Validation used 576 monthly windows. All 5,760 independent daily holdouts were reserved for testing. On training-document questions, IID accuracy was 25.1% and 25.4%, compared with 22.1% before training and a 25% chance level. A source-based audit flagged wording, scope or supporting evidence in 14 of 36 official questions. [Allocation and stopping rule](iid-allocation.json) · [Validation measurements](iid-selection.json) · [Factual scoring trajectory](iid-factual-trajectory.csv) · [Question audit](../experiment345-355m/inputs/dated-question-review.json)

The 16 official fits used 71.93 L40S GPU-hours. Capability evaluation used 3.38, independent passage tests used 0.15 and the shared question bank used 3.63, for **79.09 L40S GPU-hours** in total. The disjoint 14-day replay-fraction pilot used a further 0.83. [Cost accounting](official-costs.json) · [Benchmark milestones and paired intervals](all-capabilities.csv) · [Independent passage loss by source and month](independent-heldout-by-month.csv) · [Nightly evaluation banks (external)](../../ARTIFACTS.md#restoring-the-original-audit-files) (`all-chronological-source-month-losses.csv`)

## Reproducibility

The archive verification recomputed every new factual score from the four answer likelihoods, checked the frozen benchmark item IDs and read back 92,160 independent passage scores. The maximum discrepancy in recomputed factual log probability was below 3 × 10⁻¹⁴ nats. The original five schedules and the pilot-selected standard replay retain their own per-item archives. [Verification receipt](verified-delivery.json) · [Replay scores](evidence/dated/archives.json) · [Pooled scores](iid-archives.json) · [New benchmark scores](capability-archives.json) · [Independent passage scores](endpoint-test-archives.json) · [Original study and frozen inputs](../experiment345-355m/README.md) · [Pilot-selected replay](../standard-replay-355m/README.md)

From the repository root, verify the returned items and rebuild the report with

```bash
python scripts/exp345/matched_delivery.py docs/compute-matched-180d-355m docs/experiment345-355m/inputs
python scripts/exp345/matched_report.py
```

# Experiments 3–5 on OLMo 2 7B

The replication uses the project's full-weight OLMo 2 7B checkpoint at revision `7df9a82518afdecae4e8c026b27adccc8c1f0032` and its established learning rate of `3e-6`. An independent fit uses the same eight L40S GPUs and sharded FP32 Adam as the historical 7B comparison. The two original 38-day dreaming runs used 121.54 and 121.60 L40S GPU-hours at seeds 0 and 1.

| Experiment | Comparison | Evidence available before launch |
|---|---|---|
| 3 | Evening review without dreams and pilot-selected within-batch replay, each at seeds 0 and 1, paired with the original seed's comparator | All five original 38-day schedules finished at both seeds, with historical current-batch traces. |
| 4 | Shared base plus nights 12, 26 and 38 for each of five schedules | All 16 weight exports contain the expected 355 parameter tensors. The 64 weight files have frozen SHA-256 digests. All 31,206 benchmark items fit their requested demonstration count within the model's 4,096-token context. |
| 5 | Twelve chronological fits and two pooled offline fits, conditional on the December acquisition pilot | The 14 pilot dates contain 8,512 training windows, 448 daily holdouts and 96 monthly validation windows. The audit verified 803 document families and found zero cross-partition 32-token matches. |

The chronological conditions are nightly dreaming, ordinary nightly training, evening review with dreams, rolling rereading with a 776-update moving teacher, pilot-selected standard replay and standard replay at the dreaming allocation. The larger replay fraction will be set from this model's native 180-day timing traces. Pooled IID training can use every official training passage from its first step. The pooled control receives the same-seed dreaming budget and restores its lowest-loss validation checkpoint.

Full benchmark evaluation and pilot training start after publication of the consolidated 355M report. The 180-day fits require a positive day-clustered lower 95% bound for both trained-question acquisition and the trained-minus-held-out acquisition difference, a verified restart and an updated compute estimate.

[Historical weights](results/historical-checkpoints.json) · [Per-shard hashes](results/historical-shards.json) · [Native prompt and shot coverage](results/prompt-coverage.json) · [December stream](inputs/pilot/stream.json) · [Independent corpus audit](inputs/pilot/corpus-audit.json) · [Byte-for-byte storage test](results/snapshot-storage.json)

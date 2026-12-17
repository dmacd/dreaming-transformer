# OLMo 2 7B pilot

Phase 1 completed on November 19, 2026 on eight L40S GPUs on `snet-cluster`. The pilot recommends **3e-6**. German alone cleared the 0.05-nat novelty threshold at seed 0, and all four flagged domains stayed below it at seed 1. The pilot used **19.69 of 20 L40S node-hours** including diagnostics, earlier attempts, and seed-1 checks. [Specification, §§3.3, 6.2, 7](Dreaming_Transformers_8B_Specification.pdf)

## Inputs and runtime

- The pinned `allenai/OLMo-2-1124-7B` snapshot at `7df9a82518afdecae4e8c026b27adccc8c1f0032` staged successfully. The model has a 100,352-output vocabulary, the tokenizer adds no BOS, and 22 special or added IDs are excluded from the first-token draw. [Ai2 model card](https://huggingface.co/allenai/OLMo-2-1124-7B)
- The independently audited PDF bundle has 24,320 stream windows and eight evaluation sets of 128 windows each. Tensor hashes verified and no retained stream window shared a 32-token fragment with any evaluation set. The all-position audit removed seven code candidates beyond the stride-eight filter. [Data manifest](../runs/phase1-evidence/data_manifest.json)
- The detached launcher used the verified image `sha256:1c00ab0a587ae528d0258a6664952876249f29dfe4c06d45810d21951ea90111`, static loopback rendezvous, and `NCCL_P2P_DISABLE=1`. The weight and dataset download ran on the server. The trainer used a network-disabled container and read its inputs from local mounts. [Pilot launcher](../scripts/run_7b_pilot.py)

## Cache validation

The pinned model's BF16 cached and full-forward predictions had **0.045553 maximum** and **0.003987 mean** total-variation distance. The PDF requires maximum TV below 0.01. The default check reproduced the original maximum exactly in an independent forward-only run on the same sixteen held-out code prefixes. [Initial cache check](../runs/phase1-evidence/timed/finetune_nodream/cache_check.json)

| Forward-only setting | Maximum TV | Mean TV |
| --- | ---: | ---: |
| BF16, default SDPA | 0.045553 | 0.003987 |
| BF16, disable reduced-precision GEMM reductions | 0.025334 | 0.003921 |
| BF16, memory-efficient attention | 0.025250 | 0.003850 |
| BF16, cuDNN attention | 0.024611 | 0.003882 |
| BF16, math SDPA | 0.022815 | 0.003909 |
| BF16, Transformers eager attention | 0.034076 | 0.004548 |
| BF16 with FP32 output projection result, default SDPA | 0.024802 | 0.003611 |
| BF16 with FP32 output projection result, math SDPA | 0.025769 | 0.003565 |
| FP16 writer, math SDPA, worst-case evaluation set (WikiText) | 0.007199 | 0.000704 |
| FP32 reference, math SDPA | 0.00000868 | 0.00000086 |

Forced Flash Attention could not execute the Transformers cache path's attention mask on this stack. Disabling reduced-precision GEMM reductions and using math SDPA gave the lowest maximum TV of the BF16 variants. Computing the vocabulary projection from BF16 operands with a FP32 result also stayed above the cutoff. An FP32 writer met the numerical threshold in the diagnostic, and its use would change the requested BF16 writer profile. [PyTorch numerical accuracy notes](https://docs.pytorch.org/docs/2.9/notes/numerical_accuracy.html) · [PyTorch matrix multiplication](https://docs.pytorch.org/docs/2.9/generated/torch.mm.html)

The FP16 diagnostic used math SDPA with reduced-precision GEMM reductions disabled. It passed the 0.01 threshold on 16 prefixes from each of the eight evaluation sets. [FP16 diagnostic records](../runs/phase1-evidence/cache-fp16-diagnostic/results.json)

## Approved FP16 restart

The `--fp16-dream-generation` profile uses the approved FP16 math settings for cached sampling and its cache check. The learner, live targets, cached target scoring, and KL reference scoring use BF16 computation. Each sampling replica is released before the corresponding BF16 scorer is materialized from the same FP32 anchor shards. The sampler follows the PDF's dream budgets and seed derivation.

The frozen source release `~/dreaming-transformer-phase1/releases/fp16-dream-1` runs with the locked runtime image. All 22 tests passed, including the CUDA regression that verifies the FP16 replica is released before BF16 scoring begins. The production replica, materialized directly from the FP32 anchor into FP16, passed on 16 prefixes from each of eight evaluation sets with a maximum TV of **0.007339**. The timed arms then launched in `tmux` session `dreaming-7b-pilot-fp16` with the three L40S node-hour guard. [Production cache records](../runs/phase1-evidence/fp16/cache-fp16-production/results.json)

## First timed day

The initial `finetune_nodream` arm ran 114 text steps at seed 0 and learning rate 1e-5. The day took **449.72 seconds** including evaluation and **580.22 seconds** including container startup and base evaluation. Text updates took 364.79 seconds. Daily peak GPU memory was **20.39 GB allocated** and **33.96 GB reserved** on the highest rank. All step losses and gradient norms were finite. PyTorch emitted a memory-efficient attention backward determinism warning under the specified warn-only setting. [Nightly records](../runs/phase1-evidence/fp16/diagnostics/t4-first-comparison/timed/finetune_nodream/records.json) · [Step trace (external)](../ARTIFACTS.md#restoring-the-original-audit-files) (`../runs/phase1-evidence/fp16/diagnostics/t4-first-comparison/timed/finetune_nodream/steps-from-0001.csv`)

| Held-out CE in nats | Night 0 | Night 1 |
| --- | ---: | ---: |
| C4 | 2.7026 | 2.7762 |
| Code | 1.8440 | 2.1723 |
| Dutch | 2.6959 | 2.8344 |
| French | 2.2552 | 2.3653 |
| German | 2.2056 | 2.3231 |
| Pile | 2.5762 | 2.6628 |
| PubMed | 2.1748 | 2.2423 |
| WikiText | 2.2424 | 2.3482 |

The measured no-dream portion projected **4.14 L40S node-hours** against the initial **3.00 node-hour** limit. The projection includes 27 no-dream sweep days, three no-dream novelty days, startup for those six runs, and 0.17 hours charged to the pilot at that point. Mean training CE fell from 1.780 to 1.019 to 0.468 nats over the three passes. The increase on held-out code is a result from the single timed day at 1e-5. [Initial cost projection](../runs/phase1-evidence/fp16/diagnostics/budget-3-node-hours/projection.json)

## Revised budget

The Phase 1 ceiling is **20 L40S node-hours**. The first restart reused the completed no-dream timing. The usage records charge both attempts against the current ceiling.

The first dreaming day, `finetune_free`, took **1,415.57 seconds** including evaluation. Its highest rank allocated **21.83 GB**. The trace confirms 114 text updates, 114 interleaved dream updates, 160 final dream updates, and a training pool of 2,048 dreams. WikiText CE rose by 0.056 nats with dreams and 0.106 nats without dreams on the first day at 1e-5. The projection after these two timings was **15.29 node-hours** for elapsed work, the rate sweeps, and the novelty probes, with the other timed arms still to measure. [Initial dreaming day records](../runs/phase1-evidence/fp16/diagnostics/t4-first-comparison/timed/finetune_free/records.json)

## Target parity correction

The first comparison of cached dawn targets with live dawn targets reproduced the pool hashes and exceeded T4, with a maximum day-one CE gap of **0.006774 nats** against the **0.002** tolerance. The first text update matched and the first dream update differed. [Original comparison](../runs/phase1-evidence/fp16/diagnostics/t4-first-comparison/summary.json)

FSDP2's input casting narrowed OLMo 2's FP32 rotary-position inputs at the layer boundary. The replica used OLMo 2's native rotary precision. The scorers also used different local batch sizes. The corrected run preserves the model's rotary inputs and scores cached top-k targets with the live teacher's local batch of two. On 128 real dreams at seed 0, all **524,288** target probabilities and token IDs matched exactly with both corrections. [PyTorch FSDP2 policy](https://docs.pytorch.org/docs/2.9/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.MixedPrecisionPolicy) · [Target diagnostic](../runs/phase1-evidence/fp16/t4-corrected/results.json)

The `fp16-dream-2` release replays the full timed matrix because the learner uses the corrected rotary precision as well. The full-day rerun passed T4 with **0.000000 nats** difference across all measured CE probes. T5 also passed for training and held dream hashes. Earlier results are archived and the 20 node-hour ceiling includes their usage. [Corrected pilot summary](../runs/phase1-evidence/fp16/summary.json)

## Corrected timing matrix

All six timed runs completed day 1 at seed 0 and 1e-5. The five dreaming runs each used 114 text, 114 interleaved dream, and 160 block dream updates. The no-dream control used 114 text updates. The held dream hash matched across all arms. The four single-pool dreaming runs produced matching training pool hashes. [Timed run records](../runs/phase1-evidence/fp16/timed)

| Arm | Day including evaluation (s) | Text updates (s) | Dream updates (s) | Generation (s) | Peak allocated (GB) | Peak reserved (GB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `finetune_nodream` | 449.41 | 364.45 | 0.00 | 4.52 | 20.39 | 33.96 |
| `finetune_free` | 1,409.94 | 364.23 | 881.52 | 78.51 | 20.39 | 33.96 |
| `day_whole_morning_evening_dawn` | 1,465.18 | 366.24 | 885.47 | 79.35 | 20.39 | 33.96 |
| Dawn with live targets | 1,678.55 | 366.09 | 1,092.64 | 79.48 | 25.48 | 39.61 |
| `day_whole_morning_evening_once` | 1,463.47 | 365.39 | 884.28 | 79.96 | 20.39 | 33.96 |
| `day_whole_ema_2day` | 1,798.89 | 367.77 | 1,096.88 | 91.40 | 32.84 | 43.68 |

The corrected night-0 CE, in nats, was 1.84408 on code, 2.20590 on German, 2.69606 on Dutch, 2.17490 on PubMed, 2.25507 on French, 2.24254 on WikiText, 2.70264 on C4, and 2.57595 on Pile.

The eight-rank anchor check verified the fixed teacher's weights and predictions and the base KL reference by byte comparison. It checked every local EMA parameter against one `lerp` after a text step and a dream step at 3e-6. Both steps matched exactly. [Anchor diagnostic](../runs/phase1-evidence/fp16/t3-anchors/results.json)

The pilot projected **18.75 L40S node-hours** at the start of the learning-rate sweep. The five core timings imply **139.06 L40S node-hours** for the 380 Experiment 1 arm-days before startup, checkpoint writes, and snapshot exports. [Measured projection](../runs/phase1-evidence/fp16/projection.json)

## Learning-rate sweep

All six arms completed nine nights. The table uses signed CE changes in nats, so a negative value in the code or German column means improvement. The selection rule applies to the dreaming arm's WikiText change at night 9. **3e-6** is the only tested rate that met the 0.05-nat limit. The full nightly records include eight evaluation sets, and the accompanying step traces record finite losses and gradient norms for every update. [Sweep records](../runs/phase1-evidence/fp16/rates)

Each sweep published a night-6 checkpoint with eight nonempty shards. The six checkpoints total 525.58 GB. They remain on `snet-cluster`.

| Rate | Arm | Code, night 6 minus 0 | German, night 9 minus 6 | WikiText, night 9 minus 0 |
| ---: | --- | ---: | ---: | ---: |
| 3e-6 | `finetune_free` | +0.02595 | −0.16874 | +0.02384 |
| 3e-6 | `finetune_nodream` | +0.29200 | −0.08066 | +0.13762 |
| 1e-5 | `finetune_free` | +0.19183 | −0.31027 | +0.22883 |
| 1e-5 | `finetune_nodream` | +0.72216 | +0.05447 | +0.32839 |
| 3e-5 | `finetune_free` | +0.62122 | −0.70320 | +0.79809 |
| 3e-5 | `finetune_nodream` | +0.94488 | +0.17400 | +0.72305 |

## Domain novelty and G1

The novelty check uses the first-day CE drop for the no-dream arm at 3e-6. Code and German come from the rate sweep. The German value measures the first full German day after six days of code. The other three use separate one-day runs from the base weights. [Pilot summary](../runs/phase1-evidence/fp16/summary.json)

| Domain | Seed-0 CE drop (nats) | Seed-1 CE drop (nats) | 0.05-nat criterion |
| --- | ---: | ---: | --- |
| Code | −0.07620 | −0.07337 | Flagged at both seeds |
| German | +0.08442 | — | Met at seed 0 |
| Dutch | +0.00979 | +0.01161 | Flagged at both seeds |
| PubMed | −0.05648 | −0.05442 | Flagged at both seeds |
| French | −0.00180 | +0.01484 | Flagged at both seeds |

All four supplemental seed-1 runs exited successfully. The summary writer initially read the seed at the wrong manifest level. The corrected summary was regenerated from the saved records and checked against each run manifest and exit status. [Seed sensitivity and cumulative usage](../runs/phase1-evidence/fp16/novelty-seed1/results.json)

Retain OLMo 2 and 3e-6 for candidate novelty checks before committing about 139 eight-GPU node-hours, or 5.8 days, to Experiment 1. Budget two node-hours for up to eight one-day probes covering four candidate sources at two seeds. Use the same 640-window day and 128-window document-disjoint evaluation set for each candidate. A newer fully open alternative is Ai2's `Olmo-3-1025-7B` base. It would need a new tokenization audit and pilot. [Ai2 model family](https://allenai.org/olmo)

- Code. Pin Julia source revisions and reserve distinct complete files for evaluation. [Julia source releases](https://github.com/JuliaLang/julia/releases)
- Dutch and French. Select new Wikipedia articles using their first revision dates after the release of the pinned OLMo 2 checkpoint. [MediaWiki revision API](https://www.mediawiki.org/wiki/API:Revisions)
- PubMed. Use abstracts for post-release biomedical articles from the PMC Open Access Subset with publication dates and licenses in the source manifest. [PMC Open Access Subset](https://pmc.ncbi.nlm.nih.gov/tools/openftlist/)

The server retains the staged inputs, original stopped run, and forward-only diagnostics under `~/dreaming-transformer-phase1`. The local evidence copy is under `runs/phase1-evidence`.

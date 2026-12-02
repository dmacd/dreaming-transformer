# Phase 0 validation

All six 38-night GPT-2 runs on `snet-cluster` passed the Phase 0 historical comparison. The one- versus two-rank Pythia 1.4B day-one check also passed. The 7B pilot awaits approval at G0. [Specification, §6](Dreaming_Transformers_8B_Specification.pdf)

## Reference inputs

The supplied `gpt2cap31.py` and the module embedded in the notebook have identical source bodies. The raw copies are in the local `data/reference/colab31` directory. The original Run 29 and Run 30 window caches were unavailable. Both GPT-2 tokenizers produced identical window hashes from the pinned dataset revisions, and an independent rebuild with PyArrow 21 reproduced those hashes.

GPT-2 validation follows Run 31. The 7B implementation uses the PDF profile. These are the protocol differences found during validation.

| Operation | Run 31 | PDF profile |
| --- | --- | --- |
| First token and seeds | Full GPT-2 vocabulary, with arithmetic seeds and shared generation RNG streams | Exclude special and added IDs at the start and hash purpose-specific seeds by day, stretch, and rank as applicable |
| Bedtime targets | Keep the bedtime teacher for live targets | Precompute top-32 probabilities and release the writer |
| KL references and classifier | FP32 log-probabilities and 0.5 unigram smoothing | Rank-local FP16 log-probabilities and add-one smoothing |
| Cache diagnostic | Notebook checks mean TV and top-1 agreement | Require maximum BF16 TV below 0.01 |
| Window deduplication | Check every eighth training position against the matching domain | Start with the stride-eight filter in §5.2, then audit and remove any shared 32-token fragment across the eight evaluation sets to meet T9 |

The reconstructed Run 31 stream contains zero exact 257-token matches against the evaluation sets and 255 training windows with a shared 32-token fragment. A strict rebuild with the GPT-2 tokenizer yielded zero shared fragments. The OLMo 2 stream requires its own build and audit.

## GPT-2 comparison

The table gives the new seed-0 result and its delta from the published mean, in nats. Timings sum the nightly training and evaluation wall times, excluding setup, checkpoint writes, and the stopped attempt. The six completed runs total 3.55 single-GPU hours.

| Model | Arm | Learned | Lost | Web end | Drift | Minutes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GPT-2 124M | `finetune_free` | 3.1021 (+0.0031) | 0.0690 (+0.0010) | 3.7792 (−0.0048) | 0.1928 (−0.0022) | 27.59 |
| GPT-2 124M | `finetune_nodream` | 3.1467 (+0.0027) | 0.2713 (+0.0043) | 3.9421 (−0.0059) | 0.4786 (−0.0004) | 8.85 |
| GPT-2 124M | `day_whole_morning_evening_dawn` | 3.1299 (+0.0049) | 0.0574 (−0.0056) | 3.7912 (+0.0062) | 0.1931 (−0.0039) | 26.52 |
| GPT-2 124M | `day_whole_ema_2day` | 3.1496 (−0.0004) | 0.0512 (+0.0052) | 3.7740 (−0.0030) | 0.1879 (+0.0009) | 32.04 |
| GPT-2 355M | `finetune_free` | 2.8620 (−0.0080) | 0.0413 (+0.0003) | 3.4652 (+0.0042) | 0.2152 (+0.0002) | 59.54 |
| GPT-2 355M | `day_whole_morning_evening_once` | 2.8613 (−0.0107) | 0.0360 (−0.0060) | 3.4653 (+0.0033) | 0.2271 (+0.0081) | 58.73 |

The 124M no-dream arm forgot 3.93× as much as the nightly dreaming arm, above the required 2.5×. The largest absolute historical difference in any reported cell was 0.0107 nats. Each run saved 39 records, from base evaluation through night 38, and both sets of records rendered with the original Colab report functions.

## Engineering checks

| Check | Evidence |
| --- | --- |
| T1–T3 | Exact full-size schedule budgets, immutable fixed teachers, and one EMA update per step. |
| T4 | Bitwise single-process agreement on the tiny fixture after matching the CPU teacher forward shape. Frozen live and precomputed targets gave identical day-one CE and probes in a two-rank Pythia 1.4B smoke run. |
| T5 | Same-state, equal-plan day-one dream pools matched by hash in the tiny runs. |
| T6 | CPU scientific metrics matched bitwise through night 8 after restoring the night-4 checkpoint. The two-rank EMA run had zero CE difference through night 8. |
| T7–T8 | The tiny model passed the BF16 cache check and fixed-prefix sampling test. The original GPT-2 code on this node gave BF16 cache mean TV of 0.028 at 124M and 0.027 at 355M. Its corresponding maximums were 0.137 and 0.240. The PDF profile checks the actual writer for maximum TV below 0.01 before training. |
| T9 | Stream quotas, disjoint window allocations, tensor hashes, and full-position deduplication were verified. The legacy overlap counts are recorded above. |
| T10 | One-rank serial and two-rank FSDP2 runs matched Pythia 1.4B text and dream losses and every gradient element at matched BF16 forward shapes. With a fixed pool and FP64 accumulation of the scalar clipping norm, the full 388-step day matched within 0.00000012 nats on all probes and held-out CE. Model gradient reductions and Adam use FP32. |

All 21 automated tests passed in the locked cluster image, including a regression test for the domain-transition guard. The BF16 weights exported by a two-rank tiny run were readable at night 0 and night 1. A two-rank tiny OLMo 2 run completed training, checkpointing, and BF16 export. Its cached and uncached probabilities matched on the test prefix.

The first timed `finetune_free` day took approximately 43 seconds at 124M and 94 seconds at 355M. On identical data and hardware, the port matched the original Colab implementation's day-one CE within 0.000001 nats at night for both model sizes and within 0.00005 nats across the three daytime checks.

The first 355M D-once attempt stopped on the third German update at night 7. Its CE was 3.9227 nats, compared with held-out German CE of 3.6401 and preceding German batch losses of 3.6480 and 3.7830. The guard had used the 1.2815-nat running mean from Python. The text-loss baseline now restarts at each domain change. The three-times check applies within the domain, and nonfinite checks apply to every step. The stopped trace and night-6 checkpoint are archived under the suite's `diagnostics/day-once-stopped-night7` directory. The retry uses a frozen release with this monitoring change and the original data, seeds, learning rate, and optimizer order.

## Cluster measurements

PyTorch 2.9.1 with CUDA 12.8 and NCCL 2.27.5 executed BF16 operations on all eight GPUs. At a 512 MiB logical collective payload, two GPUs on the same socket took 13.38 ms for a BF16 all-gather and 13.90 ms for an FP32 reduce-scatter. Across sockets, the corresponding times were 13.64 ms and 14.95 ms.

An idle eight-rank test stalled both with the default path and with `NCCL_P2P_LEVEL=PHB`. With `NCCL_P2P_DISABLE=1`, all correctness checks and all payload sizes completed. At 512 MiB the all-gather took 24.56 ms (21.86 GB/s of logical payload) and the reduce-scatter took 26.29 ms (20.42 GB/s). Use this validated transport for the initial eight-rank pilot and account for its measured rate in the projection. [NVIDIA NCCL 2.27.5 environment variables](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2275/user-guide/docs/env.html#nccl-p2p-disable)

An eight-rank synthetic OLMo 2 run also passed with this transport in a network-disabled container. The launcher uses a static IPv4 loopback rendezvous and `NCCL_SOCKET_IFNAME=lo`, which avoids the container hostname lookup that stalled the first attempt. The two-night EMA run produced identical scientific records and identical exported BF16 weights after restoring the night-1 checkpoint. Its two uneven dream pools exercised rank-dependent allocation. The cluster run is in `~/dreaming-transformer-phase0/runs/phase0-eight-rank-smoke`, with a local copy in `runs/phase0-evidence/diagnostics/eight-rank-smoke`.

The current package was rebuilt and smoke-tested from the installed CLI as `dreaming-transformer:phase0-verified` on `snet-cluster`.

## Run locations

The single-GPU runs used frozen source under `~/dreaming-transformer-phase0/releases` on `snet-cluster`, with the last arm using `colab-2`. The server completed the suite at 03:26:44 UTC on November 18, 2026 and generated the reports from a detached session. Status, manifests, recovery checkpoints, nightly records, and reports are in `~/dreaming-transformer-phase0/runs/colab-phase0`. A local copy of the final reports and trace records is in `runs/phase0-evidence/colab`. The launcher applies a six GPU-hour wall-clock guard for a sequential invocation. [Phase 0 launcher](../scripts/run_colab_validation.sh)

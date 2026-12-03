# Dreaming Transformers experiment implementation plan

The eight L40S GPUs on `snet-cluster` are a viable candidate for full-parameter OLMo 2 7B training. Validate the GPT-2 port first, then use the 7B pilot to measure peak memory and runtime on this node. Ben Goertzel makes the decisions at G0 through G3. This plan follows the [7–8B implementation and experiment specification, v1.0](Dreaming_Transformers_8B_Specification.pdf).

The [Phase 0 validation record](phase0_validation.md) documents the GPT-2 replication. The [Phase 1 pilot report](phase1_pilot.md) records the real OLMo 2 timings, FP16 sampler approval, learning-rate recommendation, and domain evidence for G1.

## Cluster inventory

Verified over SSH on November 17, 2026.

| Resource | Observed on `snet-cluster` |
| --- | --- |
| Host | `training-poc-1`, Ubuntu 24.04.5 LTS |
| GPUs | 8 × NVIDIA L40S, 46,068 MiB visible per GPU and 45,509 MiB free per GPU at inventory time. 0% utilization and no reported compute processes. |
| CUDA and fabric | Driver 620.70.06, CUDA driver API 13.5, compute capability 8.9. PCIe links support Gen4 ×16. GPUs 0–3 and 4–7 sit on separate NUMA nodes. Both `nvidia-smi` and the CUDA driver API reported peer access for every pair. |
| CPU and RAM | Two AMD EPYC 9374F sockets, 64 physical cores and 128 logical CPUs, about 1.5 TiB RAM and 756 GiB host `/dev/shm`. The inspected SSH cgroups had no CPU or memory quota. |
| Storage | The writable home filesystem has 1.7 TiB free. `/data` has about 7.0 TiB free on an ext4 RAID 0 of two Samsung SSDs. The SSH account lacks write access to `/data`. |
| Runtime | Docker is accessible and the NVIDIA runtime is registered. The only cached image listed was `ubuntu:24.04`. System Python 3.12.3 has no PyTorch, Transformers, Datasets, or pip. `nvcc` and Slurm commands were absent from PATH. `tmux`, `rsync`, and `numactl` are available. |
| Network | The host reached the PyPI, PyTorch wheel index, and OLMo 2 model pages over HTTPS. |

The L40S supports BF16 and uses PCIe without NVLink. The cross-socket all-gathers, gradient reduce-scatters, and repeated EMA replica refreshes are the main throughput risks. Peer access verifies connectivity. The pilot still needs to measure collective bandwidth, training memory, and end-to-end time. [NVIDIA L40S specifications](https://www.nvidia.com/en-us/data-center/l40s/) · [NVIDIA NCCL diagnostics](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html)

Repeat the inventory with the existing probe.

```bash
ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes snet-cluster \
  'PYTHONDONTWRITEBYTECODE=1 python3 -' < scripts/inspect_host.py
```

## Phase 0 implementation

### Reference and runtime

1. Obtain `gpt2cap31.py` and `pct_sleep_colab31.ipynb`. Neither surfaced in the local project search, the bounded remote search, or GitHub file search. Obtain the companion background PDF for context and the original GPT-2 window caches if available. Rebuild the caches from the notebook when needed. The reference module governs algorithm semantics. Match its event traces, sampling, data splits, and record schema before certifying the port.
2. Pin a CUDA-enabled PyTorch container by digest and lock Transformers, Datasets, tokenizer, and test dependencies. Use Docker's NVIDIA runtime and explicit shared memory and cache mounts. Smoke-test BF16 computation, FSDP2, `torchrun`, NCCL, and distributed checkpoint save/load. Start in a project directory under the writable home filesystem. Use a provisioned project directory under `/data` for larger runs if available. Benchmark checkpoint I/O on the chosen mount and copy retained outputs to durable storage. [PyTorch installation guide](https://pytorch.org/get-started/locally/) · [PyTorch distributed checkpoint documentation](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)
3. Benchmark NCCL all-gather and reduce-scatter on two GPUs within a socket, two across sockets, and all eight. Use payloads representative of the model's FSDP groups. Record bandwidth, rank affinity, and PCIe speed under load. Start production with one `torchrun` process per GPU in an SSH-independent `tmux` session. Confirm node availability before each run. [NVIDIA NCCL tests](https://github.com/NVIDIA/nccl-tests)

### Data and scheduling

- Build a data module that reads the notebook's source order and §5.2 fallbacks, pins each dataset revision, and records the split, configuration, field, and tensor SHA-256. Reserve eight 128-window evaluation sets at document boundaries. Tokenize with the target model, append EOS between documents, and cut non-overlapping 257-token windows. For WikiText use the reference's 500-line chunks without EOS, and reserve 1,024 train windows for the dream classifier. Verify the data hashes before every run.
- Encode §5.1 as a 38-day manifest. Use 9,600 code, 6,720 German, 2,880 Dutch, 4,480 PubMed, and 640 French windows. Preserve the German/Dutch mixtures on days 15–17 and the code/PubMed mixtures on days 28–29. Each day consumes 640 new windows. A seeded permutation sets aside 32 and orders 608 into 38 arrivals. The same seed gives every arm the same split and arrival order. Give the trainer access to the current day's training windows and its own anchor's dreams. The rolling and stored-replay experiments explicitly extend that access.
- Build a pure scheduler that emits text, dream-writing, dream-update, probe, and checkpoint events. Check exact cumulative rounding and trailing repeat placement for the 10-stretch schedule. Test the 10/19/29 arrival marks, independent evening shuffles, and three exposures for every training window in the core comparison. Derive reproducible RNG streams by the reference's purpose tags, day and seed, and by rank for distributed generation. Keep arm names out of seed derivation and pin world size, rank ordering, generation batching, and the determinism settings of §4.5.

### Training and evaluation

- Implement one text-loss path and one dream-loss path. Text uses mean next-token cross-entropy on 16 × 256 predictions per global step. Dream writing uses a uniformly selected allowed first token, then KV-cached full-softmax sampling at temperature 1. Discard the first 16 tokens of each 145-token sample. Exclude special and added IDs from the first-token draw. Apply the tokenizer's BOS convention at the model-input boundary and mask any added BOS prediction.
- Draw a fresh uniform batch of 16 dreams per dream step, without replacement within the batch. Use the teacher's top-32 FP32 probabilities and distribute its remaining mass in proportion to the learner's detached probabilities off the top 32, with the reference clamps. Use the same loss for precomputed and live targets. Apply Adam with β=(0.9, 0.999), ε=1e-8, zero weight decay, global gradient clipping at 1.0, and a constant learning rate. For EMA, update the matching FP32 local shards once after each optimizer step, including dream steps.
- Build model loading, FSDP2, and writer refresh as separate modules. Use eight ranks with two training sequences each, BF16 compute, FP32 parameters and reductions, and block-level activation checkpointing. Compute live EMA targets with a no-gradient sharded forward. Frozen morning and bedtime anchors write their pools and precompute targets before the period's first update. Store target probabilities in FP32 and IDs in int32. For distributed stretch sizes that are indivisible by eight, assign quotient and remainder by rank and gather in fixed order.
- Evaluate the five stream domains, WikiText-103, C4, and Pile-10k at night 0 and after each day. Keep rank-local FP16 full-log-probability references for KL. For base drift, generate 512 samples with stored length 257 once at setup and use the first 64. For `kl_bed`, compare on 64 held dreams using the period's frozen reference, or the morning learner for EMA arms. Probe the active domains and web before the first step, at the three arrival marks, and after the final block. For night designs, capture the pre-day probe and post-night CE. Compute dream entropy, surprisal, distinct-token share, degeneracy, and the unigram classifier's general-English share.
- Implement records, reporting, and checkpoint modules alongside the trainer. Save the learner, Adam state, EMA if used, completed day, records, and permitted replay state in sharded checkpoints every six days. Write a new checkpoint to a temporary directory, verify completion across ranks, and publish it atomically before retiring the prior one. Resume at the next dawn and regenerate pools from the saved weights and seeds. Reconcile records by night to avoid duplicates after interruption.

### Validation and G0

| Step | Acceptance evidence |
| --- | --- |
| Tiny model | Use a 2–4-layer model on CPU or one GPU for an eight-day validation. Check exact plans, budgets, anchor immutability and EMA updates, pool hashes, and data isolation. Require bitwise single-process parity for precomputed versus live frozen targets and for the metrics on nights 5–7 after interrupting on day 5 and resuming from day 4. Require maximum BF16 cache TV distance < 0.01 and the fixed-prefix 10,000-draw sampler test at p > 0.01. |
| GPT-2 port | Run one seed over the full original stream at 3e-5. For 124M run N, N without dreams, D-eve, and A-ema. For 355M run N and D-once. Compare each row against §6.3 with tolerances of 0.04 learned, 0.04 lost, 0.03 web end, and 0.05 drift, all in nats. At 124M, require no-dream lost ≥ 2.5× N lost. |
| Distributed parity | Run the 1–2B day-one check on one and two GPUs with identical global input tensors and fixed dream pools for the loss and gradient comparison. Require T10 parity within BF16 noise, precomputed/live CE and probe differences ≤ 0.002 nats, and resumed CE differences ≤ 0.001 nats. Test rank-seeded generation separately within a fixed world size. |
| G0 | Submit the T1–T10 results, GPT-2 comparison, timings, and discrepancies against the reference to Ben. Obtain approval for Phase 1. |

Resolve the checks that depend on reference semantics early. Verify day-one pool hashes for equal plans and equal writer states. Later EMA stretches use an updated writer, so document which writes qualify for bitwise comparison. Check the reference's RNG consumption when N interleaves dreams between text shuffles. Audit every 32-token position for held-out overlap in addition to reproducing the reference stride-8 filter. If that audit finds a retained overlap or the code and specification disagree, report the discrepancy before freezing the stream. The rendered pseudocode places `day_plan`'s return after its loop and applies the dream loss and step to both target paths.

## Phase 1 OLMo 2 pilot

Use `allenai/OLMo-2-1124-7B` base. The Hub lists revision `7df9a82518afdecae4e8c026b27adccc8c1f0032` and about 7.30B parameters. Verify the revision and tokenizer at load time and pin them in the manifest. Present Ai2's newer `allenai/Olmo-3-1025-7B` base as an option at G1. [OLMo 2 revision and parameter metadata](https://huggingface.co/api/models/allenai/OLMo-2-1124-7B) · [OLMo 3 model card](https://huggingface.co/allenai/Olmo-3-1025-7B)

1. **Time day 1.** Use seed 0 and a common provisional rate of 1e-5. Run the five core arms plus D-eve with a frozen live morning teacher. Record night-0 CE, the T2–T5 findings, and per-rank peak allocated and reserved memory. Time text updates, dream updates, writer refresh, generation, target forwards, probes, evaluation, and checkpoint I/O separately. Include an eight-rank checkpoint restore exercise.
2. **Select the learning rate.** Run N and N without dreams for days 1–9 at each of 3e-6, 1e-5, and 3e-5 using seed 0. Report nightly CE, code taught (night 6 minus night 0), German change (night 9 minus night 6), web rise at night 9, losses, and gradient norms. Recommend the largest rate at which N stays stable and web rise is ≤ 0.05 nats. If instability warrants a warmup, propose the common 10-step warmup at G1.
3. **Check novelty.** Use the sweep to measure first-day code and German gains at the recommended rate. Run one day each of Dutch, PubMed, and French from base, without dreams, at that rate. Flag a first-day held-out CE drop < 0.05 nats and present any substitution for Ben's decision. Report pretraining overlap where it can be measured.
4. **G1.** Submit the pinned model, tokenizer and night-0 table, T2–T5 results, timings and VRAM peaks, L40S cost projection, learning-rate and novelty tables, and any model or domain alternatives. Ben approves the model, rate, data, and compute budget for Experiment 1.

### Memory and runtime on the L40S

| Allocation at a conservative 8B parameters | Approximate per GPU |
| --- | --- |
| Sharded FP32 learner, gradients, and two Adam moments | 16 GB |
| Sharded FP32 EMA, in EMA arms | 4 GB |
| Temporary full BF16 writer | 16 GB |
| OLMo 2 KV cache for 16 / 32 sequences at 145 positions | 1.22 / 2.43 GB |

Start generation at 16 sequences per GPU. The OLMo 2 cache has 32 layers and 32 KV heads at width 128. Gradients can be released before a writing event. Gather one parameter at a time for each writer refresh, and release the writer and KV cache before backward. Keep the frozen target cache after releasing the writer. Profile the live EMA path with teacher and learner forwards serialized. Compare block resharding with retaining gathered weights through backward if memory permits. Also test resharding to four ranks if the pinned FSDP2 version supports it and the groups align with the two sockets. Freeze the validated policy for the comparison. [OLMo 2 configuration](https://huggingface.co/allenai/OLMo-2-1124-7B/blob/main/config.json) · [FSDP2 sharding policy](https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html)

Budget up to 128 GB for a resumable checkpoint and another 128 GB during replacement. The 15 seed-0 snapshots plus base use up to 256 GB at 8B, or 304 GB with the optional arm. Reserve roughly 1 TB for sequential runs, snapshots, caches, and working space. Use I/O measurements to choose the run filesystem.

Project the pilot sweep and novelty runs from the six timed days. The specification budgets about two H100 node-hours for the pilot. Project Experiment 1 as twice the sum of the five arm-specific 38-day runtimes, plus one-time setup, the six periodic checkpoint writes per pair, and weight exports. A mean of 5, 10, or 20 minutes across the 380 arm-days would yield about 32, 63, or 127 L40S node-hours before those extras. The specification budgets 10–16 H100 node-hours for that comparison.

Stop and report a projection over 1.5× the specification's estimate and obtain an explicit L40S budget before continuing. During execution, stop and report an invariant failure, NaN/Inf, a loss spike over 3× its running mean, a material protocol ambiguity, or a forecast above 1.5× the approved budget.

## Experiment 1 core replication

The active 7B run uses the five required conditions, seeds 0 and 1, the pilot learning rate of 0.000003, and the expanded Dutch source. The researcher's decision on November 23 deferred additional historical-replay experiments. The five-condition run is projected at 139 eight-GPU node-hours before exports and checkpoints. [Active schedule and measurements](experiment1.md)

| Arm | Implementation |
| --- | --- |
| `finetune_nodream` | N. Three shuffled passes at night, 114 text steps. |
| `finetune_free` | N. Three shuffled passes at night with the bedtime anchor. Interleave one dream step per text step and finish with a block of 160. |
| `day_whole_morning_evening_dawn` | D-eve. Use dawn targets and repeat arrival c at c+2 and c+4. Interleave dreams and finish with the evening block. |
| `day_whole_morning_evening_once` | D-once. Train each arrival once, then do two shuffled evening passes. Use dawn targets throughout, with interleaved dreams and the final block. |
| `day_whole_ema_2day` | A-ema. Use bunched repeats in 10 stretches, refresh each pool from the EMA at stretch start, teach live with τ=776, and split the 160 block steps across microsleeps. |
| `day_whole_morning` (optional) | D-mic. Use the spread schedule with all stretch pools and targets written at dawn by the same morning anchor. |

Each dreaming day must account for 114 text steps, 114 interleaved dream steps, 160 block dream steps, 2,048 training dreams, and 64 held dreams. That is 466,944 text predictions and 561,152 dream predictions. Complete every core arm at seed 0 before starting seed 1. Save BF16 weights at nights 12, 26, and 38 for seed 0 of every arm, plus the base snapshot.

At **G2**, report whether lost and web rise are at least twice as large with plain fine-tuning as with N. Check whether D-once is within 0.02 nats of N on learned, lost, and web end and delivers at least 90% of N's post-night first-day gain by evening. Compare the D-eve learning gap with 0.026 and 0.163 nats at 124M and 355M. Compare the A-ema gap and web rise with the 355M references of 0.30 and 0.13 nats, with 0.09 nats of web rise for N. Report results by seed and their standard deviations. Ben selects the follow-up experiments at G2.

## Experiments 2 through 6

### Experiment 2 always on with rolling revisits

Add `day_whole_ema_rolling` with τ=776 and 1552, both seeds. Keep the current and two previous training days. Shuffle the prior days together and interleave one arrival batch with up to two revisit batches. Day 1 has 38 text steps, day 2 has 76, and subsequent days have 114. Match the interleaved dream count to the text count and allocate the 2,048 dreams and 160 microsleep steps proportionally across four-arrival stretches. Checkpoint the two-day buffer and report incomplete revisits for the last two days. Compare with the saved N, D-once, and A-ema curves for learning, retention, and intraday web CE.

### Experiment 3 calibration baselines

Run `replay_stored` and `once_nodream` with both seeds. For stored replay, use a 4,096-window reservoir sampled uniformly from past learned windows and replace each N dream step with a 16-window replay text step starting on night 2. Update the reservoir after each day's training and checkpoint its sample count. Mark the stored-data arm as violating the no-archive rule in every table that includes it. For `once_nodream`, use D-once's text timing and shuffles with zero dream updates. Report prediction counts and elapsed time alongside retention because the baselines differ in optimizer work.

The two-seed Dutch-to-German study compared dreaming with two historical replay schedules at equal measured GPU time over a two-day switch. [Focused replay results](retention_comparison.md)

### Experiment 4 capability evaluation

Use a pinned LM Evaluation Harness version, the base snapshot, and the 15 seed-0 snapshots from Experiment 1 (18 with D-mic). Measure MMLU and WinoGrande at 5-shot, HellaSwag and ARC-Challenge at 0-shot with normalized accuracy, and GSM8K at 5-shot with flexible extraction. Measure greedy HumanEval pass@1 in an isolated code runner, Belebele in German, Dutch, and French, and PubMedQA's labeled subset. Pin task revisions and scoring settings. Report score changes from base for every arm and checkpoint. A BF16 snapshot can be evaluated on one L40S if it fits the task's inference workload. [LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness)

### Experiment 5 long post-cutoff stream

At **G3**, submit sources and licenses, the verified model cutoff and publication date range, daily quotas, monthly holdouts, the probe-generation and answerability checks, and the arm list. Build the approved stream in date order for about 180 days of 640 windows, 608 used for training. Use dated news, scientific abstracts, and code as candidate sources. Plan for N, N without dreams, D-once, Experiment 2's best rolling design, and stored replay, with two seeds.

Generate about 20 probes from each day's training material and 20 from comparable held-out material using a separate offline model. Score all accumulated probes nightly by correct-answer log-likelihood against three distractors. Report day-after acquisition, retention by age, and the held-out control, plus daily source/month CE, general English, and a reduced capability suite every 30 days. Budget scoring separately from training. At 40 new probes daily, the full schedule entails about 652,000 probe-night evaluations per run before accounting for the four candidate answers.

### Experiment 6 variants

- **6a LoRA.** Implement rank 64–256 adapters on the linear layers with a frozen base. Compare N and D-once with their full-parameter counterparts on learning, retention, memory, and cost. Fixed anchors snapshot the adapters with the shared base. Any selected EMA arm averages adapter weights only.
- **6b Instruction-tuned.** Pin an instruct checkpoint such as `allenai/OLMo-2-1124-7B-Instruct`. Run the approved arms, add IFEval to Experiment 4's evaluation, and test dreams seeded by the chat template's user-turn opening.
- **6c Long windows.** Use 152 training windows of 1,025 tokens, with four text sequences per global step. This gives 38 arrivals and 4,096 predictions per text step. Confirm the holdout count and dream-batch definition at selection. Using 160 total windows and holding out eight would preserve the 5% holdout fraction. Test a four-rank run with a matched four-rank 256-token control for memory and parity.
- **6d Rate sensitivity.** Re-run the selected design at 0.5× and 2× the approved rate and compare with its original record.

The specification budgets approximately 4–7 H100 node-hours for Experiment 2, 4–6 for Experiment 3, 5 for Experiment 4, 45–75 plus evaluation for Experiment 5, and 5–10 for Experiment 6. Use the pilot's per-component timings and workload-specific measurement for L40S projections.

## Run artifacts and reporting

- In `runs/manifest.json` record the code commit, package versions, image digest, model and data revisions, data hashes, vocabulary, special IDs, BOS convention, hardware, world size, seeds, and learning rate. Save each experiment's `results.json` in the reference's arm → seed → night-record schema and verify it with the original reporting functions. Keep per-pair logs, timing and memory records, and samples of three decoded dreams per pool truncated to 64 tokens. Publish completed records and validate exports before deleting finished training checkpoints.
- Generate `summary.txt` and `figures/` from records alone. Produce tables A–G from §10, including learning, forgetting, drift, phase gains, same-day gains, within-day web CE, dream health, cost, and benchmark changes. Plot web CE by night, learned versus lost, the new-domain same-day curve, gains by domain, and general-English dream share by night.
- Derive `learned` from domain CE at first phase ends (nights 6, 12, 20, 26, 27). Derive `lost` as mean night-38 domain CE minus learned, and `taught` as phase-end CE minus pre-exposure CE. Report same-day gain by first exposure (days 1, 7, 21, 27), returns (13–14, 30–38), and all days. Report seed counts and standard deviations alongside the headline comparisons.

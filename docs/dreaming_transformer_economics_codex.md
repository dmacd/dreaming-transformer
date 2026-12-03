# Dreaming Transformer economics on OAKS: Codex implementation brief

## High-level audit summary

**Goal.** Find the least cumulative compute observed for each method while it learns incoming knowledge and preserves previously acquired, explicitly contextualized knowledge. Optimize each method independently. Report a measured frontier under a finite search allowance; do not claim a global minimum.

**First experiment.** Use OAKS-BABI, initially 32 consecutive native chunk arrivals per world, with pretrained GPT-2 124M. Use one world per trajectory, separate worlds for preparation, tuning, and confirmation, and two held-out world/seed pairs for confirmation. Preserve the raw stream, including distractors. OAKS-Novel is a follow-on.

**Four method families.** Dreaming Transformer; all-history experience replay with an optional cached-output-distillation variant; OSFT; and causal retrieval with one shared language-model reader. SEEKR is an additional replay-family candidate only if a faithful working port fits preflight. Exclude task-specific expert/adapter banks and inference-time selection among them. Content retrieval from a shared archive is admissible: it does not select a specialized task model. Growing storage is unrestricted.

**Critical benchmark adaptation.** Native OAKS asks for the state supported by the source prefix seen so far. Correct answers can change. Preserve this current-state evaluation, and add explicitly dated historical queries: “According to world W through source chunk U, …”. A correct update to a current answer is not forgetting. Historical answers remain fixed because their source cutoff remains fixed. Call the resulting experiment an OAKS-B adaptation, not a reproduction of its published scores.

**Performance bounds.** Proposed first operating point: acquire at least 90% of a generous cumulative-prefix reference's gain over a no-learning control, separately on answerable questions and recently changed/newly answerable questions; lose at most five accuracy percentage points from the best earlier score on each registered historical cohort. Apply the bounds to all registered audits, not only the final average. Freeze these choices before searching methods. References must demonstrate useful absolute competence and measurable learning.

**Compute.** The primary economic unit is inclusive, measured forward-pass equivalents on the experiment machine: occupied time of a fixed one-GPU worker divided by the measured time for one standard GPT-2 forward. This includes CPU indexing, lookup, transfers, and stalls. Also publish arithmetic forward-pass equivalents, using the same fixed reference computation, to explain model work independently of hardware utilization. Never add the two measures. There is no storage-cost objective.

**Queries matter.** Primary cumulative cost includes updates plus 32 prescribed queries after every arrival: 16 current-state and 16 historical. Show update-only cost separately. All retrieval, reader context processing, generation, dream writing, teacher scoring, decompositions, and method-required validation are charged.

**Six-hour limit.** Eight GPUs give at most 48 GPU-hours of capacity, including setup, qualification, tuning, references, confirmation, scoring, and delivery. Plan 30 minutes setup, 60 minutes qualification, 150 minutes search, 75 minutes confirmation, 30 minutes analysis, and 15 minutes reserve. One GPU per job; parallelize trials. Choose the final workload from measured complete-run cost, not peak hardware specifications.

**Qualification is decisive.** GPT-2 must demonstrate both evidence-reading ability and the ability to turn raw-text exposure into usable current/historical knowledge. If that fails, try one declared small-model fallback for every method. If qualification still fails within the budget, report that result and the completed diagnostics. Do not declare a CL winner on a task the models never learned.

**Deliverable.** Cost-versus-arrivals plots at fixed competence bounds; current/historical performance trajectories; a cost breakdown; all attempted configurations; two untouched confirmation trajectories per method; and a reproducible manifest. No experimental results have been measured in preparing this brief.

## 1. Mission, scope, and source authority

Implement and execute this brief when it is handed to the experiment agent. Work autonomously within the six-hour host deadline, using an isolated branch or worktree if a repository is supplied. Reuse correct code and record patches. Begin the clock at implementation/preflight, including installation, downloads, compilation, and repairs. Do not start the clock after these steps.

This brief governs the comparison. The supplied Dreaming documents govern the algorithm's operation. Their original large-model scope, matched-step experiment, restrictions on stored-data opponents, and prohibition of per-arm tuning do not govern this new economic experiment. Preserve the Dreaming arm's own restrictions while giving its competitors their allowed storage.

Do not run a new 7B scaling experiment, assume external credentials, disturb unrelated GPU jobs, or send messages to other people. Routine reversible implementation work and optimizations are part of the assignment. An unavailable dependency, incorrect implementation, failed qualification, or exhausted search is a distinct outcome from a method losing a valid scientific comparison.

### Required sources

Read the supplied private documents:

- `Continual_Learning_via_Dreaming_Transformers.pdf`.
- `Dreaming_Transformers_8B_Specification.pdf`.
- Locate `gpt2cap31.py` and `pct_sleep_colab31.ipynb` with `rg --files` in the supplied repository. The specification identifies them as reference code. They were not available in the inspected materials. If absent, label the implementation “specification-derived”; do not claim verified reproduction of that code.

Use these primary public sources and pin the revisions actually executed:

| Source | Use |
| --- | --- |
| [OAKS final ACL paper](https://aclanthology.org/2026.acl-long.1956/) and [PDF](https://aclanthology.org/2026.acl-long.1956.pdf) | Benchmark semantics, final metrics, native baseline comparisons |
| [OAKS code](https://github.com/kaistAI/OAKS) | Inference prompts, implementation reference |
| [OAKS data](https://github.com/adobe-research/OAKS) | Released raw chunks and privileged evaluation annotations |
| [OSFT final paper](https://proceedings.iclr.cc/paper_files/paper/2026/file/22620cccae29bbb3f18d226ea0320ff5-Paper-Conference.pdf) | Single-predictor subspace-preserving method |
| [OSFT implementation](https://github.com/Red-Hat-AI-Innovation-Team/mini_trainer) and [OSF documentation](https://huggingface.co/docs/peft/main/package_reference/osf) | Implementation and rank semantics |
| [SEEKR paper](https://aclanthology.org/2024.emnlp-main.190/) and [code](https://github.com/jinghan1he/SEEKR) | Optional replay/output/selected-attention distillation challenger |
| [Dark Experience Replay paper](https://proceedings.neurips.cc/paper/2020/hash/b704ea2c39778f07c617f6b7ce480e9e-Abstract.html) | Motivation for separately labeled cached-output replay adaptation |
| [GPT-2 model](https://huggingface.co/openai-community/gpt2) | Initial model and tokenizer |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | Declared small-model fallback |
| [PyTorch FLOP counter source](https://github.com/pytorch/pytorch/blob/main/torch/utils/flop_counter.py) | Arithmetic instrumentation and coverage audit |

The inspected OAKS code commit was `c1a76e66b5b2276973ee8ee3de7063721e22a88f`; the inspected data commit was `0bbc4b3877eae5f9335f07c5e485aabf1d9136e9`. Verify availability and pin an explicit commit rather than relying on mutable default branches. Count and hash the downloaded records: paper and repository summaries disagree about some dataset totals.

### What “strongest baseline” means here

There is no verified GPT-2-scale OAKS gradient-CL winner established by the retrieved literature. The native OAKS paper evaluates ways to use incoming context and external memory, rather than establishing a weight-update CL leaderboard.

In its controlled Qwen2.5-7B-Instruct OAKS-B comparison, RAG using 30 retrieved chunks scores 32.4% overall; MemAgent scores 31.3%, rolling context 27.6%, and accumulated context 24.7%. MemAgent leads the frequent-change subset, 29.1% versus RAG's 27.5%. This motivates causal retrieval, not a universal superiority claim or a prediction for GPT-2. [OAKS, Table 4]

Replay is necessary because storing all history does not mean replaying all history. OSFT supplies a qualitatively different, replay-free challenger. SEEKR is a credible stronger-distillation candidate from other benchmarks, but its TRACE results do not establish OAKS superiority. Admit it within the replay family's existing allowance if a correct port is ready; otherwise explicitly list it as untested. Do not rename ordinary cached-logit replay “SEEKR.”

## 2. Data protocol and what OAKS tests

### 2.1 Initial scope

Use OAKS-BABI first. Its changing synthetic facts support controlled state tracking and integration across source chunks. Preserve distractor prose, question types, and source order. OAKS-Novel adds narrative interpretation and possible pretraining familiarity; defer it until the learning and accounting protocol is working.

OAKS is appropriate for testing acquisition of changing knowledge, persistence under distraction, and integration of information across a stream. It is not by itself a general test of all continual-learning skills, task transfer, or preservation of broad pretrained capabilities. Adding weight updates and historical queries changes the protocol and must remain visible in every report.

Ben's early returning-domain language-model stream remains useful for checking that Dreaming preserves prior behavior while learning new text. Its domain structure and losses do not establish competence at explicit factual updates, historical questions, or cross-chunk reasoning. Use it as a short mechanism check if the reference implementation already supplies it, not as the primary evidence for this economic claim. [Private Dreaming report and specification]

One trajectory contains one world. Use several worlds across tuning and confirmation rather than treating heterogeneous domains as separately routed tasks. Interleaving worlds is a follow-on; it must preserve each world's local source order.

### 2.2 Parse the actual schema

The BABI JSON stores examples containing `meta` and `data`; `data` contains `chunks`, `facts`, and `qas`. Question text is a key in `qas`. A question record contains `question_id`, `question_type`, and `chunk_to_answer`. Answers can be lists of acceptable strings.

Sort chunk keys numerically. They are zero-based strings: four arrivals means keys `"0"` through `"3"`, and the answer at cutoff four comes from `chunk_to_answer["3"]`. A missing `facts` entry does not mean a raw chunk is absent. Validate actual keys and counts before building the stream.

The first inspected world, OAKSB00, contains 62 chunks and 111 questions. Thus “64 arrivals” is not universally available. Start with the first 32 contiguous chunks of each selected world, and shorten the common horizon if any world lacks it. Do not skip intervening chunks, select only fact-bearing chunks, reorder facts, or treat a paper's average number of chunks as a fixed dataset dimension.

Do not assume the existing scripts are an executable end-to-end harness. Inspect parser arguments, paths, rolling-window behavior, schema versions, and metric definitions. Build a thin adapter against the final paper and pinned data rather than inheriting obsolete evaluator behavior.

### 2.3 Information available to each learner

Online training receives only arrived raw `chunks` and public source metadata. It does not receive `facts`, `chunk_to_answer`, `option_sources`, change-point labels, gold evidence, or evaluation answers. Those are evaluator-only annotations.

Tag each training window with world ID and its source-chunk index. Repeat the metadata after splitting a chunk. Train on all raw content, initially in 256-token prediction windows with a documented boundary/overlap rule. Do not truncate a 2k-token arrival to one 256-token window. Mask padding and metadata positions as declared; apply the identical data transformation to all weight-update methods.

The source index identifies position in the received text, not necessarily physical event time. This distinction is especially important if novels are added later.

Replay may keep all past raw windows. Retrieval may keep and index all arrived raw text. Historical inference with cutoff U may retrieve only text through U, even if the system has subsequently observed more. No index may see future text before arrival. Dreaming retains only its declared current-period material and dream cache, not an undeclared historical archive.

### 2.4 Shared preparation and model qualification

Partition world IDs by a fixed hash before preparation. Reserve disjoint sets for shared warm-up, calibration/search, and final confirmation. Choose two distinct final worlds; pairing two optimizer seeds on one world is not a substitute. Record all IDs. If too few disjoint worlds exist, report that limitation and use an explicitly smaller claim.

A short shared warm-up may teach question answering, state persistence, changing states, and historical cutoff semantics on preparation worlds. Include historical answers that differ from the latest answer. This may use those preparation worlds' annotations, with the supervision and cost disclosed. It must not use calibration or final-world answer timelines. Save exactly one common warmed initialization for all methods.

Warm-up is preparation, not a new unlimited training campaign. Start with GPT-2 124M. If it fails the gates below, allow one fallback, Qwen2.5-0.5B-Instruct, provided every method can use it and the complete schedule still fits. This is a small-model alternative rather than a GPT-2 reproduction. Keep the fixed GPT-2 accounting denominator. Do not keep trying architectures until one favors a method.

Perform both gates on calibration worlds:

1. **Reader gate:** answer current and historical questions when complete relevant observed evidence is supplied. Include integration and true answer changes. Gold evidence may construct this diagnostic only; it is not a deployed baseline or online training source. If evidence does not fit the common context, mark the gate unavailable for those probes rather than silently remove necessary evidence.
2. **Parametric-learning gate:** starting from the common initialization, generously fit the cumulative raw prefix, then answer current and historical questions without supplying the prefix at inference. No gold final-world or calibration-world QA labels enter this fit. A learner that can read evidence but cannot acquire usable information from raw-text training has not qualified for a parametric CL comparison.

Use a small, predeclared reference recipe grid on calibration worlds, for example learning rates 3e-5 and 1e-4 with checkpoints at 1, 3, 8, and 16 prefix passes. Early-stop recipe exploration at the qualification deadline. Select the recipe on calibration evaluation only, then freeze it for final worlds. References are generous attainable controls, not proven upper bounds.

Proposed qualification defaults: reference accuracy at least 30%, and at least 10 percentage points above the stronger no-learning control, on the registered answerable and changed-answer probes. These are screening choices, not published small-model OAKS results; 90% of such a reference's gain must never be described as 90% question-answer accuracy. Inspect counts and paired uncertainty too. A cohort with control accuracy at least 80% and reference gain below 10 percentage points is retention-only: exclude it from the plasticity ratio, set its absolute floor to control accuracy minus five percentage points, and keep its historical retention checks. Any other cohort failing the reference gate is unqualified. Freeze this rule before final testing. Require genuine qualified acquisition probes at multiple registered cutoffs; a collection of retention-only cohorts does not qualify the learning experiment.

At the end of qualification freeze the model, warmed checkpoint, tokenizer, context cap, warm-up procedure, world IDs, arrival horizon, audit cutoffs, scoring rules, query workload, reference recipe, and competence bounds. If qualification fails, finish the instrumentation/diagnostic report instead of forcing an economic winner.

## 3. Evaluation and fixed competence requirements

### 3.1 Two kinds of questions

A **current-state query** asks what the source supports through the latest arrival. A **historical query** names a fixed earlier source cutoff. Use the same world/cutoff syntax for both so that their only semantic difference is the cutoff value.

Example: after eight arrivals, “According to world W through cutoff eight, where is Mira?” has answer A. After twelve arrivals, the current answer may be B. Correctly answering B for cutoff twelve and A for cutoff eight is successful adaptation plus retention. Demanding A for the current cutoff would incorrectly penalize learning.

Use deterministic answer generation, a shared answer-length cap initially 16 new tokens, identical stopping rules, and the final paper's normalized exact-match conventions. Verify that the cap accommodates actual accepted BABI answers during calibration. Preserve raw outputs, extracted answers, and invalid-output rates. Negative log-likelihood is a diagnostic, not a replacement for question-answer accuracy.

### 3.2 Native current-state audit

At every arrival evaluate the fixed native question panel, including unknown-answer cases, against that arrival's labels. Report native accuracy and the final paper's phase metrics:

- Acquisition latency: wrong intervals before the first correct answer within a constant-answer phase.
- Distraction susceptibility: wrong intervals after the first correct answer within that phase.
- Phase miss: the duration-weighted mass of phases never answered correctly.

A phase is a maximal contiguous run of the same accepted answer, not a separate training task. Under consistent weighting, accuracy plus these three error components equals one. Use this identity as an evaluator test. Low acquisition latency or distraction alone is not success: a never-learning model may have high phase miss.

Also report answerable-only accuracy, accuracy immediately after genuine answer changes, and results by question type. A high score from repeatedly answering “Unknown” must not qualify a method.

### 3.3 Registered historical cohorts and references

Initially register source cutoffs 4, 8, 16, 24, and 32. If the horizon changes, define the common cutoffs before tuning. The probe set at a cutoff contains questions with a known accepted answer at that cutoff; freeze the question IDs, accepted answers, and weighting. Questions for which “Unknown” remains an accepted answer are excluded from this acquisition cohort but remain in the native audit.

Register a second acquisition probe at each cutoff: questions newly answerable or whose accepted answer changed since the previous registered cutoff. Select these probes using evaluator annotations before method tuning; never expose their labels or membership to the deployed policy. Inspect sample counts during qualification. If probes are too small, aggregate preregistered adjacent intervals or enlarge the common panel before freezing. Do not remove difficult probes after seeing method outcomes.

“Changed” means a change at any intervening native arrival, including an A-to-B-to-A sequence. Canonicalize accepted-answer sets so alias ordering alone is not a factual transition. The initial preceding boundary is zero observed chunks with the declared unavailable state. A probe's target is the answer valid at its registered cutoff. List every cohort's size, weighting, attainable score increments, and qualification status: with fewer than 20 equally weighted questions, a single additional error exceeds a five-percentage-point tolerance.

Fit a separate reference from the common initialization on the cumulative raw prefix through each registered cutoff. A newest-chunk-only reference is invalid for questions requiring earlier evidence. Reference fits and predictions count toward the campaign budget. Historical retention uses the cohort and reference fixed at its creation; do not rescale an old cohort using a later, stronger model.

Define all quantities as follows:

- T: the final number of arrivals in a trajectory.
- t: the number of arrivals the learner has processed.
- u: a registered historical source cutoff, with u no greater than t.
- s(t,u): accuracy of the stage-t learner on the fixed answerable cohort asking about cutoff u.
- b(u): the better accuracy of the common warmed model without online learning and a declared no-information control, such as always answering Unknown, on that same cohort.
- a(u): accuracy of the generous cumulative-prefix reference on that cohort.
- g(t,u): acquired competence relative to the reference gain, defined by (s(t,u) - b(u)) / (a(u) - b(u)).
- P: the minimum acquisition ratio g(u,u) over all acquisition-qualified registered cutoffs and both acquisition probe types. For the changed-answer probe, calculate its own scores and reference gain in the same way. Retention-only cohorts have their separate absolute floors and are excluded from this ratio.
- F: the largest historical accuracy loss, in absolute 0–1 score units, from the best earlier audited score on the same cohort to a later score.

For F, evaluate every registered historical cohort after every subsequent arrival. For each pair (t,u), subtract s(t,u) from the maximum s(v,u) over earlier audited stages v from u through t. F is the largest such difference over the whole trajectory. Include stage u in the maximum. No forgetting score is defined before acquisition of a cohort.

The default feasibility condition is **P at least 0.90 and F at most 0.05**. Five percentage points is an absolute accuracy loss, not 5% relative loss and not 5% of the reference gain. Current-state acquisition is tested at each registered cutoff; the native audit between cutoffs remains visible but does not create an unmeasured plasticity guarantee.

Use no clipping of g and no epsilon to conceal an unusable denominator. The same qualification checks apply when frozen references are evaluated on final worlds. If a held-out reference is weak or its gain is unresolved, report native scores and an unqualified/unresolved comparison, rather than retuning the reference or bounds on final answers.

Two further reporting rules:

- Keep question-type weighting fixed. Publish the native weighting and a per-type breakdown; do not silently substitute a differently weighted aggregate.
- Show uncertainty on the complete trajectories. Resample paired question/entity groups within worlds, not question-time rows as if independent. Two final worlds support a screening result, not precise population-level confidence. Separate observed feasibility, uncertainty, violations, and missing measurements.

In each resample use the same groups for controls, references, and every learner checkpoint; recompute control maxima, reference gains, P, and F over the entire trajectory. Nonpositive or unresolved reference gains produce unresolved normalization, not clipped ratios or discarded adverse samples. Use the resulting joint statistics to distinguish supported feasibility from point-estimate feasibility; separate pointwise intervals do not establish the worst-cutoff bound.

## 4. Compute accounting in forward-pass equivalents

### 4.1 Freeze the reference unit

Use GPT-2 124M, BF16, inference mode, a batch of 32 unpadded sequences of length 256, no preexisting key/value cache, and full-vocabulary logits at every position. Pin model, tokenizer, kernel configuration, precision, and hardware. Calibrate after warm-up with synchronized repeated measurements on an isolated representative worker.

Check the reference on every GPU and repeat it near the end of the campaign. Keep one common denominator and report spread or drift rather than choosing a favorable denominator for each method. Randomize or balance GPU assignments across methods.

Define:

- tau_ref: median elapsed time for this reference batch, divided by 32.
- f_ref: counted arithmetic work for this reference batch, divided by 32.
- One reference-time FPE: tau_ref seconds of the specified worker's occupied execution.
- One arithmetic FPE: f_ref arithmetic operations, using the declared convention of two operations per multiply-add.

Keep both denominators fixed even if the common learner changes to the fallback or a retriever uses a different encoder. A forward invocation with a different batch, sequence length, or cached prefix is not automatically one FPE.

### 4.2 Primary economic measure

Each trial uses one L40 and the same fixed CPU-core/thread quota, memory policy, and I/O environment. Inspect whether the actual GPUs are L40 or L40S; do not infer throughput from the name in the request. Record the exact inventory and software.

**Inclusive FPE = occupied worker seconds / tau_ref.**

Occupied time includes every method-required stage: current learning, replay, dream generation, teacher scoring, target caching, consolidation, SVD/projections, indexing, query embedding, hashing, sorting, lookup, transfers, required serialization, and CPU/I/O stalls during the method's execution. Include preparation specific to that method.

Count overlapping CPU/GPU work through elapsed worker occupancy once. Do not add CPU time to GPU time when they overlap. No unaccounted extra workers or auxiliary GPUs are permitted in the initial campaign. Exclude scheduler queue waits, unrelated interruptions, and pauses for external benchmark auditing. A method's own required validation/controller/rollback computation is included.

This is a hardware-specific compute-service measure expressed in model-forward units. It is not a universal FLOP count. Keeping the worker allocation fixed makes access-heavy and model-heavy algorithms comparable on the machine the user actually pays to operate.

### 4.3 Arithmetic companion

Also report total accounted arithmetic divided by f_ref. Instrument actual model shapes and forward/backward graphs; include activation recomputation, optimizer operations, auxiliary models, attention projections, softmax, sampling, decompositions, and index/vector arithmetic where applicable.

Account for the executed padded shapes unless a kernel really skips the padding. Cache-aware decoding uses the actual cache length and new-token shape. Do not count every decoded token as a full 256-token prefill. Do not assume a LoRA update costs its trainable-parameter fraction of a full update. “A training pass is about three forward passes” is only a preliminary estimate, not the final ledger.

Publish unsupported-operation coverage and formulas used to fill material gaps. FLOP tools may omit unsupported work; an incomplete count must be labeled. Hashing, pointer traversal, comparisons, and memory waits cannot be made into meaningful universal FLOPs by assigning each an arbitrary multiplier. Their real cost is included in the primary measured FPE.

Validate arithmetic formulas on representative profiled operations, then disable heavyweight tracing during primary timed runs. Use cached shape-dependent counts and lightweight event logging. Disclose unavoidable instrumentation overhead rather than benchmarking the profiler.

Never sum the arithmetic and inclusive FPE columns: they describe the same work in different ways. If conclusions differ, state the hardware-efficiency tradeoff instead of claiming unqualified compute dominance.

### 4.4 Fixed deployed query workload

After every arrival execute exactly 32 prescribed queries, initially in fixed batches of 8:

- 16 current-state queries.
- 16 historical queries, cycling deterministically across registered cutoffs no later than the current arrival. Before the first historical cutoff exists, use the current cutoff.

Choose question IDs and ordering by a fixed seed independently of model predictions. Keep the list identical across methods. Queries may include native unknown cases. Historical selection uses only eligible past cutoffs. Do not change the workload to reward a method's strengths.

For each prefix, the main cumulative ledger is:

**common preparation charged once + method-specific initialization + all updates/indexing + the prescribed queries so far.**

Include retrieval, auxiliary encoders, reader prefill, and answer generation in query costs. Cache behavior is an allowed optimization if it is causal and correct. Include cutoff and model/index version in invalidation: a repeated question must not return an obsolete current-state answer. Charge cache creation and lookup.

Extra benchmark audits run on disposable copies of the deployed state, or snapshot and restore every method-visible cache and random-number state. Audit queries, predictions, retrieved passages, and memory writes must not improve the continuing trajectory for free. Correctness feedback never reaches the deployed policy. State a common warm/cold policy for system-level caches.

Baseline systems may use declared answer caches populated only by the prescribed operational queries, without correctness feedback. Primary system scores may read that legitimately acquired state; also measure uncached-answer accuracy to distinguish system retention from retention in model weights. Audit-only answers may never enter such a cache. The canonical Dreaming arm may not retain cross-period answers or other semantic memory outside its specified state; Dreaming plus a persistent answer cache would be a separately named variant. Valid transient computation caches are permitted and charged.

Report a second, update-only curve. Additional audit questions, reference fits, scorer computation, and search are campaign measurement costs, reported separately. If an operational answer also supplies an audit prediction, execute and charge it only once physically. If caches are reused between experimental candidates, still charge each deployed algorithm its logical required preparation while distinguishing actual campaign reuse.

Pretrained public checkpoints are common sunk assets. New shared warm-up is charged once per hypothetical deployment and reported as a common offset. Also show marginal online cost excluding this shared offset. Do not hide a large pretrained auxiliary encoder: count all its use under the same GPT-2 denominator and disclose its identity.

## 5. Method implementation contracts

All weight-update methods receive the same raw stream and common initialization. All systems use the same reader model, maximum inference context, answer format, output cap, and query workload. Initially retain GPT-2's 1024-token inference limit. Retrieval can fill that allowance with evidence; parametric methods do not receive uncharged source context. The fallback retains this common cap unless a new cap is frozen during qualification.

Use independent single-GPU trials. Choose batches for throughput within the common worker limit, while preserving the prescribed online query batching. Do not force equal optimizer steps, replay tokens, dream tokens, storage, or trainable parameter counts: these are controls to optimize.

### 5.1 Dreaming Transformer

Use the fixed-anchor, cached-target design. One native source chunk is initially one consolidation period. The source “day” contained much more data; scale budgets by tokens, not by blindly copying the number of dreams per day.

For each arrival:

1. Snapshot the previous deployed learner as the fixed anchor before learning the new chunk.
2. Generate dreams from the anchor, beginning with uniformly sampled vocabulary tokens excluding special/control tokens.
3. Use plain full-softmax sampling at temperature 1, with a verified key/value cache. No top-k/top-p truncation, repetition penalty, or implicit generation processors.
4. Generate 145 total tokens including the initial token, discard the first 16, and retain 129 tokens giving 128 prediction positions.
5. Run a fresh teacher forward on the retained dream's first 128 tokens, with no burn-in key/value state, matching the learner's conditioning. Cache the anchor's top 32 token IDs and their full-vocabulary probabilities at each prediction position. The source precomputes targets the same way as a dream step; do not reuse generation logits conditioned on discarded burn-in tokens. Store probabilities in FP32 and IDs in the declared integer format. Do not renormalize the retained probabilities.
6. Learn the current raw chunk and the scheduled dream batches, then complete the final dream-only consolidation block.
7. Advance the anchor only after consolidation. Replace the pool for the next period. Retain no bank of old anchors, raw historical chunks, or accumulated dreams in this arm.

A fixed anchor may be freed after its samples and targets have been cached. Count its generation and scoring regardless of residency. Use fresh random batches from the current dream pool, without replacement within a batch.

At one dream position, define p[j] as the anchor probability of vocabulary token j, q[j] as the learner probability, S as the retained set of 32 token IDs, and y[j] as the training target. The operation stop_gradient treats its input as constant during differentiation.

```text
y[j] = p[j]                                         for j in S
y[j] = stop_gradient(q[j]) * max(0, 1 - sum_S p)
       / max(1e-6, 1 - sum_S stop_gradient(q))      otherwise
```

Minimize cross-entropy against y. The tail follows the learner's detached relative proportions. It is not uniform and is not a renormalized top-32 target. A grouped-tail implementation must match the dense target's gradients when the clamp is inactive; its scalar loss need not equal the dense cross-entropy. Handle and test clamp-edge cases explicitly.

Keep Adam with no weight decay, learning rate 3e-5, gradient clipping at 1, BF16 compute, and FP32 master weights and optimizer state as one source-compatible sanity candidate. Tune the resource controls independently thereafter.

Proposed initial search supports, sampled rather than exhaustively crossed:

| Control | Initial choices |
| --- | --- |
| Current-chunk passes | 1, 2, 3, 8 |
| Learning rate | 1e-5, 3e-5, 1e-4 |
| Dream prediction tokens generated / newly arrived raw tokens | 0.25, 1, 2, 4 |
| Dream training prediction tokens / current-data training tokens | 0.25, 1, 2, 4 |
| Fraction of dream training placed in final consolidation | 0, 0.5, 1 |
| Budget schedule | Constant initially; one declared increasing schedule if needed |
| Trainable portion | Full initially; upper-half variant only if budget permits |

Use a fractional accumulator and record rounding/minimum-batch effects. Writing a dream and training on it are different costs. Preserve source sampling, dream length, and top-32 semantics initially. A source-like ratio is approximately 1.68 dream prediction tokens written per new raw token: 2048 times 128 predictions divided by 608 times 256 raw tokens. With about 2k new tokens, this is tens of dreams, not 2048 dreams per arrival. Count burn-in, teacher scoring, and reuse separately.

Do not assume constant dreaming cost preserves a fixed bound indefinitely. If searching an increasing schedule, define it before confirmation and charge its actual growth. Keep the number of schedule choices small enough to optimize the actual budgets.

### 5.2 Replay family

Retain the full raw historical archive. Train on current windows plus sampled old windows. Start with uniform-history and a fixed recency mixture as two policies; do not use hidden answer-change labels to select replay. Storing an example does not force it to be replayed.

Search current passes, learning rate, and replay prediction tokens per current-data training token in 0, 0.125, 0.5, 1, 2, and 4. Zero replay is the sequential fine-tuning control. Include both a cheap and a generous replay candidate.

An optional cached-output variant adds a loss preserving outputs cached causally when historical windows were learned. Specify whether it matches logits or probabilities, its temperature and loss, which positions it caches, and when targets were generated. Charge target creation, reads, and the loss. Label it a language-model adaptation of DER-style replay, not an exact reproduction of an image-classification result.

Historical raw event text is valid replay when its source metadata is preserved. Do not turn stale unqualified QA answers into labels for the current state. Do not use the evaluator's change timeline to erase inconvenient teacher targets.

Admit SEEKR only if its selective-head procedure and output/attention losses are implemented faithfully before preflight ends. Charge head selection, teacher inference, attention extraction, and caching; record eager-attention or kernel effects. Share the replay family's total search allowance and report each submethod by name.

### 5.3 OSFT

Use one predictor whose updates are constrained to weight-matrix subspaces that preserve selected existing directions. Follow the pinned method's initialization, decomposition, projection, and consolidation semantics. It does not need task-specific inference routing.

Check support for the selected architecture. GPT-2 uses fused Conv1D projections with orientation conventions that must be handled correctly. Verify forward equivalence of any conversion before training. In the PEFT implementation, effective_rank denotes the preserved/frozen rank; it is not LoRA's trainable rank.

Search preserved-rank fractions such as 0.25, 0.5, and 0.75, learning rate, current passes, and only decomposition schedules supported by the method. Charge every decomposition, projection, and reconstruction. If protection is refreshed at chunk boundaries, name and document that OAKS scheduling adaptation. An unsupported modification is a separately named variant.

If a correct port is not ready by the implementation cutoff, report it as unavailable rather than spending the search window inventing a replacement. A verified SEEKR port may occupy the freed slot, with the change disclosed. Do not present an omitted challenger as defeated.

### 5.4 Causal retrieval family

Use the same shared reader plus a growing archive of arrived raw windows. Start with a lexical index and a dense-retrieval candidate if the latter fits the preparation window. The OAKS paper's dense retriever is Qwen3-Embedding-0.6B; its encoder work must be charged even though it can exceed the reader's size.

Freeze the common warmed reader and pretrained dense encoder in the initial retrieval baseline; only the archive/index and declared operational caches change online. Online reader or encoder training is a separately named hybrid candidate and spends the same family's search allowance.

Search passage lengths such as 64, 128, and 256 tokens, retrieved evidence tokens within the shared context cap, recency weighting, and index-update/query-cache choices. Include a recent-context candidate. Respect source order when presenting selected evidence and retain world/chunk metadata.

A 1024-token reader cannot reproduce the paper's 30 full chunks. Retrieve smaller windows under the fixed context limit and label that adaptation. Do not claim direct comparability to its 7B table.

For historical queries, filter by the requested source cutoff before evidence reaches the reader. If filtering occurs after a larger search, charge that larger search. Index construction may use only arrived text. Query embeddings, vector distances, lexical search, sorting, metadata filtering, cache accesses, prefill, and generation all count.

This is one content-retrieval system, not a task classifier choosing a specialized model. Public world ID and requested source cutoff may filter the archive. Hidden question-type labels, gold evidence, change annotations, future answers, and evaluator-only metadata may not control prediction.

## 6. Search, resource estimates, and six-hour execution

### 6.1 What prior evidence can and cannot estimate

The private Dreaming report measured approximately 23.7 seconds per source day at 124M and 53.9 seconds at 355M on an RTX PRO 6000 Blackwell, versus 8.2 and 19.5 seconds without dreams. This motivates an overhead estimate around threefold for that configuration. It does not predict L40 performance, OAKS adaptation, or the least cost required at a fixed competence bound.

Published OAKS results use substantially larger readers. Neither the paper's runtime nor peak L40 arithmetic throughput provides a credible number of small-model CL trials. Measure the complete local workload.

During qualification measure current training, replay, Dreaming generation/scoring/training, OSFT preparation, each retrieval path, and full evaluation including historical probes. Calibrate the FPE denominator. Produce low/central/high projections for each complete trajectory, reference fits, and confirmation jobs.

Choose the largest common horizon in the prespecified ladder 32, then 16, with a full-native-stream extension only if the required search and confirmation already fit. Preserve all native arrivals within the horizon. Prefer fewer arrivals with meaningful optimization over many arrivals with one poorly tuned configuration. Freeze the resulting horizon before comparisons. A 16-arrival result is a shorter screening experiment, not a long-run scaling result.

### 6.2 Wall-clock allocation

| Elapsed host time | Work | Maximum GPU-hour capacity |
| --- | --- | ---: |
| 00:00–00:30 | Environment, source/data checks, shared harness, method smoke checks | 4 |
| 00:30–01:30 | Shared preparation, competence references, throughput pilots, protocol freeze | 8 |
| 01:30–04:00 | Four independent method-family searches | 20 |
| 04:00–05:15 | Frozen-policy confirmation and final-world reference fits | 10 |
| 05:15–05:45 | Complete audits, statistics, plots, written report | 4 |
| 05:45–06:00 | Recovery and delivery reserve | 2 |
| Total | Six hours, eight GPUs | 48 |

GPU-hours here are scheduling capacity, not the reported resource objective. References, tests, failures, compilation, and all additional audits belong within the same total.

Assign two workers per family during search. Give every family the same primary FPE allowance, initially equivalent to five occupied worker-hours under the frozen tau_ref, subject to the hard wall deadline. Charge failed and pruned candidates, method-specific optimization measurements, and preparation. Reassign idle workers to improve scheduling without increasing a family's allowance.

The search allowance includes all occupied worker time evaluating that family's candidates, including development audits, failures, and profiling. Each candidate's deployed-cost ledger separately excludes external audit overhead. Shared references remain outside family allowances. This separation is necessary for the equal-search allowance to fit the schedule.

At 30 minutes for a complete trajectory including required screening, five worker-hours permits roughly ten trajectory-equivalents per family. This is an illustrative throughput gate, not a promised measurement. Aim for at least eight diverse complete-equivalent candidates and local refinement. If projected throughput is worse, shorten the common horizon before freezing or explicitly report limited search coverage. Do not sacrifice all confirmation to call a shallow sweep thorough.

Before freezing the protocol, require a conservative concurrency schedule for all eight confirmation trajectories, ten prefix-reference fits if five cutoffs are used, and their complete audits within 75 minutes on eight workers. Check individual job lengths and dependencies, not just the sum of GPU-hours. If it does not fit, reduce the common horizon or registered reference/audit schedule before tuning, and disclose the resulting narrower performance claim.

### 6.3 Optimization procedure

1. Start each family with a cheap configuration and a generous configuration. Establish whether feasibility is reachable before minimizing cost.
2. Use the same fixed tuning worlds and paired stream seeds, while allowing method-specific randomness. Search ordinary learning-rate choices as well as resource knobs.
3. Promote at common prefix rungs, initially 4, 8, 16, and 32. Resume saved state. Do not silently restart and omit the earlier compute.
4. Prune clear violations of already binding historical constraints; later relearning cannot repair a past all-audit violation. Do not prune ambiguous near-threshold cases solely on a small noisy panel.
5. Measure each finalist on the complete fixed validation panel at every required audit. Save boundary states or predictions so early-prefix feasibility is not inferred from a different, smaller question set.
6. Around feasible configurations, reduce the largest measured cost components. Feasibility is not monotonic: excessive replay, dreaming, or preservation can reduce plasticity. Avoid blind binary search.
7. Retain all nondominated configurations in compute, plasticity, and forgetting. Record every attempted setting, failure, and pruning reason.
8. Select one deployable policy per family to minimize total inclusive FPE through the final horizon subject to the fixed constraints. Freeze it at 04:00. Do not select different policies after seeing final-world answers.
9. Run the frozen policy on two fresh held-out world/seed pairs, initially seeds 101 and 202. Fit final-world references using the already frozen recipe and no answer-based checkpoint selection. Benchmark their workload in the pilot so all reference/audit work fits the confirmation allocation.
10. If no configuration satisfies the bounds, report the least-violating measured candidates and the search coverage. Do not weaken the primary bounds to produce a winner.

The source streams are causally consumed even though an offline tuning agent can inspect development outcomes. A deployed schedule may depend on elapsed arrivals, observed text, and its declared internal state; it may not consult future chunks or gold audit labels. If a controller uses its own validation feedback, define that feedback source and charge its compute.

## 7. Required plots and interpretation

Do not fabricate example measurements. Generate the following from logged runs.

### Plot 1: cumulative compute growth at fixed competence

Horizontal axis: number of native chunk arrivals, with a secondary annotation for cumulative observed raw tokens. Do not call every chunk an independent task.

Vertical axis: cumulative inclusive FPE. Show each frozen method policy's two confirmation trajectories and their range. Include common preparation explicitly or state that the main panel is marginal online cost and provide the preparation-inclusive companion.

Display update/indexing and prescribed-query cost as separate components, plus the total. Add an arithmetic-FPE companion panel. Mark the first bound violation, missing audit, or unresolved reference, and distinguish the subsequent segment visually. An infeasible cheap curve is not an economic winner.

The plotted curve must be one executable policy through time. A pointwise minimum assembled from different settings at each prefix is only a development search envelope. If shown, label it separately and do not imply those settings can be switched for free.

### Plot 2: competence checks

Show current-state accuracy, changed-answer accuracy, acquired reference gain at registered cutoffs, and worst historical loss, with the fixed thresholds. Include native accuracy/acquisition-latency/distraction/phase-miss summaries and question-type breakdowns.

Show sequential fine-tuning, the no-learning controls, and generous references so that low forgetting from failing to learn is visible. Reference fits are calibration controls, not deployable task-routed competitors.

### Plot 3: cost breakdown and later level sets

Break method compute into current training, historical replay, dream writing, teacher/target work, consolidation/projections, archive indexing/access, and reader inference. Separate deployed cost from the search/evaluation bill.

Stack only mutually exclusive occupied-time categories, or include an explicit overlap category. Raw CPU/GPU component durations may be diagnostic columns but cannot be stacked into a total larger than the measured worker time.

For later level-set experiments, define C_m(T,p,f,Q) as the smallest measured cumulative FPE for method family m at horizon T, requiring plasticity at least p, historical loss at most f, and Q deployed queries per arrival. Here m identifies the family; p and f are competence thresholds; Q specifies inference demand.

Use common axes and color scales. At a fixed T and Q, plot p against f, color by minimum feasible compute, and draw equal-compute contours. Mark untested and infeasible cells separately. Initial sensitivity supports are p in 0.70, 0.80, 0.90, 0.95 and f in 0, 0.02, 0.05, 0.10. Reuse existing development trajectories only as exploratory estimates; confirm any new selected operating point on untouched data.

A later query-demand grid, for example Q of 1, 8, 32, and 128, is necessary to show where retrieval or weight updating is economical. Re-measure batching/cache effects rather than multiply one query time blindly. At fixed p and f, compare compute against horizon. At fixed compute, compare attainable p and f. Do not fix both cumulative compute and its growth curve simultaneously.

A short finite horizon cannot establish asymptotic constant, linear, or quadratic scaling. Report observed increments and uncertainty. Any extrapolation is a labeled hypothesis.

## 8. Implementation outputs and acceptance checks

Keep the harness small. A suitable structure is `data_adapter.py`, `methods/`, `accounting.py`, `evaluate.py`, `search.py`, `report.py`, and one frozen configuration manifest. Adapt existing repository structure rather than creating a framework for its own sake.

The method interface needs only: initialize common model; ingest one arrived raw chunk; predict one world/cutoff query; expose cumulative cost events; save/resume. Evaluator annotations live in a separate process or data object inaccessible to methods.

Record at least:

| Record | Required fields |
| --- | --- |
| Manifest | Source/model/dependency revisions, hardware and CPU quotas, precision, world IDs/splits, raw hashes, tokenizer, horizon, cutoff mapping, prompts, score rules, bounds, reference recipe, query workload, seeds |
| Trial | Family/submethod, complete configuration, start/stop, status, prune/failure reason, search budget spent, selected-policy identity |
| Cost event | Run, arrival, component, deployed/audit/search ledger, elapsed occupied time, reference-time FPE, counted arithmetic, arithmetic FPE, coverage/estimation flags |
| Prediction | World, question ID/type, learner stage, query cutoff, native/historical/operational role, generated text, normalized answer, correctness; gold accessible only to evaluator |
| Reference | Cutoff, fixed recipe/checkpoint, raw prefix hash, both control scores, reference scores, qualification/uncertainty status |
| State metadata | Resident/retained bytes for diagnosing fit and access costs; do not make bytes a competing resource objective |

Use meaningful, risk-directed checks:

- Causality: methods and retrieval cannot access a future chunk or evaluator answers.
- Cutoff indexing: arrival count four selects zero-based answer key three.
- Snapshot semantics: a controlled changing fact can have different correct current/historical answers.
- Dreaming: exact token indexing, full-softmax generation, unrenormalized top-32 targets, detached-tail gradients, fixed anchor, and no accumulated historical memory.
- OSFT: unchanged initial forward after conversion, correct preserved-rank meaning, and working constrained updates.
- Metrics: native error partition identity, exact-match variants, fixed historical labels, and explicit Unknown handling.
- Accounting: reference calibration, cache-aware decoding, no omitted auxiliary encoder, no overlapping-time double count, no arithmetic/time summation, and no physical double charge for reused audit predictions.
- Resume: restored state and cost ledger match an uninterrupted short run.

Deliver executable code, frozen configuration, environment instructions, raw predictions, all search records, cost records, selected checkpoints, plots as PNG/SVG plus plotting code, and a written report. The report must state which comparisons were completed, whether the bounds held, the FPE ratio among feasible methods, sensitivity to query demand, and any unresolved implementation or qualification issue.

A successful campaign may conclude that Dreaming is cheaper, more expensive, competitive only for some workloads, or not yet assessable under this model/protocol/budget. Give the measured evidence needed to distinguish those outcomes.

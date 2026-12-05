# GPT-2 124M continual instruction learning

This pilot measures transfer and the resources required to sustain it on two finite, released task orders per confirmation stream. The 19-task runs use the same cap of 100 distinct examples per task as the 38-task runs. Within a stream, order 1 supplies development measurements. Orders 2 and 3 use held-out prompts and paired seeds 101 and 202. Both the initial weights and the example membership are common across orders and methods.

## Data and learning

The frozen [data manifest](data-manifest.json) identifies the CITB Git objects, split counts, excluded warm-up tasks and prompt truncation. The prepared inputs are reproducible from the [CITB release](https://github.com/hyintell/CITB/tree/bf50533b5bced4c388691ecc75e26773da96b3fd/data). Normalize Unicode and whitespace when grouping duplicate inputs. Keep all distinct answer references. Reserve disjoint external panels before assigning the stream and the warm-up training rows. The same source input is allocated only once across the experiment. A task's split membership is fixed across its appearances in the short and long protocols.

The 485 distinct demonstration inputs eligible for the rendered prompts had zero overlap with assigned queries. Among the additional examples in the 38 released stream files, one unused positive and five unused negative demonstration inputs also occur as assigned queries. The renderer selects only from the first two positive examples. WIQA supplied 92 distinct inputs, yielding 42 training rows after the two 25-prompt reservations. MATRES supplied 98, one of which was assigned to another task, leaving 47 training rows.

GPT-2 reads the definition, up to two complete positive demonstrations, the current query and an output marker. The query takes priority in the 896-token prompt budget. An overlength query keeps its beginning and end. During supervised training, only the first reference and the end token contribute to the loss. Generation uses greedy decoding to EOS or 128 tokens. Evaluate the generated answer with the largest English stemmed ROUGE-L F1 over its references, scaled to 0–100. All scoring runs outside the learner.

Select the warm-up checkpoint with the lowest answer-token loss on the warm-up development panel. Each stream receives the same three shuffled passes per current task, with full-parameter Adam, a learning rate of 0.00003 and no dropout. The task boundary triggers the next update. Task names, future orders and evaluation labels are unavailable to the learner. Each isolated reference starts from the same warm-up and selects its epoch by current-task development loss, up to 12 passes with patience of three. A separate comparison fixes the isolated reference at exactly three passes. The development-selected reference determines the extension decision.

The full nightly schedule writes 262,144 dream prediction positions, practices 233,472 interleaved positions and practices 327,680 positions in final consolidation per 155,648 incoming nonpadding prompt-plus-answer tokens. The quarter condition scales all three counts. Carry fractional quotas across tasks. Generate unconditional 128-position samples after 16 burn-in tokens from the pre-task model, cache its top-32 distributions, and use the original detached-tail objective. Historical replay samples uniformly with replacement across all previously observed examples. Extra current practice takes additional shuffled passes. Calibrate these controls using the supplemental time from the first development task and real practice on the second. Freeze ratios for confirmation and publish the achieved times.

## Transfer and resource requirements

Let S(t,j) denote the mean score on fixed prompts for task j after task t, B(j) the warm-up score and R(j) the isolated reference score. Each task receives equal weight.

| Quantity | Calculation at prefix t |
|---|---|
| Average ROUGE-L | Mean S(t,j) over tasks already seen |
| CITB forward transfer | Mean S(j−1,j) for tasks 2 through t |
| Improvement before exposure | Mean S(j−1,j) − B(j) for tasks 2 through t |
| Gain during a lesson | Mean S(j,j) − S(j−1,j) for tasks 1 through t |
| Backward transfer | Mean S(t,j) − S(j,j) for tasks 1 through t−1 |
| Reference-relative acquisition | Mean S(j,j) − B(j), divided by mean R(j) − B(j), over tasks 1 through t |

Use a 25-prompt panel for every cell of the primary matrix. The larger milestone panel supplies a same-task check on precision. At the endpoints, score five prompts per initialization task and five per unseen task. Use 2,000 paired bootstrap draws within each task, reusing the same indices across time, policies and references. Intervals describe prompt uncertainty conditional on the order. Report each order separately. A reference denominator is resolved when its bootstrap 2.5th percentile exceeds zero. Single-task reference gains and unresolved cells are published.

A policy reaches an operating point only if its acquisition exceeds or equals the requested fraction and its mean backward loss stays within the allowance at **every** earlier task boundary through the specified prefix. Qualification uses observed scores once the reference denominator is resolved. The first boundary has no earlier task to retain. Missing denominators remain unresolved. Compare complete policies and report the lowest observed update cost, including model startup, the three current passes, writing and scoring dreams, and all supplemental practice. Record held-out scoring and shared initialization separately. The physical worker bill also includes checkpoint I/O and container startup. Archive size is the UTF-8 byte length of the compact serialized historical examples. Report model and optimizer bytes, temporary dream-pool bytes and peak allocated CUDA memory separately.

Advance to 38 tasks if the 19-task development reference gain has a positive lower interval bound, sequential backward transfer has a negative upper interval bound, and a common target is measured at 5, 10 and 19. Use the official long orders from a fresh warm-up checkpoint at the same exposures. Report the dialogue tasks by the number of arrivals and incoming tokens since their lesson.

## Reproduction

On snet-cluster the frozen image and GPT-2 revision are already present. Stage this checkout under `~/dreaming-transformer-citb/release`, including `src/` and `scripts/citb_worker.py`. From that directory run the following.

```bash
CITB_ROOT="$HOME/dreaming-transformer-citb/run" PYTHONPATH=src nice -n 10 python3 -u -m economics.citb
```

The runner verifies public source blobs, stages the scorer, selects the warm-up, checks dream targets and restart parity, profiles a complete task, calibrates controls, freezes settings and evaluates the registered orders. Run the same command after an interruption. The cluster working directory holds the source cache, atomic checkpoints, per-prompt answers and the bill for physical attempts. To rebuild the paper on a reporting host, set `CITB_ROOT` to the collected run directory and run `PYTHONPATH=src python -m economics.citb report`. The report uses Matplotlib and ReportLab. Current paper and score files are in this directory.

## Reading the results

| File | Contents |
|---|---|
| [Score matrices](score-matrices.csv) and [task intervals](task-intervals.csv.gz) | A column per task in the matrix. Stage zero is the shared warm-up. The long table identifies each task’s lesson, time since exposure, paired gain during training and paired change after the lesson. |
| [Transfer and cost](transfer-and-cost.csv), [paired policy differences](paired-policies.csv.gz) and [component timings](cost-components.csv.gz) | One record per order, method and task boundary. The columns include raw and warm-up-centered forward transfer, backward transfer, update and audit seconds, real and dream tokens, memory, and retained storage. Every pairwise interval compares the same prompts and gives method minus control. |
| [Competence targets](frontiers.csv) and [three-pass reference sensitivity](three-pass-frontiers.csv) | One row for each acquisition threshold, retention allowance and horizon checkpoint. The policy columns distinguish a clear miss from an unresolved reference. A blank cost means no tested policy supplied a price. |
| [Isolated references](reference-gains.csv), [milestone transfer](milestone-transfer.csv) and [milestone task scores](milestone-scores.csv.gz) | The extended panels use the additional reserved prompts. Paired changes compare identical prompts at a task’s own lesson and at a milestone. Each reference is evaluated on both panel sizes. |
| [Initialization and unseen panels](external-panels.csv.gz) and [panel means](external-panel-means.csv) | Per-task frozen and final scores on the same five prompts, with paired intervals on each task and its panel mean. |
| [Row assignments](row-assignments.json.gz) and [generated answers](answers.jsonl.gz) | Source instance IDs and references keyed by prompt ID. Each answer record is an eight-element array in the order given below. |
| [Run manifest](run-manifest.json), [physical attempts](attempts.csv) and [verification](verification.json) | Frozen settings, selected weights, measured development forecasts, occupied GPU time, and independent reconciliation of the published data. |

An answer record contains the stream length, order, method, stage, prompt ID, generated text, number of generated tokens before EOS, and ROUGE-L score. Shared warm-up records use `dev` or `test` in the order field. For isolated references, the stage is the task’s position in that order. Bootstrap intervals condition on the specified order and model seed. The 80%-power differences use 2.8 times the paired prompt-bootstrap standard error as an approximate resolution measure.

The initial restart test uses four real examples per task. The full-task audit uses all 100 examples from each of the first two development tasks and the calibrated full-dose DT and replay policies. It compares uninterrupted and restored weights, optimizer tensors, stream memory, losses, training trace and generated answers. The publication check also compares the audit’s second lesson with the recorded development trajectory.

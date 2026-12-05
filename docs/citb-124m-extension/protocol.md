# GPT-2 124M optimizer comparison and InstrDialog++ extension

This follow-up asks whether Adam's stored update direction changes what GPT-2 retains after 19 lessons, then measures learning cost through 38 tasks. The 19-task pilot ended under its original development rule. The study owner subsequently requested all released long orders under either optimizer outcome. [Follow-up report](report.pdf) · [Pilot results](../citb-124m/report.pdf) · [Earlier two-boundary optimizer experiment](../citb-124m-early-scores.json) · [Machine-readable registration](../../src/economics/citb/continuation.json) · [CITB benchmark paper](https://aclanthology.org/2023.findings-emnlp.633/)

## Optimizer comparison

Repeat the quarter-dose and full-dose dreaming trajectories on order 1 with seed 17, order 2 with seed 101 and order 3 with seed 202. Reuse the archived original trajectories as paired controls. Each learner starts from the same instruction-tuned GPT-2 weights and receives the same real minibatches and the same token allowances. Both objectives use Adam. In the new arm, zero its first moment, `exp_avg`, once immediately before each nonempty final consolidation. The second moment and step count carry through. With training underway, each learner produces dreams from its own evolving pre-task model.

The primary endpoint is final mean ROUGE-L across all 19 tasks on the expanded test panels. Weight tasks, the two confirmation orders and the two DT doses equally. Within every task, reuse an identical bootstrap draw of prompts across both settings, orders and doses. Use the pilot's 2,000 replicates and percentile 95% interval. Select reset for both DT doses on the long stream if the lower bound for reset minus original exceeds zero. Otherwise select original Adam. Order 1 supplies descriptive development results. The 19-task confirmation panels serve as selection data for this follow-up.

## Long stream

Start each of the three released InstrDialog++ orders from the original warm-up. Each contains the 19 dialogue tasks and 19 additional instructions. Give the 36 sufficiently large tasks 100 distinct training prompts each. WIQA supplies 42 and MATRES supplies 47, for 3,689 distinct examples per order. Every active learner gets three common shuffled passes on each arriving task. Use sequential fine-tuning, DT at quarter and full dose, uniform historical replay at both original calibrated budgets, and extra current-task passes. Evaluate the frozen warm-up and independent specialists at the development-selected epoch and at exactly three passes. [Data assignments and transfer definitions](../citb-124m/protocol.md)

Generate answers on fixed 25-prompt panels after each task. Expanded milestones at 5, 10, 19, 28 and 38 tasks include up to 100 prompts per task. The least measured cost at a target comes from a fixed policy that has satisfied the specified acquisition and retention bounds at every preceding boundary. The thresholds use observed scores once the isolated-reference gain has a positive lower 95% bound. Report unresolved denominators, missed targets and the separate evaluation bill. Track each original dialogue task by tasks and incoming tokens since its own lesson. The 19 shared tasks reuse their frozen examples in the long stream.

## Measurements

| Question | Records |
|---|---|
| Which optimizer setting went forward? | [Frozen selection and paired intervals](optimizer-selection.json), [19-task transfer curves](control-transfer.csv), [paired task scores](control-task-scores.csv.gz), [control costs](control-costs.csv) and [competence targets](control-competence.csv) |
| What was learned and retained over 38 lessons? | [Score matrices](score-matrices.csv), [paired policy contrasts](paired-policies.csv.gz), [milestone scores](milestone-transfer.csv), [original and added tasks](task-group-endpoints.csv), [dialogue retention by age](dialogue-by-age.csv) and [initialization and unseen panels](external-panel-means.csv) |
| What did each level of competence cost? | [Learning and scoring costs](transfer-and-cost.csv), [cost components](cost-components.csv.gz), [sustained competence](frontiers.csv) and [three-pass reference comparison](three-pass-frontiers.csv) |
| What supports regeneration? | [Run manifest](run-manifest.json), [verification](verification.json), [attempts](attempts.csv), [prompt IDs and references](row-assignments.json.gz), [long-stream answers](answers.jsonl.gz) and [19-task reset answers](control-answers.jsonl.gz) |

Each answer record gives the horizon, order, policy, boundary, prompt ID, generated text, number of generated tokens before EOS, and ROUGE-L score. The original 19-task answers occupy the [pilot archive](../citb-124m/answers.jsonl.gz). The reference table records the epoch selected by development loss and the score of the three-pass specialist. [Reference gains](reference-gains.csv) · [File hashes](SHA256SUMS)

## Reproduction

On the pilot GPU host, use separate source and results directories. `PILOT_DIR` is the completed pilot run containing its frozen bank, warm weights, scorer packages and original trajectories. The following command runs both stages from the follow-up checkout.

```sh
CITB_ROOT=../run PYTHONPATH=src python -m economics.citb continuation "$PILOT_DIR" all
```

The controller records physical attempts, checks GPU and host memory, and resumes from the most recent committed task boundary. The setting for the 38-task run is read from the frozen 19-task decision. The original data, model revision, warm-up, dream objective, replay calibration and scoring fixtures come from the archived pilot. The `continuation-report` command rebuilds the PDF and tables from completed records in `CITB_ROOT`. [Training code](../../src/economics/citb/worker.py) · [Scoring code](../../src/economics/citb/momentum_analysis.py)

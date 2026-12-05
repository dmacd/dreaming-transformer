# Task competence through 38 arrivals

Each heatmap follows all 38 tasks through one released InstrDialog++ order. Column 0 evaluates the shared GPT-2 124M warm-up. Column *k* evaluates the model after training on the *k*th task. A ring marks each task's own lesson. Read across a row to see what the model could already do, how its score changed during that lesson, and what it retained as other tasks arrived.

The color scale spans 0–100 ROUGE-L points on every page. Each cell averages the generated answers on the same 25 prompts for that task and split. All three orders are shown separately. Order 1 uses development prompts. Orders 2 and 3 use the same held-out prompts in different task sequences with their registered training seeds.

## Up to 100 training examples per task

[All 21 figures in one zoomable PDF](100/task-competence.pdf) · [Numeric score matrices](../citb-124m-extension/score-matrices.csv) · [Paired prompt intervals](../citb-124m-extension/task-intervals.csv.gz)

| Method | Confirmation order 2 | Confirmation order 3 | Development order 1 |
|---|---|---|---|
| Sequential fine-tuning | [Heatmap](100/order-2/sequential.png) | [Heatmap](100/order-3/sequential.png) | [Heatmap](100/order-1/sequential.png) |
| Dreaming, quarter dose | [Heatmap](100/order-2/dream-quarter.png) | [Heatmap](100/order-3/dream-quarter.png) | [Heatmap](100/order-1/dream-quarter.png) |
| Dreaming, full dose | [Heatmap](100/order-2/dream-full.png) | [Heatmap](100/order-3/dream-full.png) | [Heatmap](100/order-1/dream-full.png) |
| Real replay, lower budget | [Heatmap](100/order-2/replay-quarter.png) | [Heatmap](100/order-3/replay-quarter.png) | [Heatmap](100/order-1/replay-quarter.png) |
| Real replay, higher budget | [Heatmap](100/order-2/replay-full.png) | [Heatmap](100/order-3/replay-full.png) | [Heatmap](100/order-1/replay-full.png) |
| Extra passes on the current task | [Heatmap](100/order-2/extra-current.png) | [Heatmap](100/order-3/extra-current.png) | [Heatmap](100/order-1/extra-current.png) |
| Best dreaming and replay, 38 task-by-task line plots | [Overlay](100/order-2/dreaming-vs-replay.png) | [Overlay](100/order-3/dreaming-vs-replay.png) | [Overlay](100/order-1/dreaming-vs-replay.png) |

The overlays use the highest final expanded score in each family, averaged equally over the two confirmation orders and all 38 tasks. At this cap the selected methods are quarter-dose dreaming (42.56) and lower-budget replay (47.50). The ranking describes the measured endpoints. Each overlay traces the fixed 25-prompt panels, with solid lines for dreaming and dashed lines for replay. [Selection scores and plot provenance](100/plot-data.json)

## Up to 500 training examples per task

The enlarged sample contains 14,389 distinct training examples. Twenty-six tasks reach 500, eight have 100, and four have 42, 47, 207 and 293. The original 21,187 training and evaluation records, including both primary and milestone panels, are preserved. Both dreaming doses use the previously selected Adam first-moment reset before final consolidation. [Split counts and isolation checks](../citb-124m-500/data-manifest.json)

[All 21 figures in one zoomable PDF](../citb-124m-500/task-competence/task-competence.pdf) · [Four-page study report](../citb-124m-500/report.pdf) · [Numeric scores](../citb-124m-500/score-matrices.csv) · [Prompt intervals](../citb-124m-500/task-intervals.csv.gz)

| Method | Confirmation order 2 | Confirmation order 3 | Development order 1 |
|---|---|---|---|
| Sequential fine-tuning | [Heatmap](../citb-124m-500/task-competence/order-2/sequential.png) | [Heatmap](../citb-124m-500/task-competence/order-3/sequential.png) | [Heatmap](../citb-124m-500/task-competence/order-1/sequential.png) |
| Dreaming, quarter dose | [Heatmap](../citb-124m-500/task-competence/order-2/dream-quarter.png) | [Heatmap](../citb-124m-500/task-competence/order-3/dream-quarter.png) | [Heatmap](../citb-124m-500/task-competence/order-1/dream-quarter.png) |
| Dreaming, full dose | [Heatmap](../citb-124m-500/task-competence/order-2/dream-full.png) | [Heatmap](../citb-124m-500/task-competence/order-3/dream-full.png) | [Heatmap](../citb-124m-500/task-competence/order-1/dream-full.png) |
| Real replay, lower budget | [Heatmap](../citb-124m-500/task-competence/order-2/replay-quarter.png) | [Heatmap](../citb-124m-500/task-competence/order-3/replay-quarter.png) | [Heatmap](../citb-124m-500/task-competence/order-1/replay-quarter.png) |
| Real replay, higher budget | [Heatmap](../citb-124m-500/task-competence/order-2/replay-full.png) | [Heatmap](../citb-124m-500/task-competence/order-3/replay-full.png) | [Heatmap](../citb-124m-500/task-competence/order-1/replay-full.png) |
| Extra passes on the current task | [Heatmap](../citb-124m-500/task-competence/order-2/extra-current.png) | [Heatmap](../citb-124m-500/task-competence/order-3/extra-current.png) | [Heatmap](../citb-124m-500/task-competence/order-1/extra-current.png) |
| Best dreaming and replay, 38 task-by-task line plots | [Overlay](../citb-124m-500/task-competence/order-2/dreaming-vs-replay.png) | [Overlay](../citb-124m-500/task-competence/order-3/dreaming-vs-replay.png) | [Overlay](../citb-124m-500/task-competence/order-1/dreaming-vs-replay.png) |

The higher-cap overlays use DT 1× (45.28) and lower-budget real replay (50.38). The ranking uses the same final expanded-panel rule as the lower-cap plots. [All six endpoint means](../citb-124m-500/task-competence/plot-data.json) · [Paired family and dose comparisons](../citb-124m-500/confirmation-dose-comparisons.csv)

## What changed with more examples

The three common training passes and token-scaled practice budgets gave the larger sample more optimizer updates. The means average the two final expanded confirmation scores. Each change compares scores on identical prompts within an order. Brackets give a paired 95% interval over prompts, with equal weight per task.

| Method | 100-cap mean | 500-cap mean | Change in order 2 | Change in order 3 |
|---|---:|---:|---:|---:|
| Sequential | 39.04 | 41.96 | +2.40 [+1.30, +3.52] | +3.45 [+2.10, +4.76] |
| DT ¼× | 42.56 | 43.12 | +0.03 [-1.21, +1.26] | +1.10 [-0.10, +2.28] |
| DT 1× | 42.39 | 45.28 | +2.45 [+1.31, +3.56] | +3.32 [+2.19, +4.55] |
| Replay, lower budget | 47.50 | 50.38 | +2.93 [+1.76, +4.08] | +2.83 [+1.70, +3.87] |
| Replay, higher budget | 47.23 | 50.30 | +4.02 [+2.94, +5.13] | +2.11 [+1.03, +3.16] |
| Extra current passes | 35.87 | 31.12 | -4.62 [-5.98, -3.27] | -4.88 [-6.16, -3.69] |

[Paired changes by task](../citb-124m-500/paired-training-caps-by-task.csv.gz) · [All transfer and cost curves](../citb-124m-500/transfer-and-cost.csv) · [Sustained competence targets](../citb-124m-500/frontiers.csv) · [Run manifest](../citb-124m-500/run-manifest.json)

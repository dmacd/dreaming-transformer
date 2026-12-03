# Continual-learning economics roadmap

## Completed campaign · recurring TRACE arrivals

The overnight TRACE campaign finished on December 3, 2026. The cluster published the report at 03:03:57 PST, ahead of the 06:00 deadline. All eight held-out trajectories completed 50 arrivals of 20 examples and served 1,600 queries each. The 144 physical attempts consumed 70.18 GPU-worker hours. [Report](artifacts/trace-001/report.pdf) · [Results and campaign bill](artifacts/trace-001/summary.json) · [TRACE protocol](trace/PLAN.md)

All four policies missed a measured acquisition or retention bound by arrival 3 on both schedules. DT first lost retention on ScienceQA with seed 101 and on C-STANCE with seed 202. Replay, OSFT and retrieval first missed acquisition. One of 19 required reference gains was unresolved on each seed, both on 20Minuten. No held-out cost ratio at the registered competence could be estimated. Even a ten-point retention allowance was smaller than every trajectory's measured worst drop. [Frozen choices](artifacts/trace-001/frozen.json) · [Bounds sensitivity](artifacts/trace-001/bounds-sensitivity.csv) · [Cost breakdown](artifacts/trace-001/deployment-breakdown.csv)

Development qualified 20 of 26 acquisition cells across seven sources. Retention covered all eight. Every family passed smoke and restart tests. The FP16 dream writer's maximum total-variation distance was 0.00818 against the 0.01 limit. The eight settings per family yielded three full development trajectories for DT, four each for replay and OSFT, and one for retrieval. The equal search allowance was 12.148 worker-hours per family. [Executable workload and recovery](trace/README.md) · [Attempted configurations](artifacts/trace-001/configurations.json)

The revised TRACE paper follows the project reporting guide. It includes both complete arrival orders, the exact training and test inputs for a worked example, and the frozen settings at their recorded precision. The [rebuild command](trace/README.md#rebuild-the-completed-paper) uses the tracked measurements. [Worked example](artifacts/trace-001/stream-example.json) · [Report-writing requirements](../STYLE.md#reports)

## Archived campaign · OAKS-BABI

The first campaign measured GPT-2 124M and Qwen2.5-0.5B-Instruct on two development worlds. The selected GPT-2 reference cleared the 30% absolute accuracy and ten-percentage-point gain requirements on zero of 20 acquisition cohorts. Qwen cleared five, all in OAKSB04. The complete-evidence readers cleared zero of 18 measurable cohorts each. The two cutoff-32 reader cohorts in OAKSB02 exceeded the common context. The held-out worlds OAKSB03 and OAKSB09 remain unscored.

Four fixed Qwen policies completed 32 arrivals and 1,024 operational queries each in preparation world OAKSB06. Those runs provide deployment costs, component breakdowns, native scores and measured scheduling capacity. The 132 physical attempts used 1.757 occupied GPU-worker hours, including the corrected runs and two failed preflight/profile attempts. No policy was selected for held-out testing. [Report](artifacts/oaks-babi-001/report.pdf) · [Execution manifest](artifacts/oaks-babi-001/manifest.json) · [Raw predictions](artifacts/oaks-babi-001/raw-predictions.jsonl.gz)

Lowering the two OAKS thresholds to 20% absolute accuracy and a five-point gain qualified one GPT-2 cohort and nine Qwen cohorts. The OAKS protocol and measurements remain available for reproducing that diagnostic. [Sensitivity table](artifacts/oaks-babi-001/qualification-sensitivity.csv) · [Registered OAKS protocol](campaign.json) · [Scaling-study provenance](references/provenance.json)

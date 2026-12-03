# Continual-learning economics roadmap

## Next campaign · recurring TRACE arrivals

Compare the cumulative cost of learning and retaining skills from a stream of labeled TRACE examples. The proposed first schedule rotates among eight sources, presents 20 examples per arrival and revisits each source 25 times. The next implementation step is the supervised stream adapter and a measured development pilot with the common reader, sequential fine-tuning and source-only references. The TRACE data and scorers have been inspected. Model qualification, throughput and method costs await that pilot. [TRACE campaign plan and audited split counts](trace/PLAN.md)

## Archived campaign · OAKS-BABI

The first campaign measured GPT-2 124M and Qwen2.5-0.5B-Instruct on two development worlds. The selected GPT-2 reference cleared the 30% absolute accuracy and ten-percentage-point gain requirements on zero of 20 acquisition cohorts. Qwen cleared five, all in OAKSB04. The complete-evidence readers cleared zero of 18 measurable cohorts each. The two cutoff-32 reader cohorts in OAKSB02 exceeded the common context. The held-out worlds OAKSB03 and OAKSB09 remain unscored.

Four fixed Qwen policies completed 32 arrivals and 1,024 operational queries each in preparation world OAKSB06. Those runs provide deployment costs, component breakdowns, native scores and measured scheduling capacity. The 132 physical attempts used 1.757 occupied GPU-worker hours, including the corrected runs and two failed preflight/profile attempts. No policy was selected for held-out testing. [Report](artifacts/oaks-babi-001/report.pdf) · [Execution manifest](artifacts/oaks-babi-001/manifest.json) · [Raw predictions](artifacts/oaks-babi-001/raw-predictions.jsonl.gz)

Lowering the two OAKS thresholds to 20% absolute accuracy and a five-point gain qualified one GPT-2 cohort and nine Qwen cohorts. The active series moves to TRACE. The OAKS protocol and measurements remain available for reproducing that diagnostic. [Sensitivity table](artifacts/oaks-babi-001/qualification-sensitivity.csv) · [Registered OAKS protocol](campaign.json) · [Scaling-study provenance](references/provenance.json)

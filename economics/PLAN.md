# OAKS-BABI economics roadmap

## Campaign 001 closed at model qualification

The first campaign measured GPT-2 124M and Qwen2.5-0.5B-Instruct on two development worlds. The selected GPT-2 reference cleared the 30% absolute accuracy and ten-percentage-point gain requirements on zero of 20 acquisition cohorts. Qwen cleared five, all in OAKSB04. The complete-evidence readers cleared zero of 18 measurable cohorts each. The two cutoff-32 reader cohorts in OAKSB02 exceeded the common context. The held-out worlds OAKSB03 and OAKSB09 remain unscored.

Four fixed Qwen policies completed 32 arrivals and 1,024 operational queries each in preparation world OAKSB06. Those runs provide deployment costs, component breakdowns, native scores and measured scheduling capacity. The 132 physical attempts used 1.757 occupied GPU-worker hours, including the corrected runs and two failed preflight/profile attempts. No policy was selected for held-out testing. [Report](artifacts/oaks-babi-001/report.pdf) · [Execution manifest](artifacts/oaks-babi-001/manifest.json) · [Raw predictions](artifacts/oaks-babi-001/raw-predictions.jsonl.gz)

## Choice for a subsequent campaign

The development sensitivity analysis keeps the original fits fixed. A 20% accuracy floor and a five-point gain floor qualify one GPT-2 cohort and nine Qwen cohorts. The smallest changed-answer panel contains six questions. A subsequent campaign can specify its minimum useful gain and panel precision before qualification, or test a revised shared preparation/reference recipe while preserving the current bounds. Neither choice has been launched. [Sensitivity table](artifacts/oaks-babi-001/qualification-sensitivity.csv)

Once a common learner qualifies, freeze one policy per family, confirm both world/seed trajectories and report cost ratios among feasible policies. Then vary the competence bounds and remeasure 1, 8, 32 and 128 queries per arrival before extending to OAKS-Novel. [Registered protocol](campaign.json) · [Scaling-study provenance](references/provenance.json)

# Research roadmap

The separate economics series completed the 50-arrival TRACE comparison on December 3 before 06:00 Pacific. Each of the four policies missed a competence bound on both held-out schedules. [Economics series roadmap and report](../dreaming-transformer-economics/economics/PLAN.md)

The scaling worktree preserves the original Run 31 sources, the validation and pilot measurements, and all 532 daily batch traces from the completed 7B and 355M scaling studies. The [final 7B figures](docs/experiment1-final-figures), report scripts, source-selection probes and archived manifests accompany the records. The large corpus snapshots and tokenized input windows are on `snet-cluster` under `~/dreaming-transformer-phase1/`. Run `sha256sum -c` there with the [input checksum list](docs/scaling-inputs.sha256) to verify a retrieved copy. The expanded Dutch snapshot is `experiment1/raw/dutch.json.gz` and the original is `candidate-novelty/raw/dutch.json.gz`.

## Experiment 2 at 355M is complete

All four GPT-2 medium runs finished on November 30, 2026 at 9:58 a.m. Pacific. The 38-day trials used 4.81 L40S GPU-hours in total on `snet-cluster`. Both seeds ran with moving-teacher time constants of 776 and 1,552 optimizer steps. The cluster verified all 152 daily training traces and the four final checkpoints. [Science report](docs/experiment2-355m-report.pdf) · [Nightly measurements](docs/experiment2-355m-nightly.csv)

Spreading the two rereadings over the next two days recovered most of the learning gap. At the original 776-step teacher setting, average improvement during the five first lessons was 0.802 nats per token, compared with 0.533 in the historical closely spaced schedule. End-of-lesson loss fell from 3.171 to 2.882, close to 2.870 for historical nightly dreaming. The slower rolling teacher gained 0.756 during the lessons and had a smaller rise in general English loss by day 38. The earlier closely spaced result is a two-seed aggregate. [Historical 355M results](docs/Dreaming_Transformers_8B_Specification.pdf)

All four runs retained 94.1% to 96.3% of their day-20 Dutch gain over pretrained through day 38. Day 20 supplied the last new Dutch. Day 22 supplied the last Dutch reread. They retained 99.2% to 102.7% of their day-22 gain across the next 16 days. The seed-0 nightly and evening comparisons kept 84.9% and 86.6% of their day-20 gains after 18 days without real Dutch. The historical closely spaced result does not provide a Dutch curve. [Dutch learning curves](docs/experiment2-355m-dutch-retention.png) · [Verified results](runs/experiment2-355m/summary.json)

Each day supplied 608 new passages. The four runs used the validated Colab weights, tokenizer, sampling and learning rate of 0.00003. All 14 input fingerprints and eight base evaluations matched the 355M replication. The stream ended with 608 outstanding rereadings from day 37 and 1,216 from day 38. The archived server directory is `~/dreaming-transformer-phase0/runs/experiment2-355m`. The 7B rolling schedule awaits a decision. [Training schedule](docs/experiment_implementation_plan.md#experiment-2-always-on-with-rolling-revisits) · [355M validation](docs/phase0_validation.md)

## Experiment 1 is complete

All five schedules finished both 38-day runs on November 29, 2026 at 4:09 p.m. Pacific. The ten jobs used **141.77 eight-GPU node-hours** (1,134.1 L40S GPU-hours) against the 160-node-hour ceiling. All 380 daily batch traces matched the planned practice counts. Every model saw the same 608 real passages per day within its seed. All ten sets of measurements matched their completion records. The shared base and the 15 scheduled seed-0 weight exports are available on the cluster. [Final science report](docs/experiment1-final-report.pdf) · [Nightly measurements](docs/experiment1-final-measurements.csv)

Nightly dreaming preserved 86.3% and 88.8% of the gain in Dutch over 18 days without fresh Dutch. Ordinary training lost its entire gain in both repeats. Across five subjects, ordinary training showed 7.99 and 9.68 times the forgetting and 3.55 and 3.46 times the deterioration on general English. Evening review met all four planned numerical targets in both repeats. Closely spaced repeats and the moving teacher both learned the subjects less well than nightly dreaming. [Comparison with the smaller models](docs/experiment1.md#which-smaller-model-findings-held-up)

## At the end of Experiment 1

Experiment 4 can score the saved 7B weights to determine whether the retention advantage extends to language comprehension, question answering and code. The study owner selected the 355M version of Experiment 2 first. The 7B follow-ups await a decision. The historical-replay experiments remain deferred pending redesign. [Experiments 2–6 and decision criteria](docs/experiment_implementation_plan.md)

## Earlier evidence

- GPT-2 validation, 7B sharding and precision checks, the nine-day learning-rate study and the Dutch source selection preceded the 38-day study. [GPT-2 validation](docs/phase0_validation.md) · [7B pilot narrative](docs/pilot_scientific_summary.md) · [Source-selection results](docs/candidate_novelty_results.md)
- The frozen stream contains 24,320 input passages. Of 5,538 eligible Dutch passages, 2,880 were selected. The 128 Dutch evaluation passages match the source-selection set. All five training sources passed the 32-token overlap check against all eight evaluation sets. [Data manifest](runs/experiment1/data/manifest.json)
- The early reports preserve what was known during the run. [November 24 interim](docs/experiment1-interim-2026-11-24.pdf) · [November 25 interim](docs/experiment1-science-report.pdf) · [First complete seed](docs/experiment1-seed0-report.pdf)

# Dreaming Transformers

This project implements the continual-learning schedules, dream targets, and validation checks in the [7–8B experiment specification](docs/Dreaming_Transformers_8B_Specification.pdf). The [implementation plan](docs/experiment_implementation_plan.md) records the cluster inventory and approval gates.

The narrative report for Ben Goertzel compares all five 7B campaigns with the original GPT-2 experiments. Page 10 identifies the cluster directory and primary records for each campaign. [Dreaming at 7B (PDF)](output/pdf/dreaming-at-7b.pdf)

## Phase 0

The `colab` profile follows Run 31 for GPT-2 validation. It uses the original generator seeds, first-token draw, data reconstruction, and frozen-teacher timing. The `pdf` profile implements the specified rank-aware generators, start-token exclusion, and exhaustive 32-token overlap filter. The `tiny` profile provides short synthetic runs for testing the pipeline.

Build and test in the pinned PyTorch environment.

```bash
docker build --tag dreaming-transformer:phase0 .
docker run --rm -v "$PWD:/work:ro" -w /work -e PYTHONPATH=/work/src \
  dreaming-transformer:phase0 python -m unittest discover -s tests -v
```

Use `--gpus all` to exercise the BF16 cache check. A standard CPU or single-GPU `python` launch uses an eager model. A `torchrun` launch uses FSDP2.

```bash
python -m dreaming_transformer plan --arm day_whole_ema_2day
python -m dreaming_transformer run --profile tiny --device cpu \
  --arm day_whole_ema_2day --output runs/tiny-ema --days 8
```

To reconstruct the GPT-2 windows with the sources pinned for Phase 0, use the accompanying TOML. The `import-colab-cache` command accepts an original Run 29 or 30 cache for the corresponding model.

```bash
python -m dreaming_transformer build-data --colab \
  --model openai-community/gpt2 --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e \
  --sources configs/colab31_sources.toml --output data/gpt2-colab-rebuilt
```

Each run records its configuration, data hashes, model revision, nightly metrics, losses, gradient norms, memory, timing, and sampled dreams. A published checkpoint includes the optimizer and any moving-average anchor. Resume with the original command plus `--resume`. A diagnostic interruption can use `--until-night` with the same `--days` value as the final run.

Use `--snapshot-nights 12 26 38` on the seed-0 Experiment 1 runs to export HF-compatible BF16 weights. Include night 0 in one run for the shared base snapshot. The run's `snapshots/index.json` identifies each published snapshot. A novelty probe can use `--first-day-domain` with the no-dream arm to start from the base model on the selected domain.

The cluster launcher in `scripts/run_colab_validation.sh` runs the six 38-day GPT-2 comparisons from §6.3. It expects a project directory containing `work/`, `cache/`, and the two reconstructed bundles under `data/`. The Phase 0 suite on `snet-cluster` uses pinned source copies under `~/dreaming-transformer-phase0/releases`. Its progress and nightly records are under `~/dreaming-transformer-phase0/runs/colab-phase0`. [Phase 0 validation record](docs/phase0_validation.md)

`scripts/check_colab_port.py` uses the supplied Run 31 module and notebook to compare the port with the original on identical inputs. `scripts/report_colab_validation.py` derives the Phase 0 comparison table and reference-compatible results from the run records.

## Phase 1

`scripts/prepare_7b_pilot.sh` stages the pinned OLMo 2 weights and audits the retokenized PDF stream. `scripts/run_7b_pilot.py` launches the eight-GPU pilot in network-disabled containers, records timing and memory, and checks the measured projection against the node-hour guard. The first launch and forward-only cache diagnostics are recorded in the [Phase 1 pilot report](docs/phase1_pilot.md).

The approved `--fp16-dream-generation` pilot option selects FP16 for cached sampling and its parity check. It requires a BF16 CUDA learner. The learner and target-scoring forwards use BF16.

[What the dreaming pilot found](docs/pilot_scientific_summary.md) explains the scientific results in narrative form. The [candidate-source results](docs/candidate_novelty_results.md) record the follow-up comparison.

The [Dutch-to-German retention comparison](docs/retention_comparison.md) compares dreaming with two historical replay schedules at equal GPU cost and with ordinary training on the new language.

## GPT-2 on continual instruction learning

The 38-task study now also covers up to 500 distinct examples per task. Compare each task from warm-up through all 38 arrivals at both exposures, with six individual heatmaps and a dreaming/replay overlay for every order. [Task trajectories and exposure comparison](docs/citb-competence/README.md) · [500-example report](docs/citb-124m-500/report.pdf)

GPT-2 completed all three 38-task InstrDialog++ sequences with the six original methods. A paired 19-task control selected a reset of Adam's first moment before final dream consolidation (+3.50 ROUGE-L points, 95% interval +2.62 to +4.38). Full-dose dreaming then improved the final expanded score over sequential training by 1.77 and 4.95 points on the two confirmation orders. Real replay finished highest on both. Five of nine competence targets could be priced through 38 tasks on one confirmation order. The other had an unresolved gain on its first task. [38-task report](docs/citb-124m-extension/report.pdf) · [Paired scores](docs/citb-124m-extension/score-matrices.csv) · [Competence costs](docs/citb-124m-extension/frontiers.csv)

On the two held-out 19-task InstrDialog orders, quarter-dose dreaming reduced GPT-2’s mean forgetting by 6.1 and 7.7 ROUGE-L points relative to sequential fine-tuning. Its mean score immediately after each task’s own lesson was lower. Its final mean answer score differed by −2.4 and +0.9 points, with both paired intervals spanning zero. On development, isolated instruction learning and sequential forgetting were measurable, but none of the nine competence targets had a measured cost through 19 tasks. The study therefore stopped before InstrDialog++. [Pilot report](docs/citb-124m/report.pdf) · [Paired scores](docs/citb-124m/score-matrices.csv) · [Cost at sustained competence](docs/citb-124m/frontiers.csv)

The manifest-driven runner is `python -m economics.citb`. The protocol describes the pinned inputs, common warm-up, two dream budgets, replay and extra-current controls, task-boundary recovery and independent checks. [Protocol and result files](docs/citb-124m/protocol.md) · [Run manifest](docs/citb-124m/run-manifest.json)

## Experiment 1

Both repeats of the 38-day OLMo 2 7B study are complete. After the Dutch lessons stopped, nightly dreaming preserved 86% and 89% of the model's improvement through 18 days of other subjects. Ordinary training lost the entire gain in both repeats. The full report compares five schedules with the earlier GPT-2 experiments and gives their measured GPU costs. [Final Experiment 1 report](docs/experiment1-final-report.pdf) · [Daily training schedule and results](docs/experiment1.md) · [Research roadmap](PLAN.md)

## Experiment data

Read the [storage and restoration guide](ARTIFACTS.md) before adding results.
Reports, figures and compact tables are ordinary Git files. Install Git LFS
and run `git lfs pull` for the frozen inputs and item scores. To skip large
downloads, clone with `GIT_LFS_SKIP_SMUDGE=1`. Historical audits that read
the original batch traces also require the external archive.

The `master` branch brings together the scaling experiments, CITB instruction learning and the TRACE and OAKS-BABI economics studies. The measurement guide locates the raw scores, training histories and cluster files. The reproduction guide gives archive sizes, restoration commands and the weights needed for retraining or checkpoint evaluation. [Measurement guide](docs/experiment-data/README.md) · [Reproduction guide](reproduction/README.md) · [TRACE and OAKS-BABI](economics/README.md)

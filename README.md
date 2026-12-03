# Dreaming Transformers

This project implements the continual-learning schedules, dream targets, and validation checks in the [7–8B experiment specification](docs/Dreaming_Transformers_8B_Specification.pdf). The [implementation plan](docs/experiment_implementation_plan.md) records the cluster inventory and approval gates.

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

## Experiment 1

Both repeats of the 38-day OLMo 2 7B study are complete. After the Dutch lessons stopped, nightly dreaming preserved 86% and 89% of the model's improvement through 18 days of other subjects. Ordinary training lost the entire gain in both repeats. The full report compares five schedules with the earlier GPT-2 experiments and gives their measured GPU costs. [Final Experiment 1 report](docs/experiment1-final-report.pdf) · [Daily training schedule and results](docs/experiment1.md) · [Research roadmap](PLAN.md)

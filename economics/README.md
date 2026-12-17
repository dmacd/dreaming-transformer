# Dreaming Transformer economics

Frozen inputs and native measurements are available through Git LFS. For full verification and historical report rebuilds, [restore the original audit files](../ARTIFACTS.md#restoring-the-original-audit-files) first.

The recurring TRACE-500 campaign compared DT, all-history replay, OSFT and causal retrieval over 50 single-source arrivals. All four completed both held-out schedules and missed a registered competence bound by arrival 3. [TRACE report](artifacts/trace-001/report.pdf) · [Frozen policies and workload](artifacts/trace-001/frozen.json) · [Running the TRACE release](trace/README.md)

## OAKS-BABI

The first campaign tested whether each common small model could acquire answerable, dated facts from raw text before measuring the minimum cost of four continual-learning methods. Its result, development diagnostics and 32-arrival preparation-workload timings are in the [campaign report](artifacts/oaks-babi-001/report.pdf). The original research brief and the stopping rules accompany the release. [Brief](references/economics-brief.md) · [Registered campaign](campaign.json) · [Series roadmap](PLAN.md)

## Read the OAKS evidence

- [Manifest](artifacts/oaks-babi-001/manifest.json) records world hashes, partitions, prompts, model revisions, common checkpoint hashes, hardware, calibration, family configurations, cost curves, qualification and uncertainty. Paths to large restartable weights point to the isolated campaign on snet-cluster.
- [Acquisition cohorts](artifacts/oaks-babi-001/qualification-cohorts.csv) include question counts, the accuracy step for one question, both controls, reference accuracy and paired uncertainty for the chosen recipe. [Full reference recipe grid](artifacts/oaks-babi-001/reference-recipes.csv) · [Historical diagnostics](artifacts/oaks-babi-001/historical-diagnostics.csv) · [Threshold sensitivity](artifacts/oaks-babi-001/qualification-sensitivity.csv)
- [Physical attempts](artifacts/oaks-babi-001/trial-attempts.jsonl) preserve configuration, start/stop, worker, failure or supersession, and time for every attempt. [Raw predictions](artifacts/oaks-babi-001/raw-predictions.jsonl.gz) retain model text, question ID, dates, gold aliases, worker flag, verified score, role and source. [Cost events](artifacts/oaks-babi-001/cost-events.jsonl.gz) distinguish operational and audit work.
- [Training steps (external)](../ARTIFACTS.md#restoring-the-original-audit-files) (`artifacts/oaks-babi-001/training-steps.jsonl.gz`), [batch and replay traces (external)](../ARTIFACTS.md#restoring-the-original-audit-files) (`artifacts/oaks-babi-001/batch-traces.jsonl.gz`), [prefix identities](artifacts/oaks-babi-001/prefix-fits.csv) and [scorer parity](artifacts/oaks-babi-001/scorer-parity.json) support independent checks. [Preparation costs](artifacts/oaks-babi-001/preparation-cost-curves.csv) · [Native error components](artifacts/oaks-babi-001/preparation-native-scores.csv) · [Paired uncertainty](artifacts/oaks-babi-001/paired-bootstrap.csv)
- [Source provenance](references/provenance.json) identifies the Run 31 program and notebook, fixed-anchor pilot, 7B final runs, replay comparison and 355M follow-up. The original sampling and checkpoint modules are tracked in the parent checkout at the named base commit. The release can run without the current series' untracked files.

The published Qwen results use explicit greedy decoding. An initial set inherited the checkpoint's sampling defaults. Its complete predictions and costs are preserved with a superseded flag. The final DT workload also uses independent dream-writing and dream-training budgets per incoming token. Three other pilots finished before that DT-only change. Applying [the DT budget patch](references/dream-token-budget.diff) in reverse reconstructs their recorded methods.py hash. Ten earlier prefix-fit worker times were recovered from the [original dispatcher output](references/initial-prefix-worker-stdout.json) to the nearest second after a decimal learning rate truncated their log filenames. The trial records identify those ten estimates individually.

## Run a separate campaign

Use the economics branch at the worktree root. The cluster launcher expects eight NVIDIA GPU workers accessible to Docker, the exact image ID in the manifest and four CPU threads per worker. On snet-cluster the release is at `~/dreaming-transformer-economics/releases/oaks-babi-001/`. It mounts the earlier scaling cache read-only where available. The preparer can also stage the pinned public GPT-2 files into the economics input directory. Worker containers use offline model loading.

```bash
python3 -m economics oaks-babi-002
```

A fresh ID starts a new six-hour clock before preflight. Reusing an ID resumes its atomic stage boundaries. All run data are scoped to `~/dreaming-transformer-economics/runs/<campaign>/`. Each new run verifies public inputs, calibrates all workers, warms the common model, runs both development gates and tests the required families. The sole fallback is Qwen. A qualifying model advances to capacity measurement, bounded development search and sealed confirmation. A failed fallback produces a diagnostic and a separately identified preparation-world workload measurement. Methods receive public chunks and date-qualified queries. Only the evaluator owns the answer timeline.

The passed operating point requires 90% of the positive prefix-reference gain on the acquisition panels and at most five percentage points of historical loss. A low-gain cohort above the 80% control ceiling has a separate absolute retention floor. Search uses raw replay and a frozen lexical or recent-context reader. Dense retrieval, cached-output replay and SEEKR have no validated entries in this release.

## Rebuild and verify the report

With the run and input directories present, the following CPU-only command reconstructs the tables, archived predictions, figures and PDF. It uses Python 3.10 or later, NumPy, PyTorch, matplotlib and ReportLab. The run mirror may omit checkpoint shards because the sealed checkpoint catalog contains their paths, sizes and SHA-256 hashes.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 10 python3 -m economics.release \
  ~/dreaming-transformer-economics/runs/oaks-babi-001 \
  ~/dreaming-transformer-economics/inputs economics/artifacts/oaks-babi-001
```

To regenerate figures and the PDF from the compact tracked artifacts alone, run `python3 -m economics.report economics/artifacts/oaks-babi-001`. The arithmetic companion counts matrix products and attention at their padded shapes. The manifest gives the separate timing denominator, operator coverage and hardware drift. Native phase scores weight the duration of each answer state and average over questions.

Run `python3 -m unittest discover -s economics/tests -v` for the local protocol checks. In the pinned GPU runtime the tensor tests also exercise causal retrieval and raw-window masking. The launcher verifies the warm writer, target gradients, OSFT updates and interrupted three-arrival trajectories on all four families.

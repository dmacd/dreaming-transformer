# Experiment data

The `master` branch contains the scaling, CITB, TRACE and OAKS-BABI measurements. The reproduction guide lists the frozen inputs, release sources, external weights and instructions for restoring native records. [Reproduction guide](../../reproduction/README.md) · [December 10, 2026 cluster inventory](cluster-files.tsv.gz)

## Measurements by study

The table covers both the distributed data and historical audit files.
Use [Git LFS and the archive restoration instructions](../../ARTIFACTS.md)
before running verifiers that need step, arrival or minibatch histories.


| Study | Where to start | What can be measured |
| --- | --- | --- |
| GPT-2 validation and early numerical checks | [Phase 0 records](../../runs/phase0-evidence) | Per-update loss and gradient norm, nightly held-out loss, sampled dreams, one- and two-rank precision checks |
| 7B pilot, source selection and Dutch retention switch | [Pilot](../../runs/phase1-evidence), [candidate probes](../../runs/novelty-candidate-evidence), [retention switch](../../runs/retention-switch) | Learning-rate and source comparisons, retention under different practice schedules, compute use |
| 7B, 38 days | [Five schedules and two seeds](../../runs/experiment1), [compute-matched replay](../../runs/experiment1-uniform-replay) | All 380 core nightly batch traces, ten full core optimizer-step logs, sampled dream text from the dreaming arms and 38 replay traces |
| GPT-2 355M, 38 days | [Replay and OSFT](../../runs/experiment1-355m), [four rolling-teacher runs](../../runs/experiment2-355m), [original nightly dreamer](../../runs/phase0-evidence/colab/gpt2-medium/finetune_free) | Every replay candidate and selection in RoD, uniform replay draws, OSFT updates, acquisition and forgetting by day, GPU time |
| GPT-2 355M adapters, ranks 8, 16, 32 and 64 | [Nine-way comparison](../lora-r8-355m/report.pdf), [rank 8](../../runs/lora-r8-355m), [rank 16](../../runs/lora-r16-355m), [rank 32](../../runs/lora-r32-355m), [rank 64](../../runs/lora-r64-355m) | The four ranks share the same development and official real minibatches. Ranks 8 and 16 each have nine learning-rate fits (342 nightly traces). Ranks 32 and 64 each have eight (304 traces). Each rank has two official 38-day histories, five restart-check traces and sampled GPU memory. |
| GPT-2 124M, CITB | [19-task pilot](../citb-124m), [38-task extension](../citb-124m-extension), [500-example exposure](../citb-124m-500) | Prompt-level answers, reference gains, transfer matrices, execution traces and resource use for each lesson |
| TRACE and OAKS-BABI | [TRACE](../../economics/artifacts/trace-001) and [OAKS-BABI](../../economics/artifacts/oaks-babi-001) | TRACE development and confirmation stages, OAKS-BABI predictions and batch traces, costs and failed attempts. The nine TRACE raw-data tarballs include the source references. All 1,524 cluster trajectory stages match the members of the committed tarballs. |

The 355M replay rankings are JSON Lines, one arrival per line. For example, `runs/experiment1-355m/demand_replay/arrivals/day-01.jsonl` includes the specialist and pretrained losses for each arriving passage. Each update records the old candidates, loss gaps, selected IDs and learner loss. The [355M verifier](../../scripts/report_355m_baselines.py) reconstructs the comparisons from these files.

The supplemental archive preserves 190 worker, controller and test logs, plus 18 progress records, checkpoint references and intermediate analysis files from the original worktree. They include the 355M numerical preflight output and the analysis snapshot made after the first 7B seed. The archive is 231.48 KiB compressed. Its index gives each file's original checkout-relative path, byte length and SHA-256. [Supplemental run records (external)](../../ARTIFACTS.md#restoring-the-original-audit-files) (`supplemental-run-records.tar.gz`) · [File index](supplemental-run-records.tsv)

## Joining CITB answers to training history

Each line of a measurement archive represents one native worker file. The `record` object preserves every native field except `predictions`. For a trajectory stage this includes input row IDs, the training trace, individual cost events, update and audit times, and model, optimizer and peak device bytes. Baselines and isolated-task references retain their own native fields.

| Measurement archive | Native records | Prompt-level answers in its companion files |
| --- | ---: | ---: |
| [19-task pilot](../../runs/citb-124m/measurement-records.jsonl.gz) | 458 | 298,882 |
| [38-task extension and 19-task optimizer control](../../runs/citb-124m-extension/measurement-records.jsonl.gz) | 1,028 | 1,073,099 |
| [500-example exposure](../../runs/citb-124m-500/measurement-records.jsonl.gz) | 914 | 978,645 |

To recover the predictions, open `answer_file` in the corresponding `docs/citb-*` directory. Match the first four columns to `answer_key` (horizon, order or baseline split, policy or reference, stage). The last four columns are the prompt ID, answer, token count and score. Each measurement row also carries the original relative path, its compressed-file SHA-256 and its prediction count. The extension imported the original pilot's 342 stages verbatim. Those stages are in the pilot archive.

The [restore command](../../reproduction/README.md#reanalyze-a-completed-study) reconstructs and checks each compressed native file using a fresh checkout. The [archive script](../../scripts/archive_citb_measurements.py) compares every answer, token count and score with the native worker file before writing a record. This command reproduces the pilot archive from the original run directory and a checkout.

```sh
python scripts/archive_citb_measurements.py runs/citb-124m docs/citb-124m /tmp/pilot-records.jsonl.gz
```

## Cluster storage

Paths in the [compressed TSV](cluster-files.tsv.gz) are relative to the login home directory on `snet-cluster`. The inventory covers 28,494 regular files and 47 symbolic links. The sizes below sum regular-file lengths in GiB. They include working copies of records that are also in Git.

| Cluster directory | GiB | Main contents |
| --- | ---: | --- |
| `dreaming-transformer-phase1` | 1,128.99 | OLMo 2 7B pilot, Experiment 1 snapshots and recovery shards, retention switch, uniform replay, frozen inputs |
| `dreaming-transformer-economics` | 192.87 | TRACE and OAKS-BABI native runs, checkpoints and inputs |
| `dreaming-transformer-phase0` | 96.75 | GPT-2 validation, 355M studies, rank-8 runs and numerical diagnostics |
| `dreaming-transformer-citb-extension` | 37.64 | 38-task extension and paired optimizer control |
| `dreaming-transformer-citb` | 30.01 | 19-task pilot, warm-up and per-method checkpoints |
| `dreaming-transformer-citb-500` | 28.99 | 38-task higher-exposure runs |

Across the six directories, PyTorch distributed checkpoint shards account for 1,176.53 GiB. Files ending in `.safetensors`, including model weights and tokenized inputs, account for another 293.36 GiB. The 11 frozen 7B corpus and token-window files in the [input checksum list](../scaling-inputs.sha256) total 46.24 MiB. The two distinct CITB `run/bank.json.gz` files total 18.15 MiB and contain the assembled prompts. Both banks, their assignments, the upstream source files and all 11 frozen 7B inputs are now in Git. The [archive member inventory](../../reproduction/files.tsv) gives their paths and checksums.

The TSV column `match` describes the comparison with Git before the rerun inputs were added. Look up the cluster path in the [new archive index](../../reproduction/files.tsv) for subsequent additions. A `file` match identifies a tracked file with identical bytes. A `tar-member` match identifies the exact bytes inside a tracked archive. A `citb-record` match points to the split measurement and answer representation described above. A blank match marks a path without a verified mapping. `git_blob_sha1` is available for the compact cluster files that were hashed. The large checkpoint entries give locations and byte lengths.

# Running the TRACE economics comparison

The registered workload has 50 single-task arrivals of 20 labeled examples, 32 served prompts per arrival, and two paired confirmation schedules. The [plan](PLAN.md) defines transfer and the cost bounds. The [campaign manifest](campaign.json) records the data, exact row and workload hashes, seed-specific seventh visits, native score conventions, and Pacific deadline.

The host runner uses the pinned scaling image and its CUDA stack. It expects Docker, eight L40S workers, the read-only model/cache layout described in the [economics release](../README.md), and the pinned TRACE archive in `~/dreaming-transformer-economics/inputs/trace-001/TRACE-Benchmark.zip`. Place this worktree's `economics/` and `src/` under a distinct release directory on snet-cluster. Validate the archive SHA-256 against the manifest before starting.

For the registered overnight run, use the following from `~/dreaming-transformer-economics/releases/trace-001/`.

```bash
export DT_ECON_CAMPAIGN=trace-001
export DT_ECON_START_EPOCH=1796259650
export TRACE_DEADLINE=1796306400
python3 -u -m economics.trace.campaign
```

The controller calibrates each GPU, runs method and restart checks, fits two development reference recipes, profiles eight complete development rotations, and reserves time for held-out confirmation before granting search time. Four families have two workers each. Search compares candidates at common prefixes of 8, 24 and 50 arrivals. It prioritizes a full-horizon candidate in each family. The frozen selection records the actual comparison horizon. The controller confirms all four selections on both held-out schedules, including a development candidate that missed a bound. A controller restart uses the same run ID, frozen selection and completed arrival checkpoints. For a new replication, supply a fresh run ID, start epoch and absolute deadline.

The overnight run also launches `python3 -m economics.trace.delivery_host` on snet-cluster with the same environment. It loads the wheels in `inputs/trace-001/report-wheels/` identified by `report-wheels.json`, hashes every selected checkpoint, and writes the PDF and raw archives under the run's `publication/` directory. On the desktop, `python3 -m economics.trace.collect trace-001 economics/artifacts 1796306400` collects and verifies that publication. The executable release archive contains the scoring and plotting code.

Worker cost events and predictions are in `~/dreaming-transformer-economics/runs/$DT_ECON_CAMPAIGN/`. Each physical attempt has its own job record. The deployment ledger counts initialization, updates and the prescribed query service. External scoring, checkpoint publication and research audits appear in the campaign bill. Each committed stage file contains its 32 service predictions, audit predictions, cost events, source row IDs and batch trace. The latest checkpoint per candidate is published atomically. Resume tests compare the full next-arrival trace, resource counters, predictions and event sequence. A resumed worker's initialization counts as physical campaign spend.

DT budgets dream writing and practice per incoming prompt-plus-answer token after clipping. Replay budgets old example presentations per incoming example. Its batch traces record actual target-token costs, presentation ages and repeated prompts.

The published cost-event file includes every fully written stage. A development stage after its candidate's last restartable checkpoint has `checkpoint_committed=false`. These stages retain their predictions and measured events. The physical attempt records also charge time spent in an arrival interrupted before its stage file was written.

Run the CPU protocol tests with the archive path available.

```bash
TRACE_ZIP=/path/to/TRACE-Benchmark.zip python -m unittest economics.trace.test_stream economics.trace.test_analysis
```

All task scorers work offline. The data member hashes and [native scorer provenance](vendor/sources.json) identify the exact comparison. The frequently audited panel is a fixed set of 32 prompt groups per source. The prompt bootstrap preserves this stratum and uses identical draws across all families, time points and source-only references within a seed. The two seeds remain separate throughout reporting.


## Rebuild the completed paper

From the economics worktree, run the following with Matplotlib 3.8 or later and ReportLab installed. It regenerates the figures and PDF from the tracked confirmation records, frozen policy choices and one recorded input example. A successful rebuild also refreshes the PDF and figure checksums. The example includes the full token IDs, supervised labels, demonstration boundaries and actual model outputs.

```bash
python -m economics.trace.report
```

The Git history records the revised paper. The cluster publication records the original overnight delivery. The campaign publisher can reconstruct the example from the pinned TRACE archive, tokenizer and saved predictions. The [report-writing requirements](../../STYLE.md#reports) apply to the rendered paper.

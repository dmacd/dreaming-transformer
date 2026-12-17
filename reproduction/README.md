# Reproducing the continual-learning experiments

The combined branch contains the frozen task inputs, measured trajectories, answers and accounting records for the scaling, CITB, TRACE and OAKS-BABI studies. You can reanalyze these data on a CPU. To train new models you also need the pinned pretrained weights, tokenizers, GPU runtime and the compute specified by each study. To evaluate or resume a particular trained model you need its checkpoint. The [measurement guide](../docs/experiment-data/README.md) locates the observations for each study.

## Inputs and measurements

Run `git lfs pull` for the frozen inputs and measurements. The archive sizes
below describe the original delivery. The runtime package cache and raw traces
are held externally. [Restore the audit files](../ARTIFACTS.md#restoring-the-original-audit-files)
before checking the full historical checksum list or running a trace verifier.
For a CITB-only analysis, the inputs, report metadata, answers and measurement
records are available through LFS.

The nine archives occupy 219.99 MiB. Their 3,876 entries cover 3,871 distinct cluster paths and represent 562.08 MiB before compression, counting each archived copy. Identical files within an archive share a tar hard link. Paths start at the cluster user's home directory. The inventory gives the original byte length and SHA-256 for each member. [Member inventory](files.tsv) · [Archive checksums](SHA256SUMS)

| Archive | MiB packed | Contents |
| --- | ---: | --- |
| [CITB inputs](citb-inputs.tar.gz) | 51.45 | Both prepared banks, their assignments and manifests, the 50 pinned upstream files, the five native scorer source files and the data used for the common warm-up. The 19-task pilot and 38-task extension use the same 100-example bank. The larger exposure has its own bank. |
| [GPT-2 streams](gpt2-streams.tar.gz) | 17.51 | Separate manifests for the 124M and 355M studies, their byte-identical official stream, and the independent development stream shared by the adapter studies at ranks 8, 16, 32 and 64. |
| [OLMo 2 streams](olmo2-streams.tar.gz) | 32.93 | The 7B pilot and official training windows, novelty and retention-switch windows, their manifests and frozen raw corpus selections. All 11 items in the [registered checksum list](../docs/scaling-inputs.sha256) are included. |
| [Economics inputs](economics-inputs.tar.gz) | 79.16 | The exact TRACE benchmark ZIP, OAKS-BABI world data and the upstream OAKS scorer. TRACE validates the ZIP as a whole. |
| [Validation inputs](validation-inputs.tar.gz) | 9.48 | The strict GPT-2 smoke-test data and the stored Pythia precision-check pools. |
| [Runtime additions (external)](../ARTIFACTS.md#restoring-the-original-audit-files) (`runtime-overlays.tar.gz`) | 19.07 | The CITB scorer packages used by the workers, the PEFT wheel and the seven TRACE reporting wheels. |
| [Frozen releases](frozen-releases.tar.gz) | 0.90 | Historical source, launch scripts and configs from the six project directories. The CITB source audit below maps individual files to their exact release revisions. |
| [CITB completed-run metadata](citb-report-metadata.tar.gz) | 5.44 | Per-order analyses, job receipts, restart checks, optimizer decisions and pilot import records for the three completed studies. |
| [OAKS-BABI completed-run records](oaks-report-records.tar.gz) | 4.05 | Native predictions, training and cost records, job receipts, checkpoint inventories and superseded attempts for the original report reducer. |

## Reanalyze a completed study

Run the following from the checkout on Linux with Python 3.11. Use a new directory for the historical run. Completed-run metadata includes files that tell a training controller a phase has already finished.

```sh
(cd reproduction && sha256sum -c SHA256SUMS)
archive_root=$(mktemp -d)
for part in citb-inputs citb-report-metadata; do
    tar -xzf "reproduction/$part.tar.gz" -C "$archive_root"
done
python3.11 scripts/restore_citb_measurements.py "$archive_root"
```

The restore command joins published prompt answers to their native records, checks the compressed SHA-256 of each worker file and restores files shared between studies. It verifies 458 pilot, 1,028 extension and 914 higher-exposure records containing 2,350,626 answers. The independent verifier recomputed the 6,498, 25,992 and 25,992 policy-by-stage task scores for the three studies, respectively. Its largest difference from a published score was 4.3 × 10⁻¹⁴. No trained weights are required for these checks. [Pilot verifier](../economics/citb/verify.py) · [Published pilot checks](../docs/citb-124m/verification.json) · [Extension checks](../docs/citb-124m-extension/verification.json) · [Higher-exposure checks](../docs/citb-124m-500/verification.json)

With the report dependencies installed, the study's reporting entry points accept these directories. Write regenerated outputs to a separate location.

```sh
pilot="$archive_root/dreaming-transformer-citb/run"
extension="$archive_root/dreaming-transformer-citb-extension/run"
exposure="$archive_root/dreaming-transformer-citb-500/run"
CITB_ROOT="$pilot" python -m economics.citb report "$archive_root/report-pilot"
CITB_ROOT="$extension" python -m economics.citb continuation-report "$archive_root/report-extension"
CITB_ROOT="$exposure" python -m economics.citb exposure-report "$archive_root/report-500" "$extension"
```

All three reporting commands ran from the restored directories. All 50 published CSV tables and all four answer files matched byte for byte after decompression. The extension verifier checked 507 of its 508 imported pilot files. The remaining file is the shared warm checkpoint. To repeat that last provenance check, place the verified `warm/best-1.pt` in the extension's `run/warm/` directory and rerun the extension report. The pilot and higher-exposure verification JSON matched the publications in full.

The four-way 355M verifier also reproduced its published results from the original daily records and restored traces. All 135 tensor shapes and hashes across the 11 archived window bundles matched their data manifests. [355M verifier](../scripts/report_355m_baselines.py) · [Published 355M results](../docs/experiment1-355m/results.json)

For OAKS-BABI, unpack `economics-inputs` and `oaks-report-records` into the same empty directory and give the resulting `runs/oaks-babi-001` and `inputs` directories to `python -m economics.release`. From these records the native scorer verified 134,985 answer rows with zero mismatches. All eight published CSV tables reproduced byte for byte, including the 128-row preparation cost table. The report reducer sums query costs in a fixed order so that Python hash randomization cannot change its last decimal places. The worker recorded 654 additional reader probes as unavailable because their prompts and answer allowance exceeded the context limit. Ten original prefix-worker times were recovered to the nearest second. TRACE includes its nine native stage/reference archives in Git. Set `TRACE_ZIP` to the extracted benchmark ZIP to exercise its data-dependent tests. [OAKS instructions](../economics/README.md) · [Scorer counts](../economics/artifacts/oaks-babi-001/scorer-parity.json) · [TRACE instructions](../economics/trace/README.md)

## Train again or resume

For a fresh CITB campaign, create a separate training directory, for example with `training_root=$(mktemp -d)`, and unpack `citb-inputs` and `runtime-overlays` there. Run the pilot first, the continuation against that finished pilot, then the larger-exposure study against both predecessors. Set `CITB_ROOT` to the output directory for the current campaign. Start training from the checkout root so that the cluster launcher can mount its worker script. The controller reruns the registered warm-up if the selected checkpoint and its completion record are absent. To use the historical warm start directly, install the checkpoint and its matching `warm/done.json` from the completed-run metadata in the pilot's `run/warm` directory. [Pilot commands](../docs/citb-124m/protocol.md) · [Current registration](../economics/citb/continuation.json) · [Current worker](../economics/citb/worker.py) · [Optimizer analysis](../economics/citb/momentum_analysis.py)

| Source to obtain | Stored size | When it is needed |
| --- | ---: | --- |
| `openai-community/gpt2` at `607a30d783dfa663caf39e06633721c8d4cfcd7e` | 0.51 GiB | 124M scaling, CITB and OAKS |
| `openai-community/gpt2-medium` at `6dcaa7a952f72f9298047fd5137cd6e4f05f41da` | 1.42 GiB | 355M scaling, replay, OSFT, and adapter studies at ranks 8, 16, 32 and 64 |
| `allenai/OLMo-2-1124-7B` at `7df9a82518afdecae4e8c026b27adccc8c1f0032` | 27.20 GiB | 7B studies |
| `Qwen/Qwen2.5-0.5B-Instruct` at `7ae557604adf67be50417f59c2c2f167def9a775` | 0.93 GiB | OAKS and TRACE |
| `EleutherAI/pythia-1.4b` at `fedc38a16eea3bd36a96b906d78d11d2ce18ed79` | 2.73 GiB | Additional precision diagnostics |
| CITB `dreaming-transformer-citb/run/warm/best-1.pt` | 474.75 MiB | Direct initialization at the exact selected warm state for any of the three CITB studies |
| OAKS `dreaming-transformer-economics/runs/oaks-babi-001/{gpt2,qwen}/warm/model.safetensors` | 474.71 and 1,884.62 MiB | Direct initialization at the historical OAKS common states. Both hashes are in the [manifest](../economics/artifacts/oaks-babi-001/manifest.json). |
| Study-specific trained weights and optimizer shards | 1,176.53 GiB in distributed shards alone across six directories | Direct resumption at a recorded boundary or new evaluation of a trained checkpoint. The [cluster inventory](../docs/experiment-data/cluster-files.tsv.gz) lists paths and sizes. |

The four primary model data sizes above are the cluster copies, including tokenizer and configuration files and any duplicate weight formats. Obtain the pinned revision or copy the complete model directory with its symlinks and blobs. GPT-2 and Pythia use `snet-cluster:~/dreaming-transformer-phase0/cache/hub/`, OLMo uses `~/dreaming-transformer-phase1/cache/hub/`, and Qwen uses `~/dreaming-transformer-economics/inputs/qwen/`. For example, all three CITB campaigns have a byte-identical selected checkpoint.

```sh
train_pilot="$training_root/dreaming-transformer-citb/run"
mkdir -p "$train_pilot/warm"
rsync -a snet-cluster:dreaming-transformer-citb/run/warm/best-1.pt "$train_pilot/warm/"
tar -xOf reproduction/citb-report-metadata.tar.gz dreaming-transformer-citb/run/warm/done.json > "$train_pilot/warm/done.json"
(cd "$train_pilot/warm" && echo '8e14c384a0bcceedcc59fa2d17c0dc74f148a524d8c7d3a2d08e7a64bf63aa66  best-1.pt' | sha256sum -c -)
```

The historical study images still present on `snet-cluster` have IDs `sha256:b9ba720e217af25cfa1c9b7a140d4ed46176e7a4552e11f14bf81e439ca24559` (12.47 GiB) and `sha256:1c00ab0a587ae528d0258a6664952876249f29dfe4c06d45810d21951ea90111` (12.43 GiB). The image fields in the run manifests select the correct one. For an offline machine, export the relevant image on the cluster with `docker save` and then use `docker load` on the destination. Rebuilding from the [Dockerfile](../Dockerfile) gives a new build whose identity must be checked. The CITB manifests also record the base weight hash, CUDA/PyTorch versions and GPU/driver inventory. [CITB release manifest](../docs/citb-124m/run-manifest.json)

## Limits of an exact historical replay

Every recorded pilot launch-source hash (30/30) and higher-exposure launch-source hash (45/45) matches an archived file. For the extension, 36 of 38 match. The two unmatched launch-time files are `src/economics/citb/__main__.py` and `src/economics/citb/continuation_campaign.py`. Later revisions of both are in the archive. All seven separately recorded optimizer-selection and 38-task training source hashes match. The source audit identifies the required SHA-256, any original Git blob and the frozen release member. A dash in the last column marks the two unmatched files. [Source audit](citb-source-audit.tsv) · [Extension manifest](../docs/citb-124m-extension/run-manifest.json)

The original Colab Run 29/30 caches were unavailable. Git contains the reconstructed windows used for the reported validation and their tensor fingerprints. A fresh wall-clock-matched replay or OSFT run can fit a different number of updates when hardware or load changes. TRACE also allocated work against a real deadline. Use its archived settings, attempts and measured updates for the historical comparison, and give a new campaign a new start and deadline if reproducing the search. [Colab validation](../docs/phase0_validation.md) · [355M measurements](../docs/experiment1-355m/results.json) · [TRACE workload](../economics/trace/campaign.json)

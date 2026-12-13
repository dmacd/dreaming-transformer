# GPT-2 medium replay, capabilities and factual memory

The training backbone is the project's pinned GPT-2 medium at revision `6dcaa7a952f72f9298047fd5137cd6e4f05f41da`. Every fit uses the Colab stream settings, FP32 Adam state, BF16 compute, a batch of 16, and a learning rate of 0.00003. Schedules and results are identified by seed, night and input hashes. Large recovery states live in `/data/dreaming-gpt2-exp345` on `snet-cluster`.

## Replay and evening review

Compare each control to its own seed's dreaming trajectory. Stored replay retains up to 4,096 earlier real passages and therefore violates the paper's no-stored-data constraint. Each day's 608 training passages enter the reservoir once, after its last update. Evening review without dreams sees each arriving batch once and makes two shuffled evening passes. The historical time-matched uniform replay uses its original schedule and unrestricted archive. [Specification, sections 9.2–9.4](../Dreaming_Transformers_8B_Specification.pdf) · [Earlier replay study](../experiment1-355m/report.pdf)

## Capability evaluation

The prompt archive contains every rendered request, target, example count, task revision and SHA-256 receipt. It uses lm-evaluation-harness 0.4.10, its official dataset splits, its default non-chat prompts and complete demonstrations. Five-shot MMLU uses the development examples. WinoGrande and GSM8K use examples drawn from their training splits with a deterministic per-item seed. When a request exceeds the 1,024-token context, drop whole demonstrations and preserve the question and all four-choice alternatives where applicable. GSM8K reserves 256 output tokens. HumanEval uses greedy generation up to the remaining context, then the official grader in an unprivileged, read-only, network-isolated CPU container. Every checkpoint uses the same prompt bytes. [Frozen requests](inputs/capability-requests.tar.gz) · [Harness](https://github.com/EleutherAI/lm-evaluation-harness) · [HumanEval grader revision](https://github.com/openai/human-eval/tree/b9453e8f1865df0a0057a1383767caa400acfbcf)

Report normalized accuracy for HellaSwag and ARC-Challenge, flexible-extraction exact match for GSM8K, greedy pass@1 for HumanEval, and accuracy for MMLU, WinoGrande, the three Belebele languages and labeled PubMedQA. Report full-shot and reduced-shot results separately. Absolute proportions have Wilson intervals. Checkpoint differences use 20,000 paired item bootstrap replicates, stratified by subject for MMLU. These intervals measure item uncertainty for the observed checkpoints.

## Dated factual pilot

Split document families before packing windows. A news article URL, a scientific DOI and a Rust package each define a family. Exclude cross-split passages sharing any contiguous 32 GPT-2 tokens. Source shortfalls can be filled only on the same date. Keep separate monthly reference passages. The actual December stream has 8,512 training windows and 448 daily holdouts, plus 32 monthly references per source. Rust supplied 7,730 training windows, VOA supplied 495 and Europe PMC supplied 287. [Pilot manifest](inputs/pilot-stream.json)

VOA articles come from MOT v1.11 and retain both publication and modification timestamps. Scientific abstracts must match a first-version bioRxiv or medRxiv deposit indexed in Europe PMC, with an eligible deposited license and the same publication date. Rust source files must come from a checksum-verified crate version with an eligible license. Every selected window records document IDs, token offsets, dates, licenses and text hashes. MOT credits Chester Palen-Michel, June Kim and Constantine Lignos. The collection is CC BY 4.0. [MOT release](https://github.com/bltlab/mot/releases/tag/v1.11) · [Europe PMC](https://dev.europepmc.org/RestfulWebService) · [bioRxiv version metadata](https://api.biorxiv.org/) · [Cargo registry index](https://doc.rust-lang.org/cargo/reference/registry-index.html)

Offline Qwen2.5-7B-Instruct, revision `a09a35458c702b33eeacc393d103063234e8bc28`, proposes questions from the text visible within a single window. Retain a verbatim supporting span and an answer appearing within it. In a second pass, the generator selects an answer from the shuffled options with the excerpt available and can reject an ambiguous question. Pair training and held-out questions by date and source without using GPT-2 scores. GPT-2 sees the question alone and scores the four full answer continuations. Normalize their sequence log likelihoods over the four alternatives. The accompanying accuracy is the fraction for which the gold answer has the largest likelihood. [Generator](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)

For the December 1–14 pilot, average the two ordinary-nightly training seeds within each UTC date, then resample those 14 dates jointly across trained and held-out questions 20,000 times. The primary readout is the pre-to-post change in correct-answer log probability. Advance when both its trained-question mean and the trained-minus-held-out difference have positive lower two-sided 95% limits. A failed gate pauses the 180-day study for probe review. Price the 6,516,000 nightly official scores using measured 40-question and 7,200-question scorer times before launching the ten long fits.

Before either pilot fit, a source-stratified inspection of 18 candidate questions identified five with ambiguous wording or incomplete support. For example, one asked for a minister's name and offered four countries. Exclude those five and apply an additional offline question-and-answer validity check to every candidate. When a date lacks matched questions, ask the same generator to focus on specific unused evidence lines in the original token windows. Record all attempts and quality decisions. [Draft review and dispositions](inputs/pilot-draft-review.json)

The frozen bank has 112 VOA, 106 Rust and 62 Europe PMC questions in each exposure group. A second, source-stratified review found 10 of 30 questions needed replacement. All ten replacements were checked against the actual selected window. Four received a scope or evidence clarification. The original questions and distractors came from the offline writer. One final stem used its rewrite verbatim and three incorporated reviewer wording. The blind verifier selected the keyed answer for each of the four. All of this happened before GPT-2 factual scoring. The held-out and training banks retain identical daily source counts. [Final questions](inputs/pilot-probes.jsonl.gz) · [Window and answer audit](inputs/pilot-probe-audit.json) · [Manual dispositions](inputs/pilot-final-review.json) · [Original and revised wording](inputs/pilot-scope-review.json)

## Frozen 180-day corpus

The independent auditor retokenized all 115,776 selected windows from their versioned documents for January 1 through June 28, 2024. There are 109,440 training windows, 5,760 daily holdouts and 576 monthly evaluation windows across 9,353 source families. Rust supplies 100,103 training windows (91.5%), VOA 6,080 and Europe PMC 3,257. Eight dates required additional eligible crate releases. The audit found zero shared 32-token spans across the protected splits or with the December pilot. Within training, 22,441 windows (20.5%) contain a span of 32 or more tokens from an earlier training date. A later release can therefore repeat earlier material. [Stream manifest](inputs/dated-stream.json) · [Independent corpus audit](inputs/dated-corpus-audit.json) · [Versioned source documents](inputs/dated-documents.jsonl.gz) · [Indexed token windows](inputs/dated-windows.tar.gz)

## Reproducing the comparisons

The cluster study directory has `inputs`, `runs`, `results`, `releases` and `reference` subdirectories. The original text stream is the Colab reconstruction under `~/dreaming-transformer-phase0/data/gpt2-medium-colab-rebuilt`. Each fit's manifest records the training source hash, model and input revisions, package versions, precision and optimizer settings. Each checkpoint index maps a night to its reloadable weight directory. The four-choice scores preserve the likelihood of every answer option.

Run the following commands from the repository with `STUDY` set to the absolute study directory. The frozen-request check covers 31,206 items across 66 task files and preserves all 103 MMLU management items, including embedded Unicode line separators. [Frozen request verification](evidence/frozen-request-check.json)

```bash
PYTHONPATH=src python scripts/exp345/core_results.py "$STUDY" "$STUDY/reference" "$STUDY/results/core"
python scripts/exp345/capability_results.py "$STUDY" "$STUDY/results/core" core
python scripts/exp345/fact_results.py "$STUDY" pilot
python scripts/exp345/costs.py "$STUDY"
```

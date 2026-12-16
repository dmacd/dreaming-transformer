# Experiment 5 on a four-category sequence

The original 355M stream supplied 100,103 Rust windows out of 109,440. It measured adaptation mainly to Rust. The replacement gives the four categories equal daily targets. It retains the same calendar, learning rates, batch size, context length and two-seed design. The original 355M results and the four completed nights of the withdrawn 7B pilot remain separate.

## December pilot

The [355M two-seed pilot](355m/pilot/gate.json) passed. Correct-answer log probability improved by 3.014 nats on training questions and 0.367 on unseen questions. The paired gain was 2.647 nats, with a 95% interval of 1.709 to 3.658. Both seeds came out positive individually. The corresponding accuracy advantage was 4.64 percentage points, with a 95% interval that includes zero.

| Category | Training gain minus unseen gain in nats | Paired 95% interval |
|---|---:|---:|
| Reporting | 1.53 | 0.54 to 2.72 |
| Research and technical discussion | 1.95 | 1.00 to 2.95 |
| Reference | 1.72 | 1.07 to 2.40 |
| Rust | 5.39 | 2.04 to 8.74 |
| All three non-code categories | 1.73 | 1.30 to 2.15 |

This [secondary breakdown](355m/pilot/source-acquisition.json) resamples 14 dates together across seeds. Rust contributes about half the overall gain despite its quarter share. Answer lengths differ by category, and longer choices can have larger log-probability changes. These exploratory intervals use the same day clusters with a separate bootstrap draw. They do not affect the pilot decision.

Seven dates have a full week of follow-up. On [non-Rust questions](355m/pilot/category-all_except_code-effects.csv), the trained-minus-unseen advantage seven days later was 1.17 nats above the pre-lesson score (95% interval 0.57 to 1.60). It fell by 0.59 nats from the immediate post-lesson score on those same dates (0.27 to 0.90). The corresponding accuracy advantage over pre-lesson was 4.76 percentage points (−0.95 to 11.90). These early estimates come from ordinary nightly training only. The same analysis reports [reporting](355m/pilot/category-news-effects.csv), [technical discussion](355m/pilot/category-science-effects.csv), [reference](355m/pilot/category-reference-effects.csv) and [Rust](355m/pilot/category-code-effects.csv) separately.

The [355M writer review](355m/pilot/scope-review.json) and [7B writer review](7b/pilot/scope-review.json) record excluded drafts and replacements. Both banks contain 70 trained and 70 unseen questions in each category. Of the 560 native 7B questions, 205 came from a GPT-2 draft with the same answer and a visible supporting span. Writer checks improve scope but cannot guarantee that every question is unambiguous.

The [355M scorer timing](355m/pilot/projected-cost.json) measured 421 questions/s for a 40-item bank and 596 questions/s for 7,200 items. The estimate of 65.4 L40S GPU-hours covers the twelve chronological fits, their measurements and writing the probes. Pooled IID is additional and receives a ceiling from each same-seed dreaming run.

The [355M sweep](355m/standard-replay/selection.json) selected 0.2% of available history per fresh minibatch again. It averaged 2.5332 nats per token at the pilot endpoint, weighting all four categories equally. Both the [ordinary](355m/pilot/restart-verification.json) and [mixed replay](355m/standard-replay/restart.json) runs reproduced the uninterrupted third night.

### OLMo 2 7B

The [7B pilot](7b/pilot/gate.json) passed. Training questions improved by 1.929 nats and unseen questions by 0.070. The difference was 1.931 nats at seed 0 and 1.788 at seed 1. The two-seed mean was 1.859 nats (95% interval 1.424 to 2.367). Four-choice accuracy improved by 6.79 percentage points more on training questions than on unseen questions (2.14 to 11.07).

All four [category estimates](7b/pilot/source-acquisition.json) were positive. With [Rust excluded](7b/pilot/category-all_except_code-effects.csv), the mean advantage over the pre-lesson score was 1.73 nats on the lesson date and 1.85 nats seven days later (1.31 to 2.30). Only seven lessons reached age 7. On those same lessons, the change since the immediate post-lesson score was +0.36 nats (−0.26 to 1.08). The data leave room for both forgetting and further improvement.

The two [pilot fits](7b/pilot/projected-cost-7b.json) cost 16.42 and 15.29 L40S GPU-hours. The [eight-GPU scorer](7b/pilot/scorer-timing.json) took a median of 1.53 seconds for 40 items and 172.00 seconds for 7,200. The [ordinary restart](7b/pilot/restart-verification.json) reproduced night 3. These results concern ordinary training on the December pilot. The two scales have distinct tokenizers and question banks, so their gains do not establish a scaling effect.

## What arrives on one UTC date

| Category | Dated text available to the sampler | Training | Daily validation | Questions on training / unseen text |
|---|---|---:|---:|---:|
| Reporting | VOA articles, supplemented by a single forecast discussion per weather office | 152 | 8 | 5 / 5 |
| Research and technical discussion | Europe PMC abstracts, supplemented by original Stack Exchange questions and answers | 152 | 8 | 5 / 5 |
| Reference | English Wikipedia revisions | 152 | 8 | 5 / 5 |
| Software | Licensed Rust source from crates.io releases | 152 | 8 | 5 / 5 |

A training window contains 257 tokens for 256 next-token predictions. The sampler concatenates text only within one date, category and split, then shuffles the 608 training windows for that date with the seed shared across methods. A category that exhausts its entire dated supply can yield as few as 120 training windows. Remaining places are shared across non-code categories up to 168 each. Rust can never exceed 152. If those limits cannot be met, the sampler records the shortfall before training.

Each monthly evaluation bank contains 32 windows per category. There are also up to 24 additional unseen windows per category and day for selecting answerable control questions. They never enter training or daily validation. The audit checks original dates and versions, document families, retokenization, window hashes, 32-token overlaps with protected data and the earlier pilot, and exact supporting evidence for every answer. The held-out factual questions need not come from the daily validation sample.

## What the 180-day manifests contain

The [355M mix](355m/dated/mix.json) and [7B mix](7b/dated/mix.json) each have exactly 27,360 training and 1,440 daily validation windows in each category. Every date met its target with no redistribution. The sampler balances categories. Within each category the available providers contribute different amounts.

| Share of provider text tokens in training | [355M manifest](355m/dated/stream.json) | [7B manifest](7b/dated/stream.json) |
|---|---:|---:|
| VOA | 5.6% | 5.2% |
| National Weather Service | 19.4% | 19.8% |
| Europe PMC | 3.1% | 3.0% |
| Stack Exchange | 21.9% | 22.0% |
| English Wikipedia | 25.0% | 25.0% |
| Rust | 25.0% | 25.0% |

The [355M audit](355m/dated/corpus-audit.json) and [7B audit](7b/dated/corpus-audit.json) found zero protected 32-token overlaps across the 180 dates. Within training, 5,258 GPT-2 windows and 4,013 OLMo windows share a 32-token span with an earlier training date. This is natural repetition within the stream.

The [355M official bank](355m/dated/probes.json) passed its [evidence audit](355m/dated/probe-audit.json). Each category contributes 900 trained and 900 unseen questions. The [review](355m/dated/scope-review.json) replaced two repeated question stems before the final merge. The 7B bank will receive the same checks.

## Which versions are eligible

* [VOA via MOT v1.11](https://github.com/bltlab/mot/releases/tag/v1.11), [Europe PMC](https://dev.europepmc.org/RestfulWebService) and [Cargo](https://doc.rust-lang.org/cargo/reference/registry-index.html) retain the original source and license filters.
* The [Iowa Environmental Mesonet archive](https://mesonet.agron.iastate.edu/nws/text.php) supplies [National Weather Service](https://www.weather.gov/disclaimer) discussions. Each record identifies its issuing office, UTC time, archive member and original bulletin hash. Repeated updates from a single office on the same date are omitted.
* The [Stack Exchange archive](https://huggingface.co/datasets/flymin/stackexchange_20260331/tree/0965a54ad5f70f5cca3a63512dfd0e530527b8b8) supplies the initial Markdown body for each post under [CC BY-SA 4.0](https://stackoverflow.com/help/licensing). A thread and its replies stay in the same split. The initial revision, post link and author identifier are recorded.
* The [English FineWiki archive](https://huggingface.co/datasets/HuggingFaceFW/finewiki/tree/8bd13e72e6a002407649b3e898535f42ceb1aeb9/data/enwiki) supplies wikitext for the revision whose timestamp matches the date. Links and formatting are stripped and live templates are excluded. Revision links identify the page and its contributors under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

An arrival date identifies a document version. The fact may have been known earlier. In particular, encyclopedia facts can predate an edit by years, and later archives omit deleted material. Base and pre-lesson scores measure how much the model could already answer. The two tokenizers have independent window boundaries. Each scale uses one bank shared by all its methods, and a question carries over only when the exact evidence survives tokenization in the correct split.

## Decisions before the long runs

December 1–14, 2023 is reserved for the pilots. A scale advances to January 1–June 28, 2024 only if the paired 95% lower bounds on trained acquisition and trained-minus-held-out acquisition are both positive. Days are resampled together across both seeds. Each scale selects its mixed replay fraction on equal-weight daily validation loss across the pilot, then checks recovery. Whole-sequence budget matching uses the replacement dreaming and replay timings. The old reservoir schedule is retired. The pooled IID condition may stop early on monthly validation and restore the best weights.

The [runner](../../scripts/exp345/balanced_campaign.py), [sampling policy](../../scripts/exp345/balance.py), [pinned source files](../../scripts/exp345/dated-sources.json) and [archive receipts](source-archives.json) define this study. The cluster holds the native token tensors, text, live checkpoints and per-item journals. The [checksums](sha256.json) cover the saved manifests and completed decisions. The uncompressed [pilot writer](pilot-writer.py.gz) matches the generator hash recorded in both pilot banks. The official writer applies the same scope exclusions during generation, before final review.

## Reproducing or resuming the campaign

The new cluster root is `/data/dreaming-gpt2-exp345/balanced`. Its `release` contains the runner and its `builder` contains the source preparation modules. The preparation container uses the original project caches, the frozen historical documents, PyArrow, `libarchive-c==5.3` and `mwparserfromhell==0.7.2`. The [collector](../../scripts/exp345/collect_balanced.py) fetches the dated archive inventory. The [preparation script](../../scripts/exp345/balanced_prepare.py) takes `setup`, then `pilot` and `dated` in that order so that pilot evidence is protected. Do not rebuild the frozen inputs when resuming.

The cluster controller runs with `DREAMING_STUDY_ROOT` set to the new root's `study` directory and the release's `src` and `scripts` on `PYTHONPATH`. A nonblocking exclusive lock on `campaign.lock` permits one controller. Each invocation runs a single scale. The default is `--scale 355m`. Keep 7B training and probe generation paused until the 355M results have been reviewed. Restarting the controller resumes verified stages and in-progress journals for the selected scale. The [archive worker](../../scripts/exp345/olmo7_cold.py) checks SHA-256 on both hosts before releasing a second copy. It leaves a location receipt alongside the original metadata. A fit's active recovery state stays on the cluster.

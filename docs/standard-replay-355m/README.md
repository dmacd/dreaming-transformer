# Standard replay at 355M

Each arrival brings 16 new training passages. If `H` passages have already arrived and `f` is the selected historical fraction, sample `ceil(f × H)` of those passages uniformly without replacement. Take one Adam step on the combined token loss of the fresh and sampled passages. Then admit the 16 new passages to history. The next arrival can draw from them, including on the same date. Training-only global row IDs identify the complete archive. The first update has an empty archive.

After `N` arrivals the archive holds `16N` passages and the model has taken `N` optimizer steps. The total number of historical presentations is the sum of `ceil(16fi)` for `i = 0 … N−1`, approximately `8fN(N−1)`. Keeping the fraction fixed therefore makes total replay work grow quadratically with stream length.

Gradient accumulation keeps every physical batch mixed after that first update. Each physical batch holds at most 17 passages, and each selected passage has unit total weight in the optimizer batch. When a large historical sample needs more than 16 physical batches, a fresh passage can be evaluated several times. Its loss weight is divided over those passes. The resource tables count effective and physically processed tokens separately. [Sampling schedule](../../src/dreaming_transformer/schedule.py) · [Mixed optimizer update](../../src/dreaming_transformer/trainer.py) · [Physical batch partition](../../src/dreaming_transformer/standard_replay.py)

## Pilot selection

The December 1–14, 2023 pilot compares historical fractions of 0.0125%, 0.05%, 0.2% and 0.8% at seeds 0 and 1. The decision uses the final next-token loss on all 448 daily holdout windows, with equal weights for Rust, VOA and Europe PMC, then equal weights for the two seeds. The smaller fraction wins an exact tie. The pilot uses the earlier frozen December corpus and question bank. Selection uses only the holdout text. [Pilot rule](../../scripts/exp345/standard_campaign.py) · [Frozen December stream](../experiment345-355m/inputs/pilot-stream.json)

Both seeds selected **0.2%**. The source means used 259 Rust, 129 VOA and 60 abstract holdouts. Relative to 0.05%, the selected fraction improved Rust by 0.027 nats/token and increased losses on VOA and abstracts by 0.003 and 0.005. The eight unrounded measurements and their training-record checksums were locked before any official fit started. [Selection receipt](selection.json)

| Historical fraction | Seed 0 loss | Seed 1 loss | Mean loss |
|---|---:|---:|---:|
| 0.0125% | 2.43909 | 2.43638 | 2.43774 |
| 0.05% | 2.43694 | 2.42995 | 2.43344 |
| 0.2% | **2.42865** | **2.42583** | **2.42724** |
| 0.8% | 2.47776 | 2.47531 | 2.47653 |

The independent audit reproduced all 4,256 optimizer batches across the eight pilot fits. A separate process exited after night 2 at seed 1 and reloaded its optimizer and reconstructed archive. On night 3 it reproduced all 38 losses and gradient norms, all nine evaluation-bank losses and all 160 factual scores. [Pilot samples, tokens and time](pilot-runs.csv) · [Pilot evidence archives](evidence/pilot/archives.json) · [Recovery comparison](restart.json)

## 38-day results

Standard replay and nightly dreaming ended within 0.004 nats/token of one another at each seed on the same five held-out subject banks. Dutch stopped arriving after night 20. Over the next 18 nights standard replay improved on unseen Dutch by another 0.109 and 0.108 nats, while nightly dreaming lost 0.204 and 0.182 nats. During that gap the replay learners drew older Dutch passages 3,824 and 3,850 times, covering 2,065 and 2,058 distinct training windows. Standard replay learned less during the first teaching phase and produced somewhat more general-English drift. Paired entries below give seeds 0 and 1. [Daily losses](core-losses.csv) · [Per-subject losses](core-subjects.csv) · [Archived comparison schedules](../experiment345-355m/conditions.csv)

| Schedule | First-phase gain ↑ | Day-38 loss ↓ | Dutch loss change, nights 20–38 ↓ | WikiText loss change ↓ |
|---|---:|---:|---:|---:|
| Standard replay | 0.688 / 0.705 | 2.8998 / 2.9029 | −0.109 / −0.108 | +0.125 / +0.118 |
| Nightly dreaming | 0.799 / 0.774 | 2.9033 / 2.9009 | +0.204 / +0.182 | +0.095 / +0.089 |
| Earlier 4,096-passage reservoir | 2.221 / 2.187 | 5.4959 / 5.5012 | +2.784 / +2.810 | +2.993 / +3.140 |

Each standard fit took 0.319 L40S GPU-hours. It used 1,444 optimizer steps, 23,104 fresh passages and 34,057 historical passages, with 14,633,216 target tokens processed. The final update contained 16 fresh and 47 historical passages. Each seed used 4,087 physical batches. The first contained the initial arrival, and the other 4,086 contained both fresh and historical passages. At seed 0 the earlier time-matched uniform replay and Replay on Demand scored 4.1114 and 3.1285 on the same incoming passage order. [Training counts and costs](core-runs.csv) · [Mixed batches by night](core-batches.csv) · [Native histories](evidence/core/archives.json) · [Earlier replay results](../experiment1-355m/results.json)

## Reproducing the study

The training release is `244fe04`. The campaign script runs the eight trials, checks a real optimizer restart, locks the fraction, launches two 38-day and two 180-day controls and evaluates the twelve 30-night milestones. All fits use the project’s pinned GPT-2 medium checkpoint `6dcaa7a952f72f9298047fd5137cd6e4f05f41da`, the Colab profile, and learning rate `3e-5`. Frozen streams, factual questions, benchmark prompts and earlier comparison runs are shared with Experiments 3–5. The short stream at seed 0 also supplies the comparison with the earlier time-matched uniform replay and Replay on Demand. Both used the same incoming passages. [Original evidence and manifests](../experiment345-355m/README.md) · [Earlier replay study](../experiment1-355m/report.pdf)

The cluster study root is `/data/dreaming-gpt2-exp345`. The new runs are under `runs/standard-pilot`, `runs/standard-restart`, `runs/standard-core` and `runs/standard-dated`. The retained-weights tables contain paths relative to that root. The following commands use `STUDY` for its absolute path. Use the project’s pinned training image and frozen evaluation environment for the corresponding stages.

```bash
python scripts/exp345/standard_campaign.py
python scripts/exp345/fact_results.py "$STUDY" standard-dated
python scripts/exp345/capability_results.py "$STUDY" "$STUDY/results/standard-replay" standard-dated
for stage in pilot restart core dated capabilities; do
    python scripts/exp345/standard_results.py "$STUDY" "$stage"
done
python scripts/exp345/standard_delivery.py docs/standard-replay-355m docs/experiment345-355m
python scripts/exp345/standard_report.py docs/standard-replay-355m docs/experiment345-355m
```

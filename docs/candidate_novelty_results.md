# Novelty results for candidate sources

Newly created Dutch Wikipedia articles were the only candidate to meet the learning criterion in both repeats. Julia improved predictions in both repeats and fell just short of the cutoff in the first. The biomedical and French samples produced slightly worse predictions after training. [Run results](../runs/novelty-candidate-evidence/candidate_results.json)

Each probe started from the same OLMo 2 7B weights and trained for one day on a candidate source without dreams. The two seeds vary which windows are used for training and in what order. Each source has a pool of 640 windows and a common set of 128 evaluation windows from separate documents. The original seven comparison sets accompany each candidate. A positive value means prediction loss went down on that candidate's held-out examples. The agreed cutoff was a drop of 0.05 nats in both seeds. [Bundle manifests](../runs/novelty-candidate-evidence/bundles)

| Candidate | Seed 0 CE drop | Seed 1 CE drop | Outcome |
| --- | ---: | ---: | --- |
| Julia v1.12.5 source | +0.04485 | +0.06497 | Cleared the cutoff in one seed |
| Newly created Dutch Wikipedia articles | +0.13986 | +0.14820 | Cleared the cutoff in both seeds |
| Recent biomedical abstracts | −0.01208 | −0.00168 | Loss rose in both seeds |
| Newly created French Wikipedia articles | −0.03458 | −0.02828 | Loss rose in both seeds |

The Dutch result gives the longer dreaming experiment a source on which to measure whether the gain from new material survives subsequent training. Expanding that source for the full stream requires additional windows from separate documents. This comparison measures first-day learning from each candidate. [Original pilot narrative](pilot_scientific_summary.md)

## Source snapshots

- Julia used 605 files from the pinned v1.12.5 revision. Complete files were assigned to training or evaluation before tokenization. [Julia revision](https://github.com/JuliaLang/julia/commit/5fe89b8ddc166260bfcd4a195b305aff0ccad686)
- Dutch used 518 articles with first revisions from October 26 through November 19, 2026. French used 378 articles from October 30 through November 19. The archived text came from those exact first revisions, fetched in batches and stripped of markup with mwparserfromhell 0.7.2. [MediaWiki revision API](https://www.mediawiki.org/wiki/API:Revisions)
- The biomedical sample used 998 CC BY or CC0 abstracts from Europe PMC's PubMed-indexed open-access results. All selected records had June 30, 2025 as their first publication date in the index. [Europe PMC search API](https://dev.europepmc.org/RestfulWebService)

All eight probes completed on `snet-cluster` and used **1.30 of 2 approved eight-GPU node-hours**. The bundle manifests, metrics and step traces are tracked under `runs/novelty-candidate-evidence`. The four compressed source snapshots are archived on the cluster under `~/dreaming-transformer-phase1/candidate-novelty/raw/`. [Source archive and token-window hashes](scaling-inputs.sha256) · [Compute record](../runs/novelty-candidate-evidence/usage.json)

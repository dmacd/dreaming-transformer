"""Produce tables and a provenance record from committed, measured task boundaries."""

import csv
import gzip
import json
from collections import Counter
from contextlib import contextmanager
from io import TextIOWrapper
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from .analysis import estimate, frontiers, observations, transfer_scores, weights
from .files import CONFIG, ROOT, file_hash, read, save
from .verify import verify


def flatten(record, prefix=""):
    """Convert nested uncertainty and cost records into named CSV columns."""
    fields = {}
    for name, value in record.items():
        name = prefix + name
        if isinstance(value, dict):
            fields.update(flatten(value, name + "_"))
        else:
            fields[name] = value
    return fields


@contextmanager
def text_output(path, compresslevel=6):
    """Write UTF-8 publication material with a reproducible gzip header."""
    if path.suffix == ".gz":
        with gzip.GzipFile(filename=path, mode="wb", compresslevel=compresslevel, mtime=0) as raw:
            with TextIOWrapper(raw, encoding="utf-8", newline="") as output:
                yield output
    else:
        with path.open("w", encoding="utf-8", newline="") as output:
            yield output


def table(path, rows):
    """Write an ordered union of measured fields, retaining empty cells for unavailable quantities."""
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with text_output(path) as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def panel_comparisons(study, bank, baseline):
    """Pair methods on every primary prefix and revisit the same lessons on the larger panels."""
    h, order, part = study["horizon"], study["order"], study["split"]
    tasks = study["tasks"]
    panels = [bank["tasks"][t][part] + bank["tasks"][t][part + "_extra"] for t in tasks]
    draws = [weights(t, part, p) for t, p in zip(tasks, panels, strict=True)]
    primary = [bank["tasks"][t][part] for t in tasks]
    primary_draws = [weights(t, part, p) for t, p in zip(tasks, primary, strict=True)]
    baseline_scores = np.array(
        [observations(baseline, p, w) for p, w in zip(primary, primary_draws, strict=True)]
    )
    reports = {(r["policy"], r["stage"], r["task"]): r for r in study["expanded"]}
    cells = {(r["policy"], r["stage"], r["task"]): r for r in study["matrix"]}
    ordinary, summaries, paired = {}, [], {}
    ordinary_matrix = None
    for policy in CONFIG["policies"]:
        paired[policy] = {}
        matrix = np.empty((h + 1, *baseline_scores.shape))
        matrix[0] = baseline_scores
        diagonal = []
        folder = ROOT / "trajectories" / str(h) / str(order) / policy
        for stage in range(1, h + 1):
            pred = read(folder / f"stage-{stage:02d}.json.gz")["predictions"]
            matrix[stage] = [observations(pred, p, w) for p, w in zip(primary, primary_draws, strict=True)]
            paired[policy][stage] = transfer_scores(matrix, stage)
            for name, values in paired[policy][stage].items():
                recorded = study["series"][policy][stage - 1][name]["value"]
                if not np.isclose(values[0], recorded, rtol=0, atol=1e-8):
                    raise ValueError(f"Paired {name} disagrees with {policy} at stage {stage}")
            diagonal.append(observations(pred, panels[stage - 1], draws[stage - 1]))
            if stage not in CONFIG["milestones"]:
                continue
            scores = np.array([observations(pred, p, w) for p, w in zip(panels, draws, strict=True)])
            changes = scores[:stage] - np.asarray(diagonal)
            for j, task in enumerate(tasks):
                report = reports[policy, stage, task]
                summary = estimate(scores[j])
                if not np.isclose(summary["value"], report["score"], rtol=0, atol=1e-8):
                    raise ValueError("Milestone prompt scores do not match the recorded mean")
                report.update(low=summary["low"], high=summary["high"])
                if j < stage:
                    report.update(flatten({"since_lesson": estimate(changes[j])}))
            metrics = dict(AR=scores[:stage].mean(0), BWT=changes[:-1].mean(0))
            if policy == "sequential":
                ordinary[stage] = metrics
            differences = {k: estimate(v - ordinary[stage][k]) for k, v in metrics.items()}
            summaries.append(
                dict(
                    policy=policy,
                    stage=stage,
                    rows=sum(len(p) for p in panels[:stage]),
                    **{k: estimate(v) for k, v in metrics.items()},
                    versus_sequential=differences,
                )
            )
        if policy == "sequential":
            ordinary_matrix = matrix
        else:
            delta = matrix - ordinary_matrix
            for stage in range(1, h + 1):
                for j, task in enumerate(tasks):
                    cell = cells[policy, stage, task]
                    cell["score_vs_sequential"] = estimate(delta[stage, j])
                    if j < stage:
                        cell["retention_vs_sequential"] = estimate(delta[stage, j] - delta[j + 1, j])
    pair_rows = []
    for control, method in combinations(CONFIG["policies"], 2):
        for stage, metrics in paired[method].items():
            change = {k: estimate(v - paired[control][stage][k]) for k, v in metrics.items()}
            pair_rows.append(dict(stage=stage, method=method, control=control, **change))
    return summaries, pair_rows


def reference_results(study, bank, base, signature):
    """Compare the selected isolated checkpoint with a reference given exactly three passes."""
    h, order, part = study["horizon"], study["order"], study["split"]
    fixed_gains, same_epoch = [], []
    for reference in study["references"]:
        task = reference["task"]
        primary = bank["tasks"][task][part]
        panel = primary + bank["tasks"][task][part + "_extra"]
        suffix = Path(str(h)) / str(order) / (task + ".json.gz")
        selected = read(ROOT / "references" / suffix)["predictions"]
        fixed = read(ROOT / "references-three-pass" / suffix)
        if fixed["epochs"] != CONFIG["stream"]["passes"] or fixed["signature"] != signature:
            raise ValueError("Three-pass reference exposure or initialization differs")
        if reference["best_epoch"] == fixed["epochs"]:
            if fixed["predictions"] != selected:
                raise ValueError("Independent specialists disagree at the same selected epoch")
            same_epoch.append([h, order, task])
        primary_draws = weights(task, part, primary)
        fixed_score = observations(fixed["predictions"], primary, primary_draws)
        fixed_gains.append(fixed_score - observations(base, primary, primary_draws))
        draws = weights(task, part, panel)
        expanded_score = observations(selected, panel, draws)
        expanded_base = observations(base, panel, draws)
        reference.update(
            primary_rows=len(primary),
            expanded_rows=len(panel),
            expanded_absolute=estimate(expanded_score),
            expanded_gain=estimate(expanded_score - expanded_base),
            three_pass_absolute=estimate(fixed_score),
            three_pass_gain=estimate(fixed_gains[-1]),
            three_pass_expanded_gain=estimate(
                observations(fixed["predictions"], panel, draws) - expanded_base
            ),
            three_pass_training_seconds=fixed["training_seconds"],
        )
        reference["gain_resolved"] = reference["gain"]["low"] > 0
        reference["expanded_gain_resolved"] = reference["expanded_gain"]["low"] > 0
    fixed_prefix = [estimate(np.mean(fixed_gains[:n], axis=0)) for n in range(1, h + 1)]
    alternate = {}
    for policy, history in study["series"].items():
        path = []
        for row, gain in zip(history, fixed_prefix, strict=True):
            item = dict(cumulative_update_seconds=row["cumulative_update_seconds"])
            if "BWT" in row:
                item["BWT"] = row["BWT"]
            if gain["low"] > 0:
                item["acquisition_fraction"] = dict(value=row["attained_gain"]["value"] / gain["value"])
            path.append(item)
        alternate[policy] = path
    study["three_pass_reference_gain"] = fixed_prefix[-1]
    study["three_pass_frontier"] = frontiers(alternate, [m for m in CONFIG["milestones"] if m <= h])
    return same_epoch


def external_results(study, bank, baseline):
    """Pair each external task with the same five prompts at initialization and at the endpoint."""
    h, order = study["horizon"], study["order"]
    by_task = {(r["policy"], r["panel"], r["task"]): r for r in study["external"]}
    summaries = []
    for policy in CONFIG["policies"]:
        file = ROOT / "trajectories" / str(h) / str(order) / policy / f"stage-{h:02d}.json.gz"
        end = read(file)["predictions"]
        for role, panel_name in (("test", "initialization"), ("unseen", "unseen")):
            means = []
            for task, ids in bank["warm"][role].items():
                draws = weights(task, panel_name, ids)
                before, after = (observations(pred, ids, draws) for pred in (baseline, end))
                means.append((before, after))
                row = by_task[policy, panel_name, task]
                raw_start, raw_end = (estimate(side) for side in (before, after))
                row.update(
                    base_low=raw_start["low"],
                    base_high=raw_start["high"],
                    end_low=raw_end["low"],
                    end_high=raw_end["high"],
                    **flatten({"change": estimate(after - before)}),
                )
            before, after = np.mean(means, axis=0)
            summaries.append(
                dict(
                    policy=policy,
                    panel=panel_name,
                    tasks=len(means),
                    rows=sum(map(len, bank["warm"][role].values())),
                    base=estimate(before),
                    end=estimate(after),
                    change=estimate(after - before),
                )
            )
    return summaries


def export(output):
    """Reconcile the raw measurements and publish the run manifest and analysis tables."""
    complete = read(ROOT / "complete.json")
    output.mkdir(parents=True, exist_ok=True)
    data = read(ROOT / "data-manifest.json")
    bank = read(ROOT / "bank.json.gz")
    save(output / "data-manifest.json", data)
    studies = [read(ROOT / "analysis" / f"{h}-{o}.json") for h in complete["horizons"] for o in (1, 2, 3)]
    score_rows, wide, curves, frontier, refs, external, expanded, components = [], [], [], [], [], [], [], []
    milestone_transfer, pair_rows, fixed_frontiers, fixed_checks, external_means = [], [], [], [], []
    started = perf_counter()
    print(f"Reconciling {len(studies)} measured orders from {ROOT}", flush=True)
    for index, study in enumerate(studies, 1):
        ident = dict(horizon=study["horizon"], order=study["order"], split=study["split"])
        tasks = study["tasks"]
        part = study["split"]
        base = read(ROOT / "baseline" / f"{study['horizon']}-{part}.json.gz")["predictions"]
        cells = {(r["policy"], r["stage"], r["task"]): r["value"] for r in study["matrix"]}
        for policy, history in study["series"].items():
            if len(history) != len(tasks):
                raise ValueError("Incomplete trajectory")
            for stage in range(len(tasks) + 1):
                wide.append(
                    dict(**ident, policy=policy, stage=stage, **{t: cells[policy, stage, t] for t in tasks})
                )
            for record in history:
                curves.append(
                    dict(
                        **ident,
                        policy=policy,
                        **flatten({k: v for k, v in record.items() if k != "component_seconds"}),
                    )
                )
                components.extend(
                    dict(**ident, policy=policy, stage=record["stage"], component=name, seconds=sec)
                    for name, sec in record["component_seconds"].items()
                )
        for f in study["frontier"]:
            frontier.append(dict(**ident, **flatten(f)))
        fixed_checks.extend(reference_results(study, bank, base, complete["signature"]))
        refs.extend(dict(**ident, **flatten(r)) for r in study["references"])
        fixed_frontiers.extend(dict(**ident, **flatten(r)) for r in study["three_pass_frontier"])
        study["external_means"] = external_results(study, bank, base)
        external.extend(dict(**ident, **x) for x in study["external"])
        external_means.extend(dict(**ident, **flatten(x)) for x in study["external_means"])
        study["expanded_summary"], study["paired_policies"] = panel_comparisons(study, bank, base)
        score_rows.extend({**ident, **flatten(record)} for record in study["matrix"])
        milestone_transfer.extend(dict(**ident, **flatten(x)) for x in study["expanded_summary"])
        pair_rows.extend(dict(**ident, **flatten(x)) for x in study["paired_policies"])
        expanded.extend(dict(**ident, **x) for x in study["expanded"])
        remaining = (perf_counter() - started) * (len(studies) - index) / index
        print(f"Reconciled {index}/{len(studies)} orders, remaining about {remaining:.0f}s", flush=True)
    for name, rows in (
        ("score-matrices.csv", wide),
        ("task-intervals.csv.gz", score_rows),
        ("transfer-and-cost.csv", curves),
        ("frontiers.csv", frontier),
        ("three-pass-frontiers.csv", fixed_frontiers),
        ("reference-gains.csv", refs),
        ("cost-components.csv.gz", components),
        ("external-panels.csv.gz", external),
        ("external-panel-means.csv", external_means),
        ("milestone-scores.csv.gz", expanded),
        ("milestone-transfer.csv", milestone_transfer),
        ("paired-policies.csv.gz", pair_rows),
    ):
        table(output / name, rows)
    jobs = [read(p) for p in sorted((ROOT / "jobs").glob("*.json"))]
    if not jobs:
        raise ValueError("Physical attempt records are required for the bill")
    table(
        output / "attempts.csv",
        [
            dict(
                command=" ".join(x["args"]),
                device=x["device"],
                start=x["start"],
                seconds=x["seconds"],
                status=x["status"],
                reason=x.get("reason", ""),
            )
            for x in jobs
        ],
    )
    warm = read(ROOT / "warm/done.json")
    if warm["signature"] != complete.get("warmup_source_signature", complete["signature"]):
        raise ValueError("Different warm-up and completion signatures")
    occupied = Counter()
    for job in jobs:
        if job["device"] != "cpu":
            occupied[job["args"][0]] += job["seconds"]
    manifest = dict(
        complete=complete,
        protocol=CONFIG,
        warmup=warm,
        frozen=read(ROOT / "frozen.json"),
        preflight=read(ROOT / "preflight.json"),
        first_task_forecast=read(ROOT / complete.get("first_forecast", "forecast-19.json")),
        confirmation_forecasts={
            h: read(ROOT / f"forecast-confirm-{h}.json")
            for h in complete["horizons"]
            if (ROOT / f"forecast-confirm-{h}.json").exists()
        },
        source_scorer=read(ROOT / "scorer-source.json"),
        publication=dict(
            versions={name: version(name) for name in ("numpy", "matplotlib", "reportlab")},
            code_sha256={
                name: file_hash(Path(__file__).with_name(name))
                for name in ("analysis.py", "publication.py", "verify.py", "figures.py", "report.py")
            },
        ),
        three_pass_references=dict(
            matched_epoch_three_runs=fixed_checks,
            per_order_mean_gain={
                f"{s['horizon']}-{s['order']}": s["three_pass_reference_gain"] for s in studies
            },
        ),
        data_manifest_sha256=file_hash(output / "data-manifest.json"),
        per_order_tasks={f"{s['horizon']}-{s['order']}": s["tasks"] for s in studies},
        cost_unit="synchronized single-L40S occupied seconds",
        occupied_gpu_seconds_by_phase=dict(occupied),
        study_gpu_hours=sum(occupied.values()) / 3600,
        cpu_job_seconds=sum(j["seconds"] for j in jobs if j["device"] == "cpu"),
        attempts=len(jobs),
        failed_attempts=sum(j["status"] != 0 for j in jobs),
        state_signature=complete["signature"],
    )
    if (ROOT / "forecast-38.json").exists():
        manifest["extension_forecast"] = read(ROOT / "forecast-38.json")
    if (ROOT / "release-provenance.json").exists():
        manifest["release"] = read(ROOT / "release-provenance.json")
    if (ROOT / "three-pass-verification.json").exists():
        manifest["three_pass_references"]["supplemental_run"] = read(ROOT / "three-pass-verification.json")
    save(output / "run-manifest.json", manifest)
    checks = verify(studies)
    save(output / "verification.json", checks)
    return manifest, studies


def publish_answers(output, studies):
    """Stream prompt-level observations, so uncertainty intervals can be recomputed."""
    bank = read(ROOT / "bank.json.gz")
    assignments = dict(
        orders=bank["orders"],
        tasks=bank["tasks"],
        initial=bank["warm"],
        examples={
            i: {"source_ids": r["source_ids"], "references": r["refs"]} for i, r in bank["examples"].items()
        },
    )
    save(output / "row-assignments.json.gz", assignments)
    seen_baselines = set()
    with text_output(output / "answers.jsonl.gz", compresslevel=5) as archive:

        def append(h, order, role, stage, records):
            for uid, (answer, n, score) in records.items():
                line = [h, order, role, stage, uid, answer, n, score]
                archive.write(json.dumps(line, ensure_ascii=False, separators=(",", ":")) + "\n")

        for study in studies:
            h, order, part = study["horizon"], study["order"], study["split"]
            if (h, part) not in seen_baselines:
                append(h, part, "warm-up", 0, read(ROOT / "baseline" / f"{h}-{part}.json.gz")["predictions"])
                seen_baselines.add((h, part))
            for j, task in enumerate(study["tasks"], 1):
                ref = read(ROOT / "references" / str(h) / str(order) / (task + ".json.gz"))
                append(h, order, "isolated", j, ref["predictions"])
                common = read(ROOT / "references-three-pass" / str(h) / str(order) / (task + ".json.gz"))
                append(h, order, "isolated-three-pass", j, common["predictions"])
            for policy in CONFIG["policies"]:
                folder = ROOT / "trajectories" / str(h) / str(order) / policy
                for stage in range(1, h + 1):
                    append(
                        h, order, policy, stage, read(folder / f"stage-{stage:02d}.json.gz")["predictions"]
                    )

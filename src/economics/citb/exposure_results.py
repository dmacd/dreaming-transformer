"""Publish the larger-exposure study and pair its scores with the original held-out answers."""

from pathlib import Path
import shutil

import numpy as np

from .analysis import estimate, observations, weights
from .extension_results import dialogue_by_age, mixture_endpoints, summarize
from .exposure import registered
from .figures import curves, frontier_plot
from .files import CONFIG, ROOT, file_hash, read, save
from .publication import export, flatten, publish_answers, table


def compare_caps(previous, bank, studies):
    """Compare identical prompts at both training caps, keeping each released order separate."""
    paired, detail = [], []
    for study in studies:
        order, split, tasks = study["order"], study["split"], study["tasks"]
        panels = {t: bank["tasks"][t][split] + bank["tasks"][t][split + "_extra"] for t in tasks}
        draws = {t: weights(t, split, panel) for t, panel in panels.items()}
        baseline_path = Path("baseline") / f"38-{split}.json.gz"
        base = read(ROOT / baseline_path)["predictions"]
        if base != read(previous / baseline_path)["predictions"]:
            raise ValueError("The warm-up predictions differ across caps")
        warm = np.stack([observations(base, panels[t], draws[t]) for t in tasks])
        for policy in CONFIG["policies"]:
            scores_by_cap = {}
            for cap, source in ((100, previous), (500, ROOT)):
                folder = source / f"trajectories/38/{order}" / policy
                before, after, final = [], [], []
                pred = base
                for j, task in enumerate(tasks, 1):
                    panel, w = panels[task], draws[task]
                    before.append(observations(pred, panel, w))
                    pred = read(folder / f"stage-{j:02d}.json.gz")["predictions"]
                    after.append(observations(pred, panel, w))
                final = np.stack([observations(pred, panels[t], draws[t]) for t in tasks])
                before, after = np.stack(before), np.stack(after)
                scores_by_cap[cap] = dict(
                    final=final,
                    before=before,
                    after=after,
                    lesson_gain=after - before,
                    before_minus_warm=before - warm,
                    backward=final[:-1] - after[:-1],
                )
            for metric, values in scores_by_cap[500].items():
                new = values.mean(axis=0)
                old = scores_by_cap[100][metric].mean(axis=0)
                paired.append(
                    dict(
                        order=order,
                        split=split,
                        policy=policy,
                        metric=metric,
                        tasks=len(values),
                        **flatten(
                            dict(cap100=estimate(old), cap500=estimate(new), change=estimate(new - old))
                        ),
                    )
                )
            for j, t in enumerate(tasks):
                rec = dict(
                    order=order, split=split, policy=policy, task=t, lesson=j + 1, prompts=len(panels[t])
                )
                for cap in (100, 500):
                    values = scores_by_cap[cap]
                    for metric in ("before", "after", "final"):
                        rec[f"{metric}_{cap}"] = float(values[metric][j, 0])
                    rec[f"final_minus_lesson_{cap}"] = float(values["final"][j, 0] - values["after"][j, 0])
                rec.update(
                    flatten(
                        dict(
                            final_change=estimate(
                                scores_by_cap[500]["final"][j] - scores_by_cap[100]["final"][j]
                            )
                        )
                    )
                )
                detail.append(rec)
            endpoint = next(
                r for r in study["expanded_summary"] if r["stage"] == 38 and r["policy"] == policy
            )
            result = scores_by_cap[500]
            if not np.isclose(endpoint["AR"]["value"], result["final"][:, 0].mean(), atol=1e-8, rtol=0):
                raise ValueError("Paired cap comparison disagrees with expanded endpoint")
            if not np.isclose(endpoint["BWT"]["value"], result["backward"][:, 0].mean(), atol=1e-8, rtol=0):
                raise ValueError("Paired cap comparison disagrees with expanded backward transfer")
    return paired, detail


def family_comparisons(source, bank, cap):
    """Give the two held-out orders equal weight and resample their shared test prompts jointly."""
    tasks = sorted(bank["tasks"])
    panels = {t: bank["tasks"][t]["test"] + bank["tasks"][t]["test_extra"] for t in tasks}
    draws = {t: weights(t, "test", p) for t, p in panels.items()}
    pooled = {}
    for policy in CONFIG["policies"]:
        by_order = []
        for order in (2, 3):
            pred = read(source / f"trajectories/38/{order}" / policy / "stage-38.json.gz")["predictions"]
            by_order.append(np.mean([observations(pred, panels[t], draws[t]) for t in tasks], axis=0))
        pooled[policy] = np.mean(by_order, axis=0)

    def best(family):
        return max((p for p in CONFIG["policies"] if p.startswith(family)), key=lambda p: pooled[p][0])

    dream, replay = best("dream-"), best("replay-")
    return [
        dict(
            cap=cap,
            method=a,
            comparison=b,
            prompts=sum(map(len, panels.values())),
            paired_orders=2,
            **flatten(
                dict(
                    method_score=estimate(pooled[a]),
                    comparison_score=estimate(pooled[b]),
                    difference=estimate(pooled[a] - pooled[b]),
                )
            ),
        )
        for a, b in [
            (dream, "sequential"),
            (replay, dream),
            ("dream-full", "dream-quarter"),
            ("replay-full", "replay-quarter"),
        ]
    ]


def publish(output, previous):
    """Reconcile all lessons and export scores, raw answers, resource use and paired sample-cap comparisons."""
    from .competence_plots import publish as publish_plots
    from .extension_paper import plot_dialogue
    from .exposure_paper import draw

    spec = registered()
    manifest, studies = export(output)
    previous_manifest = read(previous / "data-manifest.json")
    if spec["parent_bank_hash"] != previous_manifest["bank_hash"]:
        raise ValueError("Paired comparison requires the original sample bank")
    bank = read(ROOT / "bank.json.gz")
    dialogue, resets = dialogue_by_age(studies, bank, spec["optimizer"])
    table(output / "dialogue-by-age.csv", dialogue)
    groups = mixture_endpoints(studies, bank)
    table(output / "task-group-endpoints.csv", groups)
    summary = summarize(studies)
    for order, result in summary.items():
        result["task_groups"] = [r for r in groups if r["order"] == int(order)]
    save(output / "38-task-summary.json", summary)
    print("Pairing both training caps on every expanded prompt.", flush=True)
    paired, detail = compare_caps(previous, bank, studies)
    table(output / "paired-training-caps.csv", paired)
    family_pairs = family_comparisons(previous, bank, 100) + family_comparisons(ROOT, bank, 500)
    table(output / "confirmation-dose-comparisons.csv", family_pairs)
    table(output / "paired-training-caps-by-task.csv.gz", detail)
    data_manifest = read(ROOT / "data-manifest.json")
    exposure = data_manifest["exposure"]
    checks = read(output / "verification.json")
    checks.update(
        shared_original_queries=exposure["original_queries"],
        parent_bank_hash=exposure["parent_reconstruction_hash"],
        shared_warm_baselines_equal=["dev", "test"],
        long_final_resets=resets,
        long_optimizer=spec["optimizer"],
    )
    save(output / "verification.json", checks)
    for name in ("protocol.json", "exposure-registration.json", "forecast-38.json"):
        shutil.copy2(ROOT / name, output / name)
    manifest.update(
        exposure=spec,
        shared_warm_weights_sha256=spec["shared_warm_weights_sha256"],
        optimizer_selection=read(ROOT / "parent/optimizer-selection.json"),
        phase_worker_gpu_hours={"38-task study": manifest["study_gpu_hours"]},
        shared_warm_hours=sum(r["wall_seconds"] for r in manifest["warmup"]["history"]) / 3600,
        shared_warm_retrained=False,
    )
    # The six settings were already frozen when all three larger-exposure orders started.
    # The old analysis also projects two orders from order 1, which is retrospective here.
    manifest["retrospective_confirmation_projection"] = manifest.pop("confirmation_forecasts")
    manifest["confirmation_forecasts"] = {}
    if (ROOT / "reference-forecast.json").exists():
        manifest["prospective_reference_forecast"] = read(ROOT / "reference-forecast.json")
    manifest["publication"]["exposure_code_sha256"] = {
        p: file_hash(Path(__file__).with_name(p))
        for p in (
            "exposure_paper.py",
            "exposure_results.py",
            "exposure_campaign.py",
            "exposure.py",
            "extension_results.py",
            "competence_plots.py",
        )
    }
    save(output / "run-manifest.json", manifest)
    curves(output, studies, 38)
    frontier_plot(output, studies, 38)
    plot_dialogue(output, dialogue)
    print("Writing the complete answer records.", flush=True)
    publish_answers(output, studies)
    draw(output, manifest, studies, summary, paired, detail, data_manifest)
    publish_plots(output, output / "task-competence")
    sums = "".join(
        f"{file_hash(p)}  {p.relative_to(output)}\n"
        for p in sorted(output.rglob("*"))
        if p.is_file() and p.name != "SHA256SUMS"
    )
    (output / "SHA256SUMS").write_text(sums)

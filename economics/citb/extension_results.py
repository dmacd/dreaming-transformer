"""Long-stream dialogue retention, optimizer checks and the follow-up's public measurements."""

import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .analysis import estimate, observations, weights
from .continuation import candidate_folder, registration, selected_setting
from .figures import curves, frontier_plot
from .files import CONFIG, ROOT, file_hash, read, save
from .momentum_analysis import verify_reset
from .publication import export, flatten, publish_answers, table, text_output


def dialogue_by_age(studies, bank, optimizer=None):
    """Equal-weight eligible dialogue tasks at each lag, pairing their after-lesson and later prompts."""
    dialogue = set(bank["orders"]["19"]["1"])
    rows, reset_count = [], 0
    selected = selected_setting() if optimizer is None else optimizer
    for study in studies:
        order, tasks, part = study["order"], study["tasks"], study["split"]
        panels = {t: bank["tasks"][t][part] for t in tasks if t in dialogue}
        draws = {t: weights(t, part, p) for t, p in panels.items()}
        ordinary = {}
        for policy in CONFIG["policies"]:
            folder = ROOT / "trajectories" / "38" / str(order) / policy
            enabled = policy.startswith("dream") and selected == "reset"
            if read(folder / "start.json").get("reset_final_momentum") != enabled:
                raise ValueError("Long trajectory started with the wrong optimizer setting")
            by_age, diagonal = defaultdict(list), {}
            clock = [0]
            for stage in range(1, 39):
                rec = read(folder / f"stage-{stage:02d}.json.gz")
                reset_count += verify_reset(rec, enabled)
                clock.append(clock[-1] + rec["trace"]["incoming_tokens"])
                for lesson, task in enumerate(tasks[:stage], 1):
                    if task not in panels:
                        continue
                    current = observations(rec["predictions"], panels[task], draws[task])
                    age = stage - lesson
                    if age == 0:
                        diagonal[task] = current
                    by_age[age].append(
                        (task, clock[stage] - clock[lesson], current, current - diagonal[task])
                    )
            for age, items in sorted(by_age.items()):
                names, tokens, scores, changes = zip(*items, strict=True)
                score, change = np.mean(scores, axis=0), np.mean(changes, axis=0)
                if policy == "sequential":
                    ordinary[age] = (score, change)
                rows.append(
                    dict(
                        order=order,
                        split=part,
                        policy=policy,
                        age_tasks=age,
                        task_count=len(names),
                        tasks=" ".join(names),
                        mean_intervening_tokens=float(np.mean(tokens)),
                        **flatten(
                            dict(
                                score=estimate(score),
                                since_lesson=estimate(change),
                                score_vs_sequential=estimate(score - ordinary[age][0]),
                                retention_vs_sequential=estimate(change - ordinary[age][1]),
                            )
                        ),
                    )
                )
    return rows, reset_count


def mixture_endpoints(studies, bank):
    """Report the final score separately for previously studied dialogue instructions and the added tasks."""
    dialogue = set(bank["orders"]["19"]["1"])
    rows = []
    for study in studies:
        order, split, tasks = study["order"], study["split"], study["tasks"]
        panels = {t: bank["tasks"][t][split] + bank["tasks"][t][split + "_extra"] for t in tasks}
        draws = {t: weights(t, split, p) for t, p in panels.items()}
        sequential = {}
        for policy in CONFIG["policies"]:
            folder = ROOT / "trajectories" / "38" / str(order) / policy
            answers = read(folder / "stage-38.json.gz")["predictions"]
            for group, subset in (
                ("original dialogue", [t for t in tasks if t in dialogue]),
                ("added tasks", [t for t in tasks if t not in dialogue]),
            ):
                scores = np.mean([observations(answers, panels[t], draws[t]) for t in subset], axis=0)
                if policy == "sequential":
                    sequential[group] = scores
                rows.append(
                    dict(
                        order=order,
                        split=split,
                        policy=policy,
                        group=group,
                        tasks=len(subset),
                        prompts=sum(len(panels[t]) for t in subset),
                        **flatten(
                            dict(
                                score=estimate(scores), versus_sequential=estimate(scores - sequential[group])
                            )
                        ),
                    )
                )
    return rows


def control_answers(output):
    with text_output(output / "control-answers.jsonl.gz", compresslevel=5) as archive:
        for order in (1, 2, 3):
            for dose in registration()["decision_doses"]:
                for stage in range(1, 20):
                    rec = read(candidate_folder(order, dose) / f"stage-{stage:02d}.json.gz")
                    for uid, (answer, n, score) in rec["predictions"].items():
                        archive.write(
                            json.dumps(
                                [19, order, dose, stage, uid, answer, n, score],
                                ensure_ascii=False,
                                separators=(",", ":"),
                            )
                            + "\n"
                        )


def summarize(studies):
    result = {}
    for study in studies:
        order = study["order"]
        end = {p: r[-1] for p, r in study["series"].items()}
        expanded = {r["policy"]: r for r in study["expanded_summary"] if r["stage"] == 38}
        metrics = {}
        for p in CONFIG["policies"]:
            metrics[p] = {
                k: end[p][k]
                for k in (
                    "AR",
                    "FWT",
                    "BWT",
                    "lesson_gain",
                    "attained_gain",
                    "forward_gain",
                    "cumulative_update_seconds",
                    "cumulative_audit_seconds",
                    "cumulative_incoming_tokens",
                    "cumulative_dream_practice_tokens",
                    "cumulative_real_practice_tokens",
                    "archive_bytes",
                )
            }
            metrics[p]["expanded"] = expanded[p]
            metrics[p]["peak_learning_bytes"] = max(x["peak_gpu_bytes"] for x in study["series"][p])
        frontier = {}
        for k in CONFIG["milestones"]:
            cells = [x for x in study["frontier"] if x["stage"] == k]
            frontier[k] = {
                s: sum(x["status"] == s for x in cells) for s in ("measured", "unreached", "unresolved")
            }
        result[str(order)] = dict(
            split=study["split"],
            endpoints=metrics,
            frontier_counts=frontier,
            reference_gain=end["sequential"]["reference_gain"],
        )
    return result


def publish(output):
    from .extension_paper import draw_report, plot_control, plot_dialogue

    if read(ROOT / "complete.json")["horizons"] != [38]:
        raise ValueError("The follow-up requires three complete 38-task orders")
    manifest, studies = export(output)
    bank = read(ROOT / "bank.json.gz")
    choice = read(ROOT / "optimizer-selection.json")
    control_dir = ROOT / "momentum-analysis"
    for name, expected in choice["table_sha256"].items():
        if file_hash(control_dir / name) != expected:
            raise ValueError("A control table changed after optimizer selection")
        shutil.copy2(control_dir / name, output / name)
    for name in ("continuation-registration.json", "optimizer-selection.json", "selection-source.json"):
        shutil.copy2(ROOT / name, output / name)
    dialogue, resets = dialogue_by_age(studies, bank)
    table(output / "dialogue-by-age.csv", dialogue)
    summary = summarize(studies)
    groups = mixture_endpoints(studies, bank)
    table(output / "task-group-endpoints.csv", groups)
    for order in summary:
        summary[order]["task_groups"] = [r for r in groups if r["order"] == int(order)]
    save(output / "38-task-summary.json", summary)
    checks = read(output / "verification.json")
    checks.update(
        long_optimizer=selected_setting(),
        long_final_resets=resets,
        paired_control_stages=choice["verified_paired_stages"],
        control_restart_checks={
            p: read(ROOT / "momentum-restarts" / (p + ".json")) for p in registration()["decision_doses"]
        },
    )
    phases = Counter()
    workers = []
    for job in (ROOT / "jobs").glob("*.json"):
        rec = read(job)
        if rec["device"] != "cpu":
            workers.append(rec)
            phase = (
                "19-task control"
                if rec["args"][0] in ("momentum-control", "momentum-restart")
                else "38-task study"
            )
            phases[phase] += rec["seconds"] / 3600
    controls = [r for r in workers if r["args"][0] == "momentum-control"]
    long = [r for r in workers if r["args"][0] == "trajectory" and r["args"][1] == "38"]
    imported = read(ROOT / "pilot-import.json")
    first_control = min(r["start"] for r in controls)
    last_control = max(r["end"] for r in controls)
    first_long = min(r["start"] for r in long)
    if not imported["time"] <= first_control <= last_control <= choice["selected_epoch"] <= first_long:
        raise ValueError("Observed job times do not follow the registered selection sequence")
    checks["sequence_epoch"] = dict(
        registered_before=imported["time"],
        first_control=first_control,
        last_control=last_control,
        optimizer_selected=choice["selected_epoch"],
        first_38_task_trajectory=first_long,
    )
    checked_files = 0
    for name, sha in imported["sha256"].items():
        # A local reporting mirror can omit the 498 MB selected warm weights.
        if name.endswith(".pt") and not (ROOT / name).exists():
            continue
        if not (ROOT / name).is_file() or file_hash(ROOT / name) != sha:
            raise ValueError(f"Imported measurement changed: {name}")
        checked_files += 1
    checks["matching_imported_files"] = checked_files
    save(output / "verification.json", checks)
    manifest.update(
        followup=registration(),
        optimizer_selection=choice,
        original_pilot=read(ROOT / "pilot-complete.json"),
        original_pilot_file_inventory_sha256=file_hash(ROOT / "pilot-import.json"),
        shared_warm_weights_sha256=read(ROOT / "pilot-release.json")["warm_checkpoint_sha256"],
        selection_and_long_source=read(ROOT / "selection-source.json"),
        phase_worker_gpu_hours=dict(phases),
        control_forecast=read(ROOT / "control-forecast.json"),
    )
    manifest["publication"]["followup_code_sha256"] = {
        p: file_hash(Path(__file__).with_name(p))
        for p in ("extension_results.py", "extension_paper.py", "momentum_analysis.py")
    }
    save(output / "run-manifest.json", manifest)
    curves(output, studies, 38)
    frontier_plot(output, studies, 38)
    with (output / "control-transfer.csv").open() as f:
        plot_control(output, list(csv.DictReader(f)))
    plot_dialogue(output, dialogue)
    print("Writing long-stream and reset-control answers", flush=True)
    publish_answers(output, studies)
    control_answers(output)
    draw_report(output, manifest, studies, summary, dialogue)
    sums = "".join(
        f"{file_hash(p)}  {p.name}\n"
        for p in sorted(output.iterdir())
        if p.is_file() and p.name != "SHA256SUMS"
    )
    (output / "SHA256SUMS").write_text(sums)
    print("Published", output.resolve(), flush=True)

"""Measure acquisition, forward transfer, retention and the prespecified pilot gate."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np


def read_rows(path):
    with gzip.open(path, "rt") as source:
        return list(map(json.loads, source))


def interval(values, draws):
    values = np.asarray(values, dtype=float)
    limits = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
    return {"mean": float(values.mean()), "low": float(limits[0]), "high": float(limits[1])}


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def category_means(items, sources):
    """Keep the lesson date as the unit of comparison, including when dropping Rust."""
    groups = defaultdict(list)
    for source, values in items:
        groups[source].append(values)
    if set(groups) != set(sources) or any(len(rows) != 5 for rows in groups.values()):
        raise ValueError("Expected five questions per category, date and exposure split")
    groups["all_except_code"] = [v for name, rows in groups.items() if name != "code" for v in rows]
    return {name: (len(rows), np.mean(rows, axis=0)) for name, rows in groups.items()}


def analyze(root, period, single_arm=None):
    group = period
    if group in ("standard-dated", "matched-dated"):
        period = "dated"
    stream = root / "inputs" / period
    manifest = json.loads((stream / "stream.json").read_text())
    arms = (
        ["finetune_nodream"]
        if period == "pilot"
        else [
            "finetune_free", "finetune_nodream", "day_whole_morning_evening_once",
            "day_whole_ema_rolling", "replay_stored",
        ]
    )
    if group == "standard-dated":
        arms = ["standard_replay"]
    elif group == "matched-dated":
        arms = ["compute_replay"]
    elif group == "dated" and (manifest.get("source_balance") or manifest.get("model") == "allenai/OLMo-2-1124-7B"):
        arms.remove("replay_stored")
    folder = root / "results" / group
    if single_arm is not None:
        if period != "dated" or single_arm not in arms:
            raise ValueError("Individual method reports require a registered 180-day condition")
        arms = [single_arm]
        folder = root / "results/by-method" / period / single_arm
    folder.mkdir(exist_ok=True, parents=True)
    calendar = manifest["dates"]
    bank = {r["id"]: r for r in read_rows(stream / "probes.jsonl.gz")}
    stream_sha = sha256((stream / "stream.json").read_bytes()).hexdigest()
    bank_sha = sha256((stream / "probes.jsonl.gz").read_bytes()).hexdigest()
    current_ids = {}
    starts = {s: 0 for s in manifest["sources"]}
    for day, date in enumerate(calendar, 1):
        current_ids[day] = set()
        for source in manifest["sources"]:
            count = manifest["volume"][date][source]["train"]
            current_ids[day].update((source, i) for i in range(starts[source], starts[source] + count))
            starts[source] += count
    day_of = {d: i for i, d in enumerate(calendar, 1)}
    results = []
    loss_rows = []
    source_rows = []
    trajectories = folder / "by-exposure-day.csv"
    tmp = trajectories.with_suffix(".tmp")
    rates = {}
    seed_daily = {}
    common_base = None
    categories = [*manifest["sources"], "all_except_code"] if manifest.get("source_balance") else []
    paths = {name: folder / f"category-{name}-by-exposure-day.csv" for name in categories}
    with ExitStack() as stack:
        csv_file = stack.enter_context(tmp.open("w"))
        writer = csv.writer(csv_file)
        by_category = {name: csv.writer(stack.enter_context(path.with_suffix(".tmp").open("w")))
                       for name, path in paths.items()}
        for table in (writer, *by_category.values()):
            table.writerow((
                "arm",
                "seed",
                "lesson",
                "date",
                "phase",
                "age",
                "split",
                "n",
                "logp",
                "accuracy",
                "delta_base_logp",
                "delta_pre_logp",
                "delta_post_logp",
                "delta_base_acc",
                "delta_pre_acc",
                "delta_post_acc",
            ))
        for arm in arms:
            for seed in (0, 1):
                run = root / "runs" / group / f"seed-{seed}" / arm
                if not (run / "complete.json").is_file():
                    raise ValueError(f"Incomplete run: {run}")
                fit_data = json.loads((run / "manifest.json").read_text())["data"]
                if fit_data["stream_sha256"] != stream_sha or fit_data["facts_sha256"] != bank_sha:
                    raise ValueError(f"Run used different source text or probes: {run}")
                records = json.loads((run / "records.json").read_text())
                for record in records:
                    for name, score in record["eval"].items():
                        loss_rows.append((arm, seed, record["night"], record["domain"], name, score["ce"]))
                    for phase, groups in record.get("date_holdout", {}).items():
                        for name, score in groups.items():
                            loss_rows.append(
                                (
                                    arm,
                                    seed,
                                    record["night"],
                                    record["domain"],
                                    f"date/{phase}/{name}",
                                    score["ce"],
                                )
                            )
                facts = run / "facts"
                base = {r["id"]: r for r in read_rows(facts / "base-0000.jsonl.gz")}
                if base.keys() != bank.keys():
                    raise ValueError("Frozen base and probe bank disagree")
                if common_base is not None and base != common_base:
                    raise ValueError("Runs disagree about the frozen base")
                common_base = base
                pre, post = {}, {}
                curves = defaultdict(list)
                gains = defaultdict(dict)
                for n, date in enumerate(calendar, 1):
                    trace = json.loads((run / "batches" / f"night-{n:04d}.json").read_text())[
                        "current_windows"
                    ]
                    if len(trace) != len(current_ids[n]) or set(map(tuple, trace)) != current_ids[n]:
                        raise ValueError(f"Fit did not receive the registered windows on {date}: {run}")
                    prior = read_rows(facts / f"pre-{n:04d}.jsonl.gz")
                    after = read_rows(facts / f"night-{n:04d}.jsonl.gz")
                    expected = {k for k, q in bank.items() if day_of[q["date"]] <= n}
                    today = {k for k in expected if bank[k]["date"] == date}
                    if (
                        {r["id"] for r in prior} != today
                        or {r["id"] for r in after} != expected
                        or len(after) != len(expected)
                    ):
                        raise ValueError(f"Question coverage failed on {arm}/s{seed}/day{n}")
                    pre.update((r["id"], r) for r in prior)
                    post.update((r["id"], r) for r in after if r["id"] in today)
                    by = defaultdict(list)
                    for phase, rows in (("pre", prior), ("night", after)):
                        for r in rows:
                            key = r["id"]
                            lesson = day_of[bank[key]["date"]]
                            vals = [r["gold_logp"], r["correct"]]
                            for metric in ("gold_logp", "correct"):
                                vals.extend(r[metric] - ref[key][metric] for ref in (base, pre, post))
                            by[phase, lesson, bank[key]["split"]].append((bank[key]["source"], vals))
                    for (phase, lesson, split), items in sorted(by.items()):
                        vals = np.mean([v for _, v in items], axis=0)
                        age = n - lesson
                        if categories and (age in (0, 1, 7, 30, 90) or n == len(calendar)):
                            subsets = category_means(items, manifest["sources"])
                            for name, (count, mean) in subsets.items():
                                by_category[name].writerow(
                                    (arm, seed, lesson, calendar[lesson - 1], phase, age, split, count, *mean)
                                )
                        writer.writerow(
                            (arm, seed, lesson, calendar[lesson - 1], phase, age, split, 20, *vals)
                        )
                        if phase == "pre":
                            curves["pre", split].append(vals)
                        else:
                            curves[str(age), split].append(vals)
                            if n == len(calendar):
                                curves["endpoint", split].append(vals)
                            if age == 0:
                                gains[lesson][split] = vals
                endpoint = {r["id"]: r for r in after}
                for source in manifest["sources"]:
                    for split in ("train", "holdout"):
                        ids = [i for i, q in bank.items() if (q["source"], q["split"]) == (source, split)]
                        if not ids:
                            continue
                        result = {
                            "arm": arm,
                            "seed": seed,
                            "source": source,
                            "split": split,
                            "questions": len(ids),
                            "dates": len({bank[i]["date"] for i in ids}),
                        }
                        for metric in ("gold_logp", "correct"):
                            for name, reference in (
                                ("base", base),
                                ("pre", pre),
                                ("post", post),
                                ("endpoint", endpoint),
                            ):
                                result[f"{name}_{metric}"] = float(
                                    np.mean([reference[i][metric] for i in ids])
                                )
                            result[f"acquisition_{metric}"] = (
                                result[f"post_{metric}"] - result[f"pre_{metric}"]
                            )
                        source_rows.append(result)
                seed_daily[arm, seed] = gains
                attempts = [json.loads(line) for line in (run / "attempts.jsonl").read_text().splitlines()]
                rates[arm, seed] = {
                    "gpu_hours": sum(r["seconds"] * r.get("gpu_count", 1) for r in attempts) / 3600,
                    "nightly_scoring_seconds": sum(r["fact_night"]["seconds"] for r in records[1:]),
                    "pre_scoring_seconds": sum(r["fact_pre"]["seconds"] for r in records[1:]),
                    "base_scoring_seconds": records[0]["fact_base"]["seconds"],
                }
                for phase in ("pre", "0", "1", "7", "30", "90", "endpoint"):
                    for split in ("train", "holdout"):
                        values = curves[phase, split]
                        if values:
                            results.append(
                                {
                                    "arm": arm,
                                    "seed": seed,
                                    "phase": phase,
                                    "split": split,
                                    "days": len(values),
                                    "questions": 20 * len(values),
                                    "metrics": dict(
                                        zip(
                                            (
                                                "gold_logp",
                                                "accuracy",
                                                "from_base_logp",
                                                "from_pre_logp",
                                                "from_post_logp",
                                                "from_base_acc",
                                                "from_pre_acc",
                                                "from_post_acc",
                                            ),
                                            np.mean(values, axis=0).tolist(),
                                            strict=True,
                                        )
                                    ),
                                }
                            )
    tmp.replace(trajectories)
    for path in paths.values():
        path.with_suffix(".tmp").replace(path)
    with (folder / "source-month-losses.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(("arm", "seed", "night", "training_date", "heldout_bank", "nats_per_token"))
        writer.writerows(loss_rows)
    with (folder / "source-question-outcomes.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=source_rows[0].keys())
        writer.writeheader()
        writer.writerows(source_rows)
    write_json(
        folder / "summary.json",
        {
            "period": period,
            "verified_stream_sha256": stream_sha,
            "verified_probe_sha256": bank_sha,
            "current_window_membership_checks": len(arms) * 2 * len(calendar),
            "curves": results,
            "measured_cost": {f"{arm}/s{seed}": data for (arm, seed), data in rates.items()},
        },
    )
    if period != "pilot":
        return
    if paths:
        from paired_facts import paired_effects
        for name, path in paths.items():
            paired_effects(path, folder / f"category-{name}-effects.csv")
    arm = arms[0]
    draws = np.random.default_rng(3452026).integers(len(calendar), size=(20000, len(calendar)))
    estimates = {}
    for metric, column in (("logp", 3), ("accuracy", 6)):
        train = np.array(
            [[seed_daily[arm, s][d]["train"][column] for d in range(1, len(calendar) + 1)] for s in (0, 1)]
        )
        held = np.array(
            [[seed_daily[arm, s][d]["holdout"][column] for d in range(1, len(calendar) + 1)] for s in (0, 1)]
        )
        estimates[metric] = {
            name: {"seed_means": arr.mean(1).tolist(), **interval(arr.mean(0), draws)}
            for name, arr in (("train", train), ("holdout", held), ("difference", train - held))
        }
    passed = all(estimates["logp"][k]["low"] > 0 for k in ("train", "difference"))
    gate = {
        "passed": passed, "days": len(calendar), "seeds": [0, 1], "scores": estimates,
        "bootstrap_replicates": 20000,
        "unit": "UTC lesson date; same resampled days for both exposure groups, seeds averaged within each day",
        "primary": "change in gold log probability across four full answer continuations",
        "rule": "Both trained acquisition and trained minus held-out acquisition have lower 95% bounds above zero.",
    }
    if manifest.get("model") == "allenai/OLMo-2-1124-7B":
        write_json(folder / "gate.json", gate)
        print(json.dumps(gate, indent=2))
        return
    timing = json.loads((root / "runs/pilot/seed-0" / arm / "scorer-timing.json").read_text())
    early, late = (median(r["seconds"]) for r in timing)
    # Interpolate total seconds per nightly bank; pricing by endpoints keeps fixed call overhead.
    online_fits = 12 if manifest.get("source_balance") else 10
    sec = sum(early + (late - early) * (n - 1) / 179 for n in range(1, 181)) * online_fits
    # One shared base would suffice scientifically. The worker also repeats it as a consistency check.
    estimate = {
        "device": "single L40S",
        "pilot_probe_sha256": bank_sha,
        "time_scorer": timing,
        "routine_training_gpu_hours_budget": 44 * online_fits / 10,
        "nightly_questions": 651600 * online_fits,
        "nightly_scorer_gpu_hours": sec / 3600,
        "pre_exposure_questions": 7200 * online_fits,
        "pre_exposure_scorer_gpu_hours": early * 180 * online_fits / 3600,
        "base_questions_per_run": 7200,
        "repeated_base_scorer_gpu_hours": late * online_fits / 3600,
        "early_questions_per_second": 40 / early,
        "late_questions_per_second": 7200 / late,
        "method": "Linear interpolation between median times for 40 and 7200 questions. Scorer microbenchmarks exclude score-file I/O.",
    }
    attempts = stream / "questions-attempts.jsonl"
    if attempts.exists():
        generated = sum(r["elapsed"] for r in map(json.loads, attempts.read_text().splitlines()))
        estimate["pilot_generator_gpu_hours"] = generated / 3600
        estimate["official_generator_projected_gpu_hours"] = generated * 180 / 14 / 3600
    if manifest.get("source_balance"):
        generated = sum(json.loads(line)["gpu_hours"] for path in stream.parent.glob("pilot-part-*/attempts.jsonl")
                        for line in path.read_text().splitlines())
        estimate.update(pilot_generator_gpu_hours=generated, official_generator_projected_gpu_hours=generated * 180 / 14,
                        scope="Twelve online fits. Two pooled IID fits are additional, capped at the new same-seed dreaming times. Training estimate scales the initial 10-fit forecast, writer estimate extrapolates single-day shards.")
    observed = {}
    caps = root / "results/capabilities/core"
    for task in ("hellaswag", "pubmedqa", "humaneval"):
        receipts = sorted(caps.glob(f"*/*/night-*/{task}.json"))
        measured = {str(p.relative_to(caps)): json.loads(p.read_text())["seconds"] for p in receipts}
        seconds = list(measured.values())
        if seconds:
            observed[task] = {
                "completed_measurements": len(seconds),
                "median_seconds": median(seconds),
                "measurement_seconds": measured,
            }
    estimate["reduced_suite_timing"] = observed
    if len(observed) == 3:
        estimate["official_reduced_suite_projected_gpu_hours"] = (
            sum(r["median_seconds"] for r in observed.values()) * (6 * online_fits) / 3600
        )
    estimate["training_and_fact_scoring_gpu_hours"] = sum(
        estimate[k]
        for k in (
            "routine_training_gpu_hours_budget",
            "nightly_scorer_gpu_hours",
            "pre_exposure_scorer_gpu_hours",
            "repeated_base_scorer_gpu_hours",
        )
    )
    if (
        "official_reduced_suite_projected_gpu_hours" in estimate
        and "official_generator_projected_gpu_hours" in estimate
    ):
        estimate["projected_total_gpu_hours"] = sum(
            estimate[name]
            for name in (
                "training_and_fact_scoring_gpu_hours",
                "official_generator_projected_gpu_hours",
                "official_reduced_suite_projected_gpu_hours",
            )
        )
    price = folder / "projected-cost.json"
    if price.exists():
        previous = json.loads(price.read_text())
        if previous["pilot_probe_sha256"] != bank_sha or previous["time_scorer"] != timing:
            raise ValueError("A different pilot supplied the published cost projection")
    else:
        write_json(price, estimate)
    write_json(folder / "gate.json", gate)
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("period", choices=("pilot", "dated", "standard-dated", "matched-dated"))
    p.add_argument("--arm", help="Analyze one completed official seed pair under results/by-method")
    args = p.parse_args()
    analyze(args.root, args.period, args.arm)

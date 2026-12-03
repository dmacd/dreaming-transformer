"""Audit the paired runs and summarize learning, forgetting, and measured GPU cost."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import mean

from run_7b_pilot import read_json, write_json


def audit_trace(path, result):
    trace = Counter()
    with (path / "steps.csv").open() as file:
        for row in csv.DictReader(file):
            key = (int(row["night"]), row["step"])
            trace[key] += 1
            if int(row["count"]) != trace[key] or not all(
                math.isfinite(float(row[field])) for field in ("loss", "gradient_norm")
            ):
                raise ValueError(f"Invalid optimizer trace in {path}")
    expected = Counter()
    for row in result["german_days"]:
        for kind, count in row["steps"].items():
            expected[row["night"], kind] = count
    if expected != trace:
        raise ValueError(f"Trace and optimizer counts differ in {path}")


def summarize(root, include_interleaved=False):
    outcomes = {}
    paired = {}
    usage = read_json(root / "usage.json")
    methods = ["dream", "plain", "replay"]
    if include_interleaved:
        methods.append("replay_interleaved")
    sources = {}
    for seed in (0, 1):
        by_method = {}
        for method in methods:
            path = root / f"seed-{seed}" / method
            run = read_json(path / "result.json")
            if (run["seed"], run["method"], run["world_size"], run["adam_step_at_switch"]) != (seed, method, 8, 114):
                raise ValueError(f"Wrong method, hardware, or acquisition in {path}")
            if [r["night"] for r in run["german_days"]] != [2, 3]:
                raise ValueError(f"Incomplete German phase in {path}")
            audit_trace(path, run)
            if sources.setdefault(method, run["source_sha256"]) != run["source_sha256"]:
                raise ValueError(f"The {method} release differs between seeds")
            by_method[method] = run
        dream = by_method["dream"]
        outcomes[seed] = {}
        for method, run in by_method.items():
            for field in ("checkpoint", "revision", "data_manifest_sha256", "image",
                          "learning_rate", "gpu_model", "base_ce"):
                if run[field] != dream[field]:
                    raise ValueError(f"Seed {seed} disagrees on {field}")
            if method != "replay_interleaved" and run["source_sha256"] != dream["source_sha256"]:
                raise ValueError(f"Seed {seed} used different primary releases")
            for name, value in run["after_dutch_ce"].items():
                if abs(value - dream["after_dutch_ce"][name]) > 0.001:
                    raise ValueError(f"Unequal acquisition for seed {seed}, {name}")
            for index, (row, target) in enumerate(zip(run["german_days"], dream["german_days"], strict=True)):
                seconds = row["training_seconds"]
                if (not math.isfinite(seconds) or seconds <= 0 or
                    not math.isclose(row["training_gpu_hours"], 8 * seconds / 3600) or
                    not all(math.isfinite(value) for value in row["ce"].values())):
                    raise ValueError("Invalid cost or held-out measurement")
                if row["steps"]["text"] != 114 or row["fresh_text_sha256"] != target["fresh_text_sha256"]:
                    raise ValueError("Fresh German exposures differ")
                if method == "dream" and (row["steps"] != {"text": 114, "dream": 274} or row["pool_windows"] != 2048):
                    raise ValueError("Dreaming schedule differs")
                if method == "plain" and row["steps"] != {"text": 114}:
                    raise ValueError("Plain training contains additional updates")
                if method in ("replay", "replay_interleaved"):
                    delta = seconds / target["training_seconds"] - 1
                    if (row["target_seconds"] != target["training_seconds"] or
                        run["match_tolerance"] != 0.02 or not math.isclose(row["relative_time_difference"], delta) or
                        row["within_time_tolerance"] != (abs(delta) <= 0.02) or
                        row["archive_windows"] != 608 * (index + 1) or
                        sum(row["replayed_windows"].values()) != 16 * row["steps"]["replay"] or
                        (index == 0 and row["replayed_windows"]["german"] != 0)):
                        raise ValueError("Replay archive, example counts, or time target differ")
                if method == "replay_interleaved":
                    original = by_method["replay"]["german_days"][index]
                    if any(row[key] != original[key] for key in (
                        "archive_sha256", "replayed_windows", "steps", "fresh_text_sha256",
                    )):
                        raise ValueError("The scheduling comparison used different training examples")
            start = run["after_dutch_ce"]
            end = run["german_days"][-1]["ce"]
            gpu_hours = sum(row["training_gpu_hours"] for row in run["german_days"])
            outcomes[seed][method] = {
                "dutch_gain_before_switch": run["base_ce"]["dutch"] - start["dutch"],
                "dutch_loss_rise_after_switch": end["dutch"] - start["dutch"],
                "german_loss_drop_after_switch": start["german"] - end["german"],
                "english_loss_rise_after_switch": end["web"] - start["web"],
                "switch_training_gpu_hours": gpu_hours,
                "switch_worker_gpu_hours_including_setup_and_evaluation": 8 * sum(
                    job["seconds"] for job in usage if job["run"] == f"seed-{seed}/{method}"
                ) / 3600,
                "daily_ce": [start, *(row["ce"] for row in run["german_days"])],
                "daily_training_seconds": [row["training_seconds"] for row in run["german_days"]],
            }
        result = outcomes[seed]
        replay, dream_out = result["replay"], result["dream"]
        paired[seed] = {
            "dutch_loss_advantage_for_dreaming_over_replay": (
                replay["dutch_loss_rise_after_switch"] - dream_out["dutch_loss_rise_after_switch"]
            ),
            "german_loss_advantage_for_dreaming_over_replay": (
                dream_out["german_loss_drop_after_switch"] - replay["german_loss_drop_after_switch"]
            ),
            "dutch_loss_advantage_for_dreaming_over_plain": (
                result["plain"]["dutch_loss_rise_after_switch"] - dream_out["dutch_loss_rise_after_switch"]
            ),
            "relative_replay_time_difference": replay["switch_training_gpu_hours"] / dream_out["switch_training_gpu_hours"] - 1,
            "daily_match": [row["within_time_tolerance"] for row in by_method["replay"]["german_days"]],
        }
        if include_interleaved:
            interleaved = result["replay_interleaved"]
            paired[seed].update({
                "dutch_loss_advantage_for_dreaming_over_interleaved_replay": (
                    interleaved["dutch_loss_rise_after_switch"] - dream_out["dutch_loss_rise_after_switch"]
                ),
                "german_loss_advantage_for_dreaming_over_interleaved_replay": (
                    dream_out["german_loss_drop_after_switch"] - interleaved["german_loss_drop_after_switch"]
                ),
                "daily_interleaved_match": [
                    row["within_time_tolerance"] for row in by_method["replay_interleaved"]["german_days"]
                ],
            })
    report = {
        "outcomes_by_seed": outcomes, "paired_differences": paired,
        "mean_dutch_loss_advantage_for_dreaming_over_replay": mean(
            row["dutch_loss_advantage_for_dreaming_over_replay"] for row in paired.values()
        ),
        "mean_german_loss_advantage_for_dreaming_over_replay": mean(
            row["german_loss_advantage_for_dreaming_over_replay"] for row in paired.values()
        ),
        "all_four_days_cost_matched": all(all(row["daily_match"]) for row in paired.values()),
        "all_jobs_node_hours": sum(job["seconds"] for job in usage) / 3600,
        "source_sha256_by_method": sources,
    }
    if include_interleaved:
        report["all_four_interleaved_days_cost_matched"] = all(
            all(row["daily_interleaved_match"]) for row in paired.values()
        )
        for language in ("dutch", "german"):
            key = f"{language}_loss_advantage_for_dreaming_over_interleaved_replay"
            report[f"mean_{key}"] = mean(row[key] for row in paired.values())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--include-interleaved", action="store_true")
    args = parser.parse_args()
    report = summarize(args.results, args.include_interleaved)
    name = "summary_with_interleaved.json" if args.include_interleaved else "summary.json"
    write_json(args.results / name, report)
    print(json.dumps(report["paired_differences"], indent=2))

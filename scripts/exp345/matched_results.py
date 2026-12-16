"""Verify and collect the registered 180-day schedules on the shared source, fact and capability banks."""

from collections import defaultdict
import json
from pathlib import Path
import shutil
from statistics import mean
import sys

import numpy as np

from capability_results import summarize as summarize_capabilities
from endpoint_holdout import GROUPS
from export import merge_tables, package
from fact_results import analyze, read_rows
from standard_results import audit, read, table
from verify_delivery import file_digest

ROOT = Path(__file__).resolve().parents[2]
BUDGET = ROOT / "docs/compute-matched-180d-355m/budget.json"
DREAM, MIXED, IID = "finetune_free", "compute_replay", "pooled_iid"


def validate_scores(path, questions):
    rows = read_rows(path)
    scores = {r["id"]: r for r in rows}
    if scores.keys() != questions.keys() or len(rows) != len(scores):
        raise ValueError(f"Incorrect question coverage at {path}")
    values = np.array([scores[q]["ll"] for q in questions])
    gold = [q["gold"] for q in questions.values()]
    indexed = np.arange(len(values))
    logp = values[indexed, gold] - np.logaddexp.reduce(values, axis=1)
    accuracy = values.argmax(axis=1) == gold
    if (not np.allclose(logp, [scores[q]["gold_logp"] for q in questions], rtol=0, atol=1e-10)
            or not np.array_equal(accuracy, [scores[q]["correct"] for q in questions])):
        raise ValueError(f"Malformed four-choice scores at {path}")
    return np.stack([logp, accuracy], axis=1)


def endpoint_contrasts(per_date, output):
    rows = []
    draws = np.random.default_rng(3452026).integers(180, size=(20_000, 180))
    for arm in dict.fromkeys(a for a, s in per_date):
        sample = np.stack([per_date[arm, s] for s in (0, 1)], axis=1)  # date, seed, split, metric
        comparisons = [""] + ([DREAM] if arm != DREAM else [])
        if arm in (MIXED, IID):
            comparisons.append("standard_replay")
        if arm == IID and (MIXED, 0) in per_date:
            comparisons.append(MIXED)
        for comparator in comparisons:
            other = np.stack([per_date[comparator, s] for s in (0, 1)], axis=1) if comparator else 0
            pair = sample - other
            groups = {"train": pair[:, :, 0], "holdout": pair[:, :, 1],
                      "trained_minus_heldout": pair[:, :, 0] - pair[:, :, 1]}
            for split, values in groups.items():
                for j, metric in enumerate(("correct_answer_logp", "four_choice_accuracy")):
                    per_seed = values[:, :, j].mean(axis=0)
                    lo, hi = np.quantile(values[:, :, j].mean(1)[draws].mean(1), [.025, .975])
                    rows.append({"arm": arm, "subtract_arm": comparator, "split": split, "metric": metric,
                                 "seed_0": per_seed[0], "seed_1": per_seed[1], "mean": per_seed.mean(),
                                 "low_95": lo, "high_95": hi, "paired_dates": 180})
    table(output / "endpoint-paired-changes-from-base.csv", rows)


def collect(root, output):
    stream = root / "inputs/dated"
    meta = read(stream / "stream.json")
    olmo = meta.get("model") == "allenai/OLMo-2-1124-7B"
    native = bool(meta.get("source_balance")) or olmo
    budget = read(root / "results/matched-budget.json" if native else BUDGET)
    questions = {q["id"]: q for q in read_rows(stream / "probes.jsonl.gz")}
    if len(questions) != 7200:
        raise ValueError("Wrong official question bank")
    dates = meta["dates"]
    groups = defaultdict(list)
    for i, q in enumerate(questions.values()):
        groups[q["date"], q["split"]].append(i)
    index = np.array([[groups[d, split] for split in ("train", "holdout")] for d in dates])
    if index.shape != (180, 2, 20):
        raise ValueError("Different dates or exposure groups")
    windows = {w["id"]: (w["date"], w["source"]) for w in read_rows(stream / "windows.jsonl.gz")
               if w["key"].startswith("holdout/")}
    native_base = root / "runs/dated/seed-0/finetune_free/facts/base-0000.jsonl.gz"
    base = validate_scores(native_base, questions)
    raw, resources, bank_rows, test_rows, test_archives, iid_archives, caps_archives = [], [], [], [], [], [], []
    daily_changes, iid_curves, selections = {}, [], {}
    for arm, group in GROUPS.items():
        if arm == MIXED and budget["replay"]["ppm"] is None:
            continue
        if native and arm == "replay_stored":
            continue
        for s in (0, 1):
            fit = root / "runs" / group / f"seed-{s}" / arm
            if not (fit / "complete.json").exists():
                raise ValueError(f"Incomplete fit: {fit}")
            records, manifest = (read(fit / name) for name in ("records.json", "manifest.json"))
            if manifest["data"]["stream_sha256"] != file_digest(stream / "stream.json"):
                raise ValueError(f"Changed corpus: {fit}")
            if manifest["data"]["facts_sha256"] != file_digest(stream / "probes.jsonl.gz"):
                raise ValueError(f"Changed questions: {fit}")
            if arm == IID:
                selected = read(fit / "selection.json")
                if (native and not selected.get("whole_fit_from_start")) or (not native and not (fit / "allocation-complete.json").is_file()):
                    raise ValueError(f"Pending whole-allocation decision for {fit}")
                selections[s] = selected
                slot, recordings = selected["selected_index"], [(r, "pooled") for r in records]
                base_name = "pooled-0000.jsonl.gz"
                best = min(selected["validation"], key=lambda p: (p["loss"], p["updates"]))
                if (selected["reason"] not in ("validation", "allocation_budget")
                        or selected["best"] != best or records[slot]["updates"] != best["updates"]):
                    raise ValueError("Wrong IID validation selection")
                items = [p for p in fit.iterdir() if p.is_file() and p.suffix not in (".pt", ".tmp")
                         and not p.name.startswith(".")] + list((fit / "facts").glob("*.jsonl.gz"))
                iid_archives.append(package(output / f"evidence/dated/seed-{s}-{IID}.tar.gz", fit.parent.parent, items))
            else:
                slot, recordings, base_name = 180, [(records[-1], "night")], "base-0000.jsonl.gz"
            if file_digest(fit / "facts" / base_name) != file_digest(native_base):
                raise ValueError(f"Different initial factual scores in {fit}")
            for rec, phase in recordings:
                values = validate_scores(fit / "facts" / f"{phase}-{rec['night']:04d}.jsonl.gz", questions)
                by_day, delta = values[index].mean(axis=2), (values - base)[index].mean(axis=2)
                for j, split in enumerate(("train", "holdout")):
                    summary = {"arm": arm, "seed": s, "slot": rec["night"], "role": rec.get("role", "endpoint"),
                               "split": split, "questions": 3600, "correct_answer_logp": by_day[:,j,0].mean(),
                               "accuracy": by_day[:,j,1].mean(), "gain_logp_from_base": delta[:,j,0].mean(),
                               "gain_accuracy_from_base": delta[:,j,1].mean()}
                    if rec["night"] == slot:
                        raw.append(summary)
                    if arm == IID:
                        iid_curves.append({**summary, "updates": rec["updates"], "learning_seconds": rec["learning_seconds"]})
                if rec["night"] == slot:
                    daily_changes[arm, s] = delta
            history = records[1:]
            if arm == IID:
                steps, tokens = selected["updates_spent"], selected["windows_presented"] * 256
                physical, archive = tokens, 109440 * 257 * 4
            elif arm in (MIXED, "standard_replay"):
                steps = sum(r["text_batches"] for r in history)
                fields = [r["standard_replay"] for r in history]
                hist = sum(r["historical_samples"] for r in fields)
                tokens = (109440 + hist) * 256
                physical = sum(r["fresh_computations"] + r.get("history_computations", r["historical_samples"]) for r in fields) * 256
                archive = fields[-1]["stored_token_bytes"]
            else:
                text = sum(r["text_batches"] for r in history)
                dreams = sum(r["dream_batches"] + r["rem_batches"] for r in history)
                replay = sum(r.get("replay_batches", 0) for r in history)
                steps, tokens = text + dreams + replay, ((text + replay) * 256 + dreams * 128) * 16
                physical = tokens
                archive = max(r.get("reservoir", {}).get("bytes", 0) for r in history)
                if arm == "day_whole_ema_rolling":
                    archive = 1216 * (257 * 4 + 4 + 8)
            fit_hours = allocation([fit / "attempts.jsonl"], "seconds")
            benchmark_dir = root / "results/capabilities" / group / f"seed-{s}" / arm
            benchmark_attempts = sorted(benchmark_dir.glob("night-*/attempts.jsonl" if olmo else "night-*/capabilities-attempts.jsonl"))
            benchmark_hours = allocation(benchmark_attempts, "elapsed")
            target = budget["whole_fit_hours"][str(s)]
            endpoint = root / ("results/endpoint-holdout" if olmo else "runs/matched-heldout") / f"seed-{s}" / arm
            receipt = read(endpoint / "complete.json")
            check = read(benchmark_dir / f"night-{slot:04d}/checkpoint.json")
            weights = receipt["shard_sha256"] if olmo else receipt["weights_sha256"]
            if receipt["slot"] != slot or weights != check["shards_sha256" if olmo else "weights_sha256"]:
                raise ValueError(f"Independent endpoint and capability weights disagree: {fit}")
            testing = read_rows(endpoint / "items.jsonl.gz")
            if len(testing) != 5760 or {w["id"]:(w["date"], w["source"]) for w in testing} != windows:
                raise ValueError("Held-out passage coverage differs between methods")
            by_source = defaultdict(list)
            for r in testing:
                by_source[r["date"][:7], r["source"]].append(r["ce"])
                by_source["all", r["source"]].append(r["ce"])
            for (month, source), losses in sorted(by_source.items()):
                test_rows.append({"arm": arm, "seed": s, "month": month, "source": source, "windows": len(losses),
                                  "ce": mean(losses)})
            test_hours = allocation([endpoint / "attempts.jsonl"], "elapsed")
            resources.append({"arm": arm, "seed": s, "optimizer_updates": steps, "effective_target_tokens": tokens,
                              "physical_target_tokens": physical, "stored_passage_bytes": archive,
                              "fit_gpu_hours": fit_hours, "dream_target_hours": target,
                              "difference_percent": 100*(fit_hours/target-1), "capability_gpu_hours": benchmark_hours,
                              "independent_holdout_gpu_hours": test_hours,
                              "capability_checkpoints": len(benchmark_attempts)})
            for name, r in records[slot]["eval"].items():
                bank_rows.append({"arm": arm, "seed": s, "bank": name, "initial_ce": records[0]["eval"][name]["ce"],
                                  "final_ce": r["ce"], "delta_ce": r["ce"]-records[0]["eval"][name]["ce"]})
            archive_name = f"seed-{s}-{arm}.tar.gz"
            test_archives.append(package(output / "evidence/endpoint-holdout" / archive_name,
                                         endpoint.parent.parent, [endpoint / n for n in
                                         ("complete.json", "items.jsonl.gz", "attempts.jsonl")] + list(endpoint.glob("*.log"))))
            if group == "matched-dated" or native:
                caps_archives.append(package(output / "evidence/capabilities" / archive_name,
                                             benchmark_dir.parent.parent, benchmark_dir.rglob("*")))
    table(output / "endpoint-facts.csv", raw)
    table(output / "all-resources.csv", resources)
    table(output / "endpoint-evaluation-banks.csv", bank_rows)
    table(output / "independent-heldout-by-month.csv", test_rows)
    table(output / "iid-factual-trajectory.csv", iid_curves)
    endpoint_contrasts(daily_changes, output)
    for name, value in (("iid-selection", selections), ("iid-archives", iid_archives),
                        ("endpoint-test-archives", test_archives), ("capability-archives", caps_archives)):
        (output / (name + ".json")).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    return resources


def allocation(files, seconds_key):
    rows = (json.loads(line) for f in files for line in f.read_text().splitlines())
    return sum(r["gpu_hours"] if "gpu_hours" in r else r[seconds_key]/3600 for r in rows)


def full_summary(root):
    from paired_facts import paired_effects
    common = root / "results"
    out = common / "full-180d"
    out.mkdir(exist_ok=True, parents=True)
    cfg = read(common / "matched-budget.json")
    stream = read(root / "inputs/dated/stream.json")
    if stream["model"] != cfg["model"]:
        raise ValueError("Expected a compute allocation for the same model")
    matched = cfg["replay"]["ppm"]
    periods = ("dated", "standard-dated", "matched-dated") if matched else ("dated", "standard-dated")
    for name in ("by-exposure-day.csv", "source-question-outcomes.csv", "source-month-losses.csv"):
        merge_tables([common / g / name for g in periods], out / name)
    paired_effects(out / "by-exposure-day.csv", out / "all-chronological-effects.csv")
    if stream.get("source_balance"):
        for name in (*stream["sources"], "all_except_code"):
            daily = f"category-{name}-by-exposure-day.csv"
            merge_tables([common / g / daily for g in periods], out / daily)
            paired_effects(out / daily, out / f"category-{name}-effects.csv")
    merge_tables([common / g / f"{g}-capabilities.csv" for g in ("dated", "standard-dated", "matched-dated")], out / "all-capabilities.csv")
    audit(root, "dated", common / "standard-replay")
    if matched:
        audit(root, "dated", out, matched_ppm=matched)
    results = collect(root, out)
    if len(results) != (14 if matched else 12):
        raise ValueError(f"Incomplete two-seed study, found {len(results)} fits")
    evidence = []
    dated = root / "runs/dated"
    for completed in sorted(dated.glob("seed-*/*/complete.json")):
        run = completed.parent
        native = (p for p in run.rglob("*") if not {"checkpoints","snapshots","snapshot-deltas"}.intersection(p.parts)
                  and not p.name.startswith("."))
        evidence.append(package(out / "evidence/dated" / f"{run.parent.name}-{run.name}.tar.gz", dated, native))
    inputs = root / "inputs/dated"
    evidence.append(package(out / "evidence/dated-inputs.tar.gz", inputs.parent, inputs.glob("*")))
    (out / "native-evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[2] == "full":
        full_summary(Path(sys.argv[1]))
        sys.exit(0)
    root = Path(sys.argv[1]); out = root / "results/compute-matched-180d-355m"
    out.mkdir(exist_ok=True, parents=True)
    cfg = read(BUDGET)
    analyze(root, "matched-dated")
    for name in ("by-exposure-day.csv", "source-month-losses.csv", "source-question-outcomes.csv", "summary.json"):
        shutil.copyfile(root / "results/matched-dated" / name, out / name)
    summarize_capabilities(root, out, "matched-dated")
    audit(root, "dated", out, matched_ppm=cfg["replay"]["ppm"])
    results = collect(root, out)
    print(json.dumps([r for r in results if r["arm"] in (MIXED, IID)], indent=2))

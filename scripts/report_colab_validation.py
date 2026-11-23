"""Compare Phase 0 trace metrics with the reference means in section 6.3."""

import argparse
import json
from pathlib import Path

from dreaming_transformer.checkpoints import write_json
from dreaming_transformer.metrics import summarize


REFERENCE = {
    ("gpt2", "finetune_free"): (3.099, 0.068, 3.784, 0.195),
    ("gpt2", "finetune_nodream"): (3.144, 0.267, 3.948, 0.479),
    ("gpt2", "day_whole_morning_evening_dawn"): (3.125, 0.063, 3.785, 0.197),
    ("gpt2", "day_whole_ema_2day"): (3.150, 0.046, 3.777, 0.187),
    ("gpt2-medium", "finetune_free"): (2.870, 0.041, 3.461, 0.215),
    ("gpt2-medium", "day_whole_morning_evening_once"): (2.872, 0.042, 3.462, 0.219),
}
TOLERANCE = {"learned": 0.04, "lost": 0.04, "web_end": 0.03, "drift": 0.05}


def compatible_records(records: list[dict]) -> list[dict]:
    # The first Phase 0 release stored elapsed time including evaluation.
    return [
        {**row, "seconds_total": row["seconds"], "seconds": row["seconds"] - row["t_eval"]}
        if "seconds" in row and "seconds_total" not in row else row
        for row in records
    ]


def reference_tables(reference: Path, data: dict) -> str:
    from check_colab_port import load_reference, notebook_settings

    module = load_reference(reference / "gpt2cap31.py")
    config, schedule, length = notebook_settings(reference / "pct_sleep_colab31.ipynb")
    schedule_of, kind_of = module.expand_schedule(schedule)
    first_arm = next(iter(data.values()))
    evaluation = next(iter(first_arm.values()))[0]["eval"]
    config.update(
        T=length, general="web", general2="c4", mixed_probe="pile",
        schedule_of=schedule_of, kind_of=kind_of,
        eval_names={name: name for name in evaluation},
    )
    return "\n\n".join((
        module.questions_report(data, config, questions=[("Phase 0 comparison", list(data))]),
        module.phase_report(data, config),
        module.sameday_report(data, config),
        module.midday_report(data, config),
    ))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--reference", type=Path, help="also render the original Colab's tables")
    args = parser.parse_args()
    runs = {}
    results = {}
    rows = []
    complete = True
    for (model, arm), historical in REFERENCE.items():
        artifact = args.run / model / arm / "records.json"
        if not artifact.is_file():
            complete = False
            continue
        records = json.loads(artifact.read_text())
        if len(records) < 39:
            complete = False
            continue
        results.setdefault(model, {})[arm] = {"0": compatible_records(records)}
        observed = summarize(records)
        expected = dict(zip(TOLERANCE, historical, strict=True))
        differences = {key: observed[key] - expected[key] for key in TOLERANCE}
        passed = all(abs(delta) <= TOLERANCE[key] for key, delta in differences.items())
        runs[model, arm] = observed
        rows.append({
            "model": model, "arm": arm, "measured": observed,
            "reference_mean": expected, "difference": differences, "within_tolerance": passed,
        })
    dreaming = runs.get(("gpt2", "finetune_free"))
    plain = runs.get(("gpt2", "finetune_nodream"))
    ratio = plain["lost"] / dreaming["lost"] if dreaming and plain and dreaming["lost"] > 0 else None
    within = None if not complete else (
        all(row["within_tolerance"] for row in rows) and ratio is not None and ratio >= 2.5
    )
    write_json(args.run / "comparison.json", {
        "complete": complete, "within_tolerance": within, "gpt2_no_dream_lost_ratio": ratio, "runs": rows,
    })
    for model, data in results.items():
        write_json(args.run / model / "results.json", data)
        if args.reference is not None:
            (args.run / model / "reference_report.txt").write_text(reference_tables(args.reference, data) + "\n")
    text = ["GPT-2 Phase 0 validation", "Values show measured CE or drift and its delta from the reference mean.", ""]
    for row in rows:
        columns = " ".join(f"{key} {row['measured'][key]:.4f} ({row['difference'][key]:+.4f})" for key in TOLERANCE)
        status = "PASS" if row["within_tolerance"] else "REVIEW"
        text.append(f"{row['model']} {row['arm']} {columns} {status}")
    overall = "pending" if within is None else ("pass" if within else "review")
    text.extend(["", f"Complete {len(rows)}/{len(REFERENCE)}", f"GPT-2 lost ratio {ratio}", f"Suite status {overall}"])
    (args.run / "summary.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()

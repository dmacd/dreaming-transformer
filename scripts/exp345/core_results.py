"""Verify every current and replay minibatch and summarize each completed 38-night seed."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean

from dreaming_transformer.metrics import PHASE_END, summarize


PAIRS = {"replay_stored": "finetune_free", "once_nodream": "day_whole_morning_evening_once"}
HISTORICAL = {
    "finetune_free": (2.870, 0.041, 3.461, 0.215),
    "finetune_nodream": (2.949, 0.207, 3.704, 0.533),
    "day_whole_morning_evening_dawn": (3.033, 0.016, 3.486, 0.218),
    "day_whole_morning_evening_once": (2.872, 0.042, 3.462, 0.219),
    "day_whole_ema_2day": (3.171, -0.051, 3.498, 0.199),
}


def load(p):
    return json.loads(p.read_text())


def csv_file(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def check_continuation(run):
    """Compare the uninterrupted optimizer-step prefix with its rerun at the approved boundary."""
    recovery = run / "recovery/finite-spike"
    if not (recovery / "decision.json").is_file():
        return 0
    decision = load(recovery / "decision.json")
    start = decision["resume_after_night"] + 1
    end = decision["stopped_night"]
    previous = max(recovery.glob("before-steps-from-*.csv"))

    def steps(path):
        with path.open() as file:
            rows = csv.reader(file)
            next(rows)
            return [r for r in rows if start <= int(r[0]) <= end]

    original = steps(previous)
    resumed = steps(run / f"steps-from-{start:04d}.csv")
    if not original or resumed[:len(original)] != original:
        raise ValueError(f"Optimizer steps before the original alert differ after recovery: {run}")
    return len(original)


def verify_pair(directory, seed, arm, days=38, *, reference_root=None):
    control = directory / f"seed-{seed}" / arm
    reference = (directory if reference_root is None else reference_root) / f"seed-{seed}" / PAIRS[arm]
    reservoir = []
    known = set()
    verified = 0
    replay_steps = 0
    identity = sha256()
    for d in range(1, days + 1):
        suffix = Path("batches") / f"night-{d:04d}.json"
        c, r = (load(p / suffix) for p in (control, reference))
        current = list(map(tuple, c["current_windows"]))
        key = [u[2] for u in c["updates"] if u[0] == "text"]
        same = [u[2] for u in r["updates"] if u[0] == "text"]
        if not (
            c["current_windows"] == r["current_windows"]
            and len(key) == 114
            and key == same
            and len(set(current)) == 608
            and known.isdisjoint(current)
        ):
            raise ValueError(f"Current-text order failed on {arm}/s{seed}/d{d}")
        if sorted(x for batch in key for x in batch) != sorted(list(range(608)) * 3):
            raise ValueError("Each current window must be visited three times")
        verified += len(key)
        identity.update(json.dumps([current, key], separators=(",", ":")).encode())
        labels = [u[0] for u in c["updates"]]
        if arm == "replay_stored":
            if list(map(tuple, c["reservoir_windows"])) != reservoir:
                raise ValueError("Production reservoir disagrees with chronological Algorithm R")
            expected = (["text", "replay"] * 114 + ["block_replay"] * 160) if d > 1 else ["text"] * 114
            if expected != labels:
                raise ValueError(f"Wrong update schedule on {arm}/s{seed}/d{d}")
            draw = Random(f"{seed}/{d}/draw")
            for kind, _, ids in c["updates"]:
                if kind != "text":
                    if ids != draw.sample(range(len(reservoir)), 16):
                        raise ValueError("Stored batch failed independent draw reconstruction")
                    replay_steps += 1
            admit = Random(f"{seed}/{d}/admit")
            for j, window in enumerate(current, len(known)):
                slot = j if j < 4096 else admit.randrange(j + 1)
                if j < 4096:
                    reservoir.append(window)
                elif slot < 4096:
                    reservoir[slot] = window
        elif labels != ["text"] * 114:
            raise ValueError("The evening no-dream control has extra updates")
        known.update(current)
    return {
        "arm": arm,
        "seed": seed,
        "reference": PAIRS[arm],
        "nights": days,
        "matching_current_batches": verified,
        "current_windows": len(known),
        "replay_batches_reconstructed": replay_steps,
        "pair_sha256": identity.hexdigest(),
    }


def summarize_all(root, repository, output):
    directory = root / "runs/core"
    output.mkdir(parents=True, exist_ok=True)
    pairs = [verify_pair(directory, s, a) for s in (0, 1) for a in PAIRS]
    csv_file(output / "paired-traces.csv", pairs)
    results, daily, domains, history = [], [], [], []
    base = directory / "seed-0/finetune_free/snapshots"
    config = load(base / load(base / "index.json")["0"] / "config.json")
    h, n = config["n_embd"], config["n_layer"]
    parameters = (config["vocab_size"] + config["n_positions"]) * h + n * (12 * h * h + 13 * h) + 2 * h
    for p in sorted(directory.glob("seed-*/*/complete.json")):
        arm = p.parent.name
        seed = int(p.parent.parent.name.split("-")[1])
        rows = load(p.parent / "records.json")
        measures = summarize(rows)
        diagnostics_file = p.parent / "stability-checks.jsonl"
        diagnostics = (
            [json.loads(line) for line in diagnostics_file.read_text().splitlines()]
            if diagnostics_file.exists()
            else []
        )
        real, dream, replay = (
            sum(r.get(k, 0) for r in rows[1:]) for k in ("text_batches", "dream_batches", "replay_batches")
        )
        dream += sum(r["rem_batches"] for r in rows[1:])
        elapsed = sum(
            r["seconds"] for r in map(json.loads, (p.parent / "attempts.jsonl").read_text().splitlines())
        )
        archived = root / "runs/interrupted/core-v1" / f"seed-{seed}" / arm
        retry = 0.0
        if archived.exists():
            retry = sum(
                r["seconds"] for r in map(json.loads, (archived / "attempts.jsonl").read_text().splitlines())
            )
            for n in range(1, len(load(archived / "records.json"))):
                name = f"batches/night-{n:04d}.json"
                if (archived / name).read_bytes() != (p.parent / name).read_bytes():
                    raise ValueError("Restart changed a completed night's trace")
                if load(archived / "records.json")[n]["eval"] != rows[n]["eval"]:
                    raise ValueError("Restart changed a completed night's scores")
        results.append(
            {
                "arm": arm,
                "seed": seed,
                "acquisition": -mean(measures["taught"].values()),
                **{
                    k: measures[k]
                    for k in (
                        "learned",
                        "lost",
                        "end",
                        "dutch_lost",
                        "french_lost",
                        "web_end",
                        "web_rise",
                        "c4_end",
                        "c4_rise",
                        "drift",
                    )
                },
                "pile_end": rows[-1]["eval"]["pile"]["ce"],
                "optimizer_updates": real + dream + replay,
                "current_updates": real,
                "dream_updates": dream,
                "stored_updates": replay,
                "current_target_tokens": real * 16 * 256,
                "dream_target_tokens": dream * 16 * 128,
                "stored_target_tokens": replay * 16 * 256,
                "replay_diagnostic_reads": len(diagnostics),
                "replay_diagnostic_target_tokens": sum(r["reservoir_windows"] * 256 for r in diagnostics),
                "replay_diagnostic_seconds": sum(r["seconds"] for r in diagnostics),
                "reproduced_pre_stop_updates": check_continuation(p.parent),
                "recorded_finite_spikes": sum(1 for line in (p.parent / "finite-loss-spikes.jsonl").read_text().splitlines() if line)
                if (p.parent / "finite-loss-spikes.jsonl").is_file() else 0,
                "dreams_sampled_training": sum(sum(r["day"]["pools"]) for r in rows[1:]),
                "max_persistent_replay_bytes": max(r.get("reservoir", {}).get("bytes", 0) for r in rows),
                "weights_bytes_fp32": parameters * 4,
                "peak_gpu_gb": measures["peak_memory_gb"],
                "recovery_file_bytes": sum(
                    f.stat().st_size for f in (p.parent / "checkpoints").rglob("*") if f.is_file()
                ),
                "snapshot_file_bytes": sum(
                    f.stat().st_size for f in (p.parent / "snapshots").rglob("*") if f.is_file()
                ),
                "gpu_hours": elapsed / 3600,
                "interrupted_gpu_hours": retry / 3600,
                "all_attempt_gpu_hours": (elapsed + retry) / 3600,
            }
        )
        for domain, night in PHASE_END.items():
            domains.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "domain": domain,
                    "acquisition": -measures["taught"][domain],
                    "phase_end": rows[night]["eval"][domain]["ce"],
                    "endpoint": rows[-1]["eval"][domain]["ce"],
                    "forgetting": rows[-1]["eval"][domain]["ce"] - rows[night]["eval"][domain]["ce"],
                }
            )
        for r in rows:
            daily.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "night": r["night"],
                    "domain": r["domain"],
                    **{d: r["eval"][d]["ce"] for d in sorted(r["eval"])},
                }
            )
        if seed == 0 and arm in HISTORICAL:
            reference = repository / "runs/phase0-evidence/colab/gpt2-medium" / arm / "records.json"
            old = load(reference) if reference.is_file() else []
            diff = [
                abs(a["eval"][key]["ce"] - b["eval"][key]["ce"])
                for a, b in zip(old, rows)
                for key in a["eval"]
            ]
            for k, value, tol in zip(
                ("learned", "lost", "web_end", "drift"),
                HISTORICAL[arm],
                (0.04, 0.04, 0.03, 0.05),
                strict=True,
            ):
                history.append(
                    {
                        "arm": arm,
                        "metric": k,
                        "historical_two_seed_mean": value,
                        "seed0_observed": measures[k],
                        "difference": measures[k] - value,
                        "phase0_tolerance": tol,
                        "within_tolerance": abs(measures[k] - value) <= tol,
                        "archived_seed0_nights": len(old),
                        "max_same_seed_ce_difference": max(diff, default=None),
                    }
                )
    if len(results) != 11 or len(history) != 20:
        raise ValueError("Missing core runs")
    by = {(r["arm"], r["seed"]): r for r in results}
    effects = []
    for pair in pairs:
        arm, seed, reference = pair["arm"], pair["seed"], pair["reference"]
        control, dreaming = by[arm, seed], by[reference, seed]
        effect = {"control": arm, "dreaming_comparator": reference, "seed": seed}
        for key in (
            "acquisition",
            "learned",
            "end",
            "lost",
            "dutch_lost",
            "web_rise",
            "c4_rise",
            "pile_end",
            "optimizer_updates",
            "gpu_hours",
            "max_persistent_replay_bytes",
        ):
            effect["control_minus_comparator_" + key] = control[key] - dreaming[key]
        effects.append(effect)
    for name, records in (
        ("conditions", results),
        ("daily-losses", daily),
        ("subject-losses", domains),
        ("historical", history),
        ("paired-effects", effects),
    ):
        csv_file(output / (name + ".csv"), records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "repository", "output"):
        p.add_argument(field, type=Path)
    a = p.parse_args()
    summarize_all(a.root, a.repository, a.output)

"""Reconstruct the mixed batches and publish the measurements for each replay fit."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean
import sys

from export import package
from verify_delivery import file_digest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from dreaming_transformer.metrics import FIRST_NIGHT, PHASE_END, summarize


def read(path):
    return json.loads(path.read_text())


def table(path, rows):
    with path.open("w") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def audit(root, group, output, *, matched_ppm=None, reference_root=None):
    period = "pilot" if group == "restart" else group
    days = {"pilot": 14, "restart": 3, "core": 38, "dated": 180}[group]
    base_arm = "finetune_free" if period != "pilot" else "finetune_nodream"
    campaign = "matched-dated" if matched_ppm is not None else f"standard-{group}"
    run_root = root / "runs" / campaign
    pattern = "compute_replay" if matched_ppm is not None else "*"
    complete = sorted(run_root.glob(f"seed-*/{pattern}/complete.json"))
    if len(complete) != {"pilot": 8, "restart": 1, "core": 2, "dated": 2}[group]:
        raise ValueError(f"Incomplete {group} study")
    if group in ("core", "dated"):
        chosen = matched_ppm if matched_ppm is not None else read(output / "selection.json")["fraction_ppm"]
        required = {(chosen, seed) for seed in (0, 1)}
    elif group == "pilot":
        required = {(ppm, seed) for ppm in (125, 500, 2000, 8000) for seed in (0, 1)}
    else:
        required = {(2000, 1)}
    observed = set()
    daily, summary, archives, weights = [], [], [], []
    subject_rows, loss_rows = [], []
    for marker in complete:
        run = marker.parent
        records = read(run / "records.json")
        config = read(run / "manifest.json")
        ppm = config["options"]["standard_replay_ppm"]
        seed = config["options"]["seed"]
        if (ppm, seed) not in required or (ppm, seed) in observed or run.parent.name != f"seed-{seed}":
            raise ValueError(f"Run differs from its registered fraction and seed: {run}")
        observed.add((ppm, seed))
        expected = {"openai-community/gpt2-medium": ("6dcaa7a952f72f9298047fd5137cd6e4f05f41da", 3e-5, 1),
                    "allenai/OLMo-2-1124-7B": ("7df9a82518afdecae4e8c026b27adccc8c1f0032", 3e-6, 8)}
        ranks = config["world_size"]
        if ((config["revision"], config["options"]["learning_rate"], ranks) != expected[config["model"]]
                or config["arm"] != "standard_replay"
                or not config["options"]["record_finite_spikes"] or len(records) != days + 1):
            raise ValueError(f"Unexpected run configuration: {run}")
        ref = (reference_root or root / "runs" / period) / run.parent.name / base_arm
        reference_manifest = read(ref / "manifest.json")
        if any(config[k] != reference_manifest[k] for k in ("data_hashes", "data")):
            raise ValueError(f"Input manifests or tensors differ from {ref}")
        if period != "core":
            if file_digest(run / "facts/base-0000.jsonl.gz") != file_digest(ref / "facts/base-0000.jsonl.gz"):
                raise ValueError("The frozen factual scores differ from the original study")
        seen = total_old = total_physical = total_fresh_forward = total_old_forward = 0
        arrival_hash = sha256()
        step_counts = {}
        for log in sorted(run.glob("steps-from-*.csv")):
            with log.open() as stream:
                # Later recovery logs supersede a partial unpublished suffix.
                counts = {}
                for row in csv.DictReader(stream):
                    if row["step"] != "text":
                        raise ValueError("An additional single-population optimizer update was logged")
                    n = int(row["night"])
                    counts[n] = counts.get(n, 0) + 1
                step_counts.update(counts)
        for night in range(1, days + 1):
            name = f"batches/night-{night:04d}.json"
            trace, reference = read(run / name), read(ref / name)
            windows = trace["current_windows"]
            if windows != reference["current_windows"] or len(windows) != 608:
                raise ValueError(f"Fresh arrival order differs in {run}/{name}")
            arrival_hash.update(json.dumps(windows, separators=(",", ":")).encode() + b"\n")
            updates = trace["updates"]
            if len(updates) != 38 or step_counts.get(night) != 38:
                raise ValueError(f"Missing mixed optimizer steps in {run}/{name}")
            rng = Random(f"{seed}/{night}/standard-replay")
            day_old = physical = fresh_work = old_work = 0
            for kind, fresh, old, layout in updates:
                k = (seen * ppm + 999_999) // 1_000_000
                if (kind != "mixed" or fresh != list(range(seen, seen + 16))
                        or old != rng.sample(range(seen), k)):
                    raise ValueError(f"Different fresh or sampled historical IDs at arrival {seen // 16}")
                groups = max(1, (16 + k + 16) // 17, (k + 15) // 16)
                nf, ef = divmod(max(groups, 16), groups)
                no, eo = divmod(k, groups)
                expected_layout = [[max(ranks, nf + (i < ef)), max(ranks, no + (i >= groups-eo)) if k else 0]
                                   for i in range(groups)]
                if layout != expected_layout:
                    raise ValueError(f"Incorrect physical mixing at arrival {seen // 16}")
                day_old += k
                physical += len(layout)
                fresh_work += sum(a for a, _ in layout)
                old_work += sum(b for _, b in layout)
                seen += 16
            row = records[night]
            native = row["standard_replay"]
            if (native["historical_samples"], native["physical_batches"], native["fresh_computations"],
                    native["stored_windows"]) != (day_old, physical, fresh_work, seen) or native.get("history_computations", day_old) != old_work:
                raise ValueError(f"Training counters differ from traced inputs in {run}/{name}")
            total_old += day_old
            total_physical += physical
            total_fresh_forward += fresh_work
            total_old_forward += old_work
            daily.append({"group": group, "seed": seed, "ppm": ppm, "night": night, "optimizer_steps": 38,
                          "fresh": 608, "historical": day_old, "old_in_first_update": len(updates[0][2]),
                          "old_in_last_update": len(updates[-1][2]), "microbatches": physical,
                          "physical_fresh": fresh_work, "history_windows": seen,
                          "history_token_bytes": native["stored_token_bytes"], "seconds": row["seconds_total"]})
        attempts = [json.loads(s) for s in (run / "attempts.jsonl").read_text().splitlines()]
        spikes = run / "finite-loss-spikes.jsonl"
        result = {"group": group, "seed": seed, "ppm": ppm, "days": days, "updates": seen // 16,
                  "fresh": seen, "historical": total_old, "effective_target_tokens": (seen + total_old) * 256,
                  "physical_target_tokens": (total_fresh_forward + total_old_forward) * 256,
                  "microbatches": total_physical, "archive_token_bytes": native["stored_token_bytes"],
                  "gpu_hours": sum(a.get("gpu_hours", a["seconds"] / 3600) for a in attempts),
                  "peak_gpu_gb": max(r["peak_mem_gb"] for r in records[1:]),
                  "finite_spikes": len(spikes.read_text().splitlines()) if spikes.exists() else 0,
                  "arrivals_sha256": arrival_hash.hexdigest(), "input_reference": str(ref.relative_to(root) if ref.is_relative_to(root) else ref)}
        if group == "core":
            m = summarize(records)
            result.update(acquisition=-mean(m["taught"].values()),
                          **{k: m[k] for k in ("learned", "lost", "end", "dutch_lost", "web_rise", "c4_rise")})
            for r in records:
                for source, value in r["eval"].items():
                    loss_rows.append({"seed": seed, "night": r["night"], "bank": source, "ce": value["ce"]})
            for source, last in PHASE_END.items():
                first = FIRST_NIGHT[source]
                pre, post, end = (records[n]["eval"][source]["ce"] for n in (first - 1, last, days))
                subject_rows.append({"seed": seed, "subject": source, "first": first, "last_in_phase": last,
                                     "pre": pre, "post": post, "end": end, "acquisition": pre-post,
                                     "later_loss_rise": end-post})
        if group == "dated":
            result["web_rise"] = records[-1]["eval"]["web"]["ce"] - records[0]["eval"]["web"]["ce"]
        summary.append(result)
        index = run / "snapshots/index.json"
        if index.exists():
            for n, token in sorted(read(index).items(), key=lambda x: int(x[0])):
                path = index.parent / token
                packed = run / "snapshot-deltas" / token
                if packed.exists():
                    saved = read(packed / "delta.json")["shards"]
                    shards = {k: s["sha256"] for k,s in saved.items()}
                    size = sum(s["bytes"] for s in saved.values())
                    model = packed
                else:
                    files = sorted(path.glob("*.safetensors"))
                    if not files:
                        raise ValueError(f"Missing retained weights at {path}")
                    shards = {f.name: file_digest(f) for f in files}
                    size = sum(f.stat().st_size for f in files)
                    model = files[0] if len(files) == 1 else path
                digest = next(iter(shards.values())) if len(shards) == 1 else sha256(json.dumps(shards, sort_keys=True).encode()).hexdigest()
                if group == "dated":
                    evaluated = root / "results/capabilities" / campaign / run.parent.name / run.name
                    checkpoint = read(evaluated / f"night-{int(n):04d}/checkpoint.json")
                    if digest != checkpoint["weights_sha256"]:
                        raise ValueError(f"Retained weight hash differs at {model}")
                weights.append({"period": group, "seed": seed, "night": int(n), "path": str(model.relative_to(root)),
                                "bytes": size, "sha256": digest})
        evidence = (p for p in run.rglob("*") if not {"checkpoints", "snapshots", "snapshot-deltas"}.intersection(p.parts)
                    and not p.name.startswith("."))
        archives.append(package(output / "evidence" / group / f"{run.parent.name}-{run.name}.tar.gz",
                                run_root, evidence))
    table(output / f"{group}-runs.csv", summary)
    table(output / f"{group}-batches.csv", daily)
    if weights:
        table(output / f"{group}-weights.csv", weights)
    if subject_rows:
        table(output / "core-subjects.csv", subject_rows)
        table(output / "core-losses.csv", loss_rows)
    (output / "evidence" / group / "archives.json").write_text(json.dumps(archives, indent=2) + "\n")
    print(f"Verified {len(summary)} {group} fits and {sum(x['updates'] for x in summary):,} optimizer steps.")


def capability_archives(root, output):
    directory = root / "results/capabilities/standard-dated"
    items, costs = [], []
    for seed in (0, 1):
        folder = directory / f"seed-{seed}/standard_replay"
        if len(list(folder.glob("night-*/complete.json"))) != 6:
            raise ValueError(f"Incomplete capability results: {folder}")
        for done in sorted(folder.glob("night-*/complete.json")):
            p = done.parent
            seconds = sum(json.loads(s)["elapsed"] for s in (p / "capabilities-attempts.jsonl").read_text().splitlines())
            costs.append({"seed": seed, "night": int(p.name.split("-")[1]), "gpu_hours": seconds/3600,
                          "cpu_grader_hours": read(p / "grader.json")["seconds_cpu_runner"]/3600})
        items.append(package(output / f"seed-{seed}.tar.gz", directory, folder.rglob("*")))
    table(output.parent.parent / "capability-costs.csv", costs)
    (output / "archives.json").write_text(json.dumps(items, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", choices=("pilot", "restart", "core", "dated", "capabilities"))
    parser.add_argument("--reference-root", type=Path)
    args = parser.parse_args()
    out = args.root / "results/standard-replay"
    out.mkdir(exist_ok=True, parents=True)
    if args.group == "capabilities":
        capability_archives(args.root, out / "evidence/capabilities")
    else:
        audit(args.root, args.group, out, reference_root=args.reference_root)

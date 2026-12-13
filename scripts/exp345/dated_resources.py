"""Reconstruct long-stream exposure, replay and optimizer costs from the ten native traces."""

from collections import Counter
import json
from pathlib import Path
import sys

from core_results import csv_file, load, verify_pair
from dispatch import METHODS


def summarize(directory, output):
    output.mkdir(parents=True, exist_ok=True)
    pairs, costs = [], []
    for seed in (0, 1):
        pairs.append(verify_pair(directory, seed, "replay_stored", days=180))
        reference = directory / f"seed-{seed}/finetune_free/batches"
        orders = [load(reference / f"night-{n:04d}.json")["current_windows"] for n in range(1, 181)]
        for arm in METHODS:
            run = directory / f"seed-{seed}" / arm
            records = load(run / "records.json")[1:]
            if [r["night"] for r in records] != list(range(1, 181)):
                raise ValueError(f"Incomplete 180-day fit: {run}")
            counts = Counter()
            peak_reread_windows = 0
            for r in records:
                night = r["night"]
                trace = load(run / "batches" / f"night-{night:04d}.json")
                if trace["current_windows"] != orders[night - 1]:
                    raise ValueError(f"Changed current window order: {run}, night {night}")
                updates = Counter(u[0] for u in trace["updates"])
                if (updates["text"], updates["dream"], updates["block_dream"], updates["replay"] + updates["block_replay"]) != (
                    r["text_batches"], r["dream_batches"], r["rem_batches"], r.get("replay_batches", 0)
                ):
                    raise ValueError(f"Update counts disagree with the trace: {run}, night {night}")
                if arm == "day_whole_ema_rolling":
                    peak_reread_windows = max(peak_reread_windows, sum(len(d["windows"]) for d in trace["revisit_days"]))
                    for previous, archived in zip(
                        range(night - 1, max(0, night - 3), -1), trace["revisit_days"], strict=True
                    ):
                        if archived["night"] != previous or archived["windows"] != orders[previous - 1]:
                            raise ValueError(f"Rolling review differs from its original source: {run}, night {night}")
                counts.update(updates)
            text = counts["text"]
            dream = counts["dream"] + counts["block_dream"]
            replay = counts["replay"] + counts["block_replay"]
            attempts = list(map(json.loads, (run / "attempts.jsonl").read_text().splitlines()))
            spikes = run / "finite-loss-spikes.jsonl"
            costs.append({
                "arm": arm, "seed": seed, "verified_current_window_orders": len(orders),
                "current_and_scheduled_reread_updates": text, "dream_updates": dream,
                "stored_replay_updates": replay, "optimizer_updates": text + dream + replay,
                "text_target_tokens": text * 16 * 256, "dream_target_tokens": dream * 16 * 128,
                "stored_target_tokens": replay * 16 * 256,
                "max_reservoir_bytes": max(r.get("reservoir", {}).get("bytes", 0) for r in records),
                "max_scheduled_reread_windows": peak_reread_windows,
                # Each RetainedDay keeps 257 int32 tokens, one int32 source and one int64 row per passage.
                "max_scheduled_reread_tensor_bytes": peak_reread_windows * (257 * 4 + 4 + 8),
                "recovery_file_bytes": sum(f.stat().st_size for f in (run / "checkpoints").rglob("*") if f.is_file()),
                "peak_allocated_gpu_gb": max(r["peak_mem_gb"] for r in records),
                "recorded_finite_spikes": len(spikes.read_text().splitlines()) if spikes.exists() else 0,
                "measured_gpu_hours": sum(a["seconds"] for a in attempts) / 3600,
            })
    csv_file(output / "dated-paired-traces.csv", pairs)
    csv_file(output / "dated-resources.csv", costs)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]), Path(sys.argv[2]))

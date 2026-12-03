"""Show the current 38-day run and estimate remaining time from measured arm-specific speeds."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
from time import time

from run_7b_pilot import read_json
from experiment1_transfer import transfer


def bar(done, total):
    filled = min(24, round(24 * done / total))
    return "[" + "#" * filled + "." * (24 - filled) + "]"


def progress(study):
    """Read completed nights and node usage without touching any worker or GPU."""
    campaign = read_json(study / "campaign.json")
    pilot = read_json(study.parent / "pilot/projection.json")["measured_timed_days_seconds"]
    state = (study / "status").read_text().strip()
    ledger = study / "usage.json"
    used_hours = sum(entry["seconds"] for entry in read_json(ledger)) / 3600 if ledger.is_file() else 0.
    status_parts = state.split()
    active = status_parts[2] if len(status_parts) >= 3 and status_parts[1] == "RUNNING" else None
    total_days = campaign["days"]
    total = total_days * len(campaign["seeds"]) * len(campaign["order_each_seed"])
    done = 0
    remaining = 0.
    phase = ""
    for seed in campaign["seeds"]:
        for arm in campaign["order_each_seed"]:
            name = f"seed-{seed}/{arm}"
            file = study / name / "records.json"
            rows = read_json(file)[1:] if file.is_file() else []
            speed = mean(row["seconds_total"] for row in rows) if rows else pilot[arm]
            seconds = (total_days - len(rows)) * speed
            if name == active:
                if file.is_file() and len(rows) < total_days:
                    seconds -= min(speed, max(0, time() - file.stat().st_mtime))
                phase = (f"{name}  {bar(len(rows), total_days)}  {len(rows)}/{total_days} completed nights"
                         f"  |  about {max(0., seconds) / 3600:.1f} h remaining in this condition")
            done += len(rows)
            remaining += seconds
    return "\n".join(filter(None, (state, phase, f"Both seeds  {bar(done, total)}  {done}/{total} completed nights"
             f"  |  about {remaining / 3600:.1f} h remaining before future checkpoint and export overhead",
             f"Eight-GPU node use  {used_hours:.2f} of {campaign['hard_limit_eight_gpu_node_hours']} h",
             f"Night records and ordered batch traces  {study}")))


def scientific_status(study: Path) -> dict:
    """Read the latest completed evaluation, its matched controls and the current day's flushed updates."""
    campaign = read_json(study / "campaign.json")
    usage = read_json(study / "usage.json")
    observed = datetime.now(timezone.utc).isoformat()
    result = {"observed_utc": observed, "status": (study / "status").read_text().strip(),
              "node_hours": sum(job["seconds"] for job in usage) / 3600, "progress": progress(study)}
    if not usage:
        return result
    name = usage[-1]["run"]
    folder = study / name
    seed_dir, arm = name.split("/")
    seed = int(seed_dir.removeprefix("seed-"))
    result.update(seed=seed, arm=arm, arm_node_hours=sum(job["seconds"] for job in usage if job["run"] == name) / 3600)
    if not (folder / "records.json").is_file():
        return result
    rows = read_json(folder / "records.json")
    latest = rows[-1]
    night = latest["night"]
    calendar = read_json(study / "daily-source-counts.json")[str(seed)]
    losses = {source: value["ce"] for source, value in latest["eval"].items()}
    result.update(night=night, day_sources=calendar[night - 1]["sources"] if night else {},
                  eval=losses, base={s: v["ce"] for s, v in rows[0]["eval"].items()},
                  previous={s: v["ce"] for s, v in rows[max(0, night - 1)]["eval"].items()},
                  transfer=transfer(rows, calendar))
    if night:
        result.update(day_seconds=latest["seconds_total"], drift=latest["drift"],
                      optimizer_counts={k: latest[k] for k in ("text_batches", "dream_batches", "rem_batches")})
        result.update({field: latest[field] for field in ("dream_kinds", "dream_stats", "sameday", "midday")})
    result["matches"] = {}
    for other in campaign["order_each_seed"]:
        other_path = study / seed_dir / other / "records.json"
        if other != arm and other_path.is_file():
            paired = read_json(other_path)
            if len(paired) > night:
                result["matches"][other] = {s: v["ce"] for s, v in paired[night]["eval"].items()}
    if night < len(calendar):
        trace_files = sorted(folder.glob("steps-from-*.csv"))
        current = Counter()
        if trace_files:
            with trace_files[-1].open() as file:
                for row in csv.DictReader(file):
                    if row.get("night") == str(night + 1) and row.get("gradient_norm"):
                        current[row["step"]] += 1
        result.update(next_day_sources=calendar[night]["sources"], flushed_updates_next_day=dict(current))
    return result


def observe_remote() -> dict:
    """Fetch a single live observation and append it to the local scientific status journal."""
    reply = subprocess.run([
        "ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=8",
        "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2", "snet-cluster",
        "cd ~/dreaming-transformer-phase1 && python3 -B releases/experiment1-core1/scripts/experiment1_progress.py experiment1 --json",
    ], stdout=subprocess.PIPE, text=True, timeout=45, check=True)
    observed = json.loads(reply.stdout)
    journal = Path(__file__).resolve().parents[1] / "runs/experiment1/status-observations.jsonl"
    journal.parent.mkdir(parents=True, exist_ok=True)
    with journal.open("a") as output:
        fcntl.flock(output, fcntl.LOCK_EX)
        output.write(json.dumps(observed, allow_nan=False, separators=(",", ":")) + "\n")
        output.flush()
        os.fsync(output.fileno())
    return observed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="?", type=Path, help="study directory on the cluster; defaults to a live SSH observation")
    parser.add_argument("--json", action="store_true", help="return held-out losses, transfer intervals and matched controls")
    args = parser.parse_args()
    if args.json or args.study is None:
        observed = scientific_status(args.study.resolve()) if args.study is not None else observe_remote()
        if args.json:
            print(json.dumps(observed, allow_nan=False, separators=(",", ":")))
        else:
            print(observed["progress"])
            if "eval" in observed:
                print(f"Held-out loss at night {observed['night']} in nats per token")
                print("  ".join(f"{name} {loss:.4f}" for name, loss in observed["eval"].items()))
    else:
        print(progress(args.study.resolve()))

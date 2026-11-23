"""Run the eight candidate-source probes within the approved two node-hours."""

import argparse
import csv
import fcntl
import math
from pathlib import Path

from run_7b_pilot import MODEL, PLAIN, REVISION, Pilot, PilotStop, Run, read_json, status, write_json


DOMAINS = ("code", "dutch", "pubmed", "french")
SEEDS = (0, 1)
RATE = 3e-6
NOVELTY_THRESHOLD = 0.05
NODE_HOURS = 2.0


def execute(pilot: Pilot) -> None:
    directory = pilot.directory
    outcomes = {domain: {} for domain in DOMAINS}
    report = {
        "model": MODEL, "revision": REVISION, "rate": RATE, "threshold_nats": NOVELTY_THRESHOLD,
        "node_hour_limit": NODE_HOURS, "complete": False, "runs": outcomes,
    }
    for seed in SEEDS:
        for domain in DOMAINS:
            name = f"probes/{domain}/seed-{seed}"
            bundle = f"/data/novelty-candidates-1/{domain}"
            records = pilot.run(Run(name, PLAIN, RATE, 1, domain=domain, seed=seed, data=bundle))
            arm = directory / name
            manifest = read_json(arm / "manifest.json")
            provenance = manifest["data"]
            if (
                manifest["world_size"] != 8 or manifest["precision"] != "bf16"
                or manifest["options"]["seed"] != seed or manifest["options"]["learning_rate"] != RATE
                or not manifest["options"]["fp16_dreams"] or provenance.get("candidate_domain") != domain
            ):
                raise PilotStop(f"{name} does not match the candidate protocol")
            with (arm / "steps-from-0001.csv").open() as steps:
                trace = list(csv.DictReader(steps))
            if len(trace) != 114 or any(
                row["step"] != "text" or not all(math.isfinite(float(row[key])) for key in ("loss", "gradient_norm"))
                for row in trace
            ):
                raise PilotStop(f"{name} did not complete 114 finite text updates")
            start, end = records
            before, after = (row["eval"][domain]["ce"] for row in (start, end))
            outcomes[domain][str(seed)] = {
                "ce_before": before, "ce_after": after, "ce_drop": before - after,
                "wiki_text_ce_rise": end["eval"]["web"]["ce"] - start["eval"]["web"]["ce"],
                "source": provenance["candidate_source"], "raw_snapshot_sha256": provenance["raw_snapshot_sha256"],
                "seconds_in_day": end["seconds_total"],
            }
            report["elapsed_node_hours"] = pilot.spent / 3600
            write_json(directory / "candidate_results.json", report)
    report["passes_both_seeds"] = [
        domain for domain, rows in outcomes.items()
        if all(row["ce_drop"] >= NOVELTY_THRESHOLD for row in rows.values())
    ]
    report["complete"] = True
    write_json(directory / "candidate_results.json", report)
    status(directory, "COMPLETED")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("release", type=Path)
    parser.add_argument("image")
    args = parser.parse_args()
    root = args.project.resolve()
    directory = root / "candidate-novelty"
    with (root / "pilot/.pilot-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pilot = Pilot(
            root, args.image, NODE_HOURS * 3600,
            release=args.release.resolve(), fp16_dreams=True, directory=directory,
        )
        try:
            execute(pilot)
        except PilotStop as error:
            status(directory, f"STOPPED {error}")
            return 1
        except Exception:
            status(directory, "FAILED See run.log.")
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

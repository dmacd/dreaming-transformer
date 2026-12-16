"""Tune one historical fraction off-stream, then run both standard replay controls."""

from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

from dispatch import STUDY, run_fits
from measure import run_queue


FRACTIONS = (125, 500, 2000, 8000)  # parts per million of the archive at each arrival
SEEDS = (0, 1)
ARM = "standard_replay"
HERE = Path(__file__).resolve()
WORKER = HERE.parents[1] / "experiment345_worker.py"
OUT = STUDY / "results/standard-replay"


def read(path):
    return json.loads(path.read_text())


def condition(ppm):
    return f"{ARM}-{ppm}ppm"


def run_dir(group, name, seed):
    return STUDY / "runs" / f"standard-{group}" / f"seed-{seed}" / name


def write_receipt(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def restart():
    """Use a real process exit and reload the two-night published checkpoint."""
    sys.path.insert(0, str(WORKER.parent))
    from experiment345_worker import run

    gpu = sys.argv[2]
    folder = run_dir("restart", condition(2000), 1)
    if not (folder / "checkpoints/latest.json").exists():
        run(ARM, 1, gpu, "pilot", ppm=2000, restart_check=True, until=2)
    run(ARM, 1, gpu, "pilot", ppm=2000, restart_check=True)


def verify_restart():
    reference = run_dir("pilot", condition(2000), 1)
    resumed = run_dir("restart", condition(2000), 1)
    if not (resumed / "steps-from-0003.csv").is_file():
        raise ValueError("Missing the separately resumed third night")
    for name in ("batches/night-0003.json", "facts/pre-0003.jsonl.gz", "facts/night-0003.jsonl.gz"):
        if (reference / name).read_bytes() != (resumed / name).read_bytes():
            raise ValueError(f"Third-night replay recovery differs: {name}")
    def third_night(path):
        with path.open() as f:
            return [r for r in csv.DictReader(f) if r["night"] == "3"]
    steps = third_night(reference / "steps-from-0001.csv")
    if len(steps) != 38 or steps != third_night(resumed / "steps-from-0003.csv"):
        raise ValueError("Recovered mixed updates differ in loss or gradient norm")
    a, b = [read(p / "records.json")[3] for p in (reference, resumed)]
    for key in ("eval", "sameday", "midday", "date_holdout", "losses", "standard_replay"):
        if a[key] != b[key]:
            raise ValueError(f"Recovered third-night measurement differs: {key}")
    write_receipt(OUT / "restart.json", {"identical_updates": len(steps), "night": 3, "seed": 1,
                  "fraction_ppm": 2000, "identical_factual_scores": 160, "identical_evaluation_banks": len(a["eval"])})


def choose(root=STUDY, output=OUT):
    """Use the final held-out loss on all fourteen dates with the same weight per source and seed."""
    manifest = read(root / "inputs/pilot/stream.json")
    expected = {s: sum(day[s]["holdout"] for day in manifest["volume"].values())
                for s in manifest["sources"]}
    rows = []
    for ppm in FRACTIONS:
        for seed in SEEDS:
            folder = root / "runs/standard-pilot" / f"seed-{seed}" / condition(ppm)
            if not (folder / "complete.json").is_file():
                raise ValueError(f"Incomplete pilot condition: {folder}")
            path = folder / "records.json"
            records = read(path)
            scores = records[-1]["all_dates_holdout"]
            if (len(records) != 15 or {s: row["windows"] for s, row in scores.items()} != expected
                    or sum(expected.values()) != 448):
                raise ValueError(f"Incomplete validation measurements: {path}")
            rows.append({"ppm": ppm, "seed": seed, "sources": scores,
                         "score": mean(r["ce"] for r in scores.values()),
                         "records_sha256": sha256(path.read_bytes()).hexdigest()})
    means = {ppm: mean(r["score"] for r in rows if r["ppm"] == ppm) for ppm in FRACTIONS}
    winner = min(FRACTIONS, key=lambda ppm: (means[ppm], ppm))
    decision = {"date_range": ["2023-12-01", "2023-12-14"], "fraction_ppm": winner,
                "metric": "mean endpoint held-out nats/token, equal sources then seeds",
                "tie_break": "smaller fraction", "trials": rows,
                "stream_sha256": sha256((root / "inputs/pilot/stream.json").read_bytes()).hexdigest()}
    path = output / "selection.json"
    output.mkdir(exist_ok=True, parents=True)
    if path.exists():
        saved = read(path)
        saved.pop("locked_at_utc")
        if saved != decision:
            raise ValueError("The saved pilot selection no longer matches its inputs")
    else:
        write_receipt(path, {**decision, "locked_at_utc": datetime.now(timezone.utc).isoformat()})
    print(f"Pilot means {means}. Locked {winner} ppm.", flush=True)
    return winner


def campaign():
    OUT.mkdir(parents=True, exist_ok=True)
    trials = {(condition(ppm), seed): ppm for ppm in FRACTIONS for seed in SEEDS}
    def pilot_command(name, seed, gpu):
        return [str(WORKER), "pilot", ARM, str(seed), gpu, "--replay-ppm", str(trials[name, seed])]
    def official(stream, ppm):
        run_fits(f"standard-{stream}", [(ARM, s) for s in SEEDS],
                 lambda arm, seed, gpu: [str(WORKER), stream, arm, str(seed), gpu, "--replay-ppm", str(ppm)])
    with ThreadPoolExecutor(max_workers=2) as pool:
        pilot = pool.submit(run_fits, "standard-pilot", list(trials), pilot_command)
        recovery = pool.submit(run_fits, "standard-restart", [(condition(2000), 1)],
                               lambda name, seed, gpu: [str(HERE), "restart", gpu])
        pilot.result()
        recovery.result()
    verify_restart()
    ppm = choose()
    with ThreadPoolExecutor(max_workers=3) as pool:
        fits = [pool.submit(official, stream, ppm) for stream in ("core", "dated")]
        caps = pool.submit(run_queue, "capabilities", "standard-dated",
                           [("standard-dated", s, ARM, n) for n in range(30, 181, 30) for s in SEEDS])
        for fit in fits:
            fit.result()
        caps.result()
    print("Completed four standard replay controls and twelve milestone evaluations.", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "restart":
        restart()
    else:
        campaign()

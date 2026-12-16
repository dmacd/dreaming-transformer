"""Write native probe shards, resuming each worker's evidence journal after an interruption."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import sys
import time
import traceback

from balance import validate_balance
from dated_questions import file_hash, partition, merge
from dispatch import STUDY
from olmo7_campaign import ROOT, PHASE1, read, reserve, run_container
from measure import PHASE0


def retry(fn, *args):
    for attempt in range(4):
        try:
            return fn(*args)
        except Exception:
            traceback.print_exc()
            if attempt == 3:
                raise
            time.sleep(10 * (attempt + 1))


def write_shard(root, folder, prior):
    if (folder / "probes.json").exists():
        return
    scale = "355m" if root == STUDY else "7b"
    mounts = [(folder, "/period", False)]
    cmd = ["python", "-Bu", "/work/scripts/exp345/questions.py", "/period"]
    stable_prior = folder / "verified-prior"
    if (stable_prior / "probes.json").is_file():
        prior = stable_prior
    elif prior:
        # Reuse a question only if the exact cited text is inside the native window.
        # Match shard to shard to avoid waiting for other dates.
        for _ in range(24):
            if (prior / "probes.json").exists():
                # A review may replace the producer's bank while this job waits for a GPU.
                # Link the three validated files before mounting them into the writer.
                try:
                    with TemporaryDirectory(dir=folder) as tmp:
                        snapshot = Path(tmp) / "verified-prior"
                        snapshot.mkdir()
                        for name in ("probes.json", "stream.json", "probes.jsonl.gz"):
                            os.link(prior / name, snapshot / name)
                        receipt = read(snapshot / "probes.json")
                        if (file_hash(snapshot / "stream.json") == receipt["stream_sha256"]
                                and file_hash(snapshot / "probes.jsonl.gz") == receipt["sha256"]):
                            snapshot.rename(stable_prior)
                            prior = stable_prior
                            break
                except FileNotFoundError:
                    pass
            time.sleep(5)
        else:
            prior = None
    if prior:
        mounts.append((prior, "/prior", True))
        cmd.extend(["--prior-bank", "/prior"])
    with reserve(1) as cards:
        task = f"writer-{scale}-{folder.name}"
        print(task, "on", cards, flush=True)
        run_container(task, folder, cmd, mounts, cards=cards, evaluation=True, memory="40g",
                      cache=(PHASE0 if root == STUDY else PHASE1) / "cache")


def bank(scale, period):
    root = STUDY if scale == "355m" else ROOT
    stream = root / "inputs" / period
    while not (stream / "corpus-audit.json").exists():
        time.sleep(5)
    validate_balance(read(stream / "stream.json"))
    if period == "dated":
        gate = root / "results/pilot/gate.json"
        estimate = root / "results/pilot" / ("projected-cost.json" if scale == "355m" else "projected-cost-7b.json")
        while not gate.exists() or not estimate.exists():
            time.sleep(10)
        if not read(gate)["passed"]:
            raise ValueError("The acquisition pilot must pass before official probe generation")
    if not (stream / "scope-review.json").exists():
        shards = partition(root, 1 if period == "pilot" else 6, period)
        todo = merge(stream, shards) if (stream / "probes.json").exists() else shards
        while todo:
            with ThreadPoolExecutor(8) as pool:
                order = sorted(todo, key=lambda f: (not (STUDY / "inputs" / f.name / "probes.json").exists(), f.name))
                jobs = [pool.submit(retry, write_shard, root, f,
                                    STUDY / "inputs" / f.name if scale == "7b" else None)
                        for f in order]
                errors = [j.exception() for j in as_completed(jobs) if j.exception()]
                if errors:
                    raise RuntimeError(f"Unfinished {scale} {period} writers") from errors[0]
            todo = merge(stream, shards)
        from olmo7_campaign import write
        write(stream / "scope-review.json", {
            "probe_sha256": read(stream / "probes.json")["sha256"],
            "scope": "No exact duplicate stems, local line numbers or unqualified references to the source. Model entailment and answer checks on every question.",
            "exclusions": {f.name: read(f / "probe-exclusions.json")["excluded"]
                           for f in shards if (f / "probe-exclusions.json").exists()},
        })
    if read(stream / "scope-review.json")["probe_sha256"] != read(stream / "probes.json")["sha256"]:
        raise ValueError("Changed questions after review")
    if not (stream / "probe-audit.json").exists():
        run_container(f"audit-{scale}-{period}", root / f"control/{period}-audit",
                      ["python", "-Bu", "/work/scripts/exp345/audit.py", f"/inputs/{period}"],
                      [(root / "inputs", "/inputs", False)], cpus=6, memory="70g",
                      cache=(PHASE0 if root == STUDY else PHASE1) / "cache")
    result = read(stream / "probe-audit.json")
    if result["verified_answers"] != (560 if period == "pilot" else 7200):
        raise ValueError("Incomplete balanced factual bank")
    print("Audited", scale, period, result["verified_answers"], flush=True)


if __name__ == "__main__":
    bank(*sys.argv[1:])

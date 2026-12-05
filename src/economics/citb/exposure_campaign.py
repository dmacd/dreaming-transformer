"""Run the six previously frozen policies with a nested 500-example training bank on 38 tasks."""

import fcntl
from pathlib import Path
import shutil
from time import time

from .campaign import record_release
from .continuation_campaign import cluster_workers, stage_done
from .files import ROOT, digest, file_hash, read, save


def initialize_inputs(pilot, previous):
    """Copy immutable dependencies once, including the original warm checkpoint and sample assignments."""
    if ROOT in (pilot, previous):
        raise ValueError("Choose a fresh output directory for the larger exposure")
    manifest = read(previous / "data-manifest.json")
    protocol = {**manifest["config"], "train_rows": 500, "id": "citb-124m-38-up-to-500-v1"}
    if manifest["config"]["train_rows"] != 100 or read(previous / "complete.json")["horizons"] != [38]:
        raise ValueError("The source must be the completed 100-example, 38-task study")
    if (ROOT / "protocol.json").exists() and read(ROOT / "protocol.json") != protocol:
        raise ValueError("Another experiment occupies this output directory")
    save(ROOT / "protocol.json", protocol)
    warm = read(previous / "warm/done.json")
    parent = ROOT / "parent"
    if not (parent / "import.json").exists():
        for source, target, members in (
            (
                previous,
                parent,
                (
                    "bank.json.gz",
                    "data-manifest.json",
                    "complete.json",
                    "optimizer-selection.json",
                    "continuation-registration.json",
                    "release-provenance.json",
                    "baseline/38-dev.json.gz",
                    "baseline/38-test.json.gz",
                ),
            ),
            (
                previous,
                ROOT,
                ("rates.json", "scorer-source.json", "warm/done.json", "warm/" + warm["weights"]),
            ),
        ):
            for name in members:
                dest = target / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / name, dest)
        for name in ("inputs", "packages"):
            shutil.copytree(pilot / name, ROOT / name, dirs_exist_ok=True)
        if (
            file_hash(ROOT / "warm" / warm["weights"])
            != read(parent / "release-provenance.json")["warm_checkpoint_sha256"]
        ):
            raise ValueError("Warm checkpoint differs from the original")
        if file_hash(pilot / "bank.json.gz") != file_hash(parent / "bank.json.gz"):
            raise ValueError("The pilot and extension used different sample banks")
        save(
            parent / "import.json",
            dict(
                parent=str(previous),
                pilot=str(pilot),
                previous_signature=warm["signature"],
                baseline_sha256={k: file_hash(parent / f"baseline/38-{k}.json.gz") for k in ("dev", "test")},
            ),
        )
    elif read(parent / "import.json")["parent"] != str(previous) or read(parent / "import.json")[
        "pilot"
    ] != str(pilot):
        raise ValueError("Resume requires the same source runs")
    return protocol, warm


def freeze(protocol, warm):
    """Bind the new data and the inherited optimizer and practice settings before scoring."""
    data = read(ROOT / "data-manifest.json")
    parent = ROOT / "parent"
    previous = read(parent / "complete.json")
    selection = read(parent / "optimizer-selection.json")
    if (
        previous["optimizer"] != selection["selected"]
        or selection["registration"] != previous["registration"]
        or previous["registration"] != digest(read(parent / "continuation-registration.json"))
        or warm["signature"] != previous["signature"]
        or data["config"] != protocol
    ):
        raise ValueError("The original decision or data assignment does not match the registered comparison")
    bank_hash = data["bank_hash"]
    spec = dict(
        signature=digest([protocol, bank_hash]),
        bank_hash=bank_hash,
        parent_bank_hash=data["exposure"]["parent_bank_hash"],
        parent_signature=previous["signature"],
        optimizer=selection["selected"],
        parent_optimizer_sha256=file_hash(parent / "optimizer-selection.json"),
        shared_warm_weights_sha256=read(parent / "release-provenance.json")["warm_checkpoint_sha256"],
        replay_and_extra_ratios=read(ROOT / "rates.json")["ratios"],
        source_rates_sha256=file_hash(ROOT / "rates.json"),
        horizons=[38],
        settings=protocol,
        endpoint_selection="Within each family, use the highest mean expanded final score over confirmation orders 2 and 3; exact ties take the lower dose.",
        panels="Every original primary, expanded and external panel and all original training rows are fixed.",
    )
    path = ROOT / "exposure-registration.json"
    if path.exists() and read(path) != spec:
        raise ValueError("The exposure registration changed on resume")
    if not path.exists():
        save(path, spec)
    if not (ROOT / "frozen.json").exists():
        save(
            ROOT / "frozen.json",
            dict(
                signature=spec["signature"],
                registration=digest(spec),
                epoch=time(),
                optimizer=spec["optimizer"],
                protocol=protocol,
            ),
        )
    return spec


def forecast(previous, warm, policies):
    """Project learning and decoding time from the timed first lessons and the previous full stream."""
    first = {}
    for p in policies:
        folder = ROOT / "trajectories/38/1" / p
        r = read(folder / "stage-01.json.gz")
        first[p] = dict(
            learning=r["update_seconds"],
            audit=r["audit_seconds"],
            complete_task_wall=read(folder / "progress.json")["wall_seconds"],
            incoming_tokens=r["trace"]["incoming_tokens"],
        )
    new = read(ROOT / "data-manifest.json")
    old = read(previous / "data-manifest.json")

    def tokens(data):
        return {
            r["task"]: r["input_tokens"] + r["answer_tokens"]
            for r in data["truncation"]
            if r["role"] == "train"
        }

    new_tokens, old_tokens = tokens(new), tokens(old)
    learn, audit = 0.0, 0.0
    for f in (previous / "trajectories/38").glob("*/*/stage-*.json.gz"):
        r = read(f)
        learn += r["update_seconds"] * new_tokens[r["task"]] / old_tokens[r["task"]]
        audit += r["audit_seconds"]
    save(
        ROOT / "forecast-38.json",
        dict(
            shared_warm_history=warm["history"],
            first_long_task=first,
            projected_trajectory_learning_gpu_hours=learn / 3600,
            projected_trajectory_audit_gpu_hours=audit / 3600,
            basis="Scale each of the previous 684 measured lessons by its own change in incoming tokens. Keep its observed decoding bill. Learning and audits exclude checkpoint, worker startup and isolated specialists.",
        ),
    )


def forecast_references(previous):
    """Price the isolated specialists before they run, using their measured lower-cap costs."""
    dest = ROOT / "reference-forecast.json"
    if dest.exists():
        return
    if any((ROOT / "references/38").glob("*/*.json.gz")):
        raise ValueError("The isolated-reference forecast must precede specialist scoring")

    def training_tokens(root):
        return {
            r["task"]: r["input_tokens"] + r["answer_tokens"]
            for r in read(root / "data-manifest.json")["truncation"]
            if r["role"] == "train"
        }

    original, expanded = training_tokens(previous), training_tokens(ROOT)
    refs = [read(p) for p in (previous / "references/38").glob("*/*.json.gz")]
    if len(refs) != 114:
        raise ValueError("The preceding 38-task experiment is missing isolated specialists")
    sec = sum(
        r["training_seconds"] * expanded[r["task"]] / original[r["task"]]
        + r["seconds"]
        - r["training_seconds"]
        for r in refs
    )
    save(
        dest,
        dict(
            created_epoch=time(),
            prior_task_order_pairs=len(refs),
            projected_gpu_hours=sec / 3600,
            prior_measured_gpu_hours=sum(r["seconds"] for r in refs) / 3600,
            basis="Scale each specialist's training seconds by its task's change in incoming tokens; hold the other observed time and the original epoch counts fixed. Development early stopping can change actual epochs.",
        ),
    )


def run(pilot, previous):
    """Resume the larger-exposure study through full-stream scoring and specialist verification."""
    release = Path(__file__).resolve().parents[3]
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "exposure.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol, warm = initialize_inputs(pilot, previous)
        call, pool = cluster_workers(release, pilot / "jobs")
        record_release(release, warm)
        if not (ROOT / "data-manifest.json").exists():
            call("cpu", "expand-bank")
        spec = freeze(protocol, warm)
        if not (ROOT / "preflight.json").exists():
            call(0, "preflight")
        policies = protocol["policies"]

        def folder(o, p):
            return ROOT / f"trajectories/38/{o}" / p

        jobs = [
            ("baseline", 38, o)
            for o, part in ((1, "dev"), (2, "test"))
            if not (ROOT / f"baseline/38-{part}.json.gz").exists()
        ]
        jobs += [("trajectory", 38, 1, p, 1) for p in policies if not stage_done(folder(1, p), 1)]
        if jobs:
            pool(jobs)
        for part in ("dev", "test"):
            member = f"baseline/38-{part}.json.gz"
            if read(ROOT / member)["predictions"] != read(ROOT / "parent" / member)["predictions"]:
                raise ValueError(f"Warm model or audit panel changed for {part}")
        if not (ROOT / "forecast-38.json").exists():
            forecast(previous, warm, policies)
        forecast_references(previous)
        probes = ("dream-full", "replay-full")
        jobs = [
            ("exposure-restart", p) for p in probes if not (ROOT / "full-restarts" / (p + ".json")).exists()
        ]
        jobs += [("trajectory", 38, 1, p, 2) for p in probes if not stage_done(folder(1, p), 2)]
        if jobs:
            pool(jobs)
        for p in probes:
            r = read(folder(1, p) / "stage-02.json.gz")
            hashes = read(ROOT / "full-restarts" / (p + ".json"))["hashes"]
            check = dict(
                trace=digest(r["trace"]),
                predictions=digest(r["predictions"]),
                objectives=digest([e["loss"] for e in r["events"] if "loss" in e]),
            )
            if any(hashes[k] != v for k, v in check.items()):
                raise ValueError(f"Restored {p} differs from the recorded second lesson")

        jobs = [
            ("trajectory", 38, o, p, 38)
            for p in (
                "dream-full",
                "replay-full",
                "extra-current",
                "dream-quarter",
                "replay-quarter",
                "sequential",
            )
            for o in (1, 2, 3)
            if not stage_done(folder(o, p), 38)
        ]
        bank = read(ROOT / "bank.json.gz")
        for o in (1, 2, 3):
            tasks = bank["orders"]["38"][str(o)]
            for shard in range(4):
                if any(
                    not (ROOT / k / "38" / str(o) / (t + ".json.gz")).exists()
                    for t in tasks[shard::4]
                    for k in ("references", "references-three-pass")
                ):
                    jobs.append(("reference", 38, o, shard, 4))
        if jobs:
            pool(jobs)
        for o in (1, 2, 3):
            if not all(stage_done(folder(o, p), 38) for p in policies):
                raise RuntimeError("A committed trajectory is missing")
            if not (ROOT / f"analysis/38-{o}.json").exists():
                call("cpu", "analyze", 38, o)
        if not (ROOT / "generation-batch-check.json").exists():
            call(0, "audit-batching", 38)
        if not (ROOT / "complete.json").exists():
            save(
                ROOT / "complete.json",
                dict(
                    signature=spec["signature"],
                    horizons=[38],
                    optimizer=spec["optimizer"],
                    registration=digest(spec),
                    warmup_source_signature=spec["parent_signature"],
                    first_forecast="forecast-38.json",
                    completed_epoch=time(),
                ),
            )
        print("Completed all 684 lessons on the enlarged training bank.", flush=True)

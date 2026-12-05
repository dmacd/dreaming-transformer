"""Complete all released 38-task orders after the signed optimizer decision."""

from pathlib import Path
from time import time

from .continuation import registration, selected_setting
from .continuation_campaign import stage_done
from .files import ROOT, digest, file_hash, read, save


def run_long(pool, call):
    spec = registration()
    code = Path(__file__).resolve().parent
    provenance = {
        n: file_hash(code / n)
        for n in (
            "continuation.json",
            "continuation.py",
            "momentum_analysis.py",
            "long_stream.py",
            "worker.py",
            "training.py",
            "policy.py",
        )
    }
    original_code = read(ROOT / "release-provenance.json")["source_sha256"]
    if any(
        provenance[n] != original_code["src/economics/citb/" + n]
        for n in ("training.py", "policy.py", "worker.py")
    ):
        raise ValueError("Training source changed between the 19-task and 38-task phases")
    stamp = ROOT / "selection-source.json"
    if stamp.exists() and read(stamp) != provenance:
        raise ValueError("Selection or long-stream source differs from its frozen version")
    if not stamp.exists():
        save(stamp, provenance)
    if not (ROOT / "optimizer-selection.json").exists():
        call("cpu", "select-momentum")
    setting = selected_setting()
    orders, policies = spec["long_orders"], spec["long_policies"]

    def folder(order, policy):
        return ROOT / "trajectories" / "38" / str(order) / policy

    if not (ROOT / "forecast-38.json").exists():
        jobs = [("trajectory", 38, 1, p, 1) for p in policies if not stage_done(folder(1, p), 1)]
        if not (ROOT / "baseline/38-dev.json.gz").exists():
            jobs.append(("baseline", 38, 1))
        if jobs:
            pool(jobs)
        first = {p: read(folder(1, p) / "stage-01.json.gz") for p in policies}
        wall = {p: read(folder(1, p) / "progress.json")["wall_seconds"] for p in policies}
        long_timing = {
            p: dict(update=r["update_seconds"], audit=r["audit_seconds"], wall=wall[p])
            for p, r in first.items()
        }
        short = sum(
            read(f)["update_seconds"] + read(f)["audit_seconds"]
            for f in (ROOT / "trajectories/19").glob("*/*/stage-*.json.gz")
        )
        ref = sum(read(f)["seconds"] for f in (ROOT / "references/19").glob("*/*.json.gz"))
        save(
            ROOT / "forecast-38.json",
            dict(
                optimizer=setting,
                shared_warm_history=read(ROOT / "warm/done.json")["history"],
                first_long_task=long_timing,
                projected_trajectory_gpu_hours_from_long_first_task=sum(wall.values()) * 38 * 3 / 3600,
                projected_trajectory_range_from_complete_short_gpu_hours=[2 * short / 3600, 4 * short / 3600],
                projected_reference_gpu_hours=2 * ref / 3600,
                basis="Long first task includes decoding and checkpoint I/O. The short-history range scales observed learning and audits for twice the tasks and up to twice the prompts per audit.",
            ),
        )

    # Complete development before scoring the two confirmation orders.
    for group in ([1], [2, 3]):
        jobs = []
        for p in (
            "dream-full",
            "replay-full",
            "extra-current",
            "dream-quarter",
            "replay-quarter",
            "sequential",
        ):
            jobs.extend(("trajectory", 38, o, p, 38) for o in group if not stage_done(folder(o, p), 38))
        for o in group:
            tasks = read(ROOT / "bank.json.gz")["orders"]["38"][str(o)]
            for shard in range(4):
                assigned = tasks[shard::4]
                if any(
                    not (ROOT / k / "38" / str(o) / (t + ".json.gz")).exists()
                    for t in assigned
                    for k in ("references", "references-three-pass")
                ):
                    jobs.append(("reference", 38, o, shard, 4))
        split = "dev" if group == [1] else "test"
        if not (ROOT / "baseline" / f"38-{split}.json.gz").exists():
            jobs.insert(0, ("baseline", 38, group[0]))
        if jobs:
            pool(jobs)
        for o in group:
            if not (ROOT / "analysis" / f"38-{o}.json").exists():
                call("cpu", "analyze", 38, o)
    for o in orders:
        if not all(stage_done(folder(o, p), 38) for p in policies):
            raise RuntimeError("Missing committed 38-task endpoint")
        for k in ("references", "references-three-pass"):
            if len(list((ROOT / k / "38" / str(o)).glob("*.json.gz"))) != 38:
                raise RuntimeError("Incomplete isolated references")
    save(
        ROOT / "complete.json",
        dict(
            signature=spec["pilot_signature"],
            horizons=[38],
            optimizer=setting,
            registration=digest(spec),
            original_pilot_gate=read(ROOT / "development-gate.json"),
            completed_epoch=time(),
        ),
    )
    print("Completed 18 long trajectories and 114 pairs of isolated references", flush=True)

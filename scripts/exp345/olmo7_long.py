"""Run the gated 180-day OLMo replication and match the two new controls to its measured costs."""

from concurrent.futures import ThreadPoolExecutor
import fcntl
import gzip
import json
from statistics import linear_regression, mean, median
import sys

from olmo7_campaign import (
    INPUTS,
    MODEL,
    ORIGINAL,
    RATE,
    REVISION,
    ROOT,
    SEEDS,
    capability,
    fit,
    measured_fit_memory,
    read,
    reserve,
    run_container,
    write,
)
from olmo7_stages import DREAM, EVENING, PLAIN, ROLLING, long_inputs
from standard_campaign import FRACTIONS
from olmo7_storage import archive_snapshot, materialized
from olmo7_cold import ensure_room
from verify_delivery import file_digest

NIGHTS = tuple(range(30, 181, 30))
BUDGET = ROOT / "results/matched-budget.json"


def attempts(fit_dir):
    path = fit_dir / "attempts.jsonl"
    return (
        [json.loads(s) for s in path.read_text().splitlines()] if path.is_file() else []
    )


def mixed_counts(history):
    # One global mixed forward can take 17 passages, including at most 16 historical.
    return max(1, (16 + history + 16) // 17, (history + 15) // 16)


def replay_work(ppm):
    old = [(n * ppm + 999_999) // 1_000_000 for n in range(0, 180 * 608, 16)]
    return sum(map(mixed_counts, old)), sum(old), old[-1]


def forecast_long(standard):
    """Price the upcoming sequence from native pilot timings before exposing a production learner."""
    pilot = read(ROOT / "results/pilot/projected-cost-7b.json")
    factual = sum(pilot["factual_gpu_hours_for_one_8_rank_fit"].values())
    x, y, overhead = [], [], []
    for seed in SEEDS:
        for ppm in FRACTIONS:
            f = ROOT / f"runs/standard-pilot/seed-{seed}/standard_replay-{ppm}ppm"
            records = read(f / "records.json")[1:]
            text = [r["day"]["t_text"] for r in records]
            x.extend(r["standard_replay"]["physical_batches"] for r in records)
            y.extend(text)
            # Use the non-text part of actual night timings; it includes nightly diagnostics.
            overhead.extend(
                r["seconds_total"] - t for r, t in zip(records, text, strict=True)
            )
    slope, intercept = linear_regression(x, y)
    native_replay = (
        (replay_work(standard)[0] * slope + 180 * (intercept + mean(overhead)))
        * 8
        / 3600
    )
    reference = pilot["old_38day_times_extrapolated_gpu_hours_per_seed"]
    predicted = {
        arm: [v + factual for v in by_seed] for arm, by_seed in reference.items()
    }
    predicted["standard_replay"] = [native_replay + factual] * 2
    predicted["compute_replay"] = predicted[DREAM]
    predicted["pooled_iid_upper_budget"] = predicted[DREAM]
    keys = ("hellaswag", "pubmedqa", "humaneval")
    stamps = (ROOT / "results/capabilities/core").glob("seed-*/*/night-*/complete.json")
    observations = [
        sum(read(s.parent / (k + ".json"))["seconds"] for k in keys) / 3600
        for s in stamps
    ]
    native_storage = read(ROOT / "results/snapshot-storage.json")
    forecast = {
        "per_method_estimated_L40S_gpu_hours_by_seed": predicted,
        "total_training_and_in_fit_measurements_upper_estimate": sum(
            sum(v) for v in predicted.values()
        ),
        "calibration": "Dreaming/ordinary/evening/rolling use original 38-day allocations and native measured factual throughput. Selected mixed replay extrapolates December's measured mixed-forward costs. Both additional controls receive same-seed dreaming allocations. IID may stop early.",
        "measured_factual_scoring_gpu_hours_per_180_day_online_fit": factual,
        "official_probe_generation_estimated_gpu_hours": pilot[
            "official_probe_generator_gpu_hours_estimate"
        ],
        "postfit_three_benchmark_gpu_hours_per_checkpoint_median": median(observations),
        "postfit_benchmark_checkpoints": {"online": 72, "pooled_upper": 14},
        "postfit_benchmark_gpu_hours_upper_estimate": 86 * median(observations),
        "benchmark_scope": "Three benchmark evaluator timers; model startup, isolation and final daily test are measured separately.",
        "one_real_7b_checkpoint_storage": native_storage,
        "estimated_milestone_archive_bytes_if_matching_the_first_test": 86
        * native_storage["archived_bytes"],
    }
    path = ROOT / "results/pilot/official-cost-forecast.json"
    if path.is_file() and read(path) != forecast:
        raise ValueError("The published official compute forecast has different inputs")
    write(path, forecast)


def higher_fraction(selected, goal, predict):
    lo, hi = selected, min(1_000_000, 2 * selected)
    if predict(lo) >= goal:
        return (
            None,
            "The selected fraction already reaches or exceeds the dreaming allocation.",
        )
    while hi < 1_000_000 and predict(hi) < goal:
        hi = min(1_000_000, hi * 2)
    if predict(hi) < goal:
        return None, "Even the entire historical archive falls below the allocation."
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if predict(mid) < goal:
            lo = mid
        else:
            hi = mid
    ppm = min((lo, hi), key=lambda n: abs(predict(n) - goal))
    if ppm == selected:
        return None, "The timing resolution does not support a higher matched fraction."
    return ppm, None


def lock_budget():
    return calibrate_budget(ROOT, BUDGET, 8, MODEL, REVISION, RATE)


def calibrate_budget(root, destination, cards, model, revision, rate):
    """Fit only to this stream, with the per-rank computation units measured by each runtime."""
    path = root / "results/standard-replay/selection.json"
    selected = read(path)["fraction_ppm"]
    files = [path]
    target, active, extra, x, y = {}, {}, [], [], []
    timers = ["t_text", "t_dreams", "t_gen", "t_targets", "t_writer"]
    if cards == 1:
        from matched_budget import projected_rows
        measure = projected_rows
    else:
        measure = replay_work
    for seed in SEEDS:
        dream = root / f"runs/dated/seed-{seed}/{DREAM}"
        replay = root / f"runs/standard-dated/seed-{seed}/standard_replay"
        if not all((d / "complete.json").is_file() for d in (dream, replay)):
            raise ValueError(
                "Whole-sequence calibration requires both same-seed dreamers and both selected replay fits"
            )
        target[seed] = sum(a["seconds"] * cards / 3600 for a in attempts(dream))
        dr = read(dream / "records.json")[1:]
        active[seed] = sum(r["day"][k] for r in dr for k in timers)
        records = read(replay / "records.json")[1:]
        if len(dr) != 180 or len(records) != 180:
            raise ValueError("Calibration needs all 180 completed nights")
        batches = [r["standard_replay"]["physical_batches"] for r in records]
        work = [r["day"]["t_text"] for r in records]
        if sum(batches) != replay_work(selected)[0]:
            raise ValueError("Predicted mixed forwards differ from the traced run")
        if cards == 1:
            batches = [r["standard_replay"]["fresh_computations"] + r["standard_replay"]["history_computations"]
                       for r in records]
            if sum(batches) != measure(selected)[0]:
                raise ValueError("Single-GPU physical window count differs from the trace")
        extra.append(sum(a["seconds"] for a in attempts(replay)) - sum(work))
        x.extend(batches)
        y.extend(work)
        files.extend(
            p / name
            for p in (dream, replay)
            for name in ("attempts.jsonl", "records.json")
        )
    slope, intercept = linear_regression(x, y)

    def predict(ppm):
        return cards * (mean(extra) + 180 * intercept + slope * measure(ppm)[0]) / 3600

    ppm, reason = (
        higher_fraction(selected, mean(target.values()), predict)
        if slope > 0
        else (
            None,
            "The native timing traces do not identify a positive marginal replay cost.",
        )
    )
    micro, historical, final = (
        replay_work(ppm) if ppm is not None else (None, None, None)
    )
    budget = {
        "model": model,
        "revision": revision,
        "gpu_count_per_fit": cards,
        "whole_fit_hours": target,
        "dream_learning_seconds": active,
        "whole_fit_relative_tolerance": 0.02,
        "replay": {
            "ppm": ppm,
            "pilot_ppm": selected,
            "predicted_gpu_hours": predict(ppm) if ppm is not None else None,
            "selected_fraction_gpu_hours": predict(selected),
            "unavailable_reason": reason,
            "historical_draws": historical,
            "final_update_historical": final,
            "mixed_forwards": micro,
            "optimizer_updates": 6840,
            "fresh_passages": 109440,
            "text_seconds_per_forward": slope,
            "text_seconds_intercept_per_night": intercept,
            "other_wall_seconds_per_fit": extra,
            "calibration": "Regress text-update seconds on mixed forward passes for the 360 native replay nights; add observed non-text allocation.",
        },
        "iid": {
            "batch_size": 16,
            "lr": rate,
            "validation_every_updates": 3420,
            "criterion": "equal-weight monthly source losses; two consecutive checks above the best; restore the minimum",
            "primary_budget": "same-seed whole fit, including recovery, validation and export",
        },
        "inputs_sha256": {str(p.relative_to(root)): file_digest(p) for p in files},
    }
    if cards == 1:
        replay = budget["replay"]
        replay["calibration"] = "Fit text seconds to the number of physical rows in the 360 measured mixed nights. Include mean observed non-text time."
        replay["seconds_per_physical_window"] = replay.pop("text_seconds_per_forward")
        replay["physical_window_presentations"] = measure(ppm)[0] if ppm else None
    if destination.is_file() and read(destination) != json.loads(json.dumps(budget)):
        raise ValueError("Existing allocation differs from the verified timing inputs")
    write(destination, budget)
    return ppm


def fit_iid(seed):
    folder = ROOT / f"runs/matched-dated/seed-{seed}/pooled_iid"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (folder / "complete.json").is_file():
            return
        with reserve(8, measured_fit_memory("pooled_iid")) as cards:
            target = folder.relative_to(ROOT)
            recovery = ROOT / "scratch" / ("recovery-" + "-".join(cards))
            recovery.mkdir(parents=True, exist_ok=True)
            owner = recovery / "fit.json"
            if owner.exists():
                previous = ROOT / read(owner)["path"]
                if previous != folder and not (previous / "complete.json").is_file():
                    raise ValueError(f"Recovery is still in use by {previous}")
            write(owner, {"path": str(target)})
            command = [
                "torchrun",
                "--nnodes=1",
                "--nproc-per-node=8",
                "--rdzv-backend=static",
                "--master-addr=127.0.0.1",
                "--master-port=29500",
                "/work/scripts/exp345/pooled_iid.py",
                "--seed",
                str(seed),
                "--output",
                f"/study/{target}",
                "--data",
                "/core",
                "--stream",
                "/dated",
                "--recovery",
                "/recovery",
                "--budget",
                "/study/results/matched-budget.json",
                "--whole-allocation",
                "--prior-seconds",
                str(sum(a["seconds"] for a in attempts(folder))),
            ]
            run_container(
                f"fit-pooled-{seed}",
                folder,
                command,
                [
                    (ROOT, "/study", False),
                    (ORIGINAL / "data", "/core", True),
                    (INPUTS / "dated", "/dated", True),
                    (recovery, "/recovery", False),
                ],
                cards=cards,
                cpus=32,
                memory="280g",
            )
        selected = read(folder / "selection.json")
        if selected["reason"] not in ("validation", "allocation_budget"):
            raise ValueError("Unexpected pooled stopping point")
        write(
            folder / "complete.json",
            {"slot": selected["selected_index"], "stop": selected["reason"]},
        )


def heldout(fit_dir, slot):
    folder = ROOT / "results/endpoint-holdout" / fit_dir.parent.name / fit_dir.name
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / "complete.json"
    if receipt.exists():
        return receipt
    with materialized(fit_dir, slot) as weights, reserve(1) as cards:
        run_container(
            f"holdout-{fit_dir.parent.name}-{fit_dir.name}",
            folder,
            ["python", "-u", "/work/scripts/exp345/endpoint_holdout.py", "score"],
            [
                (weights, "/weights", True),
                (INPUTS / "dated", "/dated", True),
                (folder, "/out", False),
            ],
            cards=cards,
            cpus=4,
            memory="40g",
        )
        with gzip.open(folder / "items.jsonl.gz", "rt") as lines:
            ids = [json.loads(line)["id"] for line in lines]
        if len(ids) != 5760 or len(set(ids)) != 5760:
            raise ValueError("Missing independent daily test windows")
        write(
            receipt,
            {
                "window_count": len(ids),
                "snapshot": weights.name,
                "slot": slot,
                "shard_sha256": {
                    p.name: file_digest(p) for p in weights.glob("*.safetensors")
                },
                "test_items_sha256": file_digest(folder / "items.jsonl.gz"),
            },
        )
    return receipt


def score_and_retain(group, arm, seed):
    folder = ROOT / f"runs/{group}/seed-{seed}/{arm}"
    slots = sorted(map(int, read(folder / "snapshots/index.json")))
    selected = (
        read(folder / "selection.json")["selected_index"]
        if arm == "pooled_iid"
        else 180
    )
    if (arm != "pooled_iid" and tuple(slots) != NIGHTS) or selected not in slots:
        raise ValueError(f"Incomplete official milestone set at {folder}")
    with ThreadPoolExecutor(8) as pool:
        endpoint = pool.submit(heldout, folder, selected)
        list(pool.map(capability, [(group, seed, arm, n) for n in slots]))
        endpoint.result()
    for slot in slots:
        evidence = (
            ROOT
            / f"results/capabilities/{group}/seed-{seed}/{arm}/night-{slot:04d}/complete.json"
        )
        archive_snapshot(folder, slot, evidence)


def official():
    gate = read(ROOT / "results/pilot/gate.json")
    if not gate["passed"]:
        write(
            ROOT / "results/dated-decision.json",
            {"status": "paused for probe review", "gate": gate},
        )
        return
    if (
        not (ROOT / "results/pilot/projected-cost-7b.json").exists()
        or not (ROOT / "results/pilot/restart-verification.json").exists()
        or not (ROOT / "results/standard-replay/restart-verification.json").exists()
    ):
        raise ValueError(
            "The measured cost forecast and verified three-night restart precede official training"
        )
    standard = read(ROOT / "results/standard-replay/selection.json")["fraction_ppm"]
    forecast_long(standard)
    long_inputs()
    for arm, group in [(DREAM, "dated"), ("standard_replay", "standard-dated")]:
        for seed in SEEDS:
            if not (ROOT / f"runs/{group}/seed-{seed}/{arm}/complete.json").exists():
                ensure_room(arm)
            fit(
                group,
                arm,
                seed,
                ppm=standard if arm == "standard_replay" else None,
                milestones=NIGHTS,
            )
            score_and_retain(group, arm, seed)
    calibrated = lock_budget()
    for arm, group in [
        (PLAIN, "dated"),
        (EVENING, "dated"),
        (ROLLING, "dated"),
        ("compute_replay", "matched-dated"),
        ("pooled_iid", "matched-dated"),
    ]:
        if arm == "compute_replay" and calibrated is None:
            write(ROOT / "results/compute-replay-decision.json", read(BUDGET)["replay"])
            continue
        for seed in SEEDS:
            if not (ROOT / f"runs/{group}/seed-{seed}/{arm}/complete.json").exists():
                ensure_room(arm)
            if arm == "pooled_iid":
                fit_iid(seed)
            else:
                fit(
                    group,
                    "standard_replay" if arm == "compute_replay" else arm,
                    seed,
                    ppm=calibrated if arm == "compute_replay" else None,
                    milestones=NIGHTS,
                )
            score_and_retain(group, arm, seed)
    observed = {}
    budget = read(BUDGET)
    for seed in SEEDS if calibrated is not None else ():
        work = ROOT / f"runs/matched-dated/seed-{seed}/compute_replay"
        hours = sum(a["gpu_hours"] for a in attempts(work))
        ratio = hours / budget["whole_fit_hours"][str(seed)]
        observed[seed] = {
            "gpu_hours": hours,
            "difference_percent": 100 * (ratio - 1),
            "within_tolerance": abs(ratio - 1)
            <= budget["whole_fit_relative_tolerance"],
        }
    write(ROOT / "results/dated-allocation-verification.json", observed)
    for group in ("dated", "standard-dated", "matched-dated"):
        for name, args in [
            ("facts", ["fact_results.py", "/study", group]),
            (
                "capabilities",
                ["capability_results.py", "/study", "/study/results/" + group, group],
            ),
        ]:
            if group == "matched-dated" and calibrated is None and name == "facts":
                (ROOT / "results" / group).mkdir(exist_ok=True)
                continue
            run_container(
                f"{name}-{group}",
                ROOT / "control/dated-summary",
                ["python", "-u", "/work/scripts/exp345/" + args[0], *args[1:]],
                [(ROOT, "/study", False), (INPUTS / "capabilities", "/study/inputs/capabilities", True)],
                cpus=4,
                memory="28g",
            )
    run_container(
        "all-method-factual-results",
        ROOT / "control/dated-summary",
        ["python", "-u", "/work/scripts/exp345/matched_results.py", "/study", "full"],
        [(ROOT, "/study", False)],
        cpus=4,
        memory="28g",
    )
    if calibrated is None:
        write(
            ROOT / "results/dated-decision.json",
            {
                "status": "all other results reported, higher replay fraction infeasible",
                "completed_other_fits": 12,
                "reason": budget["replay"]["unavailable_reason"],
            },
        )
        return
    write(
        ROOT / "results/dated-completed.json",
        {
            "chronological_fits": 12,
            "pooled_fits": 2,
            "seeds": list(SEEDS),
            "replay_budget_check": observed,
            "stream": file_digest(INPUTS / "dated/stream.json"),
            "facts": file_digest(INPUTS / "dated/probes.jsonl.gz"),
        },
    )


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "official":
        official()
    elif mode == "budget":
        lock_budget()
    else:
        raise ValueError(mode)

"""Advance the 7B comparisons in order, with actual validation gates and per-stage receipts."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from statistics import median
import sys

from core_results import verify_pair
from olmo7_campaign import (
    INPUTS,
    ORIGINAL,
    ROOT,
    SEEDS,
    capabilities,
    fit,
    inventory,
    prompts,
    questions,
    read,
    run_container,
    windows,
    write,
)
from standard_campaign import FRACTIONS, choose
from verify_delivery import file_digest

DREAM = "finetune_free"
PLAIN = "finetune_nodream"
EVENING = "day_whole_morning_evening_once"
ROLLING = "day_whole_ema_rolling"


def probe_pilot():
    if not (INPUTS / "pilot/corpus-audit.json").exists():
        windows("pilot")
    if not (INPUTS / "pilot/probe-audit.json").exists():
        questions("pilot")


def measure_core():
    if not (ROOT / "results/prompt-coverage.json").exists():
        prompts()
    capabilities()
    out = ROOT / "results/core"
    out.mkdir(exist_ok=True, parents=True)
    run_container(
        "summarize-core-capabilities",
        ROOT / "control/core-capability-summary",
        [
            "python",
            "-u",
            "/work/scripts/exp345/capability_results.py",
            "/study",
            "/study/results/core",
            "core",
        ],
        [(ROOT, "/study", False), (ORIGINAL, "/study/runs/core", True)],
        cpus=4,
        memory="16g",
    )


def price_pilot():
    run_container(
        "summarize-pilot",
        ROOT / "control/pilot-summary",
        ["python", "-u", "/work/scripts/exp345/fact_results.py", "/study", "pilot"],
        [(ROOT, "/study", False)],
        cpus=3,
        memory="12g",
    )
    gate = read(ROOT / "results/pilot/gate.json")
    samples = read(ROOT / f"runs/pilot/seed-0/{PLAIN}/scorer-timing.json")
    early, late = [median(r["seconds"]) for r in samples]
    nightly = sum(early + (late - early) * (n - 1) / 179 for n in range(1, 181))
    history = Counter()
    for r in read(ORIGINAL / "usage.json"):
        history[r["run"]] += 8 * r["seconds"] / 3600
    sources = {DREAM: DREAM, PLAIN: PLAIN, EVENING: EVENING, ROLLING: "day_whole_ema_2day"}
    reference = {
        a: [180 / 38 * history[f"seed-{s}/{original}"] for s in SEEDS] for a, original in sources.items()
    }
    pilot_fit_hours = [
        sum(
            json.loads(line)["gpu_hours"]
            for line in (ROOT / f"runs/pilot/seed-{s}/{PLAIN}/attempts.jsonl").read_text().splitlines()
        )
        for s in SEEDS
    ]
    estimate = {
        "model": "OLMo 2 7B",
        "gate_passed": gate["passed"],
        "pilot_fit_gpu_hours": pilot_fit_hours,
        "measurement": samples,
        "measured_questions_per_wall_second": {"40": 40 / early, "7200": 7200 / late},
        "old_38day_times_extrapolated_gpu_hours_per_seed": reference,
        "routine_estimate_scope": "Original 38-day allocations scaled by 180/38. Rolling uses the historical moving-teacher schedule as a proxy.",
        "active_online_fits": 12,
        "nightly_question_scores": 12 * 651600,
        "factual_gpu_hours_for_one_8_rank_fit": {
            "nightly": nightly * 8 / 3600,
            "pre": early * 180 * 8 / 3600,
            "base": late * 8 / 3600,
        },
        "allocation_controls": "Recalculate the replay fraction and pooled ceilings from completed 7B dreaming and mixed-replay allocations.",
        "official_probe_generator_gpu_hours_estimate": sum(
            json.loads(l)["gpu_hours"] for l in (INPUTS / "pilot/attempts.jsonl").read_text().splitlines()
        )
        * 180
        / 14,
    }
    outfile = ROOT / "results/pilot/projected-cost-7b.json"
    if outfile.exists() and read(outfile) != estimate:
        raise ValueError("The previously published pilot projection differs from the measured inputs")
    write(outfile, estimate)
    return gate


def verify_restart():
    arm, seed = PLAIN, 1
    fit("restart-pilot", arm, seed, planned_days=3, until=2)
    fit("restart-pilot", arm, seed, planned_days=3)
    check, original = [ROOT / "runs" / g / f"seed-{seed}" / arm for g in ("restart-pilot", "pilot")]
    if not (check / "steps-from-0003.csv").is_file():
        raise ValueError("The pilot verification did not resume from the published second night")
    common = ("batches/night-0003.json", "facts/pre-0003.jsonl.gz", "facts/night-0003.jsonl.gz")
    hashes = {}
    for name in common:
        hashes[name] = file_digest(check / name)
        if hashes[name] != file_digest(original / name):
            raise ValueError(f"Restart changed third-night minibatches or factual scores: {name}")
    lhs, rhs = [read(p / "records.json")[3] for p in (check, original)]
    for name in ("eval", "sameday", "date_holdout", "losses"):
        if lhs[name] != rhs[name]:
            raise ValueError(f"Restart changed third-night {name}")
    write(ROOT / "results/pilot/restart-verification.json", {"seed": seed, "night": 3, "sha256": hashes})


def short_training(pilot_ready):
    for seed in SEEDS:
        fit("core-controls", "once_nodream", seed)
        pair = verify_pair(ROOT / "runs/core-controls", seed, "once_nodream", reference_root=ORIGINAL)
        write(ROOT / f"results/core/once-nodream-seed-{seed}.json", pair)
    pilot_ready.result()
    for seed in SEEDS:
        fit("pilot", PLAIN, seed)
    gate = price_pilot()
    verify_restart()
    for ppm in FRACTIONS:
        for seed in SEEDS:
            fit("standard-pilot", "standard_replay", seed, ppm=ppm)
    selected = choose(ROOT, ROOT / "results/standard-replay")
    for seed in SEEDS:
        fit("standard-core", "standard_replay", seed, ppm=selected, milestones=(38,))
    write(
        ROOT / "results/short-training.json",
        {
            "completed_38day_controls": 4,
            "selected_fraction_ppm": selected,
            "acquisition_gate_passed": gate["passed"],
        },
    )


def short_studies():
    inventory()
    with ThreadPoolExecutor(3) as pool:
        pilot_ready = pool.submit(probe_pilot)
        core = pool.submit(measure_core)
        training = pool.submit(short_training, pilot_ready)
        for stage in (pilot_ready, core, training):
            stage.result()


def long_inputs():
    if not read(ROOT / "results/pilot/gate.json")["passed"]:
        raise ValueError("The 7B acquisition pilot calls for probe review")
    if not (INPUTS / "dated/corpus-audit.json").exists():
        windows("dated")
    if not (INPUTS / "dated/probe-audit.json").exists():
        questions("dated")


if __name__ == "__main__":
    (mode,) = sys.argv[1:]
    if mode == "short":
        short_studies()
    elif mode == "price-pilot":
        price_pilot()
    elif mode == "long-inputs":
        long_inputs()
    else:
        raise ValueError(mode)

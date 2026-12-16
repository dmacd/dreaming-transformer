"""Resume both scales from the audited, four-category inputs without reusing prior fits."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import os
import time
import traceback

from balance import validate_balance
from balanced_probes import bank, retry
from dispatch import STUDY
from olmo7_campaign import ORIGINAL, RELEASE, ROOT, SEEDS, fit, read, reserve, run_container, write
from olmo7_stages import PLAIN, price_pilot, verify_restart as verify_7b
from standard_campaign import ARM, FRACTIONS, choose, condition, verify_restart as verify_mixed
from verify_dated_restart import verify as verify_plain
from verify_delivery import file_digest
from experiment345_worker import run


def log(*msg):
    print(time.strftime("%FT%TZ", time.gmtime()), *msg, flush=True)


def wait_for_bank(scale, period):
    root = STUDY if scale == "355m" else ROOT
    stream = root / "inputs" / period
    label = "pilot-writers" if scale == "355m" else "pilot7-writers"
    lock_path = STUDY.parent / (label + ".lock" if period == "pilot" else f"writers-{scale}-{period}.lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        bank(scale, period)
    validate_balance(read(stream / "stream.json"))
    receipt = read(stream / "probe-audit.json")
    if (receipt["manifest_sha256"] != file_digest(stream / "stream.json")
            or receipt["probe_sha256"] != file_digest(stream / "probes.jsonl.gz")):
        raise ValueError("Audit no longer identifies the current inputs")
    log("Verified", scale, period, receipt["verified_answers"])


def gpt_fit(stream, arm, seed, ppm=None, matched=False):
    with reserve(1) as cards:
        log("355m", stream, arm, seed, ppm, matched, cards)
        run(arm, seed, cards[0], stream, ppm=ppm, compute_matched=matched)


def analyze(group):
    run_container("report-355m-" + group, STUDY / "control" / ("summary-" + group),
                  ["python", "-Bu", "/work/scripts/exp345/fact_results.py", "/study", group],
                  [(STUDY, "/study", False)], cpus=3, memory="16g")


def mixed_restart():
    path = STUDY / "runs/standard-restart/seed-1" / condition(2000)
    if (path / "complete.json").exists():
        return
    with reserve(1) as cards:
        if not (path / "checkpoints/latest.json").is_file():
            run(ARM, 1, cards[0], "pilot", ppm=2000, restart_check=True, until=2)
        run(ARM, 1, cards[0], "pilot", ppm=2000, restart_check=True)


def pilot_small():
    wait_for_bank("355m", "pilot")
    with ThreadPoolExecutor(9) as pool:
        controls = [pool.submit(retry, gpt_fit, "pilot", PLAIN, seed) for seed in SEEDS]
        checks = [pool.submit(retry, mixed_restart)]
        sweep = [pool.submit(retry, gpt_fit, "pilot", ARM, seed, ppm)
                 for ppm in reversed(FRACTIONS) for seed in SEEDS]
        for job in controls:
            job.result()
        checks.append(pool.submit(retry, verify_plain, STUDY, RELEASE))
        retry(analyze, "pilot")
        gate = read(STUDY / "results/pilot/gate.json")
        log("355M gate", gate["passed"], gate["scores"]["logp"]["difference"])
        for job in sweep:
            job.result()
        selected = choose()
        for job in checks:
            job.result()
        verify_mixed()
    return gate, selected


def pilot_large():
    wait_for_bank("7b", "pilot")
    for seed in SEEDS:
        retry(fit, "pilot", PLAIN, seed)
    gate = retry(price_pilot)
    log("7B gate", gate["passed"], gate["scores"]["logp"]["difference"])
    retry(verify_7b)
    for ppm in FRACTIONS:
        for seed in SEEDS:
            fit("standard-pilot", ARM, seed, ppm=ppm)
    selected = choose(ROOT, ROOT / "results/standard-replay")
    retry(verify_7b, selected)
    for seed in SEEDS:
        fit("standard-core", ARM, seed, ppm=selected, milestones=(38,))
    run_container("audit-core-standard", ROOT / "control/core-standard-audit",
                  ["python", "-Bu", "/work/scripts/exp345/standard_results.py", "/study", "core",
                   "--reference-root", "/historical"],
                  [(ROOT, "/study", False), (ORIGINAL, "/historical", True)],
                  cpus=3, memory="12g")
    return gate, selected


def campaign(scale):
    root = STUDY if scale == "355m" else ROOT
    gate, selected = (pilot_small if scale == "355m" else pilot_large)()
    if scale == "355m" and selected != 2000:
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda seed: gpt_fit("core", ARM, seed, selected), SEEDS))
    if not gate["passed"]:
        write(root / "results/dated-decision.json", {"status": "paused for probe review", "gate": gate})
        log(scale, "Acquisition gate requires probe review")
        return
    wait_for_bank(scale, "dated")
    if scale == "355m":
        from balanced_small import official
        official(selected)
    else:
        from olmo7_long import official
        official()


def main():
    if STUDY.name != "study" or STUDY.parent.name != "balanced" or "DREAMING_STUDY_ROOT" not in os.environ:
        raise ValueError("Set a separate balanced study root before dispatch")
    with ThreadPoolExecutor(2) as pool:
        jobs = {pool.submit(retry, campaign, scale): scale for scale in ("355m", "7b")}
        failed = []
        for job in as_completed(jobs):
            try:
                job.result()
            except Exception:
                failed.append(jobs[job])
                traceback.print_exc()
            log(jobs[job], "queue ended")
        if failed:
            raise RuntimeError(f"Incomplete scales: {failed}")


if __name__ == "__main__":
    main()

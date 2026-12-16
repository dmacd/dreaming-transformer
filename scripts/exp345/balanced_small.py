"""Run the balanced 355M comparisons at both seeds and score every retained milestone."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json

from balanced_probes import retry
from dispatch import STUDY
from endpoint_holdout import job as heldout
from measure import run_queue
from olmo7_campaign import SEEDS, read, reserve, run_container, write
from olmo7_long import NIGHTS, calibrate_budget
from olmo7_stages import DREAM, EVENING, PLAIN, ROLLING
from standard_campaign import ARM

BUDGET = STUDY / "results/matched-budget.json"
PERIOD = {"compute_replay": "matched-dated", "pooled_iid": "matched-dated", ARM: "standard-dated"}


def allocated(folder):
    return sum(json.loads(line)["seconds"] for line in (folder / "attempts.jsonl").read_text().splitlines()) / 3600


def score_endpoint(arm, seed):
    with reserve(1) as cards:
        heldout(arm, seed, cards[0])


def fit_and_score(arm, seed, ppm):
    from balanced_campaign import gpt_fit
    group = PERIOD.get(arm, "dated")
    retry(gpt_fit, "dated", ARM if arm == "compute_replay" else arm, seed, ppm, group == "matched-dated")
    fit = STUDY / f"runs/{group}/seed-{seed}/{arm}"
    nights = NIGHTS if arm != "pooled_iid" else range(1, 1 + read(fit / "selection.json")["selected_index"])
    return [(group, seed, arm, n) for n in nights]


def official(selected):
    from balanced_campaign import analyze, log

    for item in ("results/pilot/gate.json", "results/pilot/projected-cost.json",
                 "runs/restart-validation/seed-1/finetune_nodream/verification.json",
                 "results/standard-replay/restart.json", "inputs/dated/probe-audit.json"):
        if not (STUDY / item).is_file():
            raise ValueError(f"Unverified prerequisite: {item}")
    if not read(STUDY / "results/pilot/gate.json")["passed"]:
        raise ValueError("Pilot calls for probe review")
    manifest = read(STUDY / "inputs/dated/stream.json")
    if selected != read(STUDY / "results/standard-replay/selection.json")["fraction_ppm"]:
        raise ValueError("Pilot selection changed")
    jobs, evaluation, finished = {}, [], {}
    # Price the controls as soon as both complete trajectories are available.
    with ThreadPoolExecutor(8) as pool, ThreadPoolExecutor(4) as scoring:
        def enqueue(arm, fraction=None):
            for seed in SEEDS:
                jobs[pool.submit(fit_and_score, arm, seed, fraction)] = (arm, seed)

        enqueue(DREAM)
        enqueue(ARM, selected)
        for arm in (ROLLING, EVENING, PLAIN):
            enqueue(arm)
        priced = False
        errors = []
        while jobs:
            job = next(as_completed(jobs))
            arm, seed = jobs.pop(job)
            if job.exception():
                errors.append((arm, seed, str(job.exception())))
                log("Fit requires recovery", errors[-1])
                continue
            group = PERIOD.get(arm, "dated")
            finished[arm, seed] = allocated(STUDY / f"runs/{group}/seed-{seed}/{arm}")
            if not priced and all((a, s) in finished for a in (DREAM, ARM) for s in SEEDS):
                ppm = calibrate_budget(STUDY, BUDGET, 1, manifest["model"], manifest["revision"], 3e-5)
                if ppm is not None:
                    enqueue("compute_replay", ppm)
                else:
                    write(STUDY / "results/compute-replay-decision.json", read(BUDGET)["replay"])
                enqueue("pooled_iid")
                priced = True
                log("355M allocation locked", read(BUDGET)["replay"])
            evaluation.extend([scoring.submit(retry, score_endpoint, arm, seed),
                               scoring.submit(retry, run_queue, "capabilities", group, job.result())])
        for future in as_completed(evaluation):
            future.result()
        if errors:
            raise RuntimeError(errors)
    budget = read(BUDGET)
    costs = [{"arm": arm, "seed": seed, "gpu_hours": elapsed, "relative_to_dream": elapsed / finished[DREAM, seed]}
             for (arm, seed), elapsed in sorted(finished.items())]
    write(STUDY / "results/dated-allocation-verification.json", costs)
    for group in ("dated", "standard-dated", "matched-dated"):
        if group != "matched-dated" or budget["replay"]["ppm"] is not None:
            analyze(group)
        else:
            (STUDY / "results" / group).mkdir(exist_ok=True)
        run_container(f"capabilities-355m-{group}", STUDY / f"control/summary-{group}",
                      ["python", "-Bu", "/work/scripts/exp345/capability_results.py",
                       "/study", "/study/results/" + group, group],
                      [(STUDY, "/study", False), (STUDY / "inputs/capabilities", "/study/inputs/capabilities", True)],
                      cpus=3, memory="12g")
    run_container("all-methods-355m", STUDY / "control/summary-all",
                  ["python", "-Bu", "/work/scripts/exp345/matched_results.py", "/study", "full"],
                  [(STUDY, "/study", False)], cpus=4, memory="28g")
    log("355M measurements complete", costs)

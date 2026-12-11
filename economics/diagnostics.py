"""Derive native QA diagnostics and measured capacity scenarios without opening confirmation worlds."""

from collections import defaultdict
from statistics import mean, median

from .evaluate import canonical_prediction, lines
from .protocol import CUTOFFS, cohort, phase_scores, read_json
from .study import makespan


def native_pilot(directory, world, horizon):
    """Reduce full native panels to the final OAKS duration-weighted error partition."""
    answers = {q.key: q for q in world.questions}
    hits = defaultdict(list)
    by_stage = []
    for stage in range(1, horizon + 1):
        for row in lines(directory / f"stage-{stage:03d}/predictions.jsonl"):
            if row["role"] == "native":
                q = answers[row["question_id"]]
                hits[q.key].append(canonical_prediction(row, q.accepted(stage))["correct"])
        if any(len(hits[q]) != stage for q in answers):
            raise ValueError("Incomplete native panel")
        before = max((u for u in CUTOFFS if u < stage), default=0)
        changed = cohort(world, stage, before, True) if stage in CUTOFFS else ()
        by_stage.append(dict(arrival=stage, accuracy=mean(hits[q][-1] for q in answers),
                             changed_accuracy=mean(hits[q.key][-1] for q in changed) if changed else None))
    groups = defaultdict(list)
    for q in answers.values():
        partition = phase_scores([q.accepted(t) for t in range(1, horizon+1)], hits[q.key])
        groups["all"].append(partition)
        groups[q.kind].append(partition)
    scores = {k: {p: mean(row[p] for row in items) for p in items[0]} for k, items in groups.items()}
    if any(abs(sum(values.values()) - 1.) > 1e-9 for values in scores.values()):
        raise ValueError("Native partition failed on measured predictions")
    return dict(current=by_stage, native_phase_scores=scores)


def timing_scenarios(root, name, split, recipe):
    """Show sensitivity of the confirmation schedule to measured worker time, separately from qualification."""
    lr = float(recipe.split("/")[0])
    timed = read_json(root / name / "pilot-32.json")
    pilots = {job["label"].split("-pilot-")[1].split("-")[1]: job["seconds"] for job in timed}
    ref = {str(u): [read_json(root/name/world/f"prefix-{u:02d}-lr-{lr:g}"/"complete.json")["seconds"]
                    for world in split] for u in CUTOFFS}
    readers = [read_json(root/name/world/"reader/complete.json")["seconds"] for world in split]
    estimates = {}
    # Reference measurements include all sixteen passes and intermediate scoring. Keep this conservative.
    for key, scale, pad, aggregate in (("low", .85, 0., min), ("central", 1., 0., median),
                                        ("high", 1.35, 12., max)):
        fits = {u: aggregate(seconds)*scale+pad for u, seconds in ref.items()}
        trajectories = {f: t*scale+pad for f,t in pilots.items()}
        diagnostics = aggregate(readers)*scale+pad
        jobs = [value for value in [*trajectories.values(),*fits.values(),diagnostics] for _ in range(2)]
        estimates[key] = dict(trajectory_seconds=trajectories, reference_seconds=fits,
                              reader_seconds=diagnostics, projected_elapsed_seconds=makespan(jobs))
    return dict(horizon=32, workers=8, confirmation_trajectories=8, final_prefix_fits=10,
                reader_and_control_jobs=2, estimates=estimates, hypothetical=True,
                calibration_worlds=split, preparation_timing_runs=len(timed))

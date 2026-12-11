"""Paired, task-stratified estimation of transfer and cost at sustained competence."""

from collections import Counter
import numpy as np

from .data import seed_for
from .files import CONFIG, ROOT, read, save


def estimate(draws):
    """Return the observed score, paired percentile interval and approximate 80%-power difference."""
    low, high = np.quantile(draws[1:], [0.025, 0.975])
    return dict(
        value=float(draws[0]),
        low=float(low),
        high=float(high),
        detectable_80=float(2.8 * np.std(draws[1:], ddof=1)),
    )


def weights(task, split, panel):
    """Create one within-task prompt resampling shared by predictions, times and policies."""
    count, length = CONFIG["bootstrap"]["draws"], len(panel)
    rng = np.random.default_rng(seed_for(CONFIG["bootstrap"]["seed"], task, split, panel))
    resamples = rng.multinomial(length, np.full(length, 1 / length), size=count) / length
    return np.vstack((np.full(length, 1 / length), resamples))


def observations(predictions, panel, draws):
    """Reduce individual prompt scores with a fixed set of resampling weights."""
    x = np.asarray([predictions[i][2] for i in panel])
    return np.einsum("ij,j->i", draws, x)


def transfer_scores(matrix, stage):
    """Compute generated-answer transfer for each paired draw; draw zero is the observed score."""
    j = np.arange(stage)
    post = matrix[j + 1, j]
    base = matrix[0, j]
    before = matrix[j, j]
    gained = (post - base).mean(0)
    result = dict(
        AR=matrix[stage, j].mean(0),
        lesson_gain=(post - before).mean(0),
        attained_gain=gained,
    )
    if stage > 1:
        result.update(
            FWT=before[1:].mean(0),
            forward_gain=(before[1:] - base[1:]).mean(0),
            BWT=(matrix[stage, j[:-1]] - post[:-1]).mean(0),
        )
    return result


def transfer(matrix, ref, stage):
    """Add isolated-reference learning and identifiable acquisition fractions to task scores."""
    result = transfer_scores(matrix, stage)
    reference = (ref[:stage] - matrix[0, :stage]).mean(0)
    result["reference_gain"] = reference
    if np.quantile(reference[1:], 0.025) > 0:
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.divide(
                result["attained_gain"], reference, out=np.full_like(reference, np.nan), where=reference > 0
            )
        result["acquisition_fraction"] = ratio
    return result


def summarize_metric(vector):
    """Summarize a ratio over draws with identifiable denominators and retain missing point estimates."""
    if np.isfinite(vector).all():
        return estimate(vector)
    finite = vector[1:][np.isfinite(vector[1:])]
    if not np.isfinite(vector[0]) or not len(finite):
        return None
    return estimate(np.r_[vector[0], finite])


def classification(history, acquisition, loss):
    """Check every observed boundary and distinguish a definite miss from undefined acquisition."""
    missing = False
    for item in history:
        frac = item.get("acquisition_fraction")
        if (frac and frac["value"] < acquisition) or (-item.get("BWT", {"value": 0})["value"] > loss):
            return "missed"
        missing |= frac is None
    return "unresolved" if missing else "met"


def frontiers(series, milestones):
    """Find the least measured cost among complete policies satisfying both bounds through each prefix."""
    result = []
    for t in milestones:
        for gain in CONFIG["acquisition_targets"]:
            for loss in CONFIG["retention_limits"]:
                statuses = {p: classification(run[:t], gain, loss) for p, run in series.items()}
                feasible = {
                    p: series[p][t - 1]["cumulative_update_seconds"]
                    for p, s in statuses.items()
                    if s == "met"
                }
                result.append(
                    dict(
                        stage=t,
                        acquisition=gain,
                        loss=loss,
                        policies=statuses,
                        qualifying_seconds=feasible,
                        status="measured"
                        if feasible
                        else ("unresolved" if "unresolved" in statuses.values() else "unreached"),
                        cheapest=min(feasible, key=feasible.get) if feasible else None,
                        seconds=min(feasible.values()) if feasible else None,
                    )
                )
    return result


def analyze(h, order):
    """Build the paired score matrix and resource curves for one released order."""
    bank = read(ROOT / "bank.json.gz")
    tasks = bank["orders"][str(h)][str(order)]
    part = "dev" if order == 1 else "test"
    path = ROOT / "baseline" / f"{h}-{part}.json.gz"
    base = read(path)["predictions"]
    panels = [bank["tasks"][t][part] for t in tasks]
    w = [weights(t, part, p) for t, p in zip(tasks, panels, strict=True)]
    baselines = np.array([observations(base, p, d) for p, d in zip(panels, w, strict=True)])
    refs = []
    refstats = []
    for j, t in enumerate(tasks):
        original = read(ROOT / "references" / str(h) / str(order) / (t + ".json.gz"))
        ref = observations(original["predictions"], panels[j], w[j])
        refs.append(ref)
        refstats.append(
            dict(
                task=t,
                absolute=estimate(ref),
                gain=estimate(ref - baselines[j]),
                best_epoch=original["best_epoch"],
                seconds=original["seconds"],
            )
        )
    refs = np.asarray(refs)
    series, matrices, external, expanded = {}, [], [], []
    sequential = {}
    dialogue = set(bank["orders"]["19"]["1"])
    for policy in CONFIG["policies"]:
        folder = ROOT / "trajectories" / str(h) / str(order) / policy
        startup = read(folder / "start.json")["startup_seconds"]
        matrix = np.empty((h + 1, *baselines.shape))
        matrix[0] = baselines
        resources = Counter(update_seconds=startup)
        trajectory = series[policy] = []
        token_clock = [0]
        for j, t in enumerate(tasks):
            matrices.append(
                dict(
                    policy=policy,
                    stage=0,
                    task=t,
                    dialogue=t in dialogue,
                    lesson=j + 1,
                    age_tasks=None,
                    age_tokens=None,
                    **estimate(baselines[j]),
                )
            )
        for stage in range(1, h + 1):
            record = read(folder / f"stage-{stage:02d}.json.gz")
            if (
                record["task"] != tasks[stage - 1]
                or record["rows"] != bank["tasks"][tasks[stage - 1]]["train"]
            ):
                raise ValueError("Task or training row does not match frozen schedule")
            pred = record["predictions"]
            token_clock.append(token_clock[-1] + record["trace"]["incoming_tokens"])
            for j, t in enumerate(tasks):
                matrix[stage, j] = observations(pred, panels[j], w[j])
                cell = dict(
                    policy=policy,
                    stage=stage,
                    task=t,
                    dialogue=t in dialogue,
                    lesson=j + 1,
                    age_tasks=stage - j - 1 if j < stage else None,
                    age_tokens=token_clock[stage] - token_clock[j + 1] if j < stage else None,
                    **estimate(matrix[stage, j]),
                )
                if j < stage:
                    cell["since_lesson"] = estimate(matrix[stage, j] - matrix[j + 1, j])
                if stage == j + 1:
                    cell["lesson_gain"] = estimate(matrix[stage, j] - matrix[stage - 1, j])
                    cell["pre_exposure_gain"] = estimate(matrix[stage - 1, j] - matrix[0, j])
                matrices.append(cell)
                if stage in CONFIG["milestones"]:
                    large = panels[j] + bank["tasks"][t][part + "_extra"]
                    expanded.append(
                        dict(
                            policy=policy,
                            stage=stage,
                            task=t,
                            rows=len(large),
                            score=float(np.mean([pred[i][2] for i in large])),
                        )
                    )
            if stage == h:
                for name in ("test", "unseen"):
                    groups = bank["warm"][name]
                    for t, ids in groups.items():
                        external.append(
                            dict(
                                policy=policy,
                                panel="initialization" if name == "test" else "unseen",
                                task=t,
                                rows=len(ids),
                                base=float(np.mean([base[i][2] for i in ids])),
                                end=float(np.mean([pred[i][2] for i in ids])),
                            )
                        )
            metrics = transfer(matrix, refs, stage)
            estimates = {k: summarize_metric(v) for k, v in metrics.items()}
            if policy == "sequential":
                sequential[stage] = metrics
            comparisons = {
                k: summarize_metric(v - sequential[stage][k])
                for k, v in metrics.items()
                if k in sequential[stage] and k in ("AR", "BWT", "forward_gain", "lesson_gain")
            }
            trace = record["trace"]
            new = dict(
                update_seconds=record["update_seconds"],
                audit_seconds=record["audit_seconds"],
                incoming_tokens=trace["incoming_tokens"],
                real_practice_tokens=0,
                dream_practice_tokens=0,
                generated_dream_tokens=0,
                supervised_answer_tokens=0,
            )
            component_seconds = Counter()
            for event in record["events"]:
                component_seconds[event["component"]] += event["seconds"]
                if event["component"] in ("current_training", "historical_replay", "extra_current"):
                    new["real_practice_tokens"] += event["tokens"]
                    new["supervised_answer_tokens"] += event["target_tokens"]
                if event["component"] in ("interleaved_dreams", "final_consolidation"):
                    new["dream_practice_tokens"] += event["target_tokens"]
                if event["component"] == "dream_writing":
                    new["generated_dream_tokens"] += event["tokens"]
            resources.update(new)
            trajectory.append(
                dict(
                    stage=stage,
                    task=tasks[stage - 1],
                    **estimates,
                    versus_sequential=comparisons,
                    **new,
                    **{"cumulative_" + k: v for k, v in resources.items()},
                    component_seconds=dict(component_seconds),
                    peak_gpu_bytes=record["peak_gpu_bytes"],
                    peak_with_audit_bytes=record["peak_with_audit_bytes"],
                    model_bytes=record["model_bytes"],
                    optimizer_bytes=record["optimizer_bytes"],
                    archive_bytes=trace["archive_bytes"],
                    pool_bytes=trace["pool_bytes"],
                )
            )
    milestones = [t for t in CONFIG["milestones"] if t <= h]
    frontier = frontiers(series, milestones)
    result = dict(
        horizon=h,
        order=order,
        split=part,
        tasks=tasks,
        series=series,
        references=refstats,
        frontier=frontier,
        matrix=matrices,
        expanded=expanded,
        external=external,
        baseline_audit_seconds=read(path)["audit_seconds"],
    )
    save(ROOT / "analysis" / f"{h}-{order}.json", result)
    if order == 1:
        per_policy = {
            p: run[-1]["cumulative_update_seconds"] + run[-1]["cumulative_audit_seconds"]
            for p, run in series.items()
        }
        reference_seconds = sum(r["seconds"] for r in refstats)
        baseline_seconds = result["baseline_audit_seconds"]
        save(
            ROOT / f"forecast-confirm-{h}.json",
            dict(
                development_policy_seconds=per_policy,
                development_reference_seconds=reference_seconds,
                shared_baseline_seconds=baseline_seconds,
                projected_confirmation_gpu_hours=(
                    2 * (sum(per_policy.values()) + reference_seconds) + baseline_seconds
                )
                / 3600,
                basis="Two independent orders at the measured development learning and decoding times, two sets of isolated references and one shared frozen audit. Worker setup and checkpoint I/O add occupied time.",
            ),
        )
    if h == 19 and order == 1:
        ft = series["sequential"][-1]
        common = [
            (a, loss_limit)
            for a in CONFIG["acquisition_targets"]
            for loss_limit in CONFIG["retention_limits"]
            if all(
                v["status"] == "measured"
                for v in frontier
                if v["acquisition"] == a and v["loss"] == loss_limit
            )
        ]
        learn = ft["reference_gain"]["low"] > 0
        forget = ft["BWT"]["high"] < 0
        gate = dict(
            advance=bool(learn and forget and common),
            resolved_learning=learn,
            resolved_forgetting=forget,
            shared_targets=common,
            reference_gain=ft["reference_gain"],
            sequential_BWT=ft["BWT"],
        )
        save(ROOT / "development-gate.json", gate)
        print("Development extension decision", gate, flush=True)
    print(f"Analyzed {h} tasks, order {order}, {len(matrices)} task scores", flush=True)

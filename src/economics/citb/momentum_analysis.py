"""Pair each new 19-task trajectory with its archived counterpart and apply the registered rule."""

from collections import Counter
import math
from time import time

import numpy as np

from .analysis import (
    classification,
    estimate,
    observations,
    summarize_metric,
    transfer,
    transfer_scores,
    weights,
)
from .continuation import candidate_folder, registration
from .files import CONFIG, ROOT, digest, file_hash, read, save
from .publication import flatten, table


def paired(values):
    original, reset = values
    return dict(original=estimate(original), reset=estimate(reset), delta=estimate(reset - original))


def verify_reset(record, enabled):
    """Check placement of an actual charged reset against the scheduled final dream block."""
    components = [e["component"] for e in record["events"]]
    count = int(enabled and bool(record["trace"]["final"]))
    if components.count("reset_adam_first_moment") != count:
        raise ValueError("Incorrect number of Adam resets")
    if count and components.index("reset_adam_first_moment") + 1 != components.index("final_consolidation"):
        raise ValueError("Reset was not immediately before final consolidation")
    return count


def check_pair(original, reset, expected_rows, stage):
    if (
        original["rows"] != expected_rows
        or reset["rows"] != expected_rows
        or original["trace"] != reset["trace"]
    ):
        raise ValueError("Incoming rows, shuffled batches or practice allowances differ")
    if original["predictions"].keys() != reset["predictions"].keys():
        raise ValueError("Scored prompt sets differ")
    verify_reset(original, False)
    verify_reset(reset, True)
    counters = ("component", "role", "tokens", "target_tokens", "retained_tokens", "presentations")

    def work(record):
        return [
            tuple(e.get(k) for k in counters)
            for e in record["events"]
            if e["component"] != "reset_adam_first_moment"
        ]

    if work(original) != work(reset):
        raise ValueError("Optimizer steps or token exposure differs")
    if stage == 1:

        def pre_tail_losses(record):
            return [
                e["loss"]
                for e in record["events"]
                if e["component"] in ("current_training", "interleaved_dreams")
            ]

        if pre_tail_losses(original) != pre_tail_losses(reset):
            raise ValueError("First-lesson objectives differed before the intervention")
    for record in (original, reset):
        for role in ("update", "audit"):
            if not math.isclose(
                sum(e["seconds"] for e in record["events"] if e["role"] == role),
                record[role + "_seconds"],
                abs_tol=1e-9,
            ):
                raise ValueError("Timing ledger differs from stage totals")


def order_dose(bank, order, dose, task_rows, transfer_rows, costs, competence):
    h = 19
    part = "dev" if order == 1 else "test"
    tasks = bank["orders"]["19"][str(order)]
    small = [bank["tasks"][t][part] for t in tasks]
    large = [p + bank["tasks"][t][part + "_extra"] for t, p in zip(tasks, small, strict=True)]
    sw = [weights(t, part, p) for t, p in zip(tasks, small, strict=True)]
    lw = [weights(t, part, p) for t, p in zip(tasks, large, strict=True)]
    reference = np.array(
        [
            observations(
                read(ROOT / "references" / "19" / str(order) / (t + ".json.gz"))["predictions"], p, w
            )
            for t, p, w in zip(tasks, small, sw, strict=True)
        ]
    )
    base = read(ROOT / "baseline" / f"19-{part}.json.gz")["predictions"]
    folders = (ROOT / "trajectories" / "19" / str(order) / dose, candidate_folder(order, dose))
    original_start, reset_start = [read(f / "start.json") for f in folders]
    if reset_start.get("reset_final_momentum") is not True or original_start["seed"] != reset_start["seed"]:
        raise ValueError("Mismatched control settings or seeds")
    matrix = np.empty((h + 1, h, 2, sw[0].shape[0]))
    base_large = np.empty((h, 2, lw[0].shape[0]))
    before, post = np.empty_like(base_large), np.empty_like(base_large)
    ident = dict(order=order, seed=original_start["seed"], split=part, dose=dose)
    for j in range(h):
        matrix[0, j] = observations(base, small[j], sw[j])
        base_large[j] = observations(base, large[j], lw[j])
        task_rows.append(dict(**ident, stage=0, task=tasks[j], lesson=j + 1, **flatten(paired(matrix[0, j]))))
    prev = (base, base)
    cumulative = [Counter(update_seconds=x["startup_seconds"]) for x in (original_start, reset_start)]
    histories = [[], []]
    for stage, t in enumerate(tasks, 1):
        records = [read(f / f"stage-{stage:02d}.json.gz") for f in folders]
        check_pair(*records, bank["tasks"][t]["train"], stage)
        preds = [r["predictions"] for r in records]
        j = stage - 1
        for k, record in enumerate(records):
            before[j, k] = observations(prev[k], large[j], lw[j])
            post[j, k] = observations(preds[k], large[j], lw[j])
            for i in range(h):
                matrix[stage, i, k] = observations(preds[k], small[i], sw[i])
            fields = dict(
                update_seconds=record["update_seconds"],
                audit_seconds=record["audit_seconds"],
                incoming_tokens=record["trace"]["incoming_tokens"],
            )
            for e in record["events"]:
                fields[e["component"] + "_seconds"] = (
                    fields.get(e["component"] + "_seconds", 0) + e["seconds"]
                )
                if "target_tokens" in e:
                    key = e["component"] + "_target_tokens"
                    fields[key] = fields.get(key, 0) + e["target_tokens"]
            cumulative[k].update(fields)
            costs.append(
                dict(
                    **ident,
                    stage=stage,
                    setting=("original", "reset")[k],
                    **fields,
                    cumulative_update_seconds=cumulative[k]["update_seconds"],
                    cumulative_audit_seconds=cumulative[k]["audit_seconds"],
                    peak_gpu_bytes=record["peak_gpu_bytes"],
                    model_bytes=record["model_bytes"],
                    optimizer_bytes=record["optimizer_bytes"],
                    temporary_dream_bytes=record["trace"]["pool_bytes"],
                )
            )
        for i, task in enumerate(tasks):
            task_rows.append(
                dict(**ident, stage=stage, task=task, lesson=i + 1, **flatten(paired(matrix[stage, i])))
            )
        for metric, values in transfer_scores(matrix, stage).items():
            transfer_rows.append(
                dict(**ident, stage=stage, panel="primary", metric=metric, **flatten(paired(values)))
            )
        for k, history in enumerate(histories):
            values = transfer(matrix[:, :, k], reference, stage)
            history.append(
                {
                    name: summarize_metric(values[name])
                    for name in ("acquisition_fraction", "BWT")
                    if name in values
                }
            )
            if stage not in CONFIG["milestones"]:
                continue
            for target in CONFIG["acquisition_targets"]:
                for limit in CONFIG["retention_limits"]:
                    state = classification(history, target, limit)
                    seconds = cumulative[k]["update_seconds"]
                    competence.append(
                        dict(
                            **ident,
                            stage=stage,
                            setting=("original", "reset")[k],
                            acquisition=target,
                            loss=limit,
                            status=state,
                            cumulative_update_seconds=seconds,
                            qualifying_seconds=seconds if state == "met" else None,
                        )
                    )
        prev = preds
    end = np.array([[observations(p, ids, w) for p in prev] for ids, w in zip(large, lw, strict=True)])
    metrics = dict(
        AR=end.mean(0),
        FWT=before[1:].mean(0),
        BWT=(end[:-1] - post[:-1]).mean(0),
        attained_gain=(post - base_large).mean(0),
        lesson_gain=(post - before).mean(0),
        forward_gain=(before[1:] - base_large[1:]).mean(0),
    )
    for metric, values in metrics.items():
        transfer_rows.append(
            dict(**ident, stage=h, panel="expanded", metric=metric, **flatten(paired(values)))
        )
    return metrics, dict(
        **ident,
        prompts=sum(map(len, large)),
        metrics={m: paired(v) for m, v in metrics.items()},
        cumulative_update_seconds=[c["update_seconds"] for c in cumulative],
        cumulative_audit_seconds=[c["audit_seconds"] for c in cumulative],
    )


def select():
    spec = registration()
    if read(ROOT / "control-complete.json")["registration"] != digest(spec):
        raise ValueError("The registered 19-task control must finish before selection")
    bank = read(ROOT / "bank.json.gz")
    task_rows, transfer_rows, costs, competence, endpoints = [], [], [], [], []
    values = {}
    for order in (1, 2, 3):
        for dose in spec["decision_doses"]:
            metrics, endpoint = order_dose(bank, order, dose, task_rows, transfer_rows, costs, competence)
            endpoints.append(endpoint)
            values[order, dose] = metrics
    keys = [(o, p) for o in spec["decision_orders"] for p in spec["decision_doses"]]
    pooled = {m: paired(np.mean([values[k][m] for k in keys], axis=0)) for m in values[keys[0]]}
    primary = pooled["AR"]
    out = ROOT / "momentum-analysis"
    out.mkdir(exist_ok=True)
    for name, rows in (
        ("control-task-scores.csv.gz", task_rows),
        ("control-transfer.csv", transfer_rows),
        ("control-costs.csv", costs),
        ("control-competence.csv", competence),
    ):
        table(out / name, rows)
    record = dict(
        registration=digest(spec),
        primary=primary,
        selected="reset" if primary["delta"]["low"] > 0 else "original",
        pooled_confirmation=pooled,
        order_and_dose=endpoints,
        verified_paired_stages=19 * len(endpoints),
        objective="expanded final macro ROUGE-L",
        table_sha256={p.name: file_hash(p) for p in sorted(out.glob("control-*.csv*"))},
    )
    path = ROOT / "optimizer-selection.json"
    if path.exists():
        previous = read(path)
        if any(previous[k] != v for k, v in record.items()):
            raise ValueError("Recalculated selection differs from the frozen decision")
    else:
        save(path, dict(**record, selected_epoch=time()))
    print("Selected", record["selected"], "paired expanded difference", primary["delta"], flush=True)

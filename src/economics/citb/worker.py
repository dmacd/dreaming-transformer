"""Task-boundary workers. Test-side generation requires the immutable development settings."""

from dataclasses import asdict
import gc
from time import perf_counter

import torch

from dreaming_transformer.checkpoints import run_lock
from economics.accounting import Ledger
from .data import seed_for
from .files import CONFIG, ROOT, digest, read, save
from .policy import Memory, ingest
from .training import (
    batches,
    checkpoint,
    initialize,
    load_warm,
    optimizer,
    predictions,
    recover,
    signature,
    update,
    validation_loss,
)


def folder_for(h, order, policy):
    return ROOT / "trajectories" / str(h) / str(order) / policy


def phase(order):
    return "dev" if order == 1 else "test"


def baseline_path(h, part):
    return ROOT / "baseline" / f"{h}-{part}.json.gz"


def require_phase(h, order):
    """Permit evaluation only for registered orders whose development prerequisites are recorded."""
    if h not in (19, 38) or order not in (1, 2, 3):
        raise ValueError("Unknown stream or order")
    if h == 38:
        if (ROOT / "exposure-registration.json").exists():
            from .exposure import registered

            registered()
        elif (ROOT / "continuation-registration.json").exists():
            from .continuation import selected_setting

            selected_setting()
        elif not read(ROOT / "development-gate.json")["advance"]:
            raise ValueError("38-task stream requires a positive pilot gate or the registered follow-up decision")
    if order != 1 and read(ROOT / "frozen.json")["signature"] != signature():
        raise ValueError("Test settings have not been frozen for these inputs")


def external_ids(bank):
    return [i for role in ("test", "unseen") for group in bank["warm"][role].values() for i in group]


def audit_ids(bank, tasks, part, stage):
    """Select the fixed, milestone and external panels scored at this task boundary."""
    expanded = (
        set(tasks) if stage in (0, *CONFIG["milestones"]) else set(tasks[max(stage - 1, 0) : stage + 1])
    )
    ids = [i for task in tasks for i in bank["tasks"][task][part]]
    ids += [i for t in expanded for i in bank["tasks"][t][part + "_extra"]]
    if stage in (0, len(tasks)):
        ids += external_ids(bank)
    return ids


def visible(rows, ids):
    return [{"prompt": rows[i]["prompt"], "answer": rows[i]["answer"]} for i in ids]


def baseline(h, order):
    """Score the shared initialization once per stream and evaluation split."""
    require_phase(h, order)
    path, part = baseline_path(h, phase(order)), phase(order)
    if path.exists():
        return
    bank = read(ROOT / "bank.json.gz")
    learner = initialize()
    load_warm(learner)
    tasks = bank["orders"][str(h)]["1"]
    start = perf_counter()
    pred = predictions(learner, bank["examples"], audit_ids(bank, tasks, part, 0))
    save(path, dict(signature=signature(), predictions=pred, audit_seconds=perf_counter() - start))
    print(f"Frozen model: {len(pred)} {part} answers for the {h}-task stream", flush=True)


def references(h, order, shard, nshards, *, three_pass_only=False):
    """Score isolated specialists at the common exposure and at the epoch selected by development loss."""
    require_phase(h, order)
    bank = read(ROOT / "bank.json.gz")
    rows = bank["examples"]
    schedule = bank["orders"][str(h)][str(order)]
    part, seed = phase(order), CONFIG["seeds"][str(order)]
    cfg, ref = CONFIG["stream"], CONFIG["single_task"]
    learner = initialize()
    for index, task in enumerate(schedule):
        if index % nshards != shard:
            continue
        dest = ROOT / "references" / str(h) / str(order) / (task + ".json.gz")
        common = ROOT / "references-three-pass" / str(h) / str(order) / (task + ".json.gz")
        need_selected = not three_pass_only and not dest.exists()
        if not need_selected and common.exists():
            continue
        begin = perf_counter()
        load_warm(learner)
        opt = optimizer(learner, cfg["lr"])
        pool = bank["tasks"][task]
        ledger, curve, best_loss, best_epoch, best_state = Ledger(), [], float("inf"), 0, None
        limit = ref["max_epochs"] if need_selected else cfg["passes"]
        for epoch in range(limit):
            for batch in batches(pool["train"], cfg["batch"], seed_for(seed, index + 1, epoch, "current")):
                update(learner, opt, visible(rows, batch), ledger, "isolated_training", "research")
            if epoch + 1 == cfg["passes"] and not common.exists():
                pred = predictions(learner, rows, pool[part] + pool[part + "_extra"])
                save(
                    common,
                    dict(
                        task=task,
                        order=order,
                        signature=signature(),
                        epochs=epoch + 1,
                        predictions=pred,
                        training_seconds=ledger.seconds("research"),
                        seconds=perf_counter() - begin,
                    ),
                )
            if not need_selected:
                continue
            dev = validation_loss(learner, rows, pool["dev"], cfg["batch"])
            curve.append(dev)
            if dev < best_loss:
                best_loss, best_epoch = dev, epoch + 1
                best_state = {
                    name: p.detach().to("cpu", copy=True) for name, p in learner.network.state_dict().items()
                }
            if epoch + 1 - best_epoch >= ref["patience"]:
                break
        if not need_selected:
            print(f"Three-pass reference {index + 1}/{h} {task}", flush=True)
            continue
        learner.network.load_state_dict(best_state)
        pred = predictions(learner, rows, pool[part] + pool[part + "_extra"])
        save(
            dest,
            dict(
                task=task,
                order=order,
                signature=signature(),
                dev_nll=curve,
                best_epoch=best_epoch,
                predictions=pred,
                seconds=perf_counter() - begin,
                training_seconds=ledger.seconds("research"),
            ),
        )
        print(
            f"Reference {index + 1}/{h} {task}: {len(pred)} answers, {perf_counter() - begin:.1f}s",
            flush=True,
        )
        del best_state, opt


def trajectory(h, order, policy, through, *, momentum_control=False):
    """Run or recover a policy through the requested boundary, committing its model and measurements."""
    require_phase(h, order)
    if policy not in CONFIG["policies"] or not 1 <= through <= h:
        raise ValueError("Invalid policy or stopping task")
    if not (ROOT / "preflight.json").exists():
        raise ValueError("Preflight checks are incomplete")
    part, seed = phase(order), CONFIG["seeds"][str(order)]
    rates = (
        read(ROOT / "rates.json")["ratios"]
        if policy in ("extra-current", "replay-quarter", "replay-full")
        else {}
    )
    folder = folder_for(h, order, policy)
    reset_final_momentum = False
    continuation_id = None
    if h == 38 and (ROOT / "exposure-registration.json").exists():
        from .exposure import registered

        spec = registered()
        continuation_id = digest(spec)
        reset_final_momentum = policy.startswith("dream") and spec["optimizer"] == "reset"
    elif momentum_control or (h == 38 and (ROOT / "continuation-registration.json").exists()):
        from .continuation import candidate_folder, registration, selected_setting

        continuation_id = digest(registration())
        if momentum_control:
            if h != 19 or policy not in ("dream-quarter", "dream-full"):
                raise ValueError("The 19-task control requires a DT dose")
            reset_final_momentum = True
            folder = candidate_folder(order, policy)
        else:
            reset_final_momentum = policy.startswith("dream") and selected_setting() == "reset"
    bank = read(ROOT / "bank.json.gz")
    rows, tasks = bank["examples"], bank["orders"][str(h)][str(order)]
    identity = [signature(), h, order, policy, rates]
    if continuation_id:
        identity.extend([continuation_id, reset_final_momentum])
    key = digest(identity)
    start = perf_counter()
    learner = initialize()
    load_warm(learner)
    opt = optimizer(learner, CONFIG["stream"]["lr"])
    startup = perf_counter() - start
    with run_lock(folder, learner.parallel):
        cp, prev = recover(folder, learner, opt, key)
        stage = prev["records"][-1]["night"]
        state = Memory(**prev.get("memory", {}))
        if stage == 0:
            save(folder / "start.json", dict(signature=key, startup_seconds=startup, seed=seed,
                                             reset_final_momentum=reset_final_momentum))
        for t in range(stage + 1, through + 1):
            begin = perf_counter()
            ledger = Ledger()
            torch.cuda.reset_peak_memory_stats()
            ids = bank["tasks"][tasks[t - 1]]["train"]
            trace = ingest(learner, opt, policy, visible(rows, ids), state, seed, t, ledger, rates,
                           reset_final_momentum=reset_final_momentum)
            update_peak = torch.cuda.max_memory_allocated()
            model_bytes = sum(p.numel() * p.element_size() for p in learner.network.parameters())
            adam_bytes = sum(
                p.numel() * p.element_size()
                for item in opt.state.values()
                for p in item.values()
                if isinstance(p, torch.Tensor)
            )
            with ledger.component("generate_and_score", "audit"):
                pred = predictions(learner, rows, audit_ids(bank, tasks, part, t))
            record = dict(
                stage=t,
                task=tasks[t - 1],
                rows=ids,
                trace=trace,
                predictions=pred,
                events=ledger.rows,
                update_seconds=ledger.seconds("update"),
                audit_seconds=ledger.seconds("audit"),
                model_bytes=model_bytes,
                optimizer_bytes=adam_bytes,
                peak_gpu_bytes=update_peak,
                peak_with_audit_bytes=torch.cuda.max_memory_allocated(),
            )
            # Publish the complete score file before the pointer to this task's model state.
            path = folder / f"stage-{t:02d}.json.gz"
            save(path, record)
            checkpoint(cp, learner, opt, key, t, memory=asdict(state))
            save(
                folder / "progress.json",
                dict(
                    stage=t,
                    horizon=h,
                    wall_seconds=perf_counter() - begin,
                    checkpoint_bytes=sum(p.stat().st_size for p in cp.latest().iterdir() if p.is_file()),
                ),
            )
            print(
                f"{h}/{order}/{policy} task {t}/{h}: update {record['update_seconds']:.2f}s, "
                f"audit {record['audit_seconds']:.2f}s, {len(pred)} answers, ETA {(through - t) * (perf_counter() - begin) / 60:.1f} min",
                flush=True,
            )


def calibrate():
    """Match supplemental learner time on development data, including small interleaved batches."""
    if (ROOT / "rates.json").exists():
        return
    bank = read(ROOT / "bank.json.gz")
    rows, tasks = bank["examples"], bank["orders"]["19"]["1"]
    first, second = (visible(rows, bank["tasks"][t]["train"]) for t in tasks[:2])
    dt = {p: read(folder_for(19, 1, p) / "stage-01.json.gz") for p in ("dream-quarter", "dream-full")}
    ratios, trials = {}, []
    current_tokens = sum(len(r["prompt"]) + len(r["answer"]) for r in second)
    for policy, target in (
        ("replay-quarter", "dream-quarter"),
        ("replay-full", "dream-full"),
        ("extra-current", "dream-full"),
    ):
        extra_sec = sum(
            e["seconds"]
            for e in dt[target]["events"]
            if e["component"]
            in ("dream_writing", "teacher_scoring", "interleaved_dreams", "final_consolidation")
        )
        expected = extra_sec * current_tokens / dt[target]["trace"]["incoming_tokens"]
        ratio = 1.0
        for attempt in range(3):
            learner = initialize()
            load_warm(learner)
            opt = optimizer(learner, CONFIG["stream"]["lr"])
            state = Memory(archive=list(first) if policy.startswith("replay") else [])
            ledger = Ledger()
            ingest(learner, opt, policy, second, state, 17, 2, ledger, {policy: ratio})
            seconds = sum(
                e["seconds"] for e in ledger.rows if e["component"] in ("extra_current", "historical_replay")
            )
            trials.append(dict(policy=policy, ratio=ratio, target_seconds=expected, actual_seconds=seconds))
            del learner, opt
            gc.collect()
            if 0.9 * expected <= seconds <= 1.1 * expected:
                break
            ratio *= expected / max(seconds, 1e-6)
        ratios[policy] = min(
            (x for x in trials if x["policy"] == policy), key=lambda x: abs(x["actual_seconds"] - expected)
        )["ratio"]
    save(ROOT / "rates.json", dict(signature=signature(), ratios=ratios, profiles=trials))
    print("Development supplemental-time calibration", ratios, flush=True)


def dispatch(action, args):
    """Dispatch a registered worker action from its manifest-defined arguments."""
    if action == "baseline":
        baseline(*map(int, args))
    elif action == "reference":
        references(*map(int, args))
    elif action == "reference-three-pass":
        references(*map(int, args), three_pass_only=True)
    elif action in ("trajectory", "momentum-control"):
        h, order, policy, through = args
        trajectory(int(h), int(order), policy, int(through), momentum_control=action == "momentum-control")
    elif action == "calibrate":
        calibrate()
    elif action == "preflight":
        from .preflight import preflight

        preflight()
    elif action in ("full-restart", "momentum-restart"):
        from .preflight import full_restart

        full_restart(*args, reset_final_momentum=action == "momentum-restart")
    elif action == "exposure-restart":
        from .exposure import registered
        from .preflight import full_restart

        policy, = args
        full_restart(policy, horizon=38, reset_final_momentum=policy.startswith("dream") and registered()["optimizer"] == "reset")
    elif action == "audit-batching":
        from .preflight import audit_batching

        audit_batching(*map(int, args))
    elif action == "analyze":
        from .analysis import analyze

        analyze(*map(int, args))
    else:
        raise SystemExit(f"Unknown CITB phase {action!r}")

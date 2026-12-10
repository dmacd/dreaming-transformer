"""Trace greedy PubMedQA answers at boundaries of the original first lesson."""
from collections import Counter
import json
from pathlib import Path
import sys
from unittest.mock import patch

from economics.accounting import Ledger
from economics.citb import policy as p
from economics.citb import training as tr
from economics.citb.files import CONFIG, ROOT, read
from economics.citb.worker import audit_ids, visible


def run(order, policy):
    split = "dev" if order == 1 else "test"
    seed = CONFIG["seeds"][str(order)]
    bank = read(ROOT / "bank.json.gz")
    tasks = bank["orders"]["19"][str(order)]
    task = tasks[0]
    rows, partitions = bank["examples"], bank["tasks"][task]
    record = read(ROOT / "trajectories" / "19" / str(order) / policy / "stage-01.json.gz")
    panel = partitions["test"] + partitions["test_extra"]
    common = set(panel)
    audit = audit_ids(bank, bank["orders"]["19"]["2"], "test", 1)
    width = CONFIG["stream"]["decode_batch"]
    groups = [g for g in tr.batches(sorted(set(audit), key=lambda i: (len(rows[i]["prompt"]), i)), width)
              if common.intersection(g)]
    learner = tr.initialize()
    tr.load_warm(learner)
    opt = tr.optimizer(learner, CONFIG["stream"]["lr"])
    observed, step = {}, 0
    ledger = Ledger()

    def snapshot(name, answers=None):
        if answers is None:
            answers = {}
            for group in groups:
                answers.update(tr.predictions(learner, rows, group))
        stats = {}
        for label, ids in (("primary25", partitions["test"]), ("all100", panel)):
            counts = Counter(answers[i][0].strip() for i in ids)
            stats[label] = dict(zero=counts["0"], one=counts["1"], other=len(ids)-counts["0"]-counts["1"],
                                mean_rouge_l=sum(answers[i][2] for i in ids)/len(ids))
        observed[name] = stats
        print("PHASE", order, policy, name, json.dumps(stats), flush=True)

    real_update, real_practice = p.update, p.practice

    def update(*args):
        nonlocal step
        result = real_update(*args)
        step += 1
        return result

    def practice(*args):
        component = args[-1]
        if component == "interleaved_dreams" and step == 39 and policy != "sequential" and order == 2:
            snapshot("last_supervised_update_before_interleaved")
        result = real_practice(*args)
        if component == "interleaved_dreams" and step == 38 and order == 2:
            snapshot("before_last_supervised_minibatch")
        if component == "interleaved_dreams" and step in (13, 26, 39) and order == 2:
            snapshot(f"after_pass_{step//13}_including_interleaved")
        return result

    if order == 2 and policy == "sequential":
        snapshot("shared_warm_on_stage_1_layout")
    with patch.object(p, "update", update), patch.object(p, "practice", practice):
        trace = p.ingest(learner, opt, policy, visible(rows, partitions["train"]), p.Memory(), seed, 1, ledger, {})
    pred_all = tr.predictions(learner, rows, audit_ids(bank, tasks, split, 1))
    if split == "test":
        snapshot("after_final_consolidation", pred_all)
    else:
        snapshot("after_final_consolidation")
    correct = sum(a == record["predictions"].get(i) for i, a in pred_all.items())
    newloss = [e["loss"] for e in ledger.rows if "loss" in e]
    oldloss = [e["loss"] for e in record["events"] if "loss" in e]
    verification = dict(same_trace=trace == record["trace"], n_objectives=len(newloss),
                        same_objectives=newloss == oldloss, n_archived_answers=len(record["predictions"]),
                        identical_answers=correct, identical_full_panel=pred_all == record["predictions"])
    print("RESULT", json.dumps(dict(order=order, seed=seed, policy=policy, test_task=task,
                                    common_panel_phases=observed, verification=verification)), flush=True)
    if not (verification["same_trace"] and verification["same_objectives"] and verification["identical_full_panel"]):
        raise RuntimeError("Instrumented training did not reproduce the archived run")


run(int(sys.argv[1]), sys.argv[2])

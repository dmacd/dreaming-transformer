"""Locate the order-3 break on the two affected panels in the original trajectory."""
from collections import Counter
import json
from statistics import mean
import sys
from unittest.mock import patch

from economics.accounting import Ledger
from economics.citb import policy as p, training as tr
from economics.citb.files import ROOT, CONFIG, read
from economics.citb.worker import audit_ids, visible

order, policy = int(sys.argv[1]), sys.argv[2]
seed = CONFIG["seeds"][str(order)]
bank = read(ROOT / "bank.json.gz")
tasks, rows = bank["orders"]["19"][str(order)], bank["examples"]
curiosity = bank["tasks"][tasks[1]]["test"]
deal = bank["tasks"][tasks[2]]["test"]
deal_all = deal + bank["tasks"][tasks[2]]["test_extra"]
target_ids = set(curiosity) | set(deal_all)
groups = [g for g in tr.batches(sorted(set(audit_ids(bank, tasks, "test", 3)), key=lambda i:(len(rows[i]["prompt"]),i)),
                                CONFIG["stream"]["decode_batch"]) if target_ids.intersection(g)]
learner = tr.initialize()
tr.load_warm(learner)
opt, state = tr.optimizer(learner, CONFIG["stream"]["lr"]), p.Memory()
observed, checks = {}, []


def snapshot(name, answers=None):
    if answers is None:
        answers = {}
        for group in groups:
            answers.update(tr.predictions(learner, rows, group))
    a = [answers[i][0].strip() for i in curiosity]
    data = dict(curiosity_25=dict(rouge_l=mean(answers[i][2] for i in curiosity),
                                  text_matches=sum(any(s == r.strip() for r in rows[i]["refs"]) for i,s in zip(curiosity,a)),
                                  repeated_no_problem=sum(s.lower().count("no problem")>1 for s in a),
                                  reached_token_limit=sum(answers[i][1]==128 for i in curiosity)))
    for label, ids in (("deal_25",deal), ("deal_100",deal_all)):
        counts = Counter(answers[i][0].strip() for i in ids)
        data[label] = dict(rouge_l=mean(answers[i][2] for i in ids),yes=counts["Yes"],no=counts["No"],
                           other=len(ids)-counts["Yes"]-counts["No"])
    observed[name] = data


for stage in (1,2,3):
    real_practice = p.practice
    steps = [0]
    ledger = Ledger()
    if stage == 3:
        snapshot("before_third_lesson")

    def observe(*args):
        result = real_practice(*args)
        if stage == 3 and args[-1] == "interleaved_dreams":
            steps[0] += 1
            if steps[0] in (13,26,38,39):
                snapshot(f"after_current_and_interleaved_step_{steps[0]}")
        return result

    train = bank["tasks"][tasks[stage-1]]["train"]
    with patch.object(p, "practice", observe):
        trace = p.ingest(learner,opt,policy,visible(rows,train),state,seed,stage,ledger,{})
    pred = tr.predictions(learner, rows, audit_ids(bank,tasks,"test",stage))
    original = read(ROOT / "trajectories" / "19" / str(order) / policy / f"stage-{stage:02d}.json.gz")
    losses = [e["loss"] for e in ledger.rows if "loss" in e]
    check = dict(stage=stage, same_trace=original["trace"]==trace, same_objectives=losses==[e["loss"] for e in original["events"] if "loss" in e],
                 n_objectives=len(losses), n_archived_answers=len(original["predictions"]), identical_full_panel=original["predictions"]==pred)
    checks.append(check)
    print("STAGE",order,policy,json.dumps(check),flush=True)
    if not (check["same_trace"] and check["same_objectives"] and check["identical_full_panel"]):
        raise RuntimeError("Instrumented run differed from the archived stage")
    if stage == 3:
        snapshot("after_final_consolidation",pred)
print("RESULT",json.dumps(dict(order=order, seed=seed, policy=policy, verification=checks, common_panel_phases=observed)),flush=True)

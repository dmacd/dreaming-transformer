"""Hold the pre-consolidation weights, dreams and optimizer variance fixed for one measured switch."""
import copy
import json
import sys
from unittest.mock import patch
from statistics import mean

import torch
from economics.accounting import Ledger
from economics.citb import policy as p, training as tr
from economics.citb.files import ROOT, CONFIG, read
from economics.citb.worker import audit_ids, visible

order, policy = int(sys.argv[1]), sys.argv[2]
assert order in (2,3) and policy=="dream-quarter"
seed=CONFIG["seeds"][str(order)]
bank=read(ROOT / "bank.json.gz")
tasks,rows=bank["orders"]["19"][str(order)],bank["examples"]
stage=1 if order==2 else 3
parts=bank["tasks"][tasks[stage-1]]
ids=parts["test"]+parts["test_extra"]
additional=bank["tasks"][tasks[1]]["test"] if order==3 else []
original=read(ROOT / "trajectories" / "19" / str(order) / policy / f"stage-{stage:02d}.json.gz")
audit=audit_ids(bank,tasks,"test",stage)
groups=[g for g in tr.batches(sorted(set(audit),key=lambda i:(len(rows[i]["prompt"]),i)),CONFIG["stream"]["decode_batch"])
        if set(ids+additional).intersection(g)]
learner=tr.initialize()
tr.load_warm(learner)
opt=tr.optimizer(learner,CONFIG["stream"]["lr"])
ledger=Ledger()
summary={}
checks={}
original_practice=p.practice


def snapshot(label,answers=None):
    if answers is None:
        answers={}
        for g in groups:
            answers.update(tr.predictions(learner,rows,g))
    summary[label]={}
    for name,panel in (("primary25",parts["test"]),("all100",ids)):
        labels=[answers[i][0].strip() for i in panel]
        expected=("1","0") if order==2 else ("Yes","No")
        counts={s:labels.count(s) for s in expected}
        summary[label][name]=dict(class_counts=counts, other=sum(s not in expected for s in labels),
                                  mean_rouge_l=mean(answers[i][2] for i in panel))
    if additional:
        labels=[answers[i][0].strip() for i in additional]
        summary[label]["curiosity_25"]=dict(mean_rouge_l=mean(answers[i][2] for i in additional),
                             repeated_no_problem=sum(s.lower().count("no problem")>1 for s in labels),
                             text_matches=sum(any(s==r.strip() for r in rows[i]["refs"]) for i,s in zip(additional,labels)))


def discard_gradient(optimizer,args,kwargs):
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            if parameter.grad is not None:
                parameter.grad.zero_()


def intervene(learner,opt,pool,count,rng,ledger,component):
    if component!="final_consolidation":
        return original_practice(learner,opt,pool,count,rng,ledger,component)
    snapshot("before_final")
    original_weights=copy.deepcopy(learner.network.state_dict())
    original_opt=copy.deepcopy(opt.state_dict())
    initial_rng=rng.get_state().clone()
    original_practice(learner,opt,pool,count,rng,ledger,component)
    final_rng=rng.get_state().clone()
    pred=tr.predictions(learner,rows,audit)
    snapshot("original",pred)
    checks["original_full_panel_identical"]=pred==original["predictions"]
    checks["n_archived_answers"]=len(pred)
    for branch in ("clear_adam_first_moment","zero_new_gradients"):
        learner.network.load_state_dict(original_weights)
        opt.load_state_dict(copy.deepcopy(original_opt))
        rng.set_state(initial_rng)
        if branch=="clear_adam_first_moment":
            for state in opt.state.values():
                state["exp_avg"].zero_()
        handle=opt.register_step_pre_hook(discard_gradient) if branch=="zero_new_gradients" else None
        try:
            original_practice(learner,opt,pool,count,rng,Ledger(),component)
        finally:
            if handle is not None:
                handle.remove()
        checks[branch+"_matched_sampling"]=torch.equal(rng.get_state(),final_rng)
        snapshot(branch)


memory=p.Memory()
for prior in range(1,stage):
    prior_ledger=Ledger()
    prior_trace=p.ingest(learner,opt,policy,visible(rows,bank["tasks"][tasks[prior-1]]["train"]),memory,seed,prior,prior_ledger,{})
    prior_record=read(ROOT / "trajectories" / "19" / str(order) / policy / f"stage-{prior:02d}.json.gz")
    checks[f"stage_{prior}_identical_training"]=(prior_trace==prior_record["trace"] and
        [e["loss"] for e in prior_ledger.rows if "loss" in e]==[e["loss"] for e in prior_record["events"] if "loss" in e])
with patch.object(p,"practice",intervene):
    trace=p.ingest(learner,opt,policy,visible(rows,parts["train"]),memory,seed,stage,ledger,{})
checks["original_trace_identical"]=trace==original["trace"]
checks["original_objectives_identical"]=[e["loss"] for e in ledger.rows if "loss" in e]==[e["loss"] for e in original["events"] if "loss" in e]
print("RESULT",json.dumps(dict(order=order,seed=seed,policy=policy,verification=checks,branches=summary)),flush=True)
if not all(checks.values()):
    raise RuntimeError("Original trajectory or held-fixed sampling differed")

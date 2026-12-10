"""Assemble the observed panel counts and verified, post-hoc checkpoint probes."""
import json
import os
from collections import Counter
from pathlib import Path
from statistics import mean

from economics.citb.analysis import estimate, weights, observations
from economics.citb.files import ROOT, CONFIG, read

scratch = Path(os.environ.get("CITB_DIAGNOSTICS", Path(__file__).resolve().parent))
bank = read(ROOT / "bank.json.gz")
rows = bank["examples"]
methods = ["sequential", "replay-quarter", "replay-full", "dream-quarter", "dream-full"]


def stage(order, method, step):
    return read(ROOT / "trajectories" / "19" / str(order) / method / f"stage-{step:02d}.json.gz")


def log(name):
    lines = (scratch / name).read_text().splitlines()
    return json.loads(next(s[7:] for s in lines if s.startswith("RESULT ")))


def rounded_interval(vector):
    obs = estimate(vector)
    return {k: round(obs[k], 4) for k in ("value", "low", "high")}


def score(d, ids):
    return round(mean(d[i][2] for i in ids), 4)


task = bank["orders"]["19"]["2"][0]
parts = bank["tasks"][task]
records = {m: stage(2, m, 1) for m in methods}
seq = records["sequential"]
assert all(r["rows"] == seq["rows"] and r["trace"]["current_batches"] == seq["trace"]["current_batches"] for r in records.values())
assert all(records[m]["predictions"] == seq["predictions"] and not records[m]["trace"]["supplemental_indices"] for m in methods if m.startswith("replay"))
assert records["dream-quarter"]["predictions"].keys() == seq["predictions"].keys()
panels = {}
for name, ids in (("plotted_25",parts["test"]),("other_75", parts["test_extra"]),("all_100",parts["test"] + parts["test_extra"])):
    refs = {i: rows[i]["refs"][0].strip() for i in ids}
    ref_count = Counter(refs.values())
    group = dict(references=dict(ref_count))
    for key in ("sequential","dream-quarter","dream-full"):
        answers = records[key]["predictions"]
        labels = {i:answers[i][0].strip() for i in ids}
        correct = Counter(refs[i] for i in ids if refs[i] == labels[i])
        assert all(answers[i][2] == 100*(refs[i] == labels[i]) for i in ids)
        group[key] = dict(predicted=dict(Counter(labels.values())), correct_by_class={c:correct[c] for c in sorted(ref_count)},
                          rouge_l=score(answers,ids),balanced_accuracy=round(100*mean(correct[c]/ref_count[c] for c in ref_count),4))
    w = weights(task,"test",ids)
    group["sequential_minus_either_dream_dose_paired_prompt_95pct"] = rounded_interval(
        observations(seq["predictions"],ids,w) - observations(records["dream-quarter"]["predictions"],ids,w))
    panels[name]=group


def practice_counts(record):
    events=record["events"]
    return {name:dict(updates=sum(e["component"]==name for e in events),
                      target_tokens=sum(e.get("target_tokens",0) for e in events if e["component"]==name))
            for name in ("current_training","interleaved_dreams","final_consolidation")}


after_two={}
for m in methods:
    tasks=bank["orders"]["19"]["2"][:2]
    ans=stage(2,m,2)["predictions"]
    after_two[m]={t:score(ans,bank["tasks"][t]["test"]) for t in tasks}

order3=bank["orders"]["19"]["3"]
curiosity,deal=order3[1:3]
cids=bank["tasks"][curiosity]["test"]
dealparts=bank["tasks"][deal]
third={}
for m in methods:
    second=stage(3,m,2)["predictions"]
    third_record=stage(3,m,3)
    third_pred=third_record["predictions"]
    afters=[third_pred[i][0].strip() for i in cids]
    w=weights(curiosity,"test",cids)
    result=dict(curiosity_after_lesson_two=score(second,cids),curiosity_after_lesson_three=score(third_pred,cids),
                curiosity_change_prompt_95pct=rounded_interval(observations(third_pred,cids,w)-observations(second,cids,w)),
                exact_text_matches=sum(any(s==r.strip() for r in rows[i]["refs"]) for s,i in zip(afters,cids)),
                distinct_answers=len(set(afters)),repeated_no_problem=sum(s.lower().count("no problem")>1 for s in afters),
                hit_128_token_limit=sum(third_pred[i][1]==128 for i in cids))
    for name,ids in (("plotted_25",dealparts["test"]),("all_100",dealparts["test"]+dealparts["test_extra"])):
        result["deal_"+name]=dict(score=score(third_pred,ids),predicted=dict(Counter(third_pred[i][0].strip() for i in ids)),
                                  references=dict(Counter(rows[i]["refs"][0] for i in ids)))
    if m.startswith("replay"):
        result["prior_training_example_presentations"]={t:sum(i//100==k for i in third_record["trace"]["supplemental_indices"]) for k,t in enumerate(order3[:2])}
    third[m]=result

diagnostics = [log(p.name) for p in sorted(scratch.glob("order-*.log"))]
controls = [log(p.name) for p in sorted(scratch.glob("momentum-*.log"))]
assert len(diagnostics)==6 and len(controls)==2
for d in diagnostics+controls:
    checks=d["verification"]
    for c in checks if isinstance(checks,list) else [checks]:
        assert all(x is True for x in c.values() if isinstance(x,bool))
out = dict(
    scope="Retrospective audit of two early separations in Figure 1, GPT-2 124M on the 19-task InstrDialog stream. Scores span 0 to 100.",
    campaign_signature=read(ROOT/"complete.json")["signature"],image=CONFIG["image"],source_revision=CONFIG["citb_revision"],
    methods="Original within-order predictions, training rows and minibatches are paired. The fixed 25-prompt panels supply Figure 1. Prompt intervals reuse the pilot's 2,000 paired bootstrap draws.",
    pubmedqa_order_2=dict(task=task,training_class_counts=dict(Counter(rows[i]["refs"][0] for i in parts["train"])),
        last_real_minibatch=[rows[seq["rows"][i]]["refs"][0] for i in seq["trace"]["current_batches"][-1]],
        identical_real_rows_and_batches=True,n_identical_sequential_and_replay_predictions=len(seq["predictions"]),
        incoming_prompt_tokens=sum(len(rows[i]["prompt"]) for i in parts["train"]),
        incoming_answer_and_eos_tokens=sum(len(rows[i]["answer"]) for i in parts["train"]),
        updates={k:practice_counts(records[k]) for k in ("sequential","dream-quarter","dream-full")},
        prompt_panels=panels,after_second_lesson_plotted_task_scores=after_two),
    third_lesson_order_3=dict(order=order3[:3],plotted_prompts_per_task=len(cids),by_method=third,
        curiosity_source=json.loads((scratch/"curiosity-source.json").read_text())),
    phase_probe="Snapshots use the original greedy decoder. Each evaluated prompt retains the companions and padding of its original boundary batch. The seed-17 PubMedQA comparison uses the same order-2 test layout as seed 101, and its published development answers were independently reproduced.",
    diagnostic_trajectories=diagnostics,
    optimizer_control="At the beginning of the final quarter-dose consolidation, restore the exact same weights, optimizer state and dream sampling generator for each branch. In one branch zero only Adam exp_avg. In another branch keep Adam's state and zero each new gradient immediately before opt.step(). The second-moment estimates, step counters, learning rate, samples, targets and number of updates start identical. No test results were used to select or alter the published policies. These interventions cover only the specified two task boundaries.",
    optimizer_controls=controls,
    reproduction="Cluster inputs are located under ~/dreaming-transformer-citb/run. The probe scripts and unrounded logs are in runs/citb-124m/diagnostics/early-scores in the local workspace."
)
print(json.dumps(out,indent=2,allow_nan=False))

"""Count released queries that can be added while retaining every assigned pilot row and demonstration."""
from collections import Counter, defaultdict
import json

import pyarrow as pa
from economics.citb.data import grouped, key
from economics.citb.fetch import ARROW, UNSEEN, WARM
from economics.citb.files import ROOT, RAW, digest, file_hash, read

bank = read(ROOT / "bank.json.gz")
manifest = read(ROOT / "data-manifest.json")
assert digest(bank) == manifest["bank_hash"]
files = {r["path"]: r["sha256"] for r in manifest["sources"]["files"]}
def verified(member):
    path = RAW / member
    assert file_hash(path) == files[member], member
    return path

short = bank["orders"]["19"]["1"]
long = bank["orders"]["38"]["1"]
assigned = {r["input_hash"] for r in bank["examples"].values()}
assert len(assigned)==len(bank["examples"])
templates = {}
def add_template(task, demos):
    if task not in templates:
        templates[task] = [key(d["input"]) for d in demos[:2]]

queries = {}
source_rows = {}
for task in sorted(long):
    source = read(verified(f"data/tasks/{task}.json"))
    add_template(task,source["Positive Examples"])
    if task in short:
        queries[task] = set(grouped(source["Instances"]))
        source_rows[task] = len(source["Instances"])

for split in ("train","dev","test","unseen"):
    member = f"{UNSEEN if split=='unseen' else WARM+'/'+split}/{ARROW}"
    eligible = set(bank["warm"][split])
    with pa.memory_map(str(verified(member))) as mapped:
        for batch in pa.ipc.open_stream(mapped):
            names = batch.column("Task").to_pylist()
            examples = batch.column("Positive Examples")
            for j,t in enumerate(names):
                if t in eligible and t not in templates:
                    add_template(t,examples[j].as_py())

demos = {h for hs in templates.values() for h in hs}
assert len(demos)==manifest["demonstration_inputs"] and demos.isdisjoint(assigned)
eligible_queries = {t: q-assigned-demos for t,q in queries.items()}
appears_in = defaultdict(set)
for t,choices in eligible_queries.items():
    for h in choices:
        appears_in[h].add(t)

per_task = {}
for t in short:
    p = bank["tasks"][t]
    current = len(p["train"])
    assert current==100 and all(bank["examples"][u]["input_hash"] in queries[t] for u in p["train"])
    extra=eligible_queries[t]
    per_task[t]=dict(raw_rows=source_rows[t],unique_source_queries=len(queries[t]),
                     pilot_train=current,retained_dev=len(p["dev"])+len(p["dev_extra"]),
                     retained_test=len(p["test"])+len(p["test_extra"]),
                     additional_eligible=len(extra),eligible_total=current+len(extra),
                     additional_exclusive_to_task=sum(len(appears_in[h])==1 for h in extra))

pair_counts=Counter(tuple(sorted(ts)) for ts in appears_in.values() if len(ts)>1)
cap_examples = {}
for cap in (100, 200, 500, 1000):
    # Fill from private queries first. Assign each shared query to at most one task.
    filled = {t:min(cap,r["pilot_train"]+r["additional_exclusive_to_task"]) for t,r in per_task.items()}
    for group,n in sorted(pair_counts.items()):
        for t in sorted(group,key=lambda t:(per_task[t]["eligible_total"],t)):
            take=min(cap-filled[t],n)
            filled[t]+=take
            n-=take
    total=sum(filled.values())
    upper=sum(min(cap,r["eligible_total"]) for r in per_task.values())
    assert total==upper, "The allocation must attain the sum of the per-task bounds at this cap"
    cap_examples[str(cap)]=dict(tasks_reaching_cap=sum(n==cap for n in filled.values()),distinct_training_examples=total)
print(json.dumps(dict(stream=19, source_revision=manifest["sources"]["revision"], bank_hash=manifest["bank_hash"],
         exclusion="Count unused labeled queries by the pilot's normalized input key. Exclude every assigned query across both streams, the shared initialization and the evaluation panels, plus all demonstration inputs eligible for rendered prompts.",
         frozen_query_count=len(assigned),excluded_demo_count=len(demos),pilot_distinct_training=sum(row["pilot_train"] for row in per_task.values()),
         additional_distinct_queries=len(appears_in), additional_task_query_pairs=sum(map(len,eligible_queries.values())),
         distinct_additional_with_multiple_tasks=sum(pair_counts.values()),
         shared_by_task_group=[dict(tasks=group,queries=n) for group,n in sorted(pair_counts.items())],
         feasible_training_totals_by_per_task_cap=cap_examples,tasks=per_task),indent=2))

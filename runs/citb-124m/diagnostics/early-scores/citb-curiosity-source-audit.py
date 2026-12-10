import json
import re

from economics.citb.data import grouped
from economics.citb.files import ROOT, RAW, read

bank = read(ROOT / "bank.json.gz")
task = "task576_curiosity_dialogs_answer_generation"
src = read(RAW / "data" / "tasks" / (task + ".json"))
instances = grouped(src["Instances"])
parts, rows = bank["tasks"][task], bank["examples"]


def words(s):
    return tuple(re.findall(r"\w+", s.casefold()))


train = {words(r) for i in parts["train"] for r in rows[i]["refs"]}
demo = {words(d["output"]) for d in src["Positive Examples"][:2]}
out = {"task":task,"definition":src["Definition"][0],
       "second_positive_demo_begins":src["Positive Examples"][1]["output"].split(",")[0]}
for name, ids in (("primary25", parts["test"]), ("all100", parts["test"] + parts["test_extra"])):
    counts = dict(raw_full_line=0, full_line_after_case_and_punctuation_normalization=0,
                  matches_any_training_answer=0, matches_either_demonstration_answer=0)
    for uid in ids:
        row=rows[uid]
        answers=[r.strip() for r in row["refs"]]
        lines={s.strip() for s in instances[row["input_hash"]]["input"].splitlines()}
        wordlines={words(line) for line in lines}
        counts["raw_full_line"]+=any(r in lines for r in answers)
        counts["full_line_after_case_and_punctuation_normalization"]+=any(words(r) in wordlines for r in answers)
        counts["matches_any_training_answer"]+=any(words(r) in train for r in answers)
        counts["matches_either_demonstration_answer"]+=any(words(r) in demo for r in answers)
    out[name]=counts
print(json.dumps(out))

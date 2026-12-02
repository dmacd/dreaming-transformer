"""Check that the registered output cap can express every development and preparation target."""

from pathlib import Path

from .protocol import ANSWER_CAP, CUTOFFS, load_worlds, save_json
from .runtime import tokenizer_for


def main():
    worlds, manifest = load_worlds(Path("/inputs/oaks-babi.json"))
    data = {}
    for name in ("gpt2", "qwen"):
        if not (Path("/results") / name / "warm" / "complete.json").exists():
            continue
        tokenizer = tokenizer_for(name)
        records = {}
        for split in ("preparation", "tuning"):
            answers = {q.target(stage) for w in manifest["splits"][split] for q in worlds[w].questions
                       for stage in range(1, max(CUTOFFS) + 1)}
            lengths = {s: len(tokenizer.encode(" " + s + "\n", add_special_tokens=False)) for s in sorted(answers)}
            records[split] = dict(distinct_targets=len(lengths), longest_tokens=max(lengths.values()),
                                  beyond_cap=sum(n > ANSWER_CAP for n in lengths.values()))
        data[name] = records
    save_json(Path("/results/acceptance/answer-cap.json"), dict(new_tokens=ANSWER_CAP, models=data))
    if any(row["beyond_cap"] for model in data.values() for row in model.values()):
        raise ValueError("The fixed cap clips a known target")


if __name__ == "__main__":
    main()

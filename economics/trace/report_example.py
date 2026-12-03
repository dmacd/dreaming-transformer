"""Recover one illustrated train/test pair with the tokenizer and traces used in TRACE."""
import gzip
import json
from pathlib import Path

from economics.protocol import read_json
from economics.runtime import tokenizer_for
from economics.trace.model import Format
from economics.trace.policy import Demonstrations
from economics.trace.settings import setting
from economics.trace.stream import CONFIRM, Stream


def token_example(root: Path, stream: Stream) -> dict:
    """Trace the first numerical-commonsense arrival of the second confirmation schedule."""
    seed = CONFIRM[1]
    schedule = stream.schedule(seed)
    visit = next(v for v in schedule if v.source == "NumGLUE-cm")
    chosen = read_json(root / "frozen.json")["selected"]
    row = stream.train[visit.source][visit.rows[0]]
    question = min(stream.panels[visit.source], key=lambda q: (len(q.prompt), q.id))
    fmt = Format(tokenizer_for("qwen"))
    training = fmt.training(row)
    prompt = fmt.prompt(question.prompt)
    predictions = {}
    for family in ("dt", "retrieval"):
        path = root / "trajectories/confirmation" / f"{family}-{chosen[family]}" / str(seed)
        with gzip.open(path / f"stage-{visit.stage:02d}.json.gz", "rt") as handle:
            stage = json.load(handle)
        assert tuple(stage["rows"]) == visit.rows
        predictions[family] = next(r["text"] for r in stage["audits"] if r["id"] == question.id and r["source"] == visit.source)
        if family == "dt":
            assert stage["trace"]["lengths"][0] == list(fmt.lengths(row))

    index = Demonstrations(setting("retrieval", chosen["retrieval"]))
    for arrival in schedule[:visit.stage]:
        index.add(arrival.stage, [stream.train[arrival.source][i] for i in arrival.rows], fmt)
    demos = index.context(question.prompt, fmt)
    # Recover source provenance from the exact token blocks returned to the frozen reader.
    blocks, offset = [], 0
    while offset < len(demos):
        matches = [p for p in index.passages if tuple(demos[offset:offset + len(p.tokens)]) == p.tokens]
        if not matches or len({p.tokens for p in matches}) != 1:
            raise ValueError("Demonstration tokens do not identify a unique block")
        width = len(matches[0].tokens)
        origins = [[p.cutoff, schedule[p.cutoff - 1].rows[p.offset]] for p in matches]
        blocks.append(dict(tokens=width, possible_train_rows=origins))
        offset += width
    return dict(seed=seed, arrival=visit.stage, source=visit.source, train_rows=list(visit.rows),
                prefix=fmt.tok.decode(fmt.prefix), suffix=fmt.tok.decode(fmt.suffix), stop=fmt.stop,
                prefix_ids=list(fmt.prefix), suffix_ids=list(fmt.suffix), pad=fmt.tok.pad_token_id,
                train=dict(row=visit.rows[0], **row, ids=list(training.tokens), labels=list(training.labels)),
                test=dict(id=question.id, prompt=question.prompt, answers=question.answers, ids=prompt, generated=predictions),
                retrieval=dict(blocks=blocks, ids=fmt.prompt(question.prompt, demos), evidence_tokens=len(demos)))

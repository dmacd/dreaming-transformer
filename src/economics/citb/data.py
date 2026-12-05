"""Prepare immutable, prompt-disjoint supervised data and learner-blind evaluation panels."""

from collections import Counter, defaultdict
import hashlib
import random
import unicodedata

from .fetch import ARROW, SPLITS, UNSEEN, WARM, order_path
from .files import CONFIG, RAW, ROOT, digest, read, save


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def key(text: str) -> str:
    return hashlib.sha256(normalized(text).encode()).hexdigest()


def seed_for(*parts) -> int:
    return int(digest(parts)[:16], 16)


def prompt_tokens(encode, definition, demonstrations, query):
    """Keep the query and answer marker, fit the definition next, then whole demonstrations."""
    room = CONFIG["context"] - CONFIG["answer_limit"]
    head, tail = encode("\nInput: "), encode("\nOutput:")
    question = encode(query)
    limit = room - len(head) - len(tail)
    if len(question) > limit:
        front = (limit + 1) // 2
        question = question[:front] + question[-(limit - front) :]
    remaining = limit - len(question)
    source = encode("Definition: " + definition.strip() + "\n")
    intro = source[:remaining]
    count = 0
    for demo in demonstrations[:2]:
        section = encode(
            f"\nPositive example {count + 1}\nInput: {demo['input'].strip()}\nOutput: {demo['output'].strip()}\n"
        )
        if len(intro) + len(section) <= remaining:
            intro = intro + section
            count += 1
    return intro + head + question + tail, (
        len(encode(query)) - len(question),
        len(source) - min(len(source), remaining),
        count,
    )


def grouped(instances):
    """Group normalized inputs while preserving all answer references and source identities."""
    rows = {}
    for item in instances:
        ref = item["output"]
        refs = [ref] if isinstance(ref, str) else ref
        prompt_key = key(item["input"])
        if not refs or not normalized(item["input"]):
            continue
        if prompt_key not in rows:
            rows[prompt_key] = dict(input=item["input"], refs=[], source_ids=[])
        row = rows[prompt_key]
        row["source_ids"].append(item.get("id", prompt_key))
        row["refs"] = list(dict.fromkeys([*row["refs"], *refs]))
    return rows


def encoded_example(encode, eos, template, raw_key, row):
    """Build an answer-masked example and its truncation counts using the common prompt contract."""
    full, trunc = prompt_tokens(encode, *template, row["input"])
    answers = row["refs"]
    target = encode(" " + answers[0].strip())
    cap = CONFIG["answer_limit"] - 1
    example = dict(
        prompt=full,
        answer=target[:cap] + [eos],
        refs=answers,
        source_ids=row["source_ids"],
        input_hash=raw_key,
    )
    return example, dict(
        rows=1,
        query_clipped=int(trunc[0] > 0),
        query_tokens_lost=trunc[0],
        definition_clipped=int(trunc[1] > 0),
        demonstrations=trunc[2],
        answer_clipped=int(len(target) > cap),
        input_tokens=len(full),
        answer_tokens=min(len(target), cap) + 1,
    )


def prepare() -> None:
    """Reserve disjoint panels, tokenize the learner inputs and freeze every assignment in a manifest."""
    import pyarrow as pa
    from functools import lru_cache
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        CONFIG["model"], revision=CONFIG["model_revision"], local_files_only=True
    )

    @lru_cache(maxsize=4096)
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False, verbose=False)

    orders = {
        str(h): {str(o): (RAW / order_path(h, o)).read_text().splitlines() for o in (1, 2, 3)}
        for h in (19, 38)
    }
    short, long = (set(orders[str(h)]["1"]) for h in (19, 38))
    initial = set((RAW / SPLITS / "multitask_100_train_tasks.txt").read_text().splitlines())
    unseen = set((RAW / SPLITS / "test_tasks.txt").read_text().splitlines())
    if (len(short), len(long), len(initial), len(unseen), len(initial & long)) != (19, 38, 100, 119, 6):
        raise ValueError("Unexpected release membership")
    if not short < long or short & initial or unseen & (initial | long):
        raise ValueError("Unexpected task overlap")
    for h, order in orders.items():
        if any(len(v) != int(h) or set(v) != set(order["1"]) for v in order.values()):
            raise ValueError("Invalid task permutation")

    templates, inputs, demo_keys = {}, {}, set()

    def template(task, source):
        if task not in templates:
            demos = source["Positive Examples"][:2]
            templates[task] = (source["Definition"][0], demos)
            demo_keys.update(key(d["input"]) for d in demos)

    for task in sorted(long):
        source = read(RAW / "data" / "tasks" / (task + ".json"))
        template(task, source)
        inputs[task] = grouped(source["Instances"])

    released = {}
    observed_warm = Counter()
    for split in ("train", "dev", "test", "unseen"):
        path = RAW / (UNSEEN if split == "unseen" else f"{WARM}/{split}") / ARROW
        by_task = defaultdict(list)
        with pa.memory_map(str(path)) as mapped:
            for batch in pa.ipc.open_stream(mapped):
                for row in batch.to_pylist():
                    task = row["Task"]
                    if split == "train":
                        observed_warm[task] += 1
                    if task in (unseen if split == "unseen" else initial - long):
                        template(task, row)
                        by_task[task].append(row["Instance"])
        released[split] = {task: grouped(rows) for task, rows in by_task.items()}
    if set(observed_warm) != initial or set(released["unseen"]) != unseen:
        raise ValueError("Arrow membership differs from the task lists")

    used = set(demo_keys)
    panels, examples, stats = {}, {}, defaultdict(Counter)

    def store(task, pairs, role):
        ids = []
        for raw_key, row in pairs:
            uid = task + "/" + raw_key
            examples[uid], counts = encoded_example(encode, tokenizer.eos_token_id, templates[task], raw_key, row)
            ids.append(uid)
            used.add(raw_key)
            stats[(task, role)].update(counts)
        return ids

    warm = {}

    def take_warm(role, limit):
        warm[role] = {}
        for task, rows in sorted(released[role].items(), key=lambda pair: (len(pair[1]), pair[0])):
            choices = sorted((k, v) for k, v in rows.items() if k not in used)
            random.Random(seed_for(CONFIG["split_seed"], task, role)).shuffle(choices)
            warm[role][task] = store(task, choices[:limit], "warm_" + role)

    # Reserve external evaluation before sampling the stream. For example, two
    # different country instructions share nearly their entire set of inputs.
    take_warm("test", CONFIG["external_rows_per_task"])
    take_warm("dev", CONFIG["warmup"]["dev_per_task"])
    take_warm("unseen", CONFIG["external_rows_per_task"])
    # Give scarce sources first choice of cross-task shared prompts. No normalized
    # input can be in two training/evaluation sets, even under different task names.
    for task in sorted(long, key=lambda t: (len(inputs[t]), t)):
        choices = sorted((k, v) for k, v in inputs[task].items() if k not in used)
        random.Random(seed_for(CONFIG["split_seed"], task)).shuffle(choices)
        panel = panels[task] = {}
        small, large = CONFIG["monitor_rows"], CONFIG["milestone_rows"]
        for role, size in (
            ("dev", small),
            ("test", small),
            ("train", CONFIG["train_rows"]),
            ("test_extra", large - small),
            ("dev_extra", large - small),
        ):
            panel[role] = store(task, choices[:size], role)
            choices = choices[size:]
        if min(len(panel["dev"]), len(panel["test"])) != small or not panel["train"]:
            raise ValueError(f"Insufficient distinct inputs for {task}")

    take_warm("train", 100)
    empty = {role: [t for t, ids in group.items() if not ids] for role, group in warm.items()}
    if set(warm["train"]) != initial - long or any(empty.values()):
        raise ValueError(
            f"Missing disjoint examples by panel {empty}, missing training tasks {sorted(initial - long - set(warm['train']))}"
        )
    hashes = [row["input_hash"] for row in examples.values()]
    if len(hashes) != len(set(hashes)) or set(hashes) & demo_keys:
        raise ValueError("A used query overlaps another example or a public demonstration")
    bank = dict(orders=orders, tasks=panels, warm=warm, examples=examples)
    summary = dict(
        config=CONFIG,
        bank_hash=digest(bank),
        sources=read(ROOT / "sources.json"),
        excluded_training_rows={t: observed_warm[t] for t in sorted(initial & long)},
        roles={t: {k: len(v) for k, v in p.items()} for t, p in panels.items()},
        warm_counts={k: {t: len(v) for t, v in p.items()} for k, p in warm.items()},
        truncation=[dict(task=t, role=r, **s) for (t, r), s in sorted(stats.items())],
        prompt_overlap=0,
        demonstration_overlap=0,
        demonstration_inputs=len(demo_keys),
    )
    save(ROOT / "bank.json.gz", bank)
    save(ROOT / "data-manifest.json", summary)
    print(
        f"Prepared {len(hashes)} distinct inputs across 38 stream, 94 initialization and 119 unseen tasks",
        flush=True,
    )

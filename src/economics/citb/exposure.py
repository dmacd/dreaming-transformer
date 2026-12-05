"""Increase stream training exposure while keeping the entire original sample bank as a prefix."""

from collections import Counter
from functools import lru_cache
import random

from .data import encoded_example, grouped, key, seed_for
from .fetch import ARROW, UNSEEN, WARM
from .files import CONFIG, RAW, ROOT, digest, file_hash, read, save


def allocate(candidates, current, cap, seed):
    """Use task-exclusive queries first, then assign scarce shared queries in a deterministic order."""
    frequency = Counter(h for pool in candidates.values() for h in pool)
    taken, result = set(), {}
    for task in sorted(current, key=lambda t: (len(candidates[t]) + current[t], t)):
        pool = sorted(candidates[task])
        random.Random(seed_for(seed, task, "expanded-training")).shuffle(pool)
        available = [h for h in pool if h not in taken]
        available.sort(key=lambda h: frequency[h] > 1)
        selected = available[: cap - current[task]]
        result[task] = selected
        taken.update(selected)
    for task, chosen in result.items():
        if len(chosen) != min(cap - current[task], len(candidates[task])):
            raise ValueError(
                f"Shared inputs prevented this allocation from reaching the individual bound for {task}"
            )
    return result


def expand_bank():
    """Append unused training queries while preserving every original assignment, token, and reference."""
    import pyarrow as pa
    from transformers import AutoTokenizer

    parent = ROOT / "parent"
    data = read(parent / "data-manifest.json")
    bank = read(parent / "bank.json.gz")
    if digest(bank) != data["bank_hash"]:
        raise ValueError("The original bank differs from its manifest")
    files = {r["path"]: r["sha256"] for r in data["sources"]["files"]}

    def verified(member):
        path = RAW / member
        if file_hash(path) != files[member]:
            raise ValueError(f"Released source differs from the recorded input: {member}")
        return path

    sources, templates, demo_hashes = {}, {}, set()
    for task in bank["tasks"]:
        source = read(verified(f"data/tasks/{task}.json"))
        demos = source["Positive Examples"][:2]
        templates[task] = (source["Definition"][0], demos)
        demo_hashes.update(key(d["input"]) for d in demos)
        sources[task] = grouped(source["Instances"])

    seen_templates = set(templates)
    for part in ("train", "dev", "test", "unseen"):
        folder = UNSEEN if part == "unseen" else f"{WARM}/{part}"
        allowed = set(bank["warm"][part])
        with pa.memory_map(str(verified(f"{folder}/{ARROW}"))) as mapped:
            for batch in pa.ipc.open_stream(mapped):
                demos = batch.column("Positive Examples")
                for j, task in enumerate(batch.column("Task").to_pylist()):
                    if task in allowed and task not in seen_templates:
                        seen_templates.add(task)
                        demo_hashes.update(key(d["input"]) for d in demos[j].as_py()[:2])

    assigned = {v["input_hash"] for v in bank["examples"].values()}
    if (
        len(assigned) != len(bank["examples"])
        or assigned & demo_hashes
        or len(demo_hashes) != data["demonstration_inputs"]
    ):
        raise ValueError("Original normalized query or demonstration isolation failed")
    initial = {t: len(p["train"]) for t, p in bank["tasks"].items()}
    available = {t: set(pool) - assigned - demo_hashes for t, pool in sources.items()}
    additions = allocate(available, initial, CONFIG["train_rows"], CONFIG["split_seed"])

    tokenizer = AutoTokenizer.from_pretrained(
        CONFIG["model"], revision=CONFIG["model_revision"], local_files_only=True
    )

    @lru_cache(maxsize=4096)
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False, verbose=False)

    counts = {
        (r["task"], r["role"]): Counter({k: v for k, v in r.items() if k not in ("task", "role")})
        for r in data["truncation"]
    }
    for t, hashes in additions.items():
        for h in hashes:
            uid = t + "/" + h
            example, stats = encoded_example(encode, tokenizer.eos_token_id, templates[t], h, sources[t][h])
            bank["examples"][uid] = example
            bank["tasks"][t]["train"].append(uid)
            counts[t, "train"].update(stats)

    # Reconstruct the entire original bank from the new bank, including tokenized examples and their order.
    projected = dict(
        orders=bank["orders"],
        warm=bank["warm"],
        examples={uid: v for uid, v in bank["examples"].items() if v["input_hash"] in assigned},
        tasks={t: {**roles, "train": roles["train"][: initial[t]]} for t, roles in bank["tasks"].items()},
    )
    if digest(projected) != data["bank_hash"]:
        raise ValueError("The enlarged bank changed an original training row or evaluation panel")
    final_hashes = [r["input_hash"] for r in bank["examples"].values()]
    if len(set(final_hashes)) != len(final_hashes) or set(final_hashes) & demo_hashes:
        raise ValueError("Expanded training overlaps another assigned input or a demonstration")
    exposure = dict(
        parent_bank_hash=data["bank_hash"],
        parent_reconstruction_hash=digest(projected),
        original_queries=len(assigned),
        eligible_demonstration_queries=len(demo_hashes),
        train_cap=CONFIG["train_rows"],
        original_distinct_train=sum(initial.values()),
        distinct_train=sum(len(p["train"]) for p in bank["tasks"].values()),
        tasks_reaching_cap=sum(len(p["train"]) == CONFIG["train_rows"] for p in bank["tasks"].values()),
        per_task={
            t: dict(
                original=initial[t],
                eligible_additions=len(available[t]),
                added=len(hs),
                train=initial[t] + len(hs),
            )
            for t, hs in additions.items()
        },
    )
    data.update(
        config=CONFIG,
        bank_hash=digest(bank),
        exposure=exposure,
        roles={t: {k: len(v) for k, v in p.items()} for t, p in bank["tasks"].items()},
        truncation=[dict(task=t, role=role, **v) for (t, role), v in sorted(counts.items())],
    )
    save(ROOT / "bank.json.gz", bank)
    save(ROOT / "data-manifest.json", data)
    print(
        f"Retained {len(assigned)} original inputs. {exposure['distinct_train']} distinct training examples; "
        f"{exposure['tasks_reaching_cap']}/38 tasks reach {CONFIG['train_rows']}.",
        flush=True,
    )


def registered():
    """Bind the larger exposure to the new bank and the optimizer and replay budgets selected previously."""
    spec = read(ROOT / "exposure-registration.json")
    bank_hash = read(ROOT / "data-manifest.json")["bank_hash"]
    frozen = read(ROOT / "frozen.json")
    if (
        spec["signature"] != digest([CONFIG, bank_hash])
        or spec["bank_hash"] != bank_hash
        or frozen["signature"] != spec["signature"]
        or frozen["registration"] != digest(spec)
        or spec["replay_and_extra_ratios"] != read(ROOT / "rates.json")["ratios"]
    ):
        raise ValueError("The exposure, optimizer or data assignment differs from its frozen registration")
    return spec

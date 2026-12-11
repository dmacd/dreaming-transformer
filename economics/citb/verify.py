"""Independently reconcile the published matrices, exposures, dream counts and ledgers."""

from collections import Counter
from math import isclose

from .files import CONFIG, ROOT, digest, read


def verify(studies):
    """Independently reconcile split membership, common training passes, causal practice and every matrix cell."""
    bank = read(ROOT / "bank.json.gz")
    manifest = read(ROOT / "data-manifest.json")
    if digest(bank) != manifest["bank_hash"]:
        raise ValueError("Prepared bank hash mismatch")
    ids = [uid for parts in bank["tasks"].values() for group in parts.values() for uid in group]
    ids.extend(uid for groups in bank["warm"].values() for group in groups.values() for uid in group)
    if set(ids) != set(bank["examples"]) or len({bank["examples"][uid]["input_hash"] for uid in ids}) != len(
        ids
    ):
        raise ValueError("Input groups overlap or are missing")
    totals = Counter()
    max_error = 0.0
    restart_checks = {}
    for policy in ("dream-full", "replay-full"):
        probe = read(ROOT / "full-restarts" / (policy + ".json"))
        horizon = probe.get("horizon", 19)
        recorded = read(ROOT / f"trajectories/{horizon}/1" / policy / "stage-02.json.gz")
        fields = dict(
            trace=digest(recorded["trace"]),
            predictions=digest(recorded["predictions"]),
            objectives=digest([e["loss"] for e in recorded["events"] if "loss" in e]),
        )
        if any(probe["hashes"][name] != value for name, value in fields.items()):
            raise ValueError(f"The full {policy} restart test differs from the measured stream")
        restart_checks[policy] = probe
    for study in studies:
        h, order, tasks = study["horizon"], study["order"], study["tasks"]
        primary = {t: bank["tasks"][t][study["split"]] for t in tasks}
        matrix = {(r["policy"], r["stage"], r["task"]): r["value"] for r in study["matrix"]}
        for t, task in enumerate(tasks, 1):
            expected_ids = bank["tasks"][task]["train"]
            n = len(expected_ids)
            seen = sum(len(bank["tasks"][old]["train"]) for old in tasks[: t - 1])
            batch_trace = None
            for policy in CONFIG["policies"]:
                row = read(ROOT / "trajectories" / str(h) / str(order) / policy / f"stage-{t:02d}.json.gz")
                trace = row["trace"]
                if row["model_bytes"] != 4 * 124_439_808:
                    raise ValueError("Learner storage differs from the FP32 parameters of GPT-2 124M")
                if row["rows"] != expected_ids or row["task"] != task:
                    raise ValueError("Different incoming examples")
                batches = trace["current_batches"]
                sequence = [x for batch in batches for x in batch]
                if len(sequence) != 3 * n or any(
                    sorted(sequence[k * n : (k + 1) * n]) != list(range(n)) for k in range(3)
                ):
                    raise ValueError("Incomplete current-task passes")
                if batch_trace is not None and batches != batch_trace:
                    raise ValueError("Mismatched paired minibatches")
                batch_trace = batches
                extra = trace["supplemental_indices"]
                if extra and (min(extra) < 0 or max(extra) >= (seen if policy.startswith("replay") else n)):
                    raise ValueError("Practice used an unreleased example")
                if policy == "extra-current" and any(
                    len(set(extra[k : k + n])) != len(extra[k : k + n]) for k in range(0, len(extra), n)
                ):
                    raise ValueError("Extra current pass repeated an example before its shuffle completed")
                if trace["archive_rows"] != (seen + n if policy.startswith("replay") else 0):
                    raise ValueError("Incorrect retained real archive")
                if policy.startswith("dream"):
                    night = CONFIG["night"]
                    denominator = (
                        night["incoming"] * night["length"] * (4 if policy == "dream-quarter" else 1)
                    )
                    incoming = study["series"][policy][t - 1]["cumulative_incoming_tokens"]
                    previous = incoming - trace["incoming_tokens"]
                    for name, cfg in (
                        ("written", "written"),
                        ("interleaved", "interleaved"),
                        ("final", "final"),
                    ):
                        expected = incoming * night[cfg] // denominator - previous * night[cfg] // denominator
                        if expected != trace[name]:
                            raise ValueError(
                                f"{policy} task {t} {name}: expected {expected}, observed {trace[name]}"
                            )
                for role in ("update", "audit"):
                    charged = sum(e["seconds"] for e in row["events"] if e["role"] == role)
                    if not isclose(charged, row[role + "_seconds"], abs_tol=1e-9):
                        raise ValueError("Unreconciled resource ledger")
                for other, panel in primary.items():
                    score = sum(row["predictions"][uid][2] for uid in panel) / len(panel)
                    max_error = max(max_error, abs(matrix[policy, t, other] - score))
                    totals["matrix_cells_recomputed"] += 1
                totals["policy_task_boundaries"] += 1
                totals["scored_answers"] += len(row["predictions"])
        totals["complete_policy_trajectories"] += len(CONFIG["policies"])
    if max_error > 1e-8:
        raise ValueError("Raw prompt scores differ from task means")
    return dict(
        bank_hash=manifest["bank_hash"],
        model_parameters=124_439_808,
        full_task_restart=restart_checks,
        generation_batch_check=read(ROOT / "generation-batch-check.json"),
        unique_inputs=len(ids),
        maximum_score_error=max_error,
        **totals,
    )

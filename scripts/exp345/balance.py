"""Predeclared sampling policy for the replacement Experiment 5 streams."""

import re

SOURCES = ("news", "science", "reference", "code")
TARGET = {"train": 152, "holdout": 8, "month": 32}
PROBE_RESERVE = 24
QUESTIONS = 5
POLICY = {
    "version": "balanced-v1",
    "target_per_category": TARGET,
    "extra_unseen_probe_windows_at_most": PROBE_RESERVE,
    "questions_per_category_per_side": QUESTIONS,
    "train_limits": {s: [120, 152 if s == "code" else 168] for s in SOURCES},
}


def allocate(available):
    """Share only genuine shortages among non-code categories within the same day."""
    limits = POLICY["train_limits"]
    counts = {s: min(TARGET["train"], available[s]) for s in SOURCES}
    while sum(counts.values()) < 608:
        choices = [s for s in SOURCES if counts[s] < min(limits[s][1], available[s])]
        if not choices:
            break
        counts[min(choices, key=counts.get)] += 1
    if sum(counts.values()) != 608 or any(counts[s] < limits[s][0] for s in SOURCES):
        raise ValueError(f"Insufficient same-day coverage for bounded quotas: {available}")
    return counts


def validate_balance(manifest):
    if tuple(manifest["sources"]) != SOURCES or manifest.get("source_balance") != POLICY:
        raise ValueError("Expected the four-category Experiment 5 stream")
    months = {d[:7] for d in manifest["dates"]}
    if manifest["monthly"] != {f"month/{m}/{s}": TARGET["month"] for m in months for s in SOURCES}:
        raise ValueError("Unequal or missing monthly banks")
    for day in manifest["dates"]:
        counts = manifest["volume"][day]
        if set(counts) != set(SOURCES) or sum(v["train"] for v in counts.values()) != 608:
            raise ValueError(f"Invalid source totals on {day}")
        for s, (low, high) in POLICY["train_limits"].items():
            if not low <= counts[s]["train"] <= high or counts[s]["holdout"] != TARGET["holdout"]:
                raise ValueError(f"Out-of-bounds {s} mix on {day}")


def scope_issue(q):
    """Check for references requiring the reader to have the source open."""
    question = q["question"].strip()
    if re.search(r"\b(?:line|lines)\s*#?\d+|\b(?:above|following|given|provided|this) (?:code|line|study|report|example|snippet|function|article|sentence)\b", question, re.I):
        return "Question depends on a local line number or unnamed excerpt."
    if re.search(r"\b(?:the|this) (?:study|paper|article|report|experiment|passage|excerpt|research|source|snippet|code|function|struct|paragraph)\s*\?$", question, re.I):
        return "Question names no identifiable source for the requested fact."
    if not question.endswith("?"):
        return "Question not complete."
    return None

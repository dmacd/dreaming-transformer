"""Metrics derived from the immutable night records."""

from statistics import mean


FIRST_NIGHT = {"code": 1, "german": 7, "dutch": 15, "pubmed": 21, "french": 27}
PHASE_END = {"code": 6, "german": 12, "dutch": 20, "pubmed": 26, "french": 27}


def ce(record: dict, domain: str) -> float:
    return record["eval"][domain]["ce"]


def summarize(records: list[dict]) -> dict:
    if [row["night"] for row in records] != list(range(39)):
        raise ValueError("The 38-day summary needs every night from 0 through 38")
    learned = {domain: ce(records[night], domain) for domain, night in PHASE_END.items()}
    end = {domain: ce(records[-1], domain) for domain in PHASE_END}
    taught = {domain: learned[domain] - ce(records[FIRST_NIGHT[domain] - 1], domain) for domain in PHASE_END}
    return {
        "learned": mean(learned.values()), "end": mean(end.values()),
        "lost": mean(end.values()) - mean(learned.values()),
        "web_end": ce(records[-1], "web"), "web_rise": ce(records[-1], "web") - ce(records[0], "web"),
        "c4_end": ce(records[-1], "c4"), "c4_rise": ce(records[-1], "c4") - ce(records[0], "c4"),
        "dutch_lost": end["dutch"] - learned["dutch"], "french_lost": end["french"] - learned["french"],
        "drift": records[-1]["drift"], "kl_bed": mean(row["kl_bed"]["0"] for row in records[1:]),
        "taught": taught,
        "optimizer_steps": mean(row["text_batches"] + row["dream_batches"] + row["rem_batches"]
                                + row.get("replay_batches", 0) for row in records[1:]),
        "seconds_per_day": mean(row.get("seconds_total", row["seconds"]) for row in records[1:]),
        "peak_memory_gb": max(row["peak_mem_gb"] for row in records[1:]),
    }

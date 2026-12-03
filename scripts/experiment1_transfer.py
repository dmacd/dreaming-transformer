"""Measure transfer at subject boundaries from held-out predictions and the supplied curriculum."""

from itertools import groupby


def subject_phases(calendar: list[dict]) -> dict[str, list[tuple[int, int]]]:
    """Find every contiguous interval containing a subject, including mixed teaching days."""
    subjects = dict.fromkeys(domain for day in calendar for domain in day["sources"])
    phases = {}
    for domain in subjects:
        intervals = []
        for present, group in groupby(calendar, key=lambda day: domain in day["sources"]):
            if present:
                days = [day["day"] for day in group]
                intervals.append((days[0], days[-1]))
        phases[domain] = intervals
    return phases


def transfer(rows: list[dict], calendar: list[dict]) -> dict:
    """Report forward transfer before first exposure and backward transfer during each gap in exposure.

    Each value is starting loss minus ending loss on the same held-out passages. For example, code is
    taught on days 1–6 and returns on day 13. Its first completed gap is measured at nights 6 and 12.
    An unfinished gap ends at the most recent available night and is explicitly marked as open.
    """
    latest = rows[-1]["night"]
    if [r["night"] for r in rows] != list(range(latest + 1)) or latest > len(calendar):
        raise ValueError("Transfer measurement requires consecutive nightly records from the base model")
    def score(night, subject):
        return rows[night]["eval"][subject]["ce"]

    result = {}
    for subject, phases in subject_phases(calendar).items():
        first, phase_end = phases[0]
        before = min(latest, first - 1)
        taught_until = min(latest, phase_end)
        result[subject] = {
            "first_day": first,
            "forward": {"through_night": before, "final_before_exposure": latest >= first - 1,
                        "gain": score(0, subject) - score(before, subject)},
            "first_phase_gain": score(first - 1, subject) - score(taught_until, subject) if latest >= first else None,
            "gaps": [],
        }
        for i, (_, end) in enumerate(phases):
            next_day = phases[i + 1][0] if i + 1 < len(phases) else len(calendar) + 1
            through = min(latest, next_day - 1)
            if through > end:
                result[subject]["gaps"].append({
                    "last_taught_night": end, "through_night": through, "complete": latest >= next_day - 1,
                    "gain": score(end, subject) - score(through, subject),
                })
    return result

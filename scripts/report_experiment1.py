"""Report the 38-day comparison using only completed, verified runs."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev

from dreaming_transformer.metrics import PHASE_END, ce, summarize
from experiment1_transfer import transfer
from run_7b_pilot import CORE, NIGHT, PLAIN, read_json, write_json, write_text
from run_experiment1 import ORDER


LABELS = dict(zip(ORDER, ("Nightly dreams", "Ordinary training",
                           "Daytime repeats", "Single daytime pass", "Moving teacher"), strict=True))
MARKS = ("0.25", "0.5", "0.75", "1", "night")
GROUPS = {"first": (1, 7, 21, 27), "return": (13, 14, *range(30, 39)), "all": range(1, 39)}
HEALTH_NIGHTS = (1, 6, 12, 20, 26, 30, 35, 38)
DOMAINS = tuple(PHASE_END)


def spread(values):
    return {"mean": mean(values), "sd": stdev(values) if len(values) > 1 else None, "n": len(values)}


def display(values, digits=3):
    item = spread(values)
    average = f"{item['mean']:.{digits}f}"
    return average if item["sd"] is None else f"{average} ({item['sd']:.{digits}f})"


def within_day_gains(record, sources):
    """Measure improvement from dawn on the day's subjects, weighted by supplied passages."""
    start = record["sameday"]["0"]
    total = sum(source["supplied"] for source in sources.values())
    gains = {}
    for mark in MARKS:
        point = ({key: ce(record, key) for key in sources} if mark == "night"
                 else record["sameday"].get(mark, start))
        gains[mark] = sum(source["supplied"] * (start[key] - point[key])
                          for key, source in sources.items()) / total
    return gains


def write_measurements(path, records, calendars, science, seeds):
    """Export the fixed evaluation sets, practice counts and daytime gains for every run and night."""
    sets = tuple(records[NIGHT][seeds[0]][0]["eval"])
    pending = path.with_suffix(".pending.csv")
    with pending.open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["seed", "schedule", "night", *(f"ce_{key}" for key in sets),
                         *(f"new_{subject}_passages" for subject in DOMAINS),
                         "text_updates", "dream_updates", "dream_block_updates", "unique_practice_dreams",
                         "gain_quarter", "gain_half", "gain_three_quarters", "gain_evening", "gain_after_night",
                         "day_seconds_including_evaluation", "full_run_gpu_hours_at_night_38"])
        for seed in seeds:
            for arm in ORDER:
                for record in records[arm][seed]:
                    day = record["night"]
                    sources = calendars[seed][day - 1]["sources"] if day else {}
                    gains = within_day_gains(record, sources) if day else {}
                    writer.writerow([seed, LABELS[arm], day, *(ce(record, k) for k in sets),
                                     *(sources.get(k, {}).get("trained_once", 0) for k in DOMAINS),
                                     *(record.get(k, 0) for k in ("text_batches", "dream_batches", "rem_batches")),
                                     sum(record.get("day", {}).get("pools", [])), *(gains.get(k) for k in MARKS),
                                     record.get("seconds_total"),
                                     science[arm][seed]["full_job_gpu_hours"] if day == 38 else None])
    pending.replace(path)


def describe(rows, calendar):
    """Calculate one seed's learning, forgetting, within-day probes, dream health and cost."""
    summary = summarize(rows)
    summary["transfer"] = transfer(rows, calendar)
    summary["gpu_hours_before_end_of_day_eval"] = 8 * sum(r["seconds"] for r in rows[1:]) / 3600
    gains, web, health = {}, {}, {}
    for entry in calendar:
        night = entry["day"]
        r = rows[night]
        gains[night] = within_day_gains(r, entry["sources"])
        web_start = r["midday"]["0"]["web"]
        web[night] = {m: (ce(r, "web") if m == "night" else r["midday"].get(m, {"web": web_start})["web"]) - web_start
                      for m in MARKS}
        pools = r["day"]["pools"]
        if pools:
            health[night] = {field: sum(size * r["dream_stats"][str(i)][field] for i, size in enumerate(pools)) /
                             sum(pools) for field in ("general_share", "degenerate", "entropy")}
    summary["same_day"] = {group: {m: mean(gains[n][m] for n in nights) for m in MARKS}
                           for group, nights in GROUPS.items()}
    summary["web_during_day"] = {m: mean(row[m] for row in web.values()) for m in MARKS}
    summary["worst_daytime_web_rise"] = max(max(row[m] for m in MARKS[:-1]) for row in web.values())
    summary["health"] = health
    summary["timing"] = {key: mean(r["day"][key] for r in rows[1:]) for key in
                         ("t_gen", "t_targets", "t_text", "t_dreams", "t_held_ref", "t_probe", "t_writer")}
    summary["timing"]["t_eval"] = mean(r["t_eval"] for r in rows[1:])
    return summary


def comparisons(science, seeds):
    """Evaluate the four planned hypotheses separately for each paired seed."""
    results = {}
    for seed in seeds:
        night, plain, eve, once, ema = (science[a][seed] for a in ORDER)
        def ratio(a, b):
            return a / b if b > 0 else None
        results[seed] = {
            "plain_lost_over_night": ratio(plain["lost"], night["lost"]),
            "plain_web_rise_over_night": ratio(plain["web_rise"], night["web_rise"]),
            "once_minus_night": {k: once[k] - night[k] for k in ("learned", "lost", "web_end")},
            "once_first_evening_over_night_first_overnight": ratio(once["same_day"]["first"]["1"],
                                                                    night["same_day"]["first"]["night"]),
            "bunched_minus_night_learned": eve["learned"] - night["learned"],
            "ema_minus_night_learned": ema["learned"] - night["learned"],
            "ema_web_rise": ema["web_rise"], "night_web_rise": night["web_rise"],
            "ordinary_minus_dream": {k: plain[k] - night[k] for k in
                                     ("end", "learned", "lost", "dutch_lost", "french_lost", "web_end")},
        }
    return results


def figures(folder, rows, science, seeds):
    """Plot the planned figures and the uninterrupted Dutch retention interval."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    folder.mkdir(exist_ok=True)
    colors = ("#165d91", "#44474a", "#128063", "#7255a6", "#b44064")
    styles = dict(zip(ORDER, colors, strict=True))
    def save(fig, stem):
        fig.savefig(folder / f"{stem}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
    for name, field, ylabel in (("english", "web", "Held-out English loss (nats per token)"),
                                ("dream-content", "health", "Dreams classified as general English (%)")):
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        for arm in ORDER:
            if field == "health" and not science[arm][seeds[0]]["health"]:
                continue
            ns = range(39) if field == "web" else range(1, 39)
            values = [[ce(rows[arm][s][n], "web") if field == "web" else
                       100 * science[arm][s]["health"][n]["general_share"] for n in ns] for s in seeds]
            ax.plot(ns, np.mean(values, axis=0), label=LABELS[arm], color=styles[arm])
        ax.set(xlabel="Simulated night", ylabel=ylabel)
        ax.legend(fontsize=8, ncols=2)
        save(fig, name)
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    for arm in ORDER:
        ax.scatter(mean(science[arm][s]["learned"] for s in seeds), mean(science[arm][s]["lost"] for s in seeds),
                   color=styles[arm], label=LABELS[arm])
    ax.set(xlabel="Loss at the end of the first teaching phase (nats)", ylabel="Subsequent rise in loss (nats)")
    ax.legend(fontsize=8)
    save(fig, "learned-and-lost")
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    for arm in ORDER:
        ax.plot(range(6), [0, *(mean(science[arm][s]["same_day"]["first"][m] for s in seeds) for m in MARKS)],
                marker="o", color=styles[arm], label=LABELS[arm])
    ax.set_xticks(range(6), ("Dawn", "¼", "½", "¾", "Evening", "After night"))
    ax.set_ylabel("First-day improvement in held-out loss (nats)")
    ax.legend(fontsize=8, ncols=2)
    save(fig, "first-day")
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for i, arm in enumerate(ORDER):
        ax.bar(np.arange(len(DOMAINS)) + (i - 2) * 0.16,
               [-mean(science[arm][s]["taught"][d] for s in seeds) for d in DOMAINS],
               width=0.16, color=styles[arm], label=LABELS[arm])
    ax.set_xticks(range(len(DOMAINS)), DOMAINS)
    ax.set_ylabel("First-phase improvement in held-out loss (nats)")
    ax.legend(fontsize=8, ncols=2)
    save(fig, "phase-learning")

    fig, panels = plt.subplots(1, len(seeds), figsize=(8.2, 3.4), sharey=True, squeeze=False,
                               layout="constrained")
    nights = range(14, 39)
    for ax, seed in zip(panels[0], seeds, strict=True):
        ax.axvspan(14.5, 20.5, color="#e6f1ec")
        ax.axhline(0, color="#81878b", lw=1)
        for arm, line in ((PLAIN, "-"), (NIGHT, "-"), (ORDER[3], "--")):
            history = rows[arm][seed]
            base = ce(history[0], "dutch")
            ax.plot(nights, [ce(history[n], "dutch") - base for n in nights],
                    label=LABELS[arm], color=styles[arm], ls=line, lw=2)
        ax.set(title=f"Seed {seed}", xlabel="Simulated night", xlim=(14, 38),
               xticks=(14, 20, 26, 32, 38))
        ax.spines[["top", "right"]].set_visible(False)
    panels[0, 0].set_ylabel("Dutch loss relative to pretrained\n(nats per token)")
    fig.legend(*panels[0, 0].get_legend_handles_labels(), loc="outside lower center",
               ncols=3, frameon=False, fontsize=10)
    save(fig, "dutch-retention")


def report(root):
    """Publish paired results, tables, figures and the scientific report after each complete seed."""
    from experiment1_paper import write_paper
    seeds = [str(s) for s in (0, 1) if all((root / f"seed-{s}" / a / "verified.json").is_file() for a in ORDER)]
    if not seeds:
        raise ValueError("No complete paired seed")
    if not all((root / name).is_file() for name in ("daily-source-counts.json", "training-schedule.png")):
        from experiment1_schedule import write_schedule
        write_schedule(root)
    calendars = read_json(root / "daily-source-counts.json")
    def verified_records(folder):
        payload = (folder / "records.json").read_bytes()
        if sha256(payload).hexdigest() != read_json(folder / "verified.json")["records_sha256"]:
            raise ValueError(f"Night records changed after verification at {folder}")
        return json.loads(payload)
    rows = {a: {s: verified_records(root / f"seed-{s}" / a) for s in seeds} for a in ORDER}
    science = {a: {s: describe(rows[a][s], calendars[s]) for s in seeds} for a in ORDER}
    usage = read_json(root / "usage.json")
    for arm in ORDER:
        for seed in seeds:
            attempts = [job for job in usage if job["run"] == f"seed-{seed}/{arm}"]
            if not any(job["exit_code"] == 0 for job in attempts):
                raise ValueError(f"No completed job time for {arm}, seed {seed}")
            science[arm][seed]["full_job_gpu_hours"] = 8 * sum(job["seconds"] for job in attempts) / 3600
    paired = comparisons(science, seeds)
    write_measurements(root / "nightly-measurements.csv", rows, calendars, science, seeds)
    write_json(root / "results.json", rows)
    write_json(root / "comparison.json", {"completed_seeds": seeds, "conditions": science, "paired": paired})
    figures(root / "figures", rows, science, seeds)
    direction = display([paired[s]["ordinary_minus_dream"]["lost"] for s in seeds])
    out = ["Dreaming across 38 days", "",
           f"Across {len(seeds)} completed paired seed(s), ordinary training's forgetting minus nightly dreaming's "
           f"forgetting was {direction} nats per token. A positive difference favors dreaming. Every condition "
           "trained on the same new passages within a seed. The four dreaming conditions also practiced on text "
           "the model generated itself.",
           "Forgetting measures the rise in held-out loss from the end of each subject's first teaching phase "
           "to night 38, averaged over the five subjects. Smaller values mean more was retained.",
           "Tables give means with sample standard deviations in parentheses when both seeds are available.", ""]
    for s in seeds:
        p = paired[s]
        out += [f"Seed {s}. Ordinary training lost {science[PLAIN][s]['lost']:.3f} nats and nightly dreaming "
                f"lost {science[NIGHT][s]['lost']:.3f}. Their general English loss changed by "
                f"{science[PLAIN][s]['web_rise']:+.3f} and {p['night_web_rise']:+.3f} nats respectively.",
                f"The single daytime pass differed from nightly dreaming in learned, lost and final English loss by "
                + ", ".join(f"{v:+.3f}" for v in p["once_minus_night"].values()) + " nats.",
                f"Daytime repeats and the moving teacher differed from nightly dreaming at first phase end by "
                f"{p['bunched_minus_night_learned']:+.3f} and {p['ema_minus_night_learned']:+.3f} nats. "
                f"The moving teacher's English loss changed by {p['ema_web_rise']:+.3f} nats.", ""]
        share = p["once_first_evening_over_night_first_overnight"]
        if share is not None:
            out.append(f"By evening the single daytime pass delivered {share:.1%} of nightly dreaming's "
                       "first-day improvement. The target was 90%.")
        else:
            out.append("Nightly dreaming's first-day gain was zero or negative, so a percentage comparison is undefined.")
        for measure, key in (("forgetting", "plain_lost_over_night"), ("English rise", "plain_web_rise_over_night")):
            ratio = p[key]
            if ratio is not None:
                out.append(f"Ordinary training's {measure} was {ratio:.2f} times nightly dreaming's. The reference was 2.")
            else:
                out.append(f"Nightly dreaming's {measure} was zero or negative, so its ratio is undefined.")
        worst = max(abs(value) for value in p["once_minus_night"].values())
        out.append(f"The largest of the three single-pass differences was {worst:.3f} nats. "
                   "The planned tolerance was 0.020 nats.")
        out.append("The historical bunched-repeat learning gaps were 0.026 nats at 124M and 0.163 at 355M. "
                   "At 355M the moving-teacher gap was 0.30 nats, with English rises of 0.13 for the "
                   "moving teacher and 0.09 for nightly dreaming.")
        out.append("")
    def table(title, columns, value):
        out.extend([title, "Condition | " + " | ".join(columns)])
        for a in ORDER:
            out.append(LABELS[a] + " | " + " | ".join(display([value(a, s, k) for s in seeds]) for k in columns))
        out.append("")
    table("Learning and retention", ("learned", "lost", "end", "web_end", "c4_end", "drift", "dutch_lost", "french_lost",
                                     "kl_bed", "optimizer_steps", "seconds_per_day", "peak_memory_gb"),
          lambda a, s, k: science[a][s][k])
    table("First-phase loss change (negative means learning)", (*DOMAINS, "mean"),
          lambda a, s, k: mean(science[a][s]["taught"].values()) if k == "mean" else science[a][s]["taught"][k])
    table("Forward transfer before the first passage of each subject (positive means improvement)", DOMAINS[1:],
          lambda a, s, k: science[a][s]["transfer"][k]["forward"]["gain"])
    table("Backward transfer during the first gap without fresh exposure (positive means improvement)", DOMAINS,
          lambda a, s, k: science[a][s]["transfer"][k]["gaps"][0]["gain"])
    for group in GROUPS:
        table(f"Same-day improvement, {group} days", MARKS, lambda a, s, k: science[a][s]["same_day"][group][k])
    table("Within-day English loss rise", (*MARKS, "worst"),
          lambda a, s, k: science[a][s]["worst_daytime_web_rise"] if k == "worst" else science[a][s]["web_during_day"][k])
    out += ["Dream content and health", "Condition | Night | General English share | Degenerate share | Entropy"]
    for a in CORE:
        if science[a][seeds[0]]["health"]:
            for n in HEALTH_NIGHTS:
                out.append(f"{LABELS[a]} | {n} | " + " | ".join(display([science[a][s]["health"][n][k] for s in seeds])
                           for k in ("general_share", "degenerate", "entropy")))
    out.append("")
    table("Seconds per day by component", tuple(science[NIGHT][seeds[0]]["timing"]),
          lambda a, s, k: science[a][s]["timing"][k])
    table("GPU-hours and peak GB", ("gpu_hours_before_end_of_day_eval", "full_job_gpu_hours", "peak_memory_gb"),
          lambda a, s, k: science[a][s][k])
    out.append("The Dutch source uses post-release Wikipedia articles. Code, biomedical abstracts and French had "
               "weak one-day gains in the pilot. Capability benchmarks follow the separate Experiment 4 protocol.")
    write_text(root / "summary.txt", "\n".join(out) + "\n")
    write_paper(root, science, paired, LABELS, seeds, rows)
    print(f"Scientific report and figures saved under {root}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)

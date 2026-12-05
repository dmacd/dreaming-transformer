"""Render the optimizer decision, the full 38-task comparison and its resource requirements."""

from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib.pyplot as plt

from .figures import COLORS, NAMES, STYLES
from .files import CONFIG


def plot_control(output, rows):
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.7), sharey=True)
    for order, ax in zip((2, 3), axes, strict=True):
        for dose in ("dream-quarter", "dream-full"):
            points = [
                r
                for r in rows
                if int(r["order"]) == order
                and r["dose"] == dose
                and r["panel"] == "primary"
                and r["metric"] == "AR"
            ]
            ax.plot(
                [int(r["stage"]) for r in points],
                [float(r["delta_value"]) for r in points],
                color=COLORS[dose],
                ls=STYLES[dose],
                label=NAMES[dose],
                lw=1.7,
            )
        ax.axhline(0, color="#7c898b", lw=0.8)
        ax.grid(axis="y", alpha=0.2)
        ax.set(title=f"Order {order}", xlabel="Tasks learned", xticks=[1, 5, 10, 15, 19])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Reset minus original\n(mean ROUGE-L points)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "19-task-optimizer-curves.png", dpi=175)
    plt.close(fig)


def plot_dialogue(output, rows):
    fig, axes = plt.subplots(
        2, 2, figsize=(9, 4.5), sharex="col", sharey="row", gridspec_kw={"height_ratios": [3.2, 1]}
    )
    for j, o in enumerate((2, 3)):
        ax, counts = axes[:, j]
        for policy in CONFIG["policies"]:
            series = [r for r in rows if r["order"] == o and r["policy"] == policy]
            ages = [r["age_tasks"] for r in series]
            ax.plot(
                ages,
                [r["since_lesson_value"] for r in series],
                color=COLORS[policy],
                ls=STYLES[policy],
                lw=1.55,
                label=NAMES[policy],
            )
            if policy == "sequential":
                counts.step(ages, [r["task_count"] for r in series], where="mid", color="#53696e")
        ax.axhline(0, color="#829094", lw=0.75)
        ax.set_title(f"Order {o}", loc="left", fontsize=10)
        counts.set(xlabel="Subsequent tasks", xticks=[0, 5, 10, 15, 20, 25, 30, 35], yticks=[1, 10, 19])
        for a in (ax, counts):
            a.grid(axis="y", alpha=0.2)
            a.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Change since own lesson\n(ROUGE-L points)")
    axes[1, 0].set_ylabel("Tasks\nscored")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.12, 1, 1), h_pad=0.4)
    fig.savefig(output / "dialogue-retention-by-age.png", dpi=175)
    plt.close(fig)


def ci(x):
    def signed(v):
        return f"{v:+.2g}" if 0 < abs(v) < 0.05 else f"{v:+.1f}"

    return f"{signed(x['value'])} [{signed(x['low'])}, {signed(x['high'])}]"


def draw_report(output, manifest, studies, summary, dialogue):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.platypus import Paragraph, Table, TableStyle

    fonts = Path("/usr/share/fonts/truetype/dejavu")
    for name, filename in (
        ("ExtBody", "DejaVuSans.ttf"),
        ("ExtBold", "DejaVuSans-Bold.ttf"),
        ("ExtTitle", "DejaVuSerif.ttf"),
    ):
        pdfmetrics.registerFont(TTFont(name, str(fonts / filename)))
    pdfmetrics.registerFontFamily("ExtBody", normal="ExtBody", bold="ExtBold")
    c = Canvas(str(output / "report.pdf"), pagesize=letter, invariant=1)
    when = datetime.fromtimestamp(manifest["complete"]["completed_epoch"], timezone.utc)
    c.setDateFormatter(lambda *_: when.strftime("D:%Y%m%d%H%M%S+00'00'"))
    c.setTitle("Adam carryover and continual instruction learning across 38 tasks")
    c.setAuthor("Dreaming Transformer research project")
    page = 0
    x, width = 45, 522
    ink, muted, teal = "#172e34", "#40575e", "#21666b"

    def label(xpos, y, s, font="ExtBody", size=9, color=ink):
        c.setFillColor(colors.HexColor(color))
        c.setFont(font, size)
        c.drawString(xpos, y, s)

    def start(title):
        nonlocal page
        if page:
            c.showPage()
        page += 1
        label(x, 756, "Dreaming Transformers   /   continual instruction learning", size=9, color=teal)
        c.setStrokeColor(colors.HexColor("#cad6d6"))
        c.line(x, 744, x + width, 744)
        label(x, 706, title, "ExtTitle", 23)
        label(x, 25, "GPT-2 124M   /   InstrDialog and InstrDialog++", size=8, color=muted)
        label(553, 25, str(page), "ExtBold", 9)
        return 683

    def para(y, s, size=10.4, leading=14.4, space=9, color=ink):
        style = ParagraphStyle(
            "body", fontName="ExtBody", fontSize=size, leading=leading, textColor=colors.HexColor(color)
        )
        obj = Paragraph(escape(s), style)
        _, height = obj.wrap(width, 690)
        obj.drawOn(c, x, y - height)
        return y - height - space

    def heading(y, s):
        label(x, y - 14, s, "ExtBold", 12.3, teal)
        return y - 24

    def grid(y, headers, body, widths, font=8.4):
        def cell(s, header):
            style = ParagraphStyle(
                "cell",
                fontName="ExtBold" if header else "ExtBody",
                fontSize=font,
                leading=font + 3,
                textColor=colors.HexColor(ink),
            )
            return Paragraph(escape(str(s)).replace("\n", "<br/>"), style)

        data = [[cell(s, True) for s in headers]] + [[cell(s, False) for s in row] for row in body]
        t = Table(data, colWidths=widths, hAlign="LEFT")
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dceae9")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f4")]),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                    ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
                ]
            )
        )
        _, height = t.wrap(width, 690)
        t.drawOn(c, x, y - height)
        return y - height - 9

    def figure(y, name, max_height=None):
        im = ImageReader(str(output / name))
        iw, ih = im.getSize()
        height = min(width * ih / iw, max_height) if max_height else width * ih / iw
        image_width = height * iw / ih
        c.drawImage(
            im, x + (width - image_width) / 2, y - height, width=image_width, height=height, mask="auto"
        )
        return y - height - 5

    def finish(y):
        if y < 37:
            raise ValueError(f"Page {page} crosses the footer at y={y:.1f}")

    orders = (2, 3)
    ends = {o: summary[str(o)]["endpoints"] for o in orders}
    study = {s["order"]: s for s in studies}
    choice = manifest["optimizer_selection"]
    setting = "reset at final consolidation" if choice["selected"] == "reset" else "original Adam"
    primary = choice["primary"]

    def both(policy, key):
        return " / ".join(f"{ends[o][policy][key]['value']:.1f}" for o in orders)

    def direct(o, method, control, key):
        items = study[o]["paired_policies"]
        for r in items:
            if r["stage"] == 38 and r["method"] == method and r["control"] == control:
                return r[key]
        raise ValueError("Missing paired long-stream result")

    def end_delta(policy, key):
        return " and ".join(ci(ends[o][policy]["expanded"]["versus_sequential"][key]) for o in orders)

    def target(o, stage):
        return next(
            r
            for r in study[o]["frontier"]
            if r["stage"] == stage and r["acquisition"] == 0.75 and r["loss"] == 10
        )

    y = start("What does dreaming retain over 38 tasks?")
    y = para(
        y,
        "At 124 million parameters, nightly dreaming previously reduced forgetting in text prediction. A 19-task instruction pilot then found weaker immediate learning and smaller subsequent losses. Two checkpoint experiments implicated the gradient direction stored by Adam. We tested this mechanism across complete streams and carried one optimizer setting into three released 38-task sequences.",
    )
    y = para(
        y,
        f"On the registered 19-task endpoint, resetting Adam changed mean ROUGE-L from {primary['original']['value']:.1f} to {primary['reset']['value']:.1f}. The paired difference was {ci(primary['delta'])} points. The selection rule chose {setting} for both dream budgets in InstrDialog++.",
    )
    leaders = [max(ends[o], key=lambda p: ends[o][p]["expanded"]["AR"]["value"]) for o in orders]
    winner_names = {"replay-quarter": "lower-budget replay", "replay-full": "higher-budget replay"}
    highest = [
        f"{ends[o][p]['expanded']['AR']['value']:.1f} with {winner_names.get(p, NAMES[p])}"
        for o, p in zip(orders, leaders, strict=True)
    ]
    coverage = [
        sum(r["stage"] == 38 and r["status"] == "measured" for r in study[o]["frontier"]) for o in orders
    ]
    y = para(
        y,
        f"On the two long confirmation orders the highest final expanded scores were {highest[0]} and {highest[1]}. At 38 tasks, {coverage[0]} and {coverage[1]} of nine acquisition and retention targets had measured costs.",
        10,
        13.6,
        8,
    )
    y = heading(y, "The six policies after 38 lessons")
    y = para(
        y,
        "Each pair gives confirmation order 2 / order 3. The two final-score columns use 25 and up to 100 prompts per task. Forward and backward transfer use the 25-prompt panel. Update time is cumulative learning time on one L40S.",
        9.1,
        12,
        7,
        muted,
    )
    y = grid(
        y,
        [
            "Practice",
            "Final mean\n25 prompts",
            "Final mean\nup to 100",
            "Forward\ntransfer",
            "Backward\ntransfer",
            "Update\nminutes",
        ],
        [
            [
                NAMES[p],
                both(p, "AR"),
                " / ".join(f"{ends[o][p]['expanded']['AR']['value']:.1f}" for o in orders),
                both(p, "FWT"),
                both(p, "BWT"),
                " / ".join(f"{ends[o][p]['cumulative_update_seconds'] / 60:.1f}" for o in orders),
            ]
            for p in CONFIG["policies"]
        ],
        [125, 81, 83, 77, 79, 77],
    )
    y = heading(y, "Dreaming at 124M")
    y = para(
        y,
        f"On all reserved milestone prompts, quarter-dose DT changed the final mean score by {end_delta('dream-quarter', 'AR')} points relative to sequential training. Full-dose DT changed it by {end_delta('dream-full', 'AR')}. Brackets give paired 95% prompt-bootstrap intervals in orders 2 and 3.",
    )
    replay = [direct(o, "replay-full", "dream-full", "AR") for o in orders]
    y = para(
        y,
        f"At the higher practice budget, the final primary-panel difference for real replay minus full-dose DT was {ci(replay[0])} and {ci(replay[1])} points. Replay retained the earlier labeled inputs and answers. DT generated its practice from the frozen pre-task learner.",
    )
    added = [
        next(
            r
            for r in summary[str(o)]["task_groups"]
            if r["group"] == "added tasks" and r["policy"] == "dream-full"
        )
        for o in orders
    ]
    y = para(
        y,
        f"On the 19 added tasks, which were absent from optimizer selection, full-dose DT changed the expanded final score versus sequential training by {added[0]['versus_sequential_value']:+.1f} and {added[1]['versus_sequential_value']:+.1f} points.",
        9.5,
        13,
        6,
    )
    dose_changes = [
        ends[o]["dream-full"]["expanded"]["AR"]["value"] - ends[o]["dream-quarter"]["expanded"]["AR"]["value"]
        for o in orders
    ]
    dose_times = [
        ends[o]["dream-full"]["cumulative_update_seconds"]
        / ends[o]["dream-quarter"]["cumulative_update_seconds"]
        for o in orders
    ]
    y = para(
        y,
        f"Raising DT from quarter to full dose used {dose_times[0]:.1f}× and {dose_times[1]:.1f}× as much learning time. The observed final score changed by {dose_changes[0]:+.2f} and {dose_changes[1]:+.2f} points.",
        9.5,
        13,
        5,
    )
    finish(y)

    y = start("What Adam carried into dreaming")
    y = para(
        y,
        "After the last supervised minibatch, original DT keeps Adam's exponential average of recent gradients. The control zeros that first moment once before final consolidation. Model weights, the second moment, optimizer step count and learning rate carry through. Both learners follow the same real minibatches and practice allowance. Each generates from its own evolving teacher.",
    )
    y = grid(
        y,
        ["Order / split", "DT dose", "Original", "Reset", "Final difference [95% interval]"],
        [
            [
                f"{r['order']} / {r['split']}",
                NAMES[r["dose"]],
                f"{r['metrics']['AR']['original']['value']:.1f}",
                f"{r['metrics']['AR']['reset']['value']:.1f}",
                ci(r["metrics"]["AR"]["delta"]),
            ]
            for r in choice["order_and_dose"]
        ],
        [96, 82, 68, 64, 212],
        8.8,
    )
    y = figure(y, "19-task-optimizer-curves.png")
    y = para(
        y,
        "Figure 1. Each curve uses the 25-prompt panels and averages tasks already seen. The selection table above uses all reserved prompts at the endpoint.",
        9,
        12,
        9,
        muted,
    )
    metrics = choice["pooled_confirmation"]
    y = para(
        y,
        "On PubMedQA, the first lesson in order 2, the original quarter-dose learner answered 0 on all 100 reserved prompts. It scored 43. The reset learner scored 58, matching the sequential score. The original 25-prompt plot magnified the gap because 19 of those reference answers were 1.",
        9.6,
        13,
        8,
    )
    y = para(
        y,
        f"Across the two confirmation orders and both doses, resetting the first moment changed gain during a lesson by {ci(metrics['lesson_gain']['delta'])}, pre-exposure forward transfer by {ci(metrics['FWT']['delta'])}, and backward transfer by {ci(metrics['BWT']['delta'])} points. The primary endpoint gives equal weight to each task, order and dose.",
    )
    y = para(
        y,
        f"The comparison verified {choice['verified_paired_stages']} paired task boundaries. Restarting at a full task boundary reproduced weights, optimizer state, objective values and generated answers for each reset dose. The control used {manifest['phase_worker_gpu_hours']['19-task control']:.2f} additional L40S worker-hours including these checks.",
        9.2,
        12.4,
    )
    finish(y)

    y = start("Transfer and learning cost as tasks arrive")
    y = figure(y, "resource-and-transfer-38.png", 401)
    y = para(
        y,
        "Figure 2. Each column follows one released confirmation order. Average score covers tasks already seen. Backward transfer compares each earlier task with its own immediately post-lesson score. Learning and scoring time are reported separately.",
        9,
        12,
        8,
        muted,
    )
    y = heading(y, "Where the learner spent time")

    def comp(p, names):
        return (
            sum(sum(r["component_seconds"].get(name, 0) for name in names) for r in study[2]["series"][p])
            / 60
        )

    y = grid(
        y,
        ["Order 2, minutes", "Write dreams", "Score teacher", "Dream updates", "Extra real updates"],
        [
            [
                NAMES[p],
                f"{comp(p, ['dream_writing']):.2f}",
                f"{comp(p, ['teacher_scoring']):.2f}",
                f"{comp(p, ['interleaved_dreams', 'final_consolidation', 'reset_adam_first_moment']):.2f}",
                f"{comp(p, ['historical_replay', 'extra_current']):.2f}",
            ]
            for p in CONFIG["policies"][1:]
        ],
        [135, 88, 94, 96, 109],
        8,
    )
    e = ends[2]
    ratios = [
        e[replay]["cumulative_update_seconds"] / e[dream]["cumulative_update_seconds"]
        for replay, dream in (("replay-quarter", "dream-quarter"), ("replay-full", "dream-full"))
    ]
    y = para(
        y,
        f"On order 2, lower- and higher-budget replay took {ratios[0]:.2f}× and {ratios[1]:.2f}× as much learning time as their respective DT doses. The higher-budget replay archive reached {e['replay-full']['archive_bytes'] / 2**20:.2f} MiB. Full-dose DT peaked at {e['dream-full']['peak_learning_bytes'] / 2**30:.2f} GiB during updates.",
        8.9,
        12,
        4,
    )
    finish(y)

    y = start("What sustained competence cost")
    y = para(
        y,
        "A target pairs a fraction of isolated single-task learning with an allowed mean loss on earlier tasks. At each checkpoint we take the cheapest measured fixed policy that met both bounds through every boundary so far. Acquisition uses a gain over the warm-up divided by the corresponding independent specialist gain. An interval spanning zero leaves that denominator unresolved.",
    )
    y = figure(y, "competence-cost-38.png")
    y = para(
        y,
        "Figure 3. The cells show cumulative update minutes for each qualifying policy minimum. The cross marks a missed target. The question mark marks an unresolved reference. The cheapest qualifying policy can change as tasks arrive.",
        9,
        12,
        9,
        muted,
    )
    y = heading(y, "A common target across horizons")
    y = para(
        y,
        "The table follows 75% of isolated learning with at most 10 points of mean loss. The numerals are minutes of learner time.",
        9.6,
        13,
        6,
    )
    y = grid(
        y,
        ["Order", "5 tasks", "10 tasks", "19 tasks", "28 tasks", "38 tasks"],
        [
            [str(o)]
            + [
                f"{r['seconds'] / 60:.2f}" if r["status"] == "measured" else r["status"]
                for r in (target(o, k) for k in CONFIG["milestones"])
            ]
            for o in (1, 2, 3)
        ],
        [53, 90, 94, 95, 95, 95],
        8,
    )

    def priced(o, stage):
        return {
            (r["acquisition"], r["loss"])
            for r in study[o]["frontier"]
            if r["stage"] == stage and r["status"] == "measured"
        }

    across = [priced(o, 38) for o in (1, 2, 3)]
    common = set.intersection(*(priced(o, stage) for o in orders for stage in CONFIG["milestones"]))
    finding = (
        f"{len(common)} targets support a cost comparison from 5 through 38 tasks on both confirmation orders."
        if common
        else "Across the two confirmation orders, no target yielded a measured cost at all five horizons. These runs therefore leave the rate of resource growth at fixed competence unidentified."
    )
    coverage = ", ".join(str(len(s)) for s in across)
    y = para(
        y,
        f"At 38 tasks the numbers of priced targets out of nine were {coverage} in orders 1, 2 and 3. {finding} The curves describe the released mixtures and the six observed policies.",
    )
    early = []
    for o in (1, 2, 3):
        first = next((r for r in study[o]["series"]["sequential"] if r["reference_gain"]["low"] <= 0), None)
        if first is not None:
            gain = first["reference_gain"]
            if first["stage"] == 1 and abs(gain["value"]) < 1e-8 and gain["detectable_80"] < 1e-8:
                detail = "all 25 paired score differences were zero, so power against rare changes is unknown"
            else:
                detail = f"{ci(gain)} points, detectable difference about {gain['detectable_80']:.1f}"
            early.append(f"order {o} at lesson {first['stage']} ({detail})")
    if early:
        y = para(
            y,
            "The first unresolved specialist gains on the 25-prompt panels occurred in "
            + ", ".join(early)
            + ". Detectable differences approximate 80% power using the paired prompt standard error.",
            9.3,
            12.5,
            5,
        )
    finish(y)

    y = start("How earlier dialogue tasks age")
    y = figure(y, "dialogue-retention-by-age.png")
    y = para(
        y,
        "Figure 4. Change on the same prompts since each dialogue task's own lesson. Real replay can revisit its labeled examples during the intervening lessons. The lower panels count dialogue tasks at each lag. The companion table includes their IDs, elapsed incoming tokens and paired intervals.",
        9,
        12,
        8,
        muted,
    )

    def age_value(o, p, age):
        return next(r for r in dialogue if r["order"] == o and r["policy"] == p and r["age_tasks"] == age)

    def at(o, p):
        return age_value(o, p, 10)["since_lesson_value"]

    y = para(
        y,
        f"Ten subsequent tasks after exposure, mean dialogue score changes were {at(2, 'sequential'):+.1f} / {at(3, 'sequential'):+.1f} for sequential, {at(2, 'dream-full'):+.1f} / {at(3, 'dream-full'):+.1f} for full-dose DT and {at(2, 'replay-full'):+.1f} / {at(3, 'replay-full'):+.1f} for higher-budget replay. The corresponding cohorts contain {age_value(2, 'sequential', 10)['task_count']} / {age_value(3, 'sequential', 10)['task_count']} dialogue tasks.",
    )
    y = heading(y, "Exposure, scoring and interpretation")
    y = grid(
        y,
        ["Shared initialization", "Each arrival", "After the lesson"],
        [
            [
                "One GPT-2 checkpoint selected on 94 warm-up tasks",
                "Definition, up to two demonstrations, query, answer and EOS",
                "Generate held-out answers after final practice",
            ],
            [
                "Order 1 uses development prompts. Orders 2 and 3 use test prompts.",
                "3,689 distinct training rows across 38 tasks, three common passes",
                "25 prompts per task at every boundary, up to 100 at milestones",
            ],
        ],
        [164, 182, 176],
        8.1,
    )
    y = para(
        y,
        "Forward transfer is the raw score immediately before first exposure. Lesson gain subtracts that pre-lesson score from the immediate post-lesson score. Backward transfer measures change since the earlier lesson. ROUGE-L is stemmed longest-common-subsequence F1 against the best reference, on a 0-100 scale. The two scarce tasks supply 42 and 47 training examples.",
    )
    hours = manifest["phase_worker_gpu_hours"]
    warm_minutes = sum(e["wall_seconds"] for e in manifest["warmup"]["history"]) / 60
    y = para(
        y,
        f"The new 38-task study occupied {hours['38-task study']:.2f} GPU-hours. The shared warm-up's three epochs took {warm_minutes:.2f} minutes in the pilot. Orders are released task sequences, each paired with one training seed. Bootstrap intervals describe prompt uncertainty for those sequences and seeds. The 19 dialogue tasks and their questions recur in the long stream, so those prompts also contributed to optimizer selection.",
        9.1,
        12.4,
        6,
    )
    finish(y)

    y = start("What the model saw")
    y = heading(y, "One stream, one lesson, one example")
    y = grid(
        y,
        ["Scale", "Sequence in time, from left to right"],
        [
            [
                "Stream",
                "Shared warm-up → initial evaluation → lesson 1 → evaluation → … → lesson 38 → final evaluation.",
            ],
            [
                "DT lesson",
                "Freeze the incoming model → write and score dreams → shuffle the new real examples for three passes, interleaving dream updates → reset Adam's first moment → finish dream updates.",
            ],
            [
                "Training example",
                "Definition → up to two positive input/output demonstrations → query input → output marker → reference answer → end-of-text token. Training loss covers the answer and its end token.",
            ],
            [
                "Evaluation example",
                "Definition → demonstrations → reserved query input → output marker → greedy generation. The harness compares the generated answer to the references.",
            ],
        ],
        [110, 412],
        8.7,
    )
    y = para(
        y,
        "The combined example fits GPT-2's 1,024-token context. It reserves 128 tokens for an answer, fits the query first, then the definition and any complete demonstrations that fit. The evaluation harness keeps the task IDs.",
        9.6,
        13,
        10,
    )
    y = heading(y, "Glossary")
    y = grid(
        y,
        ["Term", "Meaning in this study"],
        [
            [
                "Order and seed",
                "An order specifies which task arrives at each lesson. A seed controls training randomness. Orders 1, 2 and 3 used seeds 17, 101 and 202.",
            ],
            [
                "Warm-up and specialist",
                "The warm-up is a single checkpoint chosen on development loss. Each specialist starts from that checkpoint and learns one task independently. We scored its best development epoch and its third epoch.",
            ],
            [
                "ROUGE-L and transfer",
                "ROUGE-L scores word-order overlap on a 0–100 scale. Forward transfer is mean performance before the first lesson on each later task. Backward transfer is mean change on earlier tasks since their own lessons.",
            ],
            [
                "Dreaming Transformer (DT)",
                "The frozen pre-lesson model generates unprompted text and supplies its 32 highest-scoring next tokens per position. The learner practices predicting this distribution. Final consolidation is the practice after the last real minibatch.",
            ],
            [
                "Practice dose",
                "For each 155,648 incoming tokens, full-dose DT writes 262,144 dream tokens and uses 233,472 interleaved and 327,680 final practice tokens. Quarter-dose DT uses a quarter of each allowance.",
            ],
            [
                "Sequential, replay and extra passes",
                "Sequential uses the common three passes. Replay also samples uniformly from the stored earlier real examples. Extra passes repeat the current labeled examples at the higher practice budget.",
            ],
            [
                "Adam first moment",
                "An exponentially weighted average of recent gradients. Resetting it changes the direction carried into final dream updates. Adam's second moment, step counter and the model weights carry through the reset.",
            ],
        ],
        [139, 383],
        8.55,
    )
    label(
        x,
        y - 11,
        "Zhang et al. (2023). CITB: A Benchmark for Continual Instruction Tuning. Findings of EMNLP.",
        size=8.6,
        color=teal,
    )
    c.linkURL(
        "https://aclanthology.org/2023.findings-emnlp.633/",
        (x, y - 14, x + 432, y + 1),
        relative=0,
        thickness=0,
    )
    finish(y - 18)
    c.save()

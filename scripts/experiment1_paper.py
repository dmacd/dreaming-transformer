"""Typeset the results of the five-condition experiment after each completed seed."""

from statistics import mean, stdev

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def write_paper(root, science, paired, labels, seeds, records):
    """Write a methods and results PDF from the same records and figures as the tables."""
    arms = list(labels)
    night, plain, _, once, _ = arms
    styles = getSampleStyleSheet()
    title = ParagraphStyle("PaperTitle", parent=styles["Title"], fontSize=23, leading=27,
                           spaceAfter=16, textColor=colors.HexColor("#173349"), alignment=0)
    body = ParagraphStyle("PaperBody", parent=styles["BodyText"], fontSize=10.5, leading=15, spaceAfter=8)
    heading = ParagraphStyle("PaperHeading", parent=styles["Heading2"], fontSize=15, leading=18,
                              textColor=colors.HexColor("#154e69"), spaceAfter=8)
    note = ParagraphStyle("PaperNote", parent=body, fontSize=9.4, leading=13)
    story = []
    def para(text, style=body):
        story.append(Paragraph(text, style))
    def estimate(values):
        return f"{mean(values):.3f}" + (f" ({stdev(values):.3f})" if len(values) > 1 else "")
    def figure(name, width=455):
        pic = Image(str(root / name))
        pic.drawHeight = width * pic.imageHeight / pic.imageWidth
        pic.drawWidth = width
        story.append(pic)
    def table(rows, widths, compact=False, align="RIGHT"):
        grid = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
        grid.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dcebf0")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("ALIGN", (1, 0), (-1, -1), align), ("BOTTOMPADDING", (0, 0), (-1, -1), 3 if compact else 6),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f6f7")]),
        ]))
        story.extend((grid, Spacer(1, 6 if compact else 10)))
    def dutch(arm, seed, day):
        return records[arm][seed][day]["eval"]["dutch"]["ce"]

    def retained(arm, seed):
        base = dutch(arm, seed, 0)
        gain = base - dutch(arm, seed, 20)
        return (base - dutch(arm, seed, 38)) / gain if gain > 0 else None

    def values_for_seeds(measure, spec):
        return " and ".join(format(measure(s), spec) for s in seeds)

    para("Does dreaming still work at seven billion parameters?", title)
    edition = "Final two-seed report  /  Completed 29 November 2026 Pacific" if len(seeds) == 2 else "First-seed report"
    para(f"Experiment 1  /  OLMo 2 7B  /  {edition}", note)
    repeats = "In the two repeats, the model" if len(seeds) == 2 else "The model"
    para("The Dutch lessons ended on day 20. For the next 18 days the model read biomedical abstracts, "
         f"French, Python and German, with no fresh Dutch. {repeats} that dreamed each night kept "
         f"<b>{values_for_seeds(lambda s: retained(night, s), '.1%')}</b> of the improvement it had made "
         "over its pretrained Dutch score. The model that had read the same Dutch passages without "
         "dreaming lost its entire gain and ended up predicting Dutch worse than it had before training.")
    para("Earlier experiments with smaller GPT-2 models suggested that a model could rehearse what it knew "
         "using text it wrote itself. A short pilot with OLMo 2 already pointed in the same direction for "
         "general English. Here we asked whether the effect would last as the model learned five subjects "
         "over 38 days. All five copies saw the same new passages within each repeat. Each day the nightly "
         "dreaming model wrote passages before studying the day's text. During "
         "practice it tried to reproduce the predictions its earlier self had made on those passages.")
    para("The smaller-model result held up. Across the five subjects, ordinary training forgot "
         f"<b>{values_for_seeds(lambda s: paired[s]['plain_lost_over_night'], '.1f')} times as much</b> "
         "as nightly dreaming. The ordinary model also lost more of its ability to predict general English. "
         "When the model read new passages once on arrival and revisited them in two shuffled evening passes, "
         "it could use the learning during the day and finished close to the all-night schedule. Repeating "
         "each batch soon after it arrived, or using those repeats with a continually updated teacher, "
         "left it substantially worse at predicting unseen passages from the subjects it had studied.")
    para("What each schedule learned and kept", heading)
    keys = ("learned", "lost", "end", "web_rise")
    table([["Condition", "Initial phase end", "Forgetting", "Night 38", "English rise"]] +
          [[labels[a], *(estimate([science[a][s][k] for s in seeds]) for k in keys)] for a in arms],
          [122, 90, 89, 86, 91])
    para("Lower loss means a model better predicts the next token in unseen text. Each subject is scored "
         "when its first lessons end and again on night 38. The difference, averaged over the five subjects, "
         "measures forgetting. English rise measures deterioration from the pretrained English score. "
         "Units are nats per predicted token. Parentheses give the sample standard deviation across seeds.", note)
    full_hours = sum(science[a][s]["full_job_gpu_hours"] for a in arms for s in seeds)
    night_hours = mean(science[night][s]["full_job_gpu_hours"] for s in seeds)
    plain_hours = mean(science[plain][s]["full_job_gpu_hours"] for s in seeds)
    para(f"Nightly dreaming used {night_hours:.1f} GPU-hours per run, versus {plain_hours:.1f} for ordinary "
         f"training ({night_hours / plain_hours:.2f} times the compute). The 38-day experiment has no "
         "equal-compute control that replays historical passages.", note)
    story.append(PageBreak())
    para("Which smaller-model findings held up?", title)
    para("GPT-2 was tested at 124 million and 355 million parameters. The table compares the reported "
         "averages at each size with each repeat at 7 billion. Ratios compare schedules within the same model. "
         "A learning gap is the extra loss relative to nightly dreaming when the first lessons end.", note)
    comparison_rows = [
        ("Forgetting, ordinary / nightly", "3.93x", "5.05x", lambda s: f"{paired[s]['plain_lost_over_night']:.2f}x"),
        ("Forgetting saved, nats", "0.199", "0.166", lambda s: f"{paired[s]['ordinary_minus_dream']['lost']:.3f}"),
        ("English rise, ordinary / nightly", "2.71x", "3.67x", lambda s: f"{paired[s]['plain_web_rise_over_night']:.2f}x"),
        ("Evening review, first-day gain¹", "–", "99.1%", lambda s: f"{paired[s]['once_first_evening_over_night_first_overnight']:.1%}"),
        ("Close repeats, learning gap", "+0.026", "+0.163", lambda s: f"{paired[s]['bunched_minus_night_learned']:+.3f}"),
        ("Moving teacher, learning gap", "+0.051", "+0.301", lambda s: f"{paired[s]['ema_minus_night_learned']:+.3f}"),
        ("Moving teacher, English rise", "+0.089", "+0.128", lambda s: f"{paired[s]['ema_web_rise']:+.3f}"),
        ("Nightly dreaming, English rise", "+0.096", "+0.091", lambda s: f"{paired[s]['night_web_rise']:+.3f}"),
    ]
    table([["Comparison", "124M", "355M", *(f"7B seed {s}" for s in seeds)]] +
          [[desc, small, medium, *(value(s) for s in seeds)] for desc, small, medium, value in comparison_rows],
          [190, 65, 65, *([78] * len(seeds))])
    para("¹ Evening gain as a percentage of nightly dreaming's gain by the following dawn. The GPT-2 "
         "reference table omits this schedule at 124M. Appendix A, Table 6 of the study specification "
         "reports three seeds at 124M and two at 355M. Reference ratios use those published rounded values.", note)
    para("The two planned quantitative checks", heading)
    para("<b>Protection.</b> The reference was a twofold reduction in both forgetting and English deterioration. "
         "Nightly dreaming cleared both thresholds. Its absolute saving in forgetting was smaller at 7B "
         "than at either GPT-2 size. The bigger ratio reflects how little the nightly model forgot.", note)
    para("<b>Usable by evening.</b> The first-day percentage averages the first single-subject days for Python, "
         "German, biomedical abstracts and French. Dutch first arrived mixed with German. The target was 90%. "
         "The other three targets required evening review to finish within 0.020 nats of nightly dreaming.", note)
    table([["Evening review minus nightly, nats", "First phase", "Forgetting", "Final English"]] +
          [[f"7B seed {s}", *(f"{paired[s]['once_minus_night'][k]:+.4f}" for k in ("learned", "lost", "web_end"))]
           for s in seeds], [220, 80, 83, 94])
    para("Close repeats incurred a larger learning penalty at 7B. The moving teacher also reproduced the "
         "355M pattern of weak learning alongside relatively well-preserved English. The model family, "
         "tokenizer, learning rate and Dutch source changed across studies. These comparisons support the "
         "direction of the effects on this stream. They cannot isolate the effect of parameter count.", note)
    phase_gains = {arm: -mean(mean(science[arm][s]["taught"].values()) for s in seeds)
                   for arm in (plain, night)}
    para("<b>One result reversed.</b> Measured from just before each subject's lessons to just after them, "
         "ordinary training improved more at 355M (0.968 nats versus 0.775 with nightly dreams). At 7B the "
         f"ordinary model improved by {phase_gains[plain]:.3f} and the nightly model by {phase_gains[night]:.3f}. "
         "These within-lesson gains account for how well each model already knew the subject when it arrived.", note)
    story.append(PageBreak())
    para("What happened after the last Dutch lesson?", title)
    para("Dutch offers an unusually clear test of memory in this stream. Both ordinary training and nightly "
         "dreaming improved while reading Dutch. After the sixth Dutch lesson, both moved on for 18 days. "
         "Each night we scored them again on the same unseen Dutch passages.", body)
    figure("figures/dutch-retention.png", 470)
    para("Shading marks the days that supplied Dutch. Zero is the pretrained model's loss on these passages. "
         "A curve below zero means the model still predicts Dutch better than before the experiment. "
         "The dashed curve shows one daytime pass with shuffled evening review.", note)
    table([["Dutch loss", "Seed", "Pretrained", "Night 20", "Night 38", "Gain kept"]] +
          [[labels[a], s, *(f"{dutch(a, s, n):.3f}" for n in (0, 20, 38)),
            f"{retained(a, s):.1%}" if retained(a, s) > 0 else "All lost"]
           for a in (night, plain, once) for s in seeds], [120, 40, 78, 78, 78, 82])
    para("Gain kept divides the night-38 improvement over pretrained by the night-20 improvement. "
         "The close-repeat and moving-teacher models ended their Dutch lessons below pretrained performance "
         "in each completed run, leaving no positive gain to measure this way. The source was selected for "
         "learnability in a pilot that reused the Dutch evaluation documents.", note)
    para("The pilot and the longer run", heading)
    para("In the nine-day 7B pilot, English loss rose by 0.024 nats with dreams and 0.138 without at the "
         "selected learning rate. After 38 days the rises averaged "
         f"{mean(science[night][s]['web_rise'] for s in seeds):.3f} and "
         f"{mean(science[plain][s]['web_rise'] for s in seeds):.3f}. The pilot and this study share a model, "
         "learning rate and opening subjects. The later Dutch interval adds evidence about remembering "
         "new learning after the input changes.", note)
    story.append(PageBreak())
    para("What each model practiced", title)
    figure("training-schedule.png", 475)
    para("The stream supplies 640 windows each day. The seeded split withholds 32 and uses the remaining 608 "
         "three times, giving 1,824 real passage presentations. Each dreaming condition adds 4,384 presentations "
         "drawn from 2,048 generated passages. Another 64 dreams are reserved for measurement.", note)
    table([["Schedule", "When real batches were read", "When dream batches were practiced"],
           ["Ordinary", "Three shuffled passes at night", "None"],
           ["Nightly dreams", "Three shuffled passes at night", "After each real batch, then 160 at end"],
           ["Daytime repeats", "On arrival, then 2 and 4 intervals later", "After each real batch, then 160 at end"],
           ["Single daytime pass", "On arrival, then two evening passes", "After each real batch, then 160 at end"],
           ["Moving teacher", "On arrival, then 2 and 4 intervals later", "After each real batch, 160 across 10 blocks"]],
          [95, 174, 210], compact=True, align="LEFT")
    para("On days 15, 16 and 17 the German and Dutch passage counts shift from 480 and 160 to 320 and 320 "
         "to 160 and 480. Days 28 and 29 each mix 320 code and 320 biomedical passages. All other days have "
         "a single source. In seed 0 on day 15, 458 German and 150 Dutch passages enter training after the "
         "split. Each is read three times.", note)
    para("A real passage is a 257-token window with 256 next-token targets. Each generated passage supplies "
         "128 prediction targets after its initial sampling warm-up. One batch contains 16 passages.", note)
    para("The eight fixed evaluation sets contain 128 windows each. Each day's model is tested on the same windows. "
         "Five sets follow the taught subjects. WikiText measures general English, and C4 and Pile provide "
         "two further reference collections. The Dutch source uses first revisions of newer articles. "
         "Every training source was screened against all evaluation windows for identical 32-token runs.", note)
    story.append(PageBreak())
    para("Transfer across subjects and its cost", title)
    para("Before the model reads its first German, Dutch, biomedical or French passage, we score it on that "
         "subject and compare it with the pretrained model. An improvement measures forward transfer from "
         "earlier training. Code opens the stream, so its starting score is the shared baseline.", note)
    subjects = ("german", "dutch", "pubmed", "french")
    table([["Forward gain", "German", "Dutch", "PubMed", "French"]] +
          [[labels[a], *(estimate([science[a][s]["transfer"][d]["forward"]["gain"] for s in seeds])
                         for d in subjects)] for a in arms], [123, 89, 89, 89, 89], compact=True)
    para("For backward transfer, we follow each taught subject through its first gap in fresh practice. "
         "Code is scored after nights 6 and 12, German after 12 and 14, Dutch after 20 and 38, biomedical "
         "abstracts after 26 and 27, and French after 27 and 38. A positive gain means that intervening "
         "training improved predictions on the earlier subject. Gap durations differ across subjects.", note)
    subjects = ("code", "german", "dutch", "pubmed", "french")
    table([["Backward gain", "Code", "German", "Dutch", "PubMed", "French"]] +
          [[labels[a], *(estimate([science[a][s]["transfer"][d]["gaps"][0]["gain"] for s in seeds])
                         for d in subjects)] for a in arms], [120, 72, 72, 72, 72, 72], compact=True)
    para("Every schedule scored worse than pretrained just before its first exposure to each of the four "
         "later subjects. Nightly dreaming reduced this initial damage relative to ordinary training in "
         "all four. The clearest protection after learning came during the long Dutch and French gaps.", note)
    para("Resource use", heading)
    table([["Condition", "Training + probes", "Full job", "Peak device GB"]] +
          [[labels[a], estimate([science[a][s]["gpu_hours_before_end_of_day_eval"] for s in seeds]),
            estimate([science[a][s]["full_job_gpu_hours"] for s in seeds]),
            estimate([science[a][s]["peak_memory_gb"] for s in seeds])] for a in arms], [155, 114, 100, 108], compact=True)
    para("Both time columns give GPU-hours per 38 days on eight L40S GPUs. Training and probes include "
         "generating dreams, scoring them, optimizer updates and within-day probes. Full job time includes "
         f"startup, end-of-day evaluation, checkpoints and weight exports. The completed jobs used "
         f"{full_hours / 8:.2f} eight-GPU node-hours ({full_hours:,.1f} GPU-hours).", note)
    for page_title, charts in (("Retention and first-phase learning", ("english", "learned-and-lost")),
                               ("When learning becomes available", ("first-day", "phase-learning"))):
        story.append(PageBreak())
        para(page_title, title)
        for name in charts:
            figure(f"figures/{name}.png", 446)
            story.append(Spacer(1, 12))
        if charts[0] == "english":
            para("The English curves use the same held-out WikiText passages throughout. In the lower figure, "
                 "points farther left learned the five subjects better at their first endpoints. A point below "
                 "zero means subsequent training improved the average from that starting point. This can "
                 "happen after particularly weak initial learning, as with the moving teacher.", note)
        else:
            para("Across the four first days, the single daytime pass gave a measurable gain after a quarter "
                 "of the new text. The evening passes gave back some of that gain. Nightly dreaming's average "
                 "first-day gains at 7B were "
                 f"{values_for_seeds(lambda s: science[night][s]['same_day']['first']['night'], '.3f')} nats, "
                 "versus 0.461 at 355M. Matching a percentage of the nightly gain was a smaller absolute "
                 "target at 7B. The bars measure the improvement from each subject's own phase entry.", note)
    story.append(PageBreak())
    para("What the model dreamed", title)
    figure("figures/dream-content.png", 450)
    para("The classifier assigns each generated passage to its most likely source using token frequencies. "
         "The plotted share is the fraction classified as general English. It measures resemblance to that "
         "source. The held-out prediction scores on the earlier pages measure the effect of training.", note)
    para("In the nightly schedule, the estimated general-English share fell from "
         f"{mean(science[night][s]['health'][1]['general_share'] for s in seeds):.1%} on night 1 to "
         f"{mean(science[night][s]['health'][38]['general_share'] for s in seeds):.1%} on night 38. "
         "At the same two points, the share flagged for low token diversity or high prediction entropy was "
         f"{mean(science[night][s]['health'][1]['degenerate'] for s in seeds):.1%} and "
         f"{mean(science[night][s]['health'][38]['degenerate'] for s in seeds):.1%}.", note)
    para("How far the evidence goes", heading)
    para("The moving teacher preserved general English close to the nightly schedule and learned the new "
         "subjects poorly. This condition bundled a changing teacher, new dream pools, closely spaced text "
         "repeats and a different distribution of dream practice. Its failure to match nightly learning "
         "applies to that combination.", note)
    para("The strongest claim concerns prediction of unseen text on this specific stream. The original code, "
         "biomedical and French sources produced weak one-day learning in the 7B pilot. Across the full "
         "six-day Python phase, even the nightly model's predictions worsened. The two repeats share one "
         "curriculum, and random seeds do not measure variation across curricula.", note)
    para("The next test in the series", heading)
    para("Experiment 4 can use the saved checkpoints to test for preserved general capabilities and newly "
         "acquired skills. It is the recommended follow-up because it tests whether the measured advantage "
         "in predicting text carries over to answering questions, understanding languages and writing code, "
         "using models that have already completed training.", note)
    story.append(PageBreak())
    para("Glossary and measurement conventions", title)
    glossary = (
        ("Token, passage and batch", "A token is one model input unit. A passage is a fixed window of tokens. A batch here contains 16 passages and produces one optimizer update."),
        ("Day, evening and night", "A day is one delivery of new passages. Evening is the end of the daytime schedule. A night is the completed daily training and evaluation boundary."),
        ("Seed", "A seed selects the daily split and random training draws. Conditions paired by seed share the day's real training passages."),
        ("Held-out passages", "Text reserved for measurement and excluded from optimizer updates. The same evaluation passages are presented after every day."),
        ("Dream, pool and teacher", "A dream is a passage sampled from the model. A pool holds generated passages for practice. The teacher supplies the next-token probabilities the learner tries to reproduce."),
        ("Ordinary training and nightly dreaming", "Both read the day's passages in three shuffled passes at night. Nightly dreaming also alternates real and generated updates, then finishes with a dream block."),
        ("Daytime repeats and single daytime pass", "Daytime repeats revisits a batch two and four arrival intervals later. Single daytime pass reads it once on arrival and uses two shuffled evening passes."),
        ("Moving teacher", "The teacher is an exponential moving average of the learner's weights. Each stretch draws a fresh pool from this teacher. The update time constant is 776 optimizer steps."),
        ("Loss, cross-entropy and nat", "Cross-entropy is the average negative natural log probability of the observed next token. Its unit is the nat. A smaller value means better prediction."),
        ("Pretrained and gain kept", "Pretrained refers to the starting model before the stream. For Dutch, gain kept is the improvement over this starting model at night 38 divided by the improvement at night 20, provided the latter is positive."),
        ("Dream classifier and prediction entropy", "The classifier assigns each generated passage to the source with the most similar token frequencies. Entropy measures how spread out the model's predicted next-token probabilities are. The quality check flags a dream if its fraction of distinct tokens is below 0.30 or its mean prediction entropy exceeds 6 nats."),
        ("Forward and backward transfer", "Forward transfer is the change on a subject before its first training passage. Backward transfer is the change on a previously trained subject during an interval when it receives no fresh passages. Both are expressed as starting loss minus ending loss."),
        ("Initial phase end, forgetting and English rise", "Initial phase end averages each of five subject losses when first taught. Forgetting subtracts that measure from the final subject mean. English rise subtracts the pretrained English loss from the final English loss."),
        ("BF16 and FP16", "BF16 is used for model calculations and teacher scoring. The floating-point format FP16 is used to generate cached dreams. The optimizer and master weights use FP32."),
        ("GPU-hour", "One GPU occupied for one hour. One hour of training on the eight-GPU node uses eight GPU-hours."),
    )
    for term, definition in glossary:
        para(f"<b>{term}.</b> {definition}", note)
    para("Supporting measurements", heading)
    para("The accompanying numerical tables give within-day tests, dream statistics and timing by component. "
         "The nightly CSV contains a pretrained baseline and all 38 nightly evaluations for every schedule and "
         "seed, the actual training passage counts by source, and the gains during each day.", note)
    def footer(canvas, document):
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#50616a"))
        canvas.drawString(54, 29, "Dreaming Transformers  /  Experiment 1")
        canvas.drawRightString(558, 29, str(document.page))
    staged = root / ".experiment1-report.pending.pdf"
    document = SimpleDocTemplate(str(staged), pagesize=letter, leftMargin=56, rightMargin=56,
                                 topMargin=45, bottomMargin=52, title="Does dreaming still work at seven billion parameters?",
                                 author="Dreaming Transformers", subject="Experiment 1 at 7B")
    document.build(story, onFirstPage=footer, onLaterPages=footer)
    staged.replace(root / "experiment1-report.pdf")

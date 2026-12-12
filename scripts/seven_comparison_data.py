"""Derive paired seven-day estimates and an auditable register of comparable runs."""

from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import csv
import json
from math import log
from pathlib import Path
import re
from statistics import mean
import subprocess
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/seven-day-comparison"
SCALES = ("7b", "22b")
ARMS = ("dream", "text")
LANG = ("german", "dutch", "pubmed")
GENERAL = ("web", "c4", "pile")
SUBJECTS = ("code", "german", "dutch", "pubmed", "french")
BANKS = (*SUBJECTS, *GENERAL)
NAMES = {"code":"Python", "german":"German", "dutch":"Dutch", "pubmed":"PubMed", "french":"French",
         "web":"WikiText", "c4":"C4", "pile":"Pile"}
UNITS = ("nats/token", "bits/byte")
BOOTSTRAPS = 20000


def read(path):
    return json.loads((ROOT / path).read_text())


def write_csv(name, rows):
    """Write heterogeneous measurements using stable field order and blank unavailable values."""
    rows = list(rows)
    fields = dict.fromkeys(key for row in rows for key in row)
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


@dataclass(frozen=True)
class Contrast:
    """Specify the subjects, endpoints and natural sign of one registered question."""
    name: str
    subjects: tuple
    start: int
    end: int
    lower_is_better: bool


# The stored change has the conventional sign for its question. Every reported
# between-arm advantage is oriented so that positive values favor dreaming.
CONTRASTS = (
    Contrast("Dutch pre-exposure transfer", ("dutch",), 0, 2, False),
    Contrast("Dutch acquisition", ("dutch",), 2, 4, False),
    Contrast("Dutch gap before German", ("dutch",), 4, 6, True),
    Contrast("Dutch gap through German", ("dutch",), 4, 7, True),
    Contrast("PubMed pre-exposure transfer", ("pubmed",), 0, 4, False),
    Contrast("PubMed acquisition", ("pubmed",), 4, 6, False),
    Contrast("German loss while away", ("german",), 2, 6, True),
    Contrast("German reacquisition", ("german",), 6, 7, False),
    Contrast("General-English drift", GENERAL, 0, 7, True),
)


class SevenDay:
    """Reconcile the final cluster receipts and derive scores for a single paired study."""
    def __init__(self, archive):
        with tarfile.open(archive) as tar:
            self.files = {file.name:tar.extractfile(file).read() for file in tar if file.isfile()}
        self.verified = self.get("verification.json")
        if set(self.verified["source_files_sha256"]) != set(self.files) - {"verification.json"}:
            raise ValueError("Archive inventory differs from its verification record")
        for name, expected in self.verified["source_files_sha256"].items():
            if sha256(self.files[name]).hexdigest() != expected:
                raise ValueError(f"Altered evidence file {name}")
        self.status = {s["scale"]:s for s in self.verified["status"]}
        self.days, self.evaluations, self.times = {}, {}, {}
        for scale in SCALES:
            source = self.verified["input"][scale]
            for day, digest in zip(source["source_days"],source["trace_sha256"],strict=True):
                trace = ROOT / f"runs/experiment1/seed-0/finetune_free/batches/night-{day:04d}.json"
                if sha256(trace.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Original minibatch trace differs at source day {day}")
            baseline = self.get(f"{scale}/baseline/evaluation.json")
            shared = self.get(f"{scale}/shared/day-01.json")
            for method in ARMS:
                days = [shared] + [self.get(f"{scale}/{method}/day-{day:02d}.json") for day in range(2,8)]
                self.days[scale,method] = days
                self.evaluations[scale,method] = [baseline, *(d["evaluation"] for d in days)]
            self.times[scale] = self.cost_by_stage(scale)
        self.scores, self.samples = {}, {}
        self.paired_passages()

    def get(self, path):
        return json.loads(self.files[path])

    def cost_by_stage(self, scale):
        """Partition occupied GPU wall intervals at the first shared-to-branch transitions."""
        events = [json.loads(line) for line in self.files[f"{scale}/events.jsonl"].splitlines()]
        # Docker records nanoseconds. Python 3.10 accepts up to six fractional digits.
        def timestamp(value):
            return datetime.fromisoformat(re.sub(r"(\.\d{6})\d+", r"\1", value.replace("Z", "+00:00")))

        boundaries = [next(timestamp(e["time"]) for e in events
                           if e["event"] == "restoring" and e["stage"] == stage) for stage in ARMS]
        hours = dict.fromkeys(("shared", *ARMS), 0.)
        for start, end in self.verified["occupied_intervals"][scale].items():
            a, b = timestamp(start), timestamp(end)
            for stage, left, right in zip(hours, [a, *boundaries], [*boundaries, b]):
                seconds = max(0., (min(right,b)-max(left,a)).total_seconds())
                hours[stage] += 4 * seconds / 3600
        if abs(sum(hours.values())-self.status[scale]["occupied_gpu_hours"]) > .0001:
            raise ValueError("Phase costs must sum to total allocation")
        return hours

    def paired_passages(self):
        """Draw the same passages across pairs, checkpoints and models within each corpus."""
        rng = np.random.default_rng(0)
        # Resample the primary bank first to reproduce the published seed-0 7B interval.
        for subject in dict.fromkeys(("dutch", *BANKS)):
            ids = rng.integers(0, 128, size=(BOOTSTRAPS,128))
            counts = np.bincount((np.arange(BOOTSTRAPS)[:,None]*128 + ids).ravel(),
                                 minlength=BOOTSTRAPS*128).reshape(BOOTSTRAPS,128).astype(float)
            shared_bytes = None
            for scale in SCALES:
                for method in ARMS:
                    sequence = [ev[subject] for ev in self.evaluations[scale,method]]
                    for unit, loss, denominator, stored, factor in [
                            (UNITS[0], "nll", "tokens", "ce", 1.),
                            (UNITS[1], "suffix_nll", "suffix_bytes", "bits_per_byte", log(2))]:
                        totals = np.array([row[denominator] for row in sequence])
                        if totals.shape != (8,128) or np.any(totals != totals[0]) or (totals <= 0).any():
                            raise ValueError("Evaluation passages changed over time")
                        if unit == UNITS[1]:
                            if shared_bytes is None:
                                shared_bytes = totals[0]
                            np.testing.assert_array_equal(totals[0], shared_bytes)
                        losses = np.array([row[loss] for row in sequence])
                        if not np.isfinite(losses).all():
                            raise ValueError(f"Nonfinite passage loss in {scale}/{method}/{subject}")
                        score = losses.sum(1) / (totals[0].sum()*factor)
                        np.testing.assert_allclose(score, [r[stored] for r in sequence], atol=1e-10, rtol=1e-10)
                        key = scale, method, subject, unit
                        self.scores[key] = score
                        self.samples[key] = (counts @ losses.T) / ((counts @ totals[0])[:,None]*factor)

    def change(self, source, scale, method, contrast, unit):
        """Compute a registered gain or loss rise from point estimates or bootstrap draws."""
        sign = 1 if contrast.lower_is_better else -1
        values = [source[scale,method,s,unit] for s in contrast.subjects]
        return sign * np.mean([v[...,contrast.end]-v[...,contrast.start] for v in values],axis=0)

    def contrast(self, scale, contrast, unit):
        """Return each branch's change and the paired effect oriented toward dreaming."""
        dream, text = [self.change(self.scores,scale,m,contrast,unit) for m in ARMS]
        dr, tx = [self.change(self.samples,scale,m,contrast,unit) for m in ARMS]
        sign = -1 if contrast.lower_is_better else 1
        return float(dream), float(text), float(sign*(dream-text)), sign*(dr-tx)

    def all_contrasts(self):
        """Report within-model comparisons in both units and compare models on common bytes."""
        for contrast in CONTRASTS:
            for unit in UNITS:
                contrasts = {}
                for scale in SCALES:
                    dream, text, effect, replicates = self.contrast(scale, contrast, unit)
                    low, high = np.quantile(replicates,[.025,.975])
                    contrasts[scale] = effect, replicates
                    yield dict(scale=scale, metric=contrast.name, start=contrast.start, end=contrast.end,
                               unit=unit, dream=dream, text=text, dream_advantage=effect, low95=low, high95=high)
                if unit == UNITS[1]:
                    effect7, a = contrasts["7b"]
                    effect22, b = contrasts["22b"]
                    lo, hi = np.quantile(b-a,[.025,.975])
                    yield dict(scale="22b minus 7b", metric=contrast.name, start=contrast.start, end=contrast.end,
                               unit=unit, dream_advantage=effect22-effect7, low95=lo, high95=hi)

    def daily_rows(self):
        """Emit each shared observation just once alongside its scoring denominators."""
        for scale in SCALES:
            for method in ARMS:
                for day, evaluation in enumerate(self.evaluations[scale,method]):
                    if method == "text" and day < 2:
                        continue
                    for subject,v in evaluation.items():
                        yield dict(model=scale, branch="shared" if day<2 else method, day=day,
                                   source_day=0 if not day else self.days[scale,method][day-1]["source_day"],
                                   subject=subject, passages=len(v["nll"]), native_targets=sum(v["tokens"]),
                                   shared_suffix_bytes=sum(v["suffix_bytes"]), ce_nats=v["ce"],
                                   bits_per_shared_byte=v["bits_per_byte"])

    def condition_rows(self):
        """Summarize each filled seven-day trajectory with the shared day cost itemized."""
        for scale in SCALES:
            for method in ARMS:
                def loss(subject, day):
                    return self.scores[scale,method,subject,UNITS[0]][day]

                cost = self.times[scale]
                yield dict(benchmark="seven-day full weight", model=scale.upper(),
                           method="Nightly dreams" if method=="dream" else "Text only",
                           seed=0, seeds=1, source=f"measurements.tar.gz / {scale}/{method}", unit=UNITS[0],
                           rate=self.get(f"{scale}/manifest.json")["signature"]["lr"],
                           dutch_forward=loss("dutch",0)-loss("dutch",2),
                           dutch_acquired=loss("dutch",2)-loss("dutch",4),
                           dutch_at_last_new=loss("dutch",4), dutch_final=loss("dutch",7),
                           dutch_gap2=loss("dutch",6)-loss("dutch",4),
                           dutch_gap=loss("dutch",7)-loss("dutch",4), gap_days_from_last_new=3,
                           real_dutch_rereads_after_last_new=False,
                           three_final=mean(loss(subject,7) for subject in LANG),
                           five_final=mean(loss(subject,7) for subject in SUBJECTS),
                           general_drift=mean(loss(subject,7)-loss(subject,0) for subject in GENERAL),
                           general_web_end=loss("web",7), gpu_hours=cost[method],
                           shared_gpu_hours=cost["shared"], standalone_gpu_hours=cost[method]+cost["shared"],
                           cost_basis="post-fork occupied GPU-h, add shared GPU-h once per pair")

    def training_rows(self):
        """Expose the actual nightly timings, optimizer position and dream diagnostics."""
        for scale in SCALES:
            events = [json.loads(line) for line in self.files[f"{scale}/events.jsonl"].splitlines()]
            completed = {(e["stage"],e["day"]):e for e in events if e["event"]=="day-complete"}
            for branch in ("shared", *ARMS):
                nights = (self.days[scale,"dream"][:1] if branch=="shared" else self.days[scale,branch][1:])
                for data in nights:
                    bedtime = data["bedtime"]
                    pool = bedtime.get("pool", {})
                    event = completed[branch,data["day"]]
                    yield dict(model=scale, branch=branch, day=data["day"], source_day=data["source_day"],
                               subject=data["domain"], optimizer_updates=data["updates"],
                               real_updates=114, dream_updates=data["updates"]-114,
                               cumulative_adam_steps=data["adam_steps"],
                               bedtime_kl=data["bedtime_kl"], pretrained_kl=data["base_kl"],
                               pool_size=pool.get("count",0), pool_entropy=pool.get("entropy"),
                               pool_degenerate_fraction=pool.get("degenerate"),
                               sampling_with_writer_seconds=bedtime["sampling_with_writer_seconds"],
                               reference_and_scoring_seconds=bedtime["reference_and_scoring_seconds"],
                               final_checkpoint_seconds=event["checkpoint_seconds"],
                               checkpoint_published_utc=event["time"],
                               text_seconds=data["timings"]["text_seconds"],
                               dream_seconds=data["timings"].get("dream_seconds",0.),
                               intermediate_checkpoint_seconds=data["timings"].get("checkpoint_seconds",0.),
                               evaluation_seconds=data["timings"]["evaluation_seconds"])


SCHEDULES = {
    "finetune_free":"Nightly dreams", "finetune_nodream":"Text only",
    "day_whole_morning_evening_dawn":"Close daytime repeats",
    "day_whole_morning_evening_once":"Evening review", "day_whole_ema_2day":"Moving teacher, close repeats",
}
PHASE_END = (6,12,20,26,27)


def long_runs():
    """One row per completed 38-day trajectory. Reused comparison arms enter once."""
    configs = []
    def add(model, method, seed, folder, cost=None, basis="worker"):
        configs.append((model,method,seed,folder,cost,basis))
    phase0 = "runs/phase0-evidence/colab"
    for scale, size in (("gpt2","124M"),("gpt2-medium","355M")):
        for path in sorted((ROOT / phase0 / scale).glob("*/records.json")):
            folder = str(path.parent.relative_to(ROOT))
            label = SCHEDULES[path.parent.name]
            if size=="355M" and label=="Nightly dreams":
                cost = read("docs/experiment1-355m/results.json")["total_seconds_on_one_l40s"]["Nightly dreaming"]/3600
                add(size,label,0,folder,cost)
            else:
                add(size,label,0,folder,basis="sum of nightly times")
    costs = read("docs/experiment1-355m/results.json")["total_seconds_on_one_l40s"]
    for arm, label in (("uniform_replay","Uniform replay"),("demand_replay","Streaming RoD"),("osft","Fixed-rank OSFT")):
        add("355M",label,0,f"runs/experiment1-355m/{arm}",costs[label]/3600)
    for tau in (776,1552):
        for seed in (0,1):
            folder = f"runs/experiment2-355m/tau-{tau}/seed-{seed}"
            add("355M",f"Rolling teacher {tau}",seed,folder,sum(x["seconds"] for x in read(folder+"/usage.json"))/3600)
    adapters = read("docs/lora-r8-355m/results.json")["resources"]
    for rank in (8,16,32,64):
        for arm, label, resource in (("free","dreams","dreams"),("nodream","text","text only")):
            add("355M",f"LoRA {rank} {label}",0,f"runs/lora-r{rank}-355m/official/lora{rank}_{arm}",
                adapters[f"Rank-{rank} {resource}"]["gpu_minutes"]/60)
    usages = read("runs/experiment1/usage.json")
    for seed in (0,1):
        for arm,label in SCHEDULES.items():
            key = f"seed-{seed}/{arm}"
            add("7B",label,seed,f"runs/experiment1/{key}",8*sum(r["seconds"] for r in usages if r["run"]==key)/3600)
    folder = "runs/experiment1-uniform-replay"
    add("7B","Uniform replay",0,folder+"/seed-0/uniform_replay",8*sum(x["seconds"] for x in read(folder+"/usage.json"))/3600)
    folder = "runs/olmo2-32b-lora/seed-0/lora32_free"
    add("32B","LoRA 32 dreams",0,folder,read(folder+"/complete.json")["allocated_l40s_gpu_hours"])
    rows = []
    for model,method,seed,folder,cost,basis in configs:
        path = folder + "/records.json"
        records = read(path)
        if [r["night"] for r in records] != list(range(39)):
            raise ValueError(path)
        ce = lambda day,subject: records[day]["eval"][subject]["ce"]
        base,pre,end,day22,final = [ce(d,"dutch") for d in (0,14,20,22,38)]
        if cost is None:
            cost = sum(r["seconds_total"] if "seconds_total" in r else r["seconds"] for r in records[1:])/3600
        rows.append(dict(benchmark="38-day",model=model,method=method,seed=seed,seeds=1,source=path,
                         gpu_hours=cost,cost_basis=basis,unit="nats/token",dutch_forward=base-pre,
                         dutch_acquired=pre-end,dutch_at_last_new=end,dutch_final=final,
                         dutch_gap2=day22-end,dutch_gap=final-end,dutch_clean_gap_after22=final-day22,
                         gap_days_from_last_new=18, real_dutch_rereads_after_last_new=method.startswith("Rolling"),
                         dutch_gap_start_pretrained_gain=base-end, five_first_endpoint=mean(ce(d,s) for d,s in zip(PHASE_END,SUBJECTS)),
                         five_final=mean(ce(38,s) for s in SUBJECTS), general_drift=mean(ce(38,s)-ce(0,s) for s in GENERAL),
                         general_web_end=ce(38,"web"), three_final=mean(ce(38,s) for s in LANG)))
    return rows


def reference_means():
    """Read Table 6 of the project's archived specification, preserving its rounded numbers."""
    path = "docs/Dreaming_Transformers_8B_Specification.pdf"
    tool = "/usr/bin/pdftotext" if Path("/usr/bin/pdftotext").exists() else "pdftotext"
    paper = subprocess.check_output([tool,"-layout",str(ROOT/path),"-"],text=True)
    table = paper.rsplit("Reference results from the GPT-2 series",1)[1].split("Table 6:")[0]
    rows = []
    for line in table.splitlines():
        if not re.match(r"^(124M|355M)\s", line):
            continue
        fields = re.split(r"\s{2,}", line.strip())
        model, method = fields[:2]
        learned, lost, web, drift, first_gain = [float(s.split()[0].replace("−","-")) for s in fields[2:]]
        rows.append(dict(benchmark="original 38-day aggregate",model=model,method=method,
                         seeds=3 if model=="124M" else 2, source=path+" (Appendix A, Table 6)",unit="nats/token",
                         five_first_endpoint=learned, five_final=round(learned+lost,3),five_endpoint_rise=lost,
                         general_web_end=web,base_dream_kl=drift,mean_same_day_gain=first_gain))
    if len(rows) != 13:
        raise ValueError("Expected all 13 original schedule rows")
    return rows


def switch_runs():
    """Read both seeds of the earlier four-method Dutch-to-German comparison."""
    path = "runs/retention-switch/summary_with_interleaved.json"
    source = read(path)["outcomes_by_seed"]
    labels = {"dream":"Nightly dreams","plain":"Text only","replay":"Replay, final block",
              "replay_interleaved":"Replay, interleaved"}
    return [dict(benchmark="three-day Dutch to German",model="7B",method=labels[method],seed=int(seed),
                 seeds=1,source=path,unit="nats/token",dutch_acquired=x["dutch_gain_before_switch"],
                 dutch_gap=x["dutch_loss_rise_after_switch"],gap_days_from_last_new=2,
                 dutch_final=x["daily_ce"][-1]["dutch"],german_acquired=x["german_loss_drop_after_switch"],
                 german_final=x["daily_ce"][-1]["german"], general_web_end=x["daily_ce"][-1]["web"],
                 gpu_hours=x["switch_worker_gpu_hours_including_setup_and_evaluation"],
                 cost_basis="German phase, excludes shared Dutch day",training_gpu_hours=x["switch_training_gpu_hours"])
            for seed,methods in source.items() for method,x in methods.items()]


def pilot_runs():
    """Recover acquisition, English drift and worker costs for the 7B rate pilot."""
    folder = "runs/phase1-evidence/fp16"
    ledger = read(folder+"/usage.json")
    rows = []
    for rate in ("3e-06","1e-05","3e-05"):
        for arm in ("finetune_free","finetune_nodream"):
            key = f"rates/{rate}/{arm}"
            path = folder+"/"+key+"/records.json"
            records = read(path)
            ce = lambda day,s:records[day]["eval"][s]["ce"]
            durations = [e["seconds"] for e in ledger if e["run"]==key]
            if not durations or len(records)!=10:
                raise ValueError(key)
            rows.append(dict(benchmark="nine-day rate pilot",model="7B",method=SCHEDULES[arm],seed=0,seeds=1,
                             rate=float(rate),source=path,unit="nats/token",code_change=ce(6,"code")-ce(0,"code"),
                             german_acquired=ce(6,"german")-ce(9,"german"),german_final=ce(9,"german"),
                             german_final_minus_base=ce(9,"german")-ce(0,"german"),
                             general_web_end=ce(9,"web"), wiki_drift=ce(9,"web")-ce(0,"web"),
                             gpu_hours=8*sum(durations)/3600,cost_basis="worker"))
    return rows


def calibration_runs():
    """Retain every adapter learning-rate fit on its separate development bank."""
    path = "docs/lora-r8-355m/results.json"
    all_rates = read(path)
    for arm, trials in all_rates["development"].items():
        match = re.fullmatch(r"lora(\d+)_(free|nodream)",arm)
        rank, mode = match.groups()
        label = "dreams" if mode=="free" else "text"
        for trial in trials:
            yield dict(benchmark="38-day adapter development bank",model="355M",method=f"LoRA {rank} {label}",
                       rate=trial["rate"],selected=trial["rate"]==all_rates["selection"][arm]["rate"],
                       source=path,unit="nats/token",five_final=trial["day38"],gpu_hours=trial["gpu_minutes"]/60,
                       cost_basis="development worker")


def source_probes():
    """List the original source readouts and the follow-up screen that selected Dutch."""
    path = "runs/phase1-evidence/fp16/novelty-seed1/results.json"
    for subject, seeds in read(path)["ce_drop"].items():
        for tag, value in seeds.items():
            yield dict(benchmark="original one-day source screen",model="7B",method="Text only",
                       seed=int(tag.removeprefix("seed")),seeds=1,rate=3e-6,subject=subject,
                       source=path,unit="nats/token",subject_acquired=value)
    path = "runs/phase1-evidence/fp16/summary.json"
    yield dict(benchmark="original source screen, first German day after code",model="7B",method="Text only",
               seed=0,seeds=1,rate=3e-6,subject="german",source=path,unit="nats/token",
               subject_acquired=read(path)["novelty"]["german"])
    path = "runs/novelty-candidate-evidence/candidate_results.json"
    for subject, seeds in read(path)["runs"].items():
        for seed,row in seeds.items():
            yield dict(benchmark="one-day candidate source",model="7B",method="Text only",seed=int(seed),seeds=1,
                       subject=subject,rate=3e-6,source=path,unit="nats/token",subject_acquired=row["ce_drop"],
                       subject_end=row["ce_after"],wiki_drift=row["wiki_text_ce_rise"])


def schedule_probes():
    """Record the first-day Python outcomes for the six corrected 7B implementation timings."""
    base = "runs/phase1-evidence/fp16"
    labels = {**SCHEDULES, "day_whole_morning_evening_dawn_live":"Close repeats, live targets"}
    for key, label in labels.items():
        path = f"{base}/timed/{key}/records.json"
        before, after = read(path)
        yield dict(benchmark="one-day 7B schedule timing",model="7B",method=label,seed=0,seeds=1,
                   rate=after["lr"]["0"],subject="code",source=path,unit="nats/token",
                   subject_acquired=before["eval"]["code"]["ce"]-after["eval"]["code"]["ce"],
                   subject_end=after["eval"]["code"]["ce"],
                   general_drift=mean(after["eval"][s]["ce"]-before["eval"][s]["ce"] for s in GENERAL),
                   gpu_hours=8*after["seconds_total"]/3600,cost_basis="one completed night including evaluation")


def osft_switch():
    """Summarize both German practice budgets from the independent OSFT development switch."""
    path = "runs/experiment1-355m/osft-probe/probe.json"
    probe = read(path)
    for passes, result in probe["following_lesson"].items():
        final = result["heldout"]
        yield dict(benchmark="three-day OSFT development switch",model="355M",
                   method=f"Fixed-rank OSFT, {passes} first German passes",
                   source=path,unit="nats/token",rate=probe["german_learning_rate"],
                   dutch_acquired=probe["original"]["Dutch"]-probe["after_dutch"]["Dutch"],
                   dutch_gap=final["Dutch"]-probe["after_dutch"]["Dutch"],gap_days_from_last_new=2,
                   german_acquired=probe["before_german"]["German"]-final["German"],
                   dutch_final=final["Dutch"],german_final=final["German"])


def instruction_controls():
    """Preserve native answer scores and sample caps for the independent dialogue streams."""
    path = "docs/citb-124m-500/paired-training-caps.csv"
    with (ROOT/path).open() as stream:
        records = [r for r in csv.DictReader(stream) if r["split"]=="test" and r["metric"]=="final"]
    methods = sorted({r["policy"] for r in records})
    rows = []
    for method in methods:
        for cap in (100,500):
            values = [float(r[f"cap{cap}_value"]) for r in records if r["policy"]==method]
            if len(values)!=2:
                raise ValueError(f"Expected both held-out orders for {method}")
            rows.append(dict(benchmark="38 instruction tasks, expanded panel",model="124M",method=method,
                             orders="2,3",source=path,unit="ROUGE-L points",training_examples_cap=cap,
                             final_answer_score=mean(values)))
    path = "docs/citb-124m/milestone-transfer.csv"
    with (ROOT/path).open() as stream:
        original = [r for r in csv.DictReader(stream) if r["horizon"]=="19" and r["stage"]=="19" and r["split"]=="test"]
    for method in methods:
        values = [float(r["AR_value"]) for r in original if r["policy"]==method]
        if len(values)!=2:
            raise ValueError(f"Expected both 19-task orders for {method}")
        rows.append(dict(benchmark="19 instruction tasks, expanded panel",model="124M",method=method,
                         orders="2,3",source=path,unit="ROUGE-L points",training_examples_cap=100,
                         final_answer_score=mean(values)))
    return rows

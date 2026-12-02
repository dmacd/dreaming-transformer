"""Catalog immutable checkpoints and physical attempts after the last calibration."""

from collections import defaultdict
from datetime import datetime
from pathlib import Path
import time

from .cluster import PROJECT, RESULTS, IMAGE
from .prepare import file_hash, QWEN_HASHES, WHEEL
from .protocol import START, MODELS, read_json, save_json


def catalog(root):
    """Identify restartable states and their serialized size independently of cost and rank."""
    common = {}
    for path in sorted(root.glob("*/warm/model.safetensors")):
        common[path.parent.parent.name] = dict(path=str(path), bytes=path.stat().st_size, sha256=file_hash(path),
                                                completion=read_json(path.with_name("complete.json")))
    states = {}
    for completed in sorted((root / "trajectories").glob("*/*/*/completed-prefix.json")):
        where = completed.parent
        pointer = where / "checkpoints/latest.json"
        if pointer.exists():
            saved = pointer.parent / read_json(pointer)["directory"]
            files = sorted(p for p in saved.iterdir() if p.is_file())
        else:
            files = [where / "retrieval-state.json"]
        ident = read_json(completed)
        states[where.relative_to(root).as_posix()] = dict(through=ident["through"], files=[
            dict(path=str(p), bytes=p.stat().st_size, sha256=file_hash(p)) for p in files])
    chosen = [key for key in states if key.startswith("trajectories/confirmation/")]
    return dict(common=common,states=states,selected_policy_checkpoints=chosen)


def dispositions(root):
    """Flag invalidated attempts by physical worker ID regardless of later reuse of a trial label."""
    jobs = [read_json(p) for p in (root / "jobs").glob("*.json")]
    values = {}
    archive = root / "superseded/qwen-sampling-defaults/qwen"
    if archive.is_dir():
        # Each affected label was rerun exactly once after the decoding correction.
        # Match archives to physical settings; keep all setup/training jobs and qualifying repeats.
        per_label = defaultdict(list)
        for row in jobs:
            if row["label"].startswith(("smoke-qwen-", "reader-qwen-", "ref-qwen-", "preparation-qwen-")):
                per_label[row["label"]].append(row)
        for label, attempts in per_label.items():
            ordered = sorted(attempts, key=lambda row: row["start"])
            if len(ordered) < 2 or ordered[-1]["status"] != "complete":
                raise ValueError(f"Missing corrected measurement for {label}")
            for row in ordered[:1]:
                if row["status"] == "complete":
                    values[row["worker"]] = "superseded Qwen sampling defaults"
    correction = root / "superseded/dream-practice-denominator"
    if correction.is_dir():
        pilot_dt = sorted((r for r in jobs if r["label"].startswith("preparation-qwen-pilot-qwen-dt-")
                           and r.get("worker") not in values),key=lambda r:r["start"])
        if len(pilot_dt)!=2 or pilot_dt[-1]["status"]!="complete":
            raise ValueError("Missing independent dream-token budget rerun")
        values[pilot_dt[0]["worker"]]="superseded dream training budget per current pass"
    for row in jobs:
        if row["status"] != "complete":
            log = next((root / "jobs").glob(f'{row["label"]}-{int(row["start"]*1000)}.log'), None)
            tail = log.read_text(errors="replace").strip().splitlines()[-1:] if log else []
            values[row.get("worker",row["label"])] = " / ".join([row["status"], *tail])
    return values


def main():
    """Seal the execution inventory after tests, corrected runs and end calibration finished."""
    if len(list((RESULTS / "calibration").glob("end-gpu-*.json"))) != 8:
        raise ValueError("Missing end calibration")
    inputs=PROJECT/"inputs"
    files=[inputs/"oaks-babi.json",inputs/WHEEL]
    if (inputs/"oaks-evaluate.py").exists():
        files.append(inputs/"oaks-evaluate.py")
    files += [inputs/"qwen"/file for file in QWEN_HASHES]
    gpt=inputs/"gpt2"
    if not (gpt/"model.safetensors").is_file():
        gpt=Path.home()/"dreaming-transformer-phase0/cache/hub/models--openai-community--gpt2/snapshots"/MODELS["gpt2"][1]
    files += [gpt/file for file in ("config.json","model.safetensors","tokenizer.json","merges.txt","vocab.json")]
    save_json(RESULTS/"input-provenance.json",{str(p):file_hash(p) for p in files})
    save_json(RESULTS / "checkpoint-catalog.json", catalog(RESULTS))
    if (RESULTS/"superseded/qwen-sampling-defaults").is_dir():
        # Initial filenames truncated at a decimal point in the learning rate. Ten retry headers
        # replaced the originals. Recover their observed occupancy from the original dispatcher stdout.
        report=read_json(Path(__file__).parent/"references/initial-prefix-worker-stdout.json")
        for label,r in report.items():
            _,model,world,stage,rate=label.split("-")
            stop=datetime.fromisoformat(r["utc"]).timestamp()
            old=RESULTS/"superseded/qwen-sampling-defaults"/model/world/f"prefix-{int(stage):02d}-lr-{rate}"/"complete.json"
            if not old.is_file():
                raise ValueError(f"Missing original completed reference {old}")
            record=dict(label=label,worker="original-stdout-"+label,gpu=None,start=stop-r["seconds_rounded"],
                        end=stop,seconds=r["seconds_rounded"],status="complete",image=IMAGE,
                        invocation=["economics.qualification","prefix",model,world,int(stage),float(rate)],
                        timing_source="original dispatcher stdout, nearest second; start inferred from completion",
                        seconds_resolution=1,algorithm_seconds=read_json(old)["seconds"])
            save_json(RESULTS/"jobs"/("original-stdout-"+label+".json"),record)
    save_json(RESULTS / "attempt-dispositions.json", dispositions(RESULTS))
    end = time.time()
    old = read_json(RESULTS / "clock.json") if (RESULTS / "clock.json").exists() else {}
    old.update(start_epoch=START, deadline_epoch=START + 21600, workers_sealed_epoch=end)
    save_json(RESULTS / "clock.json", old)
    result = read_json(RESULTS / "protocol-freeze.json")
    save_json(RESULTS / "campaign-complete.json", dict(result="confirmation" if result["qualified"] else "qualification diagnostic",
        start_epoch=START, end_of_workers_epoch=end, campaign_root=str(RESULTS)))


if __name__ == "__main__":
    main()

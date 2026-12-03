"""Execute a deadline-bounded TRACE comparison on snet-cluster and resume its phase boundaries."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import sys

from economics.cluster import IMAGE, PROJECT, RELEASE, RESULTS, run_job
from economics.protocol import read_json, save_json
from .budget import estimate
from .calibration import calibrate
from .dispatch import dispatch
from .stream import CONFIRM, DEV_SEED, SOURCES

FAMILIES=("dt","replay","osft","retrieval")
ARCHIVE=PROJECT/"inputs/trace-001/TRACE-Benchmark.zip"
END=float(os.environ["TRACE_DEADLINE"])


def cpu(label,args,limit):
    logs=RESULTS/"analysis-jobs"
    logs.mkdir(exist_ok=True)
    start=time.time()
    name=f"trace-score-{int(start*1000)}-{label}"
    base=logs/f"{label}-{int(start*1000)}"
    cmd=["docker","run","--rm","--name",name,"--network","none","--cpus=4","--user",f"{os.getuid()}:{os.getgid()}",
         "-e","PYTHONPATH=/work:/work/src","-e","OPENBLAS_NUM_THREADS=1","-e","OMP_NUM_THREADS=1",
         "-v",f"{RELEASE}:/work:ro","-v",f"{PROJECT}/inputs:/inputs:ro","-v",f"{RESULTS}:/results",
         "-w","/work",IMAGE,"nice","-n","10","python","-um","economics.trace.measure",*map(str,args)]
    status="failed"
    with base.with_suffix(".log").open("w") as fh:
        try:
            subprocess.run(cmd,stdout=fh,stderr=subprocess.STDOUT,timeout=max(1,limit-start),check=True)
            status="complete"
        except subprocess.TimeoutExpired:
            subprocess.run(["docker","stop","-t","3",name],stdout=fh,stderr=fh)
            status="deadline"
        finally:
            save_json(base.with_suffix(".json"),dict(label=label,args=args,start=start,seconds=time.time()-start,status=status))
    if status!="complete":
        raise RuntimeError(f"{label}: {status}")


def trajectory_job(phase,family,number,seed,through):
    label=f"tune-{family}-{number}-{through}" if phase=="development" else f"confirm-{family}-{seed}"
    return (label,"economics.trace.trajectory",phase,family,number,seed,through)


def metric(phase,family,number,seed,through,draws,deadline):
    result=RESULTS/"analysis"/phase/f"{family}-{number}"/str(seed)/f"through-{through}-draws-{draws}.json"
    if not result.exists():
        cpu(f"score-{phase}-{family}-{number}-{seed}-{through}-{draws}",
            ["policy",phase,family,number,seed,through,draws],deadline)
    return read_json(result)


def ranking(row):
    return (bool(row["unresolved"]),not row["feasible"],row["violation_points"],row["seconds"],row["candidate"])


def lane(family,lane_number,gpu,budget):
    numbers=list(range(lane_number,8,2))
    search_end=budget["search_end_epoch"]
    allowance=max(0,(budget["family_worker_seconds_cap"]-budget["pilot_worker_seconds"][family])/2)
    def spent():
        rows=(read_json(f) for f in (RESULTS/"jobs").glob(f"tune-{family}-*.json"))
        return sum(r["seconds"] for r in rows if int(r["label"].split("-")[2]) in numbers)
    def try_job(n,h):
        dest=RESULTS/"trajectories/development"/f"{family}-{n}"/str(DEV_SEED)/"committed.json"
        if dest.exists() and read_json(dest)["stage"]>=h:
            return metric("development",family,n,DEV_SEED,h,0,END)
        stop=min(search_end,time.time()+allowance-spent())
        if time.time()+20>=stop:
            return None
        j=trajectory_job("development",family,n,DEV_SEED,h)
        for attempt in range(2):
            r=run_job(gpu,j,stop)
            if r["status"]=="complete":
                return metric("development",family,n,DEV_SEED,h,0,END)
            if r["status"]=="deadline" or time.time()+20>=stop:
                break
        return None
    initial=[metric("development",family,n,DEV_SEED,8,0,END) for n in (0,1)]
    best=min(initial,key=ranking)["candidate"]
    if best in numbers:
        try_job(best,50)
    # Alternate lanes explore disjoint candidates, sharing both a time window and equal capacity.
    for n in numbers[1:]:
        try_job(n,8)
    prefix=[row for n in numbers if (row:=try_job(n,8)) is not None]
    for row in sorted(prefix,key=ranking):
        try_job(row["candidate"],24)
    middle=[]
    for n in numbers:
        path=RESULTS/"analysis/development"/f"{family}-{n}"/str(DEV_SEED)/"through-24-draws-0.json"
        if path.is_file():
            middle.append(read_json(path))
    for row in sorted(middle,key=ranking):
        try_job(row["candidate"],50)
    return dict(family=family,lane=lane_number,worker_seconds=spent(),allowance=allowance)


def search(budget):
    for f in FAMILIES:
        for n in (0,1):
            metric("development",f,n,DEV_SEED,8,0,END)
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs=[pool.submit(lane,f,n,i+4*n,budget) for i,f in enumerate(FAMILIES) for n in (0,1)]
        return [j.result() for j in jobs]


def freeze():
    selected,development={},{}
    for family in FAMILIES:
        rows=[]
        for n in range(8):
            path=RESULTS/"analysis/development"/f"{family}-{n}"/str(DEV_SEED)
            choices=[read_json(f) for f in path.glob("through-*-draws-0.json")]
            rows+=choices
        horizon=max(r["through"] for r in rows)
        best=min((r for r in rows if r["through"]==horizon),key=ranking)
        selected[family]=best["candidate"]
        development[family]={k:best[k] for k in ("through","candidate","feasible","violation_points","first_violation","seconds")}
    save_json(RESULTS/"frozen.json",dict(epoch=time.time(),selected=selected,development=development,
              reference=read_json(RESULTS/"qualification.json"),campaign=read_json(Path(__file__).with_name("campaign.json")),
              search_budget=read_json(RESULTS/"budget.json")))


def confirm(budget):
    frozen=read_json(RESULTS/"frozen.json"); lr=frozen["reference"]["rate"]
    jobs=[]
    for seed in CONFIRM:
        for f,n in frozen["selected"].items():
            root=RESULTS/"trajectories/confirmation"/f"{f}-{n}"/str(seed)/"committed.json"
            if not root.exists() or read_json(root)["stage"]<50:
                forecast=max(budget["profiles"][f"{f}-{c}"]["per_seed_seconds"][str(seed)] for c in (0,1))
                jobs.append((forecast,trajectory_job("confirmation",f,n,seed,50)))
        for s in SOURCES:
            if not (RESULTS/"references/test"/str(seed)/str(lr)/s/"complete.json").is_file():
                jobs.append((budget["reference_worker_seconds"][s],(f"ref-{s}-test-{seed}-{lr}",
                             "economics.trace.reference",s,"test",seed,lr)))
    ordered=[j for _,j in sorted(jobs,key=lambda p:-p[0])]
    result=dispatch(ordered,END-budget["analysis_reserve_seconds"])
    completed={r["label"] for r in result if r["status"]=="complete"}
    retry=[job for job in ordered if job[0] not in completed]
    if retry and time.time()<END-35*60:
        result+=dispatch(retry,END-35*60)
    return result


def prerequisites():
    files=[RESULTS/"calibration"/f"start-gpu-{i}.json" for i in range(8)]
    files += [RESULTS/"preflight"/f"{p}{f}.json" for p in ("","resume-") for f in FAMILIES]
    files += [RESULTS/"references/eval"/str(DEV_SEED)/str(lr)/s/"complete.json" for lr in (3e-5,1e-5) for s in SOURCES]
    return files


def pilot_complete():
    return all((p:=RESULTS/"trajectories/development"/f"{f}-{n}"/str(DEV_SEED)/"committed.json").is_file()
               and read_json(p)["stage"]>=8 for f in FAMILIES for n in (0,1))


def prep():
    if len(list((RESULTS/"calibration").glob("start-gpu-*.json")))!=8 and not calibrate("start"):
        raise RuntimeError("calibration failed")
    for module,prefix in (("preflight","smoke"),("resume","resume")):
        missing=[f for f in FAMILIES if not (RESULTS/"preflight"/f"{'' if module=='preflight' else 'resume-'}{f}.json").exists()]
        result=dispatch([(f"{prefix}-{f}",f"economics.trace.{module}",f) for f in missing],END)
        if any(r["status"]!="complete" for r in result):
            raise RuntimeError(f"{module} failed")
    for lr in (3e-5,1e-5):
        todo=[s for s in SOURCES if not (RESULTS/"references/eval"/str(DEV_SEED)/str(lr)/s/"complete.json").exists()]
        dispatch([(f"ref-{s}-eval-{DEV_SEED}-{lr}","economics.trace.reference",s,"eval",DEV_SEED,lr) for s in todo],END)
    if not pilot_complete():
        jobs=read_json(Path(__file__).with_name("pilot-jobs.json"))
        todo=[]
        for j in jobs:
            _,_,_,f,n,seed,h=j
            p=RESULTS/"trajectories/development"/f"{f}-{n}"/seed/"committed.json"
            if not p.exists() or read_json(p)["stage"]<int(h):
                todo.append(j)
        dispatch(todo,END)


def main():
    RESULTS.mkdir(parents=True,exist_ok=True)
    with (RESULTS/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if "--adopt-running" in sys.argv:
            idle_since=time.time()
            adopt_until=min(time.time()+2*3600,END-3*3600)
            while time.time()<adopt_until and (not pilot_complete() or not all(p.exists() for p in prerequisites())):
                if any((RESULTS/"jobs").glob("*.running")):
                    idle_since=time.time()
                elif time.time()-idle_since>90:
                    break
                time.sleep(10)
        prep()
        if not pilot_complete() or not all(p.exists() for p in prerequisites()):
            raise RuntimeError("Preflight or reference incomplete; inspect physical job logs")
        if not (RESULTS/"qualification.json").exists():
            cpu("qualify",["qualify"],END)
        qualification=read_json(RESULTS/"qualification.json")
        if not qualification["required"]:
            save_json(RESULTS/"outcome.json",dict(status="qualification-failed",epoch=time.time()))
            return
        if not (RESULTS/"budget.json").exists():
            save_json(RESULTS/"budget.json",estimate(RESULTS,ARCHIVE,time.time(),END))
        budget=read_json(RESULTS/"budget.json")
        if not (RESULTS/"frozen.json").exists():
            lanes=search(budget)
            save_json(RESULTS/"search-lanes.json",lanes)
            freeze()
        confirm(budget)
        frozen=read_json(RESULTS/"frozen.json")
        if len(list((RESULTS/"calibration").glob("end-gpu-*.json")))!=8:
            calibrate("end")
        pending=[]
        jobs=[(f,n,seed) for f,n in frozen["selected"].items() for seed in CONFIRM]
        def analyze(j):
            f,n,seed=j
            try:
                metric("confirmation",f,n,seed,50,2000,END)
                return None
            except (subprocess.SubprocessError, RuntimeError, OSError, ValueError) as exc:
                return dict(family=f,seed=seed,error=str(exc))
        with ThreadPoolExecutor(max_workers=4) as group:
            pending=[x for x in group.map(analyze,jobs) if x is not None]
        save_json(RESULTS/"outcome.json",dict(status="incomplete" if pending else "complete",pending=pending,epoch=time.time()))


if __name__=="__main__":
    main()


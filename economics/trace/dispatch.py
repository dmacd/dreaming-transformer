"""Host-side dispatch into niced, offline, isolated one-GPU workers."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

from economics.cluster import RESULTS, run_job
from economics.protocol import save_json
from .stream import SOURCES


def dispatch(queue, limit, devices=tuple(range(8))):
    from queue import Queue, Empty
    q=Queue()
    for job in queue:
        q.put(job)
    def worker(gpu):
        rows=[]
        while time.time() < limit:
            try:
                job=q.get_nowait()
            except Empty:
                break
            result=run_job(gpu,job,limit)
            rows.append(result)
        return rows
    with ThreadPoolExecutor(max_workers=len(devices)) as workers:
        result=[r for batch in workers.map(worker,devices) for r in batch]
    return result


def main():
    mode, *args=sys.argv[1:]
    until=float(os.environ["TRACE_DEADLINE"])
    if mode=="reference":
        split,seed,lr=args
        jobs=[(f"ref-{s}-{split}-{seed}-{lr}","economics.trace.reference",s,split,seed,lr) for s in SOURCES]
    elif mode=="jobs":
        jobs=json.loads(Path(args[0]).read_text())
    else:
        raise ValueError(mode)
    result=dispatch(jobs,until)
    if len(result)!=len(jobs) or any(r["status"]!="complete" for r in result):
        raise SystemExit(1)


if __name__=="__main__":
    main()


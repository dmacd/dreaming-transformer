"""Calibrate each occupied device under the TRACE campaign's absolute deadline."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import sys
import time

from economics.cluster import IMAGE, RESULTS, inventory, run_job
from economics.protocol import save_json


def calibrate(label):
    RESULTS.mkdir(parents=True, exist_ok=True)
    end = float(os.environ["TRACE_DEADLINE"])
    save_json(RESULTS / f"hardware-{label}.json", dict(epoch=time.time(), gpus=inventory(),
              meminfo=Path("/proc/meminfo").read_text(), image=IMAGE, deadline=end))
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = [pool.submit(run_job, gpu, (f"cal-{label}-{gpu}", "economics.calibrate", label, gpu), end)
                for gpu in range(8)]
        return all(x.result()["status"] == "complete" for x in jobs)


if __name__ == "__main__":
    sys.exit(0 if calibrate(sys.argv[1]) else 1)


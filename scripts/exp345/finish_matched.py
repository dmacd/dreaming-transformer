"""Collect independently selected endpoints and verified 180-day measurements as fits finish."""

import json
import os
from pathlib import Path
import subprocess
import time

from dispatch import STUDY, run_fits

RELEASE = Path(__file__).resolve().parents[2]


def main():
    group = "matched-dated"
    fits = [(arm, seed) for arm in ("compute_replay", "pooled_iid") for seed in (0, 1)]
    pending = list(fits)
    while pending:
        ready = []
        for arm, seed in pending:
            path = STUDY / f"runs/{group}/seed-{seed}/{arm}"
            marker = "allocation-complete.json" if arm == "pooled_iid" else "complete.json"
            if (path / marker).is_file():
                ready.append((arm, seed))
        if ready:
            run_fits("matched-heldout", list(ready), lambda a, s, gpu:
                     [str(RELEASE / "scripts/exp345/endpoint_holdout.py"), "job", a, str(s), gpu])
            pending = [key for key in pending if key not in ready]
        if pending:
            time.sleep(30)
    for arm, seed in fits:
        fit = STUDY / f"runs/{group}/seed-{seed}/{arm}"
        slots = json.loads((fit / "snapshots/index.json").read_text())
        output = STUDY / f"results/capabilities/{group}/seed-{seed}/{arm}"
        while not all((output / f"night-{int(n):04d}/complete.json").is_file() for n in slots):
            time.sleep(20)
    subprocess.run(["docker", "run", "--rm", "--network=none", "--cpus=3", "--cpu-shares=128",
                    "--memory=16g", "--user", f"{os.getuid()}:{os.getgid()}", "-e", "OMP_NUM_THREADS=2",
                    "-v", f"{RELEASE}:/work:ro", "-v", f"{STUDY}:/study", "dreaming-transformer:phase0-verified",
                    "nice", "-n", "10", "python", "-u", "/work/scripts/exp345/matched_results.py", "/study"], check=True)
    print("Collected the two replay and two offline controls and all sixteen independent endpoints.", flush=True)


if __name__ == "__main__":
    main()

"""Continue a stopped study fit under the owner's explicit finite-spike decision."""

import fcntl
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from dispatch import STUDY, free_devices
from recover_replay import source_identity


def verify_release(old, new, patch):
    before, previous = source_identity(old)
    after, current = source_identity(new)
    if {name for name in current.keys() | previous.keys() if current.get(name) != previous.get(name)} != {
        "__main__.py", "trainer.py"
    }:
        raise ValueError("Unexpected training files differ between source releases")
    paths = ("src/dreaming_transformer/__main__.py", "src/dreaming_transformer/trainer.py", "scripts/experiment345_worker.py")
    with TemporaryDirectory() as temp:
        restored = Path(temp)
        for name in paths:
            (restored / name).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(new / name, restored / name)
        subprocess.run(["git", "apply", "--reverse", str(patch)], cwd=restored, check=True)
        if any((restored / name).read_bytes() != (old / name).read_bytes() for name in paths):
            raise ValueError("Training or launch behavior changed beyond the reviewed patch")
    return before, after


def continue_run(seed):
    arm = "replay_stored"
    run = STUDY / "runs/core" / f"seed-{seed}" / arm
    old, new = (STUDY / "releases" / name for name in ("controls-v3", "controls-v4"))
    patch = STUDY / "control/finite-spike-controls.patch"
    before, after = verify_release(old, new, patch)
    while True:
        if (run / "complete.json").is_file():
            return
        file = run / "attempts.jsonl"
        if file.exists():
            last = json.loads(file.read_text().splitlines()[-1])
            if last["release"] == str(old) and last["exit_code"]:
                break
        time.sleep(4)
    with (run / ".worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (run / "complete.json").is_file():
            return
        manifest_path = run / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        archive = run / "recovery/finite-spike"
        receipt = archive / "decision.json"
        if manifest["source_sha256"] == before:
            tail = (run / "worker.log").read_text().rstrip().splitlines()[-1]
            match = re.fullmatch(r"FloatingPointError: Night (\d+) (\w+) loss ([^ ]+) violates the stability check", tail)
            if not match or not math.isfinite(float(match[3])):
                raise ValueError(f"Only a confirmed finite loss alert can be continued automatically: {tail}")
            pointer = json.loads((run / "checkpoints/latest.json").read_text())["directory"]
            checkpoint = run / "checkpoints" / pointer
            data = json.loads((checkpoint / "run.json").read_text())
            night = data["records"][-1]["night"]
            if manifest["arm"] != arm or data["reservoir"]["seen"] != 608 * night:
                raise ValueError("Unexpected run or incomplete checkpoint reservoir")
            archive.mkdir(exist_ok=True, parents=True)
            step_logs = [f.name for f in run.glob("steps-from-*.csv")]
            for name in ("manifest.json", "records.json", "stability-checks.jsonl", "attempts.jsonl", "protocol-stop.json", *step_logs):
                if (run / name).is_file():
                    shutil.copy2(run / name, archive / ("before-" + name))
            decision = {
                "decision": "Study owner instructed the campaign to record finite spikes and continue at the same learning rate. Nonfinite losses and gradients still stop training.",
                "before": before, "after": after, "patch_sha256": sha256(patch.read_bytes()).hexdigest(),
                "stopped_night": int(match[1]), "kind": match[2], "batch_loss": float(match[3]),
                "resume_after_night": night, "checkpoint": pointer,
                "checkpoint_metadata_sha256": sha256((checkpoint / ".metadata").read_bytes()).hexdigest(),
                "checkpoint_run_sha256": sha256((checkpoint / "run.json").read_bytes()).hexdigest(),
            }
            receipt.write_text(json.dumps(decision, indent=2) + "\n")
            manifest["options"]["record_finite_spikes"] = True
            manifest["source_sha256"] = after
            tmp = manifest_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(manifest, indent=2) + "\n")
            tmp.replace(manifest_path)
        elif manifest["source_sha256"] != after or not receipt.is_file():
            raise ValueError("Missing finite-spike transition record")
    while True:
        with (STUDY / "control/gpu-launch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            devices = free_devices()
            if devices:
                gpu = devices[0]
                proc = subprocess.Popen(
                    ["nice", "-n", "10", sys.executable, "-u", str(new / "scripts/experiment345_worker.py"),
                     "core", arm, str(seed), gpu]
                )
                (STUDY / "control" / f"gpu-{gpu}.pid").write_text(str(proc.pid))
                print(f"Continuing {arm}, seed {seed}, on GPU {gpu}", flush=True)
                break
        time.sleep(1)
    if proc.wait():
        raise RuntimeError(f"Inspect the worker log for {arm} seed {seed}")


if __name__ == "__main__":
    continue_run(int(sys.argv[1]))

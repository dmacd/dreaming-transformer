"""Continue an interrupted stored-replay fit after verifying a monitoring-only source change."""

import fcntl
from hashlib import sha256
import json
import subprocess
import sys
import time

from dispatch import STUDY, free_devices


def source_identity(release):
    package = release / "src/dreaming_transformer"
    files = {p.name: p.read_bytes() for p in sorted(package.glob("*.py"))}
    digest = sha256()
    for name, data in files.items():
        digest.update(name.encode())
        digest.update(data)
    return digest.hexdigest(), files


def migrate(run, old_release, new_release):
    """Keep weights, optimizer, reservoir, random streams and hyperparameters at their committed boundary."""
    old_hash, old = source_identity(old_release)
    new_hash, new = source_identity(new_release)
    changed = {name for name in old.keys() | new.keys() if old.get(name) != new.get(name)}
    if changed != {"trainer.py"}:
        raise ValueError(f"Unexpected recovery source changes: {changed}")

    # Equivalence is checked byte-for-byte outside the loss diagnostic and its JSON logger import.
    def without_guard(data):
        head, guard = data.split(b"    def _check_loss(", 1)
        _, tail = guard.split(b"    def _apply_gradients(", 1)
        return head.replace(b"\nimport json\n", b"\n") + tail

    if without_guard(old["trainer.py"]) != without_guard(new["trainer.py"]):
        raise ValueError("The optimizer or training logic changed outside the replay diagnostic")
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["arm"] != "replay_stored" or manifest["source_sha256"] not in (old_hash, new_hash):
        raise ValueError("Unexpected source or schedule for recovery")
    archive = run / "recovery"
    archive.mkdir(exist_ok=True)
    if manifest["source_sha256"] == new_hash:
        if not (archive / "diagnostic-change.json").exists():
            raise ValueError("Missing transition record for this release")
        return
    pointer = json.loads((run / "checkpoints/latest.json").read_text())["directory"]
    checkpoint = run / "checkpoints" / pointer
    saved = json.loads((checkpoint / "run.json").read_text())
    night = saved["records"][-1]["night"]
    if saved["reservoir"]["seen"] != night * 608:
        raise ValueError("The recovery checkpoint does not contain the full registered reservoir history")
    (archive / "manifest-before.json").write_bytes(manifest_path.read_bytes())
    transition = {
        "before": old_hash,
        "after": new_hash,
        "checkpoint": pointer,
        "night": night,
        "checkpoint_metadata_sha256": sha256((checkpoint / ".metadata").read_bytes()).hexdigest(),
        "checkpoint_run_sha256": sha256((checkpoint / "run.json").read_bytes()).hexdigest(),
        "reason": "Confirm a sampled replay loss alert against the exact current reservoir mean before the optimizer step.",
    }
    (archive / "diagnostic-change.json").write_text(json.dumps(transition, indent=2) + "\n")
    temp = manifest_path.with_suffix(".tmp")
    temp.write_text(json.dumps(manifest | {"source_sha256": new_hash}, indent=2) + "\n")
    temp.replace(manifest_path)
    print(f"Verified the source change and preserved checkpoint night {night} in {run}", flush=True)


def recover(seed):
    old, new = (STUDY / "releases" / name for name in ("controls-v2", "controls-v3"))
    run = STUDY / "runs/core" / f"seed-{seed}" / "replay_stored"
    while True:
        if (run / "complete.json").exists():
            return
        attempts = run / "attempts.jsonl"
        if attempts.exists():
            last = json.loads(attempts.read_text().splitlines()[-1])
            if last["exit_code"] and last["release"] == str(old):
                break
        time.sleep(15)
    message = (run / "worker.log").read_text().rstrip().splitlines()[-1]
    if "FloatingPointError:" not in message or " replay loss " not in message:
        raise ValueError("The interrupted condition has a different failure: " + message)
    with (run / ".worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        migrate(run, old, new)
    while True:
        with (STUDY / "control/gpu-launch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            devices = free_devices()
            if devices:
                gpu = devices[0]
                proc = subprocess.Popen(
                    [
                        "nice",
                        "-n",
                        "10",
                        sys.executable,
                        "-u",
                        str(new / "scripts/experiment345_worker.py"),
                        "core",
                        "replay_stored",
                        str(seed),
                        gpu,
                    ]
                )
                (STUDY / "control" / f"gpu-{gpu}.pid").write_text(str(proc.pid))
                break
        time.sleep(3)
    print(f"Resuming seed {seed} on GPU {gpu}", flush=True)
    if proc.wait():
        raise RuntimeError(f"Review the resumed seed-{seed} worker log")


if __name__ == "__main__":
    recover(int(sys.argv[1]))

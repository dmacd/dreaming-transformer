"""Follow this campaign's live receipts and surface failed attempts and stage completion."""

import json
from pathlib import Path
import sys
import time


def last_line(path):
    if not path.exists() or not path.stat().st_size:
        return ""
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - 4096))
        return f.read().decode(errors="replace").strip().splitlines()[-1]


def snapshot(root):
    """Read atomic records, task-level receipts, and the last progress line for source preparation."""
    status = {}
    for period in ("core", "pilot", "dated"):
        path = root / "runs" / period
        progress = {}
        for run in sorted(path.glob("seed-*/*")):
            records = run / "records.json"
            night = json.loads(records.read_text())[-1]["night"] if records.exists() else "starting"
            if (run / "complete.json").exists():
                state = "done"
            elif "Error" in last_line(run / "worker.log"):
                state = last_line(run / "worker.log")
            else:
                state = night
            progress[run.parent.name[-1] + "/" + run.name] = state
        if progress:
            status[period] = progress
    for name in ("corpus-code", "corpus-science", "windows-dated", "finish-pilot", "finish-dated"):
        status[name] = last_line(root / "control" / (name + ".log"))
    for period in ("pilot", "dated"):
        if (root / "inputs" / period / "questions.log").exists():
            status[period + " questions"] = last_line(root / "inputs" / period / "questions.log")
    checkpoints = root / "results/capabilities"
    for path in sorted(checkpoints.glob("*/*/*/night-*/capabilities.log")):
        folder = path.parent
        if (folder / "complete.json").exists():
            value = "done"
        else:
            value = last_line(path)[-175:]
        status[str(folder.relative_to(checkpoints))] = value
    gate = root / "results/pilot/gate.json"
    if gate.exists():
        status["pilot gate"] = json.loads(gate.read_text())["passed"]
    return status


if __name__ == "__main__":
    root = Path(sys.argv[1])
    previous = {}
    while True:
        current = snapshot(root)
        changes = {k: v for k, v in current.items() if previous.get(k) != v}
        if changes:
            print(time.strftime("%H:%M:%S", time.gmtime()), json.dumps(changes), flush=True)
        previous = current
        if (
            len(list((root / "results/capabilities/core").glob("*/*/*/complete.json"))) == 16
            and "pilot gate" in current
        ):
            if (
                current["pilot gate"] is False
                or len(list((root / "results/capabilities/dated").glob("*/*/*/complete.json"))) == 60
            ):
                if len(list((root / "runs/core").glob("*/*/complete.json"))) == 11:
                    break
        time.sleep(60)

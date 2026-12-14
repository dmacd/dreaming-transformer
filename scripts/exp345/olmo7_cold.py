"""Transfer verified, newly produced 7B archives between the cluster and the project machine when needed."""

import argparse
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import re
import shlex
import shutil
import socket
import subprocess
import time

from olmo7_campaign import ROOT, read, write
from verify_delivery import file_digest

QUEUE = ROOT / "control/archive-transfers"
LOCAL = Path(__file__).resolve().parents[2] / "runs/olmo7-milestones"
HOST = "snet-cluster"


def files(folder):
    return {
        p.name: file_digest(p)
        for p in sorted(folder.iterdir())
        if p.is_file() and p.name != "location.json"
    }


def key_for(folder, direction):
    rel = folder.relative_to(ROOT)
    if not re.fullmatch(
        r"runs/(?:dated|standard-dated|matched-dated)/seed-[01]/[a-z0-9_]+/snapshot-deltas/night-\d{4}-[a-f0-9]{32}",
        rel.as_posix(),
    ):
        raise ValueError("Only new official milestone archives may enter cold storage")
    return direction + "-" + sha256(rel.as_posix().encode()).hexdigest()[:24]


def request(folder, direction):
    key = key_for(folder, direction)
    QUEUE.mkdir(parents=True, exist_ok=True)
    ticket = QUEUE / (key + ".json")
    if not ticket.exists():
        checks = (
            files(folder)
            if direction == "pull"
            else read(folder / "location.json")["files_sha256"]
        )
        if not any(n.endswith(".safetensors.delta") for n in checks):
            raise ValueError("Incomplete compressed model")
        for n in checks:
            if Path(n).name != n:
                raise ValueError("Invalid checkpoint file name")
        write(
            ticket,
            {
                "key": key,
                "archive": str(folder.relative_to(ROOT)),
                "direction": direction,
                "files_sha256": checks,
                "done": False,
            },
        )
    return ticket


def ensure_room(arm):
    sizes = read(ROOT / "results/snapshot-storage.json")
    model = sizes["uncompressed_bytes"]
    # A rolling full-Adam checkpoint holds six BF16-model equivalents. Publication briefly
    # retains two copies. Include online EMA, validation-selected FP32 weights and all HF exports.
    equivalents = (
        12
        + (4 if arm == "day_whole_ema_rolling" else 0)
        + (11 if arm == "pooled_iid" else 6)
        + 1
    )
    rolling = ROOT / "scratch/recovery-0-1-2-3-4-5-6-7/checkpoints"
    reusable = sum(p.stat().st_blocks * 512 for p in rolling.rglob("*") if p.is_file())
    while shutil.disk_usage(ROOT).free + reusable < equivalents * model:
        candidates = sorted(
            ROOT.glob("runs/*/seed-*/*/snapshot-deltas/night-*/delta.json"),
            key=lambda p: p.stat().st_mtime,
        )
        found = next(
            (
                p.parent
                for p in candidates
                if not (p.parent / "location.json").exists()
                and any(p.parent.glob("*.safetensors.delta"))
            ),
            None,
        )
        if found is None:
            raise OSError(
                f"The {arm} fit requires space for its recovery state and milestone exports; no verified archive is available to transfer"
            )
        ticket = request(found, "pull")
        while not read(ticket)["done"]:
            time.sleep(30)


def remote_confirm(key, submitted):
    if not re.fullmatch(r"(pull|return)-[a-f0-9]{24}", key):
        raise ValueError("Unknown transfer key")
    ticket = QUEUE / (key + ".json")
    info = read(ticket)
    archive = ROOT / info["archive"]
    if (
        key_for(archive, info["direction"]) != key
        or submitted["files_sha256"] != info["files_sha256"]
    ):
        raise ValueError("Transferred hashes differ from the registered archive")
    if info["direction"] == "pull":
        if not Path(submitted["local_path"]).is_absolute():
            raise ValueError(
                "The receiving archive must have a permanent local location"
            )
        location = archive / "location.json"
        if not location.exists():
            if files(archive) != info["files_sha256"]:
                raise ValueError("Original archive changed during transfer")
            write(location, submitted)
        elif read(location) != submitted:
            raise ValueError("The existing archive has a different verified location")
        # The exact, verified bytes now live on the receiving machine; leave the manifest on both.
        for n in info["files_sha256"]:
            if n.endswith(".safetensors.delta"):
                (archive / n).unlink(missing_ok=True)
    else:
        returned = ROOT / "scratch" / key
        if files(returned) != info["files_sha256"]:
            raise ValueError("Returned archive failed its original hashes")
    write(ticket, {**info, "done": True})


@contextmanager
def temporary_source(folder):
    if not (folder / "location.json").exists():
        yield folder
        return
    ticket = request(folder, "return")
    with ticket.with_suffix(".access.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        info = read(ticket)
        target = ROOT / "scratch" / info["key"]
        if info["done"] and not target.exists():
            write(ticket, {**info, "done": False})
        while not read(ticket)["done"]:
            time.sleep(15)
        try:
            yield target
        finally:
            # This transfer scratch is a second copy of the sealed archive on the project machine.
            shutil.rmtree(target)


def service(release):
    script = ROOT / "releases" / release / "scripts/exp345/olmo7_cold.py"
    if not re.fullmatch(r"[0-9a-f]{7,40}", release):
        raise ValueError("Use the frozen release ID")
    LOCAL.mkdir(parents=True, exist_ok=True)
    with (LOCAL / ".service.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            result = subprocess.run(
                [
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    HOST,
                    shlex.join(["python3", str(script), "pending"]),
                ],
                capture_output=True,
                text=True,
            )
            if result.returncode:
                print(result.stderr[-500:], flush=True)
                time.sleep(60)
                continue
            queue = json.loads(result.stdout)
            for item in queue["pending"]:
                key = item["key"]
                archive = ROOT / item["archive"]
                if key != key_for(archive, item["direction"]):
                    raise ValueError("Server requested an unrelated archive")
                local = LOCAL / archive.relative_to(ROOT / "runs")
                if item["direction"] == "pull":
                    local.mkdir(parents=True, exist_ok=True)
                    subprocess.run(
                        [
                            "rsync",
                            "-a",
                            "--partial",
                            "--protect-args",
                            f"{HOST}:{archive}/",
                            str(local) + "/",
                        ],
                        check=True,
                    )
                if files(local) != item["files_sha256"]:
                    raise ValueError(
                        f"Received checkpoint differs from the original {local}"
                    )
                if item["direction"] == "return":
                    # The remote parent exists under the study scratch area. Only the keyed leaf is new.
                    subprocess.run(
                        [
                            "rsync",
                            "-a",
                            "--partial",
                            "--protect-args",
                            str(local) + "/",
                            f"{HOST}:{ROOT}/scratch/{key}/",
                        ],
                        check=True,
                    )
                receipt = {
                    "files_sha256": item["files_sha256"],
                    "local_path": str(local),
                    "host": socket.gethostname(),
                }
                subprocess.run(
                    [
                        "ssh",
                        "-o",
                        "BatchMode=yes",
                        HOST,
                        shlex.join(["python3", str(script), "confirm", key]),
                    ],
                    input=json.dumps(receipt),
                    text=True,
                    check=True,
                )
                print(f"Verified {item['direction']} {local}", flush=True)
            if queue["finished"] and not queue["pending"]:
                return
            time.sleep(60)


if __name__ == "__main__":
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pending", "confirm", "service"))
    parser.add_argument("value", nargs="?")
    args = parser.parse_args()
    if args.mode == "service":
        while True:
            try:
                service(args.value)
                break
            except subprocess.CalledProcessError as failure:
                print(
                    f"Transfer interrupted with exit {failure.returncode}; retrying from the partial copy.",
                    flush=True,
                )
                time.sleep(60)
    elif args.mode == "confirm":
        remote_confirm(args.value, json.load(sys.stdin))
    else:
        pending = [
            r for p in sorted(QUEUE.glob("*.json")) if not (r := read(p))["done"]
        ]
        finished = (ROOT / "results/dated-completed.json").exists() or (
            ROOT / "results/dated-decision.json"
        ).exists()
        print(json.dumps({"pending": pending, "finished": finished}))

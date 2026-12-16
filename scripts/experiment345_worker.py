"""Run an isolated, resumable GPT-2 job on one cluster GPU and account for its time."""

import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time


STUDY = Path(os.environ.get("DREAMING_STUDY_ROOT", "/data/dreaming-gpt2-exp345"))
PHASE0 = Path.home() / "dreaming-transformer-phase0"
REVISION = "6dcaa7a952f72f9298047fd5137cd6e4f05f41da"
CORE = (
    "finetune_free",
    "finetune_nodream",
    "day_whole_morning_evening_dawn",
    "day_whole_morning_evening_once",
    "day_whole_ema_2day",
)


def run(arm, seed, gpu, stream, *, ppm=None, restart_check=False, until=None, compute_matched=False,
        extend_iid=False):
    """Launch or resume exactly one named condition with its frozen release and image."""
    release = Path(__file__).resolve().parents[1]
    group = stream
    condition = arm
    if ppm is not None:
        if arm != "standard_replay":
            raise ValueError("This campaign tunes the standard replay fraction")
        group = "standard-restart" if restart_check else f"standard-{stream}"
        if stream == "pilot":
            condition = f"{arm}-{ppm}ppm"
    if compute_matched:
        if stream != "dated" or arm not in ("standard_replay", "pooled_iid") or restart_check:
            raise ValueError("Compute matching requires an official dated control")
        if arm == "standard_replay" and ppm is None:
            raise ValueError("Compute-matched replay requires its fixed fraction")
        group = "matched-dated"
        condition = "compute_replay" if arm == "standard_replay" else arm
    elif arm == "pooled_iid":
        raise ValueError("Pooled training requires the same-seed dreaming budget")
    folder = STUDY / "runs" / group / f"seed-{seed}" / condition
    folder.mkdir(parents=True, exist_ok=True)
    base_data = PHASE0 / "data/gpt2-medium-colab-rebuilt"
    days = 3 if restart_check else {"core": 38, "pilot": 14, "dated": 180}[stream]
    with (folder / ".worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if extend_iid and (arm != "pooled_iid" or not (folder / "complete.json").is_file()):
            raise ValueError("An allocation continuation needs a completed pooled fit")
        if (folder / "complete.json").is_file() and not extend_iid:
            return
        image = subprocess.check_output(
            ["docker", "image", "inspect", "--format={{.Id}}", "dreaming-transformer:phase0-verified"],
            text=True,
        ).strip()
        cmd = [
            "docker",
            "run",
            "--rm",
            "--network=none",
            "--gpus",
            f"device={gpu}",
            "--cpus=4",
            "--cpu-shares=256",
            "--memory=28g",
            "--shm-size=2g",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--name",
            f"gpt345-{group}-{seed}-{condition}",
            "-e",
            "PYTHONPATH=/work/src",
            "-e",
            "HF_HOME=/cache",
            "-e",
            "HF_HUB_OFFLINE=1",
            "-e",
            "OMP_NUM_THREADS=4",
            "-e",
            f"DREAMING_IMAGE_ID={image}",
            "-v",
            f"{release}:/work:ro",
            "-v",
            f"{PHASE0}/cache:/cache:ro",
            "-v",
            f"{base_data}:/data:ro",
            "-v",
            f"{folder}:/result",
        ]
        if stream != "core":
            cmd.extend(["-v", f"{STUDY}/inputs/{stream}:/dated:ro"])
        cmd.extend(
            [
                image,
                "nice",
                "-n",
                "10",
                "python",
                "-u",
                "-m",
                "dreaming_transformer",
                "run",
                "--model",
                "openai-community/gpt2-medium",
                "--revision",
                REVISION,
                "--profile",
                "colab",
                "--device",
                "cuda",
                "--data",
                "/data",
                "--lr",
                "3e-5",
                "--record-finite-spikes",
                "--seed",
                str(seed),
                "--arm",
                arm,
                "--days",
                str(days),
                "--record-batches",
                "--output",
                "/result",
                "--checkpoint-every",
                "2",
            ]
        )
        if stream == "core" and seed == 0 and arm in CORE:
            nights = ([0] if arm == "finetune_free" else []) + [12, 26, 38]
            cmd.extend(["--snapshot-nights", *map(str, nights)])
        if stream != "core":
            cmd.extend(["--dated-stream", "/dated"])
        if stream == "dated":
            cmd.extend(["--snapshot-nights", *map(str, range(30, 181, 30))])
        if ppm is not None:
            cmd.extend(["--replay-ppm", str(ppm)])
            if stream == "core":
                cmd.extend(["--snapshot-nights", "38"])
        if until is not None:
            cmd.extend(["--until-night", str(until)])
        if (folder / "manifest.json").exists():
            cmd.append("--resume")
        if arm == "pooled_iid":
            attempts = folder / "attempts.jsonl"
            already_spent = sum(json.loads(line)["seconds"] for line in attempts.read_text().splitlines()) if attempts.exists() else 0
            cmd[cmd.index(image):] = [image, "nice", "-n", "10", "python", "-u", "/work/scripts/exp345/pooled_iid.py",
                                      "--seed", str(seed), "--prior-seconds", str(already_spent)]
            if "DREAMING_STUDY_ROOT" in os.environ:
                budget = STUDY / "results/matched-budget.json"
                if not budget.is_file():
                    raise ValueError("Missing new-stream compute allocation")
                cmd[cmd.index(image):cmd.index(image)] = ["-v", f"{budget}:/budget.json:ro"]
                cmd.extend(["--budget", "/budget.json", "--whole-allocation"])
            if extend_iid:
                if json.loads((folder / "selection.json").read_text())["reason"] != "learning_budget":
                    return
                cmd.append("--extend-allocation")
        start = time.monotonic()
        receipt = {
            "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "gpu": gpu,
            "image": image,
            "release": str(release),
            "command": cmd,
        }
        with (folder / "worker.log").open("a") as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        receipt.update(seconds=time.monotonic() - start, exit_code=result.returncode)
        with (folder / "attempts.jsonl").open("a") as out:
            print(json.dumps(receipt), file=out)
        result.check_returncode()
        records = json.loads((folder / "records.json").read_text())
        if arm == "pooled_iid":
            selection = json.loads((folder / "selection.json").read_text())
            if records[selection["selected_index"]]["role"] != "selected" or selection["distinct_windows_seen"] < 1:
                raise ValueError("Missing selected offline endpoint")
        elif [r["night"] for r in records] != list(range((until or days) + 1)):
            raise ValueError(f"Incomplete nightly records in {folder}")
        if until is not None and until < days:
            return
        tmp = folder / ".complete.tmp"
        completion = {"arm": arm, "seed": seed}
        completion["pooled_dates" if arm == "pooled_iid" else "days"] = days
        tmp.write_text(json.dumps(completion, indent=2) + "\n")
        tmp.replace(folder / "complete.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stream", choices=("core", "pilot", "dated"))
    parser.add_argument("arm")
    parser.add_argument("seed", type=int, choices=(0, 1))
    parser.add_argument("gpu")
    parser.add_argument("--replay-ppm", type=int)
    parser.add_argument("--restart-check", action="store_true")
    parser.add_argument("--compute-matched", action="store_true")
    parser.add_argument("--extend-iid", action="store_true")
    parser.add_argument("--until-night", type=int)
    args = parser.parse_args()
    run(args.arm, args.seed, args.gpu, args.stream, ppm=args.replay_ppm,
        restart_check=args.restart_check, until=args.until_night, compute_matched=args.compute_matched,
        extend_iid=args.extend_iid)

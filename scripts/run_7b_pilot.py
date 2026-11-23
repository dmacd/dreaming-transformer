"""Run the approved OLMo 2 pilot with offline workers and a compute guard."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import os
import subprocess
import sys
import time


MODEL = "allenai/OLMo-2-1124-7B"
REVISION = "7df9a82518afdecae4e8c026b27adccc8c1f0032"
NIGHT = "finetune_free"
PLAIN = "finetune_nodream"
DAWN = "day_whole_morning_evening_dawn"
LIVE = f"{DAWN}_live"
CORE = (PLAIN, NIGHT, DAWN, "day_whole_morning_evening_once", "day_whole_ema_2day")
RATES = (3e-6, 1e-5, 3e-5)
NOVELTY = ("dutch", "pubmed", "french")
TIMED_RATE = 1e-5


class PilotStop(RuntimeError):
    pass


@dataclass(frozen=True)
class Run:
    name: str
    arm: str
    rate: float
    days: int
    live: bool = False
    domain: str | None = None
    seed: int = 0
    data: str = "/data/olmo2-7b-pdf"


def write_text(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.pending")
    with temporary.open("w") as file:
        file.write(text)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def write_json(path: Path, value) -> None:
    write_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_json(path: Path):
    return json.loads(path.read_text())


def status(directory: Path, message: str) -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    text = f"{stamp} {message}"
    write_text(directory / "status", text + "\n")
    print(text, flush=True)


def wait_for_data(directory: Path) -> None:
    status(directory, "WAITING_FOR_PREPARATION")
    marker = directory / "prepare_status"
    until = time.monotonic() + 7200
    while time.monotonic() < until:
        if marker.exists():
            state = marker.read_text().strip().split(maxsplit=2)[1]
            if state == "READY":
                return
            if state == "STOPPED":
                raise PilotStop("Input preparation stopped. See prepare.log.")
        time.sleep(10)
    raise PilotStop("Input preparation exceeded the wait period.")


class Pilot:
    def __init__(
        self, root: Path, image: str, budget: float, *, release: Path | None = None, fp16_dreams: bool = False,
        directory: Path | None = None,
    ):
        self.directory = root / "pilot" if directory is None else directory
        self.budget = budget
        self.fp16_dreams = fp16_dreams
        self.usage_path = self.directory / "usage.json"
        self.usage = read_json(self.usage_path) if self.usage_path.exists() else []
        self.runtime = [
            "docker", "run", "--rm", "--network", "none", "--gpus", "all", "--shm-size", "16g",
            "--user", f"{os.getuid()}:{os.getgid()}",
            "-e", "CUDA_DEVICE_ORDER=PCI_BUS_ID", "-e", "NCCL_P2P_DISABLE=1", "-e", "NCCL_SOCKET_IFNAME=lo",
            "-e", "OMP_NUM_THREADS=4", "-e", "TOKENIZERS_PARALLELISM=false",
            "-e", "HF_HOME=/cache", "-e", "HF_HUB_OFFLINE=1", "-e", f"DREAMING_IMAGE_ID={image}",
            "-v", f"{root / 'cache'}:/cache:ro", "-v", f"{root / 'data'}:/data:ro",
            "-v", f"{self.directory}:/pilot",
        ]
        if release is not None:
            self.runtime.extend((
                "-v", f"{release / 'src'}:/experiment/src:ro",
                "-e", "PYTHONPATH=/experiment/src", "-e", "PYTHONDONTWRITEBYTECODE=1",
            ))
        self.runtime.append(image)

    @property
    def spent(self) -> float:
        return sum(job["seconds"] for job in self.usage)

    def run(self, run: Run) -> list[dict]:
        path = self.directory / run.name
        records_path = path / "records.json"
        existing = read_json(records_path) if records_path.exists() else []
        if [row["night"] for row in existing] == list(range(run.days + 1)):
            return existing
        checkpoint = path / "checkpoints" / "latest.json"
        if (path / "manifest.json").exists() and not checkpoint.exists():
            raise PilotStop(f"{run.name} has an incomplete run without a checkpoint. See its run.log.")

        # Leave time for Docker startup and the timeout's final termination grace period.
        remaining = int(self.budget - self.spent) - 45
        if remaining <= 0:
            raise PilotStop("The pilot node-hour limit has been reached.")
        occupied = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True,
        ).strip()
        if occupied:
            raise PilotStop("The eight GPUs must be free before starting a pilot run.")
        status(self.directory, f"RUNNING {run.name}")
        path.mkdir(parents=True, exist_ok=True)
        command = [
            *self.runtime, "timeout", "--signal=TERM", "--kill-after=30s", f"{remaining}s",
            "torchrun", "--nnodes=1", "--nproc-per-node=8", "--rdzv-backend=static",
            "--master-addr=127.0.0.1", "--master-port=29500",
            "-m", "dreaming_transformer", "run", "--profile", "pdf", "--device", "cuda",
            "--model", MODEL, "--revision", REVISION, "--arm", run.arm, "--seed", str(run.seed),
            "--days", str(run.days), "--lr", str(run.rate), "--output", f"/pilot/{run.name}",
            "--data", run.data, "--generation-batch", "16", "--checkpoint-every", "6",
        ]
        if self.fp16_dreams:
            command.append("--fp16-dream-generation")
        if run.live:
            command.append("--live-fixed-targets")
        if run.domain is not None:
            command.extend(("--first-day-domain", run.domain))
        if checkpoint.exists():
            command.append("--resume")
        code = None
        start = time.monotonic()
        try:
            with (path / "run.log").open("a") as log:
                code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
        finally:
            self.usage.append({"run": run.name, "seconds": time.monotonic() - start, "exit_code": code})
            write_json(self.usage_path, self.usage)
        if code:
            raise PilotStop(f"{run.name} exited with status {code}. See its run.log.")
        records = read_json(records_path)
        if [row["night"] for row in records] != list(range(run.days + 1)):
            raise PilotStop(f"{run.name} is missing nightly records.")
        return records

    def projection(self, timed: dict[str, dict]) -> dict:
        seconds = {name: row["seconds_total"] for name, row in timed.items()}
        elapsed = {job["run"]: job["seconds"] for job in self.usage if job["exit_code"] == 0}
        sweeps = [(f"rates/{rate}/{arm}", arm, 9) for rate in RATES for arm in (NIGHT, PLAIN)]
        novelty = [(f"novelty/{domain}", PLAIN, 1) for domain in NOVELTY]
        compute = startup = 0.0
        for name, arm, nights in (*sweeps, *novelty):
            if arm not in seconds:
                continue
            path = self.directory / name
            records = path / "records.json"
            if records.exists() and read_json(records)[-1]["night"] == nights:
                continue
            checkpoint = path / "checkpoints/latest.json"
            saved_night = 0
            if checkpoint.exists():
                saved = path / "checkpoints" / read_json(checkpoint)["directory"]
                saved_night = read_json(saved / "run.json")["records"][-1]["night"]
            compute += (nights - saved_night) * seconds[arm]
            startup += max(0.0, elapsed.get(f"timed/{arm}", seconds[arm]) - seconds[arm])
        forecast = self.spent + compute + startup
        projection = {
            "measured_timed_days_seconds": seconds,
            "elapsed_node_hours": self.spent / 3600,
            "projected_pilot_node_hours_from_measured_arms": forecast / 3600,
            "future_training_node_hours_from_measured_arms": compute / 3600,
            "future_setup_node_hours_from_measured_arms": startup / 3600,
            "pilot_node_hour_limit": self.budget / 3600,
            "experiment_1_measured_arms_node_hours_excluding_setup": 76 * sum(
                seconds.get(arm, 0) for arm in CORE
            ) / 3600,
            "experiment_1_measured_arms": [arm for arm in CORE if arm in timed],
        }
        write_json(self.directory / "projection.json", projection)
        if forecast > self.budget:
            raise PilotStop(
                f"Measured timings project {forecast / 3600:.2f} L40S node-hours "
                f"for the pilot versus the {self.budget / 3600:g}-hour limit."
            )
        return projection


def verify_targets(precomputed: dict, live: dict) -> dict:
    def metrics(record: dict) -> dict:
        return {
            **{f"eval/{name}": values["ce"] for name, values in record["eval"].items()},
            **{
                f"{field}/{mark}/{name}": value
                for field in ("sameday", "midday")
                for mark, row in record[field].items()
                for name, value in row.items()
            },
        }

    fixed, online = map(metrics, (precomputed, live))
    if fixed.keys() != online.keys():
        raise PilotStop("T4 day-one probes differ between the two teacher paths.")
    deltas = {key: abs(fixed[key] - online[key]) for key in fixed}
    same_pools = (
        precomputed["dream_hashes"] == live["dream_hashes"] and precomputed["held_hash"] == live["held_hash"]
    )
    return {"T4_max_ce_delta": max(deltas.values()), "ce_deltas": deltas, "T5_equal_pool_hashes": same_pools}


def execute(pilot: Pilot) -> None:
    directory = pilot.directory
    timed = {}
    projection = None
    report = {
        "model": MODEL, "revision": REVISION, "timed_rate": TIMED_RATE,
        "dream_precision": "fp16" if pilot.fp16_dreams else "bf16", "timed": timed,
    }
    report_path = directory / "summary.json"
    for name in (*CORE[:3], LIVE, *CORE[3:]):
        rows = pilot.run(Run(f"timed/{name}", DAWN if name == LIVE else name, TIMED_RATE, 1, live=name == LIVE))
        timed[name] = rows[1]
        if "night_0" not in report:
            report["night_0"] = rows[0]["eval"]
            report["tokenizer"] = read_json(directory / "timed" / name / "manifest.json")["tokenizer"]
        if name == LIVE:
            targets = report["targets"] = verify_targets(timed[DAWN], timed[LIVE])
            write_json(report_path, report)
            if targets["T4_max_ce_delta"] > 0.002 or not targets["T5_equal_pool_hashes"]:
                raise PilotStop("The live and precomputed target comparison failed. See summary.json.")
        write_json(report_path, report)
        projection = pilot.projection(timed)
    report["projection"] = projection

    sweep = report["learning_rates"] = {}
    eligible = []
    for rate in RATES:
        sweep[str(rate)] = {}
        for arm in (NIGHT, PLAIN):
            rows = pilot.run(Run(f"rates/{rate}/{arm}", arm, rate, 9))
            ce = {name: [row["eval"][name]["ce"] for row in rows] for name in rows[0]["eval"]}
            sweep[str(rate)][arm] = {
                "nightly_ce": ce,
                "code_taught": ce["code"][6] - ce["code"][0],
                "german_change": ce["german"][9] - ce["german"][6],
                "web_rise": ce["web"][9] - ce["web"][0],
            }
            write_json(report_path, report)
        if sweep[str(rate)][NIGHT]["web_rise"] <= 0.05:
            eligible.append(rate)
    rate = report["recommended_rate"] = max(eligible, default=None)
    write_json(report_path, report)
    if rate is None:
        raise PilotStop("No tested rate met the web CE criterion. See summary.json.")

    ce = sweep[str(rate)][PLAIN]["nightly_ce"]
    novelty = report["novelty"] = {
        "code": ce["code"][0] - ce["code"][1],
        "german": ce["german"][6] - ce["german"][7],
    }
    for domain in NOVELTY:
        rows = pilot.run(Run(f"novelty/{domain}", PLAIN, rate, 1, domain=domain))
        novelty[domain] = rows[0]["eval"][domain]["ce"] - rows[1]["eval"][domain]["ce"]
        write_json(report_path, report)
    report["below_novelty_threshold"] = [domain for domain, gain in novelty.items() if gain < 0.05]
    report["elapsed_node_hours"] = pilot.spent / 3600
    write_json(report_path, report)
    status(directory, "COMPLETE_AWAITING_G1")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("image", help="immutable Docker image ID")
    parser.add_argument("--node-hours", type=float, default=3.0)
    parser.add_argument("--release", type=Path, help="frozen source release to mount read-only")
    parser.add_argument("--fp16-dream-generation", action="store_true")
    args = parser.parse_args()
    if not 0 < args.node_hours < float("inf"):
        parser.error("Use a positive, finite node-hour limit")
    if not args.image.startswith("sha256:") or len(args.image) != 71:
        parser.error("Pass the immutable sha256 Docker image ID")
    root = args.project.resolve()
    release = args.release.resolve() if args.release is not None else None
    if release is not None and not (release / "src/dreaming_transformer/__main__.py").is_file():
        parser.error("The release must contain the dreaming_transformer package")
    directory = root / "pilot"
    with (directory / ".pilot-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            wait_for_data(directory)
            execute(Pilot(root, args.image, 3600 * args.node_hours, release=release, fp16_dreams=args.fp16_dream_generation))
        except PilotStop as error:
            status(directory, f"STOPPED {error}")
            return 1
        except Exception:
            status(directory, "FAILED See pilot.log.")
            raise
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Sample the official GPT-2 workers' device memory from their host, including setup and checkpoints."""

import csv
from pathlib import Path
import subprocess
import time


def sample(study: Path, controller: int) -> None:
    """Record driver-reported memory for each official child of the detached training controller."""
    threads = Path(f"/proc/{controller}/task")
    outputs = {f"/study/official/{arm}" for arm in ("lora8_free", "lora8_nodream")}
    destination = study / "official-device-memory.csv"
    print(f"Recording whole-process GPU memory in {destination}", flush=True)
    with destination.open("a", buffering=1) as handle:
        writer = csv.writer(handle, lineterminator="\n")
        if not handle.tell():
            writer.writerow(("unix_seconds", "arm", "pid", "device_memory_mib"))
        while threads.exists() and not (study / "complete.json").exists():
            children = set()
            for child_list in threads.glob("*/children"):
                try:
                    children.update(child_list.read_text().split())
                except (FileNotFoundError, ProcessLookupError):
                    continue
            official = {}
            for child in children:
                try:
                    args = Path(f"/proc/{child}/cmdline").read_bytes().decode().split("\0")
                except (FileNotFoundError, ProcessLookupError):
                    continue
                if "--output" not in args or (output := args[args.index("--output") + 1]) not in outputs:
                    continue
                official[child] = Path(output).name
            if official:
                rows = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                                                "--format=csv,noheader,nounits"], text=True)
                for fields in csv.reader(rows.splitlines(), skipinitialspace=True):
                    if len(fields) == 2 and fields[0] in official and fields[1].isdigit():
                        writer.writerow((f"{time.time():.3f}", official[fields[0]], fields[0], fields[1]))
            time.sleep(1)


if __name__ == "__main__":
    import sys
    sample(Path(sys.argv[1]).resolve(), int(sys.argv[2]))

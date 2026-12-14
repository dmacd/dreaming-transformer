"""Grade generated HumanEval completions inside a CPU-only, disposable sandbox."""

import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen


ROOT = Path("/data/dreaming-gpt2-exp345")
GRADER_REVISION = "b9453e8f1865df0a0057a1383767caa400acfbcf"
GRADER_SHA = "79901c6f5b59701c465b164aed290fa53abc35abc80a5378fc10f4dac1f9a84c"


def inside():
    from execution import check_correctness

    for item in json.load(sys.stdin):
        result = check_correctness(item["problem"], item["completion"], 3.0)
        print(
            json.dumps(
                {
                    "id": result["task_id"],
                    "correct": int(result["passed"]),
                    "outcome": str(result["result"])[:400],
                }
            ),
            flush=True,
        )


def sandbox(items):
    """Pass only the test batch on stdin. The sandbox receives no credentials, GPUs or writable host files."""
    grader = ROOT / "inputs/grade/execution.py"
    if not grader.exists():
        grader.parent.mkdir(exist_ok=True, parents=True)
        url = f"https://raw.githubusercontent.com/openai/human-eval/{GRADER_REVISION}/human_eval/execution.py"
        grader.write_bytes(urlopen(url, timeout=30).read())
    if sha256(grader.read_bytes()).hexdigest() != GRADER_SHA:
        raise ValueError("Official HumanEval grader digest changed")
    cmd = [
        "docker",
        "run",
        "--rm",
        "-i",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=32",
        "--memory=512m",
        "--memory-swap=512m",
        "--cpus=1",
        "--cpu-shares=128",
        "--ulimit",
        "nofile=64:64",
        "--ulimit",
        "fsize=8388608:8388608",
        "--user",
        "65534:65534",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,nodev,size=32m,mode=1777",
        "-e",
        "HOME=/tmp",
        "-e",
        "OPENBLAS_NUM_THREADS=1",
        "-v",
        f"{grader}:/grader/execution.py:ro",
        "-v",
        f"{Path(__file__).resolve()}:/grader/isolated_grade.py:ro",
        "dreaming-transformer:phase0-verified",
        "nice",
        "-n",
        "10",
        "python",
        "-B",
        "/grader/isolated_grade.py",
        "--inside",
    ]
    p = subprocess.run(
        cmd, input=json.dumps(items), text=True, capture_output=True, timeout=45 + 6 * len(items), check=True
    )
    results = list(map(json.loads, p.stdout.splitlines()))
    if [r["id"] for r in results] != [r["problem"]["task_id"] for r in items]:
        raise ValueError("Isolated grader returned incomplete results")
    return results


def grade(folder, bank=None):
    target = folder / "humaneval-grades.jsonl.gz"
    if target.exists():
        return
    bank = ROOT / "inputs/capabilities" if bank is None else bank
    with gzip.open(bank / "humaneval.jsonl.gz", "rt") as f:
        problems = {r["id"]: r for r in map(json.loads, f)}
    with gzip.open(folder / "humaneval.jsonl.gz", "rt") as f:
        generations = list(map(json.loads, f))
    items = [
        {
            "problem": {
                "task_id": r["id"],
                **{k: problems[r["id"]][k] for k in ("prompt", "test", "entry_point")},
            },
            "completion": r["response"],
        }
        for r in generations
        if "response" in r
    ]
    start = time.monotonic()
    results = []
    for n in range(0, len(items), 24):
        results.extend(sandbox(items[n : n + 24]))
    tmp = target.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        for row in results:
            print(json.dumps(row), file=f)
    tmp.replace(target)
    (folder / "grader.json").write_text(
        json.dumps(
            {
                "revision": GRADER_REVISION,
                "sha256": GRADER_SHA,
                "count": len(results),
                "seconds_cpu_runner": time.monotonic() - start,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "--inside":
        inside()
    elif sys.argv[1] == "--check":
        problem = {
            "task_id": "smoke",
            "entry_point": "add",
            "prompt": "def add(a,b):\n",
            "test": "def check(f):\n    assert f(2,3)==5",
        }
        result = sandbox(
            [{"problem": problem, "completion": s} for s in ("    return a+b\n", "    return a-b\n")]
        )
        if [r["correct"] for r in result] != [1, 0]:
            raise ValueError(result)
        print(json.dumps(result))
    else:
        grade(Path(sys.argv[1]))

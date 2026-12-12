"""On snet-cluster, verify both finished jobs and emit their measurement archive on stdout."""

from collections import Counter
from datetime import datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import gzip
import json
import subprocess
import sys
import tarfile

ROOT = Path("/data/dreaming-fullrank-seven")
DAYS = [7, 8, 18, 19, 21, 22, 36]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def collect():
    """Package the matched source evidence after each final four-rank checkpoint is durable."""
    files = {}
    validation = {"input": {}, "checkpoints": {}, "occupied_intervals": {}}
    inputs = ROOT / "input" / "seven"
    files["input-manifest.json"] = (inputs / "manifest.json").read_bytes()
    data_manifest = json.loads(files["input-manifest.json"])
    verified_traces = []
    verified_rows = []
    passage_bytes = []
    statuses = [json.loads(line) for line in subprocess.check_output([ROOT / "control","status"], text=True).splitlines()]
    for status in statuses:
        scale = status["scale"]
        job = ROOT / "jobs" / scale
        require(status["complete"] and status["container"] == "exited" and status["exit"] == 0,
                f"{scale}: waiting for completed worker exit")
        require(status["cold_restart_verified"], f"{scale}: restart proof missing")
        def record(relative):
            data = (job / relative).read_bytes()
            files[f"{scale}/{relative}"] = data
            return json.loads(data)

        manifest = record("manifest.json")
        signature = manifest["signature"]
        data = (inputs / f"{scale}.json").read_bytes()
        require(sha256(data).hexdigest() == signature["data"] == data_manifest["files"][scale], "Native input digest")
        prepared = json.loads(data)
        require(signature["text"] == data_manifest["text_sha256"] and signature["seed"] == 0
                and signature["lr"] == 3e-6 and signature["world_size"] == 4, "Matched training configuration")
        require(len(prepared["evaluation"]) == 8 and all(len(bank["rows"]) == 128
                for bank in prepared["evaluation"].values()), "Eight fixed evaluation banks")
        require([d["source_day"] for d in prepared["days"]] == signature["source_days"] == DAYS, "Source days")
        source_rows = [d["source_rows"] for d in prepared["days"]]
        require(len({(name, i) for day in source_rows for name,i in day}) == 4256, "Unique real passages")
        traces = [d["updates"] for d in prepared["days"]]
        for day in traces:
            require(Counter(step[0] for step in day) == {"text":114,"dream":114,"block_dream":160}, "Update counts")
            require(all(len(step[2]) == 16 for step in day), "Batch width")
        verified_rows.append(source_rows)
        verified_traces.append(traces)
        passage_bytes.append({k:v["common_bytes"] for k,v in prepared["evaluation"].items()})
        validation["input"][scale] = {"trace_sha256":[d["trace_sha256"] for d in prepared["days"]],
                                      "source_days":DAYS, "native_input_sha256":signature["data"]}
        record("baseline/evaluation.json")
        record("baseline/ready.json")
        complete = record("complete.json")
        require(signature == complete["signature"], "Completion identity")
        for stage, days, updates, final_steps in (("shared",[1],114,114), ("dream",range(2,8),388,2442),
                                                  ("text",range(2,8),114,798)):
            for n in days:
                result = record(f"{stage}/day-{n:02d}.json")
                require((result["day"],result["source_day"],result["updates"]) == (n,DAYS[n-1],updates),
                        f"{scale} {stage} lesson {n}")
                require(result["adam_steps"] == 114 + (n-1)*updates, "Optimizer cursor")
                require(result["bedtime"]["signature"] == signature, "Bedtime identity")
                require(set(result["evaluation"]) == set(prepared["evaluation"]), "Evaluation coverage")
                if stage == "dream":
                    require(result["bedtime"]["pool"]["count"] == 2048, "Dream pool count")
                for subject, bank in prepared["evaluation"].items():
                    ev = result["evaluation"][subject]
                    require(len(ev["nll"]) == 128 and ev["suffix_bytes"] == bank["common_bytes"]
                            and ev["tokens"] == [len(row)-1 for row in bank["rows"]], "Evaluation denominator")
            latest = record(f"{stage}/latest.json")
            require(latest["directory"] == complete["checkpoints"][stage] and latest["signature"] == signature,
                    "Final checkpoint pointer")
            require((latest["day"],latest["step"],latest["adam_steps"]) == (max(days)+1,0,final_steps),
                    "Final optimizer position")
            folder = job / stage / latest["directory"]
            cursor = json.loads((folder / "cursor.json").read_bytes())
            sizes = [(folder/f"rank-{rank}.pt").stat().st_size for rank in range(signature["world_size"])]
            require(sizes == cursor["shard_bytes"] and len(sizes) == 4
                    and min(sizes) >= signature["parameters"] * 12 // 4, "Checkpoint shard size")
            validation["checkpoints"][f"{scale}/{stage}"] = {"directory":latest["directory"], "bytes_by_rank":sizes}
        files[f"{scale}/events.jsonl"] = (job / "events.jsonl").read_bytes()
        for name in ("weight-hashes", "restart-verified", "pause-check"):
            record(name + ".json")
        if scale == "7b":
            record("dream-pause-check.json")
        entries = record("gpu-intervals.json")
        container = json.loads(subprocess.check_output(["docker","inspect",f"dream-seven-{scale}"]))[0]["State"]
        entries[container["StartedAt"]] = container["FinishedAt"]
        hours = sum((datetime.fromisoformat(end)-datetime.fromisoformat(start)).total_seconds()
                    for start,end in entries.items()) * 4 / 3600
        require(abs(hours-status["occupied_gpu_hours"]) < 0.0001, "GPU ledger disagrees with controller")
        validation["occupied_intervals"][scale] = entries
    require(sorted(s["scale"] for s in statuses) == ["22b","7b"], "Two independent model pairs")
    require(verified_rows[0] == verified_rows[1] and verified_traces[0] == verified_traces[1]
            and passage_bytes[0] == passage_bytes[1], "Models received different real data, batch order or scored bytes")
    validation["status"] = statuses
    validation["source_files_sha256"] = {name:sha256(value).hexdigest() for name,value in sorted(files.items())}
    files["verification.json"] = (json.dumps(validation, indent=2)+"\n").encode()
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as stream:
        with tarfile.open(fileobj=stream, mode="w|") as tar:
            for name, value in sorted(files.items()):
                info = tarfile.TarInfo(name)
                info.size = len(value)
                tar.addfile(info, BytesIO(value))


if __name__ == "__main__":
    collect()

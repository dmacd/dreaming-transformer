"""Score each of the 5,760 daily test windows on every method's exported endpoint."""

import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

ORIGINAL = ("finetune_free", "finetune_nodream", "day_whole_morning_evening_once",
            "day_whole_ema_rolling", "replay_stored")
GROUPS = {**dict.fromkeys(ORIGINAL, "dated"), "standard_replay": "standard-dated",
          "compute_replay": "matched-dated", "pooled_iid": "matched-dated"}


def score():
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_float32_matmul_precision("high")
    inputs, out, weights = map(Path, ("/dated", "/out", "/weights"))
    stream = json.loads((inputs / "stream.json").read_text())
    manifest_rows = inputs / "windows.jsonl.gz"
    if sha256(manifest_rows.read_bytes()).hexdigest() != stream["files"][manifest_rows.name]:
        raise ValueError("Changed daily holdout window manifest")
    with gzip.open(manifest_rows, "rt") as lines:
        meta = sorted((w for w in map(json.loads, lines) if w["key"].startswith("holdout/")),
                      key=lambda w: (w["date"], w["source"], w["row"]))
    if len(meta) != 5760 or len({w["id"] for w in meta}) != len(meta):
        raise ValueError("Expected 32 distinct held-out windows on each of 180 dates")
    tensors = load_file(str(inputs / "windows.safetensors"))
    model = AutoModelForCausalLM.from_pretrained(weights, dtype=torch.bfloat16, local_files_only=True).eval().cuda()
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    plain = tokenizer.encode("A short example.", add_special_tokens=False)
    wrapped = tokenizer.encode("A short example.", add_special_tokens=True)
    prefix = None
    if wrapped != plain:
        prefix = tokenizer.bos_token_id
        if prefix is None or wrapped != [prefix, *plain]:
            raise ValueError("Unexpected special tokens in the model's training windows")
    tmp = out / "items.tmp"
    with torch.inference_mode(), tmp.open("wb") as file, gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as dst:
        for start in range(0, len(meta), 16):
            rows = meta[start:start+16]
            batch = torch.stack([tensors[r["key"]][r["row"]] for r in rows]).long()
            for tokens, row in zip(batch, rows, strict=True):
                if sha256(tokens.int().numpy().astype("<i4", copy=False).tobytes()).hexdigest() != row["id"]:
                    raise ValueError("Held-out tokens differ from the frozen manifest")
            batch = batch.cuda()
            model_input = batch[:, :-1]
            if prefix is not None:
                model_input = torch.cat((batch.new_full((len(batch), 1), prefix), model_input), dim=1)
            logits = model(model_input, use_cache=False).logits[:, -(batch.shape[1]-1):].float()
            losses = torch.nn.functional.cross_entropy(logits.transpose(1, 2), batch[:, 1:], reduction="none").mean(1)
            for loss, row in zip(losses.tolist(), rows, strict=True):
                dst.write((json.dumps({"id": row["id"], "date": row["date"], "source": row["source"], "ce": loss},
                                      allow_nan=False) + "\n").encode())
    tmp.replace(out / "items.jsonl.gz")


def job(arm, seed, gpu):
    from dispatch import STUDY
    import fcntl
    import os
    import subprocess

    fit = STUDY / "runs" / GROUPS[arm] / f"seed-{seed}" / arm
    slot = json.loads((fit / "selection.json").read_text())["selected_index"] if arm == "pooled_iid" else 180
    path = fit / "snapshots" / json.loads((fit / "snapshots/index.json").read_text())[str(slot)]
    out = STUDY / "runs/matched-heldout" / f"seed-{seed}" / arm
    out.mkdir(exist_ok=True, parents=True)
    with (out / ".worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "complete.json").exists():
            return
        image = subprocess.check_output(["docker", "image", "inspect", "--format={{.Id}}",
                                         "dreaming-transformer:phase0-verified"], text=True).strip()
        clock = time.monotonic()
        cmd = ["docker", "run", "--rm", "--network=none", "--gpus", f"device={gpu}", "--cpus=3",
               "--cpu-shares=256", "--memory=20g", "--name", f"gpt345-endpoint-{arm}-{seed}",
               "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HF_HUB_OFFLINE=1", "-e", "OMP_NUM_THREADS=3",
               "-v", f"{Path(__file__).resolve()}:/score.py:ro", "-v", f"{path}:/weights:ro",
               "-v", f"{STUDY}/inputs/dated:/dated:ro", "-v", f"{out}:/out", image, "nice", "-n", "10",
               "python", "-u", "/score.py", "score"]
        with (out / "worker.log").open("a") as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        elapsed = time.monotonic() - clock
        with (out / "attempts.jsonl").open("a") as f:
            print(json.dumps({"elapsed": elapsed, "gpu": gpu, "exit_code": proc.returncode, "command": cmd}), file=f)
        proc.check_returncode()
        with gzip.open(out / "items.jsonl.gz", "rt") as f:
            if sum(1 for _ in f) != 5760:
                raise ValueError("Incomplete endpoint scores")
        with (path / "model.safetensors").open("rb") as f:
            h = sha256()
            for block in iter(lambda: f.read(8 << 20), b""):
                h.update(block)
        receipt = {"arm": arm, "seed": seed, "slot": slot, "snapshot": path.name, "weights_sha256": h.hexdigest(),
                   "windows": 5760, "tokens": 5760 * 256, "image": image}
        temp = out / "complete.tmp"
        temp.write_text(json.dumps(receipt, indent=2) + "\n")
        temp.replace(out / "complete.json")


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score()
    elif sys.argv[1] == "job":
        job(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif sys.argv[1] in ("existing", "matched"):
        from dispatch import run_fits
        arms = tuple(a for a, g in GROUPS.items() if (g == "matched-dated") == (sys.argv[1] == "matched"))
        run_fits("matched-heldout", [(a, s) for s in (0, 1) for a in arms],
                 lambda arm, seed, gpu: [str(Path(__file__).resolve()), "job", arm, str(seed), gpu])
    else:
        raise ValueError("Choose existing or matched endpoint measurements")

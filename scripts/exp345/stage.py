"""Stage frozen public inputs and the evaluation environment for GPT-2 experiments 3–5."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


ROOT = Path("/data/dreaming-gpt2-exp345")
GENERATOR = "Qwen/Qwen2.5-7B-Instruct"
GENERATOR_REV = "a09a35458c702b33eeacc393d103063234e8bc28"
URLS = {
    "news": ("eng_voanews.tgz", "https://github.com/bltlab/mot/releases/download/v1.11/eng_voanews.tgz"),
    "registry": ("db-dump.tar.gz", "https://static.crates.io/db-dump.tar.gz"),
}


def stage(name):
    """Download each source once, retaining its content hash or resolved model revision."""
    raw = ROOT / "inputs/raw"
    raw.mkdir(parents=True, exist_ok=True)
    receipt = raw / f"{name}.json"
    if receipt.exists():
        print(f"Already staged {name} under {raw}", flush=True)
        return
    start = time.monotonic()
    if name in URLS:
        filename, url = URLS[name]
        partial = raw / (filename + ".part")
        subprocess.run(
            [
                "curl",
                "-fL",
                "--retry",
                "4",
                "--retry-all-errors",
                "--connect-timeout",
                "20",
                "--speed-limit",
                "1024",
                "--speed-time",
                "120",
                "-C",
                "-",
                "-o",
                str(partial),
                url,
            ],
            check=True,
        )
        digest = hashlib.sha256()
        with partial.open("rb") as file:
            for chunk in iter(lambda: file.read(8 << 20), b""):
                digest.update(chunk)
        partial.replace(raw / filename)
        evidence = {
            "filename": filename,
            "url": url,
            "sha256": digest.hexdigest(),
            "bytes": (raw / filename).stat().st_size,
        }
    else:
        image = subprocess.check_output(
            ["docker", "image", "inspect", "--format={{.Id}}", "dreaming-transformer:phase0-verified"],
            text=True,
        ).strip()
        common = [
            "docker",
            "run",
            "--rm",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--cpu-shares=256",
            "--cpus=4",
            "-v",
            f"{ROOT}:/study",
            "-e",
            "HOME=/tmp",
            "-e",
            "HF_HOME=/study/inputs/hf",
            "-e",
            "HF_HUB_DISABLE_XET=1",
            image,
            "nice",
            "-n",
            "10",
        ]
        if name == "generator":
            code = (
                "from huggingface_hub import snapshot_download; "
                f"print(snapshot_download({GENERATOR!r}, revision={GENERATOR_REV!r}, "
                "allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja'], max_workers=4))"
            )
            subprocess.run([*common, "python", "-c", code], check=True)
            evidence = {"model": GENERATOR, "revision": GENERATOR_REV, "image": image}
        else:
            command = (
                "set -eu\npython -m venv --system-site-packages /study/evalenv\n"
                "python -m pip freeze | sed -n -E '/^(torch|torchvision|torchaudio|transformers|"
                "accelerate|datasets|numpy|pyarrow|huggingface-hub)==/Ip' > /study/eval-constraints.txt\n"
                "/study/evalenv/bin/python -m pip install --no-cache-dir -c /study/eval-constraints.txt "
                "'lm_eval==0.4.10' 'evaluate==0.4.6' 'absl-py' 'rouge-score'\n"
                "/study/evalenv/bin/python -m pip freeze > /study/eval-freeze.txt"
            )
            subprocess.run([*common, "bash", "-c", command], check=True)
            evidence = {"lm_eval": "0.4.10", "image": image}
    evidence["seconds"] = time.monotonic() - start
    tmp = receipt.with_suffix(".tmp")
    tmp.write_text(json.dumps(evidence, indent=2) + "\n")
    tmp.replace(receipt)
    print(f"Staged {name} in {evidence['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", choices=(*URLS, "generator", "evaluator"))
    stage(parser.parse_args().input)

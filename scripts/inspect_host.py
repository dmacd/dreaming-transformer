#!/usr/bin/env python3
"""Report machine capacity without installs, downloads, or training workloads.

Uses the current Python environment. Does not read credentials or dump environment
variables. PyTorch discovery runs in a subprocess with a timeout. Source discovery
checks only named companion files, with bounded traversal and no symlinks.
"""

from __future__ import annotations

import datetime as dt
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time


def command(args: list[str], timeout: int = 20) -> dict:
    try:
        result = subprocess.run(
            args, capture_output=True, text=True, timeout=timeout, check=False,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        return {
            "command": args,
            "returncode": result.returncode,
            "stdout": result.stdout[:24000].strip(),
            "stderr": result.stderr[:6000].strip(),
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"command": args, "error": str(exc)}


def versions() -> dict:
    packages = (
        "torch", "transformers", "datasets", "accelerate", "safetensors",
        "tokenizers", "huggingface-hub", "flash-attn", "deepspeed", "triton",
        "numpy",
    )
    result = {}
    for name in packages:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


TORCH_PROBE = r'''
import importlib.util
import json
if importlib.util.find_spec("torch") is None:
    print(json.dumps({"installed": False}))
else:
    import torch
    import torch.distributed as dist
    result = {
        "installed": True,
        "version": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
        "distributed_available": dist.is_available(),
        "nccl_available": dist.is_nccl_available(),
        "devices": [],
    }
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            result["devices"].append({
                "index": index, "name": props.name,
                "total_memory_bytes": props.total_memory,
                "compute_capability": [props.major, props.minor],
            })
        try:
            result["nccl_version"] = torch.cuda.nccl.version()
        except Exception as exc:
            result["nccl_version_error"] = str(exc)
    try:
        from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
        result["fsdp2_available"] = True
    except ImportError:
        result["fsdp2_available"] = False
    print(json.dumps(result))
'''


def companion_files() -> dict:
    wanted = {
        "gpt2cap31.py", "pct_sleep_colab31.ipynb",
        "Continual_Learning_via_Dreaming_Transformers.pdf",
        "Continual_Learning_via_Dreaming_Transformers(1).pdf",
    }
    roots = list(dict.fromkeys([
        Path.cwd(), Path.home(), Path("/workspace"), Path("/opt"),
        Path("/mnt"), Path("/data"), Path("/scratch"),
    ]))
    skipped = {
        "node_modules", "__pycache__", "venv", "env", "site-packages",
        "models", "datasets", "lost+found",
    }
    deadline = time.monotonic() + 5
    found, visited, truncated = [], 0, False
    for root in roots:
        if not root.is_dir() or root.is_symlink():
            continue
        for current, dirs, files in os.walk(root, followlinks=False):
            visited += 1
            if visited > 4000 or time.monotonic() > deadline:
                truncated = True
                break
            depth = len(Path(current).relative_to(root).parts)
            dirs[:] = sorted(
                name for name in dirs
                if not name.startswith(".") and name not in skipped
                and not (Path(current) / name).is_symlink() and depth < 4
            )
            found.extend(str(Path(current) / name) for name in sorted(wanted & set(files)))
        if truncated:
            break
    return {
        "roots": [str(path) for path in roots],
        "max_depth": 4, "directories_visited": visited,
        "truncated": truncated, "found": sorted(set(found)),
        "note": "Absence from this bounded search does not prove absence from the host.",
    }


def known_paths() -> dict:
    interpreters = [
        Path("/opt/venv/bin/python"), Path("/opt/pytorch/bin/python"),
        Path("/opt/conda/bin/python"), Path.home() / "venv/bin/python",
        Path.home() / ".venv/bin/python", Path.cwd() / ".venv/bin/python",
    ]
    cache = Path.home() / ".cache/huggingface/hub"
    try:
        cached_models = sorted(p.name for p in cache.glob("models--*"))
    except OSError:
        cached_models = []
    return {
        "other_python_candidates": sorted({str(p) for p in interpreters if p.is_file()}),
        "huggingface_cached_model_names": cached_models,
    }


def cgroup_limits() -> dict:
    paths = (
        "/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.high",
        "/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/cpuset.cpus.effective",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    )
    result = {}
    for name in paths:
        try:
            result[name] = Path(name).read_text().strip()
        except OSError:
            pass
    return result


def main() -> None:
    commands = {
        "os": ["cat", "/etc/os-release"],
        "cpu": ["lscpu"],
        "memory": ["free", "-b"],
        "filesystems": ["df", "-hT"],
        "block_devices": ["lsblk", "-d", "-o", "NAME,TYPE,SIZE,ROTA,MODEL"],
        "shared_memory": ["df", "-h", "/dev/shm"],
        "gpu": ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,driver_version,utilization.gpu,power.limit", "--format=csv"],
        "gpu_topology": ["nvidia-smi", "topo", "-m"],
        "gpu_peer_reads": ["nvidia-smi", "topo", "-p2p", "r"],
        "gpu_peer_writes": ["nvidia-smi", "topo", "-p2p", "w"],
        "gpu_pcie": ["nvidia-smi", "--query-gpu=index,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max", "--format=csv"],
        "gpu_processes": ["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv"],
        "cuda_compiler": ["nvcc", "--version"],
        "numa": ["numactl", "--hardware"],
    }
    result = {
        "schema_version": 1,
        "collected_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "scope": "inventory only; no packages installed, no model downloads or training",
        "host": platform.node(),
        "kernel": platform.platform(),
        "python": {"executable": sys.executable, "version": sys.version},
        "cgroup_limits_at_mount_root": cgroup_limits(),
        "logical_cpus_available": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
        "packages": versions(),
        "tools": {name: shutil.which(name) for name in (
            "python3", "torchrun", "nvidia-smi", "nvcc", "uv", "conda",
            "micromamba", "tmux", "rsync", "git", "docker",
        )},
        "checks": {name: command(args) for name, args in commands.items()},
        "torch_runtime": command([sys.executable, "-B", "-c", TORCH_PROBE], timeout=45),
        "known_paths": known_paths(),
        "companions": companion_files(),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

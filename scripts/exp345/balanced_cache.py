"""Check 7B incremental sampling on all four banks with the actual two-prefix rank batch."""

import json
from pathlib import Path
import sys


def check():
    import math
    import torch
    from safetensors.torch import load_file
    from dreaming_transformer.checkpoints import write_json
    from dreaming_transformer.dreams import cache_distance, fp16_writer_for
    from dreaming_transformer.models import ModelFamily, load_learner
    from dreaming_transformer.parallel import parallel_session

    torch.use_deterministic_algorithms(True, warn_only=True)
    root = Path("/period")
    manifest = json.loads((root / "stream.json").read_text())
    tensor = load_file(root / "windows.safetensors")
    month = manifest["dates"][0][:7]
    family = ModelFamily.create(manifest["model"], manifest["revision"])
    with parallel_session("cuda") as parallel:
        learner = load_learner(family, parallel, bfloat16=True, initialization_seed=0, checkpoint_activations=True)
        report = {"model": manifest["model"], "revision": manifest["revision"],
                  "windows_sha256": manifest["files"]["windows.safetensors"],
                  "prefixes_per_category": 16, "local_batch": 2, "by_source": {}}
        with fp16_writer_for(learner, compensated=True) as writer:
            for name in manifest["sources"]:
                data = tensor[f"month/{month}/{name}"][:16, :128]
                checks = [cache_distance(writer, parallel.local(piece).to(parallel.device))
                          for piece in data.split(2 * parallel.size)]
                result = {"max_tv": max(c["max_tv"] for c in checks),
                          "mean_tv": sum(c["mean_tv"] for c in checks) / len(checks)}
                if not all(math.isfinite(x) for c in checks for x in c.values()):
                    raise ValueError(f"Nonfinite cache check for {name}")
                report["by_source"][name] = result
                if parallel.primary:
                    print(name, result, flush=True)
        report["passed"] = all(r["max_tv"] < 0.01 for r in report["by_source"].values())
        if parallel.primary:
            write_json(Path("/out/cache.json"), report)
        if not report["passed"]:
            raise ValueError("Cached probabilities differ by 0.01 or more")


def launch(period):
    from olmo7_campaign import ROOT, INPUTS, run_container, reserve
    path = INPUTS / period
    if not (path / "stream.json").is_file():
        raise ValueError("Freeze the native token bank first")
    output = ROOT / f"control/precision-{period}"
    with reserve(2, 39000) as cards:
        run_container(f"precision-{period}", output,
                      ["torchrun", "--nnodes=1", "--nproc-per-node=2", "--rdzv-backend=static",
                       "--master-addr=127.0.0.1", "--master-port=29500",
                       "/work/scripts/exp345/balanced_cache.py", "check"],
                      [(path, "/period", True), (output, "/out", False)], cards=cards, cpus=8, memory="110g")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        launch(sys.argv[1])

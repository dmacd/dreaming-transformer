#!/usr/bin/env bash
set -Eeuo pipefail

if (( $# != 2 )); then
    printf 'Usage: bash prepare_7b_pilot.sh PROJECT_DIR IMAGE_ID\n' >&2
    exit 2
fi

project=$1
image=$2
model=allenai/OLMo-2-1124-7B
revision=7df9a82518afdecae4e8c026b27adccc8c1f0032
data=olmo2-7b-pdf
mkdir -p -- "$project"/{cache,data,pilot}
exec 9>"$project/pilot/.prepare-lock"
flock -n 9

status() {
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" > "$project/pilot/.prepare_status.tmp"
    mv -- "$project/pilot/.prepare_status.tmp" "$project/pilot/prepare_status"
}
trap 'status "STOPPED at line $LINENO"' ERR
exec >>"$project/pilot/prepare.log" 2>&1

runtime=(
    docker run --rm --user "$(id -u):$(id -g)"
    -e HF_HOME=/cache -e HF_HUB_DISABLE_XET=1 -e HF_HUB_DOWNLOAD_TIMEOUT=90
    -e OMP_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false
    -v "$project/cache:/cache" -v "$project/data:/data"
    -v "$project/configs/colab31_sources.toml:/config/sources.toml:ro"
)

status "STAGING_WEIGHTS $model@$revision"
"${runtime[@]}" -i "$image" python -u - "$model" "$revision" <<'PYTHON'
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

model, revision = sys.argv[1:]
metadata = HfApi().model_info(model, revision=revision)
if metadata.sha != revision:
    raise ValueError(f"Hub resolved the model to {metadata.sha}")
snapshot = Path(snapshot_download(
    model, revision=revision, max_workers=4,
    allow_patterns=[
        "config.json", "generation_config.json", "tokenizer*", "special_tokens_map.json",
        "model.safetensors*", "model-*.safetensors",
    ],
))
weights = sorted(snapshot.glob("model*.safetensors"))
if not weights or snapshot.name != revision:
    raise ValueError("Pinned snapshot is missing the model weights")
print(f"Staged {len(weights)} weight files, {sum(p.stat().st_size for p in weights):,} bytes at {revision}")
PYTHON

if [[ ! -d "$project/data/$data" ]]; then
    status "BUILDING_DATA $data"
    "${runtime[@]}" "$image" python -u -m dreaming_transformer build-data \
        --model "$model" --revision "$revision" --sources /config/sources.toml --output "/data/$data"
fi

status "AUDITING_DATA $data"
"${runtime[@]}" --network none -e HF_HUB_OFFLINE=1 -i "$image" python -u - "$model" "$revision" "$data" <<'PYTHON'
from pathlib import Path
import sys

import torch

from dreaming_transformer.data import DataBundle, Stream, core_stream, deduplicate
from dreaming_transformer.models import ModelFamily
from dreaming_transformer.schedule import Protocol

model, revision, name = sys.argv[1:]
family = ModelFamily.create(model, revision)
bundle = DataBundle.load(Path("/data") / name)
if (bundle.provenance["model"], bundle.provenance["revision"], bundle.provenance["colab"]) != (model, revision, False):
    raise ValueError("Window bundle does not use the pinned model and PDF profile")
Stream(Protocol(), bundle, core_stream())
held = torch.cat(tuple(bundle.evaluation.values()))
for domain, windows in bundle.train.items():
    retained = len(deduplicate(windows, held, stride=1))
    if len(windows) != retained:
        raise ValueError(f"{domain} shares a 32-token fragment with an evaluation set")
    print(f"{domain}: {retained} verified windows")
print(f"Model type {family.config.model_type}, output vocabulary {family.vocab}, BOS {family.bos}, "
      f"{len(family.special)} excluded first-token IDs")
PYTHON
status "READY $model@$revision"

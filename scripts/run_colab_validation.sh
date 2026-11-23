#!/usr/bin/env bash
# Run the six single-GPU comparisons from specification section 6.3.
set -euo pipefail

if (( $# < 2 || $# > 3 )); then
    printf 'Usage: bash run_colab_validation.sh PROJECT_DIR RUN_NAME [GPU_INDEX]\n' >&2
    exit 2
fi
project=$1
run_name=$2
gpu=${3:-0}
if [[ ! "$run_name" =~ ^[A-Za-z0-9_-]+$ || ! "$gpu" =~ ^[0-7]$ ]]; then
    printf 'Use a simple run name and GPU index 0–7.\n' >&2
    exit 2
fi
runs="$project/runs/$run_name"
work=${DREAMING_CODE_DIR:-$project/work}
mkdir -p -- "$runs"
exec 9>"$runs/.suite-lock"
flock -n 9

status() {
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" > "$runs/.status.tmp"
    mv -- "$runs/.status.tmp" "$runs/status"
}

SECONDS=0
limit=$((6 * 60 * 60))
current="initializing"
trap 'code=$?; if (( code != 0 )); then status "STOPPED ($code) $current"; fi' EXIT
image=$(docker image inspect --format '{{.Id}}' dreaming-transformer:phase0)

run_arm() {
    local model=$1 revision=$2 arm=$3 remaining directory
    current="$model/$arm"
    directory="$runs/$model/$arm"
    mkdir -p -- "$(dirname -- "$directory")"
    local resume=()
    if [[ -f "$directory/records.json" ]] && python3 -c \
        'import json, sys; r=json.load(open(sys.argv[1])); sys.exit(0 if len(r)==39 and r[-1]["night"]==38 else 1)' \
        "$directory/records.json"; then
        printf 'Completed %s already exists\n' "$current"
        return
    fi
    if [[ -f "$directory/checkpoints/latest.json" ]]; then
        resume=(--resume)
    elif [[ -d "$directory" ]]; then
        mv -- "$directory" "$directory.incomplete-$(date -u +%Y%m%dT%H%M%S%N)"
    fi
    remaining=$((limit - SECONDS))
    if (( remaining <= 0 )); then
        printf 'The Phase 0 compute guard was reached.\n' >&2
        return 124
    fi
    status "RUNNING $current"
    docker run --rm --network none --gpus all --shm-size=2g --user "$(id -u):$(id -g)" \
        -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e "CUDA_VISIBLE_DEVICES=$gpu" -e PYTHONPATH=/work/src \
        -e OMP_NUM_THREADS=4 -e HF_HOME=/cache -e HF_HUB_OFFLINE=1 -e "DREAMING_IMAGE_ID=$image" \
        -v "$work:/work:ro" -v "$project/cache:/cache:ro" \
        -v "$project/data:/data:ro" -v "$runs:/runs" "$image" \
        timeout --signal=TERM --kill-after=30s "${remaining}s" \
        python -u -m dreaming_transformer run --profile colab --model "openai-community/$model" \
            --revision "$revision" --arm "$arm" --seed 0 --data "/data/$model-colab-rebuilt" \
            --output "/runs/$model/$arm" --days 38 --checkpoint-every 6 "${resume[@]}" \
        2>&1 | tee -a "$runs/$model/$arm.log"
}

small=607a30d783dfa663caf39e06633721c8d4cfcd7e
medium=6dcaa7a952f72f9298047fd5137cd6e4f05f41da
run_arm gpt2 "$small" finetune_free
run_arm gpt2 "$small" finetune_nodream
run_arm gpt2 "$small" day_whole_morning_evening_dawn
run_arm gpt2 "$small" day_whole_ema_2day
run_arm gpt2-medium "$medium" finetune_free
run_arm gpt2-medium "$medium" day_whole_morning_evening_once
status "COMPLETED 6 arm runs"

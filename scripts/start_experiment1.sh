#!/usr/bin/env bash
set -euo pipefail
project=$(realpath "${1:?training project directory}")
release=$(realpath "${2:?code release directory}")
study="$project/experiment1"
image=sha256:1c00ab0a587ae528d0258a6664952876249f29dfe4c06d45810d21951ea90111
exec >> "$study/launcher.log" 2>&1
trap 'echo "Experiment 1 launch stopped on line $LINENO" >&2' ERR
runtime=(docker run --rm --network none --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1
         -e PYTHONPATH=/experiment/src:/experiment/tests -e OMP_NUM_THREADS=2 -v "$release:/experiment:ro")
if [[ ! -f "$release/preflight-passed" ]]; then
    "${runtime[@]}" "$image" nice -n 8 python -m unittest -v test_data test_dreams test_schedule test_training \
        > "$study/core-preflight.log" 2>&1
    PYTHONPATH="$release/scripts" python3 -B -c \
        'import sys; from pathlib import Path; from run_experiment1 import NIGHT, wait_for_capacity; wait_for_capacity(Path(sys.argv[1]), NIGHT)' "$project"
    "${runtime[@]}" --gpus device=0 "$image" nice -n 8 python -m unittest -v \
        test_training.TrainingTests.test_fp16_samples_are_scored_by_the_bf16_anchor > "$study/core-cuda-preflight.log" 2>&1
    touch "$release/preflight-passed"
fi
while [[ ! -f "$study/data/manifest.json" ]]; do
    if ! tmux has-session -t '=exp1-prepare' 2>/dev/null; then
        echo "The full-stream data bundle is unavailable. See prepare.log."
        exit 1
    fi
    sleep 10
done
exec python3 -u "$release/scripts/run_experiment1.py" "$project" "$release"

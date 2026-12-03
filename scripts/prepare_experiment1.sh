#!/usr/bin/env bash
set -euo pipefail
project=$(realpath "${1:?training project directory}")
release=$(realpath "${2:?source release directory}")
study="$project/experiment1"
image=sha256:1c00ab0a587ae528d0258a6664952876249f29dfe4c06d45810d21951ea90111
exec >> "$study/prepare.log" 2>&1
while [[ ! -s "$study/raw/dutch.json.gz" ]]; do
    if ! tmux has-session -t '=exp1-source' 2>/dev/null; then
        echo "Dutch collection ended without an archive. See fetch.log."
        exit 1
    fi
    sleep 10
done
if [[ ! -e "$study/data/manifest.json" ]]; then
    docker run --rm --network none --user "$(id -u):$(id -g)" \
        -e HF_HOME=/cache -e HF_HUB_OFFLINE=1 -e PYTHONPATH=/experiment/src -e PYTHONDONTWRITEBYTECODE=1 \
        -e OMP_NUM_THREADS=4 -v "$project/cache:/cache:ro" -v "$project/data:/data:ro" \
        -v "$project/candidate-novelty/raw/dutch.json.gz:/original/dutch.json.gz:ro" \
        -v "$release:/prep:ro" -v "$study:/study" \
        "$image" nice -n 8 python /prep/build_experiment1_data.py /data/olmo2-7b-pdf /data/novelty-candidates-1/dutch \
        /original/dutch.json.gz /study/raw/dutch.json.gz /study/data
fi

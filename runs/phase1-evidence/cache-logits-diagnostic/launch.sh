#!/usr/bin/env bash
set -Eeuo pipefail
root="$HOME/dreaming-transformer-phase1"
out="$root/pilot/cache-logits-diagnostic"
exec >>"$out/diagnostics.log" 2>&1
status() {
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" > "$out/.status.tmp"
    mv -- "$out/.status.tmp" "$out/status"
}
trap 'status "STOPPED at line $LINENO"' ERR
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; then
    status GPU_BUSY
    exit 2
fi
image=$(docker image inspect dreaming-transformer:phase0-verified --format '{{.Id}}')
status RUNNING
docker run --rm --network none --gpus all --shm-size=16g --user "$(id -u):$(id -g)" \
    -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e NCCL_P2P_DISABLE=1 -e NCCL_SOCKET_IFNAME=lo \
    -e OMP_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false \
    -e HF_HOME=/cache -e HF_HUB_OFFLINE=1 -v "$root/cache:/cache:ro" -v "$root/data:/data:ro" \
    -v "$root/scripts/check_7b_cache.py:/check.py:ro" -v "$out:/diagnostics" "$image" \
    timeout --signal=TERM --kill-after=30s 360s \
    torchrun --nnodes=1 --nproc-per-node=8 --rdzv-backend=static --master-addr=127.0.0.1 --master-port=29500 \
    /check.py --data /data/olmo2-7b-pdf --output /diagnostics/results.json --fp32-logits
status COMPLETED

#!/usr/bin/env bash
set -Eeuo pipefail
project="$HOME/dreaming-transformer-phase0"
suite="$project/runs/colab-phase0"
output="$project/runs/phase0-eight-rank-smoke"
exec >>"$output/smoke.log" 2>&1

status() {
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" > "$output/.status.tmp"
    mv -- "$output/.status.tmp" "$output/status"
}
trap 'status "FAILED at line $LINENO"' ERR
status WAITING
deadline=$((SECONDS + 7200))
while (( SECONDS < deadline )); do
    state=$(cat "$suite/status")
    case "$state" in
        *" COMPLETED"*) break ;;
        *" STOPPED"*) status SKIPPED_COLAB_STOPPED; exit 0 ;;
    esac
    sleep 15
done
if (( SECONDS >= deadline )); then
    status TIMED_OUT
    exit 1
fi
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; then
    status SKIPPED_GPU_BUSY
    exit 0
fi

image=$(docker image inspect --format '{{.Id}}' dreaming-transformer:phase0-verified)
printf '%s\n' "$image" > "$output/image_id"
run() {
    docker run --rm --network none --gpus all --shm-size=8g --user "$(id -u):$(id -g)" \
        -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e NCCL_P2P_DISABLE=1 -e NCCL_SOCKET_IFNAME=lo -e OMP_NUM_THREADS=2 \
        -v "$output:/evidence" "$image" \
        timeout --signal=TERM --kill-after=30s 320s "$@"
}
status RUNNING_UNINTERRUPTED
run torchrun --nnodes=1 --nproc-per-node=8 --rdzv-backend=static --master-addr=127.0.0.1 --master-port=29500 /evidence/smoke.py /evidence/uninterrupted 2
status RUNNING_FIRST_NIGHT
run torchrun --nnodes=1 --nproc-per-node=8 --rdzv-backend=static --master-addr=127.0.0.1 --master-port=29500 /evidence/smoke.py /evidence/resumed 1
status RUNNING_RESUME
run torchrun --nnodes=1 --nproc-per-node=8 --rdzv-backend=static --master-addr=127.0.0.1 --master-port=29500 /evidence/smoke.py /evidence/resumed 2 --resume
status VERIFYING
run python /evidence/smoke.py /evidence audit
status COMPLETED

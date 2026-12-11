#!/usr/bin/env bash
# Run inside the pinned cluster image with the source, HF cache, data and output mounted.
set -euo pipefail
export PYTHONPATH=/release/src
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/study/cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export NCCL_P2P_DISABLE=1 NCCL_CUMEM_HOST_ENABLE=0 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2
run=/study/runs/seed-0/lora32_free
exec nice -n 12 torchrun --nnodes=1 --nproc-per-node=4 --rdzv-backend=static \
  --master-addr=127.0.0.1 --master-port=29500 --module dreaming_transformer run \
  --model allenai/OLMo-2-0325-32B --revision cc9d3cf9c7230b86ee6b84607b37db1c01e3f1ed \
  --arm lora32_free --seed 0 --profile pdf --precision bf16 --device cuda \
  --days 38 --lr 0.0001 --data /study/data --output "$run" --generation-batch 128 \
  --fp16-dream-generation --checkpoint-activations --live-fixed-targets --checkpoint-every 1 \
  --record-batches "$@"

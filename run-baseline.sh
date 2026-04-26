#!/usr/bin/env bash
# Baseline run WITHOUT speculative decoding to test raw model speed.
set -euo pipefail

IMAGE="${IMAGE:-vllm-fast:local}"
MODEL="${MODEL:-Lorbus/Qwen3.6-27B-int4-AutoRound}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.97}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-75000}"

docker rm -f vllm-fast-baseline 2>/dev/null || true

exec docker run \
    --name vllm-fast-baseline \
    --gpus all \
    -p 8001:8000 \
    -v vllm-hf-cache:/root/.cache/huggingface \
    -v vllm-torch-cache:/root/.cache/vllm \
    -v torch-ext-cache:/root/.cache/torch_extensions \
    -e VLLM_USE_FLASHINFER_SAMPLER=1 \
    -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
    -e VLLM_MARLIN_USE_ATOMIC_ADD=1 \
    -e VLLM_FLOAT32_MATMUL_PRECISION=high \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:512 \
    -e NCCL_CUMEM_ENABLE=0 \
    -e NCCL_P2P_DISABLE=1 \
    -e OMP_NUM_THREADS=1 \
    -e CUDA_DEVICE_MAX_CONNECTIONS=8 \
    "$IMAGE" \
    --model "$MODEL" \
    --quantization auto_round \
    --dtype float16 \
    --attention-backend flashinfer \
    --kv-cache-dtype fp8_e5m2 \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --max-num-seqs 1 \
    --max-num-batched-tokens 2048 \
    --language-model-only \
    --enable-prefix-caching \
    --enable-chunked-prefill

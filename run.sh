#!/usr/bin/env bash
# Convenience wrapper to launch the container directly with `docker run`.
# Equivalent to `docker compose up -d` but one-shot.

set -euo pipefail

IMAGE="${IMAGE:-vllm-fast:local}"
MODEL="${MODEL:-Lorbus/Qwen3.6-27B-int4-AutoRound}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.97}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-95000}"
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-2}"

# Build if the image doesn't exist yet
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "Image $IMAGE not found — building ..."
    docker build -t "$IMAGE" .
fi

echo "Starting vLLM with:"
echo "  Image:        $IMAGE"
echo "  Model:        $MODEL"
echo "  GPU util:     $GPU_MEM_UTIL"
echo "  Max length:   $MAX_MODEL_LEN"
echo "  MTP tokens:   $NUM_SPEC_TOKENS"
echo "  API port:     8000"

# Run (foreground so you see errors; container stays for `docker logs vllm-fast`)
exec docker run \
    --name vllm-fast \
    --gpus all \
    -p 8000:8000 \
    -v vllm-hf-cache:/root/.cache/huggingface \
    -v vllm-torch-cache:/root/.cache/vllm \
    -v torch-ext-cache:/root/.cache/torch_extensions \
    -e VLLM_USE_FLASHINFER_SAMPLER=1 \
    -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1 \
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
    --enable-chunked-prefill \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --reasoning-parser qwen3 \
    --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$NUM_SPEC_TOKENS}"

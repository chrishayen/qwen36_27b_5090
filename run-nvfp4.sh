#!/usr/bin/env bash
# NVFP4 variant for Blackwell (RTX 5090).
# Clues from LocalLLaMA: 80 t/s at 218k context on single 5090.
#
# Key changes from INT4 baseline:
#   - Native FP4 tensor cores (no Marlin)
#   - MTP speculative decoding (1 token — >1 is unstable on nightly)
#   - --block-size 128 aligns with FP8 KV cache quantization
#   - -O3 for torch.compile max optimization
#   - qwen3_xml parser avoids infinite "!!!!" on long contexts
#   - kv-cache-dtype auto (fp8_e5m2 is rejected for FP8 checkpoints)
#   - tokenizer_class patched from TokenizersBackend -> PreTrainedTokenizerFast

set -euo pipefail

IMAGE="${IMAGE:-vllm-nvfp4:local}"
MODEL="${MODEL:-sakamakismile/Qwen3.6-27B-NVFP4}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.97}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-141568}"
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-1}"

# Build if the image doesn't exist yet
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "Image $IMAGE not found — building ..."
    docker build -f Dockerfile.nvfp4 -t "$IMAGE" .
fi

# Patch tokenizer config so AutoTokenizer can load it
# (Qwen3.6 uses a custom "TokenizersBackend" class that doesn't exist in transformers 4.x)
docker run --rm --entrypoint python3 \
    -v vllm-hf-cache:/root/.cache/huggingface \
    "$IMAGE" -c "
import json, glob, os
paths = glob.glob('/root/.cache/huggingface/hub/models--sakamakismile--Qwen3.6-27B-NVFP4/snapshots/*/tokenizer_config.json')
for p in paths:
    with open(p) as f:
        cfg = json.load(f)
    if cfg.get('tokenizer_class') == 'TokenizersBackend':
        cfg['tokenizer_class'] = 'PreTrainedTokenizerFast'
        with open(p, 'w') as f:
            json.dump(cfg, f, indent=2)
        print('Patched tokenizer config')
    else:
        print('Tokenizer config OK')
" || true

echo "Starting vLLM (NVFP4) with:"
echo "  Image:        $IMAGE"
echo "  Model:        $MODEL"
echo "  GPU util:     $GPU_MEM_UTIL"
echo "  Max length:   $MAX_MODEL_LEN"
echo "  MTP tokens:   $NUM_SPEC_TOKENS"
echo "  API port:     8000"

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
    -e VLLM_FLOAT32_MATMUL_PRECISION=high \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:512 \
    -e NCCL_CUMEM_ENABLE=0 \
    -e NCCL_P2P_DISABLE=1 \
    -e OMP_NUM_THREADS=1 \
    -e CUDA_DEVICE_MAX_CONNECTIONS=8 \
    "$IMAGE" \
    --model "$MODEL" \
    --trust-remote-code \
    --dtype float16 \
    --attention-backend flashinfer \
    --kv-cache-dtype auto \
    --block-size 128 \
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
    -O3

#!/usr/bin/env bash
# Local (non-Docker) NVFP4 runner using uv.
# Requires: uv sync  (or  uv pip install -e .)
#
# This avoids Docker overhead and uses the host CUDA/PyTorch directly.
# Useful if the Docker image has Blackwell compatibility issues.

set -euo pipefail

MODEL="${MODEL:-sakamakismile/Qwen3.6-27B-NVFP4}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.97}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-141568}"
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-1}"

# Patch tokenizer config so AutoTokenizer can load it
# (Qwen3.6 uses a custom "TokenizersBackend" class that doesn't exist in transformers 4.x)
python3 -c "
import json, glob, os
from huggingface_hub import hf_hub_download
cache_dir = os.path.expanduser('~/.cache/huggingface/hub')
paths = glob.glob(f'{cache_dir}/models--sakamakismile--Qwen3.6-27B-NVFP4/snapshots/*/tokenizer_config.json')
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

export VLLM_USE_FLASHINFER_SAMPLER=1
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_FLOAT32_MATMUL_PRECISION=high
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:512
export NCCL_CUMEM_ENABLE=0
export NCCL_P2P_DISABLE=1
export OMP_NUM_THREADS=1
export CUDA_DEVICE_MAX_CONNECTIONS=8

echo "Starting local vLLM (NVFP4) with uv ..."
echo "  Model:        $MODEL"
echo "  GPU util:     $GPU_MEM_UTIL"
echo "  Max length:   $MAX_MODEL_LEN"
echo "  MTP tokens:   $NUM_SPEC_TOKENS"

exec uv run python -m vllm.entrypoints.openai.api_server \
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
    -O3 \
    --host 0.0.0.0 \
    --port 8000

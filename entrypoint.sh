#!/usr/bin/env bash
set -e

# Verify GPU is visible ------------------------------------------------------------
echo "=== GPU Info ==="
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv || true
python3 -c "
import torch
if torch.cuda.is_available():
    print('CUDA device:', torch.cuda.get_device_name(0))
    print('Capability: ', torch.cuda.get_device_capability(0))
    print('CUDA version:', torch.version.cuda)
else:
    print('WARNING: CUDA not available — model will run on CPU')
" || true
echo "================"

# Apply runtime patches ---------------------------------------------------------
# These edit files inside the container's site-packages.  They are idempotent.

python3 /usr/local/bin/patch_tolist_cudagraph.py || true

# Optional: PR 40798 workspace backport (documented research artifact).
# Uncomment if you are experimenting with TurboQuant + cudagraph.
# python3 /usr/local/bin/patch_pr40798_workspace.py || true

# Forward to the upstream vLLM server -------------------------------------------
exec python3 -m vllm.entrypoints.openai.api_server "$@"

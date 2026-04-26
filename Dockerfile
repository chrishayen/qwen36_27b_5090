# vLLM serving image for Qwen3.6-27B on 24GB Blackwell mobile (RTX 5090M)
# Based on: https://www.reddit.com/r/LocalLLM/comments/1svg3s0/
#
# Applies two fixes before starting the server:
#   1. PR #36325 — caps TMA support at sm_<12 to avoid Triton autotuner OOM on Blackwell consumer
#   2. patch_tolist_cudagraph.py — fixes .tolist() CPU sync that breaks CUDA graph capture
#
# Build:  docker build -t vllm-fast:local .
# Run:    docker compose up -d
#
FROM vllm/vllm-openai:v0.19.1-cu130

# Install any extra deps if needed (flashinfer is bundled in the cu130 image)
RUN pip install --no-cache-dir auto-round

# Copy patches
COPY patches/vllm-36325.diff /tmp/vllm-36325.diff
COPY patches/patch_tolist_cudagraph.py /usr/local/bin/patch_tolist_cudagraph.py
COPY patches/patch_pr40798_workspace.py /usr/local/bin/patch_pr40798_workspace.py
COPY entrypoint.sh /usr/local/bin/entrypoint.sh

# Apply the Blackwell TMA fix at build time (pure Python, no rebuild needed)
RUN cd /usr/local/lib/python3.12/dist-packages/vllm && \
    patch -p2 < /tmp/vllm-36325.diff || true && \
    rm /tmp/vllm-36325.diff

RUN chmod +x /usr/local/bin/entrypoint.sh \
             /usr/local/bin/patch_tolist_cudagraph.py \
             /usr/local/bin/patch_pr40798_workspace.py

# Patches that target runtime Python files are applied inside the entrypoint
# so they survive image restarts and bind-mounts of vllm packages.
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD []

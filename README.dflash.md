# DFlash Variant — vLLM Nightly (AMD64)

This is a **parallel, experimental configuration** that uses the official
`vllm/vllm-openai:nightly-x86_64` image instead of the stable v0.19.1 image.

It exists alongside the original setup — nothing in the root directory is
modified. If this doesn't work, the original `./run.sh` is untouched.

## Why nightly?

The stable v0.19.1 image has **broken GDN (DeltaNet) Triton kernels on
Blackwell (sm_120)**, which forces the model to run at ~23 t/s instead of the
expected 80+. The nightly builds include ongoing Blackwell fixes and **DFlash**
(block-diffusion speculative decoding) support.

## Quick start

```bash
./run-dflash.sh
```

Or with Compose:

```bash
docker compose -f docker-compose.dflash.yml up -d
```

## What changes vs the original recipe?

| | Original (`run.sh`) | DFlash (`run-dflash.sh`) |
|---|---|---|
| **Image** | `vllm/vllm-openai:v0.19.1-cu130` | `vllm/vllm-openai:nightly-x86_64` |
| **Speculative decode** | MTP n=3 (autoregressive) | DFlash block-diffusion |
| **Blackwell fixes** | PR #36325 only | Whatever landed in nightly since v0.19.1 |
| **Port** | 8000 | 8001 |
| **Model** | `Lorbus/Qwen3.6-27B-int4-AutoRound` | Same (shared cache) |
| **Drafter** | Model's own MTP head | `z-lab/Qwen3.6-27B-DFlash` |

## Troubleshooting

### DFlash drafter fails to load with AutoRound

The DFlash draft model was trained on full-precision targets. If it crashes
with the AutoRound-quantized target, remove the speculative-config flags and
run nightly as plain vLLM (still benefiting from any Blackwell kernel fixes):

```bash
# Edit run-dflash.sh: comment out the --speculative-config and
# --speculative-disable-by-batch-size lines, then re-run
```

### Nightly image is unstable

Nightly builds can break. If the container won't start, switch back to the
original:

```bash
docker rm -f vllm-dflash
./run.sh   # original on port 8000
```

### Port 8001 already in use

Change the port mapping in `run-dflash.sh` or `docker-compose.dflash.yml`:

```bash
-p 8002:8000
```

## References

- [z-lab/Qwen3.6-27B-DFlash](https://huggingface.co/z-lab/Qwen3.6-27B-DFlash)
- [DFlash paper](https://arxiv.org/abs/2602.06036)
- [vLLM nightly Docker images](https://hub.docker.com/r/vllm/vllm-openai/tags)

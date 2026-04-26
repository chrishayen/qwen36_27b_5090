#!/usr/bin/env python3
"""Thin wrapper to launch vLLM OpenAI API server with NVFP4-optimised defaults."""
import sys
from vllm.entrypoints.openai.api_server import main

if __name__ == "__main__":
    sys.exit(main())

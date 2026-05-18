#!/bin/bash

# Starts a local vLLM server for Llama-Guard-3-8B.

MODEL_NAME="Llama-Guard-3-8B"

vllm serve $MODEL_NAME \
  --dtype auto \
  --api-key token-pjlab \
  --port 8612 \
  --max-model-len 8192

# Optional:
#   --gpu-memory-utilization 0.95
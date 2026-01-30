#!/bin/bash
set -e

# Check if venv is activated
if [[ -z "${VIRTUAL_ENV}" ]]; then
    echo "Virtual environment not activated. Please run: source venv/bin/activate"
    exit 1
fi

echo "Starting vLLM server with LoRA support..."
echo ""
echo "Model: Qwen/Qwen2.5-VL-7B-Instruct"
echo "Tensor Parallelism: 4"
echo "LoRA Adapters:"
echo "  1. chart-qa (prakashchhipa/Qwen2.5-VL-7B-ChartQA-LoRA)"
echo "  2. reasoning (embodied-models/Qwen2.5-VL-7B-Instruct-reasoning-lora-text)"
echo ""
echo "Note: Removed sanskrit-ocr adapter due to loading issues"
echo ""
echo "Server will be available at: http://localhost:8000"
echo "API endpoint: http://localhost:8000/v1/chat/completions"
echo ""

# Launch vLLM with LoRA support
vllm serve Qwen/Qwen2.5-VL-7B-Instruct \
  --tensor-parallel-size 4 \
  --mm-encoder-tp-mode data \
  --enable-lora \
  --max-loras 2 \
  --max-lora-rank 64 \
  --lora-modules chart-qa=prakashchhipa/Qwen2.5-VL-7B-ChartQA-LoRA \
               reasoning=embodied-models/Qwen2.5-VL-7B-Instruct-reasoning-lora-text \
  --limit-mm-per-prompt '{"image": 10, "video": 0}' \
  --port 8000

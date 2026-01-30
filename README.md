# vLLM Dynamic LoRA Adapter Proof of Concept

This project demonstrates vLLM's support for dynamic LoRA (Low-Rank Adaptation) adapters with the Qwen2.5-VL-7B-Instruct vision-language model.

## Overview

The proof of concept tests dynamic switching between multiple LoRA adapters without restarting the server, using tensor parallelism across 8 GPUs.

### Model and Adapters

**Base Model:** Qwen/Qwen2.5-VL-7B-Instruct (7B parameter vision-language model)

**LoRA Adapters:**
1. **chart-qa** - `prakashchhipa/Qwen2.5-VL-7B-ChartQA-LoRA` - Fine-tuned for chart understanding and question answering
2. **reasoning** - `embodied-models/Qwen2.5-VL-7B-Instruct-reasoning-lora-text` - Enhanced reasoning capabilities

**Note:** The Sanskrit OCR adapter (`diabolic6045/Sanskrit-Qwen2.5-VL-7B-Instruct-OCR`) was removed due to vLLM loading issues ("No adapter found" error). This appears to be a compatibility issue with how the adapter files are structured.

## Prerequisites

### Hardware Requirements
- **Recommended:** 8 GPUs (A100, H100, or H200) with 80GB VRAM each
- **Minimum:** Configurable for fewer GPUs by adjusting `--tensor-parallel-size`

### Software Requirements
- Python 3.8+
- CUDA-compatible GPUs
- 100GB+ disk space for model downloads

## Installation

### 1. Run Setup Script

The setup script creates a virtual environment and installs all dependencies:

```bash
chmod +x setup.sh
./setup.sh
```

This will install:
- vLLM >= 0.11.0
- qwen-vl-utils 0.0.14
- OpenAI Python client
- Additional dependencies (pillow, requests)

### 2. Activate Virtual Environment

```bash
source venv/bin/activate
```

## Usage

### Starting the vLLM Server

Make the launch script executable and run it:

```bash
chmod +x launch_vllm.sh
./launch_vllm.sh
```

The server will:
- Download the base model and LoRA adapters (first run only)
- Start on `http://localhost:8000`
- Load 2 LoRA adapters
- Use tensor parallelism across 4 GPUs (adjustable in script)

**Note:** The first startup will take significant time to download ~15GB of model weights.

### Running the Basic Test Script

In a new terminal (with venv activated):

```bash
chmod +x test_lora_switching.py
python test_lora_switching.py
```

The test script will:
1. Test the base model (no LoRA)
2. Test each of the 2 LoRA adapters
3. Display responses and timing information
4. Show a summary of results

### Running the Load Comparison Test

Compares performance of interleaved vs sequential LoRA requests under load:

```bash
# Run both modes with defaults (1000 requests, 1s delay)
./test_lora_load_comparison.py

# Customize parameters
./test_lora_load_comparison.py --requests 1000 --delay 1.0 --max-concurrent 500

# Run only one mode
./test_lora_load_comparison.py --mode interleaved
./test_lora_load_comparison.py --mode sequential
```

**Test modes:**
- **Interleaved**: Alternates requests between LoRAs (A, B, A, B, ...) - tests frequent LoRA switching
- **Sequential**: All requests to first LoRA, then all to second (AAA...BBB...) - tests batched workloads

**Options:**
| Flag | Default | Description |
|------|---------|-------------|
| `-n, --requests` | 1000 | Total number of requests (split evenly between LoRAs) |
| `-d, --delay` | 1.0 | Seconds between dispatching requests |
| `-c, --max-concurrent` | 500 | Maximum concurrent in-flight requests |
| `-m, --mode` | both | Test mode: `both`, `interleaved`, or `sequential` |
| `--base-url` | http://localhost:8000/v1 | API endpoint |

**Output includes:**
- Per-mode statistics (success rate, latency min/avg/max, throughput)
- Per-LoRA average latency breakdown
- Side-by-side comparison table with winner determination

### Example Output

```
================================================================================
Testing: Chart Understanding LoRA
Model: chart-qa
Prompt: Analyze this image and describe what you see in detail.
================================================================================

Response:
[Model's response to the image using the chart-qa LoRA adapter]

Time taken: 2.45 seconds
Tokens - Prompt: 156, Completion: 89, Total: 245
```

## Configuration

### Adjusting for Fewer GPUs

Edit `launch_vllm.sh` and change `--tensor-parallel-size`:

```bash
# For 4 GPUs
--tensor-parallel-size 4

# For 1 GPU
--tensor-parallel-size 1
```

### Using Different Images

Edit `test_lora_switching.py` and change the `TEST_IMAGE_URL` variable:

```python
TEST_IMAGE_URL = "https://example.com/your-image.jpg"
```

Or use a local file path:

```python
TEST_IMAGE_URL = "file:///path/to/local/image.jpg"
```

### Testing with a Single LoRA

To test with just one LoRA adapter, edit `launch_vllm.sh` and adjust `--max-loras`:

```bash
--max-loras 1 \
--lora-modules chart-qa=prakashchhipa/Qwen2.5-VL-7B-ChartQA-LoRA
```

## API Usage

### Making Requests

The vLLM server provides an OpenAI-compatible API.

**Using Base Model (no LoRA):**
```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

response = client.chat.completions.create(
    model="Qwen/Qwen2.5-VL-7B-Instruct",
    messages=[{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}},
            {"type": "text", "text": "Describe this image"}
        ]
    }]
)
```

**Using a LoRA Adapter:**
```python
response = client.chat.completions.create(
    model="chart-qa",  # Specify LoRA adapter name
    messages=[{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/chart.jpg"}},
            {"type": "text", "text": "What does this chart show?"}
        ]
    }]
)
```

### Available Models

Once the server is running, you can list available models:

```bash
curl http://localhost:8000/v1/models
```

This will show:
- `Qwen/Qwen2.5-VL-7B-Instruct` (base model)
- `chart-qa` (LoRA adapter)
- `reasoning` (LoRA adapter)

## Known Limitations

1. **LoRA on Language Backbone Only**
   - vLLM currently only supports LoRA on the language model layers, not the vision encoder
   - LoRA adapters affect text generation but not visual understanding
   - This is a vLLM limitation, not specific to this setup

2. **Memory Requirements**
   - The full setup requires significant VRAM (~60-80GB across all GPUs)
   - Reduce context length with `--max-model-len` if memory constrained

3. **First Startup Time**
   - Initial model download can take 30+ minutes depending on network speed
   - Models are cached in `~/.cache/huggingface/` for subsequent runs

## Troubleshooting

### Server Won't Start
- Check GPU availability: `nvidia-smi`
- Ensure CUDA is properly installed
- Verify sufficient disk space for model downloads

### Out of Memory Errors
- Reduce `--tensor-parallel-size`
- Add `--max-model-len 8192` to limit context length
- Try using fewer LoRA adapters

### LoRA Not Working
- Verify LoRA adapter downloaded correctly
- Check server logs for warnings about incompatible parameters
- Ensure using correct model name in API requests

### Connection Refused
- Verify server is running: `curl http://localhost:8000/health`
- Check firewall settings
- Ensure port 8000 is not in use by another process

## Project Structure

```
lora_test/
├── setup.sh                    # Environment setup script
├── launch_vllm.sh              # vLLM server launch script
├── test_lora_switching.py      # Basic test for LoRA switching
├── test_lora_load_comparison.py # Load test comparing interleaved vs sequential
├── README.md                   # This file
└── venv/                       # Virtual environment (created by setup.sh)
```

## References

- [vLLM Documentation](https://docs.vllm.ai/)
- [vLLM LoRA Adapters Guide](https://docs.vllm.ai/en/stable/features/lora/)
- [Qwen2.5-VL Model](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)
- [HuggingFace LoRA Adapters](https://huggingface.co/models?other=base_model:finetune:Qwen/Qwen2.5-VL-7B-Instruct)

## License

This proof of concept uses models and code with various licenses:
- vLLM: Apache 2.0
- Qwen models: Check individual model cards on HuggingFace
- LoRA adapters: Check individual adapter licenses on HuggingFace

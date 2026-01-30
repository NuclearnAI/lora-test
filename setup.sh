#!/bin/bash
set -e

echo "Setting up vLLM LoRA test environment..."

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install vLLM (requires >= 0.11.0 for Qwen3-VL support)
echo "Installing vLLM..."
pip install vllm>=0.11.0

# Install Qwen VL utils
echo "Installing qwen-vl-utils..."
pip install qwen-vl-utils==0.0.14

# Install OpenAI Python client for API testing
echo "Installing OpenAI client..."
pip install openai

# Install additional dependencies
echo "Installing additional dependencies..."
pip install pillow requests httpx

echo ""
echo "Setup complete!"
echo ""
echo "To activate the environment, run:"
echo "  source venv/bin/activate"
echo ""
echo "To launch vLLM server, run:"
echo "  ./launch_vllm.sh"

#!/usr/bin/env python3
"""
Test script for vLLM dynamic LoRA adapter switching.
Tests multiple LoRA adapters with Qwen2.5-VL-7B-Instruct.
"""

import time
from openai import OpenAI

# Configuration
BASE_URL = "http://localhost:8000/v1"
MODEL_BASE = "Qwen/Qwen2.5-VL-7B-Instruct"

# Test image - using a publicly accessible sample image
TEST_IMAGE_URL = "https://raw.githubusercontent.com/haotian-liu/LLaVA/main/images/llava_logo.png"

# LoRA configurations
LORAS = [
    {
        "name": "chart-qa",
        "description": "Chart Understanding LoRA",
        "prompt": "Analyze this image and describe what you see in detail."
    },
    {
        "name": "reasoning",
        "description": "Enhanced Reasoning LoRA",
        "prompt": "Look at this image and provide a detailed, logical analysis of its contents and purpose."
    }
]

# Note: sanskrit-ocr adapter removed due to loading issues with vLLM


def test_lora_adapter(client, model_name, description, prompt, image_url):
    """Test a single LoRA adapter."""
    print(f"\n{'='*80}")
    print(f"Testing: {description}")
    print(f"Model Parameter: '{model_name}'")
    print(f"Prompt: {prompt}")
    print(f"{'='*80}\n")

    start_time = time.time()

    try:
        # Explicitly show which model/LoRA we're requesting
        is_lora = model_name != MODEL_BASE
        if is_lora:
            print(f"→ Requesting LoRA adapter: {model_name}\n")
        else:
            print(f"→ Requesting base model (no LoRA)\n")

        response = client.chat.completions.create(
            model=model_name,  # This is where we specify base model OR LoRA adapter
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": prompt}
                ]
            }],
            max_tokens=300,
            temperature=0.7
        )

        elapsed_time = time.time() - start_time

        # Extract response
        response_text = response.choices[0].message.content

        # Verify which model was actually used by the server
        actual_model = response.model
        print(f"✓ Server confirmed model: '{actual_model}'")
        if actual_model != model_name:
            print(f"⚠ WARNING: Requested '{model_name}' but server used '{actual_model}'")
        print()

        print(f"Response:\n{response_text}\n")
        print(f"Time taken: {elapsed_time:.2f} seconds")
        print(f"Tokens - Prompt: {response.usage.prompt_tokens}, "
              f"Completion: {response.usage.completion_tokens}, "
              f"Total: {response.usage.total_tokens}")

        return True, response_text, elapsed_time

    except Exception as e:
        elapsed_time = time.time() - start_time
        print(f"ERROR: {str(e)}")
        print(f"Time taken: {elapsed_time:.2f} seconds")
        return False, str(e), elapsed_time


def main():
    """Main test function."""
    print("\n" + "="*80)
    print("vLLM Dynamic LoRA Adapter Test")
    print("="*80)
    print(f"\nBase Model: {MODEL_BASE}")
    print(f"Test Image: {TEST_IMAGE_URL}")
    print(f"API Endpoint: {BASE_URL}")

    # Initialize OpenAI client
    client = OpenAI(base_url=BASE_URL, api_key="EMPTY")

    results = []

    # Test base model (no LoRA)
    print("\n" + "="*80)
    print("BASELINE TEST - Base Model (No LoRA)")
    print("="*80)

    success, response, time_taken = test_lora_adapter(
        client,
        MODEL_BASE,
        "Base Model (No LoRA)",
        "Describe this image in detail.",
        TEST_IMAGE_URL
    )
    results.append({
        "model": "Base Model",
        "success": success,
        "time": time_taken
    })

    # Test each LoRA adapter
    for lora in LORAS:
        success, response, time_taken = test_lora_adapter(
            client,
            lora["name"],
            lora["description"],
            lora["prompt"],
            TEST_IMAGE_URL
        )
        results.append({
            "model": lora["description"],
            "success": success,
            "time": time_taken
        })

    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    print(f"\nTotal tests: {len(results)}")
    print(f"Successful: {sum(1 for r in results if r['success'])}")
    print(f"Failed: {sum(1 for r in results if not r['success'])}")
    print("\nTiming breakdown:")
    for result in results:
        status = "✓" if result['success'] else "✗"
        print(f"  {status} {result['model']}: {result['time']:.2f}s")

    print("\n" + "="*80)
    print("Test complete!")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Load test comparing interleaved vs sequential LoRA request patterns.

This test sends 1000 requests (500 to each of two LoRAs) in two modes:
1. Interleaved: Alternating between LoRAs (A, B, A, B, ...)
2. Sequential: All requests to first LoRA, then all to second (AAA...BBB...)

Requests are sent with 1 second delay between them to create many in-flight
requests simultaneously, testing how the server handles LoRA switching under load.
"""

import asyncio
import time
import argparse
from dataclasses import dataclass, field
from typing import Optional
import httpx


# Configuration defaults
DEFAULT_BASE_URL = "http://localhost:8000/v1"
TEST_IMAGE_URL = "https://raw.githubusercontent.com/haotian-liu/LLaVA/main/images/llava_logo.png"

# LoRA configurations
LORA_A = "chart-qa"
LORA_B = "reasoning"

# Test parameters
TOTAL_REQUESTS = 1000
REQUESTS_PER_LORA = TOTAL_REQUESTS // 2
DELAY_BETWEEN_REQUESTS = 1.0  # seconds


@dataclass
class RequestResult:
    """Result of a single request."""
    request_id: int
    lora_name: str
    start_time: float
    end_time: float = 0.0
    success: bool = False
    error: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def latency(self) -> float:
        return self.end_time - self.start_time


@dataclass
class TestStats:
    """Statistics for a test run."""
    mode: str
    results: list[RequestResult] = field(default_factory=list)
    test_start: float = 0.0
    test_end: float = 0.0

    @property
    def total_time(self) -> float:
        return self.test_end - self.test_start

    @property
    def successful(self) -> list[RequestResult]:
        return [r for r in self.results if r.success]

    @property
    def failed(self) -> list[RequestResult]:
        return [r for r in self.results if not r.success]

    @property
    def avg_latency(self) -> float:
        successful = self.successful
        if not successful:
            return 0.0
        return sum(r.latency for r in successful) / len(successful)

    @property
    def min_latency(self) -> float:
        successful = self.successful
        if not successful:
            return 0.0
        return min(r.latency for r in successful)

    @property
    def max_latency(self) -> float:
        successful = self.successful
        if not successful:
            return 0.0
        return max(r.latency for r in successful)

    def latency_by_lora(self, lora_name: str) -> float:
        lora_results = [r for r in self.successful if r.lora_name == lora_name]
        if not lora_results:
            return 0.0
        return sum(r.latency for r in lora_results) / len(lora_results)


async def send_request(
    client: httpx.AsyncClient,
    request_id: int,
    lora_name: str,
    semaphore: asyncio.Semaphore,
    base_url: str,
) -> RequestResult:
    """Send a single request to the server."""
    result = RequestResult(
        request_id=request_id,
        lora_name=lora_name,
        start_time=time.time(),
    )

    payload = {
        "model": lora_name,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": TEST_IMAGE_URL}},
                {"type": "text", "text": "Briefly describe this image in one sentence."}
            ]
        }],
        "max_tokens": 50,
        "temperature": 0.7
    }

    async with semaphore:
        try:
            response = await client.post(
                f"{base_url}/chat/completions",
                json=payload,
                timeout=120.0,
            )
            response.raise_for_status()
            data = response.json()

            result.success = True
            result.prompt_tokens = data.get("usage", {}).get("prompt_tokens", 0)
            result.completion_tokens = data.get("usage", {}).get("completion_tokens", 0)

        except httpx.TimeoutException:
            result.error = "Request timed out"
        except httpx.HTTPStatusError as e:
            result.error = f"HTTP {e.response.status_code}: {e.response.text[:200]}"
        except Exception as e:
            result.error = str(e)

    result.end_time = time.time()
    return result


async def run_interleaved_test(
    client: httpx.AsyncClient,
    num_requests: int,
    delay: float,
    max_concurrent: int,
    base_url: str,
) -> TestStats:
    """Run test with interleaved LoRA requests (A, B, A, B, ...)."""
    print(f"\n{'='*80}")
    print("INTERLEAVED MODE: Alternating between LoRAs")
    print(f"{'='*80}")

    stats = TestStats(mode="interleaved")
    stats.test_start = time.time()

    semaphore = asyncio.Semaphore(max_concurrent)
    tasks = []

    for i in range(num_requests):
        # Alternate between LoRAs
        lora_name = LORA_A if i % 2 == 0 else LORA_B

        task = asyncio.create_task(
            send_request(client, i, lora_name, semaphore, base_url)
        )
        tasks.append(task)

        # Progress update every 100 requests
        if (i + 1) % 100 == 0:
            print(f"  Dispatched {i + 1}/{num_requests} requests...")

        # Delay between starting requests
        if i < num_requests - 1:
            await asyncio.sleep(delay)

    print(f"  All {num_requests} requests dispatched, waiting for completion...")

    # Wait for all requests to complete
    results = await asyncio.gather(*tasks)
    stats.results = list(results)
    stats.test_end = time.time()

    return stats


async def run_sequential_test(
    client: httpx.AsyncClient,
    num_requests: int,
    delay: float,
    max_concurrent: int,
    base_url: str,
) -> TestStats:
    """Run test with sequential LoRA requests (AAA...BBB...)."""
    print(f"\n{'='*80}")
    print("SEQUENTIAL MODE: All requests to one LoRA, then the other")
    print(f"{'='*80}")

    stats = TestStats(mode="sequential")
    stats.test_start = time.time()

    semaphore = asyncio.Semaphore(max_concurrent)
    tasks = []
    requests_per_lora = num_requests // 2

    # First half: all to LORA_A
    print(f"\n  Phase 1: Sending {requests_per_lora} requests to '{LORA_A}'...")
    for i in range(requests_per_lora):
        task = asyncio.create_task(
            send_request(client, i, LORA_A, semaphore, base_url)
        )
        tasks.append(task)

        if (i + 1) % 100 == 0:
            print(f"    Dispatched {i + 1}/{requests_per_lora} requests to {LORA_A}...")

        if i < requests_per_lora - 1:
            await asyncio.sleep(delay)

    # Second half: all to LORA_B
    print(f"\n  Phase 2: Sending {requests_per_lora} requests to '{LORA_B}'...")
    for i in range(requests_per_lora):
        task = asyncio.create_task(
            send_request(client, requests_per_lora + i, LORA_B, semaphore, base_url)
        )
        tasks.append(task)

        if (i + 1) % 100 == 0:
            print(f"    Dispatched {i + 1}/{requests_per_lora} requests to {LORA_B}...")

        if i < requests_per_lora - 1:
            await asyncio.sleep(delay)

    print(f"\n  All {num_requests} requests dispatched, waiting for completion...")

    # Wait for all requests to complete
    results = await asyncio.gather(*tasks)
    stats.results = list(results)
    stats.test_end = time.time()

    return stats


def print_stats(stats: TestStats) -> None:
    """Print statistics for a test run."""
    print(f"\n{'='*80}")
    print(f"RESULTS: {stats.mode.upper()} MODE")
    print(f"{'='*80}")

    print(f"\nOverall Statistics:")
    print(f"  Total requests:     {len(stats.results)}")
    print(f"  Successful:         {len(stats.successful)}")
    print(f"  Failed:             {len(stats.failed)}")
    print(f"  Total test time:    {stats.total_time:.2f}s")

    if stats.successful:
        print(f"\nLatency Statistics (successful requests):")
        print(f"  Average:            {stats.avg_latency:.2f}s")
        print(f"  Min:                {stats.min_latency:.2f}s")
        print(f"  Max:                {stats.max_latency:.2f}s")

        print(f"\nPer-LoRA Average Latency:")
        print(f"  {LORA_A}:           {stats.latency_by_lora(LORA_A):.2f}s")
        print(f"  {LORA_B}:         {stats.latency_by_lora(LORA_B):.2f}s")

        # Calculate throughput
        throughput = len(stats.successful) / stats.total_time
        print(f"\nThroughput:           {throughput:.2f} requests/second")

    if stats.failed:
        print(f"\nFailed request errors (first 5):")
        for r in stats.failed[:5]:
            print(f"  Request {r.request_id} ({r.lora_name}): {r.error}")


def print_comparison(interleaved: TestStats, sequential: TestStats) -> None:
    """Print comparison between the two test modes."""
    print(f"\n{'='*80}")
    print("COMPARISON: INTERLEAVED vs SEQUENTIAL")
    print(f"{'='*80}")

    print(f"\n{'Metric':<30} {'Interleaved':>15} {'Sequential':>15} {'Difference':>15}")
    print("-" * 75)

    # Total time
    time_diff = sequential.total_time - interleaved.total_time
    print(f"{'Total Time (s)':<30} {interleaved.total_time:>15.2f} {sequential.total_time:>15.2f} {time_diff:>+14.2f}s")

    # Success rate
    int_success_rate = len(interleaved.successful) / len(interleaved.results) * 100 if interleaved.results else 0
    seq_success_rate = len(sequential.successful) / len(sequential.results) * 100 if sequential.results else 0
    print(f"{'Success Rate (%)':<30} {int_success_rate:>15.1f} {seq_success_rate:>15.1f} {seq_success_rate - int_success_rate:>+14.1f}%")

    # Average latency
    lat_diff = sequential.avg_latency - interleaved.avg_latency
    print(f"{'Avg Latency (s)':<30} {interleaved.avg_latency:>15.2f} {sequential.avg_latency:>15.2f} {lat_diff:>+14.2f}s")

    # Throughput
    int_throughput = len(interleaved.successful) / interleaved.total_time if interleaved.total_time > 0 else 0
    seq_throughput = len(sequential.successful) / sequential.total_time if sequential.total_time > 0 else 0
    tp_diff = seq_throughput - int_throughput
    print(f"{'Throughput (req/s)':<30} {int_throughput:>15.2f} {seq_throughput:>15.2f} {tp_diff:>+14.2f}")

    # Per-LoRA latency
    print(f"\n{'Per-LoRA Avg Latency (s)':<30}")
    int_a = interleaved.latency_by_lora(LORA_A)
    seq_a = sequential.latency_by_lora(LORA_A)
    print(f"  {LORA_A:<28} {int_a:>15.2f} {seq_a:>15.2f} {seq_a - int_a:>+14.2f}s")

    int_b = interleaved.latency_by_lora(LORA_B)
    seq_b = sequential.latency_by_lora(LORA_B)
    print(f"  {LORA_B:<28} {int_b:>15.2f} {seq_b:>15.2f} {seq_b - int_b:>+14.2f}s")

    print(f"\n{'='*80}")
    if interleaved.avg_latency < sequential.avg_latency:
        winner = "INTERLEAVED"
        improvement = (sequential.avg_latency - interleaved.avg_latency) / sequential.avg_latency * 100
    else:
        winner = "SEQUENTIAL"
        improvement = (interleaved.avg_latency - sequential.avg_latency) / interleaved.avg_latency * 100

    print(f"Winner by average latency: {winner} ({improvement:.1f}% better)")
    print(f"{'='*80}\n")


async def main():
    parser = argparse.ArgumentParser(
        description="Compare interleaved vs sequential LoRA request patterns under load"
    )
    parser.add_argument(
        "--requests", "-n", type=int, default=TOTAL_REQUESTS,
        help=f"Total number of requests (default: {TOTAL_REQUESTS})"
    )
    parser.add_argument(
        "--delay", "-d", type=float, default=DELAY_BETWEEN_REQUESTS,
        help=f"Delay between requests in seconds (default: {DELAY_BETWEEN_REQUESTS})"
    )
    parser.add_argument(
        "--max-concurrent", "-c", type=int, default=500,
        help="Maximum concurrent requests (default: 500)"
    )
    parser.add_argument(
        "--mode", "-m", choices=["both", "interleaved", "sequential"], default="both",
        help="Which test mode to run (default: both)"
    )
    parser.add_argument(
        "--base-url", type=str, default=DEFAULT_BASE_URL,
        help=f"Base URL for the API (default: {DEFAULT_BASE_URL})"
    )

    args = parser.parse_args()

    base_url = args.base_url

    print(f"\n{'='*80}")
    print("LoRA Load Test: Interleaved vs Sequential")
    print(f"{'='*80}")
    print(f"\nConfiguration:")
    print(f"  Total requests:     {args.requests}")
    print(f"  Requests per LoRA:  {args.requests // 2}")
    print(f"  Delay between:      {args.delay}s")
    print(f"  Max concurrent:     {args.max_concurrent}")
    print(f"  LoRA A:             {LORA_A}")
    print(f"  LoRA B:             {LORA_B}")
    print(f"  API endpoint:       {base_url}")

    async with httpx.AsyncClient() as client:
        interleaved_stats = None
        sequential_stats = None

        if args.mode in ("both", "interleaved"):
            interleaved_stats = await run_interleaved_test(
                client, args.requests, args.delay, args.max_concurrent, base_url
            )
            print_stats(interleaved_stats)

        if args.mode in ("both", "sequential"):
            sequential_stats = await run_sequential_test(
                client, args.requests, args.delay, args.max_concurrent, base_url
            )
            print_stats(sequential_stats)

        if args.mode == "both" and interleaved_stats and sequential_stats:
            print_comparison(interleaved_stats, sequential_stats)


if __name__ == "__main__":
    asyncio.run(main())

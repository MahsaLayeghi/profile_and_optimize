"""Baseline benchmark — deliberately BAD. Runs as-is; do NOT modify.

Bugs to fix in your own optimized.py:
  (1) Moves each mini-batch to device INSIDE the timing loop
  (2) Uses tiny mini-batch of 1 (no batching)
"""
import json
import time

import torch

from model import SmallMLP


TOTAL_SAMPLES = 4096


def run_baseline():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SmallMLP().eval().to(device)
    data_cpu = torch.randn(TOTAL_SAMPLES, 128)  # lives on CPU

    # Warm-up (not timed): the first GPU calls pay one-off start-up costs
    # (CUDA context, cuBLAS handles) that would otherwise swamp the timing.
    with torch.no_grad():
        warm = torch.randn(512, 128, device=device)
        for _ in range(3):
            model(warm)

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        # Bug 1: per-iteration transfer to device
        # Bug 2: batch size = 1
        for i in range(TOTAL_SAMPLES):
            x = data_cpu[i:i+1].to(device)
            _ = model(x)

    if device == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    return device, t1 - t0


def main():
    device, elapsed = run_baseline()
    print(f"Baseline on {device}: {elapsed:.3f} s for {TOTAL_SAMPLES} samples")
    with open("baseline_result.json", "w") as f:
        json.dump({"device": device, "elapsed_s": elapsed, "total_samples": TOTAL_SAMPLES}, f)


if __name__ == "__main__":
    main()

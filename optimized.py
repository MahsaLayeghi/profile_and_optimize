"""Your optimised benchmark. YOU fill this in.

Requirements:
  - Same model, same TOTAL_SAMPLES (4096)
  - Same device as baseline
  - Correct forward pass over every sample
  - Beat the baseline by >= 2×

Two obvious wins:
  (a) Transfer the whole dataset to device ONCE, before the loop.
  (b) Use a large batch size (e.g. 512) so the model actually gets to work.

Write optimized_result.json with the same schema as baseline_result.json.
"""
import json
import time

import torch

from model import SmallMLP


TOTAL_SAMPLES = 4096
BATCH_SIZE = 512  # your choice — what happens if you pick 1024? 32?


def run_optimized():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SmallMLP().eval().to(device)
    data_cpu = torch.randn(TOTAL_SAMPLES, 128)

    # Warm-up (not timed): the first GPU calls pay one-off start-up costs
    # (CUDA context, cuBLAS handles) that would otherwise swamp the timing.
    with torch.no_grad():
        warm = torch.randn(512, 128, device=device)
        for _ in range(3):
            model(warm)

    # TODO Fix 1: hoist the transfer OUT of the loop
    data = data_cpu.to(device)

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        # TODO Fix 2: iterate in BATCH_SIZE-sized chunks over `data`
        for i in range(0, TOTAL_SAMPLES, BATCH_SIZE):
            x = data[i:i+BATCH_SIZE]
            _ = model(x)
        pass

    if device == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    return device, t1 - t0


def main():
    device, elapsed = run_optimized()
    print(f"Optimized on {device}: {elapsed:.3f} s for {TOTAL_SAMPLES} samples")
    with open("optimized_result.json", "w") as f:
        json.dump({"device": device, "elapsed_s": elapsed, "total_samples": TOTAL_SAMPLES}, f)


if __name__ == "__main__":
    main()

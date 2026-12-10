# Profile & Optimize a PyTorch Workload

Beat a deliberately-slow baseline by ≥ 2× on a real NVIDIA T4 GPU.

## Layout

```
model.py       given — SmallMLP
baseline.py    given — deliberately slow (two bugs), do NOT modify
optimized.py   YOU fix run_optimized()
report.py      given — computes speedup
tests/         given
```

## Quickstart

```bash
./run.sh              # baseline + optimized + report, saves results.json
./test.sh             # pytest
nvidia-smi            # confirm T4 attached
```

## Reflection (150–250 words)

> Replace this section with your reflection:
>
> 1. Report your baseline and optimised wall times and the speedup.
> 2. Why is per-iteration `.to(device)` expensive on real hardware? What actually crosses the PCIe bus each time?
> 3. Why does a larger batch help a GPU more than a CPU?
> 4. Name one situation where you would NOT want the biggest possible batch (latency, memory, streaming).

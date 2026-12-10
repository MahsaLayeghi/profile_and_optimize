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

1. My baseline took 0.605895 seconds, while the optimised version took 0.001264 seconds, resulting in a 479.42× speedup. I achieved this by transferring the entire dataset to the GPU once before timing and increasing the batch size from 1 to 512.
2. Calling .to(device) in every iteration is expensive because each sample must travel from CPU memory to GPU memory through the PCIe bus. Each transfer contains 128 float32 values (512 bytes). Repeating this process 4,096 times introduces significant communication overhead.
3. GPUs have thousands of processing cores that can perform calculations in parallel. Larger batches keep more of these cores busy and improve GPU utilisation. CPUs have fewer cores, so they generally benefit less from larger batches.
4. I would avoid using the largest possible batch in a real-time application, such as live video processing. Waiting for enough frames to fill a large batch would increase latency and delay the results.
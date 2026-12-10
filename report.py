"""Read baseline_result.json + optimized_result.json and print the speedup.

Given — do not modify.
"""
import json


def main():
    with open("baseline_result.json") as f:
        base = json.load(f)
    with open("optimized_result.json") as f:
        opt = json.load(f)

    speedup = base["elapsed_s"] / max(opt["elapsed_s"], 1e-9)

    print(f"Baseline  ({base['device']}): {base['elapsed_s']:.3f} s")
    print(f"Optimized ({opt['device']}):  {opt['elapsed_s']:.3f} s")
    print(f"Speedup: {speedup:.2f}x   (target: >= 2.0x)")

    with open("results.json", "w") as f:
        json.dump({
            "device": base["device"],
            "baseline_elapsed_s": base["elapsed_s"],
            "optimized_elapsed_s": opt["elapsed_s"],
            "speedup": speedup,
        }, f, indent=2)


if __name__ == "__main__":
    main()

"""Grading tests for the profile & optimise assessment."""
import json
import os
import subprocess
import sys


def _run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"{' '.join(cmd)} failed:\n{r.stderr}"


def test_full_pipeline_runs():
    _run([sys.executable, "baseline.py"])
    _run([sys.executable, "optimized.py"])
    _run([sys.executable, "report.py"])
    assert os.path.exists("results.json")


def test_baseline_ran():
    with open("baseline_result.json") as f:
        b = json.load(f)
    assert b["elapsed_s"] > 0
    assert b["total_samples"] == 4096


def test_optimized_ran():
    with open("optimized_result.json") as f:
        o = json.load(f)
    assert o["elapsed_s"] > 0
    assert o["total_samples"] == 4096


def test_same_device():
    with open("baseline_result.json") as f:
        b = json.load(f)
    with open("optimized_result.json") as f:
        o = json.load(f)
    assert b["device"] == o["device"], (
        f"Baseline used {b['device']} but optimized used {o['device']} — must match."
    )


def test_speedup_at_least_2x():
    with open("results.json") as f:
        r = json.load(f)
    assert r["speedup"] >= 2.0, (
        f"speedup = {r['speedup']:.2f}x — target is >= 2.0x. "
        "Two wins: hoist the .to(device) OUT of the loop, and use a larger batch size."
    )

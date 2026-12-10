"""Checks that run_optimized() really does the work: every sample, in batches, one transfer."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import model as model_module  # noqa: E402
import optimized  # noqa: E402

WARMUP_ROWS = 3 * 512  # the given warm-up runs 3 batches of 512


@pytest.fixture
def stats(monkeypatch):
    counts = {"rows": 0, "calls": 0, "transfers": 0}
    original_forward = model_module.SmallMLP.forward
    original_to = torch.Tensor.to

    def counting_forward(self, x):
        counts["rows"] += x.shape[0]
        counts["calls"] += 1
        return original_forward(self, x)

    def counting_to(self, *args, **kwargs):
        if not isinstance(self, torch.nn.Parameter) and self.dim() == 2 and self.shape[-1] == 128:
            counts["transfers"] += 1
        return original_to(self, *args, **kwargs)

    monkeypatch.setattr(model_module.SmallMLP, "forward", counting_forward)
    monkeypatch.setattr(torch.Tensor, "to", counting_to)
    optimized.run_optimized()
    return counts


def test_processes_every_sample(stats):
    rows = stats["rows"] - WARMUP_ROWS
    assert rows >= 4096, (
        f"run_optimized() only sent {rows} of the 4096 samples through the model. "
        "Loop over all of `data` in BATCH_SIZE chunks and call model() on each chunk."
    )


def test_uses_batches(stats):
    calls = stats["calls"] - 3
    assert 0 < calls <= 4096 // 16, (
        f"run_optimized() called the model {calls} times. Use a batch size of at least 16 "
        "(for example 512) so each forward pass gives the GPU real work."
    )


def test_moves_data_once(stats):
    assert stats["transfers"] == 1, (
        f"The data was copied to the device {stats['transfers']} times. Move it once, "
        "before the timed loop, with data = data_cpu.to(device)."
    )

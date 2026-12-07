"""Triton kernels against the PyTorch loops, on CPU through the Triton interpreter."""

import pytest
import torch

import c2.algorithms.anchors as anchors
import c2.algorithms.kernels as kernels
import c2.algorithms.selection as selection

pytestmark = pytest.mark.skipif(kernels.triton is None, reason="triton not installed")


@pytest.fixture
def interpret(monkeypatch):
    if not kernels._interpret():
        pytest.skip("needs TRITON_INTERPRET=1 at import (tests/conftest.py)")
    monkeypatch.delenv("C2_DISABLE_TRITON", raising=False)


@pytest.mark.parametrize("threshold", [0.05, 0.0])
def test_frame_anchors_match_torch_loop(interpret, threshold):
    generator = torch.Generator().manual_seed(3)
    video = torch.randn(3, 24, 32, generator=generator)  # full rank: no noise-level pivots

    gains, recon, ranks = kernels.frame_anchors(video, threshold)
    ref_gains, ref_recon, ref_ranks = anchors._frame_anchors_torch(video, threshold)

    assert torch.equal(ranks, ref_ranks)
    torch.testing.assert_close(gains, ref_gains, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(recon, ref_recon, atol=1e-5, rtol=1e-4)


def test_dense_maxmin_matches_torch_loop(interpret):
    generator = torch.Generator().manual_seed(29)
    features = torch.nn.functional.normalize(torch.randn(40, 6, generator=generator), dim=-1)
    similarity = features @ features.T
    weights = torch.rand(40, generator=generator).clamp_min(1e-12)

    ids = kernels.dense_maxmin(similarity, weights, 15)
    ref = selection._select_loop_torch(similarity, weights, 15)

    assert torch.equal(ids, ref)


def test_select_dispatch_same_ids(interpret, monkeypatch):
    generator = torch.Generator().manual_seed(7)
    features = torch.randn(33, 5, generator=generator)
    importance = torch.rand(33, generator=generator)

    triton_ids, _ = selection._select(features, importance, budget=9)
    monkeypatch.setenv("C2_DISABLE_TRITON", "1")
    torch_ids, _ = selection._select(features, importance, budget=9)

    assert torch.equal(triton_ids, torch_ids)

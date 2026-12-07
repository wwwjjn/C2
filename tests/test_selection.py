import torch

import c2.algorithms.selection as selection


def test_dense_cached_maxmin_reports_cache_and_budget():
    generator = torch.Generator().manual_seed(29)
    features = torch.randn(17, 6, generator=generator)
    importance = torch.rand(17, generator=generator)

    dense_ids, diagnostics = selection._select(
        features, importance, budget=7
    )

    assert dense_ids.shape == (7,)
    assert dense_ids.unique().numel() == 7
    assert diagnostics["selection_mode"] == "dense_cached_maxmin"
    assert diagnostics["similarity_cache_bytes"] == 17 * 17 * 4

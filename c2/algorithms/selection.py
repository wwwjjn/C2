"""Budget matching and dense max-min selection for canonical C2."""

from __future__ import annotations

from typing import Any

import torch
from torch.nn import functional as F

from . import kernels
from .temporal import _roots


def _select_loop_torch(
    similarity_cache: torch.Tensor,
    weights: torch.Tensor,
    budget: int,
) -> torch.Tensor:
    """PyTorch loop: coverage-weighted cosine max-min, one pick per step."""
    num_candidates = int(similarity_cache.shape[0])
    device = similarity_cache.device
    selected_mask = torch.zeros(num_candidates, dtype=torch.bool, device=device)
    selected_ids = torch.empty(budget, dtype=torch.long, device=device)
    max_similarity = torch.full(
        (num_candidates,), -1.0, dtype=torch.float32, device=device
    )
    for rank in range(budget):
        scores = (weights * (1.0 - max_similarity).clamp_min(0.0)).masked_fill(
            selected_mask, -1.0
        )
        _, selected = torch.max(scores, dim=0)
        selected_ids[rank] = selected
        selected_mask[selected] = True
        max_similarity = torch.maximum(
            max_similarity, similarity_cache[:, selected]
        )
        max_similarity[selected] = 1.0
    return selected_ids


def _select(
    features: torch.Tensor,
    importance: torch.Tensor,
    budget: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Select with a materialized cosine-similarity cache."""
    num_candidates = int(features.shape[0])
    selected_budget = min(num_candidates, max(0, int(budget)))
    if selected_budget == 0:
        return (
            torch.empty(0, dtype=torch.long, device=features.device),
            {
                "candidate_count": num_candidates,
                "selected_count": 0,
                "importance_sum": 0.0,
                "selection_mode": "dense_cached_maxmin",
                "similarity_cache_bytes": 0,
            },
        )
    if num_candidates <= selected_budget:
        return (
            torch.arange(
                num_candidates, dtype=torch.long, device=features.device
            ),
            {
                "candidate_count": num_candidates,
                "selected_count": num_candidates,
                "importance_sum": importance.float().sum(),
                "selection_mode": "dense_cached_maxmin",
                "similarity_cache_bytes": 0,
            },
        )

    normalized_features = F.normalize(
        features.float(), p=2, dim=-1, eps=1e-6
    )
    similarity_cache = normalized_features @ normalized_features.transpose(0, 1)
    weights = importance.float().clamp_min(1e-12)
    if kernels.available(features):
        selected_ids = kernels.dense_maxmin(
            similarity_cache, weights, selected_budget
        )
    else:
        selected_ids = _select_loop_torch(
            similarity_cache, weights, selected_budget
        )
    selected_importance = weights[selected_ids]

    return selected_ids, {
        "candidate_count": num_candidates,
        "selected_count": selected_budget,
        "importance_sum": selected_importance.sum(),
        "importance_mean": selected_importance.mean(),
        "selection_mode": "dense_cached_maxmin",
        "similarity_cache_bytes": int(
            similarity_cache.numel() * similarity_cache.element_size()
        ),
    }


def _match_budget(
    raw_features: torch.Tensor,
    anchor_indices: torch.Tensor,
    frame_normalized_gains: torch.Tensor,
    residuals: torch.Tensor,
    merge_source: torch.Tensor,
    merge_score: torch.Tensor,
    budget: int,
    num_frames: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Aggregate temporal chains and exactly match the requested budget."""
    total_tokens, feat_dim = raw_features.shape
    num_anchors = int(anchor_indices.numel())
    active_merge = merge_source >= 0
    merge_candidates = torch.where(active_merge)[0]
    max_merge_count = max(0, num_anchors - budget)
    budget_limited_merge_count = 0
    if int(merge_candidates.numel()) > max_merge_count:
        budget_limited_merge_count = int(
            merge_candidates.numel() - max_merge_count
        )
        if max_merge_count == 0:
            active_merge = torch.zeros_like(active_merge)
        else:
            candidate_scores = merge_score[merge_candidates]
            selected_edges = torch.topk(
                candidate_scores,
                k=max_merge_count,
                dim=0,
                largest=True,
            ).indices
            kept_targets = merge_candidates[selected_edges]
            active_merge = torch.zeros_like(active_merge)
            active_merge[kept_targets] = True

    parent = torch.arange(
        num_anchors, dtype=torch.long, device=raw_features.device
    )
    parent[active_merge] = merge_source[active_merge]
    roots = _roots(parent, max_depth=num_frames)

    chain_sums = torch.zeros(
        num_anchors,
        feat_dim,
        dtype=torch.float32,
        device=raw_features.device,
    )
    chain_sums.scatter_add_(
        0,
        roots.unsqueeze(-1).expand(-1, feat_dim),
        raw_features[anchor_indices].float(),
    )
    chain_counts = torch.zeros(
        num_anchors, dtype=torch.float32, device=raw_features.device
    )
    chain_counts.scatter_add_(
        0,
        roots,
        torch.ones(
            num_anchors, dtype=torch.float32, device=raw_features.device
        ),
    )
    chain_support = torch.zeros(
        num_anchors, dtype=torch.float32, device=raw_features.device
    )
    chain_support.scatter_add_(
        0, roots, frame_normalized_gains.float()
    )
    retained_anchor_ids = torch.where(
        roots == torch.arange(num_anchors, device=raw_features.device)
    )[0]

    retained_tokens = chain_sums[retained_anchor_ids] / chain_counts[
        retained_anchor_ids
    ].unsqueeze(-1).clamp_min(1.0)
    selected_local_ids, selection_diagnostics = _select(
        features=retained_tokens,
        importance=chain_support[retained_anchor_ids],
        budget=budget,
    )
    selected_anchor_ids = retained_anchor_ids[selected_local_ids]
    selected_tokens = chain_sums[selected_anchor_ids] / chain_counts[
        selected_anchor_ids
    ].unsqueeze(-1).clamp_min(1.0)
    selected_indices = anchor_indices[selected_anchor_ids]
    selected_before_fallback = int(selected_indices.numel())

    fallback_count = 0
    if selected_indices.numel() < budget:
        selected_original_mask = torch.zeros(
            total_tokens, dtype=torch.bool, device=raw_features.device
        )
        selected_original_mask[selected_indices] = True
        fallback_scores = residuals.reshape(-1).float().masked_fill(
            selected_original_mask, -1.0
        )
        missing = budget - int(selected_indices.numel())
        fallback_count = int(missing)
        fallback_indices = torch.topk(
            fallback_scores, k=missing, largest=True
        ).indices
        selected_indices = torch.cat(
            [selected_indices, fallback_indices]
        )
        selected_tokens = torch.cat(
            [selected_tokens, raw_features[fallback_indices].float()]
        )

    selected_indices = selected_indices[:budget]
    selected_tokens = selected_tokens[:budget]
    sort_order = selected_indices.argsort()
    representative_indices = selected_indices[sort_order]
    compressed_features = selected_tokens[sort_order].to(
        raw_features.dtype
    )
    diagnostics = {
        **selection_diagnostics,
        "retained_chain_count": int(retained_anchor_ids.numel()),
        "selected_before_fallback": selected_before_fallback,
        "fallback_count": fallback_count,
        "chain_merge_count": active_merge.sum(),
        "budget_limited_merge_count": budget_limited_merge_count,
    }
    return compressed_features, representative_indices, diagnostics

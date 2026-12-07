"""Canonical C2 compression entry point."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch.nn import functional as F

from .algorithms.anchors import _frame_anchors, _pack_anchors
from .algorithms.selection import _match_budget
from .algorithms.temporal import _link, _roots
from .configuration_c2 import C2Config
from .result import C2Output


def _budget(num_frames: int, num_tokens: int, ratio: float) -> int:
    per_frame = math.ceil(num_tokens * ratio)
    return min(num_frames * num_tokens, max(1, per_frame * num_frames))


def _scalar(value: Any) -> Any:
    if not isinstance(value, torch.Tensor):
        return value
    scalar = value.item()
    return float(scalar) if value.is_floating_point() else int(scalar)


def _extract_anchors(
    normalized_video: torch.Tensor,
    residual_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _frame_anchors(
        normalized_video, residual_threshold=residual_threshold
    )


def _merge_temporal_structures(
    anchor_features: torch.Tensor,
    anchor_gains: torch.Tensor,
    offsets: list[int],
    num_frames: int,
    temperature: float,
    confidence_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    return _link(
        anchor_features=anchor_features,
        anchor_gains=anchor_gains,
        offsets=offsets,
        num_frames=num_frames,
        temperature=temperature,
        confidence_threshold=confidence_threshold,
    )


def _select_candidates(
    raw_features: torch.Tensor,
    anchor_indices: torch.Tensor,
    frame_normalized_gains: torch.Tensor,
    residuals: torch.Tensor,
    merge_source: torch.Tensor,
    merge_score: torch.Tensor,
    budget: int,
    num_frames: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    return _match_budget(
        raw_features=raw_features,
        anchor_indices=anchor_indices,
        frame_normalized_gains=frame_normalized_gains,
        residuals=residuals,
        merge_source=merge_source,
        merge_score=merge_score,
        budget=budget,
        num_frames=num_frames,
    )


def compress_c2(
    video_features: torch.Tensor,
    config: C2Config | None = None,
    *,
    collect_diagnostics: bool = False,
) -> C2Output:
    """Compress frame-major features with the canonical C2 profile.

    Args:
        video_features: A ``[num_frames, tokens_per_frame, feature_dim]`` tensor.
        config: The four public C2 tuning parameters.
        collect_diagnostics: Include materialized diagnostics in the result.

    Returns:
        Compressed features and sorted flattened representative indices.
    """
    if config is None:
        config = C2Config()
    elif not isinstance(config, C2Config):
        raise TypeError(
            f"config must be a C2Config or None, got {type(config).__name__}"
        )
    if not isinstance(video_features, torch.Tensor):
        raise TypeError(
            "video_features must be a torch.Tensor, got "
            f"{type(video_features).__name__}"
        )
    if video_features.ndim != 3:
        raise ValueError(
            "video_features must be a 3D tensor, got "
            f"{tuple(video_features.shape)}"
        )
    if not torch.isfinite(video_features).all():
        raise ValueError("video_features must not contain NaN or Inf")

    num_frames, num_tokens, feat_dim = video_features.shape
    total_tokens = num_frames * num_tokens
    if total_tokens == 0:
        diagnostics = (
            {
                "input_token_count": 0,
                "output_token_count": 0,
                "target_token_count": 0,
                "actual_retention_ratio": 0.0,
            }
            if collect_diagnostics
            else None
        )
        return C2Output(
            compressed_features=video_features.reshape(-1, feat_dim),
            representative_indices=torch.empty(
                0, dtype=torch.long, device=video_features.device
            ),
            diagnostics=diagnostics,
        )

    target = _budget(
        num_frames, num_tokens, config.retention_ratio
    )
    raw_features = video_features.reshape(total_tokens, feat_dim)
    if target >= total_tokens:
        diagnostics = (
            {
                "input_token_count": total_tokens,
                "output_token_count": total_tokens,
                "target_token_count": target,
                "actual_retention_ratio": 1.0,
                "anchor_count": total_tokens,
                "anchor_count_before_fallback": total_tokens,
                "temporal_identity_edge_count": 0,
                "component_count_before_budget": total_tokens,
                "retained_chain_count": total_tokens,
                "fallback_count": 0,
            }
            if collect_diagnostics
            else None
        )
        return C2Output(
            compressed_features=raw_features,
            representative_indices=torch.arange(
                total_tokens, device=video_features.device
            ),
            diagnostics=diagnostics,
        )

    normalized_flat = F.normalize(
        raw_features.float(), p=2, dim=-1, eps=1e-6
    )
    normalized_video = normalized_flat.view(
        num_frames, num_tokens, feat_dim
    )
    gains, residuals, pivot_ranks = _extract_anchors(
        normalized_video,
        residual_threshold=config.anchor_residual_threshold,
    )
    (
        anchor_indices,
        frame_anchor_counts,
        offsets,
        anchor_count_before_fallback,
    ) = _pack_anchors(
        pivot_ranks=pivot_ranks,
        gains=gains,
        residuals=residuals,
        budget=target,
    )
    num_anchors = int(anchor_indices.numel())
    anchor_features = normalized_flat[anchor_indices]
    anchor_frame_ids = torch.div(
        anchor_indices, num_tokens, rounding_mode="floor"
    )
    anchor_gains = (
        gains.reshape(-1)[anchor_indices].float().clamp_min(1e-12)
    )
    frame_gain_totals = torch.zeros(
        num_frames, dtype=torch.float32, device=video_features.device
    )
    frame_gain_totals.scatter_add_(
        0, anchor_frame_ids, anchor_gains
    )
    frame_normalized_gains = anchor_gains / frame_gain_totals[
        anchor_frame_ids
    ].clamp_min(1e-12)

    (
        merge_source,
        merge_score,
        temporal_diagnostics,
    ) = _merge_temporal_structures(
        anchor_features=anchor_features,
        anchor_gains=anchor_gains,
        offsets=offsets,
        num_frames=num_frames,
        temperature=config.temporal_temperature,
        confidence_threshold=config.temporal_confidence_threshold,
    )

    component_parent = torch.arange(
        num_anchors, dtype=torch.long, device=video_features.device
    )
    active_merge = merge_source >= 0
    component_parent[active_merge] = merge_source[active_merge]
    component_roots = _roots(component_parent, max_depth=num_frames)
    _, token_components = torch.unique(
        component_roots, sorted=True, return_inverse=True
    )
    num_components = (
        int(token_components.max().item()) + 1
        if token_components.numel()
        else 0
    )
    component_sizes = torch.bincount(
        token_components, minlength=num_components
    )

    (
        compressed_features,
        representative_indices,
        selection_diagnostics,
    ) = _select_candidates(
        raw_features=raw_features,
        anchor_indices=anchor_indices,
        frame_normalized_gains=frame_normalized_gains,
        residuals=residuals,
        merge_source=merge_source,
        merge_score=merge_score,
        budget=target,
        num_frames=num_frames,
    )

    diagnostics = None
    if collect_diagnostics:
        identity_count = temporal_diagnostics[
            "identity_mass_ratio_count"
        ]
        identity_ratio_mean = (
            temporal_diagnostics["identity_mass_ratio_sum"]
            / identity_count.clamp_min(1)
        )
        disappearance_mass = (
            temporal_diagnostics["total_source_mass"]
            - temporal_diagnostics["selected_transport_mass"]
        ).clamp_min(0.0)
        innovation_mass = (
            temporal_diagnostics["total_target_mass"]
            - temporal_diagnostics["selected_transport_mass"]
        ).clamp_min(0.0)
        diagnostics = {
            "input_token_count": total_tokens,
            "output_token_count": int(compressed_features.shape[0]),
            "target_token_count": target,
            "actual_retention_ratio": float(
                compressed_features.shape[0] / total_tokens
            ),
            "frame_anchor_counts": [
                int(value) for value in frame_anchor_counts.tolist()
            ],
            "anchor_count": num_anchors,
            "anchor_count_before_fallback": anchor_count_before_fallback,
            "temporal_transport_edge_count": _scalar(
                temporal_diagnostics["transport_edge_count"]
            ),
            "temporal_identity_edge_count": _scalar(
                temporal_diagnostics["identity_edge_count"]
            ),
            "candidate_transport_mass": _scalar(
                temporal_diagnostics["candidate_transport_mass"]
            ),
            "selected_transport_mass": _scalar(
                temporal_diagnostics["selected_transport_mass"]
            ),
            "disappearance_mass": _scalar(disappearance_mass),
            "innovation_mass": _scalar(innovation_mass),
            "identity_mass_ratio_mean": _scalar(identity_ratio_mean),
            "identity_mass_ratio_min": _scalar(
                temporal_diagnostics["identity_mass_ratio_min"]
            ),
            "component_count_before_budget": num_components,
            "singleton_component_count": int(
                (component_sizes == 1).sum().item()
            ),
            "temporal_merge_criterion": "mutual_confidence",
            "transport_topk": 4,
            "budget_mode": "segment_rrqr_local",
            "final_selection_mode": selection_diagnostics["selection_mode"],
            "exact_budget_matching": True,
            **{
                key: _scalar(value)
                for key, value in selection_diagnostics.items()
            },
        }

    return C2Output(
        compressed_features=compressed_features,
        representative_indices=representative_indices,
        diagnostics=diagnostics,
    )

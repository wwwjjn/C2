"""Mutual-confidence temporal correspondence for canonical C2."""

from __future__ import annotations

import torch

_TRANSPORT_TOPK = 4


def _pack_pairs(
    anchor_features: torch.Tensor,
    anchor_gains: torch.Tensor,
    offsets: list[int],
    num_frames: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Pack all adjacent-frame anchor pairs."""
    num_pairs = max(0, int(num_frames) - 1)
    feat_dim = int(anchor_features.shape[-1])
    source_counts = [
        offsets[frame_idx + 1] - offsets[frame_idx]
        for frame_idx in range(num_pairs)
    ]
    target_counts = [
        offsets[frame_idx + 2] - offsets[frame_idx + 1]
        for frame_idx in range(num_pairs)
    ]
    max_source = max(source_counts, default=0)
    max_target = max(target_counts, default=0)

    pair_sources = anchor_features.new_zeros(
        (num_pairs, max_source, feat_dim)
    )
    pair_targets = anchor_features.new_zeros(
        (num_pairs, max_target, feat_dim)
    )
    pair_source_gains = anchor_gains.new_zeros(
        (num_pairs, max_source)
    )
    pair_target_gains = anchor_gains.new_zeros(
        (num_pairs, max_target)
    )
    pair_source_global = torch.full(
        (num_pairs, max_source),
        -1,
        dtype=torch.long,
        device=anchor_features.device,
    )
    pair_target_global = torch.full(
        (num_pairs, max_target),
        -1,
        dtype=torch.long,
        device=anchor_features.device,
    )
    if num_pairs == 0:
        return (
            pair_sources,
            pair_targets,
            pair_source_gains,
            pair_target_gains,
            pair_source_global,
            pair_target_global,
        )

    source_counts_tensor = torch.tensor(
        source_counts, dtype=torch.long, device=anchor_features.device
    )
    target_counts_tensor = torch.tensor(
        target_counts, dtype=torch.long, device=anchor_features.device
    )
    source_starts = torch.tensor(
        offsets[:num_pairs],
        dtype=torch.long,
        device=anchor_features.device,
    )
    target_starts = torch.tensor(
        offsets[1 : num_pairs + 1],
        dtype=torch.long,
        device=anchor_features.device,
    )
    source_columns = torch.arange(
        max_source, device=anchor_features.device
    )
    target_columns = torch.arange(
        max_target, device=anchor_features.device
    )
    source_mask = (
        source_columns.unsqueeze(0) < source_counts_tensor.unsqueeze(1)
    )
    target_mask = (
        target_columns.unsqueeze(0) < target_counts_tensor.unsqueeze(1)
    )
    source_ids = source_starts.unsqueeze(1) + source_columns.unsqueeze(0)
    target_ids = target_starts.unsqueeze(1) + target_columns.unsqueeze(0)
    safe_source_ids = source_ids.masked_fill(~source_mask, 0)
    safe_target_ids = target_ids.masked_fill(~target_mask, 0)

    pair_sources = anchor_features[safe_source_ids].masked_fill(
        ~source_mask.unsqueeze(-1), 0
    )
    pair_targets = anchor_features[safe_target_ids].masked_fill(
        ~target_mask.unsqueeze(-1), 0
    )
    pair_source_gains = anchor_gains[safe_source_ids].masked_fill(
        ~source_mask, 0
    )
    pair_target_gains = anchor_gains[safe_target_ids].masked_fill(
        ~target_mask, 0
    )
    pair_source_global = source_ids.masked_fill(~source_mask, -1)
    pair_target_global = target_ids.masked_fill(~target_mask, -1)
    return (
        pair_sources,
        pair_targets,
        pair_source_gains,
        pair_target_gains,
        pair_source_global,
        pair_target_global,
    )


def _link(
    anchor_features: torch.Tensor,
    anchor_gains: torch.Tensor,
    offsets: list[int],
    num_frames: int,
    temperature: float,
    confidence_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Link mutual top-1 anchors in adjacent frames."""
    num_anchors = int(anchor_features.shape[0])
    device = anchor_features.device
    merge_source = torch.full(
        (num_anchors,), -1, dtype=torch.long, device=device
    )
    merge_score = torch.full(
        (num_anchors,), -1.0, dtype=torch.float32, device=device
    )
    zero = anchor_gains.new_tensor(0.0)
    diagnostics = {
        "candidate_transport_mass": zero.clone(),
        "selected_transport_mass": zero.clone(),
        "total_source_mass": zero.clone(),
        "total_target_mass": zero.clone(),
        "transport_edge_count": torch.zeros(
            (), dtype=torch.long, device=device
        ),
        "identity_edge_count": torch.zeros(
            (), dtype=torch.long, device=device
        ),
        "identity_mass_ratio_sum": zero.clone(),
        "identity_mass_ratio_count": torch.zeros(
            (), dtype=torch.long, device=device
        ),
        "identity_mass_ratio_min": anchor_gains.new_tensor(0.0),
    }

    num_pairs = max(0, num_frames - 1)
    (
        pair_sources,
        pair_targets,
        pair_source_gains,
        pair_target_gains,
        pair_source_global,
        pair_target_global,
    ) = _pack_pairs(
        anchor_features=anchor_features,
        anchor_gains=anchor_gains,
        offsets=offsets,
        num_frames=num_frames,
    )
    max_source = int(pair_sources.shape[1])
    max_target = int(pair_targets.shape[1])
    if max_source == 0 or max_target == 0:
        return merge_source, merge_score, diagnostics

    source_mask = pair_source_global >= 0
    target_mask = pair_target_global >= 0
    similarities = torch.bmm(
        pair_targets, pair_sources.transpose(1, 2)
    )
    valid_pair_mask = target_mask.unsqueeze(-1) & source_mask.unsqueeze(1)
    similarities = similarities.masked_fill(~valid_pair_mask, -1.0e9)
    forward = torch.softmax(similarities / temperature, dim=2)
    reverse = torch.softmax(similarities / temperature, dim=1)
    confidence = (forward * reverse).masked_fill(~valid_pair_mask, 0.0)
    local_k = min(_TRANSPORT_TOPK, max_source)
    top_similarities, source_local = torch.topk(
        similarities, k=local_k, dim=2, largest=True
    )
    target_local = (
        torch.arange(max_target, device=device)
        .view(1, max_target, 1)
        .expand_as(source_local)
    )
    selected_confidence = confidence.gather(2, source_local)
    source_mass = pair_source_gains.gather(
        1, source_local.reshape(num_pairs, -1)
    ).view_as(source_local)
    target_mass = pair_target_gains.gather(
        1, target_local.reshape(num_pairs, -1)
    ).view_as(target_local)
    gamma = selected_confidence * source_mass * target_mass
    row_total = gamma.sum(dim=2, keepdim=True).clamp_min(1e-12)
    gamma = gamma * torch.minimum(
        torch.ones_like(row_total),
        pair_target_gains.unsqueeze(-1) / row_total,
    )
    column_total = pair_source_gains.new_zeros(
        (num_pairs, max_source)
    )
    column_total.scatter_add_(
        1,
        source_local.reshape(num_pairs, -1),
        gamma.reshape(num_pairs, -1),
    )
    column_scale = torch.minimum(
        torch.ones_like(column_total),
        pair_source_gains / column_total.clamp_min(1e-12),
    )
    gamma = gamma * column_scale.gather(
        1, source_local.reshape(num_pairs, -1)
    ).view_as(source_local)

    valid_transport = top_similarities > 0
    diagnostics["candidate_transport_mass"] += gamma[
        valid_transport
    ].sum()
    diagnostics["transport_edge_count"] += valid_transport.sum()
    diagnostics["total_source_mass"] += pair_source_gains[
        source_mask
    ].sum()
    diagnostics["total_target_mass"] += pair_target_gains[
        target_mask
    ].sum()

    top1_similarity = top_similarities[:, :, 0]
    top1_source_local = source_local[:, :, 0]
    top1_confidence = selected_confidence[:, :, 0]
    top1_gamma = gamma[:, :, 0]
    topk_gamma_sum = gamma.sum(dim=2).clamp_min(1e-12)
    top1_mass_ratio = top1_gamma / topk_gamma_sum
    top1_source_valid = source_mask.gather(1, top1_source_local)
    identity_valid = (
        (top1_confidence >= confidence_threshold)
        & (top1_similarity > 0)
        & target_mask
        & top1_source_valid
    )
    source_best_target_local = similarities.argmax(dim=1)
    reverse_target_local = source_best_target_local.gather(
        1, top1_source_local
    )
    target_local_ids = torch.arange(
        max_target, device=device
    ).view(1, max_target)
    identity_valid &= reverse_target_local == target_local_ids

    source_anchor_ids = pair_source_global.gather(
        1, top1_source_local
    )[identity_valid]
    target_anchor_ids = pair_target_global[identity_valid]
    merge_source[target_anchor_ids] = source_anchor_ids
    merge_score[target_anchor_ids] = top1_confidence[identity_valid]
    identity_mass_ratios = top1_mass_ratio[identity_valid].float()
    diagnostics["identity_edge_count"] += identity_valid.sum()
    diagnostics["selected_transport_mass"] += top1_gamma[
        identity_valid
    ].sum()
    diagnostics["identity_mass_ratio_sum"] += identity_mass_ratios.sum()
    diagnostics["identity_mass_ratio_count"] += identity_valid.sum()
    if identity_mass_ratios.numel():
        diagnostics["identity_mass_ratio_min"] = (
            identity_mass_ratios.min()
        )
    return merge_source, merge_score, diagnostics


def _roots(parent: torch.Tensor, max_depth: int) -> torch.Tensor:
    """Resolve a temporal forest with pointer jumping."""
    roots = parent.clone()
    jump_count = (max(1, int(max_depth)) - 1).bit_length()
    for _ in range(jump_count):
        roots = roots[roots]
    return roots

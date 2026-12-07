"""Per-frame anchor extraction for canonical C2."""

from __future__ import annotations

import torch

from . import kernels


def _frame_anchors(
    video: torch.Tensor,
    residual_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return pivoted-Cholesky gains, residuals, and pivot ranks."""
    if kernels.available(video) and video.shape[1] <= kernels.MAX_FRAME_TOKENS:
        return kernels.frame_anchors(video, residual_threshold)
    return _frame_anchors_torch(video, residual_threshold)


def _frame_anchors_torch(
    video: torch.Tensor,
    residual_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """PyTorch loop: one batched step over all frames per pivot."""
    num_frames, num_tokens, _ = video.shape
    gram = torch.bmm(video, video.transpose(1, 2))
    token_energy = video.square().sum(dim=-1)
    original_energy = token_energy.clamp_min(1e-12)
    gram.diagonal(dim1=1, dim2=2).copy_(token_energy)
    total_energy = token_energy.sum(dim=-1).clamp_min(1e-12)
    residual_energy = token_energy.clone()
    cholesky_columns = torch.zeros(
        num_frames,
        num_tokens,
        num_tokens,
        dtype=video.dtype,
        device=video.device,
    )
    scores = torch.zeros_like(residual_energy)
    pivot_ranks = torch.full(
        (num_frames, num_tokens),
        -1,
        dtype=torch.long,
        device=video.device,
    )
    selected = torch.zeros(
        num_frames, num_tokens, dtype=torch.bool, device=video.device
    )
    active = torch.ones(num_frames, dtype=torch.bool, device=video.device)
    eps = torch.tensor(1e-12, dtype=video.dtype, device=video.device)
    stop_threshold = max(float(residual_threshold), 0.0)

    for rank in range(num_tokens):
        candidate_energy = residual_energy.masked_fill(selected, -1.0)
        candidate_energy = candidate_energy.masked_fill(
            ~active.unsqueeze(-1), -1.0
        )
        pivot_scores, pivots = torch.max(candidate_energy, dim=1)
        valid = active & (pivot_scores > 0)
        frame_indices = torch.where(valid)[0]
        if frame_indices.numel() == 0:
            break
        valid_pivots = pivots[valid]
        valid_scores = pivot_scores[valid].clamp_min(0.0)
        selected[frame_indices, valid_pivots] = True
        pivot_ranks[frame_indices, valid_pivots] = rank

        gram_columns = gram[frame_indices, :, valid_pivots].clone()
        if rank > 0:
            previous_columns = cholesky_columns[frame_indices, :, :rank]
            pivot_rows = cholesky_columns[frame_indices, valid_pivots, :rank]
            gram_columns = gram_columns - torch.bmm(
                previous_columns,
                pivot_rows.unsqueeze(-1),
            ).squeeze(-1)
        new_columns = gram_columns / torch.sqrt(
            valid_scores.clamp_min(eps)
        ).unsqueeze(-1)
        cholesky_columns[frame_indices, :, rank] = new_columns
        scores[frame_indices, valid_pivots] = (
            new_columns.square().sum(dim=1) / total_energy[frame_indices]
        )
        residual_energy[frame_indices] = (
            residual_energy[frame_indices] - new_columns.square()
        ).clamp_min(0.0)
        residual_energy[frame_indices, valid_pivots] = 0.0

        residual_ratio = (
            residual_energy[frame_indices].sum(dim=1)
            / total_energy[frame_indices]
        )
        done_frames = frame_indices[residual_ratio <= stop_threshold]
        active[done_frames] = False

    normalized_scores = scores.clamp(0.0, 1.0)
    recon_errors = (residual_energy / original_energy).clamp(0.0, 1.0)
    return normalized_scores, recon_errors, pivot_ranks


def _pack_anchors(
    pivot_ranks: torch.Tensor,
    gains: torch.Tensor,
    residuals: torch.Tensor,
    budget: int,
) -> tuple[torch.Tensor, torch.Tensor, list[int], int]:
    """Pack anchors in the canonical per-frame order."""
    num_frames, num_tokens = pivot_ranks.shape
    anchor_mask = pivot_ranks >= 0
    initial_mask = anchor_mask.clone()
    empty_frames = ~anchor_mask.any(dim=1)
    initial_mask[empty_frames, 0] = True
    gains[empty_frames, 0] = 1e-12

    initial_global = torch.where(initial_mask.reshape(-1))[0]
    count_before_fallback = int(initial_global.numel())
    anchor_indices = initial_global
    if count_before_fallback < budget:
        missing = budget - count_before_fallback
        fallback_scores = residuals.masked_fill(anchor_mask, -1.0).reshape(-1)
        fallback = torch.topk(
            fallback_scores, k=missing, largest=True
        ).indices
        fallback_frames = torch.div(
            fallback, num_tokens, rounding_mode="floor"
        )
        fallback_local = fallback % num_tokens
        gains[fallback_frames, fallback_local] = residuals[
            fallback_frames, fallback_local
        ].clamp_min(1e-12)

        combined = torch.cat((initial_global, fallback))
        phase = torch.cat(
            (torch.zeros_like(initial_global), torch.ones_like(fallback))
        )
        frame_ids = torch.div(
            combined, num_tokens, rounding_mode="floor"
        )
        order = torch.argsort(2 * frame_ids + phase, stable=True)
        anchor_indices = combined[order]

    anchor_frame_ids = torch.div(
        anchor_indices, num_tokens, rounding_mode="floor"
    )
    frame_counts = torch.bincount(
        anchor_frame_ids, minlength=num_frames
    )
    offsets_tensor = torch.cat(
        (frame_counts.new_zeros(1), frame_counts.cumsum(dim=0))
    )
    offsets = [int(value) for value in offsets_tensor.tolist()]
    return anchor_indices, frame_counts, offsets, count_before_fallback

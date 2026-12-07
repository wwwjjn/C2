"""Triton kernels for the two greedy loops of C2.

Both loops pick one token per step, so a PyTorch version pays several small kernel
launches per pick (hundreds of picks per video). Each kernel below runs a whole loop in
one launch:

- ``frame_anchors``: CAE, Gram pivoted Cholesky per frame (one program per frame).
- ``dense_maxmin``: GCS, coverage-weighted cosine max-min (one program per video).

They follow ``anchors._frame_anchors_torch`` and ``selection._select_loop_torch``
step by step. The max-min loop has no sums, so it picks exactly the same tokens; the Cholesky
loop sums in a different order, so gains can differ in the last float bits.

``C2_DISABLE_TRITON=1`` forces the PyTorch loops. ``TRITON_INTERPRET=1`` runs the kernels
on CPU tensors (tests).
"""

from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - triton ships with CUDA builds of torch
    triton = None

MAX_FRAME_TOKENS = 2048  # one frame's residual vector is held in registers


def _interpret() -> bool:
    return os.environ.get("TRITON_INTERPRET") == "1"


def available(tensor: torch.Tensor) -> bool:
    """Whether the Triton path applies to ``tensor``."""
    if triton is None or os.environ.get("C2_DISABLE_TRITON") == "1":
        return False
    return tensor.is_cuda or _interpret()


if triton is not None:

    @triton.jit
    def _frame_anchors_kernel(
        gram_ptr,  # [F, N, N] float32
        energy_ptr,  # [F, N] token energy (Gram diagonal)
        total_ptr,  # [F] total energy, clamped
        lcol_ptr,  # [F, N, N] workspace, row j = Cholesky column of pivot j
        resid_ptr,  # [F, N] out residual energy
        gain_ptr,  # [F, N] out coverage gain at pivots
        rank_ptr,  # [F, N] out pivot rank, -1 elsewhere
        N,
        stop_threshold,
        BLOCK_N: tl.constexpr,
        INTERPRET: tl.constexpr,
        N_STATIC: tl.constexpr,  # the CPU interpreter needs a static loop bound
    ):
        f = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_N)
        in_range = offs < N
        gram_f = gram_ptr + f * N * N
        lcol_f = lcol_ptr + f * N * N

        resid = tl.load(energy_ptr + f * N + offs, mask=in_range, other=0.0)
        total = tl.load(total_ptr + f)
        gains = tl.zeros([BLOCK_N], dtype=tl.float32)
        ranks = tl.full([BLOCK_N], -1, dtype=tl.int64)
        selected = offs >= N

        rank = 0
        go = N > 0
        while go:
            cand = tl.where(selected, -1.0, resid)
            best = tl.max(cand, axis=0)
            pivot = tl.min(tl.where(cand == best, offs, BLOCK_N), axis=0)
            if best > 0:
                col = tl.load(gram_f + offs * N + pivot, mask=in_range, other=0.0)
                for j in range(0, N_STATIC if INTERPRET else rank):
                    if j < rank:
                        row = tl.load(lcol_f + j * N + offs, mask=in_range, other=0.0)
                        col = col - row * tl.load(lcol_f + j * N + pivot)
                new = tl.where(in_range, col / tl.sqrt(tl.maximum(best, 1e-12)), 0.0)
                tl.store(lcol_f + rank * N + offs, new, mask=in_range)
                is_pivot = offs == pivot
                gains = tl.where(is_pivot, tl.sum(new * new, axis=0) / total, gains)
                ranks = tl.where(is_pivot, rank, ranks)
                selected = selected | is_pivot
                resid = tl.where(is_pivot, 0.0, tl.maximum(resid - new * new, 0.0))
                rank += 1
                ratio = tl.sum(tl.where(in_range, resid, 0.0), axis=0) / total
                go = (rank < N) & (ratio > stop_threshold)
            else:
                go = rank < 0

        tl.store(resid_ptr + f * N + offs, resid, mask=in_range)
        tl.store(gain_ptr + f * N + offs, gains, mask=in_range)
        tl.store(rank_ptr + f * N + offs, ranks, mask=in_range)

    @triton.jit
    def _dense_maxmin_kernel(
        sim_t_ptr,  # [M, M] float32, row i = similarity column i
        weight_ptr,  # [M] float32 importance, clamped
        maxsim_ptr,  # [M] float32 workspace, starts at -1
        out_ptr,  # [B] int64 picks in order
        M,
        B,
        BLOCK: tl.constexpr,
        INTERPRET: tl.constexpr,
        M_STATIC: tl.constexpr,
        B_STATIC: tl.constexpr,
    ):
        arange = tl.arange(0, BLOCK)
        prev = -1
        for rank in range(0, B_STATIC if INTERPRET else B):
            best = -2.0
            best_idx = M
            for start in range(0, M_STATIC if INTERPRET else M, BLOCK):
                offs = start + arange
                valid = offs < M
                ms = tl.load(maxsim_ptr + offs, mask=valid, other=0.0)
                if prev >= 0:
                    col = tl.load(
                        sim_t_ptr + prev.to(tl.int64) * M + offs, mask=valid, other=-1.0
                    )
                    # 4.0 marks picked candidates (similarities are <= 1)
                    ms = tl.where(offs == prev, 4.0, tl.maximum(ms, col))
                    tl.store(maxsim_ptr + offs, ms, mask=valid)
                w = tl.load(weight_ptr + offs, mask=valid, other=0.0)
                score = tl.where(ms > 2.0, -1.0, w * tl.maximum(1.0 - ms, 0.0))
                score = tl.where(valid, score, -3.0)
                chunk_best = tl.max(score, axis=0)
                chunk_idx = tl.min(tl.where(score == chunk_best, offs, M), axis=0)
                take = chunk_best > best  # earlier chunk wins ties, like torch.max
                best_idx = tl.where(take, chunk_idx, best_idx)
                best = tl.where(take, chunk_best, best)
            tl.store(out_ptr + rank, best_idx.to(tl.int64))
            prev = best_idx


def frame_anchors(
    video: torch.Tensor, residual_threshold: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CAE in one launch: (coverage gains, residual ratios, pivot ranks)."""
    num_frames, num_tokens, _ = video.shape
    x = video.float()
    gram = torch.bmm(x, x.transpose(1, 2))
    token_energy = x.square().sum(dim=-1)
    gram.diagonal(dim1=1, dim2=2).copy_(token_energy)
    total_energy = token_energy.sum(dim=-1).clamp_min(1e-12)
    lcol = torch.empty_like(gram)
    resid = torch.empty_like(token_energy)
    gains = torch.empty_like(token_energy)
    ranks = torch.empty(num_frames, num_tokens, dtype=torch.long, device=x.device)
    block = triton.next_power_of_2(num_tokens)
    _frame_anchors_kernel[(num_frames,)](
        gram.contiguous(), token_energy.contiguous(), total_energy.contiguous(),
        lcol, resid, gains, ranks, num_tokens, max(float(residual_threshold), 0.0),
        BLOCK_N=block, INTERPRET=_interpret(),
        N_STATIC=num_tokens if _interpret() else 1,
        num_warps=4 if block <= 512 else 8,
    )
    recon = (resid / token_energy.clamp_min(1e-12)).clamp(0.0, 1.0)
    return gains.clamp(0.0, 1.0).to(video.dtype), recon.to(video.dtype), ranks


def dense_maxmin(
    similarity: torch.Tensor, weights: torch.Tensor, budget: int
) -> torch.Tensor:
    """GCS in one launch: picked candidate ids in pick order."""
    num = similarity.shape[0]
    maxsim = torch.full((num,), -1.0, dtype=torch.float32, device=similarity.device)
    out = torch.empty(budget, dtype=torch.long, device=similarity.device)
    block = min(triton.next_power_of_2(num), 2048)
    _dense_maxmin_kernel[(1,)](
        similarity.float().transpose(0, 1).contiguous(), weights.float().contiguous(),
        maxsim, out, num, budget,
        BLOCK=block, INTERPRET=_interpret(),
        M_STATIC=num if _interpret() else 1, B_STATIC=budget if _interpret() else 1,
        num_warps=8 if block >= 1024 else 4,
    )
    return out

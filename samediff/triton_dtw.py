"""Triton kernel for batched Kamper-style DTW DP over precomputed distance mats.

Each program handles one pair. Distance matrices are (B, T, T) with padded
cells already set to a large finite value; `lengths_a` / `lengths_b` select the
valid top-left submatrix. Matches the recursion in kamperh/speech_dtw /
rustdist: cost = dist + min(match, insertion, deletion), then optional
cost / (N + M).

Rolling DP rows live in HBM scratch buffers of shape (B, T+1) so each cell is
a single load/store (O(T^2) per pair), not an O(T) SRAM scan.
"""

import torch
import triton
import triton.language as tl

# Must match the pad sentinel written into distance matrices in cuda_dtw.py.
PAD_DIST = 1.0e30
PAD_DIST_CE = tl.constexpr(1.0e30)


@triton.autotune(
    configs=[triton.Config({}, num_warps=w) for w in (1, 2, 4, 8)],
    key=["T_MAX"],
)
@triton.jit
def dtw_dp_kernel(
    dist_ptr,  # (B, T_MAX, T_MAX) f32
    lengths_a_ptr,  # (B,) i32
    lengths_b_ptr,  # (B,) i32
    prev_ptr,  # (B, T_MAX+1) f32 scratch
    cur_ptr,  # (B, T_MAX+1) f32 scratch
    out_ptr,  # (B,) f32
    stride_b,
    stride_n,
    stride_m,
    row_stride,  # T_MAX + 1
    T_MAX: tl.constexpr,
    DUR_NORMALIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    n = tl.load(lengths_a_ptr + pid)
    m = tl.load(lengths_b_ptr + pid)
    pad = PAD_DIST_CE

    prev_row = prev_ptr + pid * row_stride
    cur_row = cur_ptr + pid * row_stride
    dist_batch = dist_ptr + pid * stride_b

    # prev[:] = +inf; prev[0] = 0
    for j in range(T_MAX + 1):
        tl.store(prev_row + j, 0.0 if j == 0 else pad)

    for i in range(T_MAX):
        # Always write cur[0] = +inf (Kamper)
        tl.store(cur_row + 0, pad)
        for j in range(T_MAX):
            d = tl.load(dist_batch + i * stride_n + j * stride_m)
            match_cost = tl.load(prev_row + j)
            insertion = tl.load(prev_row + j + 1)
            deletion = tl.load(cur_row + j)
            best = tl.minimum(match_cost, tl.minimum(insertion, deletion))
            tl.store(cur_row + j + 1, d + best)

        # Commit row only if i < n; otherwise keep the last valid prev.
        for j in range(T_MAX + 1):
            v_cur = tl.load(cur_row + j)
            v_prev = tl.load(prev_row + j)
            tl.store(prev_row + j, tl.where(i < n, v_cur, v_prev))

    cost = tl.load(prev_row + m)
    if DUR_NORMALIZE:
        cost = cost / (n + m).to(tl.float32)
    tl.store(out_ptr + pid, cost)


def dtw_dp_from_dist(
    dist: torch.Tensor,
    lengths_a: torch.Tensor,
    lengths_b: torch.Tensor,
    dur_normalize: bool = True,
    scratch: dict | None = None,
) -> torch.Tensor:
    """Run Kamper DP on a batch of distance matrices.

    Args:
        dist: (B, T, T) float32 CUDA, padded cells = PAD_DIST
        lengths_a: (B,) int32/long CUDA
        lengths_b: (B,) int32/long CUDA
        dur_normalize: divide by N+M if True
        scratch: optional dict to reuse prev/cur buffers across calls

    Returns:
        (B,) float32 costs on the same device
    """
    assert dist.ndim == 3 and dist.shape[1] == dist.shape[2], (
        f"dist must be (B, T, T), got {tuple(dist.shape)}"
    )
    B, T, _ = dist.shape
    assert T <= 128, f"T_MAX={T} exceeds Triton DP limit of 128"
    assert dist.is_cuda, "dist must be a CUDA tensor"

    lengths_a = lengths_a.contiguous().to(dtype=torch.int32, device=dist.device)
    lengths_b = lengths_b.contiguous().to(dtype=torch.int32, device=dist.device)
    dist = dist.contiguous()
    out = torch.empty(B, device=dist.device, dtype=torch.float32)

    row_w = T + 1
    if scratch is not None and scratch.get("T") == T and scratch["prev"].shape[0] >= B:
        prev = scratch["prev"][:B]
        cur = scratch["cur"][:B]
    else:
        prev = torch.empty(B, row_w, device=dist.device, dtype=torch.float32)
        cur = torch.empty(B, row_w, device=dist.device, dtype=torch.float32)
        if scratch is not None:
            scratch["T"] = T
            scratch["prev"] = prev
            scratch["cur"] = cur

    dtw_dp_kernel[(B,)](
        dist,
        lengths_a,
        lengths_b,
        prev,
        cur,
        out,
        dist.stride(0),
        dist.stride(1),
        dist.stride(2),
        row_w,
        T_MAX=T,
        DUR_NORMALIZE=dur_normalize,
    )
    return out


def dtw_dp_from_dist_torch(
    dist: torch.Tensor,
    lengths_a: torch.Tensor,
    lengths_b: torch.Tensor,
    dur_normalize: bool = True,
) -> torch.Tensor:
    """Pure-PyTorch reference DP (debug / fallback). Same math as the Triton kernel."""
    B, T, _ = dist.shape
    device = dist.device
    prev = torch.full((B, T + 1), PAD_DIST, device=device, dtype=torch.float32)
    prev[:, 0] = 0.0
    cur = torch.empty_like(prev)
    la = lengths_a.to(dtype=torch.long, device=device)
    lb = lengths_b.to(dtype=torch.long, device=device)

    for i in range(T):
        cur.fill_(PAD_DIST)
        cur[:, 0] = PAD_DIST
        for j in range(T):
            best = torch.minimum(prev[:, j], torch.minimum(prev[:, j + 1], cur[:, j]))
            cur[:, j + 1] = dist[:, i, j] + best
        active = (i < la).unsqueeze(1)
        prev = torch.where(active, cur, prev)

    cost = prev.gather(1, lb.clamp(max=T).unsqueeze(1)).squeeze(1)
    if dur_normalize:
        cost = cost / (la + lb).to(torch.float32)
    return cost

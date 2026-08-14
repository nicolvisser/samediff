"""Triton kernel for batched Levenshtein DP over integer sequences.

Each program handles one pair. Sequences are (B, T) int32, padded; lengths
select the valid prefix. Match costs 0, insert/delete/substitute cost 1.
Optional normalization divides by max(N, M).
"""

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[triton.Config({}, num_warps=w) for w in (1, 2, 4, 8)],
    key=["T_MAX"],
)
@triton.jit
def edit_dp_kernel(
    seq_a_ptr,  # (B, T_MAX) i32
    seq_b_ptr,  # (B, T_MAX) i32
    lengths_a_ptr,  # (B,) i32
    lengths_b_ptr,  # (B,) i32
    prev_ptr,  # (B, T_MAX+1) f32 scratch
    cur_ptr,  # (B, T_MAX+1) f32 scratch
    out_ptr,  # (B,) f32
    stride_a_b,
    stride_a_t,
    stride_b_b,
    stride_b_t,
    row_stride,
    T_MAX: tl.constexpr,
    NORMALIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    n = tl.load(lengths_a_ptr + pid)
    m = tl.load(lengths_b_ptr + pid)

    prev_row = prev_ptr + pid * row_stride
    cur_row = cur_ptr + pid * row_stride
    a_row = seq_a_ptr + pid * stride_a_b
    b_row = seq_b_ptr + pid * stride_b_b

    # prev[j] = j
    for j in range(T_MAX + 1):
        tl.store(prev_row + j, j.to(tl.float32))

    for i in range(T_MAX):
        tl.store(cur_row + 0, (i + 1).to(tl.float32))
        ca = tl.load(a_row + i * stride_a_t)
        for j in range(T_MAX):
            cb = tl.load(b_row + j * stride_b_t)
            subst = tl.where(ca == cb, 0.0, 1.0)
            deletion = tl.load(prev_row + j + 1) + 1.0
            insertion = tl.load(cur_row + j) + 1.0
            match_cost = tl.load(prev_row + j) + subst
            best = tl.minimum(deletion, tl.minimum(insertion, match_cost))
            tl.store(cur_row + j + 1, best)

        for j in range(T_MAX + 1):
            v_cur = tl.load(cur_row + j)
            v_prev = tl.load(prev_row + j)
            tl.store(prev_row + j, tl.where(i < n, v_cur, v_prev))

    cost = tl.load(prev_row + m)
    if NORMALIZE:
        denom = tl.maximum(n, m).to(tl.float32)
        cost = tl.where(denom == 0.0, 0.0, cost / denom)
    tl.store(out_ptr + pid, cost)


def edit_dp_from_seqs(
    seq_a: torch.Tensor,
    seq_b: torch.Tensor,
    lengths_a: torch.Tensor,
    lengths_b: torch.Tensor,
    normalize: bool = True,
    scratch: dict | None = None,
) -> torch.Tensor:
    """Run Levenshtein dynamic programming on a batch of integer sequences.

    Args:
        seq_a: (B, T) int32 CUDA
        seq_b: (B, T) int32 CUDA
        lengths_a: (B,) int32/long CUDA
        lengths_b: (B,) int32/long CUDA
        normalize: divide by max(N, M) if True
        scratch: optional dict to reuse prev/cur buffers across calls

    Returns:
        (B,) float32 costs on the same device
    """
    assert seq_a.ndim == 2 and seq_a.shape == seq_b.shape, (
        f"seq_a/seq_b must be (B, T), got {tuple(seq_a.shape)} {tuple(seq_b.shape)}"
    )
    B, T = seq_a.shape
    assert T <= 128, f"T_MAX={T} exceeds Triton DP limit of 128"
    assert seq_a.is_cuda and seq_b.is_cuda, "sequences must be CUDA tensors"

    lengths_a = lengths_a.contiguous().to(dtype=torch.int32, device=seq_a.device)
    lengths_b = lengths_b.contiguous().to(dtype=torch.int32, device=seq_a.device)
    seq_a = seq_a.contiguous()
    seq_b = seq_b.contiguous()
    out = torch.empty(B, device=seq_a.device, dtype=torch.float32)

    row_w = T + 1
    if scratch is not None and scratch.get("T") == T and scratch["prev"].shape[0] >= B:
        prev = scratch["prev"][:B]
        cur = scratch["cur"][:B]
    else:
        prev = torch.empty(B, row_w, device=seq_a.device, dtype=torch.float32)
        cur = torch.empty(B, row_w, device=seq_a.device, dtype=torch.float32)
        if scratch is not None:
            scratch["T"] = T
            scratch["prev"] = prev
            scratch["cur"] = cur

    edit_dp_kernel[(B,)](
        seq_a,
        seq_b,
        lengths_a,
        lengths_b,
        prev,
        cur,
        out,
        seq_a.stride(0),
        seq_a.stride(1),
        seq_b.stride(0),
        seq_b.stride(1),
        row_w,
        T_MAX=T,
        NORMALIZE=normalize,
    )
    return out

"""CUDA batched DTW costs for same-different evaluation.

Architecture (tuned for high-D, short-T speech features):
  1. Pack tokens into a padded (N, T_max, D) bank on GPU once.
  2. For cosine: L2-normalize frames once so dist = 1 - dot.
  3. Per pair-batch: gather A/B, ``torch.bmm`` for local distances (cuBLAS),
     mask pads, then Triton Kamper DP on the (B, T, T) mats.

Numerical note: DP runs in float32; the Rust reference uses float64. Costs
agree to ~1e-4/1e-5 relative on typical speech slices.
"""

import numpy as np
import torch

from samediff.triton_dtw import PAD_DIST, dtw_dp_from_dist

VALID_METRICS = ("cosine", "euclidean", "euclidean_squared")


def cuda_padded_length(length: int) -> int:
    """Round sequence length up to a multiple of 8 for CUDA batch alignment (max 128)."""
    assert length <= 128, (
        f"token length {length} exceeds CUDA DTW limit of 128 frames; "
        "filter longer words or use backend='cpu'"
    )
    return min(128, max(8, (length + 7) // 8 * 8))


class CudaFeaturesBank:
    """Holds, all feature sequences on GPU; call ``dtw_cost_pairs`` to score many pairs at once."""

    def __init__(self, tokens: list[np.ndarray]):
        assert torch.cuda.is_available(), (
            "backend='cuda' requested but torch.cuda.is_available() is False"
        )
        assert tokens, "tokens must be non-empty"

        device = torch.device("cuda")

        lengths = [int(t.shape[0]) for t in tokens]
        dims = {int(t.shape[1]) for t in tokens}
        assert len(dims) == 1, f"all tokens must share feature dim, got {dims}"
        assert all(n > 0 for n in lengths), "tokens must have at least one frame"

        self.device = device
        self.n_tokens = len(tokens)
        self.dim = dims.pop()
        self.t_max = cuda_padded_length(max(lengths))
        self.lengths = torch.tensor(lengths, device=device, dtype=torch.int32)

        bank = torch.zeros(
            self.n_tokens, self.t_max, self.dim, device=device, dtype=torch.float32
        )
        for i, t in enumerate(tokens):
            arr = np.ascontiguousarray(t, dtype=np.float32)
            n = arr.shape[0]
            bank[i, :n] = torch.from_numpy(arr)
        self.raw = bank

        # Cosine path: unit-normalized frames (pad rows stay 0).
        norms = torch.linalg.vector_norm(bank, dim=-1, keepdim=True).clamp_min(1e-12)
        self.unit = bank / norms
        pad_mask = torch.arange(self.t_max, device=device).unsqueeze(
            0
        ) >= self.lengths.unsqueeze(1)
        self.unit = self.unit.masked_fill(pad_mask.unsqueeze(-1), 0.0)

        # Squared row norms of raw frames for euclidean metrics.
        self.sq_norms = (bank * bank).sum(dim=-1)  # (N, T)

        init_b = min(16384, self.max_safe_batch())
        row_w = self.t_max + 1
        self.dp_scratch: dict = {
            "T": self.t_max,
            "prev": torch.empty(init_b, row_w, device=device, dtype=torch.float32),
            "cur": torch.empty(init_b, row_w, device=device, dtype=torch.float32),
        }

    def __len__(self) -> int:
        return self.n_tokens

    def dtw_cost_pairs(
        self,
        pairs_i: np.ndarray | torch.Tensor | list[int],
        pairs_j: np.ndarray | torch.Tensor | list[int],
        metric: str = "cosine",
        dur_normalize: bool = True,
        batch_size: int = 16384,
        length_sort: bool = True,
    ) -> np.ndarray:
        """Compute DTW costs for many pairs; returns float64 numpy for Polars.

        ``batch_size`` is an upper limit per GPU step; the actual step size is
        ``min(batch_size, max_safe_batch())``.
        """
        assert metric in VALID_METRICS, (
            f"Unknown metric {metric!r}; expected one of {VALID_METRICS}"
        )

        idx_i = torch.as_tensor(pairs_i, device=self.device, dtype=torch.long)
        idx_j = torch.as_tensor(pairs_j, device=self.device, dtype=torch.long)
        assert idx_i.shape == idx_j.shape and idx_i.ndim == 1, (
            "pairs_i and pairs_j must be 1-D and the same length"
        )
        n = idx_i.numel()
        if n == 0:
            return np.zeros(0, dtype=np.float64)

        assert int(idx_i.max()) < self.n_tokens and int(idx_j.max()) < self.n_tokens
        assert int(idx_i.min()) >= 0 and int(idx_j.min()) >= 0

        order = None
        if length_sort and n > 1:
            la = self.lengths[idx_i]
            lb = self.lengths[idx_j]
            keys = (torch.maximum(la, lb).to(torch.int64) << 16) | (
                (la + lb).to(torch.int64)
            )
            order = torch.argsort(keys)
            idx_i = idx_i[order]
            idx_j = idx_j[order]

        out = torch.empty(n, device=self.device, dtype=torch.float32)
        bs = max(1, min(int(batch_size), self.max_safe_batch()))

        for start in range(0, n, bs):
            end = min(start + bs, n)
            costs = self.cost_batch(
                idx_i[start:end], idx_j[start:end], metric, dur_normalize
            )
            out[start:end] = costs

        if order is not None:
            inv = torch.empty_like(order)
            inv[order] = torch.arange(n, device=self.device)
            out = out[inv]

        return out.double().cpu().numpy()

    def max_safe_batch(self) -> int:
        """Upper bound on pair batch size from free VRAM and (T, D)."""
        free, _ = torch.cuda.mem_get_info(self.device)
        bytes_per = (
            2 * self.t_max * self.dim * 4
            + self.t_max * self.t_max * 4
            + 2 * (self.t_max + 1) * 4
        ) * 3
        return max(256, int(free * 0.6) // max(bytes_per, 1))

    def cost_batch(
        self,
        idx_i: torch.Tensor,
        idx_j: torch.Tensor,
        metric: str,
        dur_normalize: bool,
    ) -> torch.Tensor:
        T = self.t_max
        la = self.lengths[idx_i]
        lb = self.lengths[idx_j]

        if metric == "cosine":
            A = self.unit[idx_i]  # (B, T, D)
            Bseq = self.unit[idx_j]
            sim = torch.bmm(A, Bseq.transpose(1, 2))
            dist = 1.0 - sim
        else:
            A = self.raw[idx_i]
            Bseq = self.raw[idx_j]
            dots = torch.bmm(A, Bseq.transpose(1, 2))
            sa = self.sq_norms[idx_i].unsqueeze(2)  # (B, T, 1)
            sb = self.sq_norms[idx_j].unsqueeze(1)  # (B, 1, T)
            dist = sa + sb - 2.0 * dots
            dist = dist.clamp_min(0.0)
            if metric == "euclidean":
                dist = torch.sqrt(dist)

        ar = torch.arange(T, device=self.device)
        mask_a = ar.unsqueeze(0) >= la.unsqueeze(1)  # (B, T)
        mask_b = ar.unsqueeze(0) >= lb.unsqueeze(1)
        dist = dist.masked_fill(mask_a.unsqueeze(2), PAD_DIST)
        dist = dist.masked_fill(mask_b.unsqueeze(1), PAD_DIST)

        return dtw_dp_from_dist(
            dist, la, lb, dur_normalize=dur_normalize, scratch=self.dp_scratch
        )

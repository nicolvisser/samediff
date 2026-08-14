"""CUDA batched edit distances for discrete unit sequences.

Pack sequences into a padded (N, T_max) int32 bank once, then gather pair
batches and run Triton Levenshtein DP. Integer DP is exact in float32 for
T <= 128.
"""

import numpy as np
import torch

from samediff.triton_edit import edit_dp_from_seqs


def cuda_padded_length(length: int) -> int:
    """Round sequence length up to a multiple of 8 for CUDA batch alignment (max 128)."""
    assert length <= 128, (
        f"sequence length {length} exceeds CUDA edit-distance limit of 128; "
        "filter longer words or use backend='cpu'"
    )
    return min(128, max(8, (length + 7) // 8 * 8))


class CudaUnitsBank:
    """Holds all unit sequences on GPU; call ``edit_cost_pairs`` to score many pairs at once."""

    def __init__(self, tokens: list[np.ndarray]):
        assert torch.cuda.is_available(), (
            "backend='cuda' requested but torch.cuda.is_available() is False"
        )
        assert tokens, "tokens must be non-empty"
        device = torch.device("cuda")

        lengths = [int(t.shape[0]) for t in tokens]
        assert all(n > 0 for n in lengths), "tokens must have at least one unit"

        self.device = device
        self.n_tokens = len(tokens)
        self.t_max = cuda_padded_length(max(lengths))
        self.lengths = torch.tensor(lengths, device=device, dtype=torch.int32)

        bank = torch.zeros(self.n_tokens, self.t_max, device=device, dtype=torch.int32)
        for i, t in enumerate(tokens):
            arr = np.ascontiguousarray(t, dtype=np.int32)
            n = arr.shape[0]
            bank[i, :n] = torch.from_numpy(arr)
        self.bank = bank

        init_b = min(16384, self.max_safe_batch())
        row_w = self.t_max + 1
        self.dp_scratch: dict = {
            "T": self.t_max,
            "prev": torch.empty(init_b, row_w, device=device, dtype=torch.float32),
            "cur": torch.empty(init_b, row_w, device=device, dtype=torch.float32),
        }

    def __len__(self) -> int:
        return self.n_tokens

    def edit_cost_pairs(
        self,
        pairs_i: np.ndarray | torch.Tensor | list[int],
        pairs_j: np.ndarray | torch.Tensor | list[int],
        normalize: bool = True,
        batch_size: int = 16384,
        length_sort: bool = True,
    ) -> np.ndarray:
        """Compute edit distances for many pairs; returns float64 numpy.

        ``batch_size`` is an upper limit per GPU step; the actual step size is
        ``min(batch_size, max_safe_batch())``.
        """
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
            costs = self.cost_batch(idx_i[start:end], idx_j[start:end], normalize)
            out[start:end] = costs

        if order is not None:
            inv = torch.empty_like(order)
            inv[order] = torch.arange(n, device=self.device)
            out = out[inv]

        return out.double().cpu().numpy()

    def max_safe_batch(self) -> int:
        free, _ = torch.cuda.mem_get_info(self.device)
        bytes_per = (2 * self.t_max * 4 + 2 * (self.t_max + 1) * 4) * 3
        return max(256, int(free * 0.6) // max(bytes_per, 1))

    def cost_batch(
        self,
        idx_i: torch.Tensor,
        idx_j: torch.Tensor,
        normalize: bool,
    ) -> torch.Tensor:
        seq_a = self.bank[idx_i]
        seq_b = self.bank[idx_j]
        la = self.lengths[idx_i]
        lb = self.lengths[idx_j]
        return edit_dp_from_seqs(
            seq_a, seq_b, la, lb, normalize=normalize, scratch=self.dp_scratch
        )

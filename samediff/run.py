"""Pair enumeration and distance dispatch (CPU Rust / CUDA Triton)."""

from dataclasses import dataclass

import numpy as np
import polars as pl
from rich.progress import Progress

from samediff.setup import Tasks


@dataclass
class Results:
    """All unordered pairs of word tokens with their distances.

    Attributes:
        pairs: One row per unordered pair. Columns include ``word1``, ``word2``,
            ``row_idx1``, ``row_idx2``, ``condition``, and ``distance``. When
            speaker IDs are present, ``speaker1`` and ``speaker2`` are also
            included. ``condition`` is one of ``"SWSP"``, ``"SWDP"``,
            ``"DWSP"``, ``"DWDP"`` (C1–C4 in Carlin et al. 2011), or
            ``"SW"`` / ``"DW"`` when speakers are omitted. ``distance`` is the
            DTW cost (continuous) or normalized edit distance (discrete).
        kind: ``"continuous"`` or ``"discrete"``.
    """

    pairs: pl.DataFrame
    kind: str = "continuous"

    @property
    def swsp(self) -> pl.DataFrame:
        """Same-word, same-speaker pairs (C1)."""
        return self.pairs.filter(pl.col("condition") == "SWSP")

    @property
    def swdp(self) -> pl.DataFrame:
        """Same-word, different-speaker pairs (C2)."""
        return self.pairs.filter(pl.col("condition") == "SWDP")

    @property
    def dwsp(self) -> pl.DataFrame:
        """Different-word, same-speaker pairs (C3)."""
        return self.pairs.filter(pl.col("condition") == "DWSP")

    @property
    def dwdp(self) -> pl.DataFrame:
        """Different-word, different-speaker pairs (C4)."""
        return self.pairs.filter(pl.col("condition") == "DWDP")


def enumerate_pairs(df: pl.DataFrame) -> pl.DataFrame:
    lf = df.lazy()
    has_speaker = "speaker" in df.columns and df["speaker"].null_count() < len(df)

    pair_cols1 = [
        pl.col("#word").alias("word1"),
        pl.col("row_idx").alias("row_idx1"),
    ]
    pair_cols2 = [
        pl.col("#word").alias("word2"),
        pl.col("row_idx").alias("row_idx2"),
    ]
    if has_speaker:
        pair_cols1.insert(1, pl.col("speaker").alias("speaker1"))
        pair_cols2.insert(1, pl.col("speaker").alias("speaker2"))

    pairs = (
        lf.select(pair_cols1)
        .join(lf.select(pair_cols2), how="cross")
        .filter(pl.col("row_idx1") < pl.col("row_idx2"))
    )
    return label_conditions(pairs, has_speaker).collect(engine="streaming")


def label_conditions(pairs: pl.LazyFrame, has_speaker: bool) -> pl.LazyFrame:
    # add a "condition" column labeling each pair by word and speaker matching
    same_word = pl.col("word1") == pl.col("word2")
    if not has_speaker:
        # no speaker column, so only "SW" and "DW" conditions
        return pairs.with_columns(
            pl.when(same_word)
            .then(pl.lit("SW"))
            .otherwise(pl.lit("DW"))
            .alias("condition")
        )
    # speaker column present, so "SWSP", "SWDP", "DWSP", and "DWDP" conditions
    same_speaker = pl.col("speaker1") == pl.col("speaker2")
    return pairs.with_columns(
        pl.when(same_word & same_speaker)
        .then(pl.lit("SWSP"))
        .when(same_word & ~same_speaker)
        .then(pl.lit("SWDP"))
        .when(~same_word & same_speaker)
        .then(pl.lit("DWSP"))
        .otherwise(pl.lit("DWDP"))
        .alias("condition")
    )


def distances_cpu(
    tasks: Tasks,
    idx1: np.ndarray,
    idx2: np.ndarray,
    batch_size: int,
    metric: str,
    dur_normalize: bool,
) -> np.ndarray:
    # score pairs on the CPU

    import samediff.rustdist as rustdist

    n = len(idx1)
    distances: list[float] = []
    description = (
        "Computing DTW costs"
        if tasks.kind == "continuous"
        else "Computing edit distances"
    )
    
    if tasks.kind == "continuous":
        bank = rustdist.FeaturesBank(tasks.features)
        with Progress() as progress:
            task = progress.add_task(description, total=n)
            for i in range(0, n, batch_size):
                batch_i = idx1[i : i + batch_size].tolist()
                batch_j = idx2[i : i + batch_size].tolist()
                distances.extend(
                    bank.dtw_cost_pairs(batch_i, batch_j, metric, dur_normalize)
                )
                progress.advance(task, len(batch_i))
    else:
        bank = rustdist.UnitsBank(tasks.features)
        with Progress() as progress:
            task = progress.add_task(description, total=n)
            for i in range(0, n, batch_size):
                batch_i = idx1[i : i + batch_size].tolist()
                batch_j = idx2[i : i + batch_size].tolist()
                distances.extend(bank.edit_cost_pairs(batch_i, batch_j, True))
                progress.advance(task, len(batch_i))
    return np.asarray(distances, dtype=np.float64)


def distances_cuda(
    tasks: Tasks,
    idx1: np.ndarray,
    idx2: np.ndarray,
    batch_size: int,
    metric: str,
    dur_normalize: bool,
) -> np.ndarray:
    # score pairs on the GPU

    n = len(idx1)
    distances_arr = np.empty(n, dtype=np.float64)
    description = (
        "Computing DTW costs (cuda)"
        if tasks.kind == "continuous"
        else "Computing edit distances (cuda)"
    )

    # load all the data onto the GPU into a token bank and prepare the function to call to score pairs
    if tasks.kind == "continuous":
        from samediff.cuda_dtw import CudaFeaturesBank

        bank = CudaFeaturesBank(tasks.features)
        cost_pairs = bank.dtw_cost_pairs
        kwargs = {"metric": metric, "dur_normalize": dur_normalize, "length_sort": True}
    else:
        from samediff.cuda_edit import CudaUnitsBank

        bank = CudaUnitsBank(tasks.features)
        cost_pairs = bank.edit_cost_pairs
        kwargs = {"normalize": True, "length_sort": True}

    # score pairs in chunks and show a progress bar
    with Progress() as progress:
        task = progress.add_task(description, total=n)
        for i in range(0, n, batch_size):
            j = min(i + batch_size, n)
            distances_arr[i:j] = cost_pairs(
                idx1[i:j],
                idx2[i:j],
                batch_size=batch_size,
                **kwargs,
            )
            progress.advance(task, j - i)

    return distances_arr


def run_tasks(
    tasks: Tasks,
    batch_size: int = 16_384,
    metric: str = "cosine",
    dur_normalize: bool = True,
    backend: str = "cpu",
) -> Results:
    """Compute distances for all unordered token pairs.

    Enumerates every pair of word tokens in ``tasks``, labels each pair by
    condition (same/different word and speaker), and fills a distance column.
    Continuous features use DTW; discrete features use normalized edit
    distance.

    Args:
        tasks: Word tokens and per-token feature arrays from ``setup_tasks``.
        batch_size: Maximum pairs scored per chunk (default 16_384). Controls
            progress updates and peak memory. On CPU, each chunk has this many
            pairs. On CUDA, each GPU step processes
            ``min(batch_size, max_safe_batch())`` pairs, where
            ``max_safe_batch()`` is derived from free VRAM and the token shape.
        metric: DTW frame distance for continuous features: ``"cosine"``,
            ``"euclidean"``, or ``"euclidean_squared"``. Ignored for discrete
            features. Cosine is the usual choice for neural speech
            representations.
        dur_normalize: For continuous features, divide DTW cost by (N + M).
            Ignored for discrete features, which are always normalized by
            max(N, M).
        backend: ``"cpu"`` uses the Rust implementation. ``"cuda"`` uses PyTorch
            and Triton on a GPU (requires a CUDA-enabled PyTorch install).

    Returns:
        ``Results`` with one row per pair, labeled by condition and distance.
    """
    assert backend in ("cpu", "cuda"), (
        f"Unknown backend {backend!r}; expected 'cpu' or 'cuda'"
    )
    assert tasks.kind in ("continuous", "discrete")

    df_pairs = enumerate_pairs(tasks.df)
    idx1 = df_pairs["row_idx1"].to_numpy()
    idx2 = df_pairs["row_idx2"].to_numpy()

    if backend == "cuda":
        distances = distances_cuda(tasks, idx1, idx2, batch_size, metric, dur_normalize)
    else:
        distances = distances_cpu(tasks, idx1, idx2, batch_size, metric, dur_normalize)

    df_pairs = df_pairs.with_columns(pl.Series("distance", distances, dtype=pl.Float64))
    return Results(pairs=df_pairs, kind=tasks.kind)

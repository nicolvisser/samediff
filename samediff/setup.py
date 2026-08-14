"""Load the item file and slice per-token features (continuous or discrete)."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from rich.progress import track


@dataclass
class Tasks:
    """Word tokens with their sliced feature arrays.

    Attributes:
        df: One row per word token. Columns include ``#file``, ``onset``,
            ``offset``, ``#word``, ``path``, ``start_index``, ``end_index``,
            ``row_idx``, and optionally ``speaker``.
        features: Per-token arrays; ``features[row_idx]`` is the array for that
            row. Continuous tasks hold ``(T, D)`` float32 matrices; discrete
            tasks hold ``(T,)`` uint32 sequences.
        kind: ``"continuous"`` or ``"discrete"``.
    """

    df: pl.DataFrame
    features: list[np.ndarray]
    kind: str


def attach_feature_paths(
    df: pl.DataFrame, features_dir: str | Path, extension: str
) -> pl.DataFrame:
    features_dir = Path(features_dir)
    stems = df["#file"].unique().to_list()
    paths = {
        p.stem: str(p.absolute()) for p in sorted(features_dir.rglob(f"*{extension}"))
    }
    missing_stems = [stem for stem in stems if stem not in paths]
    assert not missing_stems, f"The following files could not be found: {missing_stems}"
    return df.with_columns(pl.col("#file").replace(paths).alias("path"))


def add_frame_indices(df: pl.DataFrame, frequency: float) -> pl.DataFrame:
    def onset_to_start_index(onset: float) -> int:
        return math.floor(onset * frequency)

    def offset_to_end_index(offset: float) -> int:
        return math.ceil(offset * frequency)

    return df.with_columns(
        [
            pl.col("onset")
            .map_elements(onset_to_start_index, return_dtype=pl.Int64)
            .alias("start_index"),
            pl.col("offset")
            .map_elements(offset_to_end_index, return_dtype=pl.Int64)
            .alias("end_index"),
        ]
    )


def infer_kind(array: np.ndarray) -> str:
    if array.ndim == 2:
        return "continuous"
    assert array.ndim == 1, f"expected 1-D or 2-D features, got {array.shape}"
    return "discrete"


def zscore_utterance(feats: np.ndarray) -> np.ndarray:
    mean = feats.mean(axis=0, keepdims=True)
    std = feats.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    return (feats - mean) / std


def collapse_repeats(units: np.ndarray) -> np.ndarray:
    if len(units) <= 1:
        return units
    keep = np.concatenate([[True], units[1:] != units[:-1]])
    return units[keep]


def prepare_utterance(raw: np.ndarray, kind: str, normalize: bool) -> np.ndarray:
    if kind == "continuous":
        feats = np.ascontiguousarray(raw, dtype=np.float32)
        if normalize:
            feats = zscore_utterance(feats)
        return feats
    assert np.issubdtype(raw.dtype, np.integer), (
        f"discrete features must be integer, got {raw.dtype}"
    )
    return np.ascontiguousarray(raw, dtype=np.uint32)


def slice_token(
    utterance: np.ndarray,
    start: int,
    end: int,
    kind: str,
    deduplicate: bool,
    word: str,
    path: str,
) -> np.ndarray:
    end = min(end, len(utterance))
    token = np.ascontiguousarray(utterance[start:end])
    assert len(token) > 0, (
        f"Empty token slice for {word} in {path} "
        f"({start}:{end}, utterance has {len(utterance)} frames)"
    )
    if kind == "discrete" and deduplicate:
        token = np.ascontiguousarray(collapse_repeats(token))
        assert len(token) > 0, f"Empty token after deduplication for {word} in {path}"
    return token


def load_token_features(
    df: pl.DataFrame,
    features_maker: Callable,
    normalize: bool,
    deduplicate: bool,
) -> tuple[list[np.ndarray], str]:
    utterance_cache: dict[str, tuple[np.ndarray, str]] = {}
    kind: str | None = None

    def load_utterance(path: str) -> tuple[np.ndarray, str]:
        nonlocal kind
        if path not in utterance_cache:
            raw = np.asarray(features_maker(path))
            this_kind = infer_kind(raw)
            if kind is None:
                kind = this_kind
            assert this_kind == kind, (
                f"mixed feature kinds: expected {kind}, got {this_kind} in {path}"
            )
            utterance_cache[path] = (prepare_utterance(raw, kind, normalize), kind)
        return utterance_cache[path]

    features: list[np.ndarray] = []
    for row in track(df.to_dicts(), description="Loading features"):
        utt, this_kind = load_utterance(row["path"])
        features.append(
            slice_token(
                utt,
                row["start_index"],
                row["end_index"],
                this_kind,
                deduplicate,
                row["#word"],
                row["path"],
            )
        )
    assert kind is not None, "no features were loaded"
    return features, kind


def setup_tasks(
    item_file_path: str | Path,
    features_dir: str | Path,
    frequency: float = 50,
    extension: str = ".npy",
    features_maker: Callable = lambda path: np.load(path),
    normalize: bool = False,
    deduplicate: bool = True,
) -> Tasks:
    """Load the item file and slice per-token feature arrays.

    Features are loaded per utterance file (full, uncropped) and sliced with
    frame indices ``floor(onset * frequency) : ceil(offset * frequency)``.
    Rows are sorted by ``#word`` before ``row_idx`` is assigned. Kind is
    inferred from array ndim: 2-D is continuous (DTW); 1-D integer is discrete
    (edit distance).

    Args:
        item_file_path: Path to the space-separated ``.item`` file.
        features_dir: Directory containing per-utterance feature files (searched
            recursively by extension).
        frequency: Frame rate used to convert onset/offset seconds to indices.
        extension: File extension to match under ``features_dir`` (e.g.
            ``".npy"`` or ``".pt"``).
        features_maker: Callable that loads a feature file given its path.
            Defaults to ``numpy.load``.
        normalize: Z-score continuous utterances per dimension before slicing.
            No effect on discrete features.
        deduplicate: Collapse consecutive repeated units on discrete token
            slices after slicing.

    Returns:
        ``Tasks`` ready for ``run_tasks``.
    """
    df = pl.read_csv(item_file_path, separator=" ")
    df = attach_feature_paths(df, features_dir, extension)
    df = add_frame_indices(df, frequency)
    df = df.sort("#word")
    df = df.with_row_index("row_idx")
    features, kind = load_token_features(df, features_maker, normalize, deduplicate)
    return Tasks(df=df, features=features, kind=kind)

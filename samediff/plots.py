"""Plots for pair-distance histograms and precision-recall curves."""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.figure import Figure

from samediff.evaluate import EvaluatedResults
from samediff.run import Results

plt.rcParams["font.family"] = "monospace"


def pr_plot_indices(*recalls: np.ndarray, max_points: int) -> np.ndarray:
    """Pick threshold indices that preserve PR curve shape.

    Most threshold steps only drop precision while recall is flat, so uniform
    index downsampling skips the corners and draws a few long chords instead of
    the true step outline. We keep recall breakpoints (and the point before
    each jump) and subsample only if that set is still too large.
    """
    n = len(recalls[0])
    idx_parts = [np.array([0, n - 1], dtype=np.int64)]
    for recall in recalls:
        if np.all(np.isnan(recall)):
            continue
        changes = np.flatnonzero(recall[1:] != recall[:-1]) + 1
        before = np.maximum(changes - 1, 0)
        idx_parts.extend([changes, before])
    idx = np.unique(np.concatenate(idx_parts))
    if len(idx) <= max_points:
        return idx
    pick = np.linspace(0, len(idx) - 1, max_points, dtype=np.int64)
    return idx[pick]


def plot_precision_vs_recall(
    evaluated_results: EvaluatedResults, max_points: int = 2000
) -> Figure:
    """Plot P_SW against the three recall definitions.

    Metrics keep the full threshold sweep; for drawing we keep recall
    breakpoints (up to ``max_points``) so the curve shape is preserved on large
    pair sets.

    Args:
        evaluated_results: Metrics from ``evaluate_results``.
        max_points: Maximum number of threshold indices used when drawing.
            Recall breakpoints are always kept.

    Returns:
        Matplotlib figure (8×8) with precision on the y-axis and recall on the
        x-axis. The figure is not closed; call ``savefig`` or ``show`` yourself.
    """
    idx = pr_plot_indices(
        evaluated_results.recall_sw,
        evaluated_results.recall_swsp,
        evaluated_results.recall_swdp,
        max_points=max_points,
    )
    precision = evaluated_results.precision[idx]
    recall_sw = evaluated_results.recall_sw[idx]
    recall_swsp = evaluated_results.recall_swsp[idx]
    recall_swdp = evaluated_results.recall_swdp[idx]

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(recall_sw, precision, label="SW", color="black")
    ax.fill_between(recall_sw, precision, alpha=0.2, color="black")
    if not np.all(np.isnan(recall_swsp)):
        ax.plot(recall_swsp, precision, label="SWSP", color="green")
        ax.fill_between(recall_swsp, precision, alpha=0.2, color="green")
    if not np.all(np.isnan(recall_swdp)):
        ax.plot(recall_swdp, precision, label="SWDP", color="red")
        ax.fill_between(recall_swdp, precision, alpha=0.2, color="red")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves")
    ax.legend(title="Recall definition", loc="lower left")
    ax.grid(True)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    return fig


def condition_histogram(
    distances: np.ndarray,
    *,
    bins: int,
    x_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    counts, edges = np.histogram(distances, bins=bins, range=(0.0, x_max), density=True)
    return counts, edges


def plot_distance_histogram(
    results: Results,
    bins: int = 80,
) -> Figure:
    """Plot per-condition distance histograms.

    Each condition is normalized to integrate to 1, so the figure shows the
    distance distribution *within* each pair type rather than the mixture over
    all pairs. That can look much more separable than the PR curve, which
    ranks every pair together and is dominated by the large different-word
    imbalance. Uses every pair (no subsampling). With speaker IDs, draws
    SWSP / SWDP / DWSP / DWDP; without speakers, draws SW / DW.

    Args:
        results: Pair distances and conditions from ``run_tasks``.
        bins: Number of histogram bins. The x-axis spans 0 to the 99.5th
            percentile of all distances (capped at the maximum observed
            distance).

    Returns:
        Matplotlib figure with per-condition density histograms.
    """
    xlabel = "DTW Cost" if results.kind == "continuous" else "Normalized Edit Distance"
    title = (
        "DTW Cost Distribution by Pair Type"
        if results.kind == "continuous"
        else "Edit Distance Distribution by Pair Type"
    )

    fig, ax = plt.subplots(figsize=(8, 4))
    all_distances = results.pairs["distance"].to_numpy()
    x_max = float(min(np.percentile(all_distances, 99.5), all_distances.max()))

    def draw(distances: np.ndarray, label: str, color: str) -> None:
        if len(distances) == 0:
            return
        counts, edges = condition_histogram(distances, bins=bins, x_max=x_max)
        ax.stairs(
            counts,
            edges,
            fill=True,
            color=color,
            alpha=0.35,
            linewidth=1.0,
            label=label,
        )

    conditions = set(results.pairs["condition"].unique().to_list())
    if conditions <= {"SW", "DW"}:
        for label, color in [("SW", "black"), ("DW", "red")]:
            distances = results.pairs.filter(pl.col("condition") == label)[
                "distance"
            ].to_numpy()
            draw(distances, label, color)
    else:
        for group, label, color in [
            (results.swsp, "SWSP", "green"),
            (results.swdp, "SWDP", "blue"),
            (results.dwsp, "DWSP", "orange"),
            (results.dwdp, "DWDP", "red"),
        ]:
            draw(group["distance"].to_numpy(), label, color)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend(title="Pair Type")
    ax.grid(True)
    fig.tight_layout()
    return fig

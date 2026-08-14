"""Same-different metrics as defined by Carlin et al. (2011)."""

import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from samediff.run import Results


@dataclass
class EvaluatedResults:
    """Same-different metrics as defined by Carlin et al. (2011).

    All curves come from a single ranking of all pairs by distance. Entry i of
    each array corresponds to declaring every pair with distance <=
    ``thresholds[i]`` as "same word". Speaker conditions only change the
    recall denominator; there is one precision curve.

    Attributes:
        precision: P_SW at each threshold (one curve over all pairs).
        recall_sw: R_SW at each threshold.
        recall_swsp: R_SWSP at each threshold; NaN when no speaker IDs or no
            SWSP pairs.
        recall_swdp: R_SWDP at each threshold; NaN when no speaker IDs or no
            SWDP pairs.
        thresholds: Distance thresholds (ascending).
        average_precision: Step-wise area under P_SW vs R_SW
            (``sklearn.metrics.average_precision_score``).
        prb_sw: Precision-recall breakeven value where P_SW crosses R_SW.
        prb_swsp: Precision-recall breakeven value where P_SW crosses R_SWSP;
            NaN when no SWSP pairs.
        prb_swdp: Precision-recall breakeven value where P_SW crosses R_SWDP;
            NaN when no SWDP pairs.
    """

    precision: np.ndarray
    recall_sw: np.ndarray
    recall_swsp: np.ndarray
    recall_swdp: np.ndarray
    thresholds: np.ndarray
    average_precision: float
    prb_sw: float
    prb_swsp: float
    prb_swdp: float

    def save_json(self, path: str | Path) -> None:
        """Write scalar metrics (AP and PRBs) to a JSON file."""
        path = Path(path)
        data = {
            "AP": self.average_precision,
            "PRB SW": self.prb_sw,
            "PRB SWSP": self.prb_swsp,
            "PRB SWDP": self.prb_swdp,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=4)


def precision_recall_breakeven(precision: np.ndarray, recall: np.ndarray) -> float:
    """The common value at which the precision and recall curves cross.

    Both arrays must be indexed by the same increasing thresholds, so that
    recall is non-decreasing. The crossing is linearly interpolated between the
    two thresholds that straddle it. If the curves touch more than once, the
    last crossing is used.
    """
    assert len(precision) == len(recall), (
        "precision and recall must have the same length"
    )

    diff = precision - recall
    (above,) = np.nonzero(diff > 0)
    if len(above) == 0:
        # precision never exceeds recall; the curves are closest at the start
        return float(0.5 * (precision[0] + recall[0]))
    k = int(above[-1])
    if k == len(diff) - 1:
        # precision still exceeds recall at the loosest threshold (degenerate)
        return float(0.5 * (precision[-1] + recall[-1]))
    alpha = diff[k] / (diff[k] - diff[k + 1])
    return float(precision[k] + alpha * (precision[k + 1] - precision[k]))


def evaluate_results(results: Results) -> EvaluatedResults:
    """Compute the same-different metrics defined by Carlin et al. (2011).

    A pair is declared "same word" when its distance is at or below a
    threshold tau. Sweeping tau over all observed distances gives, with
    N_k(tau) the number of C_k pairs at or below tau:

        P_SW(tau)   = (N_1 + N_2) / (N_1 + N_2 + N_3 + N_4)
        R_SW(tau)   = (N_1 + N_2) / (|C_1| + |C_2|)
        R_SWSP(tau) = N_1 / |C_1|
        R_SWDP(tau) = N_2 / |C_2|

    Average precision summarizes P_SW vs R_SW (step-wise AP via sklearn). The
    precision-recall breakevens are the common precision/recall values where
    P_SW crosses each of the three recall curves (linearly interpolated).

    Args:
        results: Pair distances and conditions from ``run_tasks``.

    Returns:
        Threshold curves and scalar summary metrics (AP and PRBs).
    """
    distances = results.pairs["distance"].to_numpy()
    conditions = results.pairs["condition"].to_numpy()

    is_swsp = conditions == "SWSP"
    is_swdp = conditions == "SWDP"
    is_sw = conditions == "SW"
    is_same_word = is_swsp | is_swdp | is_sw

    num_swsp = int(is_swsp.sum())
    num_swdp = int(is_swdp.sum())
    num_same_word = int(is_same_word.sum())

    assert num_same_word > 0, (
        "No same-word pairs found. Check that the .item file contains words "
        "that occur more than once."
    )
    if num_swsp == 0:
        warnings.warn(
            "No same-word same-speaker pairs; R_SWSP and PRB SWSP will be NaN."
        )
    if num_swdp == 0:
        warnings.warn(
            "No same-word different-speaker pairs; R_SWDP and PRB SWDP will be NaN."
        )

    # Rank all pairs by ascending distance and accumulate counts
    order = np.argsort(distances, kind="stable")
    sorted_distances = distances[order]
    n1 = np.cumsum(is_swsp[order])
    n2 = np.cumsum(is_swdp[order])
    n_sw = np.cumsum(is_same_word[order])
    num_retrieved = np.arange(1, len(distances) + 1)

    # Pairs with equal distance are retrieved together, so keep only the last
    # entry of each group of tied distances
    is_last_of_ties = np.append(sorted_distances[1:] != sorted_distances[:-1], True)
    thresholds = sorted_distances[is_last_of_ties]
    n1 = n1[is_last_of_ties]
    n2 = n2[is_last_of_ties]
    n_sw = n_sw[is_last_of_ties]
    num_retrieved = num_retrieved[is_last_of_ties]

    nans = np.full(len(thresholds), np.nan)
    precision = n_sw / num_retrieved
    recall_sw = n_sw / num_same_word
    recall_swsp = n1 / num_swsp if num_swsp > 0 else nans
    recall_swdp = n2 / num_swdp if num_swdp > 0 else nans

    # Lower distance means more similar, so rank by negated distance. This is
    # the standard step-wise estimator of the area under P_SW vs R_SW.
    average_precision = float(average_precision_score(is_same_word, -distances))

    prb_sw = precision_recall_breakeven(precision, recall_sw)
    prb_swsp = (
        precision_recall_breakeven(precision, recall_swsp) if num_swsp > 0 else math.nan
    )
    prb_swdp = (
        precision_recall_breakeven(precision, recall_swdp) if num_swdp > 0 else math.nan
    )

    return EvaluatedResults(
        precision=precision,
        recall_sw=recall_sw,
        recall_swsp=recall_swsp,
        recall_swdp=recall_swdp,
        thresholds=thresholds,
        average_precision=average_precision,
        prb_sw=prb_sw,
        prb_swsp=prb_swsp,
        prb_swdp=prb_swdp,
    )

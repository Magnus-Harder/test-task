"""Benchmark metrics.

All interval/point metrics are computed in natural-log space: participants submit
raw units and the evaluator takes logs (see README, "Metrics").
"""

from __future__ import annotations

import numpy as np

ALPHA = 0.1  # 90% interval
PROB_EPS = 1e-15  # clip probabilities so log(0) can't produce inf

# Metric name -> True if lower is better. MIS is the ranked metric.
METRICS: dict[str, bool] = {
    "mis": True,
    "coverage": False,  # not "higher is better" either: target is 1 - ALPHA
    "width": True,
    "gmfe": True,
    "cross_entropy": True,
}
RANK_METRIC = "mis"


def mean_interval_score(y, lower, upper, alpha: float = ALPHA) -> float:
    """Mean interval score (Gneiting & Raftery 2007) on already-logged values."""
    y, lower, upper = map(np.asarray, (y, lower, upper))
    width = upper - lower
    below = np.maximum(lower - y, 0.0)
    above = np.maximum(y - upper, 0.0)
    return float(np.mean(width + (2.0 / alpha) * (below + above)))


def coverage(y, lower, upper) -> float:
    y, lower, upper = map(np.asarray, (y, lower, upper))
    return float(np.mean((lower <= y) & (y <= upper)))


def mean_width(lower, upper) -> float:
    return float(np.mean(np.asarray(upper) - np.asarray(lower)))


def gmfe(y, pred) -> float:
    """Geometric mean fold error on already-logged values."""
    return float(np.exp(np.mean(np.abs(np.asarray(pred) - np.asarray(y)))))


def cross_entropy(z, p, eps: float = PROB_EPS) -> float:
    z = np.asarray(z, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return float(-np.mean(z * np.log(p) + (1.0 - z) * np.log(1.0 - p)))


def compute_metrics(
    target_true,
    predicted_target,
    lower_bound,
    upper_bound,
    flipflop=None,
    predicted_flipflop_prob=None,
    alpha: float = ALPHA,
) -> dict[str, float | None]:
    """Compute every benchmark metric from raw-unit arrays.

    ``cross_entropy`` is ``None`` when no flip-flop probabilities are given.
    """
    y = np.log(np.asarray(target_true, dtype=float))
    yhat = np.log(np.asarray(predicted_target, dtype=float))
    lo = np.log(np.asarray(lower_bound, dtype=float))
    hi = np.log(np.asarray(upper_bound, dtype=float))

    out: dict[str, float | None] = {
        "mis": mean_interval_score(y, lo, hi, alpha),
        "coverage": coverage(y, lo, hi),
        "width": mean_width(lo, hi),
        "gmfe": gmfe(y, yhat),
        "cross_entropy": None,
    }
    if flipflop is not None and predicted_flipflop_prob is not None:
        out["cross_entropy"] = cross_entropy(flipflop, predicted_flipflop_prob)
    return out

"""Regression Discontinuity Design (sharp RDD) via local linear regression."""

from __future__ import annotations

import numpy as np


def _local_weights(x: np.ndarray, c: float, h: float, kernel: str = "uniform") -> np.ndarray:
    u = np.abs(x - c) / h
    if kernel == "uniform":
        w = (u <= 1).astype(float)
    elif kernel == "triangular":
        w = (1 - u) * (u <= 1)
    else:
        raise ValueError(f"unknown kernel {kernel}")
    return w


def regression_discontinuity(
    running: np.ndarray,
    outcome: np.ndarray,
    cutoff: float,
    bandwidth: float,
    kernel: str = "uniform",
) -> dict:
    """Sharp RDD: estimate the discontinuity at ``cutoff``.

    Fits two local linear regressions (one each side of the cutoff) within the
    bandwidth and returns their predicted values at the cutoff; the difference
    is the treatment effect.
    """
    x = np.asarray(running, dtype=float)
    y = np.asarray(outcome, dtype=float)

    left = x < cutoff
    right = x >= cutoff

    def local_fit(mask: np.ndarray) -> float:
        xs = x[mask]
        ys = y[mask]
        w = _local_weights(xs, cutoff, bandwidth, kernel)
        if w.sum() == 0:
            return float("nan")
        X = np.vstack([np.ones_like(xs), xs - cutoff]).T
        W = np.diag(w)
        beta = np.linalg.solve(X.T @ W @ X, X.T @ W @ ys)
        return float(beta[0])  # intercept = prediction at cutoff

    y_left = local_fit(left)
    y_right = local_fit(right)
    effect = y_right - y_left

    return {
        "effect": float(effect),
        "left_pred": float(y_left),
        "right_pred": float(y_right),
        "cutoff": float(cutoff),
        "bandwidth": float(bandwidth),
        "n_left": int(left.sum()),
        "n_right": int(right.sum()),
    }

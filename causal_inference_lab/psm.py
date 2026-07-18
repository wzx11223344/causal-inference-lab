"""Propensity Score Matching (nearest-neighbour on a logistic propensity)."""

from __future__ import annotations

import numpy as np


def _logistic(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    z = X @ beta
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def _fit_propensity(X: np.ndarray, treat: np.ndarray, lr: float, iters: int) -> np.ndarray:
    n, k = X.shape
    beta = np.zeros(k)
    for _ in range(iters):
        p = _logistic(X, beta)
        g = X.T @ (p - treat) / n
        beta = beta - lr * g
    return beta


def propensity_score_match(
    X: np.ndarray,
    treat: np.ndarray,
    outcome: np.ndarray,
    k: int = 1,
    caliper: float | None = None,
    lr: float = 0.1,
    iters: int = 200,
) -> dict:
    """Estimate the average treatment effect on the treated (ATT) via 1:1 PSM.

    Fits a logistic propensity model, matches each treated unit to the nearest
    control (by propensity), and compares outcomes.
    """
    X = np.asarray(X, dtype=float)
    X = np.hstack([np.ones((X.shape[0], 1)), X])
    treat = np.asarray(treat, dtype=float)
    outcome = np.asarray(outcome, dtype=float)

    beta = _fit_propensity(X, treat, lr, iters)
    ps = _logistic(X, beta)

    treated_idx = np.where(treat == 1)[0]
    control_idx = np.where(treat == 0)[0]
    control_ps = ps[control_idx]

    matched_diffs = []
    for i in treated_idx:
        d = np.abs(control_ps - ps[i])
        if caliper is not None:
            eligible = np.where(d <= caliper)[0]
            if len(eligible) == 0:
                continue
            d = d[eligible]
            cand = control_idx[eligible]
        else:
            cand = control_idx
        j = cand[int(np.argmin(d))]
        matched_diffs.append(outcome[i] - outcome[j])

    att = float(np.mean(matched_diffs)) if matched_diffs else float("nan")
    return {
        "att": att,
        "n_treated": int(len(treated_idx)),
        "n_matched": int(len(matched_diffs)),
        "mean_propensity_treated": float(ps[treated_idx].mean()),
        "mean_propensity_control": float(control_ps.mean()),
    }

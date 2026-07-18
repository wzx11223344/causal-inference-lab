"""Difference-in-Differences estimator built from linear algebra."""

from __future__ import annotations

import numpy as np


def diff_in_diff(
    treated_pre: np.ndarray,
    treated_post: np.ndarray,
    control_pre: np.ndarray,
    control_post: np.ndarray,
) -> dict:
    """Two-way (2x2) Difference-in-Differences.

    Parameters
    ----------
    treated_pre, treated_post : array-like
        Outcome for the treated group before / after the intervention.
    control_pre, control_post : array-like
        Outcome for the control group before / after.

    Returns
    -------
    dict with keys: ``att`` (the DiD estimate), ``trend_treated``,
    ``trend_control``, group means, and standard error of the ATT.
    """
    t_pre = np.asarray(treated_pre, dtype=float)
    t_post = np.asarray(treated_post, dtype=float)
    c_pre = np.asarray(control_pre, dtype=float)
    c_post = np.asarray(control_post, dtype=float)

    y_t1, y_t0 = t_post.mean(), t_pre.mean()
    y_c1, y_c0 = c_post.mean(), c_pre.mean()

    trend_treated = y_t1 - y_t0
    trend_control = y_c1 - y_c0
    att = (y_t1 - y_t0) - (y_c1 - y_c0)

    # Variance of the ATT (sum of group variances of the within-group diffs)
    var_t = ((t_post - t_pre) - (trend_treated)).var(ddof=1) / len(t_pre)
    var_c = ((c_post - c_pre) - (trend_control)).var(ddof=1) / len(c_pre)
    se = float(np.sqrt(var_t + var_c))

    return {
        "att": float(att),
        "trend_treated": float(trend_treated),
        "trend_control": float(trend_control),
        "y_treated_pre": float(y_t0),
        "y_treated_post": float(y_t1),
        "y_control_pre": float(y_c0),
        "y_control_post": float(y_c1),
        "se": se,
    }

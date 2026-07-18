"""Two-stage least squares (2SLS) instrumental-variable estimator."""

from __future__ import annotations

import numpy as np


def _ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.solve(X.T @ X, X.T @ y)


def instrumental_variable(
    y: np.ndarray,
    X_endog: np.ndarray,
    Z: np.ndarray,
    X_exog: np.ndarray | None = None,
) -> dict:
    """2SLS IV regression: ``y = X_endog * beta + X_exog * gamma + e``.

    ``Z`` is the instrument(s) correlated with ``X_endog`` but excluded from the
    structural equation.

    Returns ``beta`` (coefficient on the endogenous regressor), ``stage1_r2``
    (fit of endog on instruments), and the full first-stage coefficients.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(X_endog, dtype=float).reshape(-1, 1)
    z = np.asarray(Z, dtype=float).reshape(-1, 1)
    n = len(y)

    if X_exog is not None:
        x1 = np.asarray(X_exog, dtype=float).reshape(n, -1)
        X_full = np.hstack([x, x1])
        Z_full = np.hstack([z, x1])
    else:
        X_full = x
        Z_full = z

    # Stage 1: regress endogenous X on instruments (+ exogenous)
    pi = _ols(np.hstack([np.ones((n, 1)), Z_full]), x.ravel())
    xhat = np.hstack([np.ones((n, 1)), Z_full]) @ pi

    # Stage 2: regress y on predicted X (coefficient on xhat is the causal effect)
    xhat_c = xhat.reshape(-1, 1)
    X2 = np.hstack([xhat_c, X_full[:, 1:]]) if X_exog is not None else xhat_c
    beta = _ols(np.hstack([np.ones((n, 1)), X2]), y)

    # Stage-1 R^2 (goodness of instrument)
    ss_res = ((x.ravel() - xhat) ** 2).sum()
    ss_tot = ((x.ravel() - x.ravel().mean()) ** 2).sum()
    stage1_r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return {
        "beta_endog": float(beta[1]),
        "coef_exog": beta[2:].tolist() if X_exog is not None else [],
        "stage1_r2": float(stage1_r2),
        "n": int(n),
    }

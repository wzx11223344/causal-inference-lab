import numpy as np

from causal_inference_lab.did import diff_in_diff
from causal_inference_lab.iv import instrumental_variable
from causal_inference_lab.rdd import regression_discontinuity
from causal_inference_lab.psm import propensity_score_match


def test_did_att_identity():
    # Treated jumps +10, control flat -> ATT = 10
    t_pre = np.array([5.0] * 50)
    t_post = np.array([15.0] * 50)
    c_pre = np.array([5.0] * 50)
    c_post = np.array([5.0] * 50)
    r = diff_in_diff(t_pre, t_post, c_pre, c_post)
    assert abs(r["att"] - 10.0) < 1e-6
    assert abs(r["trend_control"]) < 1e-9


def test_did_common_trend_zero_att():
    # Both groups trend up by 3 -> difference is 0
    t_pre = np.array([1.0] * 40); t_post = np.array([4.0] * 40)
    c_pre = np.array([2.0] * 40); c_post = np.array([5.0] * 40)
    r = diff_in_diff(t_pre, t_post, c_pre, c_post)
    assert abs(r["att"]) < 1e-6


def test_iv_recovers_known_coef():
    rng = np.random.default_rng(0)
    n = 5000
    z = rng.normal(0, 1, n)              # instrument
    x = z + rng.normal(0, 0.5, n)        # endogenous, driven by z
    y = 2.5 * x + rng.normal(0, 0.3, n)  # true beta = 2.5
    r = instrumental_variable(y, x, z)
    assert abs(r["beta_endog"] - 2.5) < 0.2
    assert r["stage1_r2"] > 0.5


def test_iv_with_exog():
    rng = np.random.default_rng(1)
    n = 5000
    z = rng.normal(0, 1, n)
    w = rng.normal(0, 1, n)
    x = z + 0.3 * w + rng.normal(0, 0.4, n)
    y = 1.8 * x + 0.7 * w + rng.normal(0, 0.3, n)
    r = instrumental_variable(y, x, z, X_exog=w)
    assert abs(r["beta_endog"] - 1.8) < 0.25


def test_rdd_detects_jump():
    rng = np.random.default_rng(2)
    n = 4000
    x = rng.uniform(-2, 2, n)
    # outcome jumps by 3 at cutoff 0; otherwise linear in x
    y = 1.0 * x + (x >= 0).astype(float) * 3.0 + rng.normal(0, 0.2, n)
    r = regression_discontinuity(x, y, cutoff=0.0, bandwidth=0.3)
    assert abs(r["effect"] - 3.0) < 0.4


def test_rdd_no_jump():
    rng = np.random.default_rng(3)
    n = 4000
    x = rng.uniform(-2, 2, n)
    y = 1.0 * x + rng.normal(0, 0.2, n)   # continuous, no jump
    r = regression_discontinuity(x, y, cutoff=0.0, bandwidth=0.3)
    assert abs(r["effect"]) < 0.4


def test_psm_recovers_att():
    rng = np.random.default_rng(4)
    n = 4000
    X = rng.normal(0, 1, (n, 1))
    # treatment strongly determined by X
    ps = 1 / (1 + np.exp(-X.ravel()))
    treat = (rng.uniform(0, 1, n) < ps).astype(float)
    # treated get +2 outcome, independent of X otherwise
    y = 0.5 * X.ravel() + 2.0 * treat + rng.normal(0, 0.3, n)
    r = propensity_score_match(X, treat, y, k=1)
    assert abs(r["att"] - 2.0) < 0.4
    assert r["n_matched"] > 0
    # propensity should be balanced-ish: treated mean > control mean (selection)
    assert r["mean_propensity_treated"] > r["mean_propensity_control"]

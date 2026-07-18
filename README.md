# causal-inference-lab

[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)](tests/)

Four classic causal estimators, implemented **from scratch** in NumPy — no
statsmodels, no linearmodels. Each estimator is validated against a known
ground-truth in the test suite, so you can read the math *and* trust the number.

```
                causal-inference-lab
        ┌────────────┬──────────┬──────────┬──────────┐
        │    DID     │    IV    │   RDD    │   PSM    │
        └────────────┴──────────┴──────────┴──────────┘
              │            │          │           │
          2x2 diff   2SLS     local    logistic   ATT on
          in diffs  (endo-   linear   propensity  treated
                     geneous) regression matching
```

## Estimators

| Estimator | Identifier | Identifies | Key assumption |
|-----------|------------|------------|----------------|
| Difference-in-Differences | `diff_in_diff` | ATT with treated/control × pre/post | **Parallel trends** |
| Instrumental Variables | `instrumental_variable` | Causal effect w/ endogenous regressor | **Exogeneity & relevance** of Z |
| Regression Discontinuity | `regression_discontinuity` | Effect at a cutoff | **Continuity** of potential outcomes |
| Propensity Score Matching | `propensity_score_match` | ATT via nearest-neighbour match | **Conditional independence** |

## Install

```bash
pip install -r requirements.txt
```

## Usage

```python
import numpy as np
from causal_inference_lab import diff_in_diff, instrumental_variable
from causal_inference_lab import regression_discontinuity, propensity_score_match

# --- DiD ---
r = diff_in_diff(treated_pre, treated_post, control_pre, control_post)
print(r["att"], "+/-", r["se"])

# --- IV (2SLS) ---
r = instrumental_variable(y, X_endog, Z)          # Z correlates with X_endog
print(r["beta_endog"], "stage1 R^2 =", r["stage1_r2"])

# --- RDD ---
r = regression_discontinuity(running, outcome, cutoff=0.0, bandwidth=0.3)
print("discontinuity =", r["effect"])

# --- PSM ---
r = propensity_score_match(X, treatment, outcome, k=1, caliper=0.05)
print("ATT =", r["att"], "matched", r["n_matched"])
```

## Verified identities (in `tests/`)

- DiD: treated +10 / control flat ⇒ `att == 10`; common trend ⇒ `att == 0`
- IV: `y = 2.5·x + ε` with `x = z + noise` recovers `β ≈ 2.5`, `stage1_r2 > 0.5`
- RDD: outcome jumps +3 at cutoff ⇒ `effect ≈ 3`; continuous ⇒ `effect ≈ 0`
- PSM: treated +2 outcome ⇒ `att ≈ 2`, propensity higher for treated

## Project layout

```
causal-inference-lab/
├── causal_inference_lab/
│   ├── __init__.py
│   ├── did.py      # 2x2 difference-in-differences
│   ├── iv.py       # two-stage least squares
│   ├── rdd.py      # sharp RDD (local linear regression)
│   └── psm.py      # logistic propensity + nearest-neighbour match
├── tests/test_causal.py
├── conftest.py
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

## License

MIT © wzx11223344

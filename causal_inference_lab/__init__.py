"""causal-inference-lab: from-scratch causal estimators (DID, IV, RDD, PSM)."""

__version__ = "0.1.0"

from .did import diff_in_diff
from .iv import instrumental_variable
from .rdd import regression_discontinuity
from .psm import propensity_score_match

__all__ = [
    "diff_in_diff",
    "instrumental_variable",
    "regression_discontinuity",
    "propensity_score_match",
]

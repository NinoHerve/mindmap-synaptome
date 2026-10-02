"""
Statistics on plain arrays: hypothesis tests, effect sizes, bootstrap
confidence intervals, multiple-comparison correction, and effective sample
size. Everything here works without a `Study`.
"""

from .bootstrap import bootstrap_ci
from .correction import CORRECTION_METHODS, correct_pvalues
from .effect_sizes import (
    cles,
    cohens_d,
    cohens_dz,
    epsilon_squared,
    eta_squared,
    hedges_g,
    kendalls_w,
    partial_eta_squared_rm,
    rank_biserial,
)
from .ess import effective_sample_size
from .hypothesis import (
    StatResult,
    independent_test,
    normality,
    omnibus_independent,
    omnibus_paired,
    paired_test,
)

__all__ = [
    "CORRECTION_METHODS",
    "StatResult",
    "bootstrap_ci",
    "cles",
    "cohens_d",
    "cohens_dz",
    "correct_pvalues",
    "effective_sample_size",
    "epsilon_squared",
    "eta_squared",
    "hedges_g",
    "independent_test",
    "kendalls_w",
    "normality",
    "omnibus_independent",
    "omnibus_paired",
    "paired_test",
    "partial_eta_squared_rm",
    "rank_biserial",
]

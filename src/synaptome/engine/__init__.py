"""
Array maths: hypothesis tests, estimators and effect sizes, analytic and bootstrap confidence
intervals, multiple-comparison correction, effective sample size and cluster permutation, all on plain
NumPy arrays. Everything here works without a `Study`.
"""

from .bootstrap import (
    BOOTSTRAP_INTERVALS,
    bootstrap_bias,
    bootstrap_ci,
    bootstrap_draws,
    bootstrap_interval,
    bootstrap_pvalue,
    jackknife_acceleration,
    jackknife_values,
)
from .cluster import ClusterStatResult, cluster_permutation
from .correction import CORRECTION_METHODS, correct_pvalues
from .effect_sizes import (
    ZERO_METHODS,
    cles,
    cohens_d,
    cohens_dz,
    epsilon_squared,
    eta_squared,
    hedges_g,
    hedges_gz,
    hodges_lehmann,
    kendalls_w,
    mean_diff,
    odds_ratio,
    partial_eta_squared_rm,
    prop_diff,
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
from .intervals import (
    binomial_median_interval,
    mann_whitney_interval,
    newcombe_interval,
    odds_ratio_interval,
    signed_rank_interval,
    t_interval,
    welch_interval,
    wilson_interval,
)

__all__ = [
    "BOOTSTRAP_INTERVALS",
    "CORRECTION_METHODS",
    "ZERO_METHODS",
    "ClusterStatResult",
    "StatResult",
    "binomial_median_interval",
    "bootstrap_bias",
    "bootstrap_ci",
    "bootstrap_draws",
    "bootstrap_interval",
    "bootstrap_pvalue",
    "cles",
    "cluster_permutation",
    "cohens_d",
    "cohens_dz",
    "correct_pvalues",
    "effective_sample_size",
    "epsilon_squared",
    "eta_squared",
    "hedges_g",
    "hedges_gz",
    "hodges_lehmann",
    "independent_test",
    "jackknife_acceleration",
    "jackknife_values",
    "kendalls_w",
    "mann_whitney_interval",
    "mean_diff",
    "newcombe_interval",
    "normality",
    "odds_ratio",
    "odds_ratio_interval",
    "omnibus_independent",
    "omnibus_paired",
    "paired_test",
    "partial_eta_squared_rm",
    "prop_diff",
    "rank_biserial",
    "signed_rank_interval",
    "t_interval",
    "welch_interval",
    "wilson_interval",
]

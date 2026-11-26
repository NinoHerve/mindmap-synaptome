"""
1-D cluster permutation test, paired (sign flips) and independent (label shuffles).

Compares two conditions along an ordered coordinate (time, SNR, distance) without one test per
coordinate: neighbouring coordinates whose t statistic passes a threshold form clusters, and each
cluster's mass is judged against the largest mass that permuted data produce (Maris & Oostenveld, 2007).
This controls the family-wise error rate over the whole coordinate axis.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

__all__ = ["ClusterStatResult", "cluster_permutation"]

TAILS = (-1, 0, 1)


@dataclass(frozen=True, eq=False)
class ClusterStatResult:
    """
    Outcome of one cluster permutation test.

    Attributes
    ----------
    t_obs: np.ndarray of shape (n_coords,)
        Observed t statistic at each coordinate (paired: one-sample t of the differences; independent:
        Student t). Positive means the first sample is larger.

    clusters: tuple[tuple[int, int], ...]
        `(start, stop)` index ranges (stop excluded) of the clusters found, in coordinate order.

    masses: np.ndarray
        Each cluster's mass, the sum of its t values (signed).

    p_values: np.ndarray
        Each cluster's p-value against the permutation distribution of the largest mass.

    threshold: float
        Cluster-forming threshold on `|t|` (or on `t` / `-t` for one tail).

    null: np.ndarray of shape (n_permutations,)
        Largest cluster mass of each permutation (0 when a permutation forms no cluster).

    n_permutations: int
        Permutations actually used.

    exact: bool
        True when every sign flip / relabelling was enumerated, which makes the p-values exact.

    paired: bool

    tail: int
        0 (two-sided), 1 (first sample larger) or -1 (first sample smaller).

    n: int
        Units used (after dropping rows with a NaN).

    group_sizes: tuple[int, int] | None
        Independent only: units in each sample.
    """

    t_obs: np.ndarray
    clusters: tuple[tuple[int, int], ...]
    masses: np.ndarray
    p_values: np.ndarray
    threshold: float
    null: np.ndarray
    n_permutations: int
    exact: bool
    paired: bool
    tail: int
    n: int
    group_sizes: tuple[int, int] | None = None


def _complete_rows(a: np.ndarray) -> np.ndarray:
    return a[~np.isnan(a).any(axis=1)]


def _as_2d(a: ArrayLike, name: str) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    if a.ndim != 2:
        raise ValueError(f"`{name}` must be 2-D (n_units, n_coords), got shape {a.shape}.")
    return a


def _safe_t(mean: np.ndarray, se: np.ndarray) -> np.ndarray:
    """`mean / se`, with ±inf for a nonzero mean without spread and 0 for no difference at all."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t = mean / se
        no_spread = np.where(mean != 0, np.sign(mean) * np.inf, 0.0)
    return np.where(se > 0, t, no_spread).astype(float)


def _paired_t(d: np.ndarray) -> np.ndarray:
    """One-sample t of each column of every stack in `d` (shape (..., n, n_coords))."""
    n = d.shape[-2]
    mean = d.mean(axis=-2)
    sd = d.std(axis=-2, ddof=1)
    return _safe_t(mean, sd / np.sqrt(n))


def _student_t(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Student t (pooled variance) of each column of `a` vs `b`."""
    n_a, n_b = a.shape[0], b.shape[0]
    ss = (n_a - 1) * a.var(axis=0, ddof=1) if n_a > 1 else 0.0
    ss = ss + ((n_b - 1) * b.var(axis=0, ddof=1) if n_b > 1 else 0.0)
    pooled = np.sqrt(ss / (n_a + n_b - 2))
    return _safe_t(a.mean(axis=0) - b.mean(axis=0), pooled * np.sqrt(1 / n_a + 1 / n_b))


def _find_clusters(t: np.ndarray, threshold: float, tail: int) -> list[tuple[int, int, float]]:
    """Contiguous runs of same-sign supra-threshold coordinates, as `(start, stop, mass)`."""
    signs = [1, -1] if tail == 0 else [tail]
    out = []
    for sign in signs:
        above = sign * t > threshold
        edges = np.diff(np.concatenate([[0], above.astype(int), [0]]))
        for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
            out.append((int(start), int(stop), float(t[start:stop].sum())))
    return sorted(out)


def _max_mass(t: np.ndarray, threshold: float, tail: int) -> float:
    masses = [mass for _, _, mass in _find_clusters(t, threshold, tail)]
    if not masses:
        return 0.0
    return float(max(abs(m) for m in masses) if tail == 0 else max(tail * m for m in masses))


def cluster_permutation(
    x: ArrayLike,
    y: ArrayLike,
    paired: bool = True,
    n_permutations: int = 1000,
    cluster_alpha: float = 0.05,
    tail: int = 0,
    seed: int | np.random.Generator | None = None,
) -> ClusterStatResult:
    """
    Cluster permutation test of `x` vs `y` along an ordered coordinate (the columns).

    Parameters
    ----------
    x, y: array-like of shape (n_units, n_coords)
        One row per unit, one column per coordinate, columns in their true order. Paired: the same
        units in the same row order. Independent: any number of rows each. Rows with a NaN are
        dropped (as whole pairs when paired).

    paired: bool, optional
        True (default): t of the differences `x - y`, null by random sign flips of each unit's
        difference curve. False: Student t between the samples, null by shuffling the sample labels.

    n_permutations: int, optional
        Number of random permutations (default 1000). When the number of distinct sign flips
        (`2^n`) or relabellings (`C(n_a + n_b, n_a)`) is no larger, all of them are enumerated and the
        p-values are exact.

    cluster_alpha: float, optional
        Sets the cluster-forming threshold: the t quantile at `1 - cluster_alpha / 2` (two-sided) or
        `1 - cluster_alpha` (one tail), with `n - 1` (paired) or `n_a + n_b - 2` degrees of freedom.
        Not the significance level of the clusters.

    tail: int, optional
        0 (default, two-sided), 1 (clusters where `x > y`) or -1 (`x < y`).

    seed: int | np.random.Generator, optional
        For reproducible permutations.

    Returns
    -------
    ClusterStatResult

    !!! note "Technical details"
        A cluster's p-value is the share of permutations whose largest cluster mass (in absolute value
        for two-sided tests) reaches the cluster's mass, with the observed labelling counted once:
        `(#{null >= mass} + 1) / (N + 1)` for random permutations, and `#{null >= mass} / N` when
        enumerating (the identity is then among the N). A coordinate without spread and a nonzero mean
        difference gets `t = ±inf`.
    """
    x, y = _as_2d(x, "x"), _as_2d(y, "y")
    if x.shape[1] != y.shape[1]:
        raise ValueError(
            f"`x` and `y` must have the same number of coordinates, got {x.shape[1]} and {y.shape[1]}."
        )
    if tail not in TAILS:
        raise ValueError(f"Unknown tail {tail!r}. Choose from {list(TAILS)}.")
    if not 0 < cluster_alpha < 1:
        raise ValueError(f"`cluster_alpha` must be in (0, 1), got {cluster_alpha}.")
    if n_permutations < 1:
        raise ValueError(f"`n_permutations` must be at least 1, got {n_permutations}.")
    rng = np.random.default_rng(seed)
    q = 1 - cluster_alpha / 2 if tail == 0 else 1 - cluster_alpha

    if paired:
        if x.shape != y.shape:
            raise ValueError(f"Paired samples must have the same shape, got {x.shape} and {y.shape}.")
        d = _complete_rows(x - y)
        n = d.shape[0]
        if n < 2:
            raise ValueError(f"A paired cluster test needs at least 2 complete units, got {n}.")
        threshold = float(stats.t.ppf(q, n - 1))
        t_obs = _paired_t(d)
        exact = 2**n <= n_permutations
        if exact:
            flips = ((np.arange(2**n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        else:
            flips = rng.choice([-1, 1], size=(n_permutations, n))
        t_null = _paired_t(flips[:, :, None] * d[None, :, :])
        null = np.array([_max_mass(t, threshold, tail) for t in t_null])
        group_sizes = None
    else:
        a, b = _complete_rows(x), _complete_rows(y)
        n_a, n_b = a.shape[0], b.shape[0]
        n = n_a + n_b
        if n_a < 1 or n_b < 1 or n < 3:
            raise ValueError(
                f"An independent cluster test needs at least 1 complete unit per sample and 3 in total, "
                f"got {n_a} and {n_b}."
            )
        threshold = float(stats.t.ppf(q, n - 2))
        t_obs = _student_t(a, b)
        pooled = np.vstack([a, b])
        exact = math.comb(n, n_a) <= n_permutations
        if exact:
            splits = [np.array(c) for c in itertools.combinations(range(n), n_a)]
        else:
            splits = [rng.permutation(n)[:n_a] for _ in range(n_permutations)]
        null = np.empty(len(splits))
        for i, idx in enumerate(splits):
            in_a = np.zeros(n, dtype=bool)
            in_a[idx] = True
            null[i] = _max_mass(_student_t(pooled[in_a], pooled[~in_a]), threshold, tail)
        group_sizes = (n_a, n_b)

    found = _find_clusters(t_obs, threshold, tail)
    masses = np.array([mass for _, _, mass in found], dtype=float)
    stat = np.abs(masses) if tail == 0 else tail * masses
    hits = (null[None, :] >= stat[:, None]).sum(axis=1)
    p_values = hits / null.size if exact else (hits + 1) / (null.size + 1)
    return ClusterStatResult(
        t_obs=t_obs,
        clusters=tuple((start, stop) for start, stop, _ in found),
        masses=masses,
        p_values=np.asarray(p_values, dtype=float),
        threshold=threshold,
        null=null,
        n_permutations=int(null.size),
        exact=bool(exact),
        paired=paired,
        tail=tail,
        n=int(n),
        group_sizes=group_sizes,
    )

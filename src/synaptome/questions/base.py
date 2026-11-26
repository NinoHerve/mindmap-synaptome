"""
`Question`: what is compared on which data (DESIGN.md 5). A question holds roles and no numbers; it
resolves its design and analysis table from the study on first use, and serializes to be recorded.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

import pandas as pd

from .._utils import is_arraylike, json_safe
from ..study.protocol import QUESTION_STATUSES
from ..study.reduce import parse_reduce
from .design import Design
from .fingerprint import data_key
from .resolve import Resolved, pair_table, resolve

if TYPE_CHECKING:
    from ..study import Study

__all__ = ["STATUSES", "Question", "question_from_dict"]

STATUSES = QUESTION_STATUSES
_KINDS: dict[str, type[Question]] = {}


class Question:
    """
    A question asked of a study. Create one with `study.compare`, `study.compare_along` or
    `study.distribution`, not directly.

    A question is read-only. Its `design`, `data` and `data_key` are resolved from the study on first
    access and then kept: if the study changes afterwards, ask the question again
    (`study.question(q.to_dict())`).

    Parameters
    ----------
    study: Study

    outcome: str
        The variable compared.

    subset: dict, optional
        Filters applied first. Keys: a dimension of the outcome (coordinates), a level at or above the
        outcome's (unit ids), or a scalar variable at or above it (units whose value is among these). Values:
        one value, a list, or `slice(low, high)` (inclusive), also written `{"between": [low, high]}`.

    reduce: dict, optional
        Reductions of dimensions and levels the question doesn't use, e.g. `{"source": "median"}` or
        `{"trial": "mean"}` (see `synaptome.study.reduce`). Never guessed: a dimension with several
        coordinates or a level below the unit left unreduced is an error.

    unit: str, optional
        The unit of independence: a level (default: the outcome's level, or the level its reductions lead
        to), or an ordered dimension of the outcome to pair on its coordinates within one unit.

    title: str, optional
        Short label; default built from the roles.

    description: str, optional
        The interpretation, in words.

    status: str, optional
        `"exploratory"` (default), `"primary"` or `"secondary"`.

    specified_at: datetime, optional
        When the question was asked (default: now, UTC).
    """

    kind: ClassVar[str] = "question"
    _role_names: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self,
        study: Study,
        outcome: str,
        *,
        subset: Mapping[str, Any] | None = None,
        reduce: Mapping[str, Any] | None = None,
        unit: str | None = None,
        title: str | None = None,
        description: str = "",
        status: str = "exploratory",
        specified_at: dt.datetime | str | None = None,
        **roles: Any,
    ) -> None:
        study.variables[outcome]  # raises with the list of variables
        if status not in STATUSES:
            raise ValueError(f"Unknown status {status!r}. Choose from {list(STATUSES)}.")
        if title is not None and (not isinstance(title, str) or not title.strip()):
            raise ValueError("`title` must be a non-empty string.")
        if not isinstance(description, str):
            raise TypeError("`description` must be a string.")
        parse_reduce(reduce)
        values = {
            "study": study,
            "outcome": outcome,
            "subset": _normalize_subset(subset),
            "reduce": _normalize_reduce(reduce),
            "unit": unit,
            "description": description,
            "status": status,
            "specified_at": _to_datetime(specified_at),
            **self._check_roles(study, outcome, **roles),
            "_resolved": None,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "title", title if title is not None else self._default_title())

    # -- kind-specific hooks -------------------------------------------------------------------

    def _check_roles(self, study: Study, outcome: str, **roles: Any) -> dict:
        unknown = sorted(set(roles) - set(self._role_names))
        if unknown:
            raise TypeError(f"{type(self).__name__} got unexpected role(s) {unknown}.")
        return {name: roles.get(name) for name in self._role_names}

    def _roles(self) -> dict:
        return {name: getattr(self, name) for name in self._role_names}

    def _default_title(self) -> str:
        text = self.outcome
        by = getattr(self, "by", None)
        if by is not None:
            text += f" by {by}"
        along = getattr(self, "along", None)
        if along is not None:
            text += f" along {along}"
        if self.subset:
            text += " (" + ", ".join(f"{k}={_show(v)}" for k, v in self.subset.items()) + ")"
        return text

    # -- immutability ------------------------------------------------------------------------------

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(
            f"Questions are read-only: ask a new one (e.g. study.compare(...)) instead of setting {name!r}."
        )

    # -- resolution --------------------------------------------------------------------------------

    def _resolve(self) -> Resolved:
        """Resolves the question on its study, ignoring the kept result."""
        return resolve(
            self.study,
            self.kind,
            self.outcome,
            subset=self.subset,
            reduce=self.reduce,
            unit=self.unit,
            **self._resolve_roles(),
        )

    def _resolve_roles(self) -> dict:
        return self._roles()

    def _resolved_once(self) -> Resolved:
        if self._resolved is None:
            object.__setattr__(self, "_resolved", self._resolve())
        return self._resolved

    @property
    def design(self) -> Design:
        """What is compared: paired or independent, groups, pairs, unit, n (see `Design`)."""
        return self._resolved_once().design

    @property
    def data(self) -> pd.DataFrame:
        """
        The analysis table: unit id columns, the factor `by`, the `along` coordinate (if any) and the
        outcome; one row per observed value, after `subset` and `reduce`. A copy: changing it changes
        nothing.
        """
        return self._resolved_once().table.copy()

    @property
    def data_key(self) -> str:
        """Fingerprint of `data` and of the definitions it was read from (see `fingerprint.data_key`)."""
        resolved = self._resolved_once()
        return data_key(resolved.table, resolved.definitions)

    def pair_data(self, a: Any, b: Any) -> pd.DataFrame:
        """
        The complete cases of the pair `a - b`. Paired designs: one row per unit with both values, in
        columns `a` and `b` (with `along`: one row per unit and coordinate, keeping units observed in both
        groups at every coordinate). Independent designs: the rows of the two groups, in long form (with
        `along`, of the units observed at every coordinate).
        """
        return pair_table(self._resolved_once(), a, b)

    # -- answers -----------------------------------------------------------------------------------

    def estimate(
        self,
        name: str,
        ci: str | None = "analytic",
        confidence: float = 0.95,
        n_boot: int = 2000,
        seed: int | None = 0,
        interval: str = "bca",
        replicates: str | bool | None = None,
        assume_independent: bool = False,
    ):
        """
        How large? Computes estimator `name` (see `synaptome.estimates.ESTIMATORS`) per group or per pair,
        with a confidence interval. Refuses an estimator the design doesn't suit, naming those that do.

        Parameters
        ----------
        name: str
            Per group: `mean`, `median`, `proportion`. Per pair (`a - b`): `mean_diff`, `hodges_lehmann`,
            `prop_diff`, `odds_ratio`, `cohens_d`, `hedges_g`, `cohens_dz`, `hedges_gz`, `rank_biserial`,
            `cles`.

        ci: str | None, optional
            `"analytic"` (default; an error names the alternative when the estimator has none),
            `"bootstrap"`, or None (the estimate alone).

        confidence: float, optional
            Coverage of the interval (default 0.95).

        n_boot: int, optional
            Bootstrap resamples (default 2000).

        seed: int, optional
            Bootstrap seed (default 0, so the same call gives the same interval); recorded in the result.

        interval: str, optional
            Bootstrap interval: `"bca"` (default), `"percentile"` or `"basic"`.

        replicates: str | bool, optional
            Upstream bootstrap draws to read instead of resampling: default, the outcome's replicate
            variable if it has exactly one; a name picks one; False resamples.

        assume_independent: bool, optional
            Only with an ordered unit (`unit="time"`): treat the positions as independent observations,
            allowing every interval (default False: only `mean` / `mean_diff`, which use the effective
            sample size, and no bootstrap). Recorded in the result.

        Returns
        -------
        EstimateResult
        """
        from ..results.estimate import run_estimate

        return run_estimate(
            self,
            name,
            ci=ci,
            confidence=confidence,
            n_boot=n_boot,
            seed=seed,
            interval=interval,
            replicates=replicates,
            assume_independent=assume_independent,
        )

    def test(
        self,
        name: str,
        alternative: str = "two-sided",
        offset: float | None = None,
        effect_sizes: str | tuple[str, ...] | list[str] | None = None,
        correction: str | None = None,
        alpha: float = 0.05,
        assume_independent: bool = False,
        **params: Any,
    ):
        """
        Is there a difference? Runs test `name` (see `synaptome.hypotheses.TESTS`) with effect sizes and
        corrected p values. Refuses a test the design doesn't suit, naming those that do.

        Parameters
        ----------
        name: str
            Two groups, once per pair of the question on its own complete cases: paired `wilcoxon`,
            `paired_ttest`, `ttest_ess` (ordered unit), `mcnemar` (binary); independent `mannwhitneyu`,
            `ttest`, `welch`; either `bootstrap`. All groups at once (omnibus): paired `friedman` (3+),
            `rm_anova`; independent `kruskal`, `anova`. Curves (`compare_along`): `cluster_permutation`.
            Normality (`distribution` per group; `compare`: per pair of differences when paired, per
            group when independent): `shapiro`, `normaltest`.

        alternative: str, optional
            `"two-sided"` (default), `"greater"` (H1: `a - b > offset`) or `"less"`. Pairwise and cluster
            tests only.

        offset: float, optional
            The difference tested against (default 0; for `bootstrap`, the estimator's null: 0, 0.5 for
            CLES, 1 for an odds ratio). `offset=0.1, alternative="greater"`: does `a` beat `b` by more
            than 0.1? Effect sizes always describe the raw difference; only the p value moves.

        effect_sizes: str | sequence of str, optional
            Pair (or, for omnibus tests, omnibus) estimators to report, each with its analytic interval when
            it has one (coverage `1 - alpha`). Default: the test's own (`wilcoxon`: rank-biserial and
            Hodges-Lehmann; t-tests: mean difference and Hedges' g / gz; `mcnemar`: odds ratio; `friedman`:
            Kendall's W; `rm_anova`: partial eta-squared; `kruskal`: epsilon-squared; `anova`:
            eta-squared), those the design allows. `()`: none. They equal `q.estimate(name)`.

        correction: str, optional
            Across the result's rows: `"holm"`, `"bonferroni"`, `"fdr_bh"`, `"fdr_by"`, `"none"`. Default:
            `"holm"` (nothing changes with one row), `"none"` for normality tests (a diagnostic); cluster
            tests pool every cluster (`result.correct(family="pair")` for one p per pair). Across several
            results: `synaptome.correct`.

        alpha: float, optional
            Threshold of `significant` (default 0.05).

        assume_independent: bool, optional
            Only with an ordered unit (`unit="time"`): treat the positions as independent observations.
            Refused by default, since serially correlated observations make p values too small; recorded
            in the result. `ttest_ess` needs no override.

        **params:
            Test parameters: `zero_method` (`wilcoxon`: `"wilcox"`, `"pratt"`, `"zsplit"`); `estimator`
            (default `"mean_diff"`), `n_boot`, `seed`, `interval`, `replicates` (`bootstrap`, as in
            `estimate`); `n_permutations` (1000), `cluster_alpha` (0.05, sets the cluster-forming
            threshold), `seed` (0) (`cluster_permutation`).

        Returns
        -------
        PairwiseResult | OmnibusResult | ClusterResult | NormalityResult
        """
        from ..results.run import run_test

        return run_test(
            self,
            name,
            alternative=alternative,
            offset=offset,
            effect_sizes=effect_sizes,
            correction=correction,
            alpha=alpha,
            assume_independent=assume_independent,
            **params,
        )

    def describe(self):
        """
        Summary statistics of the outcome, per group (and per `along` coordinate), from `q.data`: `n`,
        `missing`, `mean`, `sd`, `median`, `q1`, `q3`, `min`, `max` for interval or ratio values; no mean
        or SD for ordinal ones; `proportion` for binary ones.

        Returns
        -------
        DescribeResult
        """
        from ..results.describe import run_describe

        return run_describe(self)

    # -- serialization -----------------------------------------------------------------------------

    def to_dict(self) -> dict:
        """The question as JSON-safe data (no values), to record it. Rebuild with `study.question(spec)`."""
        out = {
            "kind": self.kind,
            "title": self.title,
            "description": self.description,
            "outcome": self.outcome,
            "subset": {k: _encode_value(v) for k, v in self.subset.items()},
            "reduce": {k: list(v) if isinstance(v, tuple) else v for k, v in self.reduce.items()},
            "unit": self.unit,
            "status": self.status,
            "specified_at": self.specified_at.isoformat(),
        }
        out.update({k: _encode_value(v) for k, v in self._roles().items()})
        return _json_clean(out)

    @classmethod
    def from_dict(cls, spec: Mapping, study: Study) -> Question:
        """Rebuilds a question from `to_dict` output on `study`."""
        return question_from_dict(spec, study)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _KINDS[cls.kind] = cls

    def __repr__(self) -> str:
        parts = [repr(self.outcome)]
        for name, value in self._roles().items():
            if value is not None:
                parts.append(f"{name}={value!r}")
        if self.subset:
            parts.append(f"subset={self.subset!r}")
        if self.reduce:
            parts.append(f"reduce={self.reduce!r}")
        if self.unit is not None:
            parts.append(f"unit={self.unit!r}")
        return f"{type(self).__name__}({', '.join(parts)}) -- {self.title!r}"


def question_from_dict(spec: Mapping, study: Study) -> Question:
    """Rebuilds a question of any kind from `Question.to_dict` output, on `study`."""
    spec = dict(spec)
    kind = spec.pop("kind", None)
    if kind not in _KINDS:
        raise ValueError(f"Unknown question kind {kind!r}. Known kinds: {sorted(_KINDS)}.")
    cls = _KINDS[kind]
    spec["subset"] = {k: _decode_value(v) for k, v in (spec.get("subset") or {}).items()}
    spec["reduce"] = {
        k: tuple(v) if isinstance(v, list) else v for k, v in (spec.get("reduce") or {}).items()
    }
    for name in cls._role_names:
        if name in spec:
            spec[name] = _decode_role(name, spec[name])
    outcome = spec.pop("outcome")
    return cls(study, outcome, **spec)


# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------


def _normalize_subset(subset: Mapping[str, Any] | None) -> dict:
    if subset is None:
        return {}
    if not isinstance(subset, Mapping):
        raise TypeError("`subset` must be a dict, e.g. {'sensors': 'eeg'}.")
    return {str(k): _decode_value(v) for k, v in subset.items()}


def _normalize_reduce(reduce: Mapping[str, Any] | None) -> dict:
    return {k: tuple(v) if isinstance(v, list) else v for k, v in (reduce or {}).items()}


def _decode_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        if set(value) != {"between"} or len(value["between"]) != 2:
            raise ValueError(f"A range in `subset` is written {{'between': [low, high]}}, got {value!r}.")
        return slice(*value["between"])
    if isinstance(value, slice):
        if value.step is not None:
            raise ValueError("Coordinate slices can't have a step.")
        return value
    if is_arraylike(value):
        return [json_safe(v) for v in value]
    return json_safe(value)


def _encode_value(value: Any) -> Any:
    if isinstance(value, slice):
        return {"between": [value.start, value.stop]}
    if isinstance(value, tuple):
        return [_encode_value(v) for v in value]
    return value


def _decode_role(name: str, value: Any) -> Any:
    if name == "pairs" and value is not None:
        return [tuple(p) for p in value]
    return value


def _json_clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _json_clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_clean(v) for v in value]
    return json_safe(value)


def _to_datetime(value: dt.datetime | str | None) -> dt.datetime:
    if value is None:
        return dt.datetime.now(dt.timezone.utc)
    if isinstance(value, str):
        value = dt.datetime.fromisoformat(value)
    if not isinstance(value, dt.datetime):
        raise TypeError(f"`specified_at` must be a datetime or an ISO string, got {value!r}.")
    if value.tzinfo is None:
        value = value.replace(tzinfo=dt.timezone.utc)
    return value


def _show(value: Any) -> str:
    if isinstance(value, slice):
        return f"{value.start}..{value.stop}"
    if isinstance(value, list):
        return "/".join(str(v) for v in value)
    return str(value)

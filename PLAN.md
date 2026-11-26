# synaptome — implementation plan

Built from `DESIGN.md` (the source of truth for the model and API). synaptome is independent of mindmap:
mindmap's `metric` module (`/home/nino/Code/mindmap/mindmap/metric`, `core/stats.py`) is reference code only.

Order: from the lowest layer to the most superficial, each step resting only on finished ones
(engine → study → datasets → questions → estimates → tests → protocol → plots → docs).

How to run a step, test it and document it: see `CLAUDE.md`. Every step ends with `ruff`, `pytest` and the
tutorials green, its **Tests** covered and its **Tutorial** work done.

## Package layout (target)

```
src/synaptome/
├── __init__.py              # Study, concat, load, peek, __version__
├── _utils.py
├── engine/                  # array maths (was stats/)
│   ├── hypothesis.py, effect_sizes.py, intervals.py, bootstrap.py, correction.py, ess.py, cluster.py
├── study/                   # info, protocol, units, variables, values, attachments, reduce, study
├── io/                      # _atomic, syn
├── datasets/                # toy studies with planted effects
├── questions/
│   ├── base.py              # Question, common fields, to_dict/from_dict, lazy design/data
│   ├── resolve.py           # subset → reduce → design → analysis table
│   ├── design.py            # Design (read-only description) + requirement checks
│   ├── fingerprint.py       # data_key
│   ├── compare.py, compare_along.py, distribution.py
├── estimates/               # registry.py, run.py
├── hypotheses/              # registry.py, run.py
├── results/                 # base.py, pairwise.py, omnibus.py, cluster.py, normality.py, describe.py, estimate.py
└── plot/                    # accessor.py, figure.py, _data.py, _draw.py, style.py
```

## Tutorials

| Notebook | Created in | Extended in |
|---|---|---|
| `00_setup` | 8 | whenever installation changes (PyPI release in 16) |
| `01_quickstart` | 6b | 10, 12a, 14b (always the shortest path to a first result) |
| `02_units_and_variables` | 6b | 8 (replicate variables) |
| `03_adding_values` | 6b | — |
| `04_selecting_and_reshaping` | 6b | 8 (`table(reduce=...)`) |
| `05_save_and_share` | 6b | 13 (pre-specified questions in `.syn`) |
| `06_array_statistics` | 7 | — (the engine, usable without a study) |
| `07_toy_studies` | 9 | — |
| `08_questions` | 10 | 11, 12a |
| `09_estimates` | 11 | — |
| `10_tests_and_corrections` | 12a | 12b (omnibus) |
| `11_comparing_along_a_dimension` | 12b | 14 |
| `12_preregistration` | 13 | — |
| `13_plotting` | 14a | 14b (result views) |

## Done

- [x] 0. Scaffolding: pyproject, ruff, pytest, CI (3.10–3.13)
- [x] 1. Array statistics: paired / independent / omnibus / normality tests, effect sizes, bootstrap CIs,
      correction, effective sample size
- [x] 2. Study shell: `StudyInfo`, `Person`, `Protocol`
- [x] 3. Units and hierarchy: levels as a DAG, shorthand parser, unit id tables, path resolution
- [x] 4. Variables: `Dim`, `Variable`, `VariableDictionary`, inference, strict validation
- [x] 5. Values: `add`, `add_units`, views (`to_df`, `table`, `describe`), `select`/`drop`/`copy`/`rename`/`concat`
- [x] 6. Storage: `.syn` folder / zip, atomic save, partial load, `peek`, attachments

## Steps

### 6b. Tutorial backfill
- [x] `tutorials/` folder, `tutorials/README.md`, `ipykernel` in the dev extra if `nbmake` needs it
- [x] Notebooks 01–05 for what steps 2–6 built (study, units, variables, values, views, save/load)
- **Tests:** the five notebooks run under `pytest --nbmake tutorials`; CI already runs them.
- **Tutorial:** 01–05 created.

### 7. Engine (array layer)
- [x] Rename `stats/` → `engine/` (imports, tests, ARCHITECTURE.md)
- [x] Tests: `offset` on paired / independent tests; Wilcoxon `zero_method`; exact McNemar
- [x] Estimators as functions: `mean_diff`, `hodges_lehmann`, `hedges_gz`, `prop_diff`, `odds_ratio`
      (one signature per family: one-sample, paired, independent)
- [x] `intervals.py`: analytic CIs — t (with optional n_eff), signed-rank (HL), Mann–Whitney (HL),
      exact binomial (median), Wilson (proportion), Newcombe (paired proportion difference), odds ratio
- [x] `bootstrap.py`: draws for any estimator (paired / independent), percentile / basic / BCa intervals,
      bootstrap p-value consistent with the interval, bias diagnostics (`bias`, `se`, `bias_se_ratio`, `z0`),
      jackknife acceleration from given values; accept pre-computed draws
- [x] `cluster.py`: 1-D cluster permutation, paired (sign flips) and independent (label shuffles)
- Reference: mindmap `core/stats.py` (`paired_test`, `estimate`, `bootstrap_*`), `analysis/stats.py`
- **Tests:** offset tests against SciPy on shifted data; `zero_method` against `scipy.stats.wilcoxon`;
  McNemar against the exact binomial; each analytic interval against a textbook or R value; coverage of
  intervals on simulated data (`slow`); bootstrap p < alpha exactly when the interval excludes the null;
  basic = reflected percentile; cluster permutation by exact enumeration on tiny inputs and on a planted
  effect; existing `test_stats_*` files renamed `test_engine_*`.
- **Tutorial:** create `06_array_statistics` (tests, estimators with intervals, bootstrap, correction on
  plain arrays).

### 8. Study additions
- [x] `Dim.kind` (`None` | `"replicate"` | `"jackknife"`) and `Variable.replicates_of`, with validation
      (same level and dims as the replicated variable + one replicate dimension); round-trip in `.syn`
- [x] Join a variable through the hierarchy for an analysis table (`by` at a higher or crossed level),
      reusing `UnitHierarchy.path`
- [x] `study/reduce.py`: reducers (`mean`, `median`, `sum`, `count`, `slope`, `auc`, `first`, `last`, `at`)
      over dimensions and unit levels; `table(..., reduce=...)` for array variables (moved from step 5)
- **Tests:** replicate validation errors (wrong level, missing or extra dims, unknown `replicates_of`);
  `.syn` round trip with replicates; joins on nested and crossed hierarchies, several paths raise; each
  reducer on ragged coordinates and NaN; `slope`/`auc` against NumPy.
- **Tutorial:** extend `02` (replicate variables) and `04` (`table(reduce=...)`).

### 9. Toy studies (`synaptome.datasets`)
- [x] One generator per study type in DESIGN §13 with planted effects: case-control, crossover,
      longitudinal two groups, simulation benchmark (with replicate variable), timepoint pairing,
      repeated trials, crossed subjects × stimuli
- [x] A method-comparison study shaped like the mindmap-bem manuscript (TODO.md): one level (`subject`),
      every factor a dimension (`method` incl. a baseline, `sensors`), a ragged per-subject `source`
      dimension, an ordered `depth_bin` dimension, one method missing for some subjects, a bool validity
      variable; an effect planted in some `sensors` strata and not in others
- [x] Seeded, documented (planted effects listed in each docstring), small by default, size parameters
- [x] Scale check at the manuscript's size (~2 M values, ragged `source`): `add` (per subject and in one
      batch), `to_df(reduce={"source": "median"})`, `save`, `load`; fix any hot spot, record timings in
      ARCHITECTURE.md
- **Tests:** each generator is deterministic for a seed, valid (definitions, units), and saves/loads;
  planted means and differences recovered within tolerance by plain pandas; one `slow` test at the
  manuscript's size.
- **Tutorial:** create `07_toy_studies`; switch notebooks 01–06 to toy data where it simplifies them.

### 10. Questions
- [x] `Question` base: `title`, `description`, `outcome`, `subset`, `reduce`, `unit`, `status`,
      `specified_at`; `to_dict` / `from_dict`; `study.question(spec)`
- [x] `resolve.py`: subset → reduce → paired/independent from where `by` lives → analysis table with
      per-pair complete cases; ordered-dimension units
- [x] `Design` + guard rails (DESIGN §5.4): pseudo-replication, unknown groups, `along` checks
- [x] `Dim.scale` (DESIGN §4.3): default from coordinates, `.syn` round trip; reducers and questions read
      it (`slope` / `auc` need interval, `first` / `last` / `along` / `unit=<dim>` ordinal or above)
- [x] `fingerprint.py`: `data_key` of the resolved table + definitions (`study.verify` is in step 11)
- [x] `Compare` (`by`, `reference` / `pairs`, `higher_is_better`), `CompareAlong` (`along`), `Distribution`
- [x] Entry points `study.compare`, `study.compare_along`, `study.distribution`
- [x] Manuscript case (TODO.md P0): `compare(outcome, by=<dim>, reference=..., subset={"sensors": "eeg"},
      reduce={"source": "median"}, higher_is_better=False)` on the method-comparison toy study, with
      per-pair complete cases (a method missing for some subjects)
- **Tests:** design detection on every toy study (paired vs independent as DESIGN §13 says); analysis
  table equals a hand-built pandas table; per-pair complete cases; each guard rail raises; `data_key`
  unchanged by row order or unrelated variables, changed by any value or definition it read;
  `to_dict`/`from_dict` round trip rebuilds the same data; per-pair n on the method-comparison study
  (all subjects vs the baseline, fewer vs the method with gaps).
- **Tutorial:** create `08_questions`; extend `01_quickstart` with a first question.

### 11. Estimates and results base
- [x] `results/base.py`: question, method + settings, table, `data_key`, `computed_at`, versions, `elapsed`,
      `repr`, `save` / `load` (`.synr`)
- [x] `estimates/registry.py`: one entry per estimator (`requires`, analytic interval or none)
- [x] `estimates/run.py`: `q.estimate(name, ci=..., confidence=..., n_boot=..., seed=..., interval=...,
      replicates=...)` → `EstimateResult` (per group or per pair), registered replicates read through the
      question
- [x] `EstimateResult.vs()`; `study.verify(result)` (moved from step 10: re-resolves the question
      without its memo and compares `data_key`)
- **Tests:** every estimator equals the engine on the question's table; design-incompatible estimators
  raise; replicate draws used when present; `vs()` orientation (sign, CI bounds swapped, CLES 1−x, OR 1/x);
  `verify` true on unchanged data, false after `add(..., overwrite=True)`; result save/load round trip.
- **Tutorial:** create `09_estimates`; extend `08_questions` (one question, several estimates).

### 12a. Two-group tests, corrections, formatted tables
Step 12 was split on 2026-11-26 (DESIGN §14): 12a carries the manuscript's P0.
- [x] `hypotheses/registry.py`: the two-group tests of DESIGN §6 (`wilcoxon`, `paired_ttest`, `ttest_ess`,
      `mcnemar`, `mannwhitneyu`, `ttest`, `welch`, `bootstrap`): `answers`, designs, scales, `params`,
      default `effect_sizes`, `result`
- [x] `hypotheses/run.py`: `q.test(name, alternative=, offset=, effect_sizes=, correction="holm",
      alpha=0.05, assume_independent=False, **params)`; requirement checks with clear errors; effect sizes
      through `estimates/` (shared checks in `estimates/requirements.py`)
- [x] Serial correlation (replaces the planned warning): ordered unit refused with the measured effective
      sample size, `ttest_ess` allowed, recorded override `assume_independent=True` (tests and estimates)
- [x] `PairwiseResult` (`correct`, `vs`, `differences`, `draws`); extra tables (`draws`) in `.synr`
- [x] Correction across several results (TODO.md P0): `syn.correct([r_eeg, r_mag, r_grad], "holm")`
- [x] Formatted tables (TODO.md P0): `to_frame(pretty=True)` / `to_markdown()` for `PairwiseResult` and
      `EstimateResult`: rounded statistics, APA p values, "estimate [CI]", n per row, a note on the method
- [x] Per-design estimator scales: paired `rank_biserial` needs an interval scale, like `wilcoxon`
- Reference: mindmap `metric/results.py` (`PairwiseResult.vs`), `metric/stat.py`
- **Tests:** each test equals the engine on the question's pair data; incompatible test / effect size
  combinations raise; ordered-unit refusal and override; a test's effect size equals the standalone
  estimate; bootstrap p agrees with its interval; `correct` matches `engine.correct_pvalues` and leaves
  the original untouched; a family across results equals `engine.correct_pvalues` on the pooled
  p values (manuscript case: Holm over EEG / MAG / GRAD); planted toy effects found, nulls not;
  formatted tables on hand-checked numbers (rounding, `< .001`, CI brackets).
- **Tutorial:** create `10_tests_and_corrections`; extend `01` (first test) and `08` (one question,
  several tests).

### 12b. Omnibus, cluster, normality, describe
- [x] Omnibus effect sizes in `estimates/` (moved from step 11): `eta_squared`, `partial_eta_squared`,
      `epsilon_squared`, `kendalls_w` (bootstrap or no interval)
- [x] Registry entries: `friedman`, `rm_anova`, `kruskal`, `anova` (3+ groups); `cluster_permutation`
      (`CompareAlong`); `shapiro`, `normaltest` (`Distribution`, and `Compare`: per pair of differences
      when paired)
- [x] `OmnibusResult`, `NormalityResult`, `DescribeResult` (`q.describe()`), `ClusterResult`
      (`correct(family=)`, `verdict()`, `curve()`, `null()`, `vs()`); formatted tables for each
- Reference: mindmap `metric/results.py` (`ClusterResult.correct`), `metric/stat.py`
- **Tests:** each test equals the engine on the question's table; cluster families; planted curve effect
  found in `longitudinal` (only in the planted weeks), paired cluster on `simulation_benchmark`; omnibus
  effect sizes against the engine; describe against pandas.
- **Tutorial:** create `11_comparing_along_a_dimension`; extend `10` (omnibus, normality, describe).

### 13. Protocol and storage of questions
Time-sensitive (TODO.md P3): the manuscript's "before data" timing needs this before its metrics run.
It depends only on step 10, so it may move ahead of 11–12.
- [x] `protocol.add_question(q, status=...)`, `protocol.questions[title]` rebuilt on the study; logged
      amendments (`replace=True` / `remove_question`, with a reason)
- [x] `.syn`: `questions/<title>.json`; format version bump (2); round-trip tests
- [x] Timing report on results (`before data` / `after data` / `not pre-specified` / `unknown`), from the
      registration time and a new per-variable `first_added_at`
- **Tests:** questions survive save/load and give the same `data_key`; duplicate titles raise; older
  format still loads; timing "before data" when the question precedes the values, "after data" otherwise.
- **Tutorial:** create `12_preregistration`; extend `05_save_and_share`.

### 14a. Plot infrastructure and data views
Step 14 was split on 2026-11-26 (DESIGN §14): 14a = `Plot`, style, data views; 14b = result views.
- [x] `figure.py` (`Plot`), `style.py` (font size, stable group → colour mapping), `_draw.py`, `_data.py`
- [x] Data views: box, violin, bar, point, strip, line, scatter, distribution, histogram; `violin` /
      `strip` of a per-source variable pooled over units, or one value per unit (`unit=`);
      `scatter(pair=(a, b), identity=True)`
- [x] New data views (TODO.md P1–P2): `ecdf(var, hue=..., subset=..., per_unit=...)`, pooled or per unit
      with a median curve; `agreement(var, by=..., reference=...)` (Bland–Altman: bias, 95% limits)
- [x] seaborn dropped from the runtime dependencies
- **Tests:** every view runs on toy data and returns a `Plot` whose `data` / `points` hold the numbers drawn;
  Bland–Altman against a hand computation; ECDF against `numpy` sorting; `ci` equals `q.estimate`;
  colours stable across figures and subsets; three image baselines with `pytest-mpl` (`pytest --mpl`).
- **Tutorial:** create `13_plotting`.

### 14b. Result views
- [x] Result views: comparison (paired: one point per unit per group, lines joining a unit's points;
      significance brackets), differences, along (cluster bars), estimate, normality (incl. Q–Q), omnibus;
      `annotate=`; verification before drawing (refuse a stale result); `result.plot()`
- [x] `estimate` forest plot of several results in one figure, one row per result × pair, labelled by
      question title (TODO.md P1)
- Reference: mindmap `metric/plot.py` (`group_comparison`, `paired_differences`, `cluster_permutation`,
  `estimate`), `_draw.py` (`brackets`, `cluster_spans`), `_plotdata.py` (annotations)
- **Tests:** every result view runs on toy results; result views refuse a stale result; brackets only on
  significant pairs; annotation text against the result table; forest rows per result × pair.
- **Tutorial:** extend `13_plotting`; add figures to `01`, `10` and `11`.

### 15. Docs
- [x] README quickstart (level 0 in 10 lines)
- [x] mkdocs site: concepts (layers, units vs dimensions, questions vs results), API reference, tutorials
      rendered with `mkdocs-jupyter` (executed at build); GitHub Pages deploy workflow
- [x] ARCHITECTURE.md full review, CHANGELOG, CONTRIBUTING
- [x] Every public name documented (`tests/unit/test_public_api.py`); notebook links rewritten on the site
- **Tests:** `mkdocs build --strict` passes.
- **Tutorial:** full read-through of 01–13 for consistency.

### 16. Release
- [ ] v0.1.0 on PyPI (trusted publishing via GitHub Actions)

## Later (optional)
- One-sample tests and estimates (TODO.md Later): Wilcoxon signed-rank and t against a value, with HL /
  mean and CI (the engine has the pieces; needs a question kind or `Compare` against a constant)
- `mcnemar` is in step 12a's registry (DESIGN §6); TODO.md's binary paired example is its test case

See DESIGN §15: `Associate` (correlation, OLS), mixed models, custom registry entries, locking
pre-specified questions, measurement kinds, power simulation, Frictionless export.

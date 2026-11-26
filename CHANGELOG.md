# Changelog

All notable changes to synaptome. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

The first release (0.1.0) is being prepared. The package is distributed as `mindmap-synaptome` (part of the
mindmap collection) and imported as `synaptome`; `.syn` and `.synr` files keep their `synaptome` format tags.

### Added

- **Study**: units in a hierarchy of levels, nested or crossed (`"site > subject"`, `"trial < subject *
  stimulus"`); a data dictionary of variables with dtype, scale, dimensions, measurement unit and replicate
  variables; inference from the first values, strict validation afterwards; values at one address each;
  identity, protocol and attachments.
- **Views and manipulation**: `to_df` (joins up the hierarchy, named reductions), `table`, `describe`, `select`,
  `drop`, `rename`, `copy`, `concat`.
- **Storage**: `.syn` files (a zip or folder of Parquet and JSON, format 2), `peek`, partial `load`, atomic saves.
- **Toy studies** (`synaptome.datasets`): eight seeded generators with planted effects, real and null.
- **Questions**: `compare`, `compare_along`, `distribution`; the design read from where factors live; complete
  cases per pair; guard rails against pseudo-replication and unreduced data; `data_key` fingerprints;
  `study.question`, `study.verify`.
- **Estimates**: per group, per pair and omnibus estimators with analytic or seeded bootstrap intervals, upstream
  replicate draws, refusals naming what fits.
- **Tests**: Wilcoxon, paired t, t with the effective sample size, McNemar, Mann–Whitney, Student, Welch, bootstrap;
  Friedman, repeated-measures ANOVA, Kruskal–Wallis, ANOVA; cluster permutation along a dimension; Shapiro–Wilk and
  D'Agostino–Pearson; `alternative` and `offset`; default effect sizes; serial-correlation guard rail with a
  recorded `assume_independent` override.
- **Results**: plain values with their question, settings, `data_key`, times and versions; `vs()`, `correct()`,
  `syn.correct` across results, `differences()`, `draws()`, cluster `verdict()` and `curve()`; formatted tables
  (`to_frame(pretty=True)`, `to_markdown()`); `.synr` files; `describe()`.
- **Pre-registration**: questions registered in the protocol, logged amendments, result timing ("before data",
  "after data", "not pre-specified").
- **Plots**: data views (box, violin, bar, point, strip, line, scatter, distribution, histogram, ECDF,
  Bland–Altman) that pool and say so; result views (comparison with brackets, differences, along with clusters,
  forest of estimates, normality, omnibus) that refuse a stale result; `result.plot()`; stable colours.
- **Array statistics** (`synaptome.engine`): the tests, estimators, intervals, bootstrap, corrections, effective
  sample size and cluster permutation on plain NumPy arrays.
- Fourteen tutorials and a documentation site.

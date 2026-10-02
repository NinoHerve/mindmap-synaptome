# synaptome — implementation plan

Built from `DESIGN.md` (the source of truth for the model and API). synaptome is independent of mindmap:
mindmap's `metric` module was only used as reference code.

## Package layout

```
src/synaptome/
├── __init__.py              # Study, Analysis, load, peek, __version__
├── _utils.py                # json/filter helpers                                   (done)
├── study/
│   ├── study.py             # Study: the container, add/to_df/table/describe, select/copy/concat
│   ├── info.py              # StudyInfo, Person
│   ├── protocol.py          # Protocol (arms, criteria, schedule text, planned n, planned analyses)
│   ├── units.py             # Level, UnitHierarchy, shorthand parser ("a > b", "t < s * x"), id tables
│   ├── variables.py         # Dim, Variable, VariableDictionary, inference + validation
│   ├── values.py            # per-variable value store (long tables), addressing, joins up the hierarchy
│   └── attachments.py       # embedded files / path + checksum references
├── analysis/
│   ├── analysis.py          # Analysis specification (serializable), reduce
│   ├── resolve.py           # roles -> data: subset, reduce, paths through the hierarchy, paired vs independent
│   ├── methods/             # built-in registry: describe, normality, compare, compare_along, correlate, regress
│   ├── result.py            # Result, staleness, timing (specified before/after data)
│   └── fingerprint.py
├── stats/                   # array-level engine                                     (done)
│   ├── hypothesis.py, effect_sizes.py, bootstrap.py, correction.py, ess.py
│   ├── cluster.py           # 1-D cluster permutation, paired and independent (own implementation)
│   └── regression.py        # OLS with SEs, t, p, R², standardized betas
├── plot/                    # draws values and Results (matplotlib/seaborn)
├── io/
│   ├── _atomic.py           # atomic_replace                                         (done)
│   └── syn.py               # .syn folder / zip: manifest, study.json, Parquet tables, results
└── datasets/                # toy studies, one per study type in DESIGN §6
```

Rule for every step: tests with it, `pytest` + `ruff` green before moving on.

## Steps

### 0. Scaffolding — done
- [x] pyproject (hatchling, src layout), ruff, pytest, MIT license, CI (3.10–3.13)

### 1. Array statistics engine — done
- [x] hypothesis tests: paired (wilcoxon, ttest, ttest_ess), independent (mannwhitneyu, ttest, welch),
      normality, omnibus paired (friedman, rm_anova) and independent (kruskal, anova), `alternative=`
- [x] effect sizes (d, g, dz, rank-biserial, CLES, W, eta², partial eta², epsilon²), bootstrap CIs
- [x] multiple-comparison correction (none, bonferroni, holm, BH, BY), effective sample size
- [x] `atomic_replace`, JSON / filter helpers

### 2. Study shell: identity and protocol — done
- [x] `StudyInfo` (+ `Person`) and `Protocol` as dataclasses with validation and `to_dict` / `from_dict`
- [x] `Study(title, ...)` holding `info`, `protocol`, `units`, `variables`, empty value store, `analyses`,
      `results`, `attachments`; `__repr__`

### 3. Units and hierarchy — done
- [x] `Level` (name, parents, description); hierarchy as a DAG (several parents = crossing); cycle check
- [x] Shorthand parser: `"site > subject > session"`, `"trial < subject * stimulus"`
- [x] Unit id tables: ids as given, may repeat under different parents; internal unique key from the
      parent path; lookups both ways (unit → parents / ancestors, parent → children)
- [x] `units.add_units(level, df)`: ids + parent ids (attribute columns: `study.add_units`, step 5)
- [x] Path resolution between levels (exactly one path → resolved, several → error naming them)

### 4. Variables (data dictionary) — done
- [x] `Dim` and `Variable` (all fields of DESIGN §3.4, `allowed` split into `categories` + `range`),
      `VariableDictionary` (checks levels exist; no name clashes between levels, variables and dimensions)
- [x] Inference from first values (dtype; scale only when unambiguous), marked `inferred`
- [x] Strict validation of values (dtype, category, range) and of dimensions, errors naming the problem
      (unknown units and showing inferred definitions happen in `study.add`, step 5)

### 5. Values — done
- [x] `study.add(name, data, ...)`: long DataFrame input (unit id columns, dim columns, value column) and
      array input for one unit (`study.add("erp", arr, subject="s01", trial=3, time=t)`); definitions
      inferred on first values with one `InferenceNotice`; strict validation afterwards; rolled back on error
- [x] `study.add_units(level, df)`: ids + parent ids; extra columns stored as scalar variables at that level
- [x] Units created by the first data of a level; afterwards unknown ids raise (`create_units=True` to allow)
- [x] Explicit missing values; replace requires `overwrite=True`; `added_at` per variable; definition
      changes re-checked against stored values
- [x] Views: `to_df(variable, with_=[...] | True)` joining variables from the same level or above;
      `table(level)` wide, one row per unit (scalar variables); `describe()`
- [x] Manipulation (each returns a new study): `select` / `drop` (variables, units, `where`, coordinates),
      `copy`, `rename` (variables, dimensions), `syn.concat` (compatible studies)
- [ ] Moved to step 8: `table(..., reduce=...)` for array variables and variables below the level

### 6. Storage: `.syn`
- [ ] Writer/reader for the layout in DESIGN §4 (manifest, study.json, units/*.parquet,
      values/*.parquet with the definition in the Parquet metadata, analyses, results, attachments)
- [ ] Folder or zip chosen by suffix; `load(path, variables=[...])` partial; `peek` reads the manifest only
- [ ] Atomic save (write elsewhere, swap in), `overwrite` protection
- [ ] Round-trip tests (all dtypes, NaN, ragged coords, crossed levels, repeated ids, unicode names, empty
      study) + "opens with plain `pandas.read_parquet`" test

### 7. Toy studies (`synaptome.datasets`)
- [ ] One generator per study type, with planted effects as ground truth: case-control, crossover,
      longitudinal two groups, repeated trials (ERP-like), crossed subjects × stimuli, simulation benchmark
- [ ] Seeded and documented; used by every later test and tutorial

### 8. Analyses and results
- [ ] `Analysis` specification (DESIGN §3.7), JSON round-trip, validation against the study's dictionary
- [ ] Resolution: subset → reduce (dimensions and unit levels) → the analysis table; paired vs independent
      from where the exposure lives; covariates joined through the hierarchy
- [ ] Data fingerprint of exactly the values read; `Result` (DESIGN §3.8) with staleness and the
      specified-before/after-data report; latest result only; reuse when the fingerprint is unchanged
- [ ] `study.run(name)`, `protocol.add_analysis`, shortcuts that record exploratory analyses

### 9. Methods
- [ ] `describe`, `normality`
- [ ] `compare`: 2 or k levels, paired or independent, parametric or not; effect sizes + bootstrap CIs;
      correction across pairs
- [ ] `stats/cluster.py` + `compare_along`: 1-D cluster permutation, paired (sign flips) and independent
      (label shuffles); checked by exact enumeration on tiny cases and on planted toy effects
- [ ] `stats/regression.py` + `regress`, `correlate`: OLS with dummy coding, CIs, standardized betas;
      checked against the analytic solution and against `compare` for one binary predictor

### 10. Plots
- [ ] Style: theme, stable level → colour mapping across figures
- [ ] Values: distributions per group (box / violin / points), paired lines, curves with mean ± CI,
      scatter with fit, heatmap
- [ ] Results: significance annotations, significant clusters shaded, forest plot of effect sizes,
      regression coefficients
- [ ] Every function returns `(fig, ax)` and accepts `ax=`; smoke tests + a few image baselines

### 11. Docs and tutorials
- [ ] README quickstart (level 0 in 10 lines)
- [ ] Tutorials, each on a toy study: 01 quickstart, 02 units & variables, 03 adding and validating values,
      04 selecting and reshaping, 05 save & share, 06 analyses & results, 07 comparing along a dimension,
      08 regression, 09 plotting
- [ ] mkdocs site: concepts (the nine components, units vs dimensions, roles on analyses), API reference
- [ ] CHANGELOG, CONTRIBUTING

### 12. Release
- [ ] v0.1.0 on PyPI (trusted publishing via GitHub Actions)

## Later (optional)
- Custom analysis methods by importable dotted path or registered by name
- Lock on pre-specified analyses once results exist (recorded explicit unlock)
- Storing rendered figures in results
- Measurement kinds: matrices (pairwise), predictions (y_true / y_pred), events
- Mixed models (statsmodels as an optional extra), e.g. for crossed subjects × stimuli
- Frictionless `datapackage.json` export for data deposits

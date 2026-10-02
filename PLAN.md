# synaptome — package plan

Goal: re-implement the ideas of `mindmap.metric.MetricSuite` (+ its stats/plot
accessors and typed results) as a standalone, dependency-light package, generalized
beyond EEG source-imaging studies. synaptome is fully independent of mindmap: no
import, no dependency, no compatibility layer. mindmap is only used as reference code.

## 1. What we are extracting

| mindmap source | Lines | What it does | External deps it pulls in |
|---|---|---|---|
| `metric/base.py` | 661 | `MetricSuite`: `register`, `to_df`, `summary`, `describe`, `save`/`load`/`peek`, `concat` | `mindmap.core.io` (`atomic_replace`, `json_safe`, `read_npz_fast`) |
| `metric/results.py` | 1276 | `PairwiseResult`, `ClusterResult`, `NormalityResult`, `AnovaResult` (compute / correct / merge / save / load) | `mindmap.core.stats`, `mindmap.analysis.stats.cluster_permutation_mne` (**mne**) |
| `metric/stat.py` | 827 | `StatAccessor`: test methods + per-pair result cache | — |
| `metric/plot.py` | 718 | `PlotAccessor`: raw views and annotated stat views | `mindmap.viz.core`, `mindmap.viz.stats` (module imports **plotly, pyvista**) |
| helpers | ~600 | `core/io.py` (3 fns), `core/stats.py` (6 fns), `analysis/stats.py` (1 fn), `viz/core.py` (7 `metric_*` fns), `viz/stats.py` (4 fns) | scipy, mne, seaborn |

Existing tests worth porting: `tests/unit/test_core_metric.py`, `test_metric_suite.py`, `test_core_stats.py`, and the relevant parts of `test_core_io.py`.

### Problems to fix during extraction
- **Heavy transitive deps.** `viz/core.py` imports pyvista and plotly at module level, and the cluster test needs mne. Only the functions we use are ported, and the cluster test is re-implemented, so the install needs only numpy/pandas/scipy/matplotlib/seaborn. No mne, ever.
- **Too much hard-coded mindmap vocabulary.** Names like `"region"`, `"Method"`, `"snr"` and `wCSET` show up in defaults and docstrings. These become neutral (`subject`, `group`, `x`).
- **Result boilerplate.** Each result class repeats its own save/load/identity/merge code, and `MetricSuite.load` uses an `if kind == ...` chain to rebuild cache keys. A `BaseResult` with a kind registry, plus a `cache_key()` that each result computes itself, removes the duplication.
- **No way to manipulate entries.** You can register and concat, but you can't select, drop, copy or rename. This is a stated goal (see §3).
- **On-disk format has no version.** Add `format_version` and the writer's package version so the format can change later without breaking old saves.
- **The legacy `group_name`/`label` loading branch** is dropped. No mindmap-format importer either.

## 2. Package layout (src layout)

```
synaptome/
├── pyproject.toml              # hatchling; extras: [dev], [docs]
├── src/synaptome/
│   ├── __init__.py             # Study, load, peek, concat, __version__
│   ├── study.py                # Study: container + manipulation API
│   ├── _entry.py               # Entry dataclass, coord validation, entry -> long frame
│   ├── _utils.py               # json_safe, freeze_filters, is_arraylike
│   ├── io/
│   │   ├── __init__.py         # save, load, peek
│   │   ├── _atomic.py          # atomic_replace
│   │   ├── _parquet.py         # metric <-> Parquet tables (pyarrow)
│   │   └── _format.py          # FORMAT_VERSION, manifest, folder/.syn reader-writer, migrations
│   ├── stats/
│   │   ├── __init__.py         # public functional API (usable without a Study)
│   │   ├── effect_sizes.py     # cohens_d/dz, hedges_g, rank_biserial, cles, kendalls_w, eta/epsilon squared
│   │   ├── bootstrap.py        # bootstrap_ci (percentile, BCa)
│   │   ├── hypothesis.py       # StatResult; paired_test, independent_test, normality, omnibus_paired/independent
│   │   ├── correction.py       # correct_pvalues
│   │   ├── ess.py              # effective_sample_size
│   │   ├── cluster.py          # 1-D cluster permutation (own numpy/scipy implementation)
│   │   ├── results/
│   │   │   ├── base.py         # BaseResult: registry, save/load, identity, cache_key, to_frame
│   │   │   ├── pairwise.py
│   │   │   ├── cluster.py
│   │   │   ├── normality.py
│   │   │   └── omnibus.py      # AnovaResult (RM + independent)
│   │   └── accessor.py         # StatAccessor (study.stat.*) + cache
│   ├── plot/
│   │   ├── __init__.py
│   │   ├── _raw.py             # box/violin/bar/line/scatter/distribution/histogram
│   │   ├── _annotated.py       # significance brackets, cluster shading, paired diffs
│   │   ├── style.py            # theme, palettes, consistent group->color mapping
│   │   └── accessor.py         # PlotAccessor (study.plot.*)
│   └── datasets/
│       ├── __init__.py         # make_* generators + load_example()
│       ├── _generators.py
│       └── data/example_study/ # small saved Study shipped as package data
├── tests/
│   ├── conftest.py             # seeded toy-study fixtures, tmp folders, Agg backend
│   ├── unit/                   # one file per module
│   ├── integration/            # end-to-end: build -> stats -> save -> load -> plot
│   └── baseline/               # pytest-mpl reference images (optional)
├── docs/                       # mkdocs-material + mkdocstrings
│   ├── index.md, install.md, concepts.md (entries/coords/long format)
│   └── api/                    # auto-generated
└── tutorials/                  # notebooks, executed in CI
    ├── 01_quickstart.ipynb
    ├── 02_registering_data.ipynb     # scalars, curves, repeated (2-D) stacks, coords
    ├── 03_manipulating_studies.ipynb # select/drop/copy/rename/concat
    ├── 04_save_and_share.ipynb       # folders, archives, metadata, peek
    ├── 05_statistics.ipynb           # paired vs independent, effect sizes, omnibus -> post-hoc
    ├── 06_cluster_permutation.ipynb
    └── 07_plotting.ipynb             # raw + annotated views, styling, figure export
```

## 3. Public API sketch

```python
import synaptome as syn

study = syn.Study("benchmark", metadata={"dataset": "...", "author": "..."})
study.register("accuracy", values, method="A", subject="s01", x=snr_grid)

# inspection
study.metrics, study.coords, len(study), study.describe(), study.summary("accuracy", group_by="method")
study.to_df(metrics=..., filters={...})

# manipulation (all return a NEW Study unless inplace=True)
study.select(metrics=..., filters={...})
study.drop(metrics=..., filters={...})
study.copy()
study.rename(metrics={"acc": "accuracy"}, coords={"Method": "method"}, values={"method": {"old": "new"}})
study.assign(site="Geneva")              # add a constant tag to every entry
syn.concat([s1, s2], keys=["cohort1", "cohort2"], key_name="cohort")   # optional auto-tag

# persistence
study.save("results/benchmark")           # folder: manifest.json + metrics/*.parquet + stats/
study.save("benchmark.syn")               # same content as one zip file, for sharing
syn.peek("benchmark.syn"); syn.load("benchmark.syn")

# stats (cached, typed results)
r = study.stat.wilcoxon("accuracy", group_by="method", comparisons=[("A", "B")], pairing_col="subject")
r.vs("A"); r.to_frame(); r.save(...)
study.stat.effect_size("accuracy", group_by="method", comparisons=..., kind="hedges_g", ci=0.95)

# plots
study.plot.box("accuracy", group_by="method")
study.plot.group_comparison(r)
```

Rule for `select`/`drop`: filtering works per **entry** when it uses scalar coords. A filter on a point-wise coord (e.g. `x > 0.5`) **slices the entry's arrays**, so the result is still a valid Study and never gets turned into a DataFrame.

## 4. Ordered TODO

Each step ships with its own tests. A step is done only when `pytest` and `ruff` pass.

### Phase 0: scaffolding
- [x] `pyproject.toml` (hatchling, `requires-python >=3.10`, deps: numpy, pandas, scipy, matplotlib, seaborn (+ pyarrow, added for Phase 5); extras `dev=[pytest, pytest-cov, pytest-mpl, ruff, nbmake]`, `docs=[mkdocs-material, mkdocstrings[python], mkdocs-jupyter]`)
- [x] `src/synaptome/__init__.py` with `__version__`, LICENSE (MIT), `.gitignore`
- [x] ruff config, pytest config (`filterwarnings`, `mpl` backend = Agg)
- [x] GitHub Actions: lint + test matrix (3.10–3.13) + run tutorials with nbmake

### Phase 1: foundations (no Study yet)
- [x] `_utils.py`: `json_safe`, `is_arraylike`, `freeze_filter(s)`, plus their JSON round-trip helpers
- [x] `io/_atomic.py`: `atomic_replace` (`read_npz_fast` dropped once Parquet replaced npz)
- [x] `stats/hypothesis.py`, `correction.py`, `ess.py`: write fresh (mindmap as reference only); check the numbers against scipy and hand-computed values in tests
- [x] `stats/effect_sizes.py` + `stats/bootstrap.py`: standalone functions plus bootstrap CI
- [x] Independent omnibus tests (`kruskal`, one-way `anova`), Welch t-test, Holm correction, `alternative=` on two-sample tests

### Phase 2: toy data (needed by every later test and tutorial)
- [ ] `datasets.make_paired_groups(n_subjects, groups, effects, seed)`: scalar metric, matched subjects, planted effects
- [ ] `datasets.make_independent_groups(...)`: unequal n per group
- [ ] `datasets.make_curves(x, groups, effect_window, n_reps, seed)`: 2-D repeated curves with a planted effect window (ground truth for the cluster test)
- [ ] `datasets.make_study(seed)`: combines the three above into one multi-metric Study (after Phase 3)
- [ ] Tests: deterministic under a fixed seed, and the shapes and planted effects are what the docs say

### Phase 3: core container
- [ ] `_entry.py`: `Entry` dataclass, coord-length validation, `entry.to_frame()`
- [ ] `Study.__init__/register/to_df/summary/describe`, `metrics`, `coords`, `__len__`, `__repr__`, `_repr_html_`
- [ ] Container tests (mindmap's `test_metric_suite.py` / `test_core_metric.py` as inspiration for cases)

### Phase 4: manipulation
- [ ] `copy` (deep: arrays copied, cache copied)
- [ ] `select` / `drop` (entry-level and point-wise slicing)
- [ ] `rename` (metrics, coord names, coord values), `assign`
- [ ] `concat(studies, keys=None, key_name=None)` + `Study.__add__`
- [ ] Every change that alters entries clears the stats cache (test this)

### Phase 5: persistence and sharing
Storage is Parquet (pyarrow), so saved studies open directly in pandas, polars, R (`arrow`), MATLAB
(`parquetread`), DuckDB, etc. Each metric gets its own table, because metrics have different sizes and
coords (a metric along time points, another along subjects), and a coord name may even have different
types in different metrics.

```
benchmark/                         (or benchmark.syn = the same tree in one zip, members stored uncompressed)
├── manifest.json                  # format_version, synaptome_version, created_at, name, metadata,
│                                  # metrics: {name: {file, n_entries, n_rows, coords: {name: dtype}}}
├── metrics/
│   ├── accuracy.parquet           # long table: entry, [rep], value, <coord columns>; study + metric
│   └── amplitude.parquet          #   info also in the Parquet key-value metadata (self-describing alone)
└── stats/<id>/identity.json + table.parquet
```

- [ ] `io/_parquet.py`: metric -> one long Arrow table (`entry` id, `rep` for 2-D entries, `value`, one column
      per coord; scalar tags are dictionary-encoded so repeating them per row costs ~nothing) and back.
      Exact round-trip of each entry (shape + which coords were scalar / point-wise / rep-wise) via a small
      per-entry layout stored in the file's metadata
- [ ] Metric file names: slugified metric name (+ suffix on collision); the real name lives in the manifest
- [ ] Coord type conflicts *within* one metric (e.g. `subject` int in one entry, str in another): clear error
      at save, naming the metric, coord and entries involved
- [ ] `manifest.json` with `format_version`, `synaptome_version`, `created_at`, provenance (python/numpy/pandas/pyarrow versions)
- [ ] `save(path)`: folder, or `.syn` single zip file chosen by suffix; `load`/`peek` accept both;
      `load(path, metrics=[...])` reads only the requested metric tables; `peek` reads only the manifest
- [ ] `overwrite` protection; write to a temp location and swap in atomically (manifest written last)
- [ ] Round-trip tests: dtypes, NaNs, string/bool/int/datetime coords, 2-D entries, metrics with different
      coords and sizes, empty study, unicode metric names; and a test that a saved metric opens with plain
      `pandas.read_parquet` with the expected columns

### Phase 6: statistics layer
- [ ] `results/base.py`: `BaseResult` with a `KIND` registry, generic `save`/`load`, `identity`, `cache_key()`, `to_frame()`
- [ ] Port `PairwiseResult`, `NormalityResult`, `AnovaResult` onto it
- [ ] `stats/accessor.py`: port `StatAccessor` (wilcoxon, paired_ttest, ttest_ess, ttest, mannwhitneyu, normality_test, anova, paired_differences, build_comparisons, cache listing/clearing)
- [ ] New: `effect_size(...)` accessor method (with bootstrap CI); expose independent omnibus (`omnibus_independent`) through the accessor
- [ ] Persist and restore the cache using `result.cache_key()` (replaces the `if kind ==` chain)
- [ ] Tests: planted effects are found, null data stays non-significant at roughly the alpha rate, cache hit/miss behavior, merge/correct don't mutate inputs

### Phase 7: cluster permutation
- [ ] `stats/cluster.py`: numpy/scipy implementation of the 1-D paired sign-flip cluster test (t-threshold, contiguous clusters, max-mass null). No mne.
- [ ] Port `ClusterResult`; test it against the planted-window toy data and small hand-checkable cases (exact enumeration of all sign flips for tiny n)

### Phase 8: plotting
- [ ] `plot/style.py`: one theme, a stable group-to-color mapping shared by every plot, and `syn.plot.set_theme()`
- [ ] `_raw.py`: port the 7 `metric_*` functions with neutral defaults
- [ ] `_annotated.py`: port significance boxes, cluster curves/summary, paired differences
- [ ] `plot/accessor.py`: port `PlotAccessor`; every method returns `(fig, ax)` and accepts `ax=`
- [ ] Tests: smoke-test every plot (Agg), check that annotations match the result table, plus a few pytest-mpl image baselines

### Phase 9: docs and tutorials
- [ ] README quickstart (10 lines, toy data)
- [ ] Tutorials 01–07 (see layout), each running on `syn.datasets` only and executed in CI
- [ ] mkdocs site: concepts page (entries, coords, long format, paired vs independent), API reference
- [ ] `CHANGELOG.md`, `CONTRIBUTING.md`

### Phase 10: release
- [ ] Tag v0.1.0, publish to PyPI (trusted publishing via GH Actions)

## 5. Decisions
1. **Main class name**: `Study`. No `MetricSuite` alias.
2. **Cluster test**: own implementation. Only basic libraries (numpy, pandas, scipy, matplotlib, seaborn, pyarrow); no mne.
3. **Storage format**: Parquet, one table per metric, + `manifest.json`; as a folder or zipped into one `.syn` file. Chosen over a custom npz layout because anyone can read it without synaptome.
4. **Plotting**: matplotlib/seaborn, focused on statistical plots. Anything else is deferred.
5. **Independence**: no link to mindmap (no dependency, no importer, no migration step).

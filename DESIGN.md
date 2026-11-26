# synaptome — design

Status: revised 2026-10-30 (baseline 2026-10-02). Based on the study model in `numerical-brain/notes/Study.md`
and on what mindmap's `metric` module (MetricSuite) learned since: results are values verified against the
data rather than stored and cached, estimates are separate from tests, and plots take results as input.

## 1. Purpose and scope

synaptome holds **everything needed to analyse a study, from processed data onwards**, in one portable
object, and makes every statistic computed on it **reproducible and checkable**: the same question asked of
the same data always gives the same answer, and any answer can be checked against the current data.

In scope:
- the study's identity, protocol, units, variable definitions and **analysis-ready values** (scores,
  features, summaries, modest arrays such as a curve per subject);
- questions asked of the data, the tests and estimates that answer them, and their results;
- storage and sharing in an open format (Parquet + JSON);
- plots of values and of results.

Out of scope:
- **processing**. synaptome never computes derived data. Values arrive already processed; their origin is
  documented (provenance), not executed;
- raw data management (recordings, images). Large files can be referenced as attachments (path + checksum);
- storing results or figures inside the study.

## 2. Structural principles

1. Definitions are separate from values: a variable is defined once and observed many times.
2. Every value has an address: unit × position along the variable's dimensions.
3. Plan is separate from execution: the protocol states what should happen, observations record what did.
4. Raw is separate from derived: documented by provenance.
5. Data are separate from questions: roles, subsets and reductions live on questions, never on the data.
6. **Questions are separate from answers**: a question fixes *what is compared on which data*; tests,
   estimates and corrections answer it, as many as wanted, each giving its own result.
7. **Results are values, not state**: the study never holds results. A result carries its question, its
   settings and a fingerprint of the data it read, so it can be checked against the study at any time.

## 3. Layers

Each layer only uses the layers below it.

```
plot/                      draws values and results                       study.plot.*
results/                   labelled answers: table, data_key, correct, vs
hypotheses/   estimates/   how to test · how big (registries + runners)    q.test(...), q.estimate(...)
questions/                 roles → resolved design and data               study.compare(...), ...
study/   io/               the data and its description; .syn storage
engine/                    array maths, knows nothing above it            (internal calculator)
```

The flow of one analysis: **study → question → test / estimate → result → plot**, with `engine/` doing the
arithmetic for tests and estimates.

| Package | Role |
|---|---|
| `engine/` | Plain functions on NumPy arrays: tests, effect sizes, analytic and bootstrap intervals, p-value correction, effective sample size, cluster permutation. Reusable without a study. |
| `study/` | `Study`: info, protocol, unit hierarchy, variable dictionary, values, attachments, views and manipulation. |
| `io/` | `.syn` save / load / peek. |
| `questions/` | `Question` kinds; resolution of roles into a design and an analysis table; the data fingerprint. |
| `hypotheses/` | Test registry (what each test requires and reports) and the runner producing test tables. It calls `estimates/` for effect sizes (§7.2): the one sideways reference between the two. |
| `estimates/` | Estimator registry (per group, per pair) and the runner producing estimates with intervals. |
| `results/` | Result types: `PairwiseResult`, `OmnibusResult`, `ClusterResult`, `NormalityResult`, `DescribeResult`, `EstimateResult`. |
| `plot/` | `study.plot`: data views and result views, returning `Plot`. |
| `datasets/` | Toy studies with planted effects, one per study type (§12). |

## 4. The study

```
Study
├── info          StudyInfo            identity and context
├── protocol      Protocol             arms, assignment, criteria, planned n, schedule (text), planned questions
├── units         UnitHierarchy        levels (site ⊃ subject ⊃ session ...) + unit ids with parent links
├── variables     VariableDictionary   one Variable definition per name
├── (values)                           observations, stored per variable
└── attachments   {name: Attachment}   embedded files or referenced paths + checksums
```

### 4.1 StudyInfo and Protocol
`StudyInfo`: all optional — `title`, `description`, `investigators` (name, affiliation, ORCID, role),
`institutions`, dates, `funding`, `ethics`, `registration`, `license`, `status`, `keywords`, `extra`.

`Protocol`: all optional, mostly descriptive — `arms`, `assignment`, `inclusion`, `exclusion`, `schedule`
(descriptive only, never used to address data), `planned_n`, and **`questions`**: pre-specified questions
(§5) with `status="primary" | "secondary" | "exploratory"`, which can be written before any data exists.

`protocol.add_question(q, status=None)` registers a question under its title (unique) and records the time
itself: it can't be set, so it can vouch for when the question was fixed. `protocol.questions[title]`
rebuilds it on the study's current data. Amendments are allowed and logged: `add_question(q,
replace=True, reason=...)` and `remove_question(title, reason=...)` keep the old version, its time and the
reason in `protocol.amendments`; a replaced question gets a new registration time. Results compare the
registration time with the data's arrival (`timing`, §9).

### 4.2 Units and hierarchy
- A **level** has a name and zero, one or several parent levels. One parent gives nesting
  (`site ⊃ subject ⊃ session`); several give crossing (`trial` under one `subject` *and* one `stimulus`).
  Levels form a graph without cycles. Shorthand: `"site > subject > session"`, `"trial < subject * stimulus"`.
- Unit ids are stored as given, may repeat under different parents, and are made unique internally.
- **Repetitions are unit levels**: trials to average, simulation seeds, CV folds. A dimension is only for
  ordered positions of one measurement (time samples, frequencies, visits) and within-unit factors.
- The hierarchy tells which observations are independent (units of one level) and which are grouped.
- Unit attributes (age, sex, group) are scalar variables at that level (`study.add_units(level, df)`).

### 4.3 Variables (data dictionary)

| Field | Meaning | Example |
|---|---|---|
| `name`, `description` | identifier, free text | `"weight"` |
| `level` | unit level it attaches to | `"subject"` |
| `dtype` | `float`, `int`, `bool`, `category`, `string`, `datetime` | `float` |
| `scale` | `nominal`, `ordinal`, `interval`, `ratio` | `ratio` |
| `measurement_unit` | unit of measurement (not to be confused with statistical units) | `"kg"` |
| `categories`, `range` | allowed values; ordered categories rank an ordinal variable | `(20, 300)` |
| `dims` | the variable's shape: named dimensions | `(Dim("time", measurement_unit="week"),)` |
| `kind`, `instrument`, `origin`, `provenance` | how it was obtained | `measured`, `{"pipeline": ...}` |
| `replicates_of` | for a variable of resampled draws: the variable it replicates (§7.3) | `"accuracy"` |

A `Dim` may have a **kind**: `None` (an ordinary axis), `"replicate"` (bootstrap draw number) or
`"jackknife"` (left-out unit number). A replicate variable has the same level and dimensions as the variable
it replicates, plus one replicate (or jackknife) dimension.

A `Dim` also has a **scale**, in the same vocabulary as variables, describing its coordinates: by default
`interval` when they are numeric (time, week, SNR) and `nominal` otherwise (method, condition). Declare
`Dim("channel", scale="nominal")` for numeric codes without order. Questions read it: `along=` and
`unit=<dimension>` need an ordinal dimension or above, `slope` / `auc` an interval one, `first` / `last` an
ordinal one. Ordered labels (`scale="ordinal"` on strings) and ordered dates are not supported yet.

Validation is strict once a variable is defined, explicitly or by inference from its first values (shown with
an `InferenceNotice`). Scale and dtype are later read by questions to check which tests apply.

### 4.4 Values
- Address: `(unit id at the variable's level, coordinate along each dimension)`; at most one value each.
- Units may have different coordinates (no forced padding). Missing values are explicit.
- Replacing a value raises unless `overwrite=True`. The times each variable first and last received values
  are recorded (`first_added_at`, `added_at`); the first one is what the before/after-data report reads
  (§9), so values added in several batches don't hide that the first ones came before a question.

### 4.5 Where factors live — the key modelling rule

| Factor | Stored as | Comparison it implies |
|---|---|---|
| between-unit (group, sex, site) | a scalar variable at the unit's level | independent samples |
| within-unit (condition, method, time) | a dimension of the outcome variable | paired / repeated measures |
| nesting (sessions within subjects) | the unit hierarchy | clustered: reduce to the unit of independence |

A question is therefore never told "paired" or "independent": it reads it off where the exposure lives.

### 4.6 Attachments
Name → an embedded file (protocol PDF, code archive) or a reference `{path, sha256, size}`.

## 5. Questions

A question states **what is compared on which data**. It holds no numbers and no choice of test. It is
created from the study, resolves its data lazily, and is the single source of data for every test, estimate
and plot built on it, so they cannot disagree.

```python
q = study.compare(
    "accuracy", by="method", reference="wcset",
    subset={"snr": 10}, reduce={"run": "mean"},
    title="wCSET vs competitors at SNR 10",
    description="Is wCSET more accurate than each competitor once runs are averaged per region?",
)
```

### 5.1 Common fields

| Field | Meaning |
|---|---|
| `title` | short label; default title of results and plots; unique key in the protocol |
| `description` | the interpretation, in words (optional) |
| `outcome` | variable read |
| `subset` | filters on variables and coordinates, e.g. `{"group": ["A", "B"], "time": [0, 12]}` |
| `reduce` | named reductions of dimensions or unit levels not used by the question: `mean`, `median`, `sum`, `count`, `slope`, `auc`, `first`, `last`, and `("at", coordinate)`; unit levels take only `mean`, `median`, `sum`, `count` |
| `unit` | what the independent observations are: a level (default: the outcome's level, after `reduce`), or an ordered dimension to pair on its coordinates (e.g. timepoints of one recording) |
| `status` | `primary`, `secondary`, `exploratory` (default); meaningful in the protocol |
| `specified_at` | when the question was created (descriptive; settable, so timing uses the protocol's registration time instead) |

### 5.2 Kinds

| Kind | Entry point | Extra roles | Answered by |
|---|---|---|---|
| `Compare` | `study.compare(outcome, by=...)` | `by` (exposure, 2+ levels), `reference` or `pairs` (default: all pairs), `higher_is_better` | pairwise tests, omnibus tests, normality tests (paired: of each pair's differences), per-group, per-pair and omnibus estimates |
| `CompareAlong` | `study.compare_along(outcome, by=..., along=...)` | as `Compare` + `along` (an ordered dimension kept unreduced) | cluster permutation; estimates per coordinate |
| `Distribution` | `study.distribution(outcome, by=None)` | optional grouping | normality tests, per-group estimates |

`q.describe()` works on every kind: summary statistics per group (and per `along` coordinate), with the
columns the scale allows (no mean or SD of an ordinal outcome; a proportion for a binary one). It tests
nothing, so it isn't a test.
| `Associate` *(later)* | `study.associate(outcome, predictors=...)` | predictors, covariates | correlation, OLS |

`reference` and `higher_is_better` orient every answer: in results, "positive" always means the reference is
better (§9).

### 5.3 Resolution
`q.design` and `q.data` are computed on first access (`questions/resolve.py`):
1. apply `subset`; 2. apply `reduce` (dimensions, then unit levels up to `unit`);
3. read the design from whether `by` varies within the unit: **paired** when it does (a dimension of the
   outcome, or a variable at a level crossed with the unit, e.g. `condition` at `stimulus` with
   `unit="subject"`), **independent** when it doesn't (a variable at the unit's level, joined through the
   hierarchy);
4. build the analysis table: one row per (unit, group) — and per `along` coordinate — and, for paired
   designs, the complete cases of each pair separately;
5. compute `q.data_key`: a hash of the resolved table and of the definitions it read.

`q.data` is the long analysis table (unit ids, `by`, `along`, outcome; observed values only);
`q.pair_data(a, b)` gives the complete cases of one pair (paired: one row per unit, columns `a` and `b`).

`q.design` is a small read-only description: `paired`, groups and pairs, number of units, the unit of
independence, whether that unit is an ordered axis (serial correlation), the outcome's scale and whether
it is binary, and the replicate variables found (§7.3).

### 5.4 Guard rails
The question refuses what its design makes invalid, with an error naming the problem:
- levels below the unit of independence left unreduced (pseudo-replication), and dimensions not used by
  the question left with several coordinates: `reduce` is never automatic;
- a `unit` below the level where `by` varies (trials of one subject share its group), and a `by` stored
  below the unit (a subject would have several groups);
- a test or estimator whose requirements the design does not meet (§6, §7);
- `reference` or `pairs` naming groups that don't exist after `subset`;
- `along` that isn't an ordered dimension of the outcome.

With an ordered unit (`unit="time"`: positions along one recording), the observations are serially
correlated. Tests and intervals that assume independent observations are refused, with the measured
effective sample size in the message; `ttest_ess` and the `mean` / `mean_diff` intervals (which use the
effective sample size) are not. `assume_independent=True` overrides the refusal, and is recorded in the
result and its formatted tables; it is refused when the unit is a level (levels are independent by
declaration, which synaptome never checks).

### 5.5 Serialization
Questions have no file of their own. They serialize (`to_dict` / `from_dict`) only to be **recorded**: inside
every result, and in the protocol when pre-specified (`questions/<title>.json` in `.syn`). `study.question(spec)`
rebuilds one on a study.

## 6. Tests (`hypotheses/`)

```python
r = q.test("wilcoxon", alternative="greater", effect_sizes=("rank_biserial", "hodges_lehmann"))
```

Each test is one **registry entry** (`hypotheses/registry.py`):

| Entry field | Meaning |
|---|---|
| `name` | e.g. `"wilcoxon"` |
| `answers` | question kinds it answers (`Compare`, `CompareAlong`, `Distribution`) |
| `designs`, `scales`, `binary`, `ordered_unit`, `offset` | design conditions: `paired` / `independent`, outcome scales, binary outcome, refused with (or made for) an ordered unit, whether it takes an `offset` |
| `function` | the `engine/` function that computes it |
| `params` | the parameters it accepts and their defaults (`offset`, `alternative`, `zero_method`, `n_boot`, ...) |
| `effect_sizes` | the effect sizes it reports by default, all computed through `estimates/` |
| `result` | the result type it produces |

Built-in tests:

| Question | Paired | Independent |
|---|---|---|
| `Compare`, 2 groups | `wilcoxon`, `paired_ttest`, `ttest_ess` (ordered unit), `mcnemar` (binary), `bootstrap` | `mannwhitneyu`, `ttest`, `welch`, `bootstrap` |
| `Compare`, 3+ groups (omnibus) | `friedman`, `rm_anova` | `kruskal`, `anova` |
| `CompareAlong` | `cluster_permutation` (sign flips) | `cluster_permutation` (label shuffles) |
| `Distribution` (per group), `Compare` (paired: per pair of differences; independent: per group) | `shapiro`, `normaltest` | |

- A pairwise test runs once per pair of the question, each on its own complete cases. An omnibus test runs
  once on all the groups (paired: the units observed in every group); pairwise follow-ups are separate
  calls, never automatic. A cluster test runs once per pair on whole curves (`along` must be ordinal or
  above; `alternative` sets the tail; no `offset`). A normality test runs per group, or per pair of
  differences for a paired comparison (what a paired t-test assumes).
- Omnibus effect sizes: `friedman` → `kendalls_w`; `rm_anova` → `partial_eta_squared`; `kruskal` →
  `epsilon_squared`; `anova` → `eta_squared`. Cluster and normality tests report none (per-coordinate sizes
  are `q.estimate(...)` on the same `compare_along` question).
- Default correction of a result's rows: `holm`; `none` for normality tests (a diagnostic, not a claim).
- Default effect sizes: `wilcoxon` / `mannwhitneyu` → `rank_biserial`, `hodges_lehmann`; `paired_ttest` →
  `mean_diff`, `hedges_gz`; `ttest` / `welch` → `mean_diff`, `hedges_g`; `ttest_ess` → `mean_diff`;
  `mcnemar` → `odds_ratio`. Defaults the design doesn't allow are left out (no Hodges–Lehmann shift of an
  ordinal outcome); `effect_sizes=` asks for any pair estimator the design allows, `()` for none. Each
  comes with its analytic interval when it has one, at `confidence = 1 - alpha`.
- Requirements: `wilcoxon`, `paired_ttest`, `ttest_ess`, `ttest`, `welch` need an interval or ratio
  scale (the signed-rank test ranks differences); `mannwhitneyu` an ordinal one or above; `mcnemar` a
  binary outcome and no `offset`; `ttest_ess` an ordered unit; `bootstrap` whatever its estimator needs.
- `offset` and `alternative` define the hypothesis (`group_a - group_b` vs `offset`): superiority by a
  margin, non-inferiority. Effect sizes always describe the raw difference; only the p-value moves. The
  `bootstrap` test's default `offset` is its estimator's null (0; 0.5 for CLES; 1 for an odds ratio).
- `bootstrap` tests any estimator: p-value and interval from the same draws, so they always agree
  (percentile / basic / BCa, bias diagnostics in the table).
- `correction` is applied on return (default `"holm"`, a no-op with one comparison); see §8.
- Adding a test = adding one engine function and one registry entry.

## 7. Estimates (`estimates/`)

```python
e = q.estimate("hodges_lehmann", ci="analytic")      # independent of any test
```

An estimate answers "how large", with no hypothesis. Each estimator is one registry entry
(`estimates/registry.py`) with `requires` (as for tests) and its analytic interval when one exists.

| Family | Estimators |
|---|---|
| per group | `mean`, `median`, `proportion` |
| per pair, unstandardized | `mean_diff`, `hodges_lehmann`, `prop_diff`, `odds_ratio` |
| per pair, standardized | `cohens_d`, `hedges_g`, `cohens_dz`, `hedges_gz`, `rank_biserial`, `cles` |
| omnibus (all groups at once) | `eta_squared`, `epsilon_squared` (independent), `partial_eta_squared`, `kendalls_w` (paired, 3+ groups) |

### 7.1 Intervals
`ci="analytic"` (t, signed-rank, binomial, Wilson, Newcombe; error for estimators that have none),
`"bootstrap"` (any estimator; `n_boot`, `seed`, `interval="percentile" | "basic" | "bca"`), or `None`.
`confidence` defaults to 0.95 (named so to avoid the unit "level"). With an ordered unit (`unit="time"`),
only `mean` and `mean_diff` have an analytic interval (t with the effective sample size) and the bootstrap
is refused, since resampling single time points ignores their serial correlation, unless
`assume_independent=True` (§5.4). `basic` is refused for
bounded estimators (proportions, CLES, rank-biserial, odds ratio). Bootstrap is seeded (`seed=0` by
default, recorded in the result).

What each estimator requires (refused otherwise):

| Estimator | Design | Scale of the analysed values |
|---|---|---|
| `mean`, `median` | per group | interval+ / ordinal+, not binary |
| `proportion` | per group | binary |
| `mean_diff`, `hodges_lehmann` | per pair, paired or independent | interval+ (a shift needs meaningful differences) |
| `cohens_d`, `hedges_g` / `cohens_dz`, `hedges_gz` | independent / paired | interval+ |
| `rank_biserial` | paired / independent | interval+ (it ranks the differences) / ordinal+ |
| `cles` | independent | ordinal+ |
| `prop_diff`, `odds_ratio` | paired | binary |
| `eta_squared` / `epsilon_squared` | omnibus, independent | interval+ / ordinal+ |
| `partial_eta_squared` / `kendalls_w` | omnibus, paired | interval+ / ordinal+ |

Omnibus estimators have no analytic interval (`ci="bootstrap"`: whole units resampled when paired, each
group on its own otherwise; or `None`) and don't read upstream replicates yet.

### 7.2 Tests reuse estimates
A test reports its effect sizes by calling the same estimators, so a test's effect size and the standalone
estimate are always identical. A test bundles its defaults (§6), or any pair estimator the design allows
(`effect_sizes=`).

### 7.3 Registered replicates
When resampling happens upstream (e.g. spikes re-averaged per draw), the draws are stored as a replicate
variable (`replicates_of=outcome`, one `replicate` dimension; optionally a `jackknife` variable for BCa).
`ci="bootstrap"` and the `bootstrap` test then read those draws, resolved exactly like the outcome, instead of
resampling. With several replicate variables, `replicates=` picks one.

## 8. Corrections

Multiple-comparison correction transforms an existing result and never reruns a test:

```python
r2 = r.correct("fdr_bh", alpha=0.05)
```

Several results form one family with `syn.correct`, e.g. one test per sensor type:

```python
r_eeg, r_mag, r_grad = syn.correct([r_eeg, r_mag, r_grad], "holm")
```

Every pair of every result is pooled; each new result records the family in `method["correction"]`
(method, alpha, size, the titles of its members). NaN p values stay out of the family.

`syn.correct` takes results with one p per row: pairwise, omnibus and normality results. A cluster result
is corrected on its own.

Methods: `none`, `bonferroni`, `holm`, `fdr_bh`, `fdr_by`. A cluster result has two families: `"cluster"`
(default: every cluster of every pair pooled) or `"pair"` (one p per pair, its smallest cluster p, 1
without a cluster; each cluster's corrected p is the larger of its pair's corrected p and its own). Within
a pair, the permutation test already controls the error along the axis. New methods go in
`engine/correction.py`.

## 9. Results

A result is a plain value: the study never holds it.

| Field | Meaning |
|---|---|
| `question` | the question it answers (object; serialized as its spec) |
| `method` | test or estimator name, with every setting used (seed included) |
| `table` | one row per pair / group / cluster: statistic, p, p corrected, significant, effect sizes, CIs, n |
| `correction`, `alpha` | applied correction |
| `data_key` | the question's data fingerprint at computation time |
| `computed_at`, `versions`, `elapsed` | timestamps, software versions, compute time (s) |
| `timing` | `"before data"` (registered in the protocol before the first value of every variable it reads), `"after data"`, `"not pre-specified"` (not registered, or registered with another analysis), `"unknown"` (a first-added time is missing); with the times compared and the variables read |

Behaviour:
- `result.correct(...)` → a new result (§8).
- `result.vs(reference=None)` → one row per competitor, oriented by the question (`reference`,
  `higher_is_better`): positive = reference better; offsets, alternatives and CI bounds flipped to match.
- `study.verify(result)` → re-resolves the result's question on the study and compares `data_key`.
  Plots and helpers raise when it fails.
- `result.differences()` (paired): the per-unit differences behind the test; `result.draws()` (bootstrap):
  the draws behind the p-value and interval.
- `result.save(path)` / `syn.load_result(path, study=None)`: optional, a result on its own: one `.synr`
  file (an uncompressed zip of `manifest.json`, `result.json`, `table.parquet`, and one `<name>.parquet`
  per further table, e.g. the bootstrap test's `draws`).
- Types: `PairwiseResult`, `OmnibusResult` (one row), `ClusterResult` (one row per cluster; `verdict()` one
  row per pair, `curve()` the t per coordinate, `null()` the permutation maxima), `NormalityResult`,
  `DescribeResult`, `EstimateResult`.
- `result.to_frame(pretty=True, digits=2, vs=False)` / `result.to_markdown(...)`: a table to read or to
  put in a paper: statistics and estimates to `digits` decimals with true minus signs, p values in APA
  style (`.032`, `< .001`, `> .999`), each estimate and its interval in one cell (`0.42 [0.12, 0.71]`),
  n per row; Markdown adds a note on the method (test, sidedness and margin, correction family,
  `assume_independent`). Written by synaptome, with no extra dependency.
- `repr` shows the question's title, the method and the table.
- `result.plot(**kws)`: its usual figure (§10), drawn on its question's study; refused when stale.

## 10. Plots (`plot/`)

`study.plot` is an accessor; every method returns a `Plot` (axes, the numbers drawn, artists by layer) that
unpacks as `fig, ax`, and accepts `ax=`.

- **Data views**, by variable name: `box`, `violin`, `bar`, `point`, `strip`, `line`, `scatter`,
  `distribution`, `histogram`, `ecdf`, `agreement` (Bland–Altman). Common arguments: `x`, `hue` (a dimension,
  a unit level, or a variable at the level or above, joined), `subset`, `reduce`, `unit` (collapse to one
  value per unit, with `unit_reduce`), `center` (`mean` / `median` / `proportion`), `interval` (`iqr`, `sd`,
  `sem`, `ci`: the estimator's own interval, so it equals `q.estimate`'s).
- **Data views pool, and say so.** Dimensions and levels not on the axes are pooled (every value drawn);
  the default title and `Plot.data.attrs["pooled"]` state it ("8,664 values from 16 subjects, pooled over
  source"). `unit=` gives one value per unit. Statistics stay guarded in questions; a figure only shows.
- `scatter(var, x, pair=(a, b), identity=True)`: one point per unit, its value at `x=a` against `x=b`, with
  the y = x line. `agreement(var, by, reference)`: pairs matched by unit and remaining coordinates, bias =
  mean difference (competitor − reference), limits = bias ± 1.96 SD. `ecdf(var, per_unit=level)`: one faint
  curve per unit and the median of the units' ECDFs.
- **Result views**, by result: `comparison` (groups with significance brackets; paired units joined),
  `differences` (paired differences, bootstrap draws, or difference curves of a cluster test), `along` (curves
  with a bar per significant cluster), `estimate` (points per group, or a forest of one or several results:
  one row per result × pair, oriented on the reference), `normality` (density, histogram or Q–Q), `omnibus`
  (the groups and the verdict). `result.plot()` picks the usual one for its type. They rebuild the result's
  question on the study and refuse it when its `data_key` changed (no override), then draw
  `question.data`, so the plot shows exactly what was tested. Brackets follow the result's own `significant`
  (after its correction). `annotate=("stars", "p", "effect", <effect size>, "n", "n_eff", "counts",
  "winrate")` picks the text; the center and interval default to the ones matching the test.
- Style: one font size (`syn.plot.set_style` / `style`) and a stable group → colour mapping across
  figures: a level's colour is its position among all levels of the variable in the study (declared
  categories, else sorted), not among those drawn; `palette`, `labels`, per-layer `*_kws`. Plain
  matplotlib: every number drawn is computed by synaptome (`_data.py`), `_draw.py` only renders.

## 11. Storage: `.syn`

A folder, or the same tree in a single zip file (`.syn`, members stored uncompressed):

```
trial.syn
├── manifest.json              format_version, synaptome_version, created_at, software versions
├── study.json                 info, protocol (without questions), hierarchy, variable dictionary
├── units/<level>.parquet      ids + parent ids
├── values/<variable>.parquet  long table: <level id>, <dim coords...>, value
├── questions/<title>.json     pre-specified questions of the protocol (title, status, registered_at, spec)
└── attachments/...
```

Every Parquet file carries its variable definition in its metadata, so a file copied out of the study still
says what it contains. Results are never stored in a study. `study.json` also holds the amendment log and
the first / last times values were added. Format 2 (step 13) added `questions/` and the first-added
times; format 1 files load with no questions and unknown first-added times.

## 12. API at three levels of effort

```python
import synaptome as syn

# Level 0 -- explore
study = syn.Study("Weight trial")
study.add("weight", df)                                    # definition inferred and shown
q = study.compare("weight", by="group", reduce={"time": "last"})
q.test("mannwhitneyu")

# Level 1 -- structure and validation
study.add_units("subject", subjects_df)                    # ids + group/age/sex as subject variables
study.variables.define("weight", level="subject", dims=["time"], measurement_unit="kg", scale="ratio", range=(20, 300))

# Level 2 -- pre-specified, reproducible
q = study.compare("weight", by="group", reduce={"time": "slope"},
                  title="Slope by group", description="Does treatment change the 12-week weight slope?")
study.protocol.add_question(q, status="primary")
study.save("trial.syn")
...
r = study.protocol.questions["Slope by group"].test("ttest")   # r.timing: "before data"
study.plot.comparison(r, annotate=("stars", "effect"))
```

## 13. The model on study types

- **Case-control.** `group`, `score` at `subject`. `compare(score, by=group)` → independent.
- **Crossover.** `score` with dims `(condition,)`. `compare(score, by=condition)` → paired.
- **Longitudinal, two groups.** `weight` with dims `(time,)`. Curves: `compare_along(weight, by=group,
  along=time)` → independent cluster test. Slopes: `compare(weight, by=group, reduce={time: slope})`.
- **Simulation benchmark.** Levels `region > run`; `accuracy` at `run` with dims `(method, snr)`.
  `compare(accuracy, by=method, reference="wcset", subset={snr: 10}, reduce={run: mean})` → paired across
  regions; `compare_along(accuracy, by=method, along=snr, reduce={run: mean})` → paired cluster test.
- **Timepoint pairing (one recording).** `correlation` at `subject` with dims `(method, time)`.
  `compare(correlation, by=method, subset={subject: "48"}, unit="time")` → paired on timepoints;
  `ttest_ess` accounts for the serial correlation, other tests warn.
- **Upstream bootstrap.** `accuracy_boot` with `replicates_of="accuracy"` and a `replicate` dimension →
  `q.test("bootstrap")` and `q.estimate(..., ci="bootstrap")` read its draws.
- **Repeated trials (ERP).** `erp` at `trial` with dims `(time,)`. `compare_along(erp, by=group, along=time,
  reduce={trial: mean})` → evoked response per subject, independent cluster test.
- **Crossed subjects × stimuli.** `rt` at `trial < subject * stimulus`, `condition` at `stimulus`.
  `compare(rt, by=condition, reduce={trial: mean}, unit=subject)` → paired across subjects.

## 14. Decisions log
- Time points, visits, channels: dimensions, not unit levels and not variables.
- Validation: strict once a variable is defined (explicitly or by inference).
- Crossed designs: levels may have several parents.
- Repetitions to average (trials, seeds, folds): unit levels; `reduce` collapses them.
- Variables reached through the hierarchy are resolved when exactly one path exists; several paths raise.
- Unit ids may repeat under different parents; made unique internally, stored as given.
- *(2026-10-30)* Questions replace `Analysis`: they hold roles, a title and a description, never a method.
  Tests and estimates are applied to a question, any number of times.
- *(2026-10-30)* Results are values, never stored in the study and never reused: no cache. Staleness is
  checked with `study.verify(result)` against a data fingerprint (from mindmap's `data_key`).
- *(2026-10-30)* Questions have no file of their own; they serialize only inside results and the protocol.
- *(2026-10-30)* Guard rails sit where the knowledge is: design ↔ test/estimator in the question, test ↔
  bundled effect sizes in the test registry. Standalone estimates are free within the design.
- *(2026-10-30)* Correction is a transformation of a result (`correct`), default Holm on `q.test`.
- *(2026-10-30)* Answers are oriented by the question's `reference` / `higher_is_better`.
- *(2026-10-30)* Upstream bootstrap draws are replicate variables linked by `replicates_of`, not unit
  levels: draws are not independent units.
- *(2026-10-30)* `stats/` renamed `engine/`; user-facing statistics are `hypotheses/` and `estimates/`.
- *(2026-10-30)* `alternative` defaults to `"two-sided"` whatever the `offset`: a one-sided margin test is
  spelled out, never implied by a non-zero offset.
- *(2026-10-30)* Engine bootstrap parameters are named as in §7.1 (`level`, `n_boot`, `interval`). The engine
  takes any callable; restricting `basic`/`bca` to additive estimators is the estimate registry's job. With
  pre-computed draws, BCa uses no acceleration unless one is given (the draws need not resample the sample).
- *(2026-10-30)* Cluster permutation is plain NumPy/SciPy (no MNE): t statistic per coordinate (paired: of the
  differences; independent: Student, so one forming threshold fits every coordinate), max-mass null, exact
  enumeration when all sign flips / relabellings fit in `n_permutations`.
- *(2026-10-30)* No automatic recording of exploratory questions: they are cheap values.
- Figures are never stored.
- *(2026-11-01)* `at` is written `("at", coordinate)`: plain data, JSON-friendly, the coordinate keeps its type.
  Other reducers are names. A coordinate absent from every unit raises (likely a typo); absent for one unit
  gives NaN.
- *(2026-11-01)* Reducers skip missing values; an all-missing group gives NaN (`count` gives 0, and `sum` gives
  NaN, not 0). `first` / `last` are the first / last *observed* values along sorted coordinates. `slope` and
  `auc` use each unit's own coordinates (ragged is fine) and give NaN with fewer than two points.
- *(2026-11-01)* Unit levels are reduced only with `mean`, `median`, `sum`, `count`: unit ids have no order.
  Levels are reduced bottom-up, each into the next level on the way (`table(level)`) or into its single
  parent (`to_df`, which refuses a crossed level).
- *(2026-11-01)* `to_df(name, reduce=...)` is the long-form view of a reduction (keeps the dimensions not
  reduced); `table(level, reduce=...)` refuses unreduced dimensions and levels between the variable and `level`.
- *(2026-11-01)* Joins (`with_`, and `by` in questions) only go up the hierarchy, on any branch: each row then
  has exactly one value. A level reached by going down then up raises ("reduce first"). Several upward routes
  (diamonds) are not ambiguous, since a unit has one ancestor per level.
- *(2026-11-01)* Replicate variables: one `replicate` or `jackknife` dimension, dtype float or int, same level
  and other dimensions as the variable replicated, which can't itself be a replicate. A replicated variable
  can't be removed (or its level / dimensions changed) while replicates point at it; `rename` follows links;
  `load(variables=...)` adds the replicated variable. `.syn` `FORMAT_VERSION` stays 1 (unreleased; new keys
  default when absent).
- *(2026-11-26)* "Unit" means a statistical unit only (`study.units`, a question's `unit`). The unit of
  measurement of a variable or dimension is `measurement_unit`; definitions saved with the former key `unit`
  still load, and `define` / `update` with `unit=` raise pointing to the new name.
- *(2026-11-26)* Toy studies (`synaptome.datasets`) are plain-noun functions (`crossover(..., seed=0)`) returning
  a new `Study`. Their planted effects, nulls included, are stored in `study.info.extra["planted"]`, so the
  truth travels with the study through save/load and tests read it instead of hard-coding it.
- *(2026-11-26)* Dimensions have a `scale` (nominal / ordinal / interval / ratio), not an `ordered` flag: one
  vocabulary for values and axes. Default from the coordinates: numeric → interval, others → nominal.
  Ordinal labels and ordered dates are refused for now. `slope` / `auc` need interval, `first` / `last`,
  `along` and `unit=<dim>` need ordinal or above.
- *(2026-11-26)* Paired vs independent is read from whether `by` varies within the unit, which generalizes
  "`by` is a dimension" to crossed designs. A `unit` below the level where `by` varies, a `by` below the
  unit, and unreduced levels or dimensions all raise; `reduce` is never guessed.
- *(2026-11-26)* An outcome without a declared scale is taken as interval when numeric (nominal otherwise);
  `q.design` shows it as "interval (assumed)" so a Likert item stored as integers is easy to spot.
- *(2026-11-26)* The package keeps "dimension" and "scale"; statistical words (between- / within-unit
  factor, levels of a factor) appear in `q.design`, error messages and tutorials. Fixed vs random factors
  are left for mixed models (§15).
- *(2026-11-26)* `study.verify` is built with results (step 11): with no results yet, there is nothing to
  verify.
- *(2026-11-26)* Reductions of several dimensions run in the order written in `reduce` (questions, `to_df`
  and `table` alike): a median of means isn't a mean of medians, so the order is the user's to state.
- *(2026-11-26)* `mean` and `sum` accept booleans (proportion and number of True values), so a binary outcome
  can be reduced per subject. The design's scale is that of the analysed values: counts and proportions of
  booleans are ratio, slopes interval.
- *(2026-11-26)* A curve comparison (`along`) keeps, in each pair, only the units observed at every
  coordinate, paired or not, since the cluster test needs whole curves; `n_per_pair` reports that number.
- *(2026-11-26)* Questions check names when created (outcome, `by`, `along`, reducers) and resolve the rest
  on first access to `design` / `data`, so a question can be written before its data exist (step 13). The
  result is memoized on the question; `study.question(q)` asks it again on the current data.
- *(2026-11-26)* `study.compare` / `compare_along` / `distribution` / `question` are thin entry points that
  import `questions` inside the method: the one upward reference from `study/`, like `save` to `io/`.
- *(2026-11-26)* Interval coverage is `confidence=` (not `level`, which names unit levels); the engine keeps
  `level`. Estimator requirements refuse, never warn (guard rails are a feature).
- *(2026-11-26)* Hodges–Lehmann requires an interval scale: it estimates a shift. Ordinal outcomes get
  `median`, `rank_biserial`, `cles`. `prop_diff` / `odds_ratio` are matched-pairs only for now.
- *(2026-11-26)* Bootstrap: seeded by default (`seed=0`); refused with an ordered unit (iid resampling
  ignores serial correlation); `basic` refused for bounded estimators. Upstream replicates are used
  automatically with `ci="bootstrap"` when the outcome has one replicate variable (`replicates=` picks
  one, `False` resamples). Jackknife variables for BCa acceleration are deferred (acceleration 0).
- *(2026-11-26)* The estimate runner (`estimates/`) returns plain tables; `EstimateResult` lives in
  `results/`, and `q.estimate` imports it inside the method (results sit above estimates).
- *(2026-11-26)* A saved result is one `.synr` file (zip, stored): `manifest.json`, `result.json`
  (question spec, method, `data_key`, times, versions), `table.parquet`. Loading without a study keeps the
  question as its spec; `study.verify(result)` rebuilds it on the study and compares `data_key`.
- *(2026-11-26)* Step 11 records compute time as `elapsed`; `timing` (before / after data) is step 13.
- *(2026-11-26)* Step 13: "before data" compares the protocol's **registration time** (recorded by
  `add_question`, not settable) with the **first** time each variable read received values (a new
  `first_added_at`). A question's `specified_at` is settable, so it vouches for nothing; `added_at` (the last
  add) would hide early batches.
- *(2026-11-26)* Pre-specified questions can be amended (replaced or removed) with a required reason; every
  amendment is logged with the old spec and time, and a replacement is re-timed.
- *(2026-11-26)* A result matches its registration by title and analysis: `description`, `status` and
  `specified_at` are ignored, any role / subset / reduce / unit change makes it "not pre-specified".
  Timing is computed when a result is made and stored with it; it is also printed under formatted tables.
- *(2026-11-26)* `.syn` format 2; `.synr` stays at 1 (`timing` is an optional key, None for older files).
  `Study.protocol` is a property that binds the protocol to its study, so `protocol.questions` can rebuild
  questions; a protocol not attached to a study stores registrations only.
- *(2026-11-26)* Step 12 is split: 12a = two-group tests, `PairwiseResult`, corrections within and across
  results, formatted tables (the manuscript's P0); 12b = omnibus tests and effect sizes, cluster
  permutation, normality, describe.
- *(2026-11-26)* Correcting across results is `syn.correct([r1, r2, r3], method)` (one pooled family, new
  results), not a stratifying role on the question: questions stay one comparison each.
- *(2026-11-26)* Serial correlation is refused, not warned about: an ordered unit refuses tests and
  intervals that assume independence, naming the measured effective sample size, `ttest_ess` and the
  recorded override `assume_independent=True`. synaptome can't tell whether positions are truly
  independent, so the user states it; levels are independent by declaration and the override is refused
  there. This replaces step 11's flat refusal for estimates.
- *(2026-11-26)* The Wilcoxon signed-rank test and the paired rank-biserial correlation need an interval
  scale (they rank differences); `Estimator.scales` may differ per design. Mann–Whitney, the independent
  rank-biserial and CLES accept ordinal outcomes.
- *(2026-11-26)* A test's effect-size intervals use `confidence = 1 - alpha`; default effect sizes the
  design doesn't allow are left out silently, those asked by name are refused like `q.estimate`. Any pair
  estimator the design allows can be bundled.
- *(2026-11-26)* `vs()` on a test result flips `alternative` and `offset` with the effect sizes (so p values
  don't change) and leaves out the test statistic, which isn't symmetric for every test.
- *(2026-11-26)* Step 12b: `q.describe()` is a method on every question, not a test. Normality tests also
  answer `Compare` (paired: each pair's differences; independent: per group). Omnibus and pairwise tests
  stay separate calls. Cluster tests need an `along` of ordinal scale or above, which `compare_along`
  already requires.
- *(2026-11-26)* Default corrections differ per test: `holm`, but `none` for normality tests. `syn.correct`
  pools pairwise, omnibus and normality results and refuses a cluster result (its families aren't rows).
  The cluster default family is `"cluster"` (as in mindmap).
- *(2026-11-26)* Cluster results have no effect sizes yet (per-coordinate estimates answer how large);
  cluster tests take `alternative` but no `offset` (the engine test has none). Omnibus estimators have no
  analytic interval and ignore upstream replicates.
- *(2026-11-26)* A refusal lists alternatives of the same kind (pairwise for a pairwise test, omnibus for an
  omnibus test).
- *(2026-11-26)* Step 14 is split: 14a = `Plot`, style, data views (incl. ECDF, Bland–Altman, scatter with
  identity); 14b = result views, `annotate=`, verification before drawing.
- *(2026-11-26)* Data views pool what isn't on the axes and say so (title, `Plot.data.attrs["pooled"]`)
  instead of refusing like questions: a distribution of every source is a legitimate figure, and the
  guard rails stay with the statistics.
- *(2026-11-26)* seaborn is dropped: plain matplotlib, so a figure can't show another summary than the one
  in `Plot.data`. Colours are stable by position among all levels of the variable. `synaptome.plot` is
  imported lazily, so `import synaptome` doesn't load matplotlib.
- *(2026-11-26)* Image baselines (pytest-mpl, classic style) for box, ECDF and agreement, compared only with
  `pytest --mpl`; the default run executes the views and checks `Plot.data`.
- *(2026-11-26)* Step 14b: result views are on `study.plot` and `result.plot()` (which imports `plot/` inside
  the method, like `study.plot`). A stale result is refused with no override. Forest rows are oriented on
  the reference (`vs()`) when the question has one; a forest draws one estimator (mixed ones refused); test
  results draw one of their effect sizes (`effect_size=`, default the first with an interval).
- *(2026-11-26)* Result figures read the result's own verdict (brackets on `significant`, red normality
  labels): no plot-time `alpha`. Cluster bars are coloured as the group that is higher in the cluster;
  independent non-bootstrap results have no `differences` figure.
- *(2026-11-26)* Step 15: the documentation site is MkDocs Material, published to GitHub Pages from `main`
  (built with `--strict` on every PR). Tutorials stay committed without outputs and are executed at build
  through a `docs/tutorials` symlink; the API reference shows public names only (each package's `__all__`),
  enforced by a test that every public name and method has a docstring. MkDocs is pinned below 2 (which drops
  plugins). ARCHITECTURE, CONTRIBUTING and CHANGELOG are included in the site, DESIGN / PLAN / TODO aren't.
- *(2026-11-26)* The distribution is named `mindmap-synaptome` (repository `NinoHerve/mindmap-synaptome`), to
  belong to the mindmap collection; the import name stays `synaptome` (like `scikit-learn` / `sklearn`), and the
  file-format tags (`"synaptome"` in `.syn` manifests and Parquet metadata, `"synaptome-result"` in `.synr`)
  are unchanged so existing files stay readable. `mindmap.synaptome` was ruled out: mindmap is a regular
  package, and two distributions can't share it.
- *(2026-11-26)* `hypotheses.Test` sets `__test__ = False`, so pytest never collects it from a user's test
  file that imports it.

## 15. Deferred (optional)
- `Associate` questions: correlation and OLS (dummy coding, standardized betas);
- mixed models (statsmodels as an optional extra), e.g. for fully crossed subjects × stimuli;
- custom tests and estimators registered from user code (the registries make this cheap);
- optional lock on pre-specified questions once results exist;
- dedicated measurement kinds: matrices, predictions, events;
- power simulation (mindmap's `core/power.py`);
- `datapackage.json` (Frictionless) export.

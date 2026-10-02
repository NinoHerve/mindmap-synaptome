# synaptome — design

Status: agreed baseline (2026-10-02). Based on the study model in `numerical-brain/notes/Study.md`.

## 1. Purpose and scope

synaptome holds **everything needed to analyse a study, from processed data onwards**, in one portable
object, and makes every analysis run on it **reproducible**: the same analysis specification on the same
data always gives the same result, and you can tell when a result no longer matches the data.

In scope:
- the study's identity, protocol, units, variable definitions and **analysis-ready values** (scores,
  features, summaries, modest arrays such as a curve per subject);
- analyses (questions asked of the data) and their results;
- storage and sharing in an open format (Parquet + JSON);
- statistics and plots driven by analyses.

Out of scope:
- **processing**. synaptome never computes derived data. Values arrive already processed; their origin is
  documented (provenance), not executed;
- raw data management (recordings, images). Large files can be referenced as attachments (path + checksum),
  never loaded;
- storing rendered figures (later, optional).

## 2. Structural principles (from the study note)

1. Definitions are separate from values: a variable is defined once and observed many times.
2. Every value has an address: unit × position along the variable's dimensions.
3. Plan is separate from execution: the protocol states what should happen, observations record what did.
4. Raw is separate from derived: documented by provenance.
5. Data are separate from questions: roles, subsets, methods and results live on analyses, never on the data.

Two consequences shape the API:
- **Study** = everything that does not change between analyses (components 1–6, 9).
- **Analysis** / **Result** = everything that depends on the question (components 7–8).

## 3. Object model

```
Study
├── info          StudyInfo            identity and context
├── protocol      Protocol             arms, assignment, criteria, planned n, schedule (text), planned analyses
├── units         UnitHierarchy        levels (site ⊃ subject ⊃ session ...) + unit ids with parent links
├── variables     VariableDictionary   one Variable definition per name
├── (values)                           observations, stored per variable
├── analyses      {name: Analysis}     question specifications (pre-specified or exploratory)
├── results       {name: Result}       outputs, linked to an analysis and a data fingerprint
└── attachments   {name: Attachment}   embedded files or referenced paths + checksums
```

### 3.1 StudyInfo (identity and context)
All optional. `title`, `description`, `investigators` (name, affiliation, ORCID, role), `institutions`,
`start_date`, `end_date`, `funding`, `ethics` (committee, approval id), `registration` (registry id /
pre-registration), `license`, `status` (`planned | ongoing | completed | terminated`), `keywords`, and a free
`extra` dict.

### 3.2 Protocol (the plan)
All optional, mostly descriptive:
- `arms`: names + descriptions of groups / arms / conditions;
- `assignment`: how units are assigned (text, e.g. "block randomization, 1:1");
- `inclusion`, `exclusion`: lists of criteria (text);
- `schedule`: what happens when (text or a small table) — descriptive only, **not** used to address data;
- `planned_n`: total or per arm;
- `analyses`: the pre-specified questions — ordinary `Analysis` objects with `status="primary"/"secondary"`,
  which can be written before any data exists.

### 3.3 Units and hierarchy
- A **level** has a name and zero, one or several **parent levels**. One parent gives nesting
  (`site ⊃ subject ⊃ session`); several parents give crossing: in a reading experiment, a `trial` belongs
  to one `subject` *and* one `stimulus`. The levels therefore form a graph without cycles, not just a tree.
- Each level holds its **unit ids** (unique within the level) and, for each parent level, each unit's parent
  id. The `trial` table is `trial_id, subject_id, stimulus_id`: every trial maps back to both.
- Shorthand: levels can be declared with a small expression language, parsed into the structured form:

  ```python
  study.units.define("site > subject > session")     # nesting, top to bottom
  study.units.define("trial < subject * stimulus")    # trial under the crossing of subject and stimulus
  ```

- **Repetitions are unit levels.** Trials repeated to be averaged (evoked potentials), simulation seeds,
  CV folds: each is a level under the units it repeats. A dimension is only for *ordered positions* of one
  measurement (time samples, frequencies, visits).
- The hierarchy is what tells the package **which observations are independent** (units of the same level
  under different parents) and which are grouped. Fully crossed random factors need mixed models
  (deferred); until then an analysis aggregates to one side (by-subject or by-stimulus analysis).
- Unit *attributes* (age, sex, group) are **not** a separate concept: they are scalar variables attached to
  that level (3.4). `study.units.set("subject", df)` is sugar for "add these ids, define one variable per
  column at level `subject`, store the values".

### 3.4 Variables (data dictionary)

| Field | Meaning | Example |
|---|---|---|
| `name` | identifier | `"weight"` |
| `description` | free text | `"Body weight, morning, fasted"` |
| `level` | unit level it attaches to | `"subject"` |
| `dtype` | `float`, `int`, `bool`, `category`, `string`, `datetime` | `float` |
| `scale` | `nominal`, `ordinal`, `interval`, `ratio` | `ratio` |
| `unit` | measurement unit | `"kg"` |
| `categories` | allowed values (category / string / int); for ordinal variables their order is the ranking | `("low", "mid", "high")` |
| `range` | allowed `(min, max)` for numeric / datetime, inclusive, either bound optional | `(20, 300)` |
| `dims` | the variable's **shape**: named dimensions, each with optional unit/description | `(Dim("time", unit="week"),)` |
| `kind` | `measured` or `manipulated` | `measured` |
| `instrument` | how it was obtained | `"scale Seca 874"` |
| `origin` | `raw` or `derived` (optional) | `derived` |
| `provenance` | free record: pipeline, version, parameters, sources (may name things outside the study) | `{"pipeline": "fmriprep", "version": "23.2"}` |

A variable's **dimensions** are part of its definition, not variables themselves: time points, visits,
channels, frequencies, *and within-unit factors* (condition, method) are all dimensions. A scalar variable
has `dims=()`.

**Validation.** A variable is either defined explicitly (`study.variables.define(...)`) or inferred from the
first values given (dtype, dims, level), and the inferred definition is shown to the user. From then on it
is **strict**: every new value is checked against the definition (unknown unit id, wrong level, missing or
extra dimension, wrong dtype, category not allowed, value out of range → error naming the problem).

### 3.5 Values (observations)
- Address of a value: `(unit id at the variable's level, coordinate along each dimension)`.
- A scalar variable has at most one value per unit; an array variable has one value per unit per
  coordinate combination. Units may have different coordinates (subject A measured at weeks 0, 2, 4;
  subject B at 0, 4): no padding is forced.
- Missing values are explicit (NaN / null), never silently dropped from storage.
- Values are append-or-replace per unit; replacing raises unless `overwrite=True`.

### 3.6 Where between- and within-unit factors live
This is the key modelling rule, and it follows from 3.3–3.4:

| Factor | Stored as | Comparison it implies |
|---|---|---|
| **between-unit** (group, sex, site) | a scalar variable at the unit's level | independent samples |
| **within-unit** (condition, method, time) | a dimension of the outcome variable | paired / repeated measures |
| **nesting** (sessions within subjects) | the unit hierarchy | clustered; aggregate or model the upper level |

So an analysis never has to be told "paired" or "independent": it is read off where the exposure lives.

### 3.7 Analysis (one question)
A plain, serializable specification (stored as JSON):

| Field | Meaning |
|---|---|
| `name` | identifier, unique in the study |
| `question` | free text |
| `status` | `primary`, `secondary`, `exploratory` |
| `outcome` | variable name |
| `exposure` | variable (between) or dimension (within) whose levels are compared or used as predictor |
| `covariates` | variables to adjust for |
| `unit` | level whose units are the independent observations (default: the outcome's level) |
| `subset` | filters on variables and dimension coordinates, e.g. `{"group": ["A", "B"], "time": [0, 12]}` |
| `reduce` | named reductions of **dimensions** or **unit levels** not used by the question, e.g. `{"time": "slope"}` (a dimension) or `{"trial": "mean"}` (collapse trials onto their parent units) — curated set: `mean`, `median`, `sum`, `count`, `slope`, `auc`, `first`, `last`, `at` |
| `method` | name from the built-in registry, plus `params` |
| `estimand` | free text (optional) |
| `alpha`, `correction` | significance threshold and multiple-comparison correction |

`reduce` is not processing: it is part of the question ("compare *slopes* over time between groups") and is
fully described by its name, so it serializes and replays exactly.

**Methods (v0.1, built-in only).** Each declares the roles it needs and checks them:

| Method | Needs | Picks automatically |
|---|---|---|
| `compare` | outcome, exposure (2+ levels) | paired vs independent (3.6), 2 vs k groups, parametric or not (`params={"parametric": bool}`) |
| `compare_along` | outcome with a dimension, exposure | cluster permutation along that dimension, paired or independent |
| `correlate` | 2+ variables | Pearson / Spearman |
| `regress` | outcome, predictors | OLS, dummy-coded categoricals, standardized betas |
| `normality` | outcome (± grouping) | Shapiro / D'Agostino |
| `describe` | outcome (± grouping) | descriptive table |

Custom methods (by importable dotted path, or registered by name) are deferred as an optional feature; arbitrary work is still possible on
`study.to_df()`, it is just not recorded as an analysis.

### 3.8 Result
- the analysis specification it came from (a copy + its hash);
- a **data fingerprint**: a hash of exactly the values the analysis read (after subset and reduce);
- software versions, `computed_at`;
- **timing**: when the analysis was specified (`specified_at`) versus when the values it read were last
  added. The result reports `specified: before data | after data`. Nothing is locked -- an analysis can be
  edited or recreated at any time -- but a question written after seeing the data shows as such;
- the content: estimates, CIs, effect sizes, p-values (corrected and raw), and tables (DataFrames);
- `is_stale(study)`: True when the study's current data no longer has the same fingerprint.

Only the **latest** result per analysis is kept; history is left to version control (the folder form of
`.syn` diffs well under git). Running an analysis twice on unchanged data reuses the stored result (this
replaces mindmap's stats cache).
Figures are drawn on demand from a Result (`result.plot()`), never stored (storing them is a later option).

### 3.9 Attachments
Name → either an embedded file (protocol PDF, consent form template, code archive) or a reference
`{path, sha256, size}` for large external files.

## 4. Storage: `.syn`

A folder, or the same tree in a single zip file (`.syn`, members stored uncompressed):

```
trial.syn
├── manifest.json            format_version, synaptome_version, created_at, software versions
├── study.json               info, protocol, hierarchy (levels), variable dictionary
├── units/<level>.parquet    id, parent_id
├── values/<variable>.parquet  long table: <level id>, <dim coords...>, value
├── analyses/<name>.json     analysis specifications
├── results/<name>/result.json + <table>.parquet
└── attachments/...
```

Every Parquet file also carries its variable definition in its key-value metadata, so a single file copied
out of the study still says what it contains. Any tool reading Parquet (pandas, polars, R `arrow`, MATLAB
`parquetread`, DuckDB) can open the data without synaptome.

## 5. API at three levels of effort

Only values are required; everything else is optional and adds validation or documentation.

```python
import synaptome as syn

# Level 0 -- explore
study = syn.Study("Weight trial")
study.add("weight", df)                      # columns: subject, time, weight -> definition inferred and shown
study.compare("weight", by="group")          # records an exploratory Analysis + its Result

# Level 1 -- structure and validation
study.units.add_level("subject")
study.units.set("subject", subjects_df)      # ids + group/age/sex as subject-level variables
study.variables.define("weight", level="subject", dims=["time"], unit="kg", scale="ratio",
                       range=(20, 300), kind="measured")
study.add("weight", df)                      # strictly validated

# Level 2 -- full protocol, reproducible
study.info.update(investigators=[...], license="CC-BY-4.0", registration="OSF-abc12")
study.protocol.add_analysis(syn.Analysis(
    "primary", question="Does treatment change the weight slope over 12 weeks?",
    outcome="weight", exposure="group", covariates=["age", "sex"],
    reduce={"time": "slope"}, method="regress", status="primary",
))
result = study.run("primary")
result.table; result.plot()
study.save("trial.syn")
```

Shortcuts (`study.compare`, `study.correlate`, `study.plot.*`) build and record an exploratory `Analysis`
behind the scenes, so quick work leaves the same trail as planned work.

Views:
- `study.to_df(variable)`: long table of one variable, optionally joined with unit-level variables;
- `study.table(level="subject", variables=[...])`: wide table, one row per unit (array variables must be
  reduced, e.g. `reduce={"time": "last"}`);
- `study.describe()`: hierarchy, dictionary, counts and missingness.

## 6. The model on four study types

**Case-control.** Level `subject`. Variables at `subject`: `group` (measured: the diagnosis), `age`, `sex`,
`score` (scalar). `compare(score, by=group)` → independent (group is a subject variable).

**Crossover.** Level `subject`. `score` has dims `(condition,)`, condition ∈ {drug, placebo}.
`compare(score, by=condition)` → paired (condition is a dimension of score).

**Longitudinal, two groups.** Level `subject`. `group`, `age`, `sex` at subject; `weight` with dims `(time,)`.
- "Does the curve differ?" → `compare_along(weight, by=group, along=time)` → independent cluster test.
- "Does the slope differ, adjusting for age?" → `regress(weight, exposure=group, covariates=[age],
  reduce={time: slope})`.

**Simulation benchmark (mindmap).** Levels `region > run` (one run per seed). `accuracy` at `run`, with
dims `(method, snr)`, method and snr manipulated.
- `compare(accuracy, by=method, subset={snr: 10}, reduce={run: mean})` → runs averaged per region, then a
  paired comparison across regions (method is a dimension).
- `compare_along(accuracy, by=method, along=snr, reduce={run: mean})` → paired cluster test along SNR.

**Repeated trials (evoked potentials).** Levels `subject > trial`. `group` at subject; `erp` at `trial` with
dims `(time,)`. `compare_along(erp, by=group, along=time, reduce={trial: mean})` → trials averaged into one
evoked response per subject, then an independent cluster test between groups.

**Crossed subjects × stimuli.** Levels `subject`, `stimulus`, `trial < subject * stimulus`. `rt` at `trial`;
`condition` at `stimulus`. `compare(rt, by=condition, reduce={trial: mean}, unit=subject)` → mean rt per
subject per condition (condition reaches the subject through its trials' stimuli), then paired across
subjects.

## 7. Decisions log
- Time points, visits, channels: dimensions of a variable's shape, not unit levels and not variables.
- Validation: strict once a variable is defined (explicitly or by inference from its first values).
- Crossed designs: levels may have several parents; symbolic shorthand `"trial < subject * stimulus"`.
- Repetitions to average (trials, seeds, folds): unit levels; `reduce` collapses them.
- Results: latest only; version history is left to git.
- Pre-specified analyses: not locked for now; specification time vs data time is recorded and reported.
  An optional lock is on the deferred list.
- Custom analysis methods: later, optional.
- Figures: not stored for now.
- Variables reached through the hierarchy (a stimulus variable needed per subject in a crossed design) are
  resolved automatically when exactly one path exists; several paths raise and ask the user to choose.
- Unit ids may repeat under different parents (trial `1` of every subject); they are made unique
  internally by combining them with their parent ids, and stored as given.

## 8. Deferred (keep on the list, optional)
- storing rendered figures in results;
- optional lock on pre-specified analyses once results exist (edits then require an explicit unlock that
  is recorded);
- custom analysis methods by importable dotted path, or registered by name;
- dedicated measurement kinds: matrices (pairwise), predictions (y_true / y_pred), events;
- mixed models (statsmodels as an optional extra);
- export of a `datapackage.json` (Frictionless) for data deposits.

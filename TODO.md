# TODO

## Requests from the mindmap-bem manuscript (2026-11-26)

From `Manuscripts/mindmap-bem`: three BEM methods (mindmap-bem, MNE watershed, MNE FLASH = reference)
on 16 subjects of OpenNeuro ds000117. The manuscript will store every analysis-ready value in one
study (`results/bem.syn`, written by its pipeline) and do all statistics and plots in `index.qmd` with
synaptome. Until these exist, the pipeline writes tidy CSV tables in the same layout.

Folded into `PLAN.md` on 2026-11-26: each item below names the step that carries it.

### The study (fits the current model, nothing new needed)

- Units: `subject` (16). Every factor is **within subject**, so every comparison is paired.
- Variables (subject level):

  | Variable | dims | dtype | Note |
  |---|---|---|---|
  | `mne_accepted`, `check_bem_ok` | method | bool | validity |
  | `min_gap_mm` | method × layer_pair | float | validity |
  | `surface_distance_mm` | method × layer × direction × stat | float | signed, upper head only |
  | `skull_thickness_mm` | method (FLASH included) | float | upper head |
  | `thickness_error_mm` | method | float | vs FLASH |
  | `rdm`, `lnmag`, `dle_mm` | comparison × sensors × source | float | per source; ~7k sources, a different set per subject (ragged) |
  | `below_baseline` | method × sensors × source | bool | per source |
  | `rdm_depth`, `lnmag_depth` | comparison × sensors × depth_bin | float | median per depth bin (ordered dim) |

  - `comparison` takes the values `mindmap`, `watershed` and `baseline`. `baseline` is the FLASH
    model with another skull conductivity: the error a "reasonable" conductivity uncertainty gives.
  - `sensors` takes the values `eeg`, `mag` and `grad`.
- Watershed is missing in 5 subjects (rejected by MNE). Paired tests must use **complete cases per
  pair**, as DESIGN §5.3 says:
  - mindmap vs baseline: 16 subjects;
  - mindmap vs watershed: 11 subjects.
- *(PLAN 9)* **Size:** about 2 M values (16 × 7k sources × 3 comparisons × 3 sensor types × 3 metrics). Please
  check that `add`, `reduce={"source": "median"}`, save and load stay fast at that size. It is a real
  case of "modest arrays".

### P0: needed for the main claims (numbers)

- [x] **Step 10, questions:** *(PLAN 10)*
  - `study.compare(outcome, by=dim, reference=..., subset={"sensors": "eeg"}, reduce={"source": "median"}, higher_is_better=False)`;
  - paired design read from `by` being a dimension;
  - complete cases per pair.
- [x] **Steps 11–12a, tests and estimates:** *(PLAN 11–12a)*
  - `q.test("wilcoxon", alternative="less" | "two-sided", offset=..., effect_sizes=("hodges_lehmann", "rank_biserial"))`;
  - Holm across pairs and across `sensors` (e.g. by `result.correct` on a combined family, see below);
  - `q.estimate("median", ...)` per group with a CI;
  - `result.table`, `result.vs()`.
- [x] *(PLAN 12a: `syn.correct`)* **Correction across several results.** The main claim is tested once per sensor type
  (EEG, magnetometers, gradiometers): 3 questions or 3 subsets, one family. Needed: a way to
  correct a set of results together, e.g. `syn.correct([r_eeg, r_mag, r_grad], "holm")`. Or one
  question with `sensors` as a stratifying role, giving one row per stratum × pair.
- [x] *(PLAN 12a)* **Formatted tables for Quarto.** `result.to_markdown()` / `to_frame(pretty=True)`, with
  rounded statistics, p values in APA style (`< .001`), "estimate [CI]" in one column and n per row.
  `index.qmd` will show many of them.

### P1: main figures

- [ ] *(PLAN 14b)* **`comparison` view, paired:** one point per subject per group, lines joining a subject's
  points, significance brackets, `annotate=("stars", "effect", "counts")`.
- [x] *(PLAN 14a)* **`violin` / `strip` data views** of a per-source variable, pooled over subjects or one panel
  per subject (`unit=` collapse optional).
- [x] *(PLAN 14a)* **New: ECDF view** (`study.plot.ecdf(var, hue=..., subset=...)`), pooled or per subject with a
  median curve. This is the clearest figure for "mindmap's per-source error is below the baseline's
  for X% of sources": the baseline's and mindmap's curves on one axis.
- [ ] *(PLAN 14b)* **`estimate` forest plot of several results** in one figure (e.g. mindmap vs baseline for
  EEG / magnetometers / gradiometers, plus mindmap vs watershed), one row per result × pair, with
  labels taken from the question titles.

### P2: secondary analyses and figures

- [ ] *(PLAN 10, 12b done; 14b for the view)* **`compare_along` + `cluster_permutation` (paired) + `along` view:** RDM / lnMAG per depth bin
  (distance of the source to the inner skull), curves per comparison, the bins where mindmap
  differs from the baseline marked.
- [x] *(PLAN 14a: `scatter(pair=..., identity=True)`)* **`scatter` with an identity line** (`identity=True`), e.g. skull thickness of each method vs
  FLASH, one point per subject.
- [x] *(PLAN 14a: `agreement`)* **New: Bland–Altman view** (`study.plot.agreement(var, by=method, reference="flash")`):
  mean vs difference, with the bias and 95% limits of agreement. It's the standard figure for
  agreement between methods.

### P3: pre-specified questions

- [x] *(PLAN 13)* **Step 13: `protocol.add_question` and storage in `.syn`, with the timing report.** The
  manuscript's analysis was fixed on 2026-11-26, before the forward metrics were computed for all
  subjects. If the questions can be stored before the data are added, every result would show
  "before data". This is only useful if it lands before the manuscript's metrics run. Otherwise the
  decisions are dated in the manuscript's notes.

### Later

- [ ] *(PLAN Later)* **One-sample tests** (Wilcoxon signed-rank and t against a value, with HL / mean and CI).
  Example: per-subject fraction of sources below the baseline vs 0.5. The engine only has two-sample
  paired tests. A workaround is a paired test against a constant column, which is clumsy.
- [x] *(PLAN 12a)* **McNemar in the registry** for a binary paired outcome. Example: MNE acceptance, mindmap vs
  watershed (5 discordant subjects). The engine function exists.
- [ ] *(PLAN Later, DESIGN §15)* **`Associate`** (deferred in DESIGN §15): correlation of the per-source leadfield error with
  the local skull-thickness error. Not blocking: the manuscript can bin and use `compare_along`
  instead.

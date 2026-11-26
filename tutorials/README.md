# Tutorials

Jupyter notebooks that teach synaptome (the `mindmap-synaptome` package) step by step, for researchers who
know pandas. Read them in order;
each one says at the top what you need to know first.

**First time?** [00 · Setup](00_setup.ipynb) shows how to install synaptome and Jupyter with conda, venv
or uv. In short, from the repository folder, in an environment of your own:

```bash
pip install -e . jupyterlab
jupyter lab tutorials
```

To check that every notebook runs (as CI does): `pip install -e ".[dev]"`, then `pytest --nbmake tutorials`.

| # | Notebook | What you will learn |
|---|---|---|
| 00 | [Setup](00_setup.ipynb) | Installing synaptome and Jupyter (conda, venv or uv) and checking that it works |
| 01 | [Quickstart](01_quickstart.ipynb) | From a DataFrame to a saved study, a first question, test and figure |
| 02 | [Units and variables](02_units_and_variables.ipynb) | Levels of units (nested and crossed), units vs dimensions, defining variables, replicate variables |
| 03 | [Adding values](03_adding_values.ipynb) | Tables, arrays and single values; unknown ids, overwrites, failed additions |
| 04 | [Selecting and reshaping](04_selecting_and_reshaping.ipynb) | Views as DataFrames; reducing curves and repetitions (`reduce=`); `select`, `drop`, `rename`, `copy`, `concat` |
| 05 | [Save and share](05_save_and_share.ipynb) | Identity, protocol and its questions, attachments; `.syn` files, `peek`, partial loading |
| 06 | [Array statistics](06_array_statistics.ipynb) | Tests with margins, estimates and intervals, bootstrap, correction, cluster permutation on plain arrays |
| 07 | [Toy studies](07_toy_studies.ipynb) | Ready-made studies for eight common designs from `synaptome.datasets`, and the effects planted in them |
| 08 | [Questions](08_questions.ipynb) | Asking what to compare on which data; paired vs independent from where the factor lives; reductions, complete cases per pair |
| 09 | [Estimates](09_estimates.ipynb) | How large: differences and per-group values with confidence intervals, refused estimates, `vs()`, checking and saving results |
| 10 | [Tests and corrections](10_tests_and_corrections.ipynb) | Tests per pair with effect sizes, one-sided and margin tests, refused tests, omnibus tests, normality and `describe`, Holm within and across results, `vs()`, serial correlation, tables for papers |
| 11 | [Comparing along a dimension](11_comparing_along_a_dimension.ipynb) | Curves per unit, estimates per coordinate, the cluster permutation test, correction families, `verdict` and `curve` |
| 12 | [Pre-registration](12_preregistration.ipynb) | Questions written before the data, stored in the study; results timed "before data" / "after data" / "not pre-specified"; logged amendments |
| 13 | [Plotting](13_plotting.ipynb) | Data views (pooled vs one value per unit, lines, ECDF, Bland–Altman, scatter with identity), result views (brackets, differences, forest, normality, omnibus), styles and stable colours |

The same tutorials, executed, are in the [documentation site](https://ninoherve.github.io/mindmap-synaptome/).

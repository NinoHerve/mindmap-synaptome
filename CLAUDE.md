# synaptome — working instructions

synaptome is a Python library (src layout, `src/synaptome/`; distributed as `mindmap-synaptome`, imported as
`synaptome`) that keeps a study's analysis-ready data in
one object, with questions, tests, estimates and plots on top. Read these before working:

- `DESIGN.md`: the source of truth for the model and API.
- `PLAN.md`: the build order. Each step lists its tasks, the tests and the tutorial work it requires.
- `ARCHITECTURE.md`: where things live today.

mindmap (`/home/nino/Code/mindmap/mindmap/metric`, `mindmap/core/stats.py`) is **reference code only**:
read it to port behaviour, never import from it.

## Commands

```bash
uv sync --extra dev                        # environment
uv run pytest                              # unit tests (warnings are errors)
uv run pytest --nbmake tutorials           # run every tutorial
uvx ruff format . && uvx ruff check .      # format + lint
```

## "Do the next step"

When asked to perform the next step (or a named step):

1. **Find it.** Take the first step in `PLAN.md` with unchecked boxes, unless a step is named. Read its tasks,
   its **Tests** and **Tutorial** lines, the `DESIGN.md` sections it cites, and the mindmap reference files
   it lists.
2. **Settle open points.** If an ambiguity changes the public API, ask before coding. Otherwise decide, and
   record a non-obvious decision in `DESIGN.md` §14 (decisions log) with today's date.
3. **Implement** the tasks of the step, and only those. Leave later steps' work for later.
4. **Write tests** (see below). Every task of the step is covered.
5. **Update tutorials** (see below), as listed in the step's **Tutorial** line.
6. **Update docs.** Docstrings for every public name. Edit `ARCHITECTURE.md` where it is now wrong or
   incomplete (components table, "where do I change X", decisions), and bump its `last_updated`.
7. **Verify.** `ruff format`, `ruff check`, `pytest` and `pytest --nbmake tutorials` must all pass. Never
   tick a box on red.
8. **Tick the boxes** in `PLAN.md` for what is done; leave unfinished tasks unticked and say why.
9. **Report** in a few bullets: what was built, decisions taken, anything skipped or deferred, and a
   proposed commit message. Do not commit unless asked.

## Code conventions

- **Layers import downward only:** `engine` ← `study`/`io` ← `questions` ← `estimates`/`hypotheses` ←
  `results` ← `plot` (DESIGN §3). `engine/` never imports pandas-level study code.
- Match the surrounding code: NumPy-style docstrings with `Parameters` / `Returns`, type hints,
  `from __future__ import annotations`, line length 110.
- Errors name the problem and the fix: `"Variable 'weight' has dimensions ['time'], not ['visit']."`.
- No caches and no stored results: results are values (DESIGN §2.7). Memoizing on a question object is fine.
- New runtime dependencies only after asking. Optional extras are fine to propose.
- Public names are exported from the package `__init__.py` with `__all__`.

## Tests

- One file per module: `tests/unit/test_<package>_<module>.py` (e.g. `test_engine_intervals.py`).
  Shared fixtures go in `tests/conftest.py`.
- Cover, for each feature:
  - **behaviour** on a small hand-checkable example;
  - **reference values**: against SciPy, a published example, or an exact computation (enumeration for
    permutation tests, closed form for intervals);
  - **errors**: each guard rail raises the documented error, with `pytest.raises(..., match=...)`;
  - **edge cases**: NaN, empty input, a single unit or group, ties, ragged coordinates;
  - **round trips** for anything serialized (`to_dict`/`from_dict`, `.syn`, `result.save`).
- From step 9 on, use `synaptome.datasets` toy studies, and check that planted effects are found and null
  effects are not (seeded, so tests are deterministic).
- Statistical randomness is always seeded. Keep the suite fast (< 1 min): small `n_boot` / `n_permutations`
  in tests, with one slower `@pytest.mark.slow` check where precision matters.
- `filterwarnings = ["error"]`: a test expecting a warning uses `pytest.warns`.

## Tutorials

- Jupyter notebooks in `tutorials/`, named `NN_topic.ipynb`, listed in order in `tutorials/README.md`.
  The planned set and the step that creates or extends each are in `PLAN.md` ("Tutorials").
- Create notebooks programmatically with `nbformat` (a throwaway script in the scratchpad, not in the
  repo), then run them with `pytest --nbmake`. Commit them **without outputs**.
- Each notebook: a first markdown cell saying what the reader will learn and what they need to know first;
  short code cells, each preceded by one or two sentences on *why*; a closing cell pointing to the next
  tutorial. Run top to bottom in under 30 s.
- Data: small inline DataFrames until step 9, then `synaptome.datasets`.
- When a step changes an API used by an existing tutorial, update that tutorial in the same step.
- Write for a researcher who knows pandas but not synaptome: plain language, no internal names
  (`_uid`, registries) unless the tutorial is about them.

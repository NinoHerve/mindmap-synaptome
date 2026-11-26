"""
Toy studies with planted effects, one generator per study type (DESIGN.md section 13).

Each function returns a new, seeded `Study`; its planted effects (real and null) are listed in its
docstring and in `study.info.extra["planted"]`.

```python
>>> import synaptome as syn
>>> study = syn.datasets.crossover(n_subjects=24, seed=1)
>>> study.info.extra["planted"][0]["value"]
5.0
```
"""

from .toy import (
    case_control,
    crossed,
    crossover,
    longitudinal,
    method_comparison,
    repeated_trials,
    simulation_benchmark,
    timepoint_pairing,
)

__all__ = [
    "case_control",
    "crossed",
    "crossover",
    "longitudinal",
    "method_comparison",
    "repeated_trials",
    "simulation_benchmark",
    "timepoint_pairing",
]

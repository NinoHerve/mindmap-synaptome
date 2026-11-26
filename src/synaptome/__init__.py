"""
synaptome -- collect, store, and share all the metrics from a research study
as one portable object, with statistics and plots on demand.
"""

from . import datasets
from .io import load, peek
from .results import correct, load_result
from .study import InferenceNotice, Study, concat

__version__ = "0.1.0.dev0"

__all__ = [
    "InferenceNotice",
    "Study",
    "__version__",
    "concat",
    "correct",
    "datasets",
    "load",
    "load_result",
    "peek",
]

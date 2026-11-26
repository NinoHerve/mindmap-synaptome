"""
synaptome -- collect, store, and share all the metrics from a research study
as one portable object, with statistics and plots on demand.
"""

from . import datasets
from .io import load, peek
from .results import correct, load_result
from .study import InferenceNotice, Study, concat

__version__ = "0.1.0.dev0"


def __getattr__(name: str):
    # `synaptome.plot` is imported on first use, so `import synaptome` doesn't load matplotlib.
    if name == "plot":
        import importlib

        return importlib.import_module(".plot", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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
    "plot",
]

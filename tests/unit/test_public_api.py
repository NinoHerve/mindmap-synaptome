import importlib
import inspect
import subprocess
import sys

import pytest

PACKAGES = [
    "synaptome",
    "synaptome.study",
    "synaptome.questions",
    "synaptome.estimates",
    "synaptome.hypotheses",
    "synaptome.results",
    "synaptome.plot",
    "synaptome.datasets",
    "synaptome.io",
    "synaptome.engine",
]


def _public(package):
    module = importlib.import_module(package)
    return [(name, getattr(module, name)) for name in module.__all__]


@pytest.mark.parametrize("package", PACKAGES)
def test_every_public_name_exists_and_is_documented(package):
    missing = []
    for name, obj in _public(package):
        documentable = inspect.isclass(obj) or inspect.isfunction(obj) or inspect.ismodule(obj)
        if documentable and not (inspect.getdoc(obj) or "").strip():
            missing.append(name)
    assert not missing, f"{package}: public names without a docstring: {missing}"


@pytest.mark.parametrize("package", PACKAGES)
def test_public_methods_are_documented(package):
    missing = []
    for name, obj in _public(package):
        if not inspect.isclass(obj):
            continue
        for attr, member in vars(obj).items():
            if attr.startswith("_") or not (inspect.isfunction(member) or isinstance(member, property)):
                continue
            target = member.fget if isinstance(member, property) else member
            if not (inspect.getdoc(target) or "").strip():
                missing.append(f"{name}.{attr}")
    assert not missing, f"{package}: public methods without a docstring: {missing}"


def test_import_does_not_load_matplotlib():
    code = "import sys, synaptome; print('matplotlib' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"

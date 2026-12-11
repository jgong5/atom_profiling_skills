import importlib
import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "skills" / "l1-serving" / "runtime"), str(ROOT / "skills" / "l1-serving"), str(ROOT / "shared")]


@pytest.fixture
def sp():
    """The host view's modules (sp.load(name) imports one of them); check and catalog loaded."""
    return types.SimpleNamespace(
        check=importlib.import_module("hostview.attach.check"),
        catalog=importlib.import_module("atom_sysprof_catalog"),
        load=importlib.import_module,
    )


def _has(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


@pytest.fixture
def tp_bin() -> str:
    """trace_processor_shell from ATOM_SYSPROF_TP_BIN, else skip the test (never a silent pass)."""
    path = os.environ.get("ATOM_SYSPROF_TP_BIN") or ""
    if not path or not os.access(path, os.X_OK):
        pytest.skip("trace_processor_shell not found (ATOM_SYSPROF_TP_BIN)")
    if not _has("perfetto"):
        pytest.skip("the perfetto Python package is not importable (PYTHONPATH)")
    return path

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "skills" / "l3-kernel-pipeline"), str(ROOT / "shared")]


@pytest.fixture
def flydsl_path():
    """A ktrace-capable FlyDSL python_packages directory from ATOM_L3_FLYDSL, else skip (never a silent pass).

    The flydsl modules and sys.path the test started with are restored after it."""
    path = os.environ.get("ATOM_L3_FLYDSL") or ""
    if not path or not os.path.isfile(os.path.join(path, "flydsl", "expr", "ktrace.py")):
        pytest.skip("no ktrace-capable FlyDSL build (ATOM_L3_FLYDSL)")
    saved_path = sys.path[:]
    saved = {k: v for k, v in sys.modules.items() if k.split(".")[0] == "flydsl"}
    yield path
    sys.path[:] = saved_path
    for k in [k for k in sys.modules if k.split(".")[0] == "flydsl"]:
        del sys.modules[k]
    sys.modules.update(saved)

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Service-level profiling for ATOM: one Perfetto trace per run.

Humans open the trace in the Perfetto UI; agents query the same file with
trace processor SQL (the ``atom`` PerfettoSQL package under ``sql/``).
Importing this package must stay cheap: no torch, no ``atom.utils``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "runtime"))

CONTRACT = "atom.sysprof.v0"


def source_digest(root=None) -> str:
    """The first 16 hex of a sha256 over the package's .py and .sql files (path and bytes, sorted), then the
    repository's ``shared/aiperf_log.py`` that ``aiperf.py`` reads, the skill's ``l1_timeline.py`` that the phase
    summary calls, then the sibling ``runtime/*.py`` that the package imports (the launch-argument parser among
    them): which source wrote a page, also from a copy outside git that keeps the repository layout."""
    import hashlib

    root = Path(root or Path(__file__).parent)
    h = hashlib.sha256()
    for f in sorted(p for p in root.rglob("*") if p.suffix in (".py", ".sql") and "__pycache__" not in p.parts):
        h.update(f.relative_to(root).as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
    h.update(b"shared/aiperf_log.py\0" + (root.resolve().parents[2] / "shared" / "aiperf_log.py").read_bytes() + b"\0")
    h.update(b"l1_timeline.py\0" + (root.resolve().parent / "l1_timeline.py").read_bytes() + b"\0")
    for f in sorted((root.resolve().parent / "runtime").glob("*.py")):
        h.update(b"runtime/" + f.name.encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()[:16]

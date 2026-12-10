# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""sysprof start-up gate: put this directory on PYTHONPATH of the ATOM server (before any other sitecustomize dir).

With ATOM_SYSPROF_SPANS=1 it installs the attach hook (atom_sysprof_spans.py and
atom_sysprof_catalog.py, next to this file) in every Python process of the server, then
runs the next sitecustomize on sys.path after this dir that has not run: a site's own hook
dir, which may chain the image's own. A hook that skips only its own dir can chain back
here; this run then goes on to the image's. Each runs once, in either PYTHONPATH order.
"""

import importlib.machinery
import importlib.util
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_argv = getattr(sys, "orig_argv", [])
if not (_argv[_argv.index("-m") + 1] if "-m" in _argv[:-1] else "").startswith("hostview"):
    # a server, not $SP itself: the skill's <skill-dir> (the hostview package) stays off a server's path
    sys.path[:] = [p for p in sys.path
                   if not os.path.isfile(os.path.join(p or os.curdir, "hostview", "__main__.py"))]
_ran = sys.__dict__.setdefault("_atom_sysprof_gate_ran", set())  # dirs whose sitecustomize ran
if _here not in _ran and os.environ.get("ATOM_SYSPROF_SPANS") == "1":
    try:
        import atom_sysprof_spans

        atom_sysprof_spans.install()
    except Exception as _e:  # noqa: BLE001 - the server starts without spans, never not at all
        print(f"[sysprof] attach hook not installed: {_e!r}", file=sys.stderr)
_ran.add(_here)
_dirs = [os.path.abspath(p or os.curdir) for p in sys.path]
_i = _dirs.index(_here) + 1 if _here in _dirs else len(_dirs)
_next = [p for p, d in zip(sys.path[_i:], _dirs[_i:], strict=True) if d not in _ran]
_spec = importlib.machinery.PathFinder.find_spec("sitecustomize", _next)
if _spec is not None and _spec.loader is not None and _spec.origin:
    _ran.add(os.path.dirname(os.path.abspath(_spec.origin)))
    _spec.loader.exec_module(importlib.util.module_from_spec(_spec))

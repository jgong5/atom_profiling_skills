# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""KTRACE capture overlay: put this directory first on PYTHONPATH of the traced command only.

With FLYDSL_KTRACE_DUMP_DIR set, every Python process enters ktrace.capture("ktrace_<pid>") at
start-up, FlyDSL's own FLYDSL_KTRACE_* variables choosing blocks and buffer size. At exit it
calls the capture's export() and writes ktrace_<pid>.json.gz (pid, device, flydsl path and
version, name table, launches, raw records) into that directory, or ktrace_<pid>.error with the
message on any exception; a process with no records writes nothing. Then it runs the next
sitecustomize on sys.path after this dir that has not run, as
skills/l1-serving/runtime/sitecustomize.py does, so each runs once.
"""

import atexit
import gzip
import importlib.machinery
import importlib.util
import json
import os
import sys


def _write(out, name, data):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, name), "wb") as f:
        f.write(data)


def _fail(out, pid, e):
    try:
        _write(out, f"ktrace_{pid}.error", f"{e!r}\n".encode())
    except Exception as e2:  # noqa: BLE001 - the traced process never stops for its trace
        print(f"[ktrace] ktrace_{pid}.error not written: {e2!r}", file=sys.stderr)


def _finish(cap, out, pid):
    try:
        cap.__exit__(None, None, None)
        # shortcut: _records and _names are private, FlyDSL has no public accessor yet; replace once #208 adds one
        if not cap._records:
            return
        cap.export()
        import flydsl
        import torch

        doc = {"pid": pid, "device": torch.cuda.current_device(),
               "flydsl": {"path": os.path.dirname(os.path.dirname(os.path.abspath(flydsl.__file__))),
                          "version": flydsl.__version__},
               "names": cap._names, "launches": cap.launches(), "records": cap._records}
        _write(out, f"ktrace_{pid}.json.gz", gzip.compress(json.dumps(doc).encode()))
    except Exception as e:  # noqa: BLE001 - overflow and truncation land here too
        _fail(out, pid, e)


_here = os.path.dirname(os.path.abspath(__file__))
_ran = sys.__dict__.setdefault("_atom_ktrace_overlay_ran", set())  # dirs whose sitecustomize ran
if _here not in _ran:
    _out = os.environ.get("FLYDSL_KTRACE_DUMP_DIR")
    if not _out:
        print("[ktrace] FLYDSL_KTRACE_DUMP_DIR is not set: this process is not traced", file=sys.stderr)
    else:
        _pid = os.getpid()
        try:
            from flydsl.expr import ktrace

            _cap = ktrace.capture(f"ktrace_{_pid}")
            _cap.__enter__()
            atexit.register(_finish, _cap, _out, _pid)
        except Exception as _e:  # noqa: BLE001 - the process runs untraced, never not at all
            _fail(_out, _pid, _e)
_ran.add(_here)
_dirs = [os.path.abspath(p or os.curdir) for p in sys.path]
_i = _dirs.index(_here) + 1 if _here in _dirs else len(_dirs)
_next = [p for p, d in zip(sys.path[_i:], _dirs[_i:], strict=True) if d not in _ran]
_spec = importlib.machinery.PathFinder.find_spec("sitecustomize", _next)
if _spec is not None and _spec.loader is not None and _spec.origin:
    _ran.add(os.path.dirname(os.path.abspath(_spec.origin)))
    _spec.loader.exec_module(importlib.util.module_from_spec(_spec))

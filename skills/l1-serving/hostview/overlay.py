# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The site overlay named by $ATOM_SYSPROF_OVERLAY: names a site's build or kit uses that the public code does not
ship, validated once a process."""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

OVERLAY_ENV = "ATOM_SYSPROF_OVERLAY"  # a directory of site-specific names (see overlay())


def overlay(name: str | None = None):
    """The overlay directory named by $ATOM_SYSPROF_OVERLAY (None when unset); with ``name``, that
    file or directory inside it (None when absent). It holds names a site's build or kit uses
    and the public code does not ship: ``logs.json`` (log fields and line patterns per module), an
    ``atom_overlay`` SQL package (replaces the shipped empty one). Readers go through overlay_check()."""
    d = os.environ.get(OVERLAY_ENV)
    if not d:
        return None
    p = Path(d) / name if name else Path(d)
    return p if p.exists() else None


_OVERLAY: dict = {}  # overlay_check()'s result per overlay dir: validated once a process


def _check_logs(logs) -> list[str]:
    """Problems of a logs.json, every level type-checked: the modules' entries the code reads (capacity patterns,
    storeload fields)."""
    import re

    from hostview.capacity import LAUNCHER_GROUPS
    from hostview.storeload import FIELD_TYPES

    if not isinstance(logs, dict):
        return [f"logs.json: {type(logs).__name__}, not an object"]
    out = []
    cap = logs.get("capacity", {})
    if not isinstance(cap, dict):
        out.append(f"capacity: {type(cap).__name__}, not an object of patterns")
        cap = {}
    for k, v in cap.items():
        if not isinstance(v, str):
            out.append(f"capacity pattern {k!r}: {type(v).__name__}, not a string")
            continue
        try:
            missing = sorted(set(LAUNCHER_GROUPS.get(k, ())) - set(re.compile(v).groupindex))
        except re.error as e:
            out.append(f"capacity pattern {k!r}: {e}")
            continue
        if missing:
            out.append(f"capacity pattern {k!r} has no named group {', '.join(missing)}")
    sl = logs.get("storeload", {})
    fl = sl.get("fields", {}) if isinstance(sl, dict) else sl
    if not isinstance(fl, dict):
        out.append(f"storeload{'' if fl is sl else ' fields'}: {type(fl).__name__}, not an object")
        fl = {}
    for k, v in fl.items():
        if not (isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and isinstance(v[1], str)
                and v[1] in FIELD_TYPES):
            out.append(f"storeload field {k!r}: {v!r} is not [key, one of {', '.join(FIELD_TYPES)}]")
    return out


def _check_sql(o: Path) -> str | None:
    """Why the overlay's atom_overlay package is not used (None when it is good): in a throwaway trace processor (an
    empty trace: the public tables, no rows) its patterns.sql must INCLUDE, give the columns the modules read, and the
    public modules that read it must INCLUDE with it."""
    if not (o / "patterns.sql").is_file():
        return "atom_overlay/ has no patterns.sql"
    from perfetto.trace_processor import TraceProcessor, TraceProcessorConfig

    from hostview.query import SQL_PKG

    users = sorted(p.stem for p in SQL_PKG.glob("*.sql") if "INCLUDE PERFETTO MODULE atom_overlay." in p.read_text())
    tp = None
    try:
        tp = TraceProcessor(trace=io.BytesIO(b"\x0a\x00"),  # one empty packet
                            config=TraceProcessorConfig(bin_path=os.environ.get("ATOM_SYSPROF_TP_BIN") or None,
                                                        add_sql_packages=[str(SQL_PKG), str(o)]))
        tp.query("INCLUDE PERFETTO MODULE atom_overlay.patterns")
        tp.query("SELECT module, kind, pattern FROM atom_overlay_pattern LIMIT 0")
        for m in users:
            tp.query(f"INCLUDE PERFETTO MODULE atom.{m}")
    except Exception as e:  # noqa: BLE001 - a bad overlay is dropped, never fatal
        err = [x.strip() for x in str(e).strip().splitlines() if x.strip()]
        return f"atom_overlay/patterns.sql does not load: {err[-1] if err else type(e).__name__}"
    finally:
        if tp is not None:
            tp.close()
    return None


def overlay_check() -> dict:
    """The overlay validated once: {"logs": the logs.json object, "sql": the atom_overlay dir or None, "problems"}. A bad
    part (logs.json unreadable or not as the modules read it; atom_overlay whose patterns.sql is missing or does not
    load with the columns the modules read) is dropped, as if unset, and each problem printed on stderr once; the
    page or the import log repeats them (overlay_problems)."""
    d = os.environ.get(OVERLAY_ENV) or ""
    if d in _OVERLAY:
        return _OVERLAY[d]
    res: dict = {"logs": {}, "sql": None, "problems": []}
    f, o = overlay("logs.json"), overlay("atom_overlay")
    if d and not Path(d).is_dir():
        res["problems"].append(f"{d} is not a directory")
    if f:
        try:
            logs = json.loads(f.read_text())
            bad = _check_logs(logs)
        except (OSError, ValueError) as e:
            logs, bad = None, [f"logs.json unreadable: {e}"]
        except Exception as e:  # noqa: BLE001 - a bad overlay is dropped, never fatal
            logs, bad = None, [f"logs.json not checked: {type(e).__name__}: {e}"]
        if bad:
            res["problems"] += [f"{p}: logs.json not used" for p in bad]
        else:
            res["logs"] = logs
    if o:
        why = _check_sql(o)
        if why:
            res["problems"].append(f"{why}: the shipped patterns are used")
        else:
            res["sql"] = o
    for p in res["problems"]:
        print(f"sysprof: overlay {d}: {p}", file=sys.stderr)
    _OVERLAY[d] = res
    return res


def overlay_problems() -> list[str]:
    """Why parts of the overlay were dropped ([] when it is unset or good)."""
    return [f"overlay {os.environ.get(OVERLAY_ENV)}: {p}" for p in overlay_check()["problems"]]


def overlay_logs(module: str) -> dict:
    """The overlay's log fields and line patterns of ``module`` ({} without an overlay or with a bad logs.json)."""
    return overlay_check()["logs"].get(module, {})

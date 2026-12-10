# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A trace opened in trace_processor ($ATOM_SYSPROF_TP_BIN) with the ``atom`` SQL package and the overlay's, and its
rows: what the CLI and every analysis module read a trace through."""

from __future__ import annotations

import functools
import os
import sqlite3
from pathlib import Path

from hostview.overlay import overlay_check

SQL_PKG = Path(__file__).parent / "sql" / "atom"


@functools.cache
def thresholds() -> dict[str, float]:
    """atom_threshold's values by name (sql/atom/thresholds.sql), read once: the table's SELECT run by sqlite3."""
    sql = (SQL_PKG / "thresholds.sql").read_text()
    body = sql.partition("CREATE PERFETTO TABLE atom_threshold")[2].partition(" AS\n")[2].partition(";\n")[0]
    with sqlite3.connect(":memory:") as db:
        return {name: value for name, value, *_ in db.execute(body)}


def sql_packages() -> list[str]:
    """The atom package and the atom_overlay package: the overlay's when it has one, else the shipped one."""
    o = overlay_check()["sql"]
    return [str(SQL_PKG), str(o or SQL_PKG.parent / "atom_overlay")]


def _tp(trace: str):
    from perfetto.trace_processor import TraceProcessor, TraceProcessorConfig

    cfg = TraceProcessorConfig(
        bin_path=os.environ.get("ATOM_SYSPROF_TP_BIN") or None,
        add_sql_packages=sql_packages(),
    )
    return TraceProcessor(trace=trace, config=cfg)


def _rows(tp, sql: str) -> list[dict]:
    return [dict(r.__dict__) for r in tp.query(sql)]

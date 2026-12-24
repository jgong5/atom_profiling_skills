# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Identify launch topologies unsupported by the existing PP-oriented reports."""

from __future__ import annotations

import json
import shlex
from pathlib import Path

import launchfacts


def guard_from_launch(launch: dict) -> dict:
    """Return explicit evidence for multiple attention DP ranks in one server."""
    affected = []
    for name, row in sorted(launch.items()):
        argv = row.get("argv") or []
        if isinstance(argv, str):
            argv = shlex.split(argv)
        dp = launchfacts.option(argv, ("--data-parallel-size",))
        tp = launchfacts.option(argv, ("--tensor-parallel-size",))
        dp_attention = launchfacts.option(argv, ("--enable-dp-attention",)) is not None
        try:
            dp_size, tp_size = int(dp or 1), int(tp or 1)
        except (ValueError, TypeError):
            affected.append({"server": name, "reason": "parallel size in launch argv cannot be parsed"})
            continue
        if dp_size > 1 or (dp_attention and tp_size > 1):
            affected.append({"server": name, "data_parallel_size": dp_size,
                             "tensor_parallel_size": tp_size, "dp_attention": dp_attention})
    if not affected:
        return {}
    return {
        "status": "not judged",
        "reason": "DP attention or multiple DP ranks are unsupported by the PP-oriented derived reports. "
                  "Producer tracks can combine DP ranks while decode row counts can select DP0. "
                  "Use metrics-summary with complete labels, Store operation logs and per-GPU telemetry.",
        "affected_servers": affected,
        "suppressed": ["limiting role", "GPU-compute-bound verdict", "producer ceiling", "capacity ledger",
                       "PP stage pacing", "decode fill and gap", "D6 comparisons", "gain estimates", "L2 target",
                       "report-panel TTFT split and latency", "per-instance report means", "report anomaly regimes",
                       "automatic trace comparison", "rank-pool Store capacity and stranded-object verdicts"],
    }


def guard_from_trace(tp) -> dict:
    from hostview.verdict import _instants

    launch = {row.get("key") or row.get("tag") or row.get("name"): row
              for row in _instants(tp, "atom.launch") if row.get("kind") == "server"}
    return guard_from_launch(launch)


def guard_from_recording(root: Path) -> dict:
    """Read local archived launch snapshots without altering the recording."""
    root = Path(root)
    try:
        manifest = json.loads((root / "run.json").read_text())
    except (OSError, ValueError):
        return {}
    launch = {}
    for server in manifest.get("servers") or []:
        snapshot = server.get("snapshot")
        if not snapshot:
            continue
        try:
            launch[server.get("name") or snapshot] = json.loads((root / snapshot).read_text())
        except (OSError, ValueError):
            continue
    return guard_from_launch(launch)


def guarded_card_rows(rows: list[dict], guard: dict) -> list[dict]:
    """Keep client and coverage facts while withholding unaudited DP-derived rows."""
    if not guard:
        return rows
    safe = {"run", "not measured", "export problems"}
    out = [{"ord": 0, "section": "topology", "item": "derived reports", "value": "not judged",
            "note": guard["reason"]}]
    for row in rows:
        if row["section"] in safe:
            out.append(row)
        else:
            out.append({**row, "value": "not judged", "note": guard["reason"]})
    return out

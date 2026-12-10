# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Process names and labels (contract section 4).

Name ``"<node> · <label>"``; label by role: ``EngineCore_PP0 (head)``,
``EngineCore_PP3``, ``TP0 (stage 3)``, ``pd-send pp3``, ``EngineCore``,
``TP5``. Labels ``node= role= title= pid= host=`` and ``stage= rank=`` when
known. The SQL (``atom.procs``) reads role / stage / rank back from the labels.
"""

from __future__ import annotations

import re

from hostview.export.nodedir import ProcRec

_PP = re.compile(r"_PP(\d+)\b|-pp(\d+)\b", re.IGNORECASE)
_TP = re.compile(r"\bTP(\d+)")
# The roles' span-name prefixes (role catalogs): a process without a role record
# is named by the spans it recorded.
PREFIX_ROLE = (("head.", "pp_head"), ("stage.", "pp_stage"), ("runner.", "runner"), ("pd.", "pd_send"), ("ec.", "engine_core"))
ROLE_ORDER = {"api": 5, "pp_head": 10, "engine_core": 10, "pp_stage": 10, "runner": 40, "pd_send": 140}


def role_from_labels(labels: list[str]) -> str:
    for prefix, role in PREFIX_ROLE:
        if any(lb.startswith(prefix) for lb in labels):
            return role
    return ""


def fill_stage_rank(procs: dict[str, ProcRec]) -> None:
    """stage / rank from titles ("ATOM::EngineCore_PP3", "ATOM::TP0", "ATOM::pd-send-pp3");
    a runner inherits its stage from its parent EngineCore."""
    for r in procs.values():
        m = _PP.search(r.title or "")
        if r.stage is None and m:
            r.stage = int(m.group(1) or m.group(2))
        if r.stage is None and r.role == "pp_head":
            r.stage = 0
        m = _TP.search(r.title or "")
        if r.rank is None and m:
            r.rank = int(m.group(1))
    by_pid = {r.pid: r for r in procs.values()}
    for r in procs.values():
        parent = by_pid.get(r.ppid)
        if r.stage is None and parent is not None and parent.role in ("pp_head", "pp_stage"):
            r.stage = parent.stage


def label(r: ProcRec) -> str:
    st = r.stage
    if r.role == "pp_head":
        return f"EngineCore_PP{st or 0} (head)"
    if r.role == "pp_stage":
        return f"EngineCore_PP{st}" if st is not None else "EngineCore_PP?"
    if r.role == "runner":
        tp = f"TP{r.rank}" if r.rank is not None else "TP?"
        return f"{tp} (stage {st})" if st is not None else tp
    if r.role == "pd_send":
        return f"pd-send pp{st}" if st is not None else "pd-send"
    if r.role == "engine_core":
        return "EngineCore"
    if r.role == "api":
        return "API server"
    title = (r.title or "").split()[0] if r.title else ""
    return title.removeprefix("ATOM::") or f"pid {r.pid}"


def labels(r: ProcRec, node_tag: str) -> list[str]:
    out = [f"node={node_tag}", f"role={r.role or 'unknown'}", f"title={r.title}", f"pid={r.pid}", f"host={r.host}"]
    if r.stage is not None:
        out.append(f"stage={r.stage}")
    if r.rank is not None:
        out.append(f"rank={r.rank}")
    if r.key != str(r.pid):
        out.append(f"key={r.key}")
    return out


def order(r: ProcRec) -> int:
    """Sibling order inside a node: head / EngineCores by stage, runners, pd-send."""
    base = ROLE_ORDER.get(r.role, 900)
    st, rk = r.stage or 0, r.rank or 0
    if r.role in ("pp_head", "pp_stage"):
        return base + st
    if r.role == "runner":
        return base + 10 * st + rk
    if r.role == "pd_send":
        return base + st
    return base

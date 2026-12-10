# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Process names and labels, from the catalog's ROLES rows.

Name ``"<node> · <label>"``, the label from the role's row: ``EngineCore_PP0 (head)``,
``EngineCore_PP3``, ``TP0 (stage 3)``, ``pd-send pp3``, ``EngineCore``, ``EngineCore_DP1``, ``TP5``,
``DP1TP0``. Labels ``node= role= title= pid= host=`` and ``stage= stage_source= rank=`` when known. The SQL (``atom.procs``)
reads role / stage / rank back from the labels.
"""

from __future__ import annotations

import string

from atom_sysprof_catalog import ROLES, match_title
from hostview.export.nodedir import ProcRec
from hostview.trace.writer import TraceWriter


def role_from_labels(labels: list[str]) -> str:
    """The role whose span-name prefix the labels carry: a process without a role record is named by its spans."""
    for role, row in ROLES.items():
        if row.get("prefix") and any(lb.startswith(row["prefix"]) for lb in labels):
            return role
    return ""


def fill_stage_rank(recs: dict, parent_of: dict) -> None:
    """Role, stage and rank from the title where the record lacks them, a role's own stage (the PP head's),
    then a process without a stage takes its parent's (a worker its engine's, a sender its worker's); each
    stage keeps where it came from (``stage_source``). ``recs`` and ``parent_of`` (key -> its parent's key) share
    one key space: host pids, or a node dir's record keys."""
    for r in recs.values():
        if r.stage is not None and not r.stage_source:
            r.stage_source = "record"
        m = match_title(r.title or "")
        r.role = r.role or m.get("role", "")
        if m.get("role") == r.role:
            if r.stage is None and m.get("stage") is not None:
                r.stage, r.stage_source = m["stage"], "title"
            r.rank = m.get("rank") if r.rank is None else r.rank
        if r.stage is None and ROLES.get(r.role, {}).get("stage") is not None:
            r.stage, r.stage_source = ROLES[r.role]["stage"], "role"

    def stage(key, depth: int) -> int | None:
        r, parent = recs[key], parent_of.get(key)
        if r.stage is None and parent in recs and parent != key and depth < 8:
            r.stage = stage(parent, depth + 1)
            if r.stage is not None:
                r.stage_source = f"parent ({recs[parent].stage_source})"
        return r.stage

    for key in recs:
        stage(key, 0)


def label(r: ProcRec) -> str:
    fields = {**match_title(r.title or ""), "stage": r.stage, "rank": r.rank, "pid": r.pid}
    for fmt in ROLES.get(r.role, {}).get("label", ()):
        if all(fields.get(f) is not None for _, f, _, _ in string.Formatter().parse(fmt) if f):
            return fmt.format(**fields)
    title = (r.title or "").split()[0] if r.title else ""
    return title.removeprefix("ATOM::") or f"pid {r.pid}"


def labels(r: ProcRec, node_tag: str) -> list[str]:
    out = [f"node={node_tag}", f"role={r.role or 'unknown'}", f"title={r.title}", f"pid={r.pid}", f"host={r.host}"]
    if r.stage is not None:
        out += [f"stage={r.stage}", f"stage_source={r.stage_source}"]
    if r.rank is not None:
        out.append(f"rank={r.rank}")
    if r.key != str(r.pid):
        out.append(f"key={r.key}")
    return out + r.labels


def order(r: ProcRec) -> int:
    """Sibling order inside a node: the role's order, then by stage (and rank for a ranked process)."""
    st, rk = r.stage or 0, r.rank
    return ROLES.get(r.role, {}).get("order", 900) + (st if rk is None else 10 * st + rk)


def describe(w: TraceWriter, r: ProcRec, tag: str, idx: int, trace_pid: int, extra: list[str] = ()) -> int:
    """The process's one descriptor: its name, labels and order."""
    return w.process(trace_pid, f"{tag} · {label(r)}", [*labels(r, tag), *extra], idx * 1000 + order(r))

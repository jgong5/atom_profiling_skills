# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``python -m hostview compare A B``: what moved between two runs (or N).

Each trace's ``atom_metrics`` (``sql/atom/metrics.sql``: one row per metric and
stable scope -- ``stage k``, the node's role tag ``P`` / ``D0``, a process
label -- with the node's host in its own column) is joined on (section,
metric, scope). Two traces give a markdown diff ranked by relative change and
grouped by section, a 'what moved' top 10 and rules that connect the changes;
more traces give a wide table. Beside the trace: an ``atom.agentx`` module's
tables when that module exists, and the engine rows (``atom_metrics_engine``:
producer computed tokens and prefix hits, batch tokens, queue p90, per-token GPU
time, pipeline efficiency, Store loads, decode context, generated tokens,
acceptance, preemptions, P->D p90) read from the trace's engine tracks for a kit
and a skill run alike. An engine row whose series one trace lacks is 'not
comparable: <series> absent on A' (a build that gains a metric is no change).

Two traces also get a verdict line that splits the tok/s/GPU
change into node changed, C changed, load composition changed and a real
gain / regression. Per-token costs are read at matched composition against
references (the stage fit, ``stagefit``: producer ms/step over the fit at the run's tok/step
and ctx/step; the decode index, ``decode_index``: each decode's step at matched N); the
noise band is half the wider IQR of the two runs' per-interval ratios. When
both runs read the same limiting role (``verdict.json`` beside the trace), the
tok/s/GPU ratio is a product of factors (feed or seats, step fullness, request
mix, context per token, slow nodes and the rows they pile up, per-token cost)
and each factor is read as one of those causes; only a role whose host changed
can read the node. The config change: each server's launch argv and filtered
environ (the ``atom.launch`` instants of a skill run), a kit run's sweep env;
a server without a launch snapshot leaves the config not read, and a kit run
against a skill run diffs argv only (config sources differ).
"""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import statistics
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from hostview.cli import SQL_PKG, _rows, _tp

ENGINE = "engine"  # atom_metrics_engine's section
TOK_GPU = "tok/s/GPU (AIPerf records, InferenceX method)"
AGENTX = "agentx"
AGENTX_DETAIL = "agentx (per bucket / band)"
NORM = "per-token cost at matched composition (stage fit / decode index)"
T10_EXCESS = "decode excess ms/step at matched N (decode index)"  # a difference near 0: not ranked by ratio (the index row is)
SECTION_ORDER = (
    "run", ENGINE, NORM, "producer", "producer scheduler", "producer PP stage", "P->D transfer", "decode", "router",
    AGENTX, AGENTX_DETAIL, "Store", "GPU", "GC (engine metrics)", "GC (spans)", "node", "loops (spans)",
    "PP stage host (spans)", "head spans", "pd-send (spans)", "other counters", "process CPU", "threads",
    "threads (kit probe)",
)
DETAIL = {"process CPU", "threads", "threads (kit probe)", AGENTX_DETAIL}  # not in 'what moved'
RESULT = (  # (section, metric, scope): the headline rows
    ("run", TOK_GPU, "run"), ("run", "req/s (client)", "run"), ("run", "TTFT p50", "run"),
    ("run", "TPOT p90", "run"), ("run", "latency mean", "run"), ("run", "requests in flight (client)", "run"),
    ("run", "prompt cached share (client)", "run"), ("run", "uncached prompt tok/s (client, ~ producer computed)", "run"),
    ("producer", "GPU us/token, busiest stage (engine computed tokens)", "P"),
    ("producer", "GPU us/token, busiest stage (client uncached tokens)", "P"),
    ("producer scheduler", "kv blocks held by finished requests (share)", "P"),
    ("P->D transfer", "P->D GB/request (decode NIC rx / client req/s)", "run"),
    ("P->D transfer", "decode prefix hit, all decodes (cached / prompt tokens)", "run"),
)
_NODE = re.compile(r"^(P|D\d+|S\d+|N\d+|R)-([^/\s]+)(?:/\S+)?$")  # a server key <node>/<server> is its node's
_ID_COL = re.compile(r"(^|_)(stage|rank|bin|band|bucket|id|node)(_(lo|hi|from|to))?$|^(lo|hi)(_s)?$")  # keys, not metrics
_RUN_OR_NODE = re.compile(r"^(run|P|D\d+|N\d+)$")


@dataclass
class Metric:
    section: str
    metric: str
    scope: str
    host: str
    value: float
    unit: str = ""
    kind: str = "level"
    better: int = 0
    source: str = ""

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.section, self.metric, self.scope)


@dataclass
class Run:
    path: str
    label: str
    meta: dict = field(default_factory=dict)
    nodes: dict[str, str] = field(default_factory=dict)  # role tag -> host
    rows: dict[tuple[str, str, str], Metric] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    norm: dict = field(default_factory=dict)  # stage fit / decode index readings, the verdict page's role, launches, a kit's sweep env
    absent: dict[tuple[str, str, str], tuple[Metric, str]] = field(default_factory=dict)  # engine rows without a series

    def add(self, m: Metric) -> None:
        if m.value is None or (isinstance(m.value, float) and not math.isfinite(m.value)):
            return
        k, n = m.key, 2
        while k in self.rows:  # two processes with one label: keep both
            k = (m.section, m.metric, f"{m.scope} #{n}")
            n += 1
        m.scope = k[2]
        self.rows[k] = m


# -- loading ---------------------------------------------------------------------
def load(path: str, label: str, kit: bool = True, refs: dict | None = None) -> Run:
    """A trace's rows; ``kit`` also reads the run dir the trace names (a kit run's sweep env and launch argv)."""
    run = Run(path=path, label=label)
    tp = _tp(path)
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.metrics")
        for r in _rows(tp, "SELECT * FROM atom_metrics"):
            run.add(Metric(**{k: r[k] for k in Metric.__dataclass_fields__}))
        for r in _rows(tp, "SELECT * FROM atom_metrics_engine"):
            m = Metric(**{k: r[k] for k in Metric.__dataclass_fields__})
            if m.value is None:
                run.absent[m.key] = (m, r["absent"])
            else:
                run.add(m)
        run.norm["launch"] = _launches(tp)
        for r in _rows(
            tp,
            "SELECT a.key, a.display_value FROM slice s JOIN args a USING (arg_set_id) "
            "WHERE s.name IN ('profiling window', 'atom.contract')",
        ):
            run.meta[r["key"].removeprefix("debug.")] = r["display_value"]
        for r in _rows(tp, "SELECT DISTINCT node FROM atom_process WHERE node != ''"):
            m = _NODE.match(r["node"])
            if m:
                run.nodes[m.group(1)] = m.group(2)
        for m in _agentx(tp, run.notes):
            run.add(m)
        _normalized(tp, run, refs or {})
        run.norm["send_spans"] = _send_spans(tp)
    finally:
        tp.close()
    _side_files(run, kit)
    run.norm["send_mode"] = _send_mode(run)
    return run


SEND_PROCESS_ON = ("1", "true", "yes", "on")


def _send_spans(tp) -> tuple[str | None, str]:
    """The send mode the spans show: pd-send processes (a send subprocess) or pd.xfer on a runner."""
    r = _rows(tp, "SELECT (SELECT count(*) FROM process p JOIN args a ON a.arg_set_id = p.arg_set_id "
                  "WHERE a.key GLOB 'chrome.process_label*' AND a.display_value = 'role=pd_send') AS sp, "
                  "(SELECT count(*) FROM slice WHERE name = 'pd.xfer') AS xfer")[0]
    if r["sp"]:
        return "send process", "pd-send processes in the spans"
    return ("runner", "pd.xfer spans on a runner, no pd-send process") if r["xfer"] else (None, "")


def _send_mode(run: Run) -> tuple[str | None, str]:
    """How the producer sends P->D, (mode, source): 'send process' (ATOM_PD_SEND_PROCESS on) or 'runner' (its send
    workers, ATOM's default): the prefill server's launch env, a kit run's sweep env, else the spans; None unknown."""
    for d in (run.norm.get("launch") or {}).values():
        snap = _snapshot(d) if d.get("kind") == "server" and d.get("role") == "prefill" else None
        if snap is not None:
            x = snap[1].get("ATOM_PD_SEND_PROCESS")
            return ("send process" if str(x).lower() in SEND_PROCESS_ON else "runner",
                    f"{d['name']} launch env ATOM_PD_SEND_PROCESS={'unset (the default 0)' if x is None else x}")
    env = run.norm.get("env") or {}
    if "ATOM_PD_SEND_PROCESS" in env:
        x = env["ATOM_PD_SEND_PROCESS"]
        return "send process" if str(x).lower() in SEND_PROCESS_ON else "runner", f"sweep env ATOM_PD_SEND_PROCESS={x}"
    return run.norm.get("send_spans") or (None, "")


_SEND_PHASE = re.compile(r"pd-send .*(queue|lookup|write|notify|in service)|pd0?_(queue|write|util)|pdsend_\w+\.(queue|write|util)")


def _send_modes_differ(a: Run, b: Run) -> str:
    """'' unless both runs' send modes are known and differ; else the reason their pd-send phases are not compared:
    a send process and a runner's send workers split queue / lookup / write differently."""
    (ma, sa), (mb, sb) = a.norm.get("send_mode") or (None, ""), b.norm.get("send_mode") or (None, "")
    if not ma or not mb or ma == mb:
        return ""
    return (f"send modes differ (A {ma}: {sa}; B {mb}: {sb}): queue, lookup and write are not the same phases across "
            "send modes")


def _launches(tp) -> dict[str, dict]:
    """The trace's atom.launch instants (a skill run's servers, router and services): name -> its args."""
    out: dict[str, dict] = {}
    for r in _rows(tp, "SELECT s.id, a.key, a.display_value FROM slice s JOIN args a USING (arg_set_id) "
                       "WHERE s.name = 'atom.launch'"):
        out.setdefault(r["id"], {})[r["key"].removeprefix("debug.")] = r["display_value"]
    return {d["name"]: d for d in out.values() if d.get("name")}


_WORSE = ("wait", "gap", "latency", "ttft", "tpot", "queue", "held", "gate", "starved", "relocate", "gb_per_req",
          "ktok_per_req", "over_retention", "xfer")
_BETTER = ("hit", "tok_s", "finished_per_s", "retention", "hold_share")


def _guess(name: str) -> tuple[str, str, int]:
    """(kind, unit, better) for a column of a table we do not know, from its name."""
    n = name.lower()
    better = -1 if any(x in n for x in _WORSE) else 1 if any(x in n for x in _BETTER) else 0
    if any(x in n for x in ("share", "ratio", "frac", "hit", "util")):
        return "share", "fraction", better
    base = re.sub(r"_(max|min|mean|avg|p\d+)$", "", n)  # pd_queue_ms_max -> pd_queue_ms
    if base.endswith(("_per_s", "_gbs", "_tok_s")):
        return "rate", "1/s", better
    if base.endswith(("_ms", "_s", "_us")):
        return "time", base.rsplit("_", 1)[1], better
    return "level", "", better


def _agentx(tp, notes: list[str]) -> list[Metric]:
    """The atom.agentx module's tables, when it exists (checked at run time)."""
    f = SQL_PKG / "agentx.sql"
    if not f.exists():
        notes.append("atom.agentx: absent (no sql/atom/agentx.sql): no AgentX rows")
        return []
    from perfetto.trace_processor import TraceProcessorException

    try:
        tp.query("INCLUDE PERFETTO MODULE atom.agentx")
    except TraceProcessorException as e:  # a module that fails on this trace must not stop the diff
        notes.append(f"atom.agentx: not loaded on this trace ({str(e).splitlines()[0][:120]})")
        return []
    names = [n for n in re.findall(r"CREATE\s+PERFETTO\s+(?:TABLE|VIEW)\s+(\w+)", f.read_text(), re.IGNORECASE) if not n.startswith("_")]
    out: list[Metric] = []
    if "atom_agentx_metrics" in names:  # the long format, as atom_metrics
        for r in _rows(tp, "SELECT * FROM atom_agentx_metrics"):
            kind, unit, better = _guess(str(r.get("metric", "")))
            out.append(Metric(
                AGENTX, str(r.get("metric")), str(r.get("scope") or "run"), str(r.get("host") or ""), r.get("value"),
                str(r.get("unit") or unit), str(r.get("kind") or kind), int(r.get("better") if r.get("better") is not None else better),
                "atom_agentx_metrics",
            ))
        notes.append(f"atom.agentx: {len(out)} rows from atom_agentx_metrics")
        return out
    used, skipped = [], []
    for t in names:
        rows = _rows(tp, f"SELECT * FROM {t} LIMIT 21")
        if len(rows) > 20 or re.search(r"minute|10s|series|turn|rule", t):
            skipped.append(t)  # a time series, a per-request table or thresholds, not a window summary
            continue
        keyed = []
        for r in rows:
            keys, host = [], ""
            for c, v in r.items():
                if isinstance(v, str):
                    m = _NODE.match(v)
                    if m:
                        keys.append(m.group(1))
                        host = m.group(2)
                    elif not any(not _NODE.match(k) for k in keys):
                        keys.append(f"{c} {v}")
            keyed.append([keys, host, r])
        if len(rows) > 1 and len({tuple(k) for k, _, _ in keyed}) < len(keyed):
            for k, _, r in keyed:  # string / node keys repeat: the id-like int columns tell the rows apart
                k += [f"{c} {v}" for c, v in r.items() if isinstance(v, int) and not isinstance(v, bool) and _ID_COL.search(c)]
        keyed = [(" · ".join(k) or "run", h, r) for k, h, r in keyed]
        if len({k for k, _, _ in keyed}) < len(keyed):
            skipped.append(t)  # rows its string / id columns do not tell apart
            continue
        used.append(t)
        sec = AGENTX if all(_RUN_OR_NODE.match(k) for k, _, _ in keyed) else AGENTX_DETAIL
        for scope, host, r in keyed:
            for c, v in r.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and not _ID_COL.search(c):
                    kind, unit, better = _guess(c)
                    out.append(Metric(sec, f"{t.removeprefix('atom_agentx_')}.{c}", scope, host, float(v), unit, kind, better, t))
    notes.append(f"atom.agentx: {len(out)} rows from {', '.join(used) or 'no table'}"
                 + (f"; not compared (series, per-request or repeated keys): {', '.join(skipped)}" if skipped else ""))
    return out


# -- comparing -------------------------------------------------------------------
def _floor(m: Metric) -> float:
    """The smallest absolute change that counts (noise floor) for a metric's kind / unit."""
    if m.kind == "share":
        return 0.005
    if m.kind == "cores":
        return 0.05
    if m.kind == "clock":
        return 5.0
    if m.unit == "ms/s":
        return 0.5
    if m.unit == "ms/step":  # decode index excess: the index row carries its relative change
        return 1.0
    if m.unit in ("requests", "sends", "transfers", "workers", "rows"):
        return 0.5
    return 0.0


_CAP = 5.0  # the largest score (|ln| of x150)
_ZERO = 1.5  # score of a change from or to 0, or a sign flip (its size has no ratio): ranks like x4.5


def _score(a: float, b: float) -> float:
    """Rank of a change: |ln(b / a)|, so a halving counts as much as a doubling."""
    if a == b:
        return 0.0
    if a == 0 or b == 0 or a * b < 0:
        return _ZERO
    return min(abs(math.log(b / a)), _CAP)


def _rel(a: float, b: float) -> float:
    if a == 0:
        return 0.0 if b == 0 else math.inf
    return (b - a) / abs(a)


@dataclass
class Row:
    section: str
    metric: str
    scope: str
    unit: str
    kind: str
    better: int
    host_a: str | None
    host_b: str | None
    a: float | None
    b: float | None
    rel: float | None
    flip: bool
    moved: bool
    score: float
    note: str = ""  # 'not comparable: <series> absent on A' (an engine row one trace has no series for)


def diff(a: Run, b: Run, min_rel: float) -> list[Row]:
    out = []
    modes = _send_modes_differ(a, b)
    for k in list(a.rows) + [k for k in b.rows if k not in a.rows]:
        ma, mb = a.rows.get(k), b.rows.get(k)
        m = ma or mb
        if modes and ma and mb and (m.section == "pd-send (spans)" or _SEND_PHASE.search(m.metric)):
            out.append(Row(m.section, m.metric, m.scope, m.unit, m.kind, m.better, ma.host, mb.host, ma.value, mb.value,
                           None, False, False, 0.0, f"not comparable: {modes}"))
            continue
        gone = (a.absent.get(k), "A") if ma is None else (b.absent.get(k), "B") if mb is None else (None, "")
        if gone[0]:  # the other trace runs the role but has no series for it: no change to rank
            out.append(Row(m.section, m.metric, m.scope, m.unit, m.kind, m.better, ma.host if ma else gone[0][0].host,
                           mb.host if mb else gone[0][0].host, ma.value if ma else None, mb.value if mb else None, None,
                           False, False, 0.0, f"not comparable: {gone[0][1]} absent on {gone[1]}"))
            continue
        va, vb = (ma.value if ma else None), (mb.value if mb else None)
        rel, flip, moved, score = None, False, False, 0.0
        if ma and mb:
            rel = _rel(va, vb)
            flip = va * vb < 0
            big = abs(vb - va) > max(_floor(m), 1e-12)
            moved = big and (abs(rel) >= min_rel or flip)
            score = _score(va, vb)
        else:
            v = va if ma else vb
            moved = m.kind == "flag" or abs(v) > max(_floor(m), 1e-12)
            score = _ZERO if moved else 0.0
        out.append(Row(m.section, m.metric, m.scope, m.unit, m.kind, m.better, ma.host if ma else None,
                       mb.host if mb else None, va, vb, rel, flip, moved, score))
    return out


def _fmt(v: float | None) -> str:
    if v is None:
        return "n/a"
    x = abs(v)
    if x >= 1e4:
        return f"{v:,.0f}"
    if x >= 100:
        return f"{v:.1f}"
    if x >= 1:
        return f"{v:.2f}"
    return "0" if x == 0 else f"{v:.3g}"


def _change(r: Row) -> str:
    if r.note:
        return r.note
    if r.a is None or r.b is None:
        return "only in " + ("B" if r.a is None else "A")
    if r.flip:
        return "sign flip"
    if r.a == 0:
        return "new (from 0)" if r.b else "0"
    q = r.b / r.a
    return f"x{q:.1f}" if q >= 2 else f"{100 * r.rel:+.1f}%"


def _verdict(r: Row) -> str:
    if r.a is None or r.b is None or not r.better or r.b == r.a:
        return ""
    return "better" if (r.b - r.a) * r.better > 0 else "worse"


def _host(ha: str | None, hb: str | None) -> str:
    if ha == hb:
        return ha or ""
    return f"{ha or '-'} -> {hb or '-'}"


def _order(section: str) -> int:
    return SECTION_ORDER.index(section) if section in SECTION_ORDER else len(SECTION_ORDER)


class Index:
    """Lookup of a diff's rows by (section, metric, scope)."""

    def __init__(self, rows: list[Row], a: Run, b: Run):
        self.rows, self.a, self.b = rows, a, b
        self.by = {(r.section, r.metric, r.scope): r for r in rows}

    def get(self, section: str, metric: str, scope: str = "run") -> Row | None:
        return self.by.get((section, metric, scope))

    def scopes(self, section: str, metric: str) -> list[Row]:
        return [r for r in self.rows if r.section == section and r.metric == metric]

    def ab(self, r: Row | None, unit: str = "") -> str:
        if r is None:
            return "n/a"
        u = f" {unit}" if unit else ""
        if r.a is None or r.b is None:
            return f"{_fmt(r.a)} -> {_fmt(r.b)}{u}"
        return f"{_fmt(r.a)} -> {_fmt(r.b)}{u} ({_change(r)})"


def _pct(r: Row | None) -> float | None:
    return r.rel if r is not None and r.rel is not None and math.isfinite(r.rel) else None


# -- rules: changes that explain each other ------------------------------------------
def connections(ix: Index) -> list[str]:
    out: list[str] = []
    for rule in (_r_result, _r_little, _r_producer_token, _r_computed, _r_handoff, _r_bytes, _r_gates,
                 _r_decode_nodes, _r_gpu_clock, _r_pacing):
        try:
            out += rule(ix)
        except (TypeError, ZeroDivisionError, ValueError):  # a rule whose inputs are partial says nothing
            continue
    return out


def _r_result(ix: Index) -> list[str]:
    t, q = ix.get("run", TOK_GPU), ix.get("run", "req/s (client)")
    pin, pout = ix.get("run", "prompt tok/s (client)"), ix.get("run", "output tok/s (client)")
    if not (t and q and pin and pout) or None in (t.a, t.b, q.a, q.b, pin.a, pin.b, pout.a, pout.b):
        return []
    tpr_a, tpr_b = (pin.a + pout.a) / q.a, (pin.b + pout.b) / q.b
    same = ix.a.meta.get("topo") == ix.b.meta.get("topo")
    return [f"Result: tok/s/GPU {ix.ab(t)} = req/s {ix.ab(q)} x tokens/request {_fmt(tpr_a)} -> {_fmt(tpr_b)} "
            f"({100 * _rel(tpr_a, tpr_b):+.1f}%)" + ("" if same else " (topologies differ: GPU counts too)") + "."]


def _r_little(ix: Index) -> list[str]:
    L, q, w = ix.get("run", "requests in flight (client)"), ix.get("run", "req/s (client)"), ix.get("run", "latency mean")
    if not (L and q and w) or None in (_pct(L), _pct(q), _pct(w)) or abs(L.rel) < 0.05:
        return []
    s = (f"Little's law: requests in flight {ix.ab(L)} at req/s {ix.ab(q)}, so latency {ix.ab(w, 's')} "
         f"(in flight / req/s = {_fmt(L.a / q.a)} -> {_fmt(L.b / q.b)} s).")
    if abs(q.rel) < 0.05:
        s += " The extra in-flight requests wait; they add no throughput: the limit is elsewhere (below)."
    return [s]


def _both(r: Row | None) -> bool:
    return r is not None and r.a is not None and r.b is not None


def _first(ix: Index, *keys: tuple[str, str, str]) -> Row | None:
    """The first of several rows for one quantity (trace-native first, client estimates after) in both runs."""
    return next((r for k in keys if _both(r := ix.get(*k))), None)


def _r_producer_token(ix: Index) -> list[str]:
    u = _first(ix, ("producer", "GPU us/token, busiest stage (engine computed tokens)", "P"),
               (ENGINE, "producer GPU us/token, busiest stage (engine computed tokens)", "P"),
               ("producer", "GPU us/token, busiest stage (client uncached tokens)", "P"))
    if not u or _pct(u) is None or abs(u.rel) < 0.02:
        return []
    tps = ix.get("producer", "uncached tokens / step (client tokens / stage 0 steps)", "P")
    s = f"Producer GPU time per computed prompt token (busiest stage, {u.metric.split('(')[-1].rstrip(')')}) {ix.ab(u, 'us')}"
    if _both(tps):
        s += f", tokens per step {ix.ab(tps)}"
    moved = u.host_a != u.host_b
    s += f"; producer node {_host(u.host_a, u.host_b)}." if moved else f" on the same producer node ({u.host_b})."
    clk = ix.get("GPU", "sclk MHz while running (mean over GPUs)", "P")
    if _both(clk):
        s += f" P sclk while running {ix.ab(clk, 'MHz')}: a clock change explains at most its own size."
    elif moved:
        s += (" A different node at the same config points at the node (clock, power, a slower part); this pair has no"
              " gpuclk on both sides, so clock and kernel path cannot be told apart here.")
    else:
        s += " Same node: the kernel path or the batch mix (context per token) moved."
    return [s]


def _r_computed(ix: Index) -> list[str]:
    c = _first(ix, ("producer scheduler", "prefill computed tok/s", "P"), (ENGINE, "producer computed tok/s", "P"),
               ("run", "uncached prompt tok/s (client, ~ producer computed)", "run"))
    t, per = ix.get("run", TOK_GPU), ix.get("run", "uncached prompt tokens / request")
    if per is not None and not _both(per):  # one run's records carry no cached tokens: say so, never a 0 share
        side = "A" if per.a is None else "B"
        return [f"Producer work per request: not compared: uncached prompt tokens / request absent on {side} (its AIPerf "
                "records carry no usage_prompt_cache_read_tokens)."]
    if not (c and _both(t) and _both(per)) or _pct(per) is None or abs(per.rel) < 0.05:
        return []
    hit = ix.get("run", "prompt cached share (client)")
    return [
        (
            f"Producer work per request: uncached prompt tokens/request {ix.ab(per)} (cached share {ix.ab(hit)}), so the "
            f"producer computes {ix.ab(c, 'tok/s')} ({c.metric}) for tok/s/GPU {ix.ab(t)}: more prefill per request "
            "for the same result."
        )
    ]


def _worst(rows: list[Row]) -> Row | None:
    rows = [r for r in rows if r.a is not None and r.b is not None]
    return max(rows, key=lambda r: r.b, default=None)


def _unmeasured(ix: Index, key: tuple[str, str, str]) -> str:
    """'' when both runs have the engine row ``key``; else 'not compared: <series> absent on A / B' (M-PR)."""
    side = [n for n, run in (("A", ix.a), ("B", ix.b)) if key in run.absent]
    if not side:
        return ""
    return f"not compared: {(ix.a.absent.get(key) or ix.b.absent[key])[1]} absent on {' and '.join(side)} (M-PR)"


def _r_handoff(ix: Index) -> list[str]:
    if modes := _send_modes_differ(ix.a, ix.b):
        return [f"P->D handoff backlog: pd-send queue vs write not compared: {modes}."]
    q = _worst(ix.scopes("producer PP stage", "pd-send queue ms/send"))
    dfr = ix.get("producer scheduler", "requests_deferred_free", "P")
    if not q and (why := _unmeasured(ix, (ENGINE, "producer pd-send queue ms/send (worst stage)", "P"))):
        out = f"P->D handoff backlog: pd-send queue {why}"
        if _both(dfr):
            out += f"; finished requests still holding producer KV {ix.ab(dfr)}"
        held = _unmeasured(ix, (ENGINE, "producer deferred free held, all legs", "P"))
        return [out + (f"; the deferred-free legs {held}" if held else "") + "."]
    if not q or q.a is None or (q.rel or 0) < 1.0 and not (dfr and (_pct(dfr) or 0) >= 0.5):
        return []
    parts = [f"P->D handoff backlog: pd-send queue {ix.ab(q, 'ms/send')} on {q.scope}"]
    svc = ix.get("producer PP stage", "pd-send sends in service (Little: sends/s x lookup+write+notify)", q.scope)
    if svc:
        parts.append(f"sends in service there {ix.ab(svc)} (over the pool's workers: its utilization; a saturated pool"
                     " stays near its size)")
    if dfr:
        parts.append(f"finished requests still holding producer KV {ix.ab(dfr)}")
    for k, what in ((("producer scheduler", "deferred free held leg=send", "P"), "held for their P->D send"),
                    (("producer scheduler", "kv blocks held by finished requests (share)", "P"),
                     "share of producer KV blocks held by finished requests"),
                    (("producer scheduler", "admission gate closed share gate=kv_blocks", "P"), "kv_blocks gate closed"),
                    (("producer scheduler", "admission stops/s gate=kv_blocks (count per pass, not time)", "P"),
                     "kv_blocks admission stops/s"),
                    (("producer scheduler", "kv_cache_usage_ratio", "P"), "producer KV usage"),
                    (("producer", "request queue s (queue seconds/s / queued/s)", "P"), "producer queue s")):
        r = ix.get(*k)
        if r:
            parts.append(f"{what} {ix.ab(r)}")
    xs = [r for r in ix.scopes("decode", "P->D transfer s (in flight / per s)") if _both(r)]
    if xs:
        parts.append("decode-side P->D transfer " + ", ".join(f"{r.scope} {ix.ab(r, 's')}" for r in xs))
    return ["; ".join(parts) + ". Finished requests wait for their send while holding the KV new prefills need, "
            "so the kv_blocks gate closes: the producer admits less while its sends queue."]


def _r_bytes(ix: Index) -> list[str]:
    g = _first(ix, ("P->D transfer", "P->D GB/request (decode NIC rx / client req/s)", "run"))
    if not g or _pct(g) is None or abs(g.rel) < 0.2:
        return []
    parts = [f"P->D bytes per request {ix.ab(g, 'GB')} (decode NIC rx: includes Store traffic the decodes host)"]
    hit = [r for r in ix.scopes("decode", "prefix hit (cached / prompt tokens)") if _both(r)]
    if hit:
        parts.append("decode prefix hit " + ", ".join(f"{r.scope} {ix.ab(r)}" for r in hit))
    else:
        parts.append("decode prefix hit not measured in both runs (no decode prompt / prefix-cached token series)")
    kt = ix.get("P->D transfer", "prompt Ktokens/request the decodes did not hold")
    if _both(kt):
        parts.append(f"prompt Ktokens/request the decodes did not hold {ix.ab(kt)}")
    ret = [r for r in ix.scopes("decode", "prefix cache LRU retention s (retained blocks / evicted per s)") if _both(r)]
    if ret:
        parts.append("decode prefix-cache LRU retention " + ", ".join(f"{r.scope} {ix.ab(r, 's')}" for r in ret))
    gap = _first(ix, (AGENTX, "session.decode_gap_p50_s", "run"))
    if gap:
        parts.append(f"turn gap a decode must bridge (think + TTFT) p50 {ix.ab(gap, 's')}")
    rp = ix.get("router", "route decode prefix match ratio (mean)", "P")
    if _both(rp):
        parts.append(f"router decode prefix match (its estimate) {ix.ab(rp)}")
    s = "; ".join(parts) + "."
    if g.rel > 0:
        s += (" Each turn ships more of its prompt to the decode because the decodes keep less of each session's"
              " prefix: when a session's next turn arrives later than the decode's LRU retention (turn gap = think"
              " time + TTFT, and TTFT grows with the queues), its prefix is gone and the whole prompt crosses again.")
    return [s]


def _top_gate(run: Run) -> tuple[str, float, str] | None:
    pre = "admission gate closed share gate="
    g = [(m.metric[len(pre):], m.value) for m in run.rows.values() if m.section == "producer scheduler" and m.metric.startswith(pre)]
    if g:
        n, v = max(g, key=lambda x: x[1])
        return n, v, "closed share"
    pre, suf = "admission stops/s gate=", " (count per pass, not time)"
    g = [(m.metric[len(pre):].removesuffix(suf), m.value) for m in run.rows.values()
         if m.section == "producer scheduler" and m.metric.startswith(pre)]
    if g:
        n, v = max(g, key=lambda x: x[1])
        return n, v, "stops/s"
    return None


def _r_gates(ix: Index) -> list[str]:
    ga, gb = _top_gate(ix.a), _top_gate(ix.b)
    why = _unmeasured(ix, (ENGINE, "producer admission gate closed share (most closed gate, pp_inflight excluded)", "P"))
    if (not ga or not gb) and why and not (ga or gb):
        return [f"Admission: gate closed time {why}."]
    if not ga or not gb or (ga[0] == gb[0] and ga[2] == gb[2] and abs(_rel(ga[1], gb[1])) < 0.2):
        return []
    s = f"Admission: the gate that holds most is {ga[0]} ({ga[2]} {_fmt(ga[1])}) in A, {gb[0]} ({gb[2]} {_fmt(gb[1])}) in B"
    if ga[2] != gb[2]:
        s += (f" (one trace has {ga[2] if ga[2] == 'stops/s' else gb[2]} only: its scrape has no gate-closed seconds, "
              "atom:prefill_admission_gate_seconds_total)")
    return [s + "."]


def _decode_outlier(run: Run) -> tuple[Metric, Metric, dict[str, float]] | None:
    per = {m.scope: m for m in run.rows.values() if m.section == "decode" and m.metric == "wall ms/step per batch row"}
    if len(per) < 2:
        return None
    lo, hi = min(per.values(), key=lambda m: m.value), max(per.values(), key=lambda m: m.value)
    if hi.value <= 1.15 * lo.value:
        return None
    return lo, hi, {m.scope: m.value for m in run.rows.values() if m.section == "decode" and m.metric == "wall ms/step"}


def _slow_decodes(ix: Index) -> list[str]:
    """Slow decode nodes from atom.agentx's step gap at equal batch (decode_node_gap), per run."""
    out = []
    for name, run in (("A", ix.a), ("B", ix.b)):
        g = sorted((m for m in run.rows.values() if m.section == AGENTX and m.metric == "decode_node_gap.gap_ms"),
                   key=lambda m: -m.value)
        if not g:
            return []
        hit = [m for m in g if m.value >= 5.0]
        out.append(f"In {name}, " + (", ".join(f"decode {m.scope} ({m.host}) steps {_fmt(m.value)} ms slower" for m in hit)
                                     + " than the fastest decode at equal batch (agentx decode_node_gap)"
                                     if hit else "no decode is >= 5 ms/step slower than the fastest at equal batch") + ".")
    return out


def _r_decode_nodes(ix: Index) -> list[str]:
    out = []
    for r in ix.scopes("decode", "wall ms/step per batch row"):
        if _both(r) and r.host_a != r.host_b and abs(r.rel or 0) >= 0.05:
            bt = ix.get("decode", "batch rows", r.scope)
            out.append(f"Decode {r.scope} moved {_host(r.host_a, r.host_b)}: wall ms/step per batch row {ix.ab(r)}"
                       + (f" at batch {ix.ab(bt)}" if bt else "") + ".")
    slow = _slow_decodes(ix)
    if slow:
        return out + slow
    oa, ob = _decode_outlier(ix.a), _decode_outlier(ix.b)
    same = oa and ob and (oa[1].scope, oa[1].host, oa[0].scope, oa[0].host) == (ob[1].scope, ob[1].host, ob[0].scope, ob[0].host)
    for name, o in ((("both runs" if same else "A"), oa), ("B", None if same else ob)):
        if o:
            lo, hi, w = o
            out.append(f"In {name}, decode {hi.scope} ({hi.host}) spends {100 * (hi.value / lo.value - 1):.0f}% more wall time "
                       f"per batch row than {lo.scope} ({lo.host}): {_fmt(w.get(hi.scope))} vs {_fmt(w.get(lo.scope))} ms/step"
                       " (per row is not a fixed-batch comparison; a slow node shows here first).")
    return out


def _r_gpu_clock(ix: Index) -> list[str]:
    out = []
    for metric, power in (("sclk MHz while running (slowest GPU)", "at power cap share (worst GPU)"),
                          ("stage sclk MHz while running", "stage at power cap share")):
        for r in ix.scopes("GPU", metric):
            if _pct(r) is None or abs(r.rel) < 0.02:
                continue
            cap = ix.get("GPU", power, r.scope)
            s = (f"GPU clock on {r.scope} ({_host(r.host_a, r.host_b)}): {metric} {ix.ab(r, 'MHz')}"
                 + (f", at power cap {ix.ab(cap)}" if cap else ""))
            step = ix.get("producer PP stage", "GPU ms/step", r.scope) if r.scope.startswith("stage") else None
            if _both(step):
                s += f"; its GPU ms/step {ix.ab(step)} (a compute-bound step slows by up to the clock drop)"
            out.append(s + ".")
    return out


def _r_pacing(ix: Index) -> list[str]:
    pa = [(r.scope, r.metric) for r in ix.rows if r.section == "PP stage host (spans)" and r.metric.startswith("paces") and r.a]
    pb = [(r.scope, r.metric) for r in ix.rows if r.section == "PP stage host (spans)" and r.metric.startswith("paces") and r.b]
    if pa and pb and pa != pb:
        return [f"PP pacing changed: {pa[0][0]} {pa[0][1]} in A, {pb[0][0]} {pb[0][1]} in B."]
    return []


# -- noise band (stage fit / decode index) and attribution ------------------------------
SLOW = 1.03  # the stage fit's P7 and the decode index's D6: a node more than 3% over the reference reads slow
V1_SHARE = 0.01  # the verdict's V1: a GPU process evicted by the KFD over 1% of the window
MIN_BAND_N = 10  # intervals each run needs before its IQR makes a band
EVICTED = ("run", "GPU process KFD evicted share (worst process)", "run")
_INSTRUMENT = re.compile(r"^ATOM_SYSPROF_\w*$")  # env keys that only switch sysprof on
_REFS = (("stage", "stage_ref", "ATOM_SYSPROF_STAGE_REF"), ("decode", "decode_ref", "ATOM_SYSPROF_DECODE_REF"))
_MIX = ("uncached prompt tokens / request", "prompt cached share (client)", "ISL mean", "OSL mean")


def load_refs(args) -> dict:
    """stage fit / decode index reference JSONs from ATOM_SYSPROF_STAGE_REF / ATOM_SYSPROF_DECODE_REF; args.stage_ref /
    args.decode_ref win when the parser defines them (compare's does not yet)."""
    out = {}
    for key, attr, env in _REFS:
        p = getattr(args, attr, None) or os.environ.get(env)
        if p:
            out[key], out[f"{key}_path"] = json.loads(Path(p).read_text()), p
    return out


def _quart(xs: list[float]) -> dict:
    """Median, quartiles ('inclusive', as atom.stagefit's ratios) and half the IQR relative to the median."""
    if len(xs) < 2:
        return {}
    q25, med, q75 = statistics.quantiles(xs, n=4, method="inclusive")
    return {"ratio": med, "q25": q25, "q75": q75, "n": len(xs), "half": (q75 - q25) / 2 / med}


def _fit_ms(f: dict, tok: float, ctx: float) -> float:
    return f["a_ms"] + f["b_ms_per_tok"] * tok + f["c_ms_per_ctx"] * ctx


def _normalized(tp, run: Run, refs: dict) -> None:
    """stage fit / decode index against their references, each with its per-interval ratios' quartiles (the noise band)."""
    from perfetto.trace_processor import TraceProcessorException

    for key, fn in (("stage", _producer_norm), ("decode", _decode_norm)):
        if refs.get(key):
            run.norm.setdefault("refs", {})[key] = refs.get(f"{key}_path")
            own = (Path(str(run.meta.get("run") or "")).name, run.meta.get("point"))
            if own in {(Path(s["run"]).name, s["point"]) for s in refs[key].get("runs") or refs[key].get("sources") or []}:
                run.norm.setdefault("in_sample", []).append("stage fit" if key == "stage" else "decode index")
            try:
                fn(tp, run, refs[key])
            except (TraceProcessorException, KeyError, ValueError, ZeroDivisionError, statistics.StatisticsError) as e:
                run.notes.append(f"{key} reference: not applied ({str(e).splitlines()[0][:120]})")


def _producer_norm(tp, run: Run, ref: dict) -> None:
    from hostview import stagefit

    r = stagefit.ratio(tp, ref)
    if r["skipped"]:
        run.norm["producer"] = {"skipped": r["skipped"]}
        run.notes.append(f"stage fit per-token ratio: skipped ({r['skipped']})")
        return
    f, b, host = ref["fit"]["binding"], r["binding"], run.nodes.get("P", "")
    ivs = [x for x in stagefit.intervals(tp) if x["ctx_step"] is not None]
    # the busiest stage of each interval paces the pipeline whatever the layer split
    busiest = _quart([max(x["ms"].values()) / _fit_ms(f, x["tok_step"], x["ctx_step"]) for x in ivs])
    t1 = {k: b[k] for k in ("ratio", "q25", "q75", "n")} | {"half": (b["q75"] - b["q25"]) / 2 / b["ratio"]}
    p = run.norm["producer"] = {
        "host": host, "t1": t1, "t1_stages": b["stages"], "busiest": busiest, "tok_step": r["tok_step"],
        "ctx_step": r["ctx_step"], "fit": f, "fit_us_per_tok": 1e3 * _fit_ms(f, r["tok_step"], r["ctx_step"]) / r["tok_step"],
    }
    for name, x in ((f"stage fit binding stages {b['stages']}", t1), ("busiest stage", busiest)):
        run.add(Metric(NORM, f"producer ms/step over the stage fit at its composition ({name}, median of 30 s intervals)",
                       "P", host, x.get("ratio"), "x ref", "level", -1, "atom.stagefit"))
    run.add(Metric(NORM, "producer us/token the stage fit gives this composition (tok/step, ctx/step)", "P", host,
                   p["fit_us_per_tok"], "us", "time", 0, "atom.stagefit"))


def _decode_norm(tp, run: Run, ref: dict) -> None:
    from hostview import decode_index

    tp.query("INCLUDE PERFETTO MODULE atom.decode_bins")
    rb, beta = {b["lo"]: b for b in ref["bins"]}, ref["beta_ms_per_row"]
    ivs = [c for c in _rows(tp, "SELECT node, cell_lo, n, wall_ms FROM atom_decode_iv_n WHERE n IS NOT NULL AND fwd_ms IS NOT NULL")
           if c["cell_lo"] in rb]
    cells = Counter((c["node"], c["cell_lo"]) for c in ivs)
    out = run.norm["decode"] = {}
    run.norm["decode_beta"] = beta
    for x in decode_index.node_index(tp, ref):
        m = _NODE.match(x["node"])
        why = decode_index.config_diff(ref, decode_index.decode_config(run.meta.get("run"), x["node"]))
        if why:
            run.notes.append(f"decode index {x['node']}: not compared with the reference: {why}")
        if not m or why:
            continue
        # each 10 s interval over the reference at its own N, in the cells the index matched
        per = [c["wall_ms"] / (rb[c["cell_lo"]]["wall_ms"] + beta * (c["n"] - rb[c["cell_lo"]]["n"])) for c in ivs
               if c["node"] == x["node"] and cells[(c["node"], c["cell_lo"])] >= decode_index.MIN_INTERVALS]
        q = _quart(per)
        out[m.group(1)] = {"host": m.group(2), "excess_ms": x["excess_ms"], "matched_share": x["matched_share"],
                           "q": {"ratio": x["index"]} | ({k: q[k] for k in ("q25", "q75", "n", "half")} if q else {})}
        run.add(Metric(NORM, "decode step at matched N over the pooled reference (decode index)", m.group(1), m.group(2),
                       x["index"], "x ref", "level", -1, "decode_index"))
        run.add(Metric(NORM, T10_EXCESS, m.group(1), m.group(2), x["excess_ms"], "ms/step",
                       "time", -1, "decode_index"))


def _side_files(run: Run, kit: bool) -> None:
    """The verdict page beside the trace (limiting role, validity) and, with kit, the run's sweep env (config)."""
    r, p = str(run.meta.get("run") or "").rstrip("/"), run.meta.get("point")
    f = Path(run.path).parent / "verdict.json"
    if r and p and f.is_file():
        try:
            v = json.loads(f.read_text())
        except (OSError, ValueError) as e:
            run.notes.append(f"verdict.json: unreadable ({e})")
            v = {}
        if v and (str(v.get("run") or "").rstrip("/"), v.get("point")) == (r, p):
            run.norm["verdict"] = {"path": str(f), "role": v.get("binding_role_as_read") or v.get("binding_role") or "",
                                   "invalid": v.get("invalid") or ""}
        elif v:
            run.notes.append(f"verdict.json beside the trace is another point's ({v.get('point')}): not read")
    s = Path(r) / "sweep.json" if kit and r else None
    if s and s.is_file():
        try:
            run.norm["env"] = json.loads(s.read_text()).get("env") or {}
        except (OSError, ValueError) as e:
            run.notes.append(f"sweep.json: unreadable ({e})")


def _env_change(k: str, va, vb) -> str:
    """One env difference, short: JSON objects by key, space-separated lists by item, paths by name."""
    try:
        ja, jb = json.loads(va or "{}"), json.loads(vb or "{}")
    except (TypeError, ValueError):
        ja = jb = None
    items = None
    if isinstance(ja, dict) and isinstance(jb, dict):
        items = [f"{x} {ja.get(x, '-')} -> {jb.get(x, '-')}" for x in sorted(set(ja) | set(jb)) if ja.get(x) != jb.get(x)]
    sa, sb = str(va or ""), str(vb or "")
    if items is None and " " in sa + sb:
        ta, tb = sa.split(), sb.split()
        items = [f"-{x}" for x in ta if x not in tb] + [f"+{x}" for x in tb if x not in ta]
    if items is not None:
        return f"{k}: " + ", ".join(items[:3]) + (f" (+{len(items) - 3} more)" if len(items) > 3 else "")
    if sa.startswith("/") and sb.startswith("/"):
        sa, sb = Path(sa).name, Path(sb).name
    return f"{k} {sa or '-'} -> {sb or '-'}"


def _env_items(ea: dict, eb: dict, pre: str = "") -> tuple[list[str], list[str]]:
    """(config, instrumentation-only) differences of two env maps; absent and '' alike."""
    cfg, inst = [], []
    for k in sorted(set(ea) | set(eb)):
        if ea.get(k, "") != eb.get(k, ""):
            (inst if _INSTRUMENT.match(k) else cfg).append(pre + _env_change(k, ea.get(k), eb.get(k))[:160])
    return cfg, inst


def _argv_map(argv: list[str]) -> dict[str, str]:
    """A command line as {flag: value}: '--x=y' and '--x y' alike, a flag alone 'on', positionals 'argv[i]'."""
    def flag(x: str) -> bool:
        return x.startswith("-") and not re.fullmatch(r"-[\d.]+", x)

    out, pos, i = {}, 0, 0
    while i < len(argv):
        a = argv[i]
        if flag(a):
            k, eq, v = a.partition("=")
            if not eq and i + 1 < len(argv) and not flag(argv[i + 1]):
                v, i = argv[i + 1], i + 1
            out[k] = v if eq or v else "on"
        else:
            out[f"argv[{pos}]"], pos = a, pos + 1
        i += 1
    return out


def _snapshot(d: dict) -> tuple[list[str], dict] | None:
    """An atom.launch instant's (argv, env); None when it carries no snapshot (config not read)."""
    if "argv" not in d:
        return None
    try:
        return shlex.split(d.get("argv") or ""), json.loads(d.get("env") or "{}")
    except ValueError:
        return None


def _kit_argv(run: Run) -> dict[str, list[str]]:
    """A kit run's servers' argv (prefill / decode<i>, the run dir's ARGS lines) through its RunSource; {} when the
    trace names no readable kit run."""
    from hostview.runsrc import KitRun

    r = str(run.meta.get("run") or "")
    if not r or not KitRun.detect(r):
        return {}
    src = KitRun(r)
    names = ["prefill"] + [f"decode{i}" for i in range(int(src.sweep().get("n_decode", 0)))]
    return {n: s["argv"] for n in names if (s := src.launch(n)) and s.get("argv")}


def _skill_aliases(run: Run) -> dict[str, str]:
    """A skill run's launch names by the kit's server names: prefill, decode<i> (decode servers in name order)."""
    srv = [d for d in run.norm.get("launch", {}).values() if d.get("kind") == "server"]
    out = {d["name"]: d["name"] for d in srv if d.get("role") == "prefill"}
    pre = next(iter(out), None)
    out = {"prefill": pre} if pre else {}
    for i, d in enumerate(sorted((d for d in srv if d.get("role") == "decode"), key=lambda d: d["name"])):
        out[f"decode{i}"] = d["name"]
    return out


def _config_diff(a: Run, b: Run) -> tuple[list[str] | None, list[str], list[str]]:
    """(config differences, instrumentation-only differences, notes). Config None = not read: a server without a launch
    snapshot, no sweep env, or a kit run against a skill run (env not attributed, argv still diffed in the notes)."""
    ka, kb = (r.meta.get("run_schema") != "skill" for r in (a, b))
    if ka and kb:  # two kit runs: the sweep env
        ea, eb = a.norm.get("env"), b.norm.get("env")
        if ea is None or eb is None:
            return None, [], []
        cfg, inst = _env_items(ea, eb)
        return cfg, inst, []
    if ka != kb:  # a kit run's env against a launch snapshot: argv only, by server alias
        kit, skill = (a, b) if ka else (b, a)
        kargv, alias = _kit_argv(kit), _skill_aliases(skill)
        notes = ["config sources differ (kit env vs launch snapshot): env diff not attributed"]
        for k in sorted(set(kargv) & set(alias)):
            snap = _snapshot(skill.norm["launch"][alias[k]])
            if snap is None:
                continue
            ma, mb = (_argv_map(kargv[k]), _argv_map(snap[0])) if ka else (_argv_map(snap[0]), _argv_map(kargv[k]))
            notes += _env_items(ma, mb, f"{k} argv: ")[0]
        return None, [], notes
    la, lb = a.norm.get("launch") or {}, b.norm.get("launch") or {}
    if not la or not lb:
        return None, [], [f"config not read: no atom.launch instant in {' and '.join(n for n, x in (('A', la), ('B', lb)) if not x)}"]
    cfg, inst, unread = [], [], []
    for name in sorted(set(la) | set(lb)):
        if name not in la or name not in lb:
            cfg.append(f"{name}: only in {'B' if name not in la else 'A'}")
            continue
        sa, sb = _snapshot(la[name]), _snapshot(lb[name])
        if sa is None or sb is None:
            unread.append(f"config not read: no launch snapshot for {name}")
            continue
        c1 = _env_items(_argv_map(sa[0]), _argv_map(sb[0]), f"{name} argv: ")[0]
        c2, i2 = _env_items(sa[1], sb[1], f"{name} env: ")
        cfg += c1 + c2
        inst += i2
    return (None if unread else cfg), inst, unread + ([f"read config differences: {'; '.join(cfg)}"] if unread and cfg else [])


@dataclass
class Band:
    """One role's per-token cost ratio in A and B; the noise band is half the wider IQR of the per-interval ratios."""

    role: str
    scope: str
    measure: str
    a: dict
    b: dict
    host_a: str
    host_b: str
    slow_a: bool = False
    slow_b: bool = False
    reads: str = ""

    @property
    def band(self) -> float:
        return max(self.a["half"], self.b["half"])

    @property
    def change(self) -> float:
        return self.b["ratio"] / self.a["ratio"] - 1

    @property
    def beyond(self) -> bool:
        return abs(self.change) > self.band


def _slow_decodes_of(run: Run) -> set[str]:
    """Decode nodes over SLOW; none when every decode of the run reads slow (the build, not a node: decode_index's doc)."""
    d = run.norm.get("decode") or {}
    slow = {s for s, x in d.items() if x["q"]["ratio"] > SLOW}
    return set() if len(d) > 1 and slow == set(d) else slow


def _reads(x: Band, cfg: list[str] | None) -> str:
    """What a cost change beyond the band points at: the node, the config (real), or neither (unexplained).
    Only a role whose host changed can read the node; a slow node on one host in both runs is the run's cost."""
    if not x.beyond:
        return "within noise"
    if x.host_a != x.host_b:
        if x.slow_a != x.slow_b or cfg == []:
            return "node changed"
        if cfg is None:
            return "node changed or real (config not read)"
        if x.slow_a:  # slow on both hosts: each node's own ratio
            return "node or config (both changed)"
        # both changed: a node short of the slow mark moves the cost by at most SLOW - 1 past the band
        return "real" if abs(x.change) > SLOW - 1 + x.band else "node or config (both changed)"
    if cfg is None:
        return "real or unexplained (config not read)"
    return "real" if cfg else "unexplained (same node and config)"


def _bands(a: Run, b: Run, cfg: list[str] | None, notes: list[str]) -> list[Band]:
    out = []
    pa, pb = a.norm.get("producer") or {}, b.norm.get("producer") or {}
    if pa.get("t1") and pb.get("t1"):
        ea, eb = a.norm.get("env"), b.norm.get("env")
        # the stage fit's binding stages pace the pipeline only under one PP partition; the trace does not carry it
        unread = ea is None or eb is None
        split = unread or ea.get("PP_PARTITION") != eb.get("PP_PARTITION")
        k = "busiest" if split else "t1"
        what = ("stage fit, busiest stage, median of 30 s intervals: the PP partition "
                + ("was not read (no sweep env)" if unread else "changed") if split
                else f"stage fit, binding stages {pa['t1_stages']}, median of 30 s intervals")
        if pa[k] and pb[k]:
            out.append(Band("producer", "P", what, pa[k], pb[k], pa["host"], pb["host"], pa[k]["ratio"] > SLOW,
                            pb[k]["ratio"] > SLOW))
    da, db = a.norm.get("decode") or {}, b.norm.get("decode") or {}
    sa, sb = _slow_decodes_of(a), _slow_decodes_of(b)
    for s in sorted(set(da) & set(db)):
        if "half" in da[s]["q"] and "half" in db[s]["q"]:
            out.append(Band("decode", s, "decode index (step-weighted); IQR of its 10 s intervals at matched N 64-128",
                            da[s]["q"], db[s]["q"], da[s]["host"], db[s]["host"], s in sa, s in sb))
    keep = []
    for x in out:
        if min(x.a["n"], x.b["n"]) < MIN_BAND_N:
            notes.append(f"{x.role} {x.scope}: no band ({x.a['n']} / {x.b['n']} intervals, under {MIN_BAND_N})")
            continue
        x.reads = _reads(x, cfg)
        keep.append(x)
    return keep


def _role(run: Run) -> str:
    return (run.norm.get("verdict") or {}).get("role", "")


def _vals(ix: Index, *keys: tuple[str, str, str]) -> list[Row] | None:
    rows = [ix.get(*k) for k in keys]
    return rows if all(_both(r) for r in rows) else None


def _producer_factors(ix: Index, band: Band | None) -> list[tuple[str, str, float]] | None:
    """tok/s/GPU x GPUs = F x 1e6 / (us/token) x m when the producer limits: each factor's B / A effect."""
    a, b = ix.a.norm.get("producer") or {}, ix.b.norm.get("producer") or {}
    r = _vals(ix, ("producer", "busiest stage compute share", "P"), ("producer scheduler", "prefill computed tok/s", "P"),
              ("run", "prompt tok/s (client)", "run"), ("run", "output tok/s (client)", "run"))
    if r is None:
        r = _vals(ix, ("producer", "busiest stage compute share", "P"),
                  ("run", "uncached prompt tok/s (client, ~ producer computed)", "run"),
                  ("run", "prompt tok/s (client)", "run"), ("run", "output tok/s (client)", "run"))
    if r is None or band is None or not a.get("fit") or not b.get("fit"):
        return None
    f, c, pin, pout = r
    node = band.reads.startswith("node")  # a slow ratio is the node's only when its band reads the node (host changed)
    na, nb = (band.a["ratio"] if node and band.slow_a else 1.0), (band.b["ratio"] if node and band.slow_b else 1.0)
    ua, ux, ub = _us_split(a, b)
    return [
        ("load", "busiest-stage compute share (feed, gates)", f.b / f.a),
        ("load", "tokens per step (step fullness: the stage fit's fixed cost a over more tokens)", ua / ux),
        ("composition", f"tokens per computed prompt token (cached share, output; computed = {c.metric})",
         ((pin.b + pout.b) / c.b) / ((pin.a + pout.a) / c.a)),
        ("composition", "context per token (the stage fit's c x ctx/tok at B's tok/step)", ux / ub),
        ("node:producer", "slow producer node on a new host (its whole ratio over 1.03)", na / nb),
        ("cost:producer", f"producer per-token cost at matched composition ({band.measure.split(':')[0]})",
         (band.a["ratio"] / na) / (band.b["ratio"] / nb)),
    ]


def _us_split(pa: dict, pb: dict) -> tuple[float, float, float]:
    """The stage fit's ms/token at A's tok/step and ctx/token, at B's tok/step with A's ctx/token, and at B's."""
    def per_tok(tok: float, ctx_per_tok: float) -> float:
        return _fit_ms(pa["fit"], tok, ctx_per_tok * tok) / tok

    rho = pa["ctx_step"] / pa["tok_step"]
    return (per_tok(pa["tok_step"], rho), per_tok(pb["tok_step"], rho),
            per_tok(pb["tok_step"], pb["ctx_step"] / pb["tok_step"]))


def _rows_per_ms(n: float, w: float, excess: float, beta: float, ref: bool, cf_n: float | None) -> float:
    """A decode's rows / step: as run, at its reference step (wall - decode index excess), or there at N = cf_n (beta ms/row)."""
    if not ref:
        return n / w
    m = n if cf_n is None else cf_n
    return m / (w - excess + beta * (m - n))


def _decode_factors(ix: Index, notes: list[str]) -> list[tuple[str, str, float]] | None:
    """tok/s/GPU x GPUs = sum(N / step) x output tokens per row-step x tokens per output token, when decode limits.
    A slow node at its reference step is its wall minus its decode index excess (verdict.py's D6), then at the
    mean N of the run's other decodes (the rows it piled up); a slow role on a new host is the node's."""
    moved = {s for s in set(ix.a.nodes) & set(ix.b.nodes) if ix.a.nodes[s] != ix.b.nodes[s]}
    sums, groups, held = [], [set(), set()], False
    for run in (ix.a, ix.b):
        d, slow, beta = run.norm.get("decode") or {}, _slow_decodes_of(run), run.norm.get("decode_beta")
        nw = {m.scope: (run.rows.get(("decode", "batch rows", m.scope)), m) for m in run.rows.values()
              if m.section == "decode" and m.metric == "wall ms/step"}
        if not nw or beta is None or any(n is None or s not in d for s, (n, _) in nw.items()):
            return None
        fast = [n.value for s, (n, _) in nw.items() if s not in slow]
        held = held or bool(slow and not fast)
        cf_n = statistics.fmean(fast) if fast else None
        nwx = {s: (n.value, w.value, d[s]["excess_ms"]) for s, (n, w) in nw.items()}
        g1, g2 = slow & moved, slow - moved
        groups[0] |= g1
        groups[1] |= g2
        seq = ((set(), set()), (g1, set()), (g1, g1), (g1 | g2, g1), (g1 | g2, g1 | g2), (set(nw), g1 | g2))
        sums.append([sum(_rows_per_ms(*nwx[s], beta, s in ref, cf_n if s in cf else None) for s in nwx) for ref, cf in seq])
    pin, pout = ix.get("run", "prompt tok/s (client)"), ix.get("run", "output tok/s (client)")
    if not (_both(pin) and _both(pout)):
        return None
    A, B = sums

    def step(i: int) -> float:  # B / A of sum k_i / sum k_(i+1)
        return (B[i] / B[i + 1]) / (A[i] / A[i + 1])

    if held:
        notes.append("a run's only decode reads slow: no other decode sets the rows it would hold, so they are taken as run")
    out = []
    if groups[0]:
        out += [("node", "slow decode node on a new host (decode index over 1.03, at its reference step)", step(0)),
                ("node", "slow node's extra rows (its N at the mean of the run's other decodes)", step(1))]
    if groups[1]:
        out += [("same slow node", "same slow node (same host in both runs, at its reference step)", step(2)),
                ("same slow node", "same slow node's extra rows (its N at the mean of the run's other decodes)", step(3))]
    return out + [
        ("cost:decode", "other decodes' step (at the reference: decode index excess)", step(4)),
        ("load+node" if held else "load", "decode rows/s with every node at the reference (seats in use x step)", B[5] / A[5]),
        ("composition", "output tokens per decode row-step (acceptance: output tok/s over sum N / step, a residual)",
         (pout.b / B[0]) / (pout.a / A[0])),
        ("composition", "tokens per output token (prompt / output mix)", ((pin.b + pout.b) / pout.b) / ((pin.a + pout.a) / pout.a)),
    ]


def _pc(x: float) -> str:
    return f"{100 * x:+.1f}%"


def _node_txt(x: Band, role: str) -> str:
    return (f"{'stage fit' if x.role == 'producer' else 'decode index'} {x.a['ratio']:.3f} -> {x.b['ratio']:.3f}"
            + (f", slow in {'both' if x.slow_a and x.slow_b else 'A' if x.slow_a else 'B'}" if x.slow_a or x.slow_b else "")
            + (", off the limiting role" if role and x.role != role else ""))


def _node_part(a: Run, b: Run, bands: list[Band], role: str, eff: dict, band_t: float, split: bool) -> tuple[str, str] | None:
    """The verdict line's node part: each moved role by how its band reads, and slow nodes on one host in both runs."""
    moved = [r for r in sorted(set(a.nodes) & set(b.nodes), key=lambda x: (x != "P", x)) if a.nodes[r] != b.nodes[r]]
    bs = {x.scope: x for x in bands}
    da, db = a.norm.get("decode") or {}, b.norm.get("decode") or {}
    no_band = [r for r in moved if r not in bs and r in (_slow_decodes_of(a) | _slow_decodes_of(b)) and r in da and r in db]
    hit = ([f"{x.scope} {_host(x.host_a, x.host_b)} ({_node_txt(x, role)})" for x in bands if x.reads == "node changed"]
           + [f"{r} {a.nodes[r]} -> {b.nodes[r]} (decode index {da[r]['q']['ratio']:.3f} -> {db[r]['q']['ratio']:.3f}, no band)"
              for r in no_band])
    segs = (
        ("past the band, read otherwise", [
            f"{x.scope} {_host(x.host_a, x.host_b)} ({'slow in both' if x.slow_a else 'not slow'}; change read as {x.reads})"
            for x in bands if x.beyond and x.host_a != x.host_b and x.reads != "node changed"]),
        ("within the band", [f"{r} {a.nodes[r]} -> {b.nodes[r]}" + (f" ({_node_txt(bs[r], role)})" if bs[r].slow_a or bs[r].slow_b
                                                                    else "") for r in moved if r in bs and not bs[r].beyond]),
        ("slow on an unchanged host (read with the run's cost)", [f"{x.scope} {x.host_a} ({_node_txt(x, role)})" for x in bands
                                                                 if x.host_a == x.host_b and (x.slow_a or x.slow_b)]),
        ("speed not measured (no stage fit / decode index band)", [f"{r} {a.nodes[r]} -> {b.nodes[r]}" for r in moved
                                                   if r not in bs and r not in no_band]),
    )
    tail = "; ".join(f"{k}: {', '.join(v)}" for k, v in segs if v)
    if abs(eff.get("node changed", 1.0) - 1) > band_t or (hit and not split):
        e = f" {_pc(eff['node changed'] - 1)} (E)" if "node changed" in eff else ""
        return "node changed", f"node changed{e}: " + "; ".join(x for x in (", ".join(hit), tail) if x)
    if moved or tail:
        return "nodes", ("nodes changed" if moved else "same nodes") + "".join(
            f"; {x}" for x in ((f"node speed changed, no tok/s/GPU effect past the band: {', '.join(hit)}" if hit else ""), tail) if x)
    return None


def attribution(ix: Index, min_rel: float) -> dict:
    """The verdict line: the tok/s/GPU change split into node changed, C changed, load composition and real."""
    a, b = ix.a, ix.b
    t = ix.get("run", TOK_GPU)
    cfg, inst, cnotes = _config_diff(a, b)
    notes: list[str] = list(cnotes)
    bands = _bands(a, b, cfg, notes)
    role = _role(a) if _role(a) == _role(b) else ""
    by_role = {r: max((x.band for x in bands if x.role == r), default=None) for r in ("producer", "decode")}
    band_t = by_role.get(role) or max((v for v in by_role.values() if v), default=None)
    band_src = (f"the {role}'s band (the limiting role of both runs)" if by_role.get(role) else
                "the wider of the producer and decode bands" if band_t else "--min-rel (no stage fit / decode index on both runs)")
    band_t = band_t or min_rel
    ca, cb = str(a.meta.get("conc") or ""), str(b.meta.get("conc") or "")
    c_changed = bool(ca and cb and ca != cb)
    ta, tb = str(a.meta.get("topo") or ""), str(b.meta.get("topo") or "")
    topo_changed = bool(ta and tb and ta != tb)
    out = {"band_tok_s": band_t, "band_source": band_src, "role": {"a": _role(a), "b": _role(b)},
           "bands": [asdict(x) | {"band": x.band, "change": x.change, "beyond": x.beyond} for x in bands],
           "config": cfg, "instrumentation": inst, "factors": [], "parts": [], "notes": notes,
           "refs": a.norm.get("refs") or b.norm.get("refs") or {}}
    parts = out["parts"]
    for name, run in (("A", a), ("B", b)):
        if run.norm.get("in_sample"):
            notes.append(f"{name} is one of the runs the {' / '.join(run.norm['in_sample'])} reference was built from:"
                         " its reading there is in-sample")
        ev = run.rows.get(EVICTED)
        inv = (run.norm.get("verdict") or {}).get("invalid")
        if (ev and ev.value > V1_SHARE) or inv:
            parts.append(("invalid point", f"{name} invalid (V1: the KFD evicted a GPU process "
                          + (f"{ev.value:.1%} of the window" if ev else "> 1% of the window") + ")"))
    if topo_changed:
        parts.append(("topology changed", f"topology changed {ta} -> {tb} (tok/s/GPU over other GPU counts)"))
    if c_changed:
        parts.append(("C changed", f"C changed {ca} -> {cb}"))
    pband = next((x for x in bands if x.role == "producer"), None)
    dec_banded = {x.scope for x in bands if x.role == "decode"}
    dec_ok = bool(dec_banded) and dec_banded == set(a.norm.get("decode") or {}) & set(b.norm.get("decode") or {})
    factors = (_producer_factors(ix, pband) if role == "producer" else
               _decode_factors(ix, notes) if role == "decode" and dec_ok else None)
    load_tag = "C changed" if c_changed else "real" if cfg else "unexplained (same nodes and config)" if cfg == [] else (
        "real or unexplained (config not read)")
    dec_reads = [x.reads for x in bands if x.role == "decode" and not (x.slow_a or x.slow_b)]
    tags = {
        "node": next((x.reads for x in bands if x.role == "decode" and x.host_a != x.host_b and (x.slow_a or x.slow_b)
                      and x.reads.startswith("node")), "node changed"),
        "node:producer": pband.reads if pband and pband.reads.startswith("node") else "node changed",
        "same slow node": "same slow node", "composition": "load composition changed", "load": load_tag,
        "load+node": f"{load_tag} or node (a slow node's rows as run)",
        "cost:producer": pband.reads if pband else "within noise",
        "cost:decode": next((x for x in dec_reads if x != "within noise"), "within noise"),
    }
    eff: dict[str, float] = {}
    what: dict[str, list[str]] = {}
    if factors and t and _both(t):
        rest = (t.b / t.a) / math.prod(e for _, _, e in factors)
        factors.append(("load", "rest (tok/s/GPU vs client tokens; producer: window means vs interval medians)", rest))
        for cls, name, e in factors:
            tag = tags[cls]
            out["factors"].append({"factor": name, "class": cls, "reads": tag, "effect": e - 1})
            eff[tag] = eff.get(tag, 1.0) * e
            if abs(e - 1) > band_t / 2:
                what.setdefault(tag, []).append(f"{name.split(' (')[0]} {_pc(e - 1)}")
    elif factors is None:
        lack = _unmeasured(ix, (ENGINE, "producer GPU us/token, busiest stage (engine computed tokens)", "P"))
        why = (f"the producer factors are {lack.replace('absent on', 'absent on run')} (pp-stage)" if role == "producer"
               and lack else
               f"the {role} factors need its per-token cost (a stage fit / decode index band of >= {MIN_BAND_N} intervals) and its rows"
               " in both runs" if role in ("producer", "decode") else f"no factor split for limiting role {role}" if role
               else f"limiting role A {_role(a) or '?'}, B {_role(b) or '?'} (verdict.json beside each trace)")
        notes.append(f"tok/s/GPU not split into factors: {why}")
    if c_changed and "C changed" in eff:
        parts[[p[0] for p in parts].index("C changed")] = (
            "C changed", f"C changed {ca} -> {cb} ({_pc(eff['C changed'] - 1)} through "
            + ", ".join(what.get("C changed") or ["load"]) + ")"
            + (f"; the config changed too ({'; '.join(cfg[:2])}{' ...' if len(cfg) > 2 else ''}): C and config are not"
               " told apart on that part" if cfg else ""))
    node = _node_part(a, b, bands, role, eff, band_t, bool(factors))
    if node:
        parts.append(node)
    for tag in [k for k in eff if k not in ("node changed", "C changed", "within noise")]:
        e = eff[tag] - 1
        if abs(e) <= band_t:
            continue
        name = ("real gain" if e > 0 else "real regression") if tag == "real" else tag
        s = f"{name} {_pc(e)}" + (f" ({', '.join(what[tag])})" if what.get(tag) else "")
        if tag == "real" and cfg:
            s += f"; config: {'; '.join(cfg[:3])}" + (f" (+{len(cfg) - 3} more)" if len(cfg) > 3 else "")
        parts.append((tag, s))
    if not factors:  # role-level readings only, the limiting role's when both runs read one
        for x in bands:
            if x.beyond and x.reads != "node changed" and x.role == (role or x.role):
                parts.append((x.reads, f"{x.role} {x.scope} per-token cost {_pc(x.change)} past ±{x.band:.1%} ({x.reads})"))
        pa, pb = a.norm.get("producer") or {}, b.norm.get("producer") or {}
        if pband and role in ("", "producer") and pa.get("fit") and pb.get("fit"):
            ua, ux, ub = _us_split(pa, pb)
            for tag, s, k in ((load_tag, "producer step fullness (tokens per step) moves its us/token", ux / ua - 1),
                              ("load composition changed", "load composition: context per token moves the producer's us/token",
                               ub / ux - 1)):
                if abs(k) > pband.band:
                    parts.append((tag, f"{s} {_pc(k)}"))
        mix = [r for r in (ix.get("run", m) for m in _MIX) if _both(r) and r.moved]
        if mix:
            parts.append(("load composition changed", "request mix moved: " + ", ".join(f"{r.metric} {ix.ab(r)}" for r in mix)))
    real = [p for p in parts if p[0] not in ("invalid point", "topology changed", "C changed", "nodes")]
    if not real and t and _both(t):
        dt = t.b / t.a - 1
        if abs(dt) <= band_t:
            parts.append(("within noise", "within noise"))
        elif not (c_changed or topo_changed) and not factors and not bands:
            parts.append(("not attributed", f"tok/s/GPU {_pc(dt)} past the band, not attributed (no stage fit / decode index band)"))
        elif not (c_changed or topo_changed):
            parts.append(("unexplained", f"tok/s/GPU {_pc(dt)} past the band with no factor past it"))
    if not parts:
        parts.append(("nothing", "nothing to attribute (no tok/s/GPU in both runs)"))
    head = (f"tok/s/GPU {_fmt(t.a)} -> {_fmt(t.b)} ({_pc(t.b / t.a - 1)}; band ±{band_t:.1%}"
            + (f", {role} limits both" if role else "") + ")") if t and _both(t) else "tok/s/GPU n/a"
    out["headline"] = f"Verdict: {head}: " + "; ".join(p[1] for p in parts) + "."
    out["labels"] = sorted({p[0] for p in parts})
    out["parts"] = [{"tag": k, "text": v} for k, v in parts]
    return out


def _attribution_md(v: dict) -> list[str]:
    L = ["", "## noise band and attribution", "",
         ("Noise band: half the wider interquartile range of the two runs' per-interval ratios (stage fit: 30 s producer intervals"
          " over the reference fit at their tok/step and ctx/step; decode index: 10 s decode intervals at matched N 64-128), each run"
          f" with >= {MIN_BAND_N} intervals. Ratio: the producer's median interval, the decode's index (step-weighted). "
          f"tok/s/GPU band ±{v['band_tok_s']:.1%}: {v['band_source']}. Limiting role (verdict.json): A "
          f"{v['role']['a'] or 'not read'}, B {v['role']['b'] or 'not read'}."), ""]
    if v["bands"]:
        L += ["| role | scope | host | measure | A ratio [interval IQR] | B ratio [interval IQR] | change | band | reads |",
              "|---|---|---|---|---|---|---|---|---|"]
        for x in v["bands"]:
            def q(d, s):
                return f"{d['ratio']:.3f} [{d['q25']:.3f}, {d['q75']:.3f}]" + (" slow" if s else "")
            L.append(f"| {x['role']} | {x['scope']} | {_host(x['host_a'], x['host_b'])} | {x['measure']} | {q(x['a'], x['slow_a'])} | "
                     f"{q(x['b'], x['slow_b'])} | {_pc(x['change'])} | ±{x['band']:.1%} | {x['reads']} |")
    else:
        L.append("(no per-token cost band on both runs: set ATOM_SYSPROF_STAGE_REF / ATOM_SYSPROF_DECODE_REF to the stage fit / decode index"
                 " reference JSONs)")
    if v["factors"]:
        L += ["", "tok/s/GPU B / A as a product of factors (E: window means, a node at its reference step):", "",
              "| factor | class | reads as | effect on tok/s/GPU |", "|---|---|---|---|"]
        L += [f"| {f['factor']} | {f['class']} | {f['reads']} | {_pc(f['effect'])} |" for f in v["factors"]]
    L.append("")
    L.append("- config (launch argv and env, a kit run's sweep env): " + (
        "not read (a server without a launch snapshot, no kit run dir, --no-kit, or a kit run against a skill run)"
        if v["config"] is None else "; ".join(v["config"]) or "same"))
    if v["instrumentation"]:
        L.append("- instrumentation only (not counted as config): " + "; ".join(v["instrumentation"]))
    L += [f"- {n}" for n in v["notes"]]
    L += [f"- {k} reference: {p}" for k, p in sorted(v["refs"].items())]
    return L


# -- output ----------------------------------------------------------------------
def _same(r: Row, x: Row) -> bool:
    return all(abs(p - q) <= 0.02 * max(abs(p), abs(q), 1e-12) for p, q in ((r.a, x.a), (r.b, x.b)))


def _what_moved(rows: list[Row], n: int = 10) -> list[str]:
    """Top changes, one line per (section, metric): its biggest scope and how many others moved."""
    groups: dict[tuple[str, str], list[Row]] = {}
    for r in rows:
        if (r.moved and r.a is not None and r.b is not None and r.section not in DETAIL and r.kind != "flag"
                and r.metric != T10_EXCESS
                and not (r.section == AGENTX and r.metric.startswith("summary."))):  # atom_metrics has its twins
            groups.setdefault((r.section, re.sub(r"\b(gate|leg)=\S+", r"\1=*", r.metric)), []).append(r)
    ranked = sorted(groups.values(), key=lambda g: (-max(x.score for x in g), _order(g[0].section)))
    out: list[str] = []
    seen: list[Row] = []
    for g in ranked:
        g.sort(key=lambda x: x.score, reverse=True)
        r = g[0]
        if any(_same(r, x) for x in seen):  # one number under two names (engine / agentx mirrors of a trace row)
            continue
        seen += g
        if len(out) == n:
            break
        u = f" {r.unit}" if r.unit else ""
        v = _verdict(r)
        s = (f"**{r.metric}** ({r.section}, {r.scope}"
             + (f", host {_host(r.host_a, r.host_b)}" if r.host_a or r.host_b else "")
             + f"): {_fmt(r.a)} -> {_fmt(r.b)}{u} ({_change(r)}{', ' + v if v else ''})")
        if len(g) > 1:
            s += f"; {len(g) - 1} more moved ({', '.join(_change(x) for x in g[1:4])}{', ...' if len(g) > 4 else ''})"
        out.append(s)
    return out


def _meta_line(run: Run, k: str) -> str:
    return str(run.meta.get(k, "")) or "-"


def render(a: Run, b: Run, rows: list[Row], min_rel: float, top: int) -> str:
    ix = Index(rows, a, b)
    att = attribution(ix, min_rel)
    L = [f"# sysprof compare: {a.label} -> {b.label}", "", f"**{att['headline']}**", ""]
    L += ["| | A: " + a.label + " | B: " + b.label + " |", "|---|---|---|",
          f"| trace | {a.path} | {b.path} |"]
    for k, name in (("run", "run dir"), ("run_schema", "run kind"), ("point", "point"), ("topo", "topology"),
                    ("conc", "concurrency"),
                    ("window_utc", "window (UTC)"), ("source", "trace source")):
        if a.meta.get(k) or b.meta.get(k):
            L.append(f"| {name} | {_meta_line(a, k)} | {_meta_line(b, k)} |")
    L += ["", "## nodes", "", "| node | A host | B host | |", "|---|---|---|---|"]
    for role in sorted(set(a.nodes) | set(b.nodes), key=lambda x: (x != "P", x)):
        ha, hb = a.nodes.get(role), b.nodes.get(role)
        L.append(f"| {role} | {ha or '-'} | {hb or '-'} | {'changed' if ha != hb else ''} |")
    L += ["", "## result", "", "| metric | scope | A | B | change | |", "|---|---|---|---|---|---|"]
    for k in RESULT:
        r = ix.get(*k)
        if r:
            L.append(f"| {r.metric} | {r.scope} | {_fmt(r.a)} | {_fmt(r.b)} | {_change(r)} | {_verdict(r)} |")
    L += _attribution_md(att)
    L += [
        "",
        (
            f"## what moved (top 10 by relative change; >= {100 * min_rel:.0f}% and above each kind's noise floor; "
            "per-process CPU, threads, per-bucket agentx rows and the agentx summary (mirrored here) excluded)"
        ),
        "",
    ]
    L += [f"{i}. {s}" for i, s in enumerate(_what_moved(rows), 1)] or ["(nothing moved)"]
    con = connections(ix)
    L += ["", "## how the changes connect (rules)", ""] + ([f"- {s}" for s in con] or ["(no rule fired)"])
    secs = sorted({r.section for r in rows}, key=_order)
    for sec in secs:
        sr = [r for r in rows if r.section == sec]
        both = [r for r in sr if r.a is not None and r.b is not None]
        mv = sorted([r for r in both if r.moved], key=lambda r: (-r.score, -abs((r.b or 0) - (r.a or 0))))
        one = [r for r in sr if (r.a is None) != (r.b is None) and r.moved]
        nc = [r for r in sr if r.note]
        if not mv and not one and not nc:
            continue
        L += ["", f"## {sec}: {len(mv)} of {len(both)} rows moved"
              + (f", {len(one)} in one trace only" if one else "") + (f", {len(nc)} not comparable" if nc else ""), ""]
        if mv:
            L += ["| metric | scope | host | A | B | change | |", "|---|---|---|---|---|---|---|"]
            shown = mv if top <= 0 else mv[:top]
            for r in shown:
                u = f" {r.unit}" if r.unit else ""
                L.append(f"| {r.metric} | {r.scope} | {_host(r.host_a, r.host_b)} | {_fmt(r.a)} | {_fmt(r.b)}{u} | "
                         f"{_change(r)} | {_verdict(r)} |")
            if len(shown) < len(mv):
                L.append(f"\n({len(mv) - len(shown)} more; --top 0 for all)")
        for side, lst in (("A", [r for r in one if r.b is None]), ("B", [r for r in one if r.a is None])):
            if lst:
                items = [f"{r.metric} · {r.scope} = {_fmt(r.a if side == 'A' else r.b)}" for r in lst[:12]]
                L.append(f"\nonly in {side}: " + "; ".join(items) + (f"; ... {len(lst) - 12} more" if len(lst) > 12 else ""))
        if nc:
            L.append("\n" + "; ".join(f"{r.metric} · {r.scope} = {_fmt(r.a)} -> {_fmt(r.b)}: {r.note}" for r in nc))
    notes = [f"A: {n}" for n in a.notes] + [f"B: {n}" for n in b.notes]
    if modes := _send_modes_differ(a, b):
        notes.append(f"pd-send phases not compared: {modes}")
    if notes:
        L += ["", "## notes", ""] + [f"- {n}" for n in notes]
    return "\n".join(L) + "\n"


def render_wide(runs: list[Run], min_rel: float, top: int) -> tuple[str, list[dict]]:
    keys: list[tuple[str, str, str]] = []
    for r in runs:
        keys += [k for k in r.rows if k not in keys]
    data = []
    for k in keys:
        ms = [r.rows.get(k) for r in runs]
        m = next(x for x in ms if x)
        vals = [x.value if x else None for x in ms]
        base = vals[0]
        rels = [_rel(base, v) for v in vals[1:] if base is not None and v is not None and abs(v - base) > _floor(m)]
        spread = max((min(abs(x), 10.0) for x in rels), default=0.0)
        hosts = [x.host if x else None for x in ms]
        data.append({"section": m.section, "metric": m.metric, "scope": m.scope, "unit": m.unit, "kind": m.kind,
                     "better": m.better, "hosts": hosts, "values": vals, "max_rel_vs_first": spread,
                     "moved": spread >= min_rel})
    L = [f"# sysprof compare: {len(runs)} runs (vs the first)", "", "| # | label | trace | nodes |", "|---|---|---|---|"]
    for i, r in enumerate(runs):
        L.append(f"| {i} | {r.label} | {r.path} | {' '.join(f'{k}={v}' for k, v in sorted(r.nodes.items()))} |")
    for sec in sorted({d["section"] for d in data}, key=_order):
        mv = sorted([d for d in data if d["section"] == sec and d["moved"]], key=lambda d: -d["max_rel_vs_first"])
        if not mv:
            continue
        L += ["", f"## {sec}: {len(mv)} rows moved >= {100 * min_rel:.0f}% vs the first", "",
              "| metric | scope | hosts | " + " | ".join(r.label for r in runs) + " |", "|---|---|---|" + "---|" * len(runs)]
        for d in (mv if top <= 0 else mv[:top]):
            hs = d["hosts"]
            host = hs[0] or "" if len(set(hs)) == 1 else "/".join(h or "-" for h in hs)
            L.append(f"| {d['metric']} | {d['scope']} | {host} | " + " | ".join(_fmt(v) for v in d["values"]) + " |")
    return "\n".join(L) + "\n", data


def main_compare(args) -> int:
    paths = args.traces
    if len(paths) < 2:
        print("compare needs two or more traces", flush=True)
        return 2
    labels = [x.strip() for x in args.labels.split(",")] if args.labels else []
    if len(paths) == 2:
        labels = [args.label_a or (labels[0] if labels else None), args.label_b or (labels[1] if len(labels) > 1 else None)]
    labels = [(labels[i] if i < len(labels) and labels[i] else Path(p).stem) for i, p in enumerate(paths)]
    try:
        refs = load_refs(args)
    except (OSError, ValueError) as e:
        print(f"compare: reference not readable ({e})", flush=True)
        return 2
    runs = [load(p, lab, kit=not args.no_kit, refs=refs) for p, lab in zip(paths, labels)]
    if len(runs) == 2:
        rows = diff(runs[0], runs[1], args.min_rel)
        if args.json:
            ix = Index(rows, *runs)
            print(json.dumps({
                "a": {"label": runs[0].label, "trace": runs[0].path, "meta": runs[0].meta, "nodes": runs[0].nodes},
                "b": {"label": runs[1].label, "trace": runs[1].path, "meta": runs[1].meta, "nodes": runs[1].nodes},
                "attribution": attribution(ix, args.min_rel),
                "min_rel": args.min_rel, "what_moved": _what_moved(rows), "connections": connections(ix),
                "rows": [asdict(r) | {"rel": _pct(r), "change": _change(r), "verdict": _verdict(r)} for r in rows],
                "notes": {"a": runs[0].notes, "b": runs[1].notes},
            }, indent=1, default=lambda x: None if isinstance(x, float) and not math.isfinite(x) else str(x)))
        else:
            print(render(runs[0], runs[1], rows, args.min_rel, args.top), end="")
        return 0
    text, data = render_wide(runs, args.min_rel, args.top)
    if args.json:
        print(json.dumps({"runs": [{"label": r.label, "trace": r.path, "meta": r.meta, "nodes": r.nodes} for r in runs],
                          "min_rel": args.min_rel, "rows": data}, indent=1))
    else:
        print(text, end="")
    return 0

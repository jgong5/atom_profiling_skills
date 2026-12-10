# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``python -m hostview verdict``: is one P/D point bound by GPU compute alone?

One page per point (verdict.md + verdict.json) from the point's trace: the
limiting role (handoff, decode, producer, or demand: the client concurrency C
when neither side is full), every criterion of the spec (value,
target, pass, source, confidence), and the non-compute losses in two measures
that are never mixed:

- **wall**: share of the limiting GPU's wall clock (the producer's binding PP
  stage, or a decode node);
- **tok/s**: the producer's computed tok/s below the run's own ceiling (the
  capacity ledger's C, full steps at F = 1 from the run's own pass-time fit, when
  every stage's fit is good; else its full-feed rate at F = 1; the stage fit beside
  it; ``--ceiling`` overrides), by feed segment and dominant gate. A run with
  none of these has no ceiling: what needs one is not measured (M-CEIL).

Every criterion keeps its row. An absent input gives the exact status of the
trace's ``atom.coverage`` instants (coverage.py; a kit import's name the
kit's keep-list as the cause), and a criterion with any unmeasured term is not
judged (passed None), never a pass. Seats, CUDA-graph sizes and the token
budget are the servers' launch facts (launchfacts.py). An aggregated
deployment (nodes S<i>) is judged on its decode views; the P/D hand-off
criteria do not apply to it.

The intervals and their classification are SQL (``atom.verdict``); this module
aggregates them the way the ledger scripts do and judges. Kernel-level items
(collective waits, side-stream kernels) are out of scope: they are reported as
system-level upper bounds and never fail a verdict.
"""

from __future__ import annotations

import json
import re
import shlex
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

from hostview import CONTRACT, decode_index, launchfacts, source_digest
from hostview import coverage as cov
from hostview.stagefit import token_budget

VERDICT_VERSION = 6  # the page's rules: bump when a criterion or the role rule changes

CEILING_FULL_S = 60.0  # full-feed seconds the run's own ceiling needs; else the stage fit, else none (M-CEIL)
FULL_STEP_TOK = float(launchfacts.FALLBACK["max_num_batched_tokens"])  # ATOM's default token budget
M_CEIL = "not measured: no producer ceiling (no full-feed intervals and no stage fit; give --ceiling or a stage reference)"
AVOIDABLE_OK = 0.02  # P8: avoidable compute (draft window rebuild + big prefix losses) per computed token
ACCOUNT_OK = 0.01  # S2: unexplained, and E-only / n.a. buckets, each at most this share of the limiting GPU's wall
FIT_OK_R2 = 0.8  # the capacity ledger's pass-time fit predicts a stage's time from this R2 (its FIT_MIN_R2)
# P10-P12 (spans trace, atom.headreplay): what the PP head costs
HEAD_SHARE_OK = 1.5  # P10: head share, points of the stage-0 GPU's wall
HEAD_GIL_OFF = 0.10  # P11: the head main thread busy but off CPU, share of its samples ...
HEAD_GIL_EXCESS = 0.3  # ... with another head thread on CPU this much above the base rate
HEAD_BLOCKS_OK = 0.25  # P12: block accounting (allocate, publish, free) share of the head main thread's wall
DEGRADED_HIT = 0.5  # a 'degraded' hand-off minute: decode holds under half the prefix ...
DEGRADED_QUEUE_X = 3.0  # ... while the worst pd-send queue exceeds 3x the stage-0 write
DEGRADED_OK = 0.10  # S3 fails when degraded minutes exceed this share of the window
HELD_OK = 0.73  # D7: decode prefix held when retention suffices; a labelled default (HELD_OK_SOURCE), --held-ok
HELD_OK_SOURCE = "calibrated on one workload, not derived"
ERRORS_OK = 1e-4  # failed requests per request
EVICTED_OK = 0.01  # V1: a GPU process's queues evicted by the KFD at most this share of the window
KFD_SAMPLED_OK = 0.9  # V1: a node counts as recorded when its kfd sampler read GPU processes this share of the window
BUSY_VS_F = 0.9  # V2: GPU busy % below this x the device compute share = the GPU idled inside the forward (healthy >= 1.03)
# D4 with decode spans: the TP workers' wait for the next step, a share of the step (1:1 step time; overlapping
# schedule / postprocess with the forward leaves only the step's hand-off, well under 1% of a decode step)
DECODE_HOST_GAP_OK = 0.01
# in a closed loop the limiting role is whoever is really full
SEATS_FULL = 0.6  # a decode tier below this share of its seats, D6 passing, cannot bind
SPARE_FULL = 0.10  # the producer is full within this share of its full rate (ceiling x full-feed F) ...
QUEUE_FULL_X = 0.5  # ... or when its queue is over this share of the client TTFT
# Hand-off role: (a) finished requests hold over this share of the KV pool while the kv gate is closed,
# with kv_blocks the dominant gate for HANDOFF_GATE_TIME of the window; or (b) decode parked loads.
HANDOFF_HELD = 0.25
HANDOFF_GATE_TIME = 0.25
DECODE_PARKED = 0.05  # (b): parked P->D loads over this share of a decode's resident seats
STORE_USABLE_OK = 0.95  # V3: usable Store (planned x the smallest pool's fill ratio) / planned
STRANDED_OK = 0.25  # V4: stranded objects in the peak minute / objects the Store writes in a minute
HELD_TRACK = "kv blocks held by finished requests (share)"  # the hand-off rule's inputs (engine metrics)
KV_CLOSED_TRACK = "admission gate closed share gate=kv_blocks"
PQ = "producer queue (incl. Store-load waits)"  # request_queue_time counts the Store-load park
PR = "producer running (prefill)"
NA_AGG = "not applicable: aggregated server: no P/D hand-off"
GATE_UNM = "gate unmeasured"  # a fed interval no gate summary covers: its loss is no gate's
F_UPPER = "F includes upstream wait"  # the pp-stage interim (atom_v_stage_busy_iv): F is an upper bound
NO_SPANS = "not measured: no spans trace given (--spans)"
NO_STORE = "not applicable: no Store in the deployment"
# the trace's node tags: process names '<node> · <role>', less the per-server keys of a node with several servers
NODES_SQL = ("SELECT DISTINCT substr(name, 1, instr(name, ' · ') - 1) AS node FROM process "
             "WHERE name GLOB '[PDS]*-* · *' AND substr(name, 1, instr(name, ' · ') - 1) NOT GLOB '*/*'")
STORE_PUB = ("not available on the public path: {what} (third-party endpoint: the Mooncake master's /metrics, a "
             "default-off scrape target)")


@dataclass
class Criterion:
    id: str
    role: str
    scope: str
    value: float | str | None
    target: str
    passed: bool | None  # None: not measured here (see note)
    source: str
    confidence: str  # M measured, D derived, E estimate, n/a
    note: str = ""
    gain_tok_s_gpu: float | None = None  # estimated tok/s/GPU if it passed (E), None: not quantified
    gain_basis: str = ""
    lever: str = ""  # register rows this criterion maps to
    gain_upper: float = 0.0  # the part of the gain that is an upper bound (counts half), when only a part is
    gain_max: float | None = None  # a separate upper bound on the gain (not ranked), when the criterion has one


@dataclass
class Loss:
    bucket: str
    role: str
    scope: str
    measure: str  # 'wall', 'seats', 'tok/s' or 'A pts'
    share: float  # wall: share of the limiting GPU's wall; tok/s: points of the ceiling; A pts: of the ledger's A
    tok_s: float | None
    owner: str
    source: str
    confidence: str
    note: str = ""


@dataclass
class Verdict:
    run: str
    point: str
    binding_role: str
    binding_why: str
    gpu_bound: str  # yes / no / undetermined / invalid
    first_fail: str | None
    failing: list[str] = field(default_factory=list)
    ranked: list = field(default_factory=list)
    structural: list = field(default_factory=list)
    criteria: list[Criterion] = field(default_factory=list)
    losses: list[Loss] = field(default_factory=list)
    producer: dict = field(default_factory=dict)
    decode: list[dict] = field(default_factory=list)
    ttft: dict = field(default_factory=dict)
    producer_clock: list = field(default_factory=list)
    stagefit: dict = field(default_factory=dict)
    quantiles: dict = field(default_factory=dict)
    decode_index: dict = field(default_factory=dict)  # D6 vs the reference, nodes whose config matches it
    decode_peers: dict = field(default_factory=dict)  # D6 vs the run's other decodes (decode_index.peer_index)
    decode_ref_why: dict = field(default_factory=dict)  # node -> why it is not compared with the reference
    decode_ref_loaded: bool = False  # a decode reference was read
    decode_ref_beta: float | None = None
    notes: list[str] = field(default_factory=list)
    health: dict = field(default_factory=dict)  # atom.health: GPU process evictions, node memory
    invalid: str = ""  # why the point is not a performance result (V1), "" when valid
    unjudged: str = ""  # why the role is not judged: device time not compute (V2), or no decode metrics and the producer not full
    unjudged_parts: list[str] = field(default_factory=list)  # the same reasons, one each (_unjudge)
    tp: dict = field(default_factory=dict)  # the engine's tracepoints (atom.tp_summary); {} without tp notes
    fill: dict = field(default_factory=dict)  # how full each side is (producer spare / queue, decode seats / D6)
    ceiling: dict = field(default_factory=dict)  # the producer ceiling: tok_s, source, capacity, full_feed, ref_fit, given, legacy
    capacity: dict = field(default_factory=dict)  # the capacity ledger (capacity.ledger): A / C / B1 / B2, fit, loop, Store
    account: dict = field(default_factory=dict)  # S2: the limiting GPU's wall as buckets, unexplained, E-only / n.a.
    flags: list[str] = field(default_factory=list)  # validity flags (V3 / V4): confounds, not levers; the role stands
    store: dict = field(default_factory=dict)  # Store capacity (usable / plan) and stranded objects
    hold: dict = field(default_factory=dict)  # hand-off hold per finished request (both definitions) and its split
    storeload: dict = field(default_factory=dict)  # Store load per request (atom.storeload) and the load threads' split
    head: dict = field(default_factory=dict)  # the PP head's cost (spans trace, atom.headreplay): share, GIL, blocks
    pace: dict = field(default_factory=dict)  # P5's pacing call (spans trace): which stage and resource paces
    tool: dict = field(default_factory=dict)  # tool version and source digest
    schema: str = "kit"  # the trace's run_schema (atom.contract): skill, or kit (older kit imports write none)
    coverage: dict = field(default_factory=dict)  # (family, scope) -> 'present' | status text (atom.coverage)
    nodes: list[str] = field(default_factory=list)  # the trace's node tags (P-*, D<i>-*, S<i>-*)
    launch: dict = field(default_factory=dict)  # server key (node tag, '<tag>/<server>' on a shared node) -> launch facts
    why: dict = field(default_factory=dict)  # area (producer, decode, gates, ttft, ...) -> why it is not measured
    avoidable: dict = field(default_factory=dict)  # P8's inputs (atom.sessions)
    thresholds: dict = field(default_factory=dict)  # thresholds a run may override, with their source

    @property
    def prefill_node(self) -> str | None:
        return next((n for n in self.nodes if n.startswith("P-")), None)

    @property
    def aggregated(self) -> bool:
        """Aggregated servers only (nodes S<i>): no P/D hand-off to judge."""
        return any(n.startswith("S") for n in self.nodes) and not any(n[:1] in "PD" for n in self.nodes)


def _rows(tp, sql: str) -> list[dict]:
    return [dict(r.__dict__) for r in tp.query(sql)]


# -- coverage and launch facts --------------------------------------------------------------
def _instants(tp, name: str) -> list[dict]:
    """The debug args of every slice named ``name`` (instants), one dict each, in trace order."""
    out: dict[int, dict] = {}
    for r in _rows(tp, "SELECT s.id, substr(a.key, 7) AS k, coalesce(a.int_value, a.real_value, a.string_value) AS x "
                       f"FROM slice s JOIN args a USING (arg_set_id) WHERE s.name = '{name}' AND a.key GLOB 'debug.*' "
                       "ORDER BY s.ts, s.id"):
        out.setdefault(r["id"], {})[r["k"]] = r["x"]
    return list(out.values())


def _read_coverage(tp, v: Verdict) -> None:
    """The run schema, the coverage instants and the node tags of the trace."""
    c = _instants(tp, "atom.contract")
    v.schema = (c[0].get("run_schema") if c else None) or "kit"
    v.coverage = {(a.get("family") or "", a.get("scope") or ""): a.get("status") or "" for a in _instants(tp, "atom.coverage")}
    v.nodes = sorted(r["node"] for r in _rows(tp, NODES_SQL))
    gc = _rows(tp, "SELECT 1 AS x FROM process_counter_track WHERE name = 'gc pause share' LIMIT 1")
    v.why["engine gc"] = ("in the trace (atom.gc, the card); P9 reads the spans' gc slices" if gc
                          else _engine_why(v, "gc-pause"))


def _cov_status(v: Verdict, family: str, scope: str | None = None) -> str | None:
    """A coverage family's status: of ``scope``, else the first of its rows that is not present (the family-level row
    first), else 'present'; None when the trace has no row of it."""
    rows = sorted(((s, st) for (f, s), st in v.coverage.items() if f == family and scope in (None, s)),
                  key=lambda x: x[0] != "")
    if not rows:
        return None
    return next((st for _, st in rows if not st.startswith("present")), "present")


def _engine_why(v: Verdict, family: str) -> str:
    """Why the trace lacks an engine family's tracks: its coverage status (M-PR, M-SCR, M-NA); the kit's cause on an
    older kit import (no coverage); re-import only when the coverage says the scrape had the family."""
    metrics, change, _roles = cov.ENGINE[family]
    st = _cov_status(v, family)
    if st is None:
        cause = cov.CAUSE_KIT if v.schema == "kit" else "no coverage row of it in the trace"
        return f"not measured: needs {', '.join(metrics)} ({change}); {cause}"
    if st == "present":
        return f"not measured: the scrape has {', '.join(metrics)} but the trace has no track of it ({REIMPORT} the run)"
    return st


def _server(v: Verdict, node: str | None) -> str:
    """The server a key names (its launch name), else the key."""
    return (v.launch.get(node) or {}).get("name") or node or "?"


def _node_of(key: str) -> str:
    """The node tag of a server key ('<tag>/<server>' when its node runs several servers)."""
    return key.split("/", 1)[0]


def _dt_why(v: Verdict, node: str | None) -> str:
    """M-DT for the server of ``node``: its coverage text, else the vocabulary's."""
    server = _server(v, node)
    st = _cov_status(v, "device timer", server)
    if st == "present":
        return f"not measured: no atom:gpu_forward_seconds series of {server} (tp_rank 0) in the trace"
    return st or f"not measured: device timer off on {server} (set ATOM_ENABLE_METRICS_DEVICE_TIMER=1)"


def _absent(v: Verdict, family: str) -> str:
    """The coverage statuses of ``family`` that are not present, joined; '' when none is."""
    return "; ".join(dict.fromkeys(st for (f, _), st in sorted(v.coverage.items()) if f == family
                                   and not st.startswith("present")))


def _read_launch(tp, v: Verdict) -> None:
    """Per server key (its node tag; '<tag>/<server>' when the node runs several servers, as its decode views are
    keyed) the server's launch facts: name, argv, facts (launchfacts: seats, graph sizes, token budget with their
    sources), GPUs. A skill trace's atom.launch instants; a kit import writes none, so its run dir's env.txt ARGS
    lines (KitRun.launch); a fact no source gives is the fallback summary."""
    from hostview.pointsum import server_gpus

    for a in _instants(tp, "atom.launch"):
        if a.get("kind") != "server" or not a.get("tag"):
            continue
        argv = shlex.split(a.get("argv") or "")
        facts = {**launchfacts.resolve(argv, None), **launchfacts.from_args(a)}
        v.launch[a.get("key") or a["tag"]] = {"name": a.get("name"), "argv": argv, "facts": facts,
                                               "gpus": a.get("server_gpus"), "snapshot": a.get("snapshot") or ""}
    if v.schema != "kit" or not v.run or not Path(v.run).is_dir():
        return
    from hostview.runsrc import KitRun

    src = KitRun(v.run)
    for node in v.nodes:
        m = re.match(r"(P|D(\d+))-", node)
        if not m:
            continue
        name = "prefill" if m[1] == "P" else f"decode{m[2]}"
        snap = src.launch(name) or {}
        argv = snap.get("argv") or []
        try:
            gpus = server_gpus(argv) if argv else None
        except ValueError:
            gpus = None
        v.launch[node] = {"name": name, "argv": argv, "gpus": gpus, "snapshot": snap.get("source") or "",
                          "facts": launchfacts.resolve(argv, None, f"launch argv ({snap.get('source')})")}


# -- producer -------------------------------------------------------------------------------
def _producer_why(v: Verdict) -> str:
    """Why the trace has no producer stage intervals: no prefill server (M-NA), else pp-stage's coverage (M-PR)."""
    if not v.prefill_node:
        return _cov_status(v, "pp-stage") or "not applicable: no prefill server in the deployment"
    return _engine_why(v, "pp-stage")


def _stage_steps_without_f(tp) -> bool:
    """PP stage steps in the window with no device compute share and no busy interim (atom_v_stage_iv holds
    only intervals with F): the pp-stage family is there, its device parts are not."""
    steps = _rows(tp, "SELECT 1 AS x FROM _atom_v_raw r, atom_window w WHERE r.role GLOB 'PP stage * (engine metrics)' "
                      "AND r.track = 'steps/s' AND r.ts_prev >= w.ts AND r.ts <= w.ts_end LIMIT 1")
    return bool(steps) and not _rows(tp, "SELECT 1 AS x FROM atom_v_stage_busy_iv LIMIT 1")


def _f_upper_text(v: Verdict) -> str:
    """The pp-stage interim's label: F read from the device timer's busy share, an upper bound."""
    return (f"{F_UPPER}: F is the device timer's busy share per stage (atom:gpu_forward_seconds, tp_rank 0: compute + "
            f"the wait for the upstream stage), an upper bound of F; R not measured ({_engine_why(v, 'pp-stage')})")


def _producer(tp, v: Verdict) -> None:
    st = _rows(tp, "SELECT * FROM atom_v_stage_iv")
    upper = False
    if not st:  # the pp-stage interim: the device timer's busy share per stage, F + R (an upper bound of F)
        st = _rows(tp, "SELECT stage, ts, ts_prev, dt, busy_upper AS f, NULL AS r, steps_per_s FROM atom_v_stage_busy_iv")
        upper = bool(st)
    if not st and not _stage_steps_without_f(tp):
        v.why["producer"] = _producer_why(v)
        v.notes.append(f"producer: {v.why['producer']}")
        return
    if not st:  # stage steps without the device parts: the device timer is off
        v.why["producer"] = _dt_why(v, v.prefill_node)
        v.notes.append(f"producer: stage device compute (F) {v.why['producer']}")
        return
    feed = {r["ts"]: r for r in _rows(tp, "SELECT * FROM atom_v_feed_seg")}
    gates = bool(_rows(tp, "SELECT 1 AS x FROM atom_v_gate_summary LIMIT 1"))
    if not gates:  # no gate summary: an interval of no dominant gate is not 'gate none'
        v.why["gates"] = _engine_why(v, "prefill-admission") + (
            "; no 'Gates closed' summary in the producer log" if v.schema == "kit" else "")
        for f in feed.values():
            f["seg_ledger"] = "gate unmeasured" if f["seg_ledger"] == "gate none" else f["seg_ledger"]
    stages = sorted({r["stage"] for r in st})
    by = {s: [r for r in st if r["stage"] == s] for s in stages}
    T = sum(r["dt"] for r in by[stages[0]])
    F = {s: sum(r["f"] * r["dt"] for r in by[s]) / T for s in stages}
    # R (upstream wait) None when no interval carries it: I and side work then have no R to take off
    R = {s: sum(r["r"] * r["dt"] for r in by[s]) / T if all(r["r"] is not None for r in by[s]) else _tw(by[s], "r")
         for s in stages}
    SPS = {s: sum(r["steps_per_s"] * r["dt"] for r in by[s]) / T for s in stages}
    ms = {s: F[s] / SPS[s] * 1000 for s in stages}
    busy = {r["gpu_index"]: r["busy_pct"] for r in _rows(tp, "SELECT * FROM atom_v_gpu_busy WHERE node GLOB 'P-*'")}
    busy_src = "GPU rank in PCI order = stage (D)"
    try:  # gpuclk maps each stage to its GPU by the KFD location id: use it when the kit sampled clocks
        tp.query("INCLUDE PERFETTO MODULE atom.gpu")
        mapped = {r["stage"]: r["busy_mean"] for r in _rows(tp, "SELECT stage, busy_mean FROM atom_stage_gpu WHERE busy_mean IS NOT NULL")}
        if len(mapped) == len(stages):
            busy, busy_src = mapped, "gpuclk stage -> GPU map (M)"
        clk = _rows(tp, "SELECT stage, sclk_active, sclk_vs_median, cap_share FROM atom_stage_gpu_vs_median")
        if clk:
            v.producer_clock = clk
    except Exception:  # noqa: BLE001,S110 - no gpuclk tracks: keep the PCI-order mapping
        pass
    # V2: a stage whose GPU was far less busy than its device time is not computing (evicted, waiting in the forward);
    # an upper bound of F cannot tell
    idle = [] if upper else sorted(s for s in stages if busy.get(s) is not None and busy[s] / 100 < BUSY_VS_F * F[s])
    used = [s for s in stages if s not in idle] or stages
    b = max(stages, key=lambda s: F[s])  # the stage that paces the pipeline, flagged (V2) or not
    mean_f = sum(F[s] for s in used) / len(used)
    bal = sum(ms[s] for s in used) / len(used)
    tok = {ts: (f["tok_per_s"] or 0.0) * f["dt"] for ts, f in feed.items()}
    passes = {ts: (f["passes_per_s"] or 0.0) * f["dt"] for ts, f in feed.items()}
    gauges = ("kv_held", "kv_used", "deferred_free", "parked_load", "finished_per_s")
    # binding stage inherited non-compute 1 - F_b by the ledger's segment
    segs: dict[str, dict] = {}
    for r in by[b]:
        f = feed.get(r["ts"])
        seg = f["seg_ledger"] if f else "unjoined"
        d = segs.setdefault(seg, {"dt": 0.0, "loss": 0.0, "f": 0.0, "tok": 0.0, "passes": 0.0, "ctx": 0.0, "ctx_tok": 0.0,
                                  **{g: [0.0, 0.0] for g in gauges}})
        d["dt"] += r["dt"]
        d["loss"] += (1 - r["f"]) * r["dt"]
        d["f"] += r["f"] * r["dt"]
        d["tok"] += tok.get(r["ts"], 0.0)
        d["passes"] += passes.get(r["ts"], 0.0)
        if f and f["ctx_per_s"] is not None:
            d["ctx"] += f["ctx_per_s"] * f["dt"]
            d["ctx_tok"] += tok.get(r["ts"], 0.0)
        for g in gauges:
            if f and f[g] is not None:
                d[g][0] += f[g] * r["dt"]
                d[g][1] += r["dt"]
    floor = segs.get("floor")
    # a full step is the producer's token budget: its launch facts (a kit's env), else the full feed's, else ATOM's
    step, step_src = token_budget(v.run) if v.schema == "kit" else (None, "")
    fact = ((v.launch.get(v.prefill_node) or {}).get("facts") or {}).get("max_num_batched_tokens")
    if not step and fact and fact["source"] != launchfacts.FALLBACK_SOURCE:
        step, step_src = float(fact["value"]), fact["source"]
    if not step and floor and floor["passes"]:
        step, step_src = floor["tok"] / floor["passes"], "full-feed tok/pass"
    if not step:
        step, step_src = FULL_STEP_TOK, f"{launchfacts.FALLBACK_SOURCE}: {FULL_STEP_TOK:,.0f}"
    # passes beyond full steps on the binding stage: x the run's own per-pass fixed cost (_p3_fit) = P3
    excess = sum(max(0.0, passes.get(r["ts"], 0.0) - tok.get(r["ts"], 0.0) / step) for r in by[b])
    tok_s = sum(tok.values()) / T
    pas_s = sum(passes.values()) / T
    v.producer = {
        "F_upper": upper, "F_source": _f_upper_text(v) if upper else "atom:pp_stage_seconds_total part gpu_forward",
        "full_step_tok": step, "full_step_source": step_src,
        "window_s": T, "intervals": len(by[stages[0]]), "computed_tok_s": tok_s, "passes_per_s": pas_s,
        "tok_per_pass": tok_s / pas_s if pas_s else None, "binding_stage": b,
        "stages": [{"stage": s, "F": F[s], "F_upper": upper, "R": R[s], "I": None if R[s] is None else 1 - F[s] - R[s],
                    "imbalance": F[b] - F[s],
                    "inherited": 1 - F[b], "steps_per_s": SPS[s], "gpu_ms_per_step": ms[s], "busy_pct": busy.get(s),
                    "side_work": (busy[s] / 100 - F[s] - (R[s] or 0.0)) if busy.get(s) is not None else None,
                    "side_work_upper": R[s] is None,  # busy - F: an upper bound (R not measured)
                    "device_not_compute": s in idle}
                   for s in stages],
        "busy_source": busy_src, "mean_F": mean_f, "imbalance": F[b] - mean_f, "step_ratio": ms[b] / bal,
        "device_not_compute": idle, "stages_used": used, "binding_not_compute": b in idle,
        "partial_excess_passes": excess, "partial_step_fixed": None, "partial_step_fixed_source": "",
        "partial_step_fixed_confidence": "n/a", "gates_measured": gates,
        "segments": {k: {"time": d["dt"] / T, "loss": d["loss"] / T, "F": d["f"] / d["dt"],
                         "tok_per_pass": d["tok"] / d["passes"] if d["passes"] else None,
                         "ctx_per_tok": d["ctx"] / d["ctx_tok"] if d["ctx_tok"] else None,
                         **{g: d[g][0] / d[g][1] if d[g][1] else None for g in gauges}} for k, d in segs.items()},
        "full_feed": {"time": floor["dt"] / T, "seconds": floor["dt"], "F": floor["f"] / floor["dt"], "tok_s": floor["tok"] / floor["dt"],
                      "tok_per_pass": floor["tok"] / floor["passes"] if floor["passes"] else None,
                      "ctx_per_tok": floor["ctx"] / floor["ctx_tok"] if floor["ctx_tok"] else None} if floor else None,
        "demand_time": segs.get("demand", {}).get("dt", 0.0) / T,
        "kv_gate_time": segs.get("gate kv_blocks", {}).get("dt", 0.0) / T if gates else None,
        "store_load_gate_time": segs.get("gate load_parked_cap", {}).get("dt", 0.0) / T if gates else None,
        "ctx_per_tok": (sum(d["ctx"] for d in segs.values()) / sum(d["ctx_tok"] for d in segs.values())
                        if sum(d["ctx_tok"] for d in segs.values()) else None),
        "handoff": _handoff_kv(list(feed.values())),
    }
    _below_floor(v.producer)
    if upper:
        v.notes.append(f"producer: {v.producer['F_source']}")
    # losses by feed segment: the computed tok/s below the ceiling by segment and dominant gate (points)
    rd: dict[tuple[str, str], dict] = {}
    for f in feed.values():
        if f["seg_readout"] is None:
            continue
        d = rd.setdefault((f["seg_readout"], f["dominant"]), {"dt": 0.0, "tok": 0.0, "n": 0})
        d["dt"] += f["dt"]
        d["tok"] += tok[f["ts"]]
        d["n"] += 1
    Tr = sum(f["dt"] for f in feed.values())
    v.producer["feed_losses"] = [  # loss_pts once the ceiling is known (_feed_pts)
        {"segment": s, "dominant": g, "n": d["n"], "time": d["dt"] / Tr, "tok_s": d["tok"] / d["dt"]}
        for (s, g), d in sorted(rd.items(), key=lambda kv: (kv[0][0], -kv[1]["dt"]))
    ]


def _wmean(rows: list[dict], key: str, weight) -> float | None:
    """Weighted mean of rows[key] over the rows that have it (None without weight)."""
    xs = [(r[key], weight(r)) for r in rows if r.get(key) is not None and weight(r)]
    w = sum(x[1] for x in xs)
    return sum(x[0] * x[1] for x in xs) / w if w else None


def _handoff_kv(feed: list[dict]) -> dict:
    """KV held by finished requests (deferred-free, waiting for the P->D hand-off): its share of the pool over the
    window and while the kv gate is closed (weighted by its closed share), the used share there, requests held."""
    if not feed or all(f.get("kv_held") is None for f in feed):
        return {}
    dt = sum(f["dt"] for f in feed)

    def kvc(f):
        return (f["kv_closed"] or 0.0) * f["dt"]

    return {"held_window": _wmean(feed, "kv_held", lambda f: f["dt"]), "held_kv_closed": _wmean(feed, "kv_held", kvc),
            "used_kv_closed": _wmean(feed, "kv_used", kvc), "deferred_kv_closed": _wmean(feed, "deferred_free", kvc),
            "kv_closed_time": sum(kvc(f) for f in feed) / dt if dt else None,
            "deferred_free": _wmean(feed, "deferred_free", lambda f: f["dt"]),
            "parked_load": _wmean(feed, "parked_load", lambda f: f["dt"]),
            "finished_per_s": _wmean(feed, "finished_per_s", lambda f: f["dt"]),
            **({"missing": KV_CLOSED_TRACK} if all(f.get("kv_closed") is None for f in feed) else {})}


def _below_floor(p: dict) -> None:
    """Each fed segment of the binding stage split at the full-feed F (the per-step floor): the floor part
    (time x (1 - max(F_floor, F_seg)), P4) and the part below it (time x (F_floor - F_seg), the gates': S5, S10, S11), so that
    no loss counts twice. The hand-off's part of the kv gate: its excess over comparable intervals (the other gates,
    the floor) x the marginal hand-off KV share (held / used, kv segment vs the floor), and an upper bound (F -> 1)."""
    segs, ff = p["segments"], p.get("full_feed")
    fed = {k: d for k, d in segs.items() if k not in ("demand", "unjoined")}
    if not ff:
        p["floor_split"] = None
        return
    fl = ff["F"]
    p["floor_split"] = {"F_floor": fl, "floor": sum(d["time"] * (1 - max(fl, d["F"])) for d in fed.values()),
                        "below": {k: d["time"] * max(0.0, fl - d["F"]) for k, d in fed.items() if k.startswith("gate ")}}
    kv = segs.get("gate kv_blocks")
    hk = p.get("handoff")
    if not kv or not hk:
        return
    oth = [d for k, d in fed.items() if k.startswith("gate ") and k != "gate kv_blocks"]
    t_o = sum(d["time"] for d in oth)
    f_o = sum(d["F"] * d["time"] for d in oth) / t_o if t_o else None
    ref = segs.get("floor")
    share = None
    if ref and kv.get("kv_held") is not None and ref.get("kv_held") is not None and kv.get("kv_used") is not None \
            and ref.get("kv_used") is not None and kv["kv_used"] - ref["kv_used"] > 0.005:
        share = min(1.0, max(0.0, (kv["kv_held"] - ref["kv_held"]) / (kv["kv_used"] - ref["kv_used"])))
    hk.update({"kv_segment_F": kv["F"], "others_F": f_o, "floor_F": fl, "marginal_share": share,
               "excess_vs_others": kv["time"] * max(0.0, f_o - kv["F"]) if f_o is not None else None,
               "excess_vs_floor": kv["time"] * max(0.0, fl - kv["F"]), "upper": kv["time"] * (1 - kv["F"])})


def _feed_pts(rows: list[dict], ceiling: float | None) -> list[float | None]:
    """Each feed segment's loss: points of the ceiling the row's time computed below it (None without a ceiling)."""
    return [r["time"] * (ceiling - r["tok_s"]) / ceiling * 100 if ceiling else None for r in rows]


def _capacity(tp, v: Verdict) -> None:
    """The capacity ledger of the point (capacity.ledger: atom.capacity and the run dir's per-pass log): {} on error."""
    from hostview.capacity import ledger

    try:
        v.capacity = ledger(tp, v.run or None)
    except Exception as e:  # noqa: BLE001 - the page stands without it
        v.capacity = {}
        v.notes.append(f"capacity ledger not computed: {type(e).__name__}: {e}")


def _own_fit(v: Verdict, stage: int) -> dict | None:
    """The capacity ledger's primary pass-time fit of ``stage`` when it is good (R2 >= FIT_OK_R2), else None."""
    f = (v.capacity or {}).get("fit") or {}
    x = ((f.get("methods") or {}).get(f.get("primary")) or {}).get("stages", {}).get(stage)
    return x if x and x.get("a_ms") is not None and (x.get("r2") or 0) >= FIT_OK_R2 else None


def _p3_fit(v: Verdict) -> None:
    """P3 at the run's own per-pass fixed cost (the binding stage's fitted intercept) when its fit is good."""
    p = v.producer
    b = p.get("binding_stage") if p else None
    x = _own_fit(v, b) if b is not None else None
    if not x:
        return
    p["partial_step_fixed"] = p["partial_excess_passes"] * x["a_ms"] / 1000 / p["window_s"]
    p["partial_step_fixed_source"] = (f"passes x the run's own per-pass fixed cost (stage {b} a {x['a_ms']:.1f} ms, "
                                      f"R2 {x['r2']:.3f}; {v.capacity['fit']['primary']})")
    p["partial_step_fixed_confidence"] = "D"


def _capacity_c(v: Verdict) -> dict:
    """The capacity ledger's C (full steps at F = 1, the window's composition) when every stage's fit is good:
    {tok_s, stage, method, range}; else {why}."""
    led = v.capacity or {}
    if not led or led.get("skipped"):
        return {"why": led.get("skipped") or "no capacity ledger"}
    c = led.get("C") or {}
    if c.get("tok_s") is None:
        return {"why": c.get("why") or "not measured"}
    if not str(c.get("method", "")).endswith("@ window"):
        return {"why": f"C {c['tok_s']:,.0f} at {c['method']}, not the window's composition"}
    return {k: c[k] for k in ("tok_s", "stage", "method", "range")}


def _ceiling(v: Verdict, given: float | None, ref: dict | None) -> None:
    """Producer tok/s at full steps, F = 1 (the capacity ledger's C when every stage's fit is good, else full-feed tok/s /
    F_b, else the stage fit; --ceiling overrides; else none: M-CEIL), and the full rate spare is read against: the
    ceiling x the full-feed F (the per-step floor is not spare)."""
    p, sf = v.producer, v.stagefit
    cap = _capacity_c(v)
    ff = p.get("full_feed") if p else None
    step = (p.get("full_step_tok") if p else None) or FULL_STEP_TOK
    full = None
    if ff and ff["F"] > 0:
        full = {"tok_s": ff["tok_s"] / ff["F"], "rate": ff["tok_s"], "F": ff["F"], "seconds": ff["seconds"],
                "step_tok": ff["tok_per_pass"]}
    fit = None
    if ref and sf and not sf.get("skipped") and sf.get("ctx_step") and sf.get("tok_step"):
        cpt = sf["ctx_step"] / sf["tok_step"]

        def ms_at(c: float) -> dict:  # per stage ms/step at `step` tokens of c context each, x the run's ratio
            out = {}
            for s in sf["stages"]:
                f = ref["fit"][str(s["stage"])]
                out[s["stage"]] = s["ratio"] * (f["a_ms"] + f["b_ms_per_tok"] * step + f["c_ms_per_ctx"] * c * step)
            return out

        ms = ms_at(cpt)
        slow = max(ms, key=ms.get)
        fit = {"tok_s": step / ms[slow] * 1e3, "stage": slow, "ms_step": ms[slow], "step_tok": step, "ctx_per_tok": cpt,
               "ref_tok_max": (ref.get("tok_range") or [None, None])[1], "ref_step_tok": ref.get("full_step_tok")}
        # the full-feed ceiling at the window's composition: its intervals carry their own context per token
        cw, cf = (p.get("ctx_per_tok"), (ff or {}).get("ctx_per_tok")) if p else (None, None)
        if full and cw and cf and full["seconds"] >= CEILING_FULL_S:  # a full feed too short for a ceiling is not scaled
            a, w = ms_at(cf), ms_at(cw)
            sw, sa = max(w, key=w.get), max(a, key=a.get)  # each composition is paced by its own slowest stage
            full.update({"ctx_per_tok": cf, "window_ctx_per_tok": cw, "scaled_tok_s": full["tok_s"] * a[sa] / w[sw],
                         "scaled_stage": sw, "full_stage": sa})
    if given:
        tok, src = given, "--ceiling"
    elif not p:
        tok, src = None, f"not measured: no producer ceiling (no producer stage intervals: {v.why.get('producer')})"
    elif p.get("binding_not_compute"):
        tok, src = None, ("not measured: no producer ceiling (the binding stage's device time is not compute: V2; give "
                          "--ceiling)")
    elif cap.get("tok_s"):
        tok, src = cap["tok_s"], f"capacity C: the run's own pass-time fit at full steps, stage {cap['stage']}"
    elif p.get("F_upper") and not fit:  # full-feed tok/s / an upper bound of F: a lower bound of the ceiling
        tok, src = None, (f"not measured: no producer ceiling (full-feed tok/s / F would be a lower bound: "
                          f"{p['F_source']}; give --ceiling or a stage reference)")
    elif full and full["seconds"] >= CEILING_FULL_S and not p.get("F_upper"):
        tok, src = full["tok_s"], "full-feed"
    elif fit:
        tok, src = fit["tok_s"], "stage fit" + (f" (full feed {full['seconds']:.0f} s < {CEILING_FULL_S:.0f} s)" if full else "")
    elif full:
        tok, src = None, (f"not measured: no producer ceiling (full feed {full['seconds']:.0f} s < {CEILING_FULL_S:.0f} s "
                          "and no stage fit; give --ceiling or a stage reference)")
    else:
        tok, src = None, M_CEIL
    if tok is None:
        rate, rsrc = None, src
    elif full and src == "full-feed":
        rate, rsrc = full["rate"], f"its full-feed rate, F {full['F']:.3f}"
    elif full:
        rate, rsrc = tok * full["F"], f"the ceiling x the full-feed F {full['F']:.3f}"
    else:
        rate, rsrc = tok, "the ceiling: no full-feed intervals"
    v.ceiling = {"tok_s": tok, "source": src, "capacity": cap, "full_feed": full, "ref_fit": fit, "given": given,
                 "full_rate": rate, "full_rate_source": rsrc}
    if p:
        for r, pts in zip(p["feed_losses"], _feed_pts(p["feed_losses"], tok)):
            r["loss_pts"] = pts


def _ceiling_text(v: Verdict) -> str:
    """The ceiling, its source and both readings."""
    c = v.ceiling
    full, fit, cap = c["full_feed"], c["ref_fit"], c.get("capacity") or {}
    cp = (f"capacity C {cap['tok_s']:,.0f} (stage {cap['stage']}; {cap['method']}; methods {cap['range'][0]:,.0f}-"
          f"{cap['range'][1]:,.0f}; every stage's fit R2 >= {FIT_OK_R2:g})" if cap.get("tok_s") else
          f"capacity C not used: {cap.get('why', 'no ledger')}")
    parts = [f"full-feed {full['rate']:,.0f} tok/s at F {full['F']:.3f} over {full['seconds']:,.0f} s "
             f"({full['step_tok'] or 0:,.0f} tok/pass) -> {full['tok_s']:,.0f} at F = 1" if full else "no full-feed intervals"]
    if full and full.get("scaled_tok_s"):
        parts[0] += (f" at its own composition ({full['ctx_per_tok']:.1f} context tok per new tok), "
                     f"{full['scaled_tok_s']:,.0f} at the window's ({full['window_ctx_per_tok']:.1f}; stage fit of stage "
                     + (str(full["scaled_stage"]) if full["full_stage"] == full["scaled_stage"] else
                        f"{full['full_stage']} at the full feed's, stage {full['scaled_stage']} at the window's") + ", E)")
    hi = fit.get("ref_tok_max") if fit else None  # past the reference's own step budget (16,384) the fit extrapolates
    out = hi and fit["step_tok"] > (fit.get("ref_step_tok") or hi)
    parts += [f"stage fit at {fit['step_tok']:,.0f}-token steps x the run's per-stage ratio {fit['tok_s']:,.0f} (stage {fit['stage']}, "
              f"{fit['ms_step']:.1f} ms/step" + (f"; extrapolated beyond the reference's {hi:,.0f}-token range" if out
                                                  else "") + ")" if fit else "no stage fit (no stage reference or no context track)"]
    if c["tok_s"] is None:
        return f"ceiling {c['source']}; {cp}; " + "; ".join(parts) + "; producer spare not measured"
    return (f"ceiling {c['tok_s']:,.0f} tok/s ({c['source']}); {cp}; " + "; ".join(parts) + "; "
            f"spare is read against {c['full_rate']:,.0f} ({c['full_rate_source']})")


def _avoidable(tp, v: Verdict) -> None:
    """P8 from atom.sessions: the window's turns paired by session instance (aiperf x_correlation_id) from the trace's
    request slices, else the run's profile_export.jsonl, else by conversation; draft window rebuild tokens and big
    prefix losses, each a share of the producer's computed tokens."""
    from hostview.sessions import avoidable

    r = avoidable(tp)
    why = ""
    if r and r["requests"] and r.get("cached_n") == 0:  # computed = ISL - cached needs the record's cached tokens
        why = ("not measured: the AIPerf records carry no usage_prompt_cache_read_tokens (the server's "
               "usage.prompt_tokens_details.cached_tokens): computed prompt tokens unknown")
    elif r and r.get("followups") and r.get("match_rate") == 0:  # nothing paired: nothing could read as avoidable
        why = (f"not measured: none of the {r['followups']:,} follow-up turns paired with its previous turn "
               f"(pairing by {r.get('pairing')})")
    if why or not r or not r["requests"] or not r["computed"]:
        rec = _cov_status(v, "records")
        v.why["avoidable"] = why or (rec if rec and rec != "present" else
                                     "not measured: no client request with prompt tokens in the window")
        v.notes.append(f"P8: {v.why['avoidable']}")
        return
    v.avoidable = {**r, "rebuild": r["rebuild_tok"] / r["computed"], "big": r["big_tok"] / r["computed"],
                   "tok_per_req": r["computed"] / r["requests"]}


def _producer_losses(v: Verdict, ceiling: float | None, tok_s_gpu: float | None) -> None:
    p = v.producer
    b = p["binding_stage"]
    fb = p["stages"][b]["F"]

    def gain(share: float) -> float | None:  # tok/s/GPU if the binding stage computed through this share (E)
        return tok_s_gpu * share / fb if tok_s_gpu and v.binding_role == "producer" else None

    owner = {"demand": "system (closed loop / ramp)", "floor": "serving (per-step pipeline overhead)"}
    fs = p.get("floor_split")
    s11 = next((float(c.value) for c in v.criteria if c.id == "S11" and c.value is not None), 0.0)
    for seg, d in sorted(p["segments"].items(), key=lambda kv: -kv[1]["loss"]):
        name = {"demand": "demand (queue < 50: ramp or closed loop)", "floor": "full-feed floor",
                GATE_UNM: "gate not measured (no gate seconds near the interval)"}.get(seg, seg)
        name = name if not seg.startswith("gate ") or seg == GATE_UNM else f"{seg} (non-pp_inflight gate dominant)"
        below = (fs["below"].get(seg) if fs else None) if seg.startswith("gate ") else None
        ho = s11 if seg == "gate kv_blocks" and below is not None else 0.0  # as in S5: S11's part is the hand-off row's
        # underfed time is C's, not the producer's: no producer gain on it; a gate gains only below the floor
        tok = None if seg in ("demand", GATE_UNM) else gain(d["loss"] if below is None else below - ho)
        note = "ramp / underfed: listed apart from steady-state losses" if seg == "demand" else (
            f"{below * 100:.2f} pts below the full-feed F" + (f", less S11's hand-off part {ho * 100:.2f} (its own row)" if ho else "")
            + " (the gain's basis)" if below is not None else "")
        if p.get("F_upper"):  # 1 - F with F an upper bound
            note = "; ".join(x for x in (note, f"a lower bound ({F_UPPER})") if x)
        v.losses.append(Loss(name, "producer", f"stage {b}", "wall", d["loss"], tok,
                             owner.get(seg, "not attributed" if seg == GATE_UNM else "serving (admission)"),
                             "atom_v_stage_iv x atom_v_feed_seg (seg_ledger)", "M", note))
    out = [s for s in p.get("device_not_compute") or [] if s != b]
    imb, own = f"PP imbalance ({len(p['stages_used'])}-GPU mean)", "serving (layer split)"
    if p.get("binding_not_compute"):
        imb, own = f"binding stage over the {len(p['stages_used'])}-GPU mean: not compute (V2)", "system (device time not compute)"
    elif out:
        imb = f"PP imbalance ({len(p['stages_used'])}-GPU mean, stage {', '.join(map(str, out))} left out: V2)"
    v.losses.append(Loss(imb, "producer", "all stages", "wall", p["imbalance"],
                         tok_s_gpu * (p["step_ratio"] - 1) if tok_s_gpu and v.binding_role == "producer" else None, own,
                         "atom_v_stage_iv", "M", f"x{p['step_ratio']:.3f} binding vs balanced step"
                         + (f"; not judged: {p['F_source']}" if p.get("F_upper") else "")))
    if p["partial_step_fixed"] is not None:
        v.losses.append(Loss("partial-step fixed cost (inside F)", "producer", f"stage {b}", "wall", p["partial_step_fixed"],
                             gain(p["partial_step_fixed"]), "serving (feed / packing)", p["partial_step_fixed_source"],
                             p["partial_step_fixed_confidence"]))
    lp = (v.capacity or {}).get("loop") or {}
    dm = lp.get("demand_pts_of_A")
    if dm and dm["range"][1] > 0:  # the closed loop's, not the producer's: overlaps the demand / shallow-queue rows
        v.losses.append(Loss("closed-loop demand (benchmark)", "demand", "points of A", "A pts", dm["central"] / 100, None,
                             "benchmark (closed loop)", "capacity ledger (closed loop)", "E",
                             f"points of A the closed loop at C {lp['conc']:.0f} cannot feed (range {dm['range'][0]:.1f}-"
                             f"{dm['range'][1]:.1f}); overlaps the demand segment and the gates' shallow-queue time: not a "
                             "producer loss"))
    if not ceiling:  # tok/s below a ceiling the run does not have: not measured (the page says M-CEIL)
        return
    agg: dict[str, float] = {}
    for r in p["feed_losses"]:
        key = {"ramp": "demand / ramp", "full": "full-feed floor"}.get(r["segment"], f"gate {r['dominant']}")
        agg[key] = agg.get(key, 0.0) + r["loss_pts"]
    for k, pts in sorted(agg.items(), key=lambda kv: -kv[1]):
        v.losses.append(Loss(k, "producer", "computed tok/s", "tok/s", pts / 100, pts / 100 * ceiling,
                             "", "atom_v_feed_seg (seg_readout), losses by feed segment", "M"))


# -- decode ---------------------------------------------------------------------------------
def _decode_why(v: Verdict, src: dict[str, str]) -> str:
    """Why the trace has no decode step intervals: the decode nodes' step-source statuses, else the scrape's."""
    keyed = [k for k in src if "/" in k]  # the servers of a node that runs several
    dec = sorted({n for n in v.nodes if n[:1] in "DS" and not any(_node_of(k) == n for k in keyed)} | set(keyed))
    why = "; ".join(f"{n}: {src[n]}" for n in dec if src.get(n, "").startswith("not measured"))
    why = why or _absent(v, "scrape")
    if why:
        return why
    return (f"not measured: no decode step interval of {', '.join(dec)} inside the window" if dec else
            "not measured: no decode or aggregated server's engine metrics in the trace")


def _tw(rows: list[dict], key: str) -> float | None:
    """Time-weighted mean of ``key`` over the intervals that carry it; None when none does (the series is absent)."""
    w = [(r[key], r["dt"]) for r in rows if r[key] is not None]
    t = sum(dt for _, dt in w)
    return sum(x * dt for x, dt in w) / t if t else None


def _gauge_why(v: Verdict, node: str, states: list[str]) -> str:
    """Why a decode's scheduler-state gauges are absent (ATOM main exports atom:scheduler_requests{state})."""
    cause = cov.CAUSE_KIT if v.schema == "kit" else cov.CAUSE_SCRAPE
    return (f"not measured: no atom:scheduler_requests{{state={'|'.join(states)}}} series of {_server(v, node)} in the "
            f"window ({cause})")


def _decode(tp, v: Verdict) -> None:
    rows = [r for r in _rows(tp, "SELECT * FROM atom_v_decode_iv") if r["steps_per_s"] and r["steps_per_s"] > 0]
    src = {r["node"]: r["source"] for r in _rows(
        tp, "SELECT substr(p.name, 1, instr(p.name, ' · ') - 1) AS node, EXTRACT_ARG(s.arg_set_id, 'debug.source') AS "
            "source FROM slice s JOIN process_track t ON s.track_id = t.id JOIN process p USING (upid) "
            "WHERE s.name = 'decode steps source'")}
    if not rows:
        v.why["decode"] = _decode_why(v, src)
        return
    for r in rows:
        r["steps"] = r["steps_per_s"] * r["dt"]
        r["fwd_ms"] = 1000 * r["fwd_share"] / r["fwds_per_s"] if r["fwd_share"] is not None and r["fwds_per_s"] else None
        r["N"] = r["rows_per_s"] / r["batches_per_s"] if r["rows_per_s"] is not None and r["batches_per_s"] else None
    pts = [(r["N"], r["fwd_ms"]) for r in rows if r["N"] and r["N"] >= 64 and r["fwd_ms"]]
    beta = None
    if len(pts) > 2:
        mx = sum(p[0] for p in pts) / len(pts)
        my = sum(p[1] for p in pts) / len(pts)
        sxx = sum((p[0] - mx) ** 2 for p in pts)
        beta = sum((p[0] - mx) * (p[1] - my) for p in pts) / sxx if sxx else None
    busy: dict[str, list[float]] = {}
    for r in _rows(tp, "SELECT * FROM atom_v_gpu_busy WHERE node GLOB 'D*' OR node GLOB 'S*'"):
        busy.setdefault(r["node"], []).append(r["busy_pct"])
    shared = {_node_of(k) for k in {r["node"] for r in rows} if "/" in k}
    for node in sorted({r["node"] for r in rows}):
        lf = v.launch.get(node) or {}
        facts = lf.get("facts") or launchfacts.resolve([], None)
        shape = launchfacts.decode_shape(lf.get("argv"), facts)
        seats, cg = shape["seats"], shape["ladder"]
        cfg = (decode_index.decode_config(v.run, node) if v.schema == "kit" else
               decode_index.config_from_argv(lf["argv"], facts) if lf.get("argv") else None)
        rr = [r for r in rows if r["node"] == node]
        steps = sum(r["steps"] for r in rr)
        dt = sum(r["dt"] for r in rr)
        wall = dt / steps * 1000
        fw = [r for r in rr if r["fwd_ms"] is not None]
        fs = sum(r["steps"] for r in fw)
        fwd = sum(r["fwd_ms"] * r["steps"] for r in fw) / fs if fs else None  # None: the device timer is off
        nr = [r for r in rr if r["N"] is not None]
        sn = sum(r["steps"] for r in nr)
        nw = sum(r["N"] * r["steps"] for r in nr) / sn if sn else None
        pad = sum((launchfacts.padded(r["N"], cg) - r["N"]) * r["steps"] for r in nr) / sn if sn else None
        run, wait, wkv = (_tw(rr, k) for k in ("running", "waiting", "waiting_kv"))  # None: the gauge is absent
        res = run + wait + wkv if None not in (run, wait, wkv) else None
        gone = [k for k, x in (("running", run), ("waiting", wait), ("waiting_kv", wkv)) if x is None]
        # the GPUs of a node that runs several servers are not split per server: its busy % is no server's
        b = [] if _node_of(node) in shared else busy.get(node, [])
        gap = wall - fwd if fwd is not None else None
        bp = beta if beta and pad is not None else None
        v.decode.append({
            "node": node, "busy_pct": sum(b) / len(b) if b else None, "busy_min_pct": min(b) if b else None,
            "steps_per_s": steps / dt, "steps_source": src.get(node) or "atom:forward_steps_total",
            "N": nw, "running": run, "seats": seats, "seats_used": run / seats if run is not None else None, "config": cfg,
            "running_why": _gauge_why(v, node, ["running"]) if run is None else "",
            "busy_why": (f"not measured: {_node_of(node)} runs several servers; its GPU busy % is not split per server"
                         if _node_of(node) in shared else ""),
            "seats_source": shape["seats_source"], "graph_sizes": list(cg), "graph_sizes_source": shape["ladder_source"],
            "parked": wkv, "resident": res, "parked_share": wkv / res if res else None,
            "parked_why": _gauge_why(v, node, gone) if gone else "",
            "wall_ms": wall, "fwd_ms": fwd, "gap_ms": gap, "gap_share": gap / wall if gap is not None else None,
            "us_per_seq_step": wall / nw * 1000 if nw else None,
            "pad_rows": pad, "pad_ms_E": bp * pad if bp else None, "pad_share_E": bp * pad / wall if bp else None,
            "beta_ms_per_row": beta, "fwd_share": fwd / wall if fwd is not None else None,
            "fwd_why": _dt_why(v, node) if fwd is None else "",
            "device_not_compute": bool(b) and fwd is not None and sum(b) / len(b) / 100 < BUSY_VS_F * fwd / wall,
        })


def _decode_hold(tp, v: Verdict) -> dict:
    """Per decode node: prefix-cache retention (log) and the prefix share it held (cached / prompt)."""
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.agentx")
        m = _rows(tp, "SELECT part, metric, sum(v) AS v FROM (SELECT part, metric, sum(value * dur) / sum(dur) AS v "
                      "FROM _atom_ax_iv WHERE metric IN ('d_retained', 'd_evicted', 'd_cached', 'd_prompt') "
                      "GROUP BY track_id) GROUP BY part, metric")
        ses = _rows(tp, "SELECT * FROM atom_agentx_session")
        col = _rows(tp, "SELECT * FROM atom_agentx_collapse")
        cst = _rows(tp, "SELECT state, why FROM atom_agentx_collapse_status")
        cmin = _rows(tp, "SELECT bin, d_hit, pd_queue_ms_max, pd0_write_ms FROM atom_agentx_collapse_minute")
        summ = _rows(tp, "SELECT * FROM atom_agentx_summary")
        pds = _rows(tp, "SELECT * FROM atom_agentx_pdsend_stage WHERE sends_per_s > 0")
        legs = _rows(tp, "SELECT substr(track, length('deferred free held leg=') + 1) AS leg, mean FROM atom_proc_counter_mean "
                         "WHERE role = 'scheduler (engine metrics)' AND track GLOB 'deferred free held leg=*'")
        tp.query("INCLUDE PERFETTO MODULE atom.router")
        rt = _rows(tp, "SELECT max(prefix_match_ratio) AS r FROM atom_router_routes WHERE pool = 'decode'")
    except Exception as e:  # noqa: BLE001 - a trace without the hand-off series: say so, judge the rest
        v.notes.append(f"hand-off series unavailable: {e}")
        return {}
    per: dict[str, dict] = {}
    for r in m:
        per.setdefault(r["part"], {})[r["metric"]] = r["v"]
    out = {"nodes": {}, "session": ses[0] if ses else {}, "collapse": col[0] if col else None,
           "collapse_state": cst[0] if cst else None, "summary": summ[0] if summ else {},
           "pdsend": pds, "legs": {r["leg"]: r["mean"] for r in legs if r["mean"] is not None}}
    # degraded minutes: the decode holds under half the prefix while pd-send queues > 3x its write; a minute
    # without both signals is not measured, and with no measured minute the share is None (not 0)
    meas = [r for r in cmin if r["d_hit"] is not None and r["pd_queue_ms_max"] is not None]
    deg = [r["bin"] for r in meas if r["d_hit"] < DEGRADED_HIT
           and r["pd_queue_ms_max"] > DEGRADED_QUEUE_X * (r["pd0_write_ms"] or float("inf"))]
    out["degraded"] = {"minutes": len(deg), "window_minutes": len(cmin), "measured_minutes": len(meas),
                       "share": len(deg) / len(cmin) if meas else None, "first": deg[0] if deg else None,
                       "missing": [s for s, k in (("decode prefix hit (no atom:prefix_cache_cached_tokens_total over "
                                                   "atom:prompt_tokens_total of a decode)", "d_hit"),
                                                  ("pd-send queue", "pd_queue_ms_max"))
                                   if not any(r[k] is not None for r in cmin)]}
    nodes = _rows(tp, NODES_SQL)
    clk = _rows(tp, "SELECT DISTINCT substr(p.name, 1, instr(p.name, ' · ') - 1) AS node FROM process_counter_track t "
                    "JOIN process p USING (upid) WHERE t.name GLOB '*sclk*'")
    off = sorted(r["off_s"] for r in _rows(tp, "SELECT off_s FROM atom_v_turn_gap"))
    out["off_p90_s"] = off[min(len(off) - 1, int(0.9 * len(off)))] if off else None
    out["off_turns"] = len(off)
    pr = _rows(tp, "SELECT count(*) AS n, sum(nullif(EXTRACT_ARG(arg_set_id, 'debug.x_correlation_id'), '') IS NOT NULL) "
                   "AS inst FROM slice WHERE name IN ('request', 'request (warm-up)')")[0]
    out["turn_pairing"] = ("conversation (no session instance on the request slices: replays of one conversation pair "
                           "with each other)" if not pr["inst"] else "session instance" if pr["inst"] == pr["n"] else
                           f"session instance on {pr['inst']:,} of {pr['n']:,} requests, conversation on the rest")
    out["nodes_all"] = sorted(r["node"] for r in nodes)
    out["router_decode_match"] = rt[0]["r"] if rt else None
    out["clock_nodes"] = {r["node"] for r in clk}
    for node, d in per.items():
        ret = d["d_retained"] / d["d_evicted"] if d.get("d_retained") is not None and d.get("d_evicted") else None
        hit = d["d_cached"] / d["d_prompt"] if d.get("d_cached") is not None and d.get("d_prompt") else None
        out["nodes"][node] = {"retention_s": ret, "held": hit}
    for dd in v.decode:
        dd.update(out["nodes"].get(dd["node"], {}))
    return out


def _quantiles(tp) -> dict[str, dict[str, float]]:
    """Window quantiles the importer wrote ('window quantiles' instants): process -> {key: seconds}."""
    rows = _rows(tp, "SELECT p.name AS process, substr(a.key, 7) AS key, coalesce(a.real_value, a.int_value) AS v "
                     "FROM slice s JOIN process_track t ON s.track_id = t.id JOIN process p USING (upid) "
                     "JOIN args a ON a.arg_set_id = s.arg_set_id WHERE s.name = 'window quantiles'")
    out: dict[str, dict[str, float]] = {}
    for r in rows:
        out.setdefault(r["process"], {})[r["key"]] = r["v"]
    return out


# -- TTFT -----------------------------------------------------------------------------------
def _ttft(tp, v: Verdict) -> None:
    """Mean TTFT by segment from window means (ratios of means): producer queue (request_queue_time, which counts
    a request parked on a Store load: its share by Little, parked / finished per s, E), producer running = prefill
    (Little: running / finished per s), decode queue
    (request_queue_time, from its arrival to its first schedule) of which the P->D transfer
    (pd_kv_transfer), one decode step; their sum against the client's mean TTFT."""
    m = {(r["role"], r["node"], r["track"]): r["mean"] for r in _rows(
        tp, "SELECT role, node, track, mean FROM atom_proc_counter_mean WHERE role IN "
            "('scheduler (engine metrics)', 'decode engine (engine metrics)')")}

    def get(role: str, track: str) -> list[float]:
        return [x for (r, _, t), x in m.items() if r == role and t == track and x is not None]

    sch = "scheduler (engine metrics)"
    dec = "decode engine (engine metrics)"
    pq_s, pq_n = sum(get(sch, "request queue seconds/s")), sum(get(sch, "requests queued/s"))
    run, fin = sum(get(sch, "requests_running")), sum(get(sch, "requests finished/s"))
    dq_s, dq_n = sum(get(dec, "request queue seconds/s")), sum(get(dec, "requests queued/s"))
    x_l, x_n = sum(get(dec, "P->D kv transfers in flight")), sum(get(dec, "P->D kv transfers/s"))
    cl = _rows(tp, "SELECT avg(EXTRACT_ARG(s.arg_set_id, 'debug.ttft_ms')) / 1000.0 AS ttft, count(*) AS n "
                   "FROM slice s, atom_window w WHERE s.name = 'request' AND s.ts >= w.ts AND s.ts + s.dur <= w.ts_end "
                   "AND EXTRACT_ARG(s.arg_set_id, 'debug.ttft_ms') > 0")
    if v.aggregated:
        v.why["ttft"] = "not applicable: aggregated server: the split is the P/D path's (producer queue, P->D transfer)"
        return
    miss = [k for k, ok in (("the producer's queue time (atom:request_queue_time_seconds of the prefill server)", pq_n),
                            ("the producer's finished requests (atom:requests_finished_total)", fin),
                            ("the decode queue time (atom:request_queue_time_seconds of a decode server)", dq_n),
                            ("client TTFT (request slices: " + (_cov_status(v, "records") or "none in the window") + ")",
                             cl and cl[0]["ttft"])) if not ok]
    if miss:
        v.why["ttft"] = "not measured: " + "; ".join(miss) + " not in the trace"
        v.notes.append(f"TTFT split: {v.why['ttft']}")
        return
    step = sum(d["wall_ms"] for d in v.decode) / len(v.decode) / 1000 if v.decode else None  # None: no decode steps
    # no P->D transfer series: the transfer stays inside the decode queue segment, unsplit (never a 0 s transfer)
    seg = {PQ: pq_s / pq_n, PR: run / fin,
           "decode queue excl. P->D transfer": dq_s / dq_n - (x_l / x_n if x_n else 0.0),
           "P->D transfer": x_l / x_n if x_n else None, "first decode step": step}
    tot = sum(x for x in seg.values() if x is not None)
    client = cl[0]["ttft"]
    parked = sum(get(sch, "requests_parked_kv_load"))
    un = {k: f"not measured (no decode steps: {v.why.get('decode')})" for k, x in seg.items() if x is None}
    if not x_n:
        un["P->D transfer"] = ("not measured (no atom:pd_kv_transfer_seconds of a decode server): inside the decode "
                               "queue segment")
    v.ttft = {"client_mean_s": client, "requests": cl[0]["n"], "segments": seg, "sum_s": tot, "closure": tot / client - 1,
              "store_load_wait_s_E": parked / fin if parked else None, "unmeasured": un}


# -- tracepoints ----------------------------------------------------------------------------
def _tp_read(tp, v: Verdict, source: str) -> None:
    """The engine's tracepoint summaries (atom.tp_summary) into v.tp, once; a trace without tp notes
    is not touched (the module is not even included)."""
    if v.tp:
        return
    try:
        if not _rows(tp, "SELECT 1 AS x FROM slice WHERE category = 'tp' AND dur = 0 LIMIT 1"):
            return
    except Exception:  # noqa: BLE001 - no category column: no notes either
        return
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.tp_summary")
        cover = _rows(tp, "SELECT * FROM atom_tp_chain_cover")
        split = _rows(tp, "SELECT * FROM atom_tp_chain_split ORDER BY seg_ord")
        client = _rows(tp, "SELECT * FROM atom_tp_client_ttft")
        route = _rows(tp, "SELECT * FROM atom_tp_route_node ORDER BY node")
        send = _rows(tp, "SELECT * FROM atom_tp_pd_send_stage ORDER BY node, stage")
        win = _rows(tp, "SELECT dur / 1e9 AS s FROM atom_window")
    except Exception as e:  # noqa: BLE001 - notes present but their views fail: say so, judge the rest
        v.notes.append(f"tracepoint notes unreadable ({source}): {e}")
        return
    t = {"source": source, "window_s": win[0]["s"] if win else None, "chains": cover[0] if cover else None,
         "split": {r["segment"]: {k: r[k] for k in ("chains", "p50_ms", "p90_ms", "mean_ms", "share_of_e2e")} for r in split},
         "client_ttft": client[0] if client and client[0]["mean_s"] else None,
         "route": {r["node"]: {k: x for k, x in r.items() if k != "node"} for r in route}, "pd_send": send}
    e2e, c = t["split"].get("e2e"), t["client_ttft"]
    if e2e and c:
        t["closure_mean"] = e2e["mean_ms"] / 1e3 / c["mean_s"] - 1
        t["closure_p50"] = e2e["p50_ms"] / 1e3 / c["p50_s"] - 1 if c["p50_s"] else None
    v.tp = t


def _ms(x) -> str:
    return "n/a" if x is None else (f"{x:,.0f}" if abs(x) >= 100 else f"{x:.1f}")


def _tp_src(t: dict) -> str:
    """Where the tracepoint figures come from: the trace and its window."""
    return f"{t['source']}, {t['window_s']:.0f} s window" if t.get("window_s") else t["source"]


def _stage_label(s) -> str:
    """A pd-send process's PP stage, '?' when its process has no stage label (as on the card)."""
    return "?" if s is None else str(s)


def _tp_cover(ch: dict, missing: bool = False) -> str:
    """The window's chains: whole ones (P arrive and D first token inside) and their complete share, complete ones
    re-admitted on D (out of the split), chains lacking an end note; with missing, what each group lacks."""
    out = f"{ch.get('complete') or 0} of {ch.get('chains') or 0} whole chains complete"
    if ch.get("readmitted"):
        out += f" ({ch['readmitted']} re-admitted on D, out of the split)"
    if missing and ch.get("missing"):
        out += f"; whole, not complete, missing: {ch['missing']}"
    if ch.get("unplaced"):
        out += (f"; {ch['unplaced']} unplaced (no P arrive or D first token: cut at the notes' edge, lost, or no "
                "pd.handoff)" + (f", missing: {ch['unplaced_missing']}" if missing and ch.get("unplaced_missing") else ""))
    return out


def _tp_split_text(t: dict) -> str:
    """S6's per-request split: each segment's p50 / p90 over the complete chains, then the chain end to end
    against the client TTFT of the requests sent and answered in the same window."""
    sp, ch = t["split"], t.get("chains") or {}
    e = sp.get("e2e")
    if not e:
        return ""
    segs = ", ".join(f"{k} {_ms(d['p50_ms'])} / {_ms(d['p90_ms'])}" for k, d in sp.items() if k not in ("e2e", "decode queue"))
    out = (f"per request (tracepoints, {_tp_src(t)}; {_tp_cover(ch)}), p50 / p90 ms: "
           f"{segs}; P arrive -> D first token {_ms(e['p50_ms'])} / {_ms(e['p90_ms'])} (mean {_ms(e['mean_ms'])})")
    c = t.get("client_ttft")
    if not c:
        return out + "; no client request was sent and answered in the window"
    p50 = "n/a" if t.get("closure_p50") is None else f"{t['closure_p50']:+.1%}"
    return (out + f" vs client TTFT {_ms(1e3 * c['p50_s'])} / {_ms(1e3 * c['p90_s'])} (mean {_ms(1e3 * c['mean_s'])}, "
            f"{c['requests']:,} requests sent and answered in the window): closure mean {t['closure_mean']:+.1%}, p50 {p50} "
            "(API ingress, router and D's response path are outside the chain)")


TP_MIN_PAIRED = 20  # paired sends a stage needs in the tracepoints before S4 or the hold reads it (finding 53's floor)


def _tp_hold(v: Verdict) -> None:
    """The hold's pd-send part per send from the tracepoints when the engine's phases did not give it: the slowest
    stage's queue + ready wait + write means (ok sends; stages with >= TP_MIN_PAIRED paired sends), and the rest of
    the hold unless spans split it."""
    rows = v.hold.get("rows") if v.hold else None
    i = next((k for k, r in enumerate(rows or []) if r["part"].startswith("pd-send queue + write: not measured")), None)
    st = [r for r in (v.tp or {}).get("pd_send") or [] if (r.get("paired") or 0) >= TP_MIN_PAIRED
          and r.get("queue_mean_ms") is not None and r.get("write_mean_ms") is not None]
    if i is None or not st:
        return
    per = {_stage_label(r["stage"]): r["queue_mean_ms"] + (r.get("ready_wait_mean_ms") or 0.0) + r["write_mean_ms"]
           for r in st}
    k = max(per, key=per.get)
    ps = per[k] / 1e3
    rows[i] = {"part": f"pd-send queue + write, slowest stage {k} (per send; ROCm/ATOM#4348 tracepoints: queue + ready "
                       "wait + write means of the ok sends)", "s": ps, "confidence": "M"}
    if "path" not in v.hold:  # spans did not split the rest
        rows.insert(i + 1, {"part": "rest: the decode's write request, the release round trip (not split by the "
                                    "tracepoints)", "s": max(0.0, v.hold["total_s"] - ps), "confidence": "D"})


def _tp_criteria(v: Verdict) -> None:
    """S6, D7 and S4 notes gain the per-request numbers of the engine's tracepoints (v.tp); the hold's pd-send part
    comes from them when the engine's phases did not give it (S4's queue vs write: _pd_queue_write)."""
    t = v.tp
    if not t:
        return
    _tp_hold(v)
    src = _tp_src(t)
    nodes = {r["node"] for r in t["pd_send"]}
    send = "; ".join(
        f"{r['node'] + ' ' if len(nodes) > 1 else ''}stage {_stage_label(r['stage'])} queue {_ms(r['queue_p50_ms'])} / "
        f"{_ms(r['queue_p90_ms'])}, write {_ms(r['write_p50_ms'])} / {_ms(r['write_p90_ms'])} "
        f"({r['paired']} of {r['sends']} sends paired, {r['failed']} failed)"
        for r in t["pd_send"])
    for c in v.criteria:
        x = ""
        if c.id == "S6":
            x = _tp_split_text(t)
        elif c.id == "D7" and c.scope in t["route"]:
            r = t["route"][c.scope]
            x = (f"per request (tracepoints, {src}): {r['requests']} landed, hit < 0.5 on {r['low_hit']} "
                 f"({r['low_hit_share']:.0%}), warm on P (hit >= 0.5) but >= 0.25 less here on {r['missed']} ({r['missed_share']:.0%})")
        elif c.id == "S4" and send:
            x = f"exact per send (tracepoints, {src}; atom_pd_send_exact; write of the ok sends), p50 / p90 ms: {send}"
        if x:
            c.note = f"{c.note}; {x}" if c.note else x


# -- validity -------------------------------------------------------------------------------
MEM_RATES = (("compact_stall/s", "compaction stalls"), ("compact_fail/s", "compaction failures"), ("allocstall/s", "allocstall"),
             ("pgmigrate_success/s", "pgmigrate ok"), ("pgmigrate_fail/s", "pgmigrate failed"), ("pgmajfault/s", "major faults"),
             ("thp_fault_fallback/s", "THP fallback"), ("pswpin/s", "swap in"), ("pswpout/s", "swap out"))


def _health(tp, v: Verdict) -> None:
    """GPU process evictions (KFD) and node memory in the window (atom.health); empty without them."""
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.health")
        rec = _rows(tp, "SELECT * FROM atom_health_recorded")
        ev = _rows(tp, "SELECT * FROM atom_health_eviction")
        mem = _rows(tp, "SELECT * FROM atom_health_node")
    except Exception as e:  # noqa: BLE001 - an older trace or importer: V1 not recorded, judge the rest
        v.notes.append(f"health series unavailable: {e}")
        return
    per_node: dict[str, int] = {}
    for r in ev:
        per_node[r["node"]] = per_node.get(r["node"], 0) + 1
        r["onset_before_window"] = None if r["onset_before_window"] is None else bool(r["onset_before_window"])
    cov = {r["node"]: r["kfd_sampled_s"] / r["window_s"] if r["window_s"] else 0.0 for r in rec if r["kfd"]}
    v.health = {"kfd_nodes": [n for n, c in cov.items() if c >= KFD_SAMPLED_OK],
                "kfd_partial": {n: round(c, 3) for n, c in cov.items() if c < KFD_SAMPLED_OK},
                "kfd_missing": [r["node"] for r in rec if not r["kfd"]],
                "memory_missing": [r["node"] for r in rec if not r["memory"]], "gpu_processes": per_node,
                "evicted": [r for r in ev if r["evicted_s"] > 0], "memory": {}}
    for r in mem:
        v.health["memory"].setdefault(r["node"], {})[r["series"]] = {k: r[k] for k in ("mean", "min", "max", "peak_minute")}


def _onset(r: dict) -> str:
    if r.get("onset_utc"):
        return f"since {r['onset_utc']} UTC" + (", before the window" if r["onset_before_window"] else "")
    return f"from {r['first_minute_utc']} UTC" if r.get("first_minute_utc") else "onset unknown"


def _evicted_v1(v: Verdict, node: str | None = None, stage: int | None = None) -> bool:
    """Whether V1 found a process of this decode node, or a runner of this producer stage, evicted > 1%."""
    node = _node_of(node) if node else node  # a server key's node: its processes' evictions are the node's
    return any(r["share"] > EVICTED_OK and (r["node"] == node or (stage is not None and r["node"].startswith("P")
                                                                  and r["process"].endswith(f"(stage {stage})")))
               for r in v.health.get("evicted", []))


def _v2_flagged(v: Verdict) -> list[tuple[str, str, str]]:
    """V2's flagged producer stages and decode nodes: (what, why its device time is not compute, consequence)."""
    out, b = [], v.producer.get("binding_stage")
    for s in v.producer.get("stages", []):
        if s["device_not_compute"]:
            out.append((f"producer stage {s['stage']} GPU busy {s['busy_pct']:.1f}% vs F {s['F']:.3f}",
                        "its queues were evicted: V1" if _evicted_v1(v, stage=s["stage"]) else
                        "GPU idle inside the forward: evicted, or waiting on another process",
                        "the binding stage: P1 / P2 / P4 / S5 and the role not judged" if s["stage"] == b else
                        "left out of the mean F and the balanced step"))
    for d in v.decode:
        if d["device_not_compute"]:  # never without a forward share (the device timer)
            out.append((f"{d['node']} GPU busy {d['busy_pct']:.1f}% vs forward share {d['fwd_share']:.3f}",
                        "its queues were evicted: V1" if _evicted_v1(v, node=d["node"]) else
                        "GPU idle inside the forward: evicted, or waiting on another process", "D4 and the role not judged"))
    return out


def _validity(v: Verdict) -> None:
    """V1 (no GPU process evicted > 1% of the window, else the point is invalid; recorded when every node's kfd
    sampler read the window) and V2 (GPU busy >= BUSY_VS_F x the device compute share on every producer stage and
    decode node), first in the criteria."""
    h, src = v.health, "atom_health_eviction (telemetry/kfd-<host>.csv)"
    target = f"every GPU process evicted <= {EVICTED_OK} of the window (KFD)"
    nodes_off = _absent(v, "node telemetry")
    if not h.get("kfd_nodes") and not h.get("kfd_partial"):
        v1 = Criterion("V1", "system", "GPU processes", None, target, None, src, "n/a",
                       (nodes_off or "not recorded: no kfd telemetry in the trace (no telemetry/kfd-<host>.csv)")
                       + "; does not block")
    else:
        ev, gp = h["evicted"], h["gpu_processes"]
        bad = [r for r in ev if r["share"] > EVICTED_OK]
        gaps = [f"{n} (kfd sampled {c:.0%} of the window)" for n, c in sorted(h["kfd_partial"].items())]
        gaps += [f"{n} (no kfd csv)" for n in h["kfd_missing"]]
        w = ev[0] if ev else None
        nodes = sorted({r["node"] for r in bad})
        over = ", ".join(f"{n} {sum(r['node'] == n for r in bad)} of {gp.get(n, 0)}" for n in nodes)
        parts = [f"worst {w['process']} (pid {w['pid']}) {w['share']:.1%}, {w['evicted_s']:,.0f} s, {_onset(w)}"] if w else []
        parts += [f"GPU processes above 1%: {over}"] if bad else [f"{sum(gp.values())} GPU processes on {len(gp)} nodes"]
        ok = False if bad else (None if gaps else True)
        parts += [("not judged: " if ok is None else "") + f"not recorded on {', '.join(gaps)} (needs "
                  f"{KFD_SAMPLED_OK:.0%} sampled" + (f"; {nodes_off}" if nodes_off else "") + "); does not block"] if gaps else []
        parts += ["an eviction is credited when it ends: one still open at the window end reads 0"]
        v1 = Criterion("V1", "system", w["node"] if w else "GPU processes",
                       round(w["share"], 4) if w else (0.0 if ok else None), target, ok, src, "n/a" if ok is None else "M", "; ".join(parts))
        if bad:
            smp = f", {w['sampled_s']:,.0f} s of it sampled" if w["sampled_s"] < 0.99 * w["window_s"] else ""
            v.invalid = (f"{w['process']} (pid {w['pid']}) had its GPU queues evicted by the KFD driver {w['share']:.1%} of the window "
                         f"({w['evicted_s']:,.0f} of {w['window_s']:,.0f} s{smp}), {_onset(w)}; GPU processes above 1%: {over}; "
                         "not a performance result")
    p, rows = v.producer, []
    for s in p.get("stages", []):
        if s["busy_pct"] is not None and s["F"] > 0 and not s.get("F_upper"):
            rows.append((s["busy_pct"] / 100 / s["F"], f"producer stage {s['stage']} busy {s['busy_pct']:.1f}% vs F {s['F']:.3f}"))
    for d in v.decode:
        if d["busy_pct"] is not None and d["fwd_share"]:
            rows.append((d["busy_pct"] / 100 / d["fwd_share"], f"{d['node']} busy {d['busy_pct']:.1f}% vs forward share {d['fwd_share']:.3f}"))
    t2 = f"GPU busy / device compute share >= {BUSY_VS_F} (stage F, decode forward share)"
    # what V2 could not read: a producer without F, decodes without a forward share or without GPU busy %
    unread = ([f"producer stage F {v.why['producer']}"] if v.why.get("producer") and v.prefill_node else [])
    unread += [f"producer stage F not read ({p['F_source']})"] if p.get("F_upper") else []
    unread += [f"{d['node']} forward share {d['fwd_why']}" for d in v.decode if d["fwd_share"] is None]
    unread += [d.get("busy_why") or f"{d['node']} GPU busy % not measured ({_absent(v, 'gpus') or _absent(v, 'node telemetry') or 'no gpu busy track'})"
               for d in v.decode if d["busy_pct"] is None]
    if rows:
        flagged = _v2_flagged(v)
        lo = min(rows, key=lambda r: r[0])
        note = ("device time is not compute: " + "; ".join(f"{a} ({why}; {then})" for a, why, then in flagged) if flagged else
                f"lowest: {lo[1]}; waits that spin on the GPU (a collective, a mailbox poll) read as busy: D2, kernel level")
        ok = False if flagged else (None if unread else True)
        if unread:
            note += "; " + ("not judged: " if ok is None else "") + "; ".join(unread)
        v2 = Criterion("V2", "system", "device time", round(lo[0], 3), t2, ok,
                       f"busy % ({p.get('busy_source', 'decode node GPUs')}) vs atom_v_stage_iv F, atom_v_decode_iv forward", "M", note)
    else:
        v2 = Criterion("V2", "system", "device time", None, t2, None, "GPU busy % vs device compute share", "n/a",
                       "; ".join(unread) or "not measured: no GPU busy % and device compute share of one GPU in the trace")
    v.criteria[:0] = [v1, v2] + _store_validity(v)


def _store(tp, v: Verdict, pj: dict) -> None:
    """The Store's capacity (the importer's atom.store_capacity instant), its stranded objects (the importer's
    atom.store_lookups instant, else a kit point.json: the peak minute's rank objects past an uneven hit) against
    the objects it writes in a minute (a kit point.json's pools' puts), and whether the deployment has one: True
    with a capacity, lookups or Store masters, False when the coverage says no Store, else None (unknown)."""
    caps = _instants(tp, "atom.store_capacity")
    cap = {**caps[0], "read_from": "trace (atom.store_capacity)"} if caps else {}
    lk = _instants(tp, "atom.store_lookups")
    sl = lk[0] if lk else (pj.get("producer") or {}).get("store_lookups") or {}
    puts = sum((x.get("puts_s") or 0.0) for x in (pj.get("store") or {}).values() if isinstance(x, dict))
    masters = bool(_rows(tp, "SELECT 1 AS x FROM process WHERE name GLOB '* · Store master*' LIMIT 1"))
    no_store = any(st == NO_STORE for (f, _), st in v.coverage.items() if f in ("offload profile", "store lookups"))
    v.store = {"capacity": cap, "stranded_objects": sl.get("stranded_objects"), "lookups": sl.get("lookups"),
               "uneven": sl.get("uneven"), "puts_per_min": puts * 60 if puts else None,
               "lookups_source": "trace (atom.store_lookups)" if lk else "point.json producer.store_lookups" if sl else "",
               "deployed": True if cap or sl or masters else (False if no_store else None)}


def _store_validity(v: Verdict) -> list[Criterion]:
    """V3: usable Store / planned >= STORE_USABLE_OK; V4: stranded objects in the peak minute <= STRANDED_OK x the objects
    the Store writes in a minute. Flags (confounds of per-request compute and Store hits), not levers: the role stands."""
    out, cap, st = [], v.store.get("capacity") or {}, v.store
    t3 = f"usable Store (planned x the smallest pool's fill ratio) >= {STORE_USABLE_OK:g} x planned"
    src = f"{cap.get('source', 'atom.store_capacity')} ({cap.get('read_from', 'not in the trace')})"
    if st.get("deployed") is False:
        out.append(Criterion("V3", "system", "Store", None, t3, None, src, "n/a", NO_STORE))
    elif cap.get("usable_gib") and cap.get("planned_gib"):
        r = cap["usable_gib"] / cap["planned_gib"]
        lim = (f"; pool {cap['limiting_pool']} {cap['limiting_pool_gib']:,.0f} of {cap['limiting_pool_planned_gib']:,.0f} GiB"
               if cap.get("limiting_pool_gib") else "")
        note = (f"usable {cap['usable_gib']:,.0f} of {cap['planned_gib']:,.0f} GiB planned"
                + (f" (came up with {cap['have_gib']:,.0f})" if cap.get("have_gib") else "") + lim
                + "; a hit is the shortest per-rank prefix, so the smallest pool sets it")
        if r < STORE_USABLE_OK:
            note += _store_cause(v)
        out.append(Criterion("V3", "system", "Store", round(r, 3), t3, r >= STORE_USABLE_OK, src, "M", note))
    elif cap.get("planned_gib"):
        out.append(Criterion("V3", "system", "Store", None, t3, None, src, "n/a",
                             f"planned {cap['planned_gib']:,.0f} GiB; usable not recorded: "
                             + STORE_PUB.format(what="the Store's usable capacity")))
    elif st.get("deployed"):
        out.append(Criterion("V3", "system", "Store", None, t3, None, src, "n/a",
                             "not measured: Store plan (no launcher log given)"))
    else:
        out.append(Criterion("V3", "system", "Store", None, t3, None, src, "n/a",
                             "not measured: Store plan (no atom.store_capacity in the trace; whether the deployment "
                             "runs a Store is not recorded)"))
    so, pm = st.get("stranded_objects"), st.get("puts_per_min")
    t4 = f"stranded objects (peak minute) <= {STRANDED_OK:g} x the objects the Store writes in a minute"
    s4 = st.get("lookups_source") or "[OFFLOAD-LOOKUP-STATS] (producer log)"
    if st.get("deployed") is False:
        out.append(Criterion("V4", "system", "Store", None, t4, None, s4, "n/a", NO_STORE))
    elif so is not None and pm:
        out.append(Criterion("V4", "system", "Store", round(so / pm, 3), t4, so / pm <= STRANDED_OK,
                             f"{s4}, store.*.puts_s", "M",
                             f"{so:,} objects present on some ranks past an uneven hit (unusable); {pm:,.0f} objects written "
                             f"per minute; {st.get('uneven') or 0:,} uneven of {st.get('lookups') or 0:,} lookups"))
    elif so is not None:
        out.append(Criterion("V4", "system", "Store", None, t4, None, s4, "n/a",
                             f"{so:,} stranded objects (peak minute); not judged: the Store's puts not measured: "
                             + STORE_PUB.format(what="Store puts per minute")))
    else:
        why = _absent(v, "store lookups") or ("not measured: no [OFFLOAD-LOOKUP-STATS] stranded objects in the trace"
                                              + ("" if st.get("deployed") else " (whether the deployment runs a Store "
                                                                               "is not recorded)"))
        out.append(Criterion("V4", "system", "Store", None, t4, None, s4, "n/a", why))
    return out


def _store_cause(v: Verdict) -> str:
    """V3's note: why the Store came up short (capacity.store_shrink: the start logs per NUMA node)."""
    st = (v.capacity or {}).get("store") or v.store.get("shrink") or {}
    if not st:
        return "; cause not measured: not read"
    if not st.get("measured"):
        return f"; cause not measured: {st.get('needs')}"
    return (f"; cause: {st.get('cause')} ({st.get('source')})"
            + "".join(f"; {c['file']} NUMA {c['numa']}: " + (f"owners x{c['factor']:.3f}, " if c["factor"] is not None else "")
                      + c["why"] for c in st.get("shrunk_numa") or []))


def _device_time_text(v: Verdict) -> str:
    """The first line's V2 clause: which stages / decode nodes read device time the GPU did not compute, and why."""
    flagged = _v2_flagged(v)
    return "device time is not compute: " + "; ".join(f"{a} ({why})" for a, why, _ in flagged) if flagged else ""


def _device_time(v: Verdict) -> None:
    """V2 on the limiting GPUs: the binding stage's P1 / P2 / P4 / S5 (they read its F) and a flagged decode node's
    D4 are not judged, nor the role (``v.unjudged``); a flagged non-binding stage only leaves the mean F (P2's note)."""
    p = v.producer
    st = [s for s in p.get("stages", []) if s["device_not_compute"]]
    dd = [d for d in v.decode if d["device_not_compute"]]
    b = p.get("binding_stage")
    txt: dict[tuple[str, str | None], str] = {}
    if p.get("binding_not_compute"):
        sb = p["stages"][b]
        for i in ("P1", "P2", "P4", "S5"):
            txt[(i, None)] = f"not judged: stage {b}'s device time is not compute (F {sb['F']:.3f}, GPU busy {sb['busy_pct']:.1f}%; V2)"
    elif st:
        txt[("P2", None)] = ("stage " + ", ".join(f"{s['stage']} (F {s['F']:.3f}, GPU busy {s['busy_pct']:.1f}%)" for s in st)
                             + " left out of the mean F: device time is not compute (V2)")
    for d in dd:
        txt[("D4", d["node"])] = f"not judged: forward share {d['fwd_share']:.3f} vs GPU busy {d['busy_pct']:.1f}% (V2)"
    for c in v.criteria:
        t = txt.get((c.id, None)) if c.role != "decode" else txt.get((c.id, c.scope))
        if t:
            c.passed = None if t.startswith("not judged") else c.passed
            c.note = f"{c.note}; {t}" if c.note else t
    if p.get("binding_not_compute") or dd:
        v2 = "; ".join(f"{a} ({why})" for a, why, then in _v2_flagged(v) if "role not judged" in then)
        _unjudge(v, v2)


def _health_notes(v: Verdict) -> None:
    """Notes: the eviction onset per node and each node's memory pressure in the window."""
    h = v.health
    if not h.get("kfd_nodes") and not h.get("memory"):
        v.notes.append("GPU process evictions (KFD) and node memory: not recorded in this trace")
        return
    for n in sorted({r["node"] for r in h["evicted"] if r["share"] > EVICTED_OK}):
        rs = [r for r in h["evicted"] if r["node"] == n and r["share"] > EVICTED_OK]
        first = min(rs, key=lambda r: r["onset_epoch"] or float("inf"))
        v.notes.append(f"KFD evictions on {n}: {len(rs)} of {h['gpu_processes'].get(n, 0)} GPU processes above 1% of the window, "
                       f"{_onset(first)}; worst {rs[0]['process']} {rs[0]['share']:.1%}")
    for n, m in sorted(h["memory"].items()):
        rates = [f"{label} {m[k]['mean']:.2f}/s (max {m[k]['max']:.0f})" for k, label in MEM_RATES if k in m]
        free = [f"{k.split(' ')[0]} {x['mean']:,.0f} GiB (min {x['min']:,.0f})" for k, x in sorted(m.items()) if k.endswith("free 2 MiB GiB")]
        swap = "" if "pswpin/s" in m else "; swap not recorded"
        v.notes.append(f"{n} memory in the window: " + ", ".join(rates) + ("; free 2 MiB " + ", ".join(free) if free else "") + swap)
    if h["memory_missing"]:
        v.notes.append("node memory not recorded on " + ", ".join(h["memory_missing"]))


# -- verdict --------------------------------------------------------------------------------
def _point(tp, v: Verdict) -> dict:
    """The point's facts in a kit point.json's shape (conc, infx: tok_s_gpu / completed / errors, events): a skill
    trace's 'profiling window' args (its sysprof-point.json), a kit import's points/<P>/point.json (kit only)."""
    w = _rows(tp, "SELECT EXTRACT_ARG(arg_set_id, 'debug.run') AS run, EXTRACT_ARG(arg_set_id, 'debug.point') AS point "
                  "FROM slice WHERE name = 'atom.contract' AND EXTRACT_ARG(arg_set_id, 'debug.run') IS NOT NULL LIMIT 1")
    if w:
        v.run, v.point = w[0]["run"] or "", w[0]["point"] or ""
    if v.schema != "kit":
        a = (_instants(tp, "profiling window") or [{}])[0]
        ev = {k[7:]: x for k, x in a.items() if k.startswith("events_") and k not in ("events_status", "events_outside_window")}
        return {"conc": a.get("conc"), "source": "trace (profiling window args)",
                "infx": {k: a[k] for k in ("tok_s_gpu", "completed", "errors", "cancelled") if a.get(k) is not None},
                "events": ev or None, "events_status": a.get("events_status") or "",
                "records_status": a.get("records_status") or ""}
    f = Path(v.run) / "points" / v.point / "point.json" if v.run and v.point else None
    if f and f.is_file():
        try:
            return json.loads(f.read_text())
        except (OSError, ValueError) as e:
            v.notes.append(f"point.json unreadable: {e}")
    return {}


def _fill(v: Verdict, pj: dict, ceiling: float) -> None:
    """The fill rule's inputs: the producer's spare (vs its full rate) and queue share of the client TTFT, the decode seats and D6
    against the run's other decodes (D6 against the reference alone never lets the decode bind), and how far each side
    is from full (producer: full rate / computed; decode: the nearest-full node's tok/s at _n_full over now)."""
    p, t = v.producer, v.ttft
    seats = [d["seats_used"] for d in v.decode if d["seats_used"] is not None]
    rate = v.ceiling["full_rate"]
    spare = 1 - p["computed_tok_s"] / rate if rate else None  # None: no ceiling (M-CEIL)
    qx = t["segments"][PQ] / t["client_mean_s"] if t else None
    slow = sorted(n for n, ix in v.decode_peers.items() if ix.get("slow"))
    ref_only = sorted(n for n, ix in v.decode_index.items() if ix.get("slow") and n not in slow)
    # the backlog (the earlier rule) stays a signal: raising C on a producer that holds the queue only grows it
    full = [s for s, ok in ((f"spare <= {SPARE_FULL:g}", spare is not None and spare <= SPARE_FULL),
                            (f"queue > {QUEUE_FULL_X:g} x TTFT", qx is not None and qx > QUEUE_FULL_X),
                            ("queue >= 50 most of the window", p["demand_time"] < 0.5)) if ok]
    hd = {}
    for d in v.decode:
        if d["beta_ms_per_row"] and d["N"]:
            n = max(_n_full(d), d["N"])
            hd[d["node"]] = (n / (d["wall_ms"] + d["beta_ms_per_row"] * (n - d["N"]))) / (d["N"] / d["wall_ms"])
    h = {"producer": rate / p["computed_tok_s"] if rate and p["computed_tok_s"] else None,
         "decode": min(hd.values()) if hd else None}
    can = bool(seats) and (max(seats) >= SEATS_FULL or bool(slow))
    # provisional: both look full -> the side nearer full; no both-full point without a hand-off yet
    both = None
    if full and can:
        both = "decode" if h["decode"] is not None and h["producer"] is not None and h["decode"] < h["producer"] else "producer"
    ff = v.ceiling.get("full_feed") or {}
    scaled = ff.get("scaled_tok_s") and ff["scaled_tok_s"] * ff["F"]  # the full rate at the window's composition (E)
    v.fill = {"concurrency": pj.get("conc"), "full_rate": rate, "producer_spare": spare,
              "producer_spare_ceiling": 1 - p["computed_tok_s"] / ceiling if ceiling else None,
              "full_rate_scaled_E": scaled or None,
              "producer_spare_scaled_E": 1 - p["computed_tok_s"] / scaled if scaled else None,
              "producer_queue_x_ttft": qx, "producer_full": full,
              "decode_seats": [min(seats), max(seats)] if seats else None, "d6_fail": slow, "d6_ref_only": ref_only,
              "d6_measured": any("index" in x for x in v.decode_peers.values()) or bool(v.decode_index),
              "d6_peers_judged": any("index" in x for x in v.decode_peers.values()),
              "decode_can_bind": can, "headroom": h, "both_full": both,
              "fills_first": min((k for k in h if h[k]), key=lambda k: h[k], default=None)}


def _both_text(v: Verdict, handoff: bool = False) -> str:
    """When both sides look full: which one is judged and why (provisional)."""
    k, h = v.fill.get("both_full"), v.fill["headroom"]
    if not k:
        return ""
    o = "producer" if k == "decode" else "decode"
    then = "would be judged without the hand-off rule" if handoff else "is judged"
    tag = "provisional: no point without a hand-off has had both sides full yet"
    if h.get(o) is None or h.get(k) is None:
        return f"both sides look full and a side's headroom is not measured: the {k} {then} ({tag})"
    return f"both sides look full: the {k} is nearer full (x{h[k]:.3f} vs the {o}'s x{h[o]:.3f}) and {then} ({tag})"


def _fill_text(v: Verdict, ceiling: float | None) -> tuple[str, str]:
    """The producer's and the decode's fill, as the role's why says them."""
    f, p, t = v.fill, v.producer, v.ttft
    if f["producer_spare"] is None:
        pt = f"producer computed {p['computed_tok_s']:,.0f} tok/s, spare {v.ceiling['source']}"
    else:
        pt = (f"producer computed {p['computed_tok_s']:,.0f} of {f['full_rate']:,.0f} tok/s ({v.ceiling['full_rate_source']}; "
              f"spare {f['producer_spare']:.3f}; {f['producer_spare_ceiling']:.3f} against the F = 1 ceiling {ceiling:,.0f}, "
              f"{v.ceiling['source']}"
              + (f"; {f['producer_spare_scaled_E']:.3f} against the full rate at the window's composition "
                 f"{f['full_rate_scaled_E']:,.0f}, E" if f.get("producer_spare_scaled_E") is not None else "") + ")")
    pt += ((f", queue {t['segments'][PQ]:.2f} s = {f['producer_queue_x_ttft']:.2f} x TTFT {t['client_mean_s']:.2f} s"
            if t else ", no TTFT split: queue vs TTFT not measured") + f", queue >= 50 for {1 - p['demand_time']:.0%} of the window")
    seats = (f"{f['decode_seats'][0]:.2f}-{f['decode_seats'][1]:.2f} of {_seats_text(v)}" if f["decode_seats"] else
             "not measured (" + "; ".join(dict.fromkeys(d["running_why"] for d in v.decode if d["running_why"])) + ")")
    dt = (f"decode seats {seats} ({_n_text(v)}), D6 {_d6_text(f)}") if v.decode else f"no decode metrics ({v.why.get('decode')})"
    return pt, dt


def _n_text(v: Verdict) -> str:
    """The decodes' batch N range, or why it is not measured."""
    ns = [d["N"] for d in v.decode if d["N"] is not None]
    return f"N {min(ns):.0f}-{max(ns):.0f}" if ns else "N not measured: no decode batch rows"


def _seats_text(v: Verdict) -> str:
    """The decodes' seats (max_num_seqs, from their launch facts): one number or a range."""
    lo, hi = min(d["seats"] for d in v.decode), max(d["seats"] for d in v.decode)
    return f"{lo}" if lo == hi else f"{lo}-{hi}"


def _d6_text(f: dict) -> str:
    """D6 as the fill rule reads it: failures against the run's other decodes; failures against the reference alone apart."""
    ref = f"fails against the reference only on {', '.join(f['d6_ref_only'])}: no role of its own" if f["d6_ref_only"] else ""
    if f["d6_fail"] or f["d6_peers_judged"]:
        out = (f"fails against its peers on {', '.join(f['d6_fail'])}" if f["d6_fail"] else "passing against its peers")
        return out + (f" ({ref})" if ref else "")
    return ref or ("passing against the reference" if f["d6_measured"] else "not measured")


def _fill_short(v: Verdict) -> str:
    """A demand page's both fills in one clause and the side that fills first as C rises."""
    f = v.fill
    q = ", queue vs TTFT not measured" if f["producer_queue_x_ttft"] is None else f", queue {f['producer_queue_x_ttft']:.2f} x TTFT"
    s = f["decode_seats"]
    sp = "not measured (no ceiling)" if f["producer_spare"] is None else f"{f['producer_spare']:.3f}"
    out = f"producer spare {sp}{q}; " + (f"decode seats {s[0]:.2f}-{s[1]:.2f}, D6 {_d6_text(f)}" if s else
                                         f"decode seats not measured, D6 {_d6_text(f)}" if v.decode else "no decode")
    k, h = f["fills_first"], f["headroom"]
    gap = [o for o, x in h.items() if not x]
    if k and gap:  # one side's headroom unknown: no claim on which fills first
        return out + f"; the {k} is x{h[k]:.3f} from full, the {', '.join(gap)} headroom not measured"
    return out + (f"; the {k} fills first (x{h[k]:.3f})" if k else "")


NO_DECODE = "the decode is not measured"  # + (why) and the producer is not full: decode or demand cannot be told
NO_PRODUCER = "the producer is not measured"  # + (why): the limiting role cannot be told
NO_SPARE = "the producer's spare is not measured"  # + (M-CEIL): producer or the other side cannot be told
HANDOFF_UNREAD = "hand-off rule not read"
REIMPORT = "re-import"
UNJUDGED_SHOWN = (NO_DECODE, NO_PRODUCER, NO_SPARE, HANDOFF_UNREAD, REIMPORT)  # the page's not-judged reasons


def _old_import(v: Verdict, pj: dict) -> None:
    """A kit point whose point.json has producer / decode results but whose trace has no such engine metrics was
    imported by an older import-kit: no role is judged on it (unjudged: re-import)."""
    miss = [k for k, have in (("producer", bool(v.producer)), ("decode", bool(v.decode))) if pj.get(k) and not have]
    if miss:
        _unjudge(v, f"{REIMPORT}: the trace has no {' and no '.join(miss)} engine metrics the verdict reads although "
                    "point.json has them (an older import-kit: re-run import-kit on the run)")


def _held_missing(hk: dict) -> str:
    """The track the hand-off rule's held KV needs and the trace lacks, '' when it has both."""
    return HELD_TRACK if not hk else hk.get("missing", "")


def _track_why(v: Verdict, track: str) -> str:
    """Why the trace lacks a track the hand-off rule reads: the admission family's status for the kv gate's closed
    share; for the held KV, ATOM main's kv_cache_blocks gauges absent from the producer's scrape."""
    if track == KV_CLOSED_TRACK:
        return _engine_why(v, "prefill-admission")
    cause = cov.CAUSE_KIT if v.schema == "kit" else cov.CAUSE_SCRAPE
    return f"not measured: needs atom:kv_cache_blocks_deferred_free and atom:kv_cache_blocks_total; {cause}"


def _handoff_rule(v: Verdict) -> tuple[bool, str]:
    """Whether the hand-off limits: (a) finished requests hold > HANDOFF_HELD of the KV pool while the kv gate is closed,
    kv_blocks dominant >= HANDOFF_GATE_TIME of the window; or (b) decode parked loads > DECODE_PARKED of resident seats.
    Store-load seats (load_parked_cap) never count: parked loads are not hand-off requests (S10)."""
    p = v.producer
    hk = p.get("handoff") or {}
    pks = [d["parked_share"] for d in v.decode if d["parked_share"] is not None]
    parked = max(pks, default=None)
    held, kvt = hk.get("held_kv_closed"), p.get("kv_gate_time")
    a = held is not None and kvt is not None and held > HANDOFF_HELD and kvt >= HANDOFF_GATE_TIME
    b = parked is not None and parked > DECODE_PARKED
    miss = _held_missing(hk)
    ha = (f"kv gate not measured ({v.why.get('gates')})" if kvt is None else
          f"finished requests' KV share while the kv gate is closed not measured (no '{miss}' track: {_track_why(v, miss)})"
          if miss else "the kv gate never closed" if held is None else
          f"finished requests hold {held:.1%} of the KV pool while the kv gate is closed "
          f"({hk['held_window']:.1%} over the window; > {HANDOFF_HELD:.0%} needed) with kv_blocks dominant {kvt:.0%} of the "
          f"window (>= {HANDOFF_GATE_TIME:.0%} needed)")
    pw = (f"decode parked loads up to {parked:.1%} of resident seats (> {DECODE_PARKED:.0%} needed)" if parked is not None
          else "decode parked loads " + "; ".join(dict.fromkeys(d["parked_why"] for d in v.decode)) if v.decode
          else "decode parked loads not measured (no decode step intervals)")
    return a or b, f"{ha}; {pw}"


def _unjudge(v: Verdict, why: str) -> None:
    v.unjudged_parts.append(why)
    v.unjudged = "; ".join(v.unjudged_parts)


def _binding(v: Verdict, hold: dict, pj: dict, ceiling: float) -> None:
    """The hand-off first (_handoff_rule); else whoever is full: the producer (any of three signals), the decode when it
    can bind, both: the side nearer full (provisional); else demand (C). No decode metrics and a producer not full: not judged."""
    p = v.producer
    if p:
        _fill(v, pj, ceiling)
    ho, ho_why = _handoff_rule(v) if p else (False, "")
    if ho:
        v.binding_role = "handoff"
        v.binding_why = (f"P->D hand-off: {ho_why}"
                         + (f"; behind it {_both_text(v, handoff=True)}" if v.fill.get("both_full") else ""))
    elif not p and v.decode and not v.prefill_node:
        v.binding_role = "decode"
        v.binding_why = ("aggregated servers: judged on their decode views (no prefill server: the producer and P/D "
                         "hand-off views do not apply)" if v.aggregated else "no prefill server: decode only")
    elif not p:
        v.binding_role = "decode" if v.decode else ""
        parts = ([f"{NO_PRODUCER} ({v.why.get('producer')}): the limiting role cannot be told"] if v.prefill_node else [])
        parts += [] if v.decode else [f"{NO_DECODE} ({v.why.get('decode')})"]
        for x in parts:
            _unjudge(v, x)
        v.binding_why = "; ".join(parts) or "no producer or decode engine metrics in the trace"
    else:
        f, b = v.fill, p["binding_stage"]
        pt, dt = _fill_text(v, ceiling)
        cannot = f": cannot bind (seats < {SEATS_FULL:g}, no D6 failure against its peers)"
        if f["decode_can_bind"]:
            can = (f"seats up to {f['decode_seats'][1]:.2f} >= {SEATS_FULL:g}" if f["decode_seats"][1] >= SEATS_FULL
                   else "D6 fails on " + ", ".join(f["d6_fail"]))
        if f["producer_full"] and f["both_full"] != "decode":
            v.binding_role = "producer"
            v.binding_why = (f"producer is full ({', '.join(f['producer_full'])}; any one of the three signals counts): {pt}; {dt}"
                             + ((f" ({can}): {_both_text(v)}" if f["decode_can_bind"] else cannot) if v.decode else "")
                             + f"; stage {b} computes {'at most ' if p.get('F_upper') else ''}"
                             f"{p['stages'][b]['F']:.3f} of wall")
        elif f["both_full"] == "decode":
            v.binding_role = "decode"
            v.binding_why = (f"decode: {_both_text(v)}; the producer's full signals ({', '.join(f['producer_full'])}) are read as "
                             f"the decode's back-pressure; the decodes run at {_n_text(v)} / {_seats_text(v)} ({can}); {pt}")
        elif f["decode_can_bind"]:
            v.binding_role = "decode"
            v.binding_why = (f"decode: the producer is not full and underfed {p['demand_time']:.0%} of the window (queue < 50) while "
                             f"the decodes run at {_n_text(v)} / {_seats_text(v)} ({can}); {pt}")
        elif not v.decode:
            nd = f"{NO_DECODE} ({v.why.get('decode')}) and the producer is not full: decode or demand cannot be told"
            v.binding_role = "demand"
            _unjudge(v, nd)
            v.binding_why = f"{nd}: {pt}"
        else:
            v.binding_role = "demand"
            q = "" if f["producer_queue_x_ttft"] is None else f"queue <= {QUEUE_FULL_X:g} x TTFT, "  # pt says when not measured
            v.binding_why = (f"demand (client concurrency C {f['concurrency']}): neither side is full: {pt} (spare > {SPARE_FULL:g}, "
                             f"{q}queue < 50 most of the window); {dt}{cannot}")
        v.binding_why += f"; not the hand-off: {ho_why}"
        if v.binding_role != "producer" and f["producer_spare"] is None and not f["producer_full"]:
            _unjudge(v, f"{NO_SPARE} ({v.ceiling['source']}): whether the producer is full cannot be told")
    if p:
        v.binding_why += _loop_text(v)
    miss = _held_missing(p.get("handoff") or {}) if p and not ho else ""
    kvt = p.get("kv_gate_time") if p else None
    if miss and kvt is not None and kvt >= HANDOFF_GATE_TIME:  # the hand-off rule could fire, but its input is missing
        why = _track_why(v, miss)
        _unjudge(v, (f"{REIMPORT}: " if f"({REIMPORT} the run)" in why else f"{HANDOFF_UNREAD}: ")
                 + f"kv_blocks dominant {kvt:.0%} of the window and the trace has no '{miss}' track ({why})")


def _account(v: Verdict) -> None:
    """S2: the limiting GPU's wall as buckets. Producer / hand-off: binding stage F_b (P3, P8 inside) + ledger segments;
    decode: the node with most E-only wall, forward (padding inside) + gap (not split). Kernel-level apart."""
    p, role = v.producer, v.binding_role
    rows: list[tuple[str, float | None, str, str]] = []  # (bucket, share of wall, confidence, kind)
    if role in ("producer", "handoff") and p:
        b = p["binding_stage"]
        fb, av = p["stages"][b]["F"], v.avoidable
        gpu, flagged = f"producer stage {b}", bool(p.get("binding_not_compute"))
        rows += [("compute F_b", fb, "M", "compute"),
                 ("partial-step fixed cost (inside F)", p["partial_step_fixed"], p["partial_step_fixed_confidence"], "inside"),
                 ("draft window rebuild (inside F)", av["rebuild"] * fb if av else None,
                  (av.get("confidence") or ("D" if av.get("pairing") == "instance" else "E")) if av else "E", "inside"),
                 ("big prefix losses, upper bound (inside F)", av["big"] * fb if av else None, "E", "inside")]
        for k, d in sorted(p["segments"].items(), key=lambda kv: -kv[1]["loss"]):
            rows.append((f"segment {k}", d["loss"], "M", "unexplained" if k == "unjoined" else "loss"))
        resid = 1 - fb - sum(d["loss"] for d in p["segments"].values())
        if abs(resid) > 1e-4:
            rows.append(("closure residual", abs(resid), "M", "unexplained"))
        rows.append(("in-forward launch gaps, kernel interference (P5 / P6)", None, "n/a", "kernel"))
        basis = ("unexplained counts only intervals not joined to a ledger segment: the segments split 1 - F_b by construction; "
                 "the floor (its cause is not split) is booked M")
        upper = p.get("F_upper") and p["F_source"]  # compute F_b holds the upstream wait: the account is not judged
    elif role == "decode" and any(x["gap_share"] is not None for x in v.decode):
        d = max((x for x in v.decode if x["gap_share"] is not None), key=lambda x: x["gap_share"] + (x["pad_share_E"] or 0.0))
        gpu, flagged, upper = d["node"], d["device_not_compute"], ""
        rows += [("forward", d["fwd_share"], "M", "compute"), ("graph padding, upper bound (inside the forward)", d["pad_share_E"], "E", "inside"),
                 ("non-forward gap: draft + sampling + host, not split", d["gap_share"], "E", "loss"),
                 ("collective waits inside the forward (D2)", None, "n/a", "kernel")]
        basis = "the gap is measured (wall - forward) but not split: booked E; nothing is left unexplained by construction"
    else:
        v.account = {}
        v.why["account"] = ("; ".join(f"{d['node']} forward {d['fwd_why']}" for d in v.decode)
                            if role == "decode" and v.decode else "")
        return
    named = [r for r in rows if r[3] not in ("compute", "kernel")]
    e_only = sum(r[1] for r in named if r[2] in ("E", "n/a") and r[1] is not None)
    v.account = {"gpu": gpu, "device_not_compute": flagged, "F_upper": upper or "", "basis": basis,
                 "rows": [dict(zip(("bucket", "share", "confidence", "kind"), r)) for r in rows],
                 "unexplained": sum(r[1] for r in named if r[3] == "unexplained"), "e_only": e_only,
                 "unknown": [r[0] for r in named if r[1] is None]}


T4 = "pool util <= 0.7, queue <= write (same stage), transfer p99 <= 1 s"
PD_ENGINE = "engine metrics (atom:pd_send_phase_seconds, ms/send ratio of means)"


def _pd_queue_write(v: Verdict, hold: dict, s: dict, spans_pd: dict | None) -> tuple[bool | None, str, str]:
    """S4's queue vs write, from the first source that has it: the engine's pd-send phase series, then the
    tracepoints' exact sends (atom_tp_pd_send_stage), then the spans' send summary (atom_pd_send_summary: the detail
    window, a send process's sends only). spans_pd: the spans trace's rows (None: no spans trace). (ok, text, source;
    the source names why each one was not used when none was)."""
    st = [r for r in hold.get("pdsend") or [] if r["queue_ms"] is not None and r["write_ms"] is not None]
    if st:  # queue against the same stage's write
        ws = max(st, key=lambda r: r["queue_ms"] - r["write_ms"])
        over = [str(r["stage"]) for r in st if r["queue_ms"] > r["write_ms"]]
        return (not over, f"queue vs write per stage: worst stage {ws['stage']} {ws['queue_ms']:.1f} vs {ws['write_ms']:.1f} ms"
                + (f", queue > write on stage {', '.join(over)}" if over else ", queue <= write on every stage"), PD_ENGINE)
    q, w = s.get("pd_queue_ms_max"), s.get("pd0_write_ms")
    if q is not None and w is not None:
        return q <= w, f"queue max {q:.1f} ms vs stage-0 write {w:.1f} ms (no per-stage series)", PD_ENGINE
    why = [f"engine metrics {_engine_why(v, 'pd-send-phase')}"]
    rows = (v.tp or {}).get("pd_send") or []
    tps = [r for r in rows if (r.get("paired") or 0) >= TP_MIN_PAIRED and r["queue_mean_ms"] is not None
           and r["write_mean_ms"] is not None]
    if tps:
        ws = max(tps, key=lambda r: r["queue_mean_ms"] - r["write_mean_ms"])
        over = [f"{r['node']} stage {_stage_label(r['stage'])}" for r in tps if r["queue_mean_ms"] > r["write_mean_ms"]]
        return (not over, f"queue vs write per stage (mean per send; write of the ok sends): worst {ws['node']} stage "
                f"{_stage_label(ws['stage'])} {ws['queue_mean_ms']:.1f} vs {ws['write_mean_ms']:.1f} ms"
                + (f", queue > write on {', '.join(over)}" if over else ", queue <= write on every stage"),
                f"tracepoints ({_tp_src(v.tp)}; ROCm/ATOM#4348, atom_tp_pd_send_stage, exact per send, stages with >= "
                f"{TP_MIN_PAIRED} paired sends; the engine's series absent)")
    why.append("tracepoints: " + (
        f"fewer than {TP_MIN_PAIRED} paired sends on every stage ({sum(r.get('paired') or 0 for r in rows)} in all)"
        if rows else "no send paired in the window" if v.tp else "no tracepoint notes (ROCm/ATOM#4348)"))
    rows = (spans_pd or {}).get("summary") or []
    # stages with listener-span queues: one from the tracepoints alone is the source above, without its floor
    sp = [r for r in rows if (r.get("queue_source") or "").startswith("spans") and r["queue_mean_ms"] is not None
          and r["xfer_mean_ms"] is not None]
    if sp:
        ws = max(sp, key=lambda r: r["queue_mean_ms"] - r["xfer_mean_ms"])
        over = [f"stage {_stage_label(r['stage'])}" for r in sp if r["queue_mean_ms"] > r["xfer_mean_ms"]]
        return (not over, f"queue vs send per stage (mean): worst stage {_stage_label(ws['stage'])} {ws['queue_mean_ms']:.1f} vs "
                f"{ws['xfer_mean_ms']:.1f} ms" + (f", queue > send on {', '.join(over)}" if over else ", queue <= send on every stage"),
                "spans (atom_pd_send_summary over the detail window: a send process's sends, queue = listener submit -> "
                "worker, send = the whole pd.xfer; the engine's series and tracepoints absent)")
    why.append("spans: " + ("no spans trace given (--spans)" if spans_pd is None else
                            f"not read ({spans_pd['error']})" if spans_pd.get("error") else
                            "no pd.xfer span in the detail window" if not rows else
                            "no send paired with a listener submit span; the queues there come from the tracepoints "
                            "(read above)" if any(r.get("queue_source") for r in rows) else
                            "the sends run in the runner (ATOM_PD_SEND_PROCESS=0): no submit span, queue not measured"))
    return None, f"queue vs write {cov.PD_SEND_UNMEASURED}", "; ".join(why)


def _s4(v: Verdict, hold: dict, pj: dict, spans_pd: dict | None) -> Criterion:
    """S4 on a P/D run with a hand-off summary: pool utilization, queue vs write (_pd_queue_write names its source),
    transfer p99; GB/req shown, never judged."""
    s = hold.get("summary") or {}
    util = s.get("pd_util_max")
    tr = pj.get("transfer") or {}
    gb = tr.get("pd_bytes_per_req_gb")
    qt = v.quantiles
    p99 = {proc.split(" · ")[0]: x["pd_kv_transfer_p99_s"] for proc, x in qt.items() if "pd_kv_transfer_p99_s" in x}
    if not p99:
        p99 = {k: (d.get("pd_kv_transfer_s") or {}).get("p99") for k, d in (pj.get("decode") or {}).items()}
        p99 = {k: x for k, x in p99.items() if x is not None}
    sq = [(proc, x) for proc, x in qt.items() if "pd_send_queue_p99_s" in x]
    worst_q = max(sq, key=lambda kv: kv[1]["pd_send_queue_p99_s"]) if sq else None
    qw_ok, qw, qsrc = _pd_queue_write(v, hold, s, spans_pd)
    # GB/req is shown, never judged: the verdict holds no model's bytes per request
    gbr = gb if gb is not None else s.get("pd_gb_per_req")
    nic = _absent(v, "node telemetry")
    gb_txt = ("GB/req " + (f"not measured (no NIC rx series of a decode node: {nic or 'no NIC rows in the node sampler'})"
                           if gbr is None else f"{gbr:.3f}")
              + "; GB/req is shown, never compared with a model size (the verdict holds none)")
    parts = {"pool util": None if util is None else util <= 0.7, "queue vs write": qw_ok,
             "transfer p99": None if not p99 else max(p99.values()) <= 1.0}
    unm = [k for k, x in parts.items() if x is None]
    ok = False if any(x is False for x in parts.values()) else (None if unm else True)
    why = {"pool util": _engine_why(v, "pd-send-phase"), "queue vs write": qsrc,
           "transfer p99": "no decode atom:pd_kv_transfer_seconds quantiles"}
    return Criterion("S4", "system", "pd-send", None if util is None else round(util, 3), T4, ok,
                     "atom_agentx_pdsend_stage, atom_agentx_summary; decode pd_kv_transfer quantiles", "M" if util is not None else "n/a",
                     f"util {'not measured' if util is None else format(util, '.2f')}; {qw}"
                     + (f" (source: {qsrc})" if qw_ok is not None else "") + f"; {gb_txt}; "
                     "transfer p99 (decode side, end to end) " + (", ".join(f"{k} {x:.2f} s" for k, x in p99.items()) or "n/a")
                     + (f"; worst pd-send queue p99 {worst_q[1]['pd_send_queue_p99_s'] * 1e3:.0f} ms "
                        f"(total p99 {worst_q[1].get('pd_send_total_p99_s', 0) * 1e3:.0f} ms, {worst_q[0].split(' · ')[1]})" if worst_q else "")
                     + ("; not judged: " + "; ".join(f"{k} not measured ({why[k]})" for k in unm) if unm and ok is None else ""))


def _s4_again(v: Verdict, hold: dict, pj: dict, spans_pd: dict | None) -> None:
    """S4 once the spans trace is read (its tracepoints and send summary are later sources than the run trace's)."""
    if not any(c.id == "S4" and c.scope == "pd-send" and c.source.startswith("atom_agentx_pdsend_stage, atom_agentx_summary;")
               for c in v.criteria):
        return
    v.criteria = [_s4(v, hold, pj, spans_pd) if c.id == "S4" else c for c in v.criteria]


def _gate_criteria(v: Verdict, C) -> None:
    """S5: the gates' loss below the full-feed F, less S10's and S11's parts; S10: Store-load seats (load_parked_cap);
    S11: the hand-off's part of the kv gate. Each a share of the binding stage's wall; together with P4 counted once."""
    p = v.producer
    b, fs, hk = p["binding_stage"], p.get("floor_split"), p.get("handoff") or {}
    sc, seg = f"stage {b}", p["segments"]
    if not p["gates_measured"] or p.get("F_upper"):  # no gate seconds, or F an upper bound: losses not judged
        why = v.why["gates"] if not p["gates_measured"] else f"not judged: {p['F_source']} (the gates' losses are F differences)"
        for i, t in (("S5", "<= 0.01 (gates' loss below the full-feed F, less S10 / S11)"),
                     ("S10", "Store-load seats: <= 0.01 below the full-feed F"),
                     ("S11", "hand-off's part of the kv gate <= 0.01 of the wall")):
            C(Criterion(i, "system", sc, None, t, None, "atom_v_feed_seg (gate seconds)", "n/a", why))
        return
    # fed time with no gate summary near it ('gate unmeasured'): no gate's loss, and a pass must hold with all of it
    unt = (seg.get(GATE_UNM) or {}).get("time", 0.0)
    unj = f"; gate seconds not measured on {unt:.1%} of the window (no gate summary near those intervals)" if unt else ""

    def judge(x: float, extra: float) -> bool | None:
        return False if x > 0.01 else (True if x + extra <= 0.01 else None)

    if not fs:
        gates = sum(d["loss"] for k, d in seg.items() if k.startswith("gate ") and k != GATE_UNM)
        um = (seg.get(GATE_UNM) or {}).get("loss", 0.0)
        ok = judge(gates, um)
        C(Criterion("S5", "system", sc, round(gates, 4), "<= 0.01 (non-pp_inflight gates)", ok,
                    "atom_v_feed_seg seg_ledger gate *", "M", "no full-feed intervals: whole segment losses (P4 overlaps)"
                    + (f"{unj}: up to {um * 100:.2f} pts more" + ("; not judged" if ok is None else "") if unt else "")))
        for i, name in (("S10", "Store-load seats"), ("S11", "hand-off hold")):
            C(Criterion(i, "system", sc, None, f"{name}: <= 0.01 below the full-feed F", None, "atom_v_feed_seg", "n/a",
                        "not measured: no full-feed intervals to split the gates at"))
        return
    fl, below = fs["F_floor"], fs["below"]
    lpc, kvb = below.get("gate load_parked_cap", 0.0), below.get("gate kv_blocks", 0.0)
    share, ex = hk.get("marginal_share"), hk.get("excess_vs_others")
    ho = min(ex * share, kvb) if ex is not None and share is not None else None  # a part of the kv segment's below-floor loss
    um = below.get(GATE_UNM, 0.0)
    rest = sum(below.values()) - lpc - (ho or 0.0) - um
    pts = ", ".join(f"{k[5:]} {x * 100:.2f}" for k, x in sorted(below.items(), key=lambda kv: -kv[1]) if x > 0 and k != GATE_UNM)
    ok5, ok10 = judge(rest, um), judge(lpc, um)
    umt = f"{unj}: up to {um * 100:.2f} pts below the full-feed F are no measured gate's" if unt else ""
    C(Criterion("S5", "system", sc, round(rest, 4), "<= 0.01 (gates' loss below the full-feed F, less S10 / S11)", ok5,
                "atom_v_feed_seg seg_ledger gate *, full-feed F", "M",
                f"each gate's time x (full-feed F {fl:.3f} - its F), points: {pts or 'none'}; load_parked_cap is S10, "
                "kv_blocks' hand-off part S11" + umt + ("; not judged" if ok5 is None else "")))
    ls = seg.get("gate load_parked_cap")
    C(Criterion("S10", "system", sc, round(lpc, 4), "Store-load seats: <= 0.01 below the full-feed F", ok10,
                "atom_v_feed_seg (gate load_parked_cap), requests_parked_kv_load", "M",
                (f"load_parked_cap dominant {ls['time']:.0%} of the window at F {ls['F']:.3f}; " if ls else
                 "load_parked_cap never the dominant gate; ")
                + (f"{hk['parked_load']:.1f} requests parked on a Store load (mean); " if hk.get("parked_load") is not None else "")
                + "a request waiting on its Store load takes a seat (max_num_seqs): not a hand-off request; "
                + _storeload_text(v) + umt + ("; not judged" if ok10 is None else "")))
    kv = seg.get("gate kv_blocks")
    held = (f"finished requests hold {hk['held_window']:.1%} of the KV pool over the window, "
            + (f"{hk['held_kv_closed']:.1%} while the kv gate is closed" if hk.get("held_kv_closed") is not None else
               "the kv gate never closed")) if hk else ""
    if not kv:  # no kv segment: nothing of it to be the hand-off's, held-KV tracks or not
        ok11 = judge(0.0, um)
        C(Criterion("S11", "system", sc, 0.0, "hand-off's part of the kv gate <= 0.01 of the wall", ok11,
                    "atom_v_feed_seg (gate kv_blocks), kv blocks held by finished requests", "M",
                    "kv_blocks never the dominant gate" + (f" where measured{umt}" if unt else "") + (f"; {held}" if held else "")
                    + ("; not judged" if ok11 is None else "")))
        return
    if not hk:
        C(Criterion("S11", "system", sc, None, "hand-off's part of the kv gate <= 0.01 of the wall", None, "atom_v_feed_seg", "n/a",
                    f"no '{HELD_TRACK}' track: {_track_why(v, HELD_TRACK)}"))
        return
    o = hk.get("others_F")
    sh = "n/a" if share is None else f"{share:.2f}"
    bound = ho is None and kvb <= 0.01  # not measured, but its cap passes: it cannot fail
    capped = ho is not None and ho < ex * share
    C(Criterion("S11", "system", sc, None if ho is None else round(ho, 4), "hand-off's part of the kv gate <= 0.01 of the wall",
                True if bound else (None if ho is None else ho <= 0.01),
                "atom_v_feed_seg (gate kv_blocks vs other gates / floor), kv blocks held by finished requests, kv_cache_usage_ratio", "E",
                (f"{held}; kv_blocks dominant {kv['time']:.1%} of the window at F {kv['F']:.3f} vs the other gates' "
                + ("n/a" if o is None else f"{o:.3f}") + f" and the floor's {fl:.3f}; the hand-off's marginal KV share {sh} "
                f"(held / used, kv segment {kv['kv_held'] or 0:.1%} / {kv['kv_used'] or 0:.1%} vs floor "
                f"{seg['floor']['kv_held'] or 0:.1%} / {seg['floor']['kv_used'] or 0:.1%}); value = time x (others' F - kv F) x share; "
                f"vs the floor {hk['excess_vs_floor'] * (share or 0):.4f}; upper bound (kv F -> 1, all of it the hand-off's) "
                f"{hk['upper']:.4f}; the gate's excess is the hand-off's by correlation (E)"
                if seg.get("floor") else f"{held}; no floor segment for the marginal share")
                + (f"; capped at the kv segment's loss below the floor {kvb:.4f}" if capped else "")
                + (f"; not measured, but at most the kv segment's loss below the floor {kvb:.4f}: passes" if bound else "")))


GAUGE_BIAS = ("biased high: the gauge is read at each metrics push at the top of the head loop, mostly right after a "
              "pass's collect added its finished requests and before their frees")


def _hold(v: Verdict, hold: dict) -> None:
    """Hand-off hold per finished request, two definitions of one set (finished requests whose KV waits for the P->D
    hand-off): the deferred-free request-seconds by leg / finished per s (primary) and Little on the requests_deferred_free
    gauge (GAUGE_BIAS); the legs, the pd-send part (slowest stage queue + write) and the rest (split by spans, if any)."""
    hk = v.producer.get("handoff") or {}
    fin, df = hk.get("finished_per_s"), hk.get("deferred_free")
    legs = hold.get("legs") or {}
    if not fin or (df is None and not legs):
        v.hold = {}
        return
    gauge = df / fin if df is not None else None
    leg_tot = sum(legs.values()) / fin if legs else None
    tot = leg_tot if leg_tot is not None else gauge
    rows = []
    if leg_tot is not None:
        rows.append((("held per finished request: leg request-seconds, all legs (primary; deferred-free request-seconds "
                      "/ finished per s)"), leg_tot, "D"))
    if gauge is not None:
        rows.append(("held per finished request: Little on the gauge (requests deferred-free / finished per s; "
                     + (GAUGE_BIAS if leg_tot is not None else "the only definition here: no per-leg tracks, " + GAUGE_BIAS)
                     + ")", gauge, "D"))
    rows += [(f"leg {k} (its held requests / finished per s)", x / fin, "D")
             for k, x in sorted(legs.items(), key=lambda kv: -kv[1])]
    pds = [r for r in hold.get("pdsend") or [] if r["queue_ms"] is not None and r["write_ms"] is not None]
    if pds:
        w = max(pds, key=lambda r: r["queue_ms"] + r["write_ms"])
        ps = (w["queue_ms"] + w["write_ms"]) / 1e3
        rows.append((f"pd-send queue + write, slowest stage {w['stage']} (per send)", ps, "M"))
        rows.append(("rest: the decode's write request, the release round trip (not split by the engine metrics)",
                     max(0.0, tot - ps), "D"))
    else:
        rows.append((f"pd-send queue + write: {cov.PD_SEND_UNMEASURED} (the rest of the hold not split either)", None,
                     "n/a"))
    tps = (v.tp or {}).get("pd_send") or []
    rw = [r for r in tps if r.get("ready_wait_mean_ms") is not None]
    if rw:
        r = max(rw, key=lambda r: r["ready_wait_mean_ms"])
        rows.append((f"pd-send ready wait, stage {_stage_label(r['stage'])} (tracepoints, mean of ok sends)",
                     r["ready_wait_mean_ms"] / 1e3, "M"))
    seg = v.producer["segments"]
    per = {k: seg[k]["deferred_free"] / seg[k]["finished_per_s"] for k in ("gate kv_blocks", "floor")
           if k in seg and seg[k].get("deferred_free") is not None and seg[k].get("finished_per_s")}
    v.hold = {"total_s": tot, "definition": "leg request-seconds" if leg_tot is not None else "Little on the gauge",
              "legs_s": leg_tot, "gauge_s": gauge,
              "rows": [{"part": a, "s": x, "confidence": c} for a, x, c in rows], "by_segment_s": per}


def _loop_text(v: Verdict) -> str:
    """The role's why: the closed loop's regime and bound (capacity ledger), '' without the ledger."""
    led = v.capacity or {}
    lp = led.get("loop") or {}
    if not lp.get("bounds"):
        return f"; closed loop not measured: {lp['why']}" if lp.get("why") else ""
    lv, kr = (led.get("levels") or {}).get("closed-loop bound"), lp.get("knee_range")
    return ("; closed loop (capacity ledger): C " + f"{lp['conc']:.0f}"
            + (f" vs the knee N* of A {kr[0]:.0f}-{kr[1]:.0f}: {lp.get('regime')}" if kr else "")
            + (f"; bound with the producer queue gone {lv['tok_s']:,.0f} new tok/s (measured {lv['measured_over']:.1%} of it)"
               if lv else ""))


def _storeload_log(tp, v: Verdict) -> None:
    """The importer's 'store load summary' instant (storeload.py over p/server.log) into v.storeload['log']."""
    r = _rows(tp, "SELECT substr(a.key, 7) AS k, coalesce(a.real_value, a.int_value, a.string_value) AS x FROM slice s "
                  "JOIN args a USING (arg_set_id) WHERE s.name = 'store load summary' AND a.key GLOB 'debug.*'")
    v.storeload = {"log": {x["k"]: x["x"] for x in r}}


def _storeload_busy_log(lg: dict) -> str:
    """The load threads' busy split from server.log: slot wait only where the build logs it (an overlay field, not
    ATOM main's), and no split where the lines log no get / unpack / windows (split_status)."""
    if lg.get("split_status"):
        return f"busy split {lg['split_status']}"
    sw = lg.get("busy_split_slot_wait")
    return ((f"slot wait {sw:.0%}" if sw is not None else
             "slot wait not logged (no slot_wait field: an overlay's, ATOM main logs none)")
            + f", staged unpack {lg.get('busy_split_unpack_staged') or 0:.0%} of busy")


def _storeload_text(v: Verdict) -> str:
    """S10's evidence: the Store load per request (server.log) and the load threads' busy split (samples)."""
    lg = (v.storeload or {}).get("log") or {}
    if not lg:
        out = ("Store load per request not measured: no 'store load summary' instant (an import before it: re-import, or "
               "python -m hostview storeload RUN --point P)")
    elif lg.get("status") != "measured":
        out = f"Store load per request not measured: {lg.get('reason')}"
    elif lg.get("request_status") != "measured":
        out = (f"Store load per request not measured: {lg.get('request_reason')}; load threads (server.log): "
               + _storeload_busy_log(lg))
    else:
        split = (f"slot wait / get / unpack {lg['split_status']}" if lg.get("split_status") else
                 (f"slot wait {lg.get('critical_slot_wait_ms') or 0:,.0f} + " if "busy_split_slot_wait" in lg else
                  "slot wait not logged; ")
                 + f"get {lg.get('critical_get_ms') or 0:,.0f} + unpack {lg.get('critical_unpack_ms') or 0:,.0f} ms")
        out = (f"Store load per request (server.log, {lg['window_s']:,.0f} s, {lg.get('requests', 0):,} requests): queued -> ready "
               f"L mean {lg['L_mean_ms']:,.0f} ms (p90 {lg.get('L_p90_ms') or 0:,.0f}), of it waiting for a load thread "
               f"{lg.get('critical_W_ms') or 0:,.0f} ms on the critical rank; {split}")
    return out


def _storeload_busy_text(busy: dict) -> str:
    """S10's evidence from a spans trace: the Store load threads' busy split (stack samples, atom_storeload_busy)."""
    per = busy["threads"] / busy["stages"] if busy.get("stages") else busy["threads"]
    return (f"load threads (samples, spans trace): {busy['busy_threads'] or 0:.2f} of {per:g} busy a stage, "
            f"fence on the forward stream {busy['fence'] or 0:.0%} + slot wait {busy['slot_wait'] or 0:.0%} of busy, get "
            f"{busy['get'] or 0:.0%}, host work off-CPU {busy['host_offcpu'] or 0:.0%}; levers it points at: unpack in place "
            "(no staged fence), the stage's forward stream depth")


def _levels_text(v: Verdict) -> str:
    """P1's note: measured against the capacity ledger's levels (measured / A is the ledger's binding stage's F)."""
    led = v.capacity or {}
    if led.get("skipped") or not led:
        return f"capacity ledger not measured: {led.get('skipped', 'not computed')}"
    lv, a = led.get("levels") or {}, led["A"]
    names = {"C": "C (full steps)", "B1": "B1 (A x reachable F)", "B2": "B2 (pipeline model)",
             "closed-loop bound": "closed-loop bound"}
    return (f"capacity ledger: measured {led['measured_tok_s']:,.0f} new tok/s = {a['measured_over']:.1%} of A "
            f"{a['tok_s']:,.0f} (stage {a['stage']} at F = 1 at the window's pass mix: measured / A is its F)"
            + "".join(f"; {n} {lv[k]['tok_s']:,.0f} ({lv[k]['measured_over']:.1%})" for k, n in names.items() if lv.get(k))
            + "".join(f"; {k} not measured: {(led.get(k) or {}).get('why')}" for k in ("C", "B1", "B2")
                      if not lv.get(k) and (led.get(k) or {}).get("why")))


def _criteria(v: Verdict, hold: dict, pj: dict, ceiling: float | None) -> None:
    C = v.criteria.append
    p = v.producer
    if p:
        b = p["binding_stage"]
        fb = p["stages"][b]["F"]
        up = p.get("F_upper")  # F an upper bound: a value below a floor fails, one above it is not judged
        upf = f"; not judged: {p['F_source']}"
        src = "atom_v_stage_busy_iv (F upper bound)" if up else "atom_v_stage_iv"
        C(Criterion("P1", "producer", f"stage {b}", round(fb, 4), ">= 0.95", (False if fb < 0.95 else None) if up else fb >= 0.95,
                    src, "M", _levels_text(v) + ((upf if fb >= 0.95 else f"; {p['F_source']}: F is at most this") if up else "")))
        C(Criterion("P2", "producer", f"{len(p['stages_used'])} stages", round(p["imbalance"], 4), "<= 0.03",
                    None if up else p["imbalance"] <= 0.03, src, "M",
                    f"binding step x{p['step_ratio']:.3f} the balanced one" + (upf if up else "")))
        fx = p["partial_step_fixed"]
        C(Criterion("P3", "producer", f"stage {b}", None if fx is None else round(fx, 4), "<= 0.01",
                    None if fx is None else fx <= 0.01,
                    p["partial_step_fixed_source"] or "capacity ledger pass-time fit (atom.capacity)",
                    p["partial_step_fixed_confidence"] if fx is not None else "n/a",
                    ("" if fx is not None else "not measured: no per-pass fixed cost (the run's own pass-time fit of "
                     f"stage {b} is poor or absent: {_levels_text(v)}); ")
                    + (f"{p['tok_per_pass']:,.0f} tok/pass" if p["tok_per_pass"] else "")
                    + f"; a full step {p['full_step_tok']:,.0f} tokens ({p['full_step_source']})"))
        fs = p.get("floor_split")
        named = {k: d["loss"] for k, d in p["segments"].items() if k not in ("demand", "unjoined")}
        low = f"; {p['F_source']}: the loss is a lower bound" if up else ""  # 1 - F with F an upper bound
        if fs:  # the floor part of every fed interval; what the gates lose below it is S5 / S10 / S11's
            C(Criterion("P4", "producer", f"stage {b}", round(fs["floor"], 4), "<= 0.02 (per-step floor on the fed time)",
                        (False if fs["floor"] > 0.02 else None) if up else fs["floor"] <= 0.02,
                        "atom_v_feed_seg seg_ledger, full-feed F", "M",
                        f"fed time x (1 - max(full-feed F {fs['F_floor']:.3f}, its segment's F)): the per-step floor (host gaps, bubbles; its cause "
                        "is not split here); the ledger's segments (points): "
                        + ", ".join(f"{k} {x * 100:.2f}" for k, x in sorted(named.items(), key=lambda kv: -kv[1]))
                        + "; each gate's part below the floor is S5 / S10 / S11"
                        + (low + "; not judged" if up and fs["floor"] <= 0.02 else low)))
        else:
            tot = sum(named.values())
            worst = max(named.items(), key=lambda kv: kv[1]) if named else ("-", 0.0)
            bad = not (tot <= 0.02 and worst[1] <= 0.01)
            C(Criterion("P4", "producer", f"stage {b}", round(tot, 4), "<= 0.02 total, <= 0.01 each",
                        (False if bad else None) if up else not bad, "atom_v_feed_seg seg_ledger", "M",
                        ", ".join(f"{k} {x * 100:.2f}" for k, x in sorted(named.items(), key=lambda kv: -kv[1]))
                        + " (points); no full-feed intervals: the floor and the gates are not split (S5 overlaps)"
                        + (low + "; not judged" if up and not bad else low)))
        C(Criterion("P5", "producer", "all stages", None, "no stage host-paced; in-forward launch gaps <= 1%", None,
                    "atom_pp_pacing (spans)", "n/a", f"{NO_SPANS}: engine metrics cannot tell host from device pacing"))
        side = [(s["stage"], s["side_work"], s["side_work_upper"]) for s in p["stages"] if s["side_work"] is not None]
        if up:  # busy - F - R with F + R read as one upper bound: the R-based criterion is skipped
            C(Criterion("P6", "producer", "all stages", None, "<= 0.02 per stage (busy - F - R)", None,
                        f"busy % per stage GPU: {p['busy_source']}", "n/a", f"not judged: {p['F_source']}"))
        elif not side:
            C(Criterion("P6", "producer", "all stages", None, "<= 0.02 per stage (busy - F - R)", None,
                        f"busy % per stage GPU: {p['busy_source']}", "n/a",
                        _absent(v, "gpus") or _absent(v, "node telemetry")
                        or "not measured: no gpu busy % track of a producer stage GPU"))
        else:
            ws, wv, upr = max(side, key=lambda x: x[1])
            C(Criterion("P6", "producer", f"stage {ws}", round(wv, 4), "<= 0.02 per stage (busy - F - R)",
                        True if wv <= 0.02 else (None if upr else False),
                        f"busy % per stage GPU: {p['busy_source']}", "M" if "(M)" in p["busy_source"] else "D",
                        "system-level upper bound; which kernels (copies, gathers) is kernel-level, out of scope"
                        + ("; not judged: R (upstream wait) not measured on this stage: busy - F, an upper bound" if upr and
                           wv > 0.02 else "")))
        clk, sf = v.producer_clock, v.stagefit
        notes, ok = [], []
        rb = (sf.get("binding") or {}) if sf and not sf.get("skipped") else {}
        if rb.get("ratio") is not None:  # one-sided: faster than the reference is no failure
            ok.append(rb["ratio"] - 1 <= 0.03)
            notes.append(f"binding stages {rb.get('stages')} ms/step vs the reference fit at the run's composition "
                         f"{rb['ratio']:.3f} [IQR {rb['q25']:.3f}-{rb['q75']:.3f}, {rb['n']} x 30 s]; "
                         f"{sf['outside_ref_share']:.0%} of intervals outside the reference's composition range")
        elif sf:
            notes.append(f"per-token ratio skipped: {sf.get('skipped')}")
        if clk:  # a stage without a running sclk or a power cap reading leaves its term not measured (None), never a pass
            sk = [r for r in clk if r["sclk_vs_median"] is not None]
            cp = [r for r in clk if r["cap_share"] is not None]
            lo = min(sk, key=lambda r: r["sclk_vs_median"]) if sk else None
            cap = max(cp, key=lambda r: r["cap_share"]) if cp else None
            ok += [None if lo is None else lo["sclk_vs_median"] >= 0.95, None if cap is None else cap["cap_share"] <= 0.2]
            notes.append((f"lowest running sclk stage {lo['stage']} {lo['sclk_active']:.0f} MHz ({lo['sclk_vs_median']:.1%} of "
                          "the median stage's)" if lo else "running sclk not measured (no stage ran >= 500 MHz)") + "; "
                         + (f"most at the power cap: stage {cap['stage']} {cap['cap_share']:.0%} of the time"
                            if cap else "power cap share not measured (no power cap reading)"))
        else:
            notes.append("no gpuclk: node clock vs kernel path cannot be told apart")
        C(Criterion("P7", "producer", "binding stages", None if rb.get("ratio") is None else round(rb["ratio"], 3),
                    "per-token time <= 1.03 x the reference fit (faster passes); running sclk >= 95% of the median stage's; "
                    "at the cap <= 20%",
                    (False if any(x is False for x in ok) else
                     True if rb.get("ratio") is not None and all(x is True for x in ok) else None),
                    "atom.stagefit (stage fit, a stagefit reference JSON); atom_stage_gpu_vs_median", "M" if ok else "n/a",
                    "; ".join(notes)))
    av = v.avoidable  # P8 reads the client records, with or without the producer's stage metrics
    if av:
        rb, bg = av["rebuild"], av["big"]
        ok = True if rb + bg <= AVOIDABLE_OK else (False if rb > AVOIDABLE_OK else None)
        inst = av.get("pairing") == "instance"
        mr, k = av.get("match_rate"), av["param"]
        C(Criterion("P8", "producer", "computed", round(rb + bg, 4), f"<= {AVOIDABLE_OK:.0%} avoidable compute", ok,
                    f"atom.sessions (aiperf turns paired by {'session instance' if inst else 'conversation'}; "
                    f"{av.get('source', 'trace request slices')})", av.get("confidence") or ("D" if inst else "E"),
                    f"draft window rebuild {rb:.1%} ({av['at_floor'] or 0:,} of {av['small_growth'] or 0:,} continuations that grew "
                    f"< {k['draft_lo']:,} tokens computed {k['draft_lo']:,}..{k['draft_hi']:,}) + big prefix losses <= "
                    f"{bg:.1%} ({av['big_n'] or 0:,} continuations recomputed >= {k['big_loss_tok']:,} tokens of their previous "
                    f"prompt, an upper bound); {av['requests']:,} requests, "
                    f"{av['tok_per_req']:,.0f} computed tok/request"
                    + (f"; match {mr:.1%}" if mr is not None else "")
                    + (f"; {av['warning']}" if av.get("warning") else "")
                    + (f"; {av['fallback']}" if av.get("fallback") else "")
                    + ("" if inst else "; conversation pairing: replays of one conversation pair with each other")
                    + ("" if ok is not None else "; the upper bound straddles the target: not decided")))
    else:
        C(Criterion("P8", "producer", "computed", None, f"<= {AVOIDABLE_OK:.0%} avoidable compute", None,
                    "atom.sessions (request slices or records in the window)", "n/a", v.why.get("avoidable", "")))
    if p:
        C(Criterion("P9", "producer", "processes", None, "GC <= 0.005 of each process's wall", None,
                    "atom_proc_gc_span (spans)", "n/a", f"{NO_SPANS}; engine GC pauses: {v.why['engine gc']}"))
        for i, t in (("P10", f"PP head holds the stage-0 GPU idle < {HEAD_SHARE_OK:g} pts of its wall"),
                     ("P11", f"head main thread busy off-CPU < {HEAD_GIL_OFF:g} of its samples"),
                     ("P12", f"block accounting < {HEAD_BLOCKS_OK:g} of the head main thread's wall")):
            C(Criterion(i, "producer", "PP head", None, t, None, "atom.headreplay (spans)", "n/a", NO_SPANS))
    for d in v.decode:
        n = d["node"]
        nobusy = (d.get("busy_why") or _absent(v, "gpus") or _absent(v, "node telemetry")
                  or "not measured: no gpu busy % track of the node")
        C(Criterion("D1", "decode", n, None if d["busy_pct"] is None else round(d["busy_pct"], 2), "GPU active >= 99.5%",
                    None if d["busy_pct"] is None else d["busy_pct"] >= 99.5, "atom_v_gpu_busy (rocm-smi busy %)", "M",
                    f"host-caused idle <= {100 - d['busy_pct']:.2f}%" if d["busy_pct"] is not None else nobusy))
        C(Criterion("D2", "decode", n, None, "waits inside collectives <= 2% of forward", None, "kernel-level (out of scope)", "n/a"))
        ps = d["pad_share_E"]
        shape = (f"seats {d['seats']} ({d['seats_source']}); graph sizes {_sizes_text(d['graph_sizes'])} "
                 f"({d['graph_sizes_source']}); steps: {d['steps_source']}")
        pad_why = (d["fwd_why"] if d["fwd_ms"] is None else "not measured: no fwd-vs-N slope (fewer than 3 intervals at "
                   "N >= 64 with a forward)" if not d["beta_ms_per_row"] else "not measured: no decode batch rows")
        C(Criterion("D3", "decode", n, None if ps is None else round(ps, 4), "<= 0.01 of wall (upper bound)",
                    None if ps is None else ps <= 0.01, "atom_v_decode_iv, the launch's CUDA-graph sizes, run's fwd-vs-N slope", "E",
                    (f"{d['pad_rows']:.1f} padded rows x {d['beta_ms_per_row'] or 0:.3f} ms" if ps is not None else
                     (f"{d['pad_rows']:.1f} padded rows; " if d["pad_rows"] is not None else "") + pad_why)
                    + f"; {shape}" + (f"; {d['pad_note']}" if d.get("pad_note") else "")))
        if d["gap_share"] is None:
            C(Criterion("D4", "decode", n, None, "host part of the gap <= 0.005 of wall", None,
                        "atom_v_decode_iv (wall - target forward)", "n/a", d["fwd_why"]))
        else:
            small = d["gap_share"] <= 0.005  # the whole gap under the target: its host part passes unsplit
            C(Criterion("D4", "decode", n, round(d["gap_share"], 4), "host part of the gap <= 0.005 of wall",
                        True if small else None, "atom_v_decode_iv (wall - target forward)", "M",
                        f"gap {d['gap_ms']:.2f} ms = draft + sampling + host"
                        + ("" if small else "; not judged: its host part not measured (no decode spans: --spans)")))
        pk = d["parked_share"]
        C(Criterion("D5", "decode", n, None if pk is None else round(pk, 4), "<= 0.02 of resident seats",
                    None if pk is None else pk <= 0.02, "atom_v_decode_iv (waiting_kv / resident)", "M" if pk is not None else "n/a",
                    "" if pk is not None else d["parked_why"] or "not measured: no resident seats in the window"))
        C(_d6(v, n))
        ret, held = d.get("retention_s"), d.get("held")
        g90 = hold.get("off_p90_s")
        g90_ax = (hold.get("session") or {}).get("decode_gap_p90_s")
        hok = v.thresholds["held_ok"]
        unm = [x for x, val in (("retention (the '[Cache Pool]' log: " + (_cov_status(v, "log", _server(v, n)) or "none")
                                 + ")", ret), ("held (prefix cached / prompt tokens of the decode)", held),
                                ("p90 turn gap (AIPerf turns)", g90)) if val is None]
        ok = None if unm else (ret >= g90 and held >= hok["value"])
        C(Criterion("D7", "decode", n, None if ret is None else round(ret, 1),
                    f"retention >= p90(turn gap + TTFT) and held >= {hok['value']:g} ({hok['source']})", ok,
                    "atom.agentx (Cache Pool log, prefix cached / prompt, aiperf turns)", "M",
                    f"retention {ret if ret is None else round(ret, 1)} s vs p90 {g90 if g90 is None else round(g90, 1)} s "
                    f"(all consecutive turns, paired by {hold.get('turn_pairing')}, {hold.get('off_turns')}; follow-ups only: "
                    f"{g90_ax if g90_ax is None else round(g90_ax, 1)} s); held {held if held is None else round(held, 3)}"
                    + (f" vs the router's believed decode prefix match {hold['router_decode_match']:.3f}"
                       if hold.get("router_decode_match") is not None else "")
                    + (f"; not judged: {', '.join(unm)} not measured" if unm else "")))
    # system
    _account(v)
    a = v.account
    t2 = f"unexplained <= {ACCOUNT_OK:g} / E-only + n.a. buckets <= {ACCOUNT_OK:g} of the limiting GPU's wall"
    if a:
        u, e = a["unexplained"], a["e_only"]
        ok = None if a["device_not_compute"] or a.get("F_upper") else (u <= ACCOUNT_OK and e <= ACCOUNT_OK and not a["unknown"])
        rows = a["rows"]
        est = [r for r in rows if r["kind"] not in ("compute", "kernel") and r["confidence"] in ("E", "n/a") and r["share"] is not None]
        une = [r for r in rows if r["kind"] == "unexplained"]
        note = "; ".join(x for x in (
            f"{a['gpu']} (points of its wall)", a["basis"],
            "E / n.a.: " + (", ".join(f"{r['bucket']} {r['share'] * 100:.2f}" for r in est) or "none"),
            "unexplained: " + (", ".join(f"{r['bucket']} {r['share'] * 100:.2f}" for r in une) or "none"),
            ("size not measured: " + ", ".join(a["unknown"])) if a["unknown"] else "",
            "kernel-level apart (out of scope): " + ", ".join(r["bucket"] for r in rows if r["kind"] == "kernel"),
            "not judged: its device time is not compute (V2)" if a["device_not_compute"] else "",
            f"not judged: {a['F_upper']}" if a.get("F_upper") else "") if x)
        C(Criterion("S2", "system", a["gpu"], f"{u:.4f} / {e:.4f}", t2, ok,
                    "verdict account: ledger segments, P3 / P8 (producer); forward / padding / gap (decode)", "D", note))
    else:
        C(Criterion("S2", "system", "account", None, t2, None, "verdict account", "n/a",
                    v.why.get("account") or ("not applicable: no limiting GPU (demand: the client limits)"
                                             if v.binding_role == "demand" else
                                             f"not measured: no limiting role ({v.unjudged or v.binding_why})")))
    col = hold.get("collapse")
    t3 = f"no state flip, degraded minutes <= {DEGRADED_OK:.0%} of the window"
    if v.aggregated:
        C(Criterion("S3", "system", "window", None, t3, None, "atom_agentx_collapse", "n/a", NA_AGG))
    elif hold:
        dg = hold.get("degraded") or {}
        dsh = dg.get("share")
        # collapse is read from measured signals; clean needs every signal measured
        miss = [x + (f" ({_engine_why(v, 'pd-send-phase')})" if x == "pd-send queue" else "") for x in dg.get("missing") or []]
        # clean: the detector judged every leg, and degraded stays under the bar with each unmeasured minute counted
        cs = hold.get("collapse_state") or {}
        nmin, unm = dg.get("window_minutes") or 0, (dg.get("window_minutes") or 0) - (dg.get("measured_minutes") or 0)
        dub = (dg["minutes"] + unm) / nmin if nmin and dsh is not None else None
        state = "collapse" if col else ("degraded" if dsh is not None and dsh > DEGRADED_OK else
                                        "clean" if cs.get("state") == "no collapse" and dub is not None and dub <= DEGRADED_OK
                                        else "not judged")
        nj = [] if state != "not judged" else (
            ([f"collapse detector {cs.get('state') or 'not readable'}" + (f" ({cs['why']})" if cs.get("why") else "")]
             if cs.get("state") != "no collapse" else [])
            + ([f"degraded-minute signals not measured in {unm} of {nmin} min"] if dsh is not None and unm else []))
        C(Criterion("S3", "system", "window", None if state == "not judged" else state, t3,
                    False if state in ("collapse", "degraded") else (None if state == "not judged" else True),
                    "atom_agentx_collapse, atom_agentx_collapse_minute", "M" if state != "not judged" else "n/a",
                    "; ".join(x for x in (
                        f"collapse from minute {col['start_minute']} for {col['run_minutes']} min" if col else "",
                        (f"degraded {dg['minutes']} of {dg['window_minutes']} min ({dsh:.0%}; from minute {dg['first']}): "
                         f"decode prefix held < {DEGRADED_HIT} and pd-send queue > {DEGRADED_QUEUE_X:g}x write") if dsh else "",
                        (f"not judged: {', '.join(miss) or 'the degraded-minute signals'} not measured in any minute"
                         if dsh is None and not col else ""),
                        f"not judged: {'; '.join(nj)}" if nj and dsh is not None else "") if x)))
    else:
        C(Criterion("S3", "system", "window", None, t3, None, "atom_agentx_collapse", "n/a",
                    "not measured: the hand-off series are not readable (see the notes)"))
    s = hold.get("summary") or {}
    t4 = T4
    if v.aggregated:
        C(Criterion("S4", "system", "pd-send", None, t4, None, "atom_agentx_pdsend_stage", "n/a", NA_AGG))
    elif not s:
        C(Criterion("S4", "system", "pd-send", None, t4, None, "atom_agentx_pdsend_stage, atom_agentx_summary", "n/a",
                    f"not measured: no hand-off summary ({_engine_why(v, 'pd-send-phase')})"))
    if s and not v.aggregated:
        C(_s4(v, hold, pj, None))
    if p:
        _gate_criteria(v, C)
        _hold(v, hold)
    t = v.ttft
    t6 = "segments close to the client mean within 5%; producer queue <= prefill"
    if t:
        sg = t["segments"]
        pq, pr = sg[PQ], sg[PR]
        un = t.get("unmeasured") or {}
        # an unsplit P->D transfer stays inside the decode queue: the closure is whole without it
        gap = [k for k in un if k != "P->D transfer"]
        ok = (abs(t["closure"]) <= 0.05 and pq <= pr) if not gap else (False if pq > pr else None)
        C(Criterion("S6", "system", "TTFT", round(t["closure"], 4), t6, ok,
                    "atom_proc_counter_mean (queue times, Little), request slices", "D",
                    f"client {t['client_mean_s']:.2f} s = " + " + ".join(f"{k} {x:.2f}" if x is not None else f"{k} {un[k]}"
                                                                     for k, x in sg.items())
                    + f" = {t['sum_s']:.2f} s ({t['closure']:+.1%})"
                    + (f"; of the queue ~{t['store_load_wait_s_E']:.2f} s parked on Store loads (Little: parked / finished, E)"
                       if t.get("store_load_wait_s_E") else "")
                    + (f"; not judged: {', '.join(gap)} not measured" if gap and ok is None else "")))
    else:
        C(Criterion("S6", "system", "TTFT", None, t6, None, "atom_proc_counter_mean, request slices", "n/a",
                    v.why.get("ttft", "")))
    _client_errors(v, pj, C)
    t8 = "every node samples GPU clocks / power"
    if hold.get("clock_nodes") is not None:
        miss = [n for n in hold["nodes_all"] if n not in hold["clock_nodes"]]
        # a node whose host ran no node sampler is not recorded (M-NODE), not a failed sampler
        off = {n: st for n in miss for (f, h), st in v.coverage.items() if f == "node telemetry"
               and not st.startswith("present") and n.split("-", 1)[-1] == h.rsplit("-", 1)[-1]}
        bad = [n for n in miss if n not in off]
        C(Criterion("S8", "system", "nodes", f"{len(hold['nodes_all']) - len(miss)}/{len(hold['nodes_all'])} with gpuclk",
                    t8, False if bad else (None if off else True), "gpuclk tracks", "M",
                    "; ".join(x for x in (("missing: " + ", ".join(bad)) if bad else "",
                                          ("not judged: " + "; ".join(f"{n}: {st}" for n, st in off.items())) if off else "")
                              if x)))
    else:
        C(Criterion("S8", "system", "nodes", None, t8, None, "gpuclk tracks", "n/a",
                    "not measured: the node list is not readable (the hand-off series failed: see the notes)"))
    if v.binding_role == "demand" and v.decode:  # both sides have spare: C, not the P:D ratio (S9), is the lever
        # a side whose fill is not measured may be full: no failure on it
        gone = [x for x, ok in (("the producer's spare", v.fill["producer_spare"] is not None),
                                ("the decode seats", bool(v.fill["decode_seats"]))) if not ok]
        C(Criterion("C", "demand", "client", v.fill["concurrency"],
                    f"a side full: producer spare <= {SPARE_FULL:g} or queue > {QUEUE_FULL_X:g} x TTFT; decode seats >= "
                    f"{SEATS_FULL:g} or a D6 failure against its peers", None if gone else False,
                    "point.json conc; computed tok/s vs the full rate, TTFT split, decode running / seats, D6",
                    "n/a" if gone else "M",
                    _fill_short(v) + (f"; not judged: {' and '.join(gone)} not measured" if gone else "")))
    elif p and v.binding_role != "producer":
        spare = v.fill["producer_spare"]
        C(Criterion("S9", "system", "producer spare", None if spare is None else round(spare, 3), "<= 0.15 of its full rate",
                    None if spare is None else spare <= 0.15,
                    "computed tok/s vs the full rate (the F = 1 ceiling's per-step floor is not spare)", "M" if spare is not None else "n/a",
                    f"{v.fill['producer_spare_ceiling']:.3f} against the F = 1 ceiling {ceiling:,.0f}" if spare is not None
                    else v.ceiling["source"]))
    elif v.decode:
        miss = [d["running_why"] for d in v.decode if d["running"] is None]
        spare = None if miss else 1 - sum(d["running"] for d in v.decode) / sum(d["seats"] for d in v.decode)
        C(Criterion("S9", "system", "decode spare seats", None if spare is None else round(spare, 3), "<= 0.15 of seats",
                    None if spare is None else spare <= 0.15, "atom_v_decode_iv running / seats", "M" if spare is not None else "n/a",
                    "; ".join(miss) + ("; " if miss else "")
                    + "seats: " + "; ".join(f"{d['node']} {d['seats']} ({d['seats_source']})" for d in v.decode)))
    _complete(v)


def _sizes_text(sizes: list[int]) -> str:
    return "none (eager)" if not sizes else ",".join(map(str, sizes)) if len(sizes) <= 8 else (
        f"{','.join(map(str, sizes[:4]))},...,{sizes[-1]} ({len(sizes)})")


def _client_errors(v: Verdict, pj: dict, C) -> None:
    """S7: failed requests per request and the request-level failure lines in the window; with no records the row
    stays (M-REC), and log lines not read leave a passing error rate not judged (M-LOG)."""
    infx, t7 = pj.get("infx") or {}, f"errors <= {ERRORS_OK:.0e} per request, no transfer / receive failures"
    src = f"{pj.get('source') or 'point.json'} completed / errors, events"
    if infx.get("completed") is None:
        rec = pj.get("records_status") or _cov_status(v, "records")
        C(Criterion("S7", "system", "client", None, t7, None, src, "n/a",
                    rec if rec and rec != "present" else f"not measured: no AIPerf records for point {v.point}"))
        return
    comp, errs = infx["completed"], infx.get("errors") or 0
    ok_err = (errs / comp if comp else float(bool(errs))) <= ERRORS_OK
    events, st = pj.get("events"), pj.get("events_status") or ""
    st = "" if st == "present" else st  # pointsum: every server's log read
    ev = {k: x for k, x in (events or {}).items() if x}
    if events is None:
        miss = f"transfer events not measured ({st or 'no server log read'})"
    else:
        miss = f"transfer events of some servers not measured ({st})" if st else ""
    ok = False if not ok_err or ev else (None if miss else True)
    C(Criterion("S7", "system", "client", errs, t7, ok, src, "M",
                f"{errs} / {comp}; client errors {'pass' if ok_err else 'fail'}" + (f"; events {ev}" if ev else "")
                + (f"; {'not judged: ' if ok is None else ''}{miss}" if miss else "")))


# Every criterion keeps a row: the ids a page carries, each scope a missing row takes
EXPECTED = (("P", ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9", "P10", "P11", "P12")),
            ("D", ("D1", "D2", "D3", "D4", "D5", "D6", "D7")),
            ("S", ("S2", "S3", "S4", "S5", "S6", "S7", "S8", "S10", "S11")))


def _complete(v: Verdict) -> None:
    """The rows no input made: each with passed None and why (the producer's, the decode's, the gates' status)."""
    have = {c.id for c in v.criteria}
    p_why = v.why.get("producer") or "not measured: no producer stage intervals"
    d_why = v.why.get("decode") or "not measured: no decode step intervals"
    for kind, ids in EXPECTED:
        for i in ids:
            if i in have:
                continue
            role, scope, why = {"P": ("producer", "producer", p_why), "D": ("decode", "decode", d_why)}.get(
                kind, ("system", "window", p_why))
            if i in ("P5", "P9", "P10", "P11", "P12") and not v.aggregated:  # aggregated: not applicable (p_why)
                why = f"{NO_SPANS}; producer stage intervals: {p_why}" if i == "P5" else (
                    f"{NO_SPANS}; engine GC pauses: {v.why['engine gc']}" if i == "P9" else NO_SPANS)
            elif i in ("S3", "S4") and v.aggregated:
                why = NA_AGG
            elif i in ("S5", "S10", "S11") and not v.producer:
                why = f"{p_why}; gate seconds: {_engine_why(v, 'prefill-admission')}" if v.prefill_node else p_why
            v.criteria.append(Criterion(i, role, scope, None, "-", None, "-", "n/a", why))
    if not any(c.id in ("S9", "C") for c in v.criteria):
        why = (f"producer: {p_why}" if v.prefill_node else "") or f"decode: {d_why}"
        v.criteria.append(Criterion("S9", "system", "spare", None, "<= 0.15", None, "-", "n/a", why))
    pos = {id(c): k for k, c in enumerate(v.criteria)}  # the page's order: P, D (by node), then S as _criteria writes it
    sys_order = ("S2", "S3", "S4", "S5", "S10", "S11", "S6", "S7", "S8", "C", "S9")
    v.criteria.sort(key=lambda c: (0, int(c.id[1:]), 0) if c.id[0] == "P" else (1, 0, pos[id(c)]) if c.id[0] == "D"
                    else (2, sys_order.index(c.id) if c.id in sys_order else 99, pos[id(c)]))


def _d6(v: Verdict, n: str) -> Criterion:
    """D6 for decode node n: its step time at matched N against the run's other decodes (decode_peers) and against a
    reference of the same decode config (decode_index); fails when either judged comparison is slow."""
    pr, ix, why = v.decode_peers.get(n) or {}, v.decode_index.get(n), v.decode_ref_why.get(n)
    judged = [x for x in (pr if "index" in pr else None, ix) if x]

    def text(x: dict) -> str:
        return (f"{x['index']:.3f}, {x['excess_ms']:+.1f} ms/step wall ({x['excess_fwd_ms']:+.1f} forward) over {x['cells']} 8-row "
                f"cells, {x['matched_share']:.0%} of its steps")

    slow = f"; slow, left out: {', '.join(pr['slow_peers'])}" if "index" in pr and pr.get("slow_peers") else ""
    note = ("against the run's other decodes (" + ", ".join(pr["peers"]) + f"{slow}) at matched N: {text(pr)}" if "index" in pr
            else f"against the run's other decodes: not judged ({pr.get('why', 'no decode cells')})")
    why = why or (f"no N cell in {decode_index.MIN_N}-{decode_index.MAX_N} with >= {decode_index.MIN_INTERVALS} intervals "
                  "that the reference covers" if v.decode_ref_loaded else "no reference")
    note += f"; against the reference: {text(ix)}" if ix else f"; against the reference: not judged ({why})"
    return Criterion("D6", "decode", n, round(max(x["index"] for x in judged), 3) if judged else None,
                     f"step time at matched N <= {decode_index.SLOW_INDEX:g} x the run's other decodes (>= "
                     f"{decode_index.MIN_PEERS}) and x a reference of the same decode config", not any(x["slow"] for x in judged)
                     if judged else None, "atom.decode_bins + decode_index (within-run peers; decode-index reference when its config matches)",
                     "n/a" if not judged else "M" if min(x["matched_share"] for x in judged) >= 0.1 else "D",
                     note + f"; cells in N {decode_index.MIN_N}-{decode_index.MAX_N}: above it the step time depends on the build")


def _pacing(own: dict[int, dict], F: dict, v: Verdict) -> dict:
    """P5's pacing call on P5's inputs (each stage's busiest loop and its F): the stage with the busiest resource and
    which (host: own >= 0.8 and >= F; device: F >= 0.8, not compute when V2 flags it; else neither); {} unless every
    stage has both."""
    st = set(own) | set(F)
    if len(st) < 2 or any(s not in own or F.get(s) is None for s in st):
        return {}
    s = max(sorted(st), key=lambda x: max(own[x]["own"], F[x]))
    o, f = own[s]["own"], F[s]
    v2 = any(x["stage"] == s and x["device_not_compute"] for x in v.producer.get("stages", []))
    pacer = ("host" if o >= 0.8 and o >= f else "device time not compute (V2)" if f >= 0.8 and v2
             else "device" if f >= 0.8 else "neither")
    return {"stage": s, "pacer": pacer, "own": round(o, 4), "F": round(f, 4), "loop": own[s]["role"]}


def _try_rows(tp, module: str, queries: dict[str, str]) -> dict:
    """``queries`` after including ``module``; {"error": ...} when the module or a query fails."""
    try:
        tp.query(f"INCLUDE PERFETTO MODULE {module}")
        return {k: _rows(tp, q) for k, q in queries.items()}
    except Exception as e:  # noqa: BLE001 - one module's failure must not lose the others
        return {"error": f"{type(e).__name__}: {e}"}


def _spans_read(path: str) -> dict:
    """A spans trace in its own trace processor (_spans_query)."""
    from hostview.cli import _tp

    tp = _tp(path)
    try:
        return _spans_query(tp)
    finally:
        tp.close()


def _spans_query(tp, run_trace: bool = False) -> dict:
    """Everything the page reads from a spans trace: P5 / P9's inputs, its tracepoint notes, the hand-off's steps
    (atom.hold), the Store load threads (atom.storeload) and the PP head (atom.headreplay). ``run_trace``: the spans
    trace is the run trace (profile analyze's), whose tracepoint notes the page has read already."""
    d: dict = {}
    tp.query("INCLUDE PERFETTO MODULE atom.stages")
    d["split"] = _rows(tp, "SELECT process, role, stage, host + other_wait + gc + step_untracked AS own, steps, "
                           "step_max_ms FROM atom_pp_stage_split")
    d["gc"] = _rows(tp, "SELECT process, role, stage, gc, gen0_s, gen1_s, gen2_s, collections, threads FROM "
                        "atom_proc_gc_span WHERE stage IS NOT NULL AND role IN ('pp_head', 'pp_stage', 'runner', 'pd_send')")
    d["win"] = _rows(tp, "SELECT dur / 1e9 AS s FROM atom_window")
    d["cnt"] = _rows(tp, "SELECT count(*) AS n, sum(iif(tt.id IS NOT NULL, 1, 0)) AS thread_n FROM slice s "
                         "LEFT JOIN thread_track tt ON s.track_id = tt.id")
    d["aligned"] = _try_rows(tp, "atom.verdict", {"rows": "SELECT stage, sum(f * dt) / sum(dt) AS F, sum(dt) AS dt, "
                                                          "count(*) AS n FROM atom_v_stage_iv GROUP BY stage"}).get("rows", [])
    tv = Verdict(run="", point="", binding_role="", binding_why="", gpu_bound="", first_fail=None)
    if not run_trace:
        _tp_read(tp, tv, "spans trace")
    d["tp"], d["tp_notes"] = tv.tp, tv.notes
    d["hold"] = _try_rows(tp, "atom.hold", {
        "status": "SELECT * FROM atom_hold_status", "split": "SELECT * FROM atom_hold_split",
        "path": "SELECT * FROM atom_hold_path", "phase": "SELECT * FROM atom_hold_gauge_phase"})
    d["pdsend"] = _try_rows(tp, "atom.pdsend", {  # S4's third source for queue vs write
        "summary": "SELECT process, stage, sends, queue_mean_ms, queue_p90_ms, queued_sends, xfer_mean_ms, "
                   "xfer_p90_ms, role, queue_source FROM atom_pd_send_summary ORDER BY stage"})
    d["storeload"] = _try_rows(tp, "atom.storeload", {
        "status": "SELECT * FROM atom_storeload_status", "busy": "SELECT * FROM atom_storeload_busy"})
    d["decode"] = _try_rows(tp, "atom.stages", {
        "split": "SELECT * FROM atom_loop_split WHERE role IN ('engine_core', 'runner') AND stage IS NULL",
        "parts": "SELECT utid, name, class, class_share, host_share FROM atom_loop_parts WHERE role = 'engine_core' "
                 "AND stage IS NULL"})
    d["head"] = _try_rows(tp, "atom.headreplay", {
        "status": "SELECT * FROM atom_head_replay_status", "share": "SELECT * FROM atom_head_share",
        "carry": "SELECT * FROM atom_head_carry",
        "by_span": "SELECT * FROM atom_head_share_by_span ORDER BY share_s DESC LIMIT 3",
        "gil": "SELECT * FROM atom_head_gil", "gil_thread": "SELECT * FROM atom_head_gil_thread LIMIT 3",
        "blocks": "SELECT * FROM atom_head_blocks WHERE caller = '(all)'",
        "blocks_minute": "SELECT * FROM atom_head_blocks_minute ORDER BY minute"})
    return d


def _spans(d: dict, v: Verdict) -> None:
    """P5 (host pacing) and P9 (GC) from a spans trace (export-run of a run with the hook; its window is the detail cut).
    P5: per stage the busiest loop's own host work (the PP head's main thread on stage 0, the runner, a stage
    EngineCore) against its device compute F over the same window (the spans trace's own engine intervals; the
    whole window's F only when it has none). P9: GC per producer process (any thread's collection stops the process
    under the GIL); loop spans without a GC slice read 0. Without loop spans P5 / P9 are not measured, with the reason.
    Then the hand-off's steps (the hold's split), the Store load threads (S10) and the PP head (P10-P12)."""
    split, gc, win, cnt, aligned = d["split"], d["gc"], d["win"], d["cnt"], d["aligned"]
    if not v.tp and d.get("tp"):
        v.tp = d["tp"]
    v.notes += d.get("tp_notes") or []
    ws = f"{win[0]['s']:.0f} s detail window" if win else "detail window"
    why = (f"not measured: the spans trace has {cnt[0]['n'] or 0:,} slices, {cnt[0]['thread_n'] or 0:,} on threads"
           " (a partial export, or one without the hook's spans)") if cnt else "not measured: no slices"
    if aligned:
        F = {r["stage"]: r["F"] for r in aligned}
        fsrc = f"F over the same window ({aligned[0]['n']} engine intervals, {aligned[0]['dt']:.0f} s)"
    elif v.producer:
        F = {s["stage"]: s["F"] for s in v.producer.get("stages", [])}
        fsrc = "F over the whole window (the spans trace has no engine intervals: windows not aligned)"
        if v.producer.get("F_upper"):
            fsrc += f"; {F_UPPER}: an upper bound"
    else:  # no stage device compute: a stage busy on the host cannot be read against it
        F, fsrc = {}, f"F not measured ({v.why.get('producer')})"
    v.criteria = [c for c in v.criteria if c.id not in ("P5", "P9", "P10", "P11", "P12")]
    own: dict[int, dict] = {}
    for r in split:
        if r["own"] is not None and (r["stage"] not in own or r["own"] > own[r["stage"]]["own"]):
            own[r["stage"]] = r
    if own:
        upper = not aligned and bool(v.producer.get("F_upper"))  # own < an upper bound of F does not clear a stage
        paced = [s for s, r in own.items() if r["own"] >= 0.8 and F.get(s) is not None and r["own"] >= F[s]]
        unread = [s for s, r in own.items() if r["own"] >= 0.8 and (F.get(s) is None or upper and r["own"] < F[s])]
        top = max(own.values(), key=lambda r: r["own"])
        v.pace = {} if upper else _pacing(own, F, v)
        v.criteria.append(Criterion(
            "P5", "producer", f"stage {top['stage']}", round(top["own"], 4),
            "no stage host-paced (its busiest loop's own host work >= 0.8 and >= its device compute)",
            False if paced else (None if unread else True),
            f"atom_pp_stage_split ({ws}; head, stage EngineCore and runner loops) vs {fsrc}", "M",
            "; ".join(f"stage {s} {r['role']} own {r['own']:.2f} vs F "
                      + ("not measured" if F.get(s) is None else f"{F[s]:.2f}") for s, r in sorted(own.items()))
            + (f"; paced by stage {v.pace['stage']} ({v.pace['pacer']})" if v.pace else "")
            + "; staging-gate waits count as waiting for the GPU"
            + (f"; not judged: F {'an upper bound' if upper else 'not measured'} on stage "
               f"{', '.join(map(str, sorted(unread)))} ({v.producer['F_source'] if upper else v.why.get('producer') or 'no engine interval of it'})"
               if unread and not paced else "")))
    else:
        v.criteria.append(Criterion("P5", "producer", "all stages", None, "no stage host-paced", None,
                                    f"atom_pp_stage_split ({ws})", "n/a", why))
    if gc:
        g = gc[0]
        over = [r for r in gc if r["gc"] > 0.005]
        v.criteria.append(Criterion(
            "P9", "producer", g["process"], round(g["gc"], 4), "GC <= 0.005 of each process's wall", g["gc"] <= 0.005,
            f"atom_proc_gc_span ({ws}; gc.gen* slices of every thread)", "M",
            f"worst {g['process']}: gen0 {g['gen0_s']:.2f} s, gen1 {g['gen1_s']:.2f} s, gen2 {g['gen2_s']:.2f} s, "
            f"{g['collections']} collections on {g['threads']} threads; over 0.5%: "
            + (", ".join(f"{r['process']} {r['gc']:.2%}" for r in over[:8]) or "none")
            + (f" (+{len(over) - 8} more)" if len(over) > 8 else "") + f"; {len(gc)} processes collected"))
    elif split:  # loop spans recorded, no collection in the window
        v.criteria.append(Criterion("P9", "producer", "processes", 0.0, "GC <= 0.005 of each process's wall", True,
                                    f"atom_proc_gc_span ({ws}; gc.gen* slices of every thread)", "M",
                                    f"no GC slice on a producer process; {len(split)} loop threads have spans"))
    else:
        v.criteria.append(Criterion("P9", "producer", "processes", None, "GC <= 0.005 of each process's wall", None,
                                    f"atom_proc_gc_span ({ws})", "n/a", why.replace("not measured", "not measured (no GC slices)")))
    _hold_spans(d.get("hold") or {}, v, ws)
    sl = d.get("storeload") or {}
    allst = [r for r in sl.get("busy") or [] if r["stage"] is None and r["threads"]]
    if allst:
        b = {**allst[0], "stages": sum(r["stage"] is not None for r in sl["busy"])}
        v.storeload["busy"] = b
        for c in v.criteria:
            if c.id == "S10":
                c.note = f"{c.note}; {_storeload_busy_text(b)}"
    v.storeload["spans_status"] = sl.get("status") or sl.get("error")
    _head_criteria(d.get("head") or {}, v, ws)
    if v.aggregated:  # no producer: its host pacing, GC and PP head rows do not apply, whatever the spans hold
        v.pace = {}
        for c in v.criteria:
            if c.id in ("P5", "P9", "P10", "P11", "P12"):
                c.scope, c.value, c.target, c.passed, c.source, c.confidence = "producer", None, "-", None, "-", "n/a"
                c.note = _producer_why(v)
    pos = {id(c): i for i, c in enumerate(v.criteria)}
    v.criteria.sort(key=lambda c: (0, int(c.id[1:])) if c.role == "producer" else (1, pos[id(c)]))


def _decode_spans(d: dict, v: Verdict) -> None:
    """D4 from decode spans: the step (its EngineCore), the TP workers' wait for the GPU and for the next step (the host
    gap: rpc.dequeue.wait), the EngineCore's own host phases (its workers wait meanwhile, the GPU is not fed); per step,
    over the spans trace's window. A decode without spans keeps D4 from the engine metrics."""
    rows, win = (d.get("decode") or {}).get("split") or [], d["win"][0]["s"] if d.get("win") else None
    ws = f"{win:.0f} s detail window" if win else "detail window"
    for x in v.decode:
        ec = next((r for r in rows if r["node"] == x["node"] and r["role"] == "engine_core" and r["steps"]), None)
        wk = [r for r in rows if r["node"] == x["node"] and r["role"] == "runner"]
        c = next((c for c in v.criteria if c.id == "D4" and c.scope == x["node"]), None)
        if not (ec and wk and win and c):
            continue
        per = win * 1e3 / ec["steps"]  # a share of the window -> ms per step
        m = {k: sum(r[k] for r in wk) / len(wk) for k in ("compute_wait", "idle", "host", "step_untracked")}
        ph = sorted(((r["name"], r["host_share"] + (r["class_share"] if r["class"] in ("host", "step", "gc") else 0.0))
                     for r in (d.get("decode") or {}).get("parts") or [] if r["utid"] == ec["utid"]), key=lambda t: -t[1])
        hs = x["host_split"] = {
            "step_ms": ec["step_mean_ms"], "steps": ec["steps"], "workers": len(wk), "gpu_wait_ms": m["compute_wait"] * per,
            "wait_next_ms": m["idle"] * per, "worker_host_ms": (m["host"] + m["step_untracked"]) * per,
            "ec_host_ms": (ec["host"] + ec["step_untracked"] + ec["gc"]) * per, "ec_phases": [(n, sh * per) for n, sh in ph[:4]]}
        share = hs["wait_next_ms"] / hs["step_ms"]
        c.value, c.passed, c.confidence = round(share, 4), share <= DECODE_HOST_GAP_OK, "M"
        c.target = f"TP workers' wait for the next step (the host gap) <= {DECODE_HOST_GAP_OK:g} of the step"
        c.source = f"atom_loop_split, atom_loop_parts ({ws}; the decode's EngineCore and {len(wk)} TP workers' spans)"
        c.note = (f"step {hs['step_ms']:.1f} ms (EngineCore, {ec['steps']:,} steps); TP workers a step: GPU wait "
                  f"{hs['gpu_wait_ms']:.1f} ms, own host {hs['worker_host_ms']:.1f}, wait for the next step {hs['wait_next_ms']:.1f} "
                  f"(the host gap); EngineCore host {hs['ec_host_ms']:.1f} ms a step ("
                  + ", ".join(f"{n} {ms:.1f}" for n, ms in hs["ec_phases"]) + "), its workers waiting meanwhile (not overlapped "
                  + (f"by the GPU); engine metrics: wall - forward {x['gap_ms']:.2f} ms, so the GPU idles at most "
                     f"{min(hs['wait_next_ms'], x['gap_ms']):.2f} ms of it" if x["gap_ms"] is not None else
                     f"by the GPU); engine metrics: wall - forward {x['fwd_why']}"))
        if x["device_not_compute"]:  # V2 stands: the split shown, D4 not judged
            c.passed = None
            c.note += f"; not judged: forward share {x['fwd_share']:.3f} vs GPU busy {x['busy_pct']:.1f}% (V2)"


def _hold_spans(h: dict, v: Verdict, ws: str) -> None:
    """The hold's steps from spans (atom.hold): replace the hold's unsplit rest with the measured steps and the residual."""
    if not v.hold:
        return
    st = {r["part"]: r for r in h.get("status") or []}
    ph = (h.get("phase") or [None])[0]
    if ph and ph.get("pushes"):
        v.hold["gauge_phase"] = ph
        for r in v.hold["rows"]:
            if r["part"].startswith("held per finished request: Little on the gauge"):
                r["part"] += (f"; measured ({ws}): {ph['push_within_20ms']:.0%} of the pushes within 20 ms of a collect vs "
                              f"{ph['random_within_20ms']:.0%} of random instants")
    hs = st.get("hand-off steps (spans)") or {}
    if hs.get("status") != "measured":
        v.hold["split_status"] = (hs.get("reason") or h.get("error") or "no hand-off spans") if hs or h else "not read"
        return
    v.hold["rows"] = [r for r in v.hold["rows"] if not r["part"].startswith("rest:")]
    v.hold["path"] = h.get("path") or []
    for r in h.get("split") or []:
        note = r["note"] or ""
        if r["ord"] < 10 or (r["ms"] is None and not note.startswith("not measured")):  # totals: the page's own rows
            continue
        conf = "n/a" if r["ms"] is None else "E" if "(E)" in note else "M" if "(M)" in note else "D"
        node = f"{r['node']}: " if r["node"] and len(v.hold["path"]) > 1 else ""
        src = r["source"].replace("profiling window", ws)
        v.hold["rows"].append({"part": f"{node}{r['part'].strip()} ({src}" + (f"; {note})" if note else ")"),
                               "s": None if r["ms"] is None else r["ms"] / 1e3, "confidence": conf})


def _head_criteria(h: dict, v: Verdict, ws: str) -> None:
    """P10-P12 from atom.headreplay (spans trace): the PP head holding the stage-0 GPU, its GIL contention, its block
    accounting; each not measured with the module's reason."""
    st = {r["item"]: r for r in h.get("status") or []}
    err = h.get("error")

    def why(item: str) -> str:
        r = st.get(item) or {}
        return f"not measured: {r.get('detail') or err or 'no head spans'}"

    C = v.criteria.append
    sh = (h.get("share") or [None])[0]
    src = f"atom.headreplay ({ws}; the stage-0 GPU timeline replayed per forward)"
    tgt = f"PP head holds the stage-0 GPU idle < {HEAD_SHARE_OK:g} pts of its wall"
    if sh:
        b = v.producer.get("binding_stage")
        cr = next((r for r in h.get("carry") or [] if r["stage"] == b), None)
        top = "; ".join(f"{r['phase']} {r['span']} {r['of_share']:.0%}" for r in h.get("by_span") or [])
        judged = sh.get("quality") == "ok"
        m, up, cg = sh["head_share_anchored_pts"] or 0.0, sh["head_share_pts"], sh["capped_gaps5"] or 0
        ok = (True if up < HEAD_SHARE_OK else False if m >= HEAD_SHARE_OK else None) if judged else None
        sc = sh["head_share_scaled_pts"]  # needs stage 0's compute share per engine interval
        scaled = (f"{sc:.2f}" if sc is not None else
                  "not measured (no engine interval with stage 0's compute share and a replayed idle)")
        carry = (f"carried to stage {b} (the verdict's binding stage) ~{cr['pts_lo'] or 0:.2f}-{cr['pts_hi'] or 0:.2f} pts "
                 f"(c 0.5-0.7, an estimate; floor R {cr['floor_r'] or 0:.4f}: {cr['floor_source']})" if cr
                 else f"no carry to stage {b}: none of its engine intervals is inside the replay" if b is not None
                 else f"carry not measured: no binding stage ({v.why.get('producer')})")
        C(Criterion("P10", "producer", "stage 0", round(m, 2) if judged else None, tgt, ok, src, "M" if judged else "n/a",
                    ("" if judged else f"not judged: {sh['quality_why']}; ")
                    + f"anchored gaps {m:.2f} pts ({sh['anchored_gaps5']} of {sh['gaps5']} gaps > 5 ms start at an exact "
                    f"anchor, M); all gaps {up:.2f} pts (an upper bound, E: {sh['gaps5'] - sh['anchored_gaps5'] - cg} start at "
                    f"a modelled GPU end, {cg} at an upper-bound anchor; scaled to the engine's idle "
                    f"{scaled}); {carry}; stage-0 gaps > 5 ms "
                    f"{sh['gaps5']} ({sh['gaps5_s']:.1f} s): downstream {sh['downstream'] or 0:.0%}, runner host "
                    f"{sh['runner_host'] or 0:.0%}, waiting for the head {sh['waits_head'] or 0:.0%}; the head busy in: "
                    f"{top or '-'}; inside the binding stage's upstream wait (P4's floor, the gates): not additive to them"
                    + ("" if not judged or ok is not None else "; the upper bound straddles the target: not decided")))
        v.head["share"], v.head["carry"] = sh, cr
    else:
        C(Criterion("P10", "producer", "stage 0", None, tgt, None, src, "n/a", why("head share")))
    gil = {r["cls"]: r for r in h.get("gil") or []}
    off, on = gil.get("busy, off-CPU"), gil.get("busy, on-CPU")
    tgt = (f"head main thread busy off-CPU < {HEAD_GIL_OFF:g} of its samples, or another head thread on CPU < "
           f"{HEAD_GIL_EXCESS:g} above the base rate")
    if off and on:
        ex = (off["other_on_cpu"] or 0) - (on["other_on_cpu"] or 0)
        grp = ", ".join(f"{r['grp']} {r['at_busy_off_threads']:.2f}" for r in h.get("gil_thread") or [])
        C(Criterion("P11", "producer", "PP head", round(off["of_main"], 3), tgt,
                    off["of_main"] < HEAD_GIL_OFF or ex < HEAD_GIL_EXCESS,
                    f"atom.headreplay atom_head_gil ({ws}; stack samples, threads of the head process)", "M",
                    f"busy off-CPU {off['of_main']:.1%} of the main thread's samples ({off['s']:.1f} s), another head thread on "
                    f"CPU within 5 ms {off['other_on_cpu'] or 0:.0%} of that time vs {on['other_on_cpu'] or 0:.0%} when on CPU "
                    f"(excess {ex:+.2f}); threads on CPU then (summed over a group): {grp or '-'}; its cost to the "
                    "pipeline is inside P10's head share"))
        v.head["gil"] = {"off": off, "on": on, "threads": h.get("gil_thread") or []}
    else:
        C(Criterion("P11", "producer", "PP head", None, tgt, None, "atom.headreplay atom_head_gil", "n/a",
                    why("GIL overlap")))
    bl = {r["scope"]: r for r in h.get("blocks") or [] if r["kind"] == "(all)"}
    b = bl.get("full window") or bl.get("profiling window")
    tgt = f"block accounting < {HEAD_BLOCKS_OK:g} of the head main thread's wall"
    if b:
        kinds = {r["kind"]: r for r in h.get("blocks") or [] if r["scope"] == b["scope"] and r["kind"] != "(all)"}
        mins = [r for r in h.get("blocks_minute") or [] if r["blocks_ms"] is not None]
        grow = ""
        if len(mins) >= 20:
            a, z = mins[:10], mins[-10:]
            grow = (f"; {sum(r['blocks_ms'] for r in a) / 10:.0f} ms/pass in the first 10 minutes vs "
                    f"{sum(r['blocks_ms'] for r in z) / 10:.0f} in the last 10")
        C(Criterion("P12", "producer", "PP head", round(b["of_wall"], 3), tgt, b["of_wall"] < HEAD_BLOCKS_OK,
                    f"atom.headreplay atom_head_blocks ({b['scope']}; admit.allocate, schedule.publish_store_hit, poll.free "
                    "self time by caller)", "M",
                    f"{b['ms_per_pass'] or 0:.1f} ms a pass ({b['passes'] or 0:,} passes): "
                    + ", ".join(f"{k} {r['ms_per_pass'] or 0:.1f}" for k, r in sorted(kinds.items())) + grow
                    + "; its cost to the pipeline is inside P10's head share"))
        v.head["blocks"] = b
    else:
        C(Criterion("P12", "producer", "PP head", None, tgt, None, "atom.headreplay atom_head_blocks", "n/a",
                    why("block accounting (profiling window)")))
    v.head["status"] = h.get("status") or err


N_FULL = 0.9  # spec D7 target: N >= this x seats (or the TPOT bound first)


def _n_full(d: dict) -> float:
    return N_FULL * d["seats"]


# Criterion -> register topics (rows whose text matches are levers too: an id named in a row).
LEVER_TOPIC = {"P2": ("层划分", "切层", "不均"), "D6": ("慢节点",), "P7": ("慢节点",), "S8": ("gpuclk", "慢节点"),
               "S7": ("路由", "GoAway"), "S3": ("交接塌陷",), "S4": ("交接塌陷", "pd-send", "P->D"), "D5": ("交接塌陷",),
               "V1": ("KFD",)}  # not 驱逐 alone: S7 uses it for the decode prefix cache
LEVER_FIXED = {"S8": "measurement: the node sampler (gpuclk) on every host", "S9": "topology (P:D ratio)",
               "C": "raise C (a concurrency sweep)", "P8": "draft window reuse; Store retention",
               "S2": "measurement: per-step spans of the producer and decode (--spans)"}


def _gains(v: Verdict, pj: dict, ceiling: float) -> None:
    """Estimated tok/s/GPU if each failing criterion passed (E): the limiting role's step or seat model;
    upper bounds where the criterion's own value is one. None where no model applies."""
    tok = (pj.get("infx") or {}).get("tok_s_gpu")
    if not tok:
        return
    p = v.producer
    fb = p["stages"][p["binding_stage"]]["F"] if p else None
    prod = v.binding_role == "producer"

    def stage_gain(share: float) -> float:  # the binding stage computes through `share` more of its wall
        return tok * share / fb if fb else 0.0

    dec = {d["node"]: d for d in v.decode}
    # each role's GPUs from its servers' launch argv (tp x pp x dp); None when a server's is not known
    gpus_p = (v.launch.get(v.prefill_node) or {}).get("gpus") if p else 0
    gd = [(v.launch.get(d["node"]) or {}).get("gpus") for d in v.decode]
    gpus_d = None if None in gd else sum(gd)
    for c in v.criteria:
        if c.passed is not False:
            continue
        g, why = None, ""
        if c.id == "P1" and prod:
            g, why = stage_gain(0.95 - fb), "binding stage F to 0.95"
        elif c.id == "P2" and prod:  # in full, not an upper bound: a rebalanced layer split realized 0.87 of the model
            g, why = tok * (p["step_ratio"] - 1), (f"balanced step (x{p['step_ratio']:.3f}), counted in full: a measured rebalance "
                                                   "realized 0.87 of this model")
        elif c.id == "P3" and prod and p["partial_step_fixed"]:
            g, why = stage_gain(p["partial_step_fixed"]), "partial-step fixed cost removed"
        elif c.id == "P4" and prod:
            g = stage_gain(float(c.value))
            why = ("the per-step floor removed, upper bound (its cause is not split)" if p.get("floor_split")
                   else "named non-compute on the binding stage removed")
        elif c.id == "P6" and prod:
            sw = p["stages"][p["binding_stage"]]["side_work"] or 0.0
            g, why = stage_gain(sw), "binding stage's side work, upper bound (its slowdown of the forward is kernel-level)"
        elif c.id in ("S5", "S10") and prod:
            g = stage_gain(float(c.value))
            why = ("the gates' loss below the floor removed" if c.id == "S5" else "Store-load seats' loss below the floor removed")
        elif c.id == "S11" and v.binding_role in ("producer", "handoff") and c.value is not None:
            hk = p.get("handoff") or {}
            g = stage_gain(float(c.value))
            c.gain_max = stage_gain(hk["upper"]) if hk.get("upper") is not None else None
            hi = stage_gain(hk["excess_vs_floor"] * (hk.get("marginal_share") or 0.0)) if hk.get("excess_vs_floor") is not None else None
            why = ("the kv gate's excess over the other gates x the hand-off's marginal KV share"
                   + (f"; {hi:,.0f} against the floor" if hi is not None else "")
                   + (f"; upper bound {c.gain_max:,.0f} (kv F -> 1, all of it the hand-off's)" if c.gain_max is not None else ""))
        elif c.id == "S4" and v.binding_role in ("producer", "handoff") and v.hold.get("total_s"):
            s11 = next((x for x in v.criteria if x.id == "S11" and x.value is not None), None)
            pd = next((r["s"] for r in v.hold["rows"] if r["part"].startswith("pd-send queue")), None)
            if s11 and pd is not None:
                g = stage_gain(float(s11.value)) * min(1.0, pd / v.hold["total_s"])
                why = (f"S11's gain x the pd-send part of the hold ({pd * 1e3:.0f} of {v.hold['total_s'] * 1e3:.0f} ms "
                       "per finished request), E: counts half in the ranking, as S11")
        elif c.id == "P7" and prod and c.value is not None and float(c.value) > 1.03:
            g, why = tok * (float(c.value) - 1), "binding stages at the reference's per-token time"
        elif c.id == "P9" and prod:
            pc = v.pace.get("pacer")
            if pc == "device" or (pc and pc.startswith("device time")):
                g, why = 0.0, f"no wall-time gain: stage {v.pace['stage']}'s device paces the pipeline (spans trace)"
            else:
                g, why = stage_gain(float(c.value)), ("GC of the worst process removed, upper bound"
                                                      + ("" if pc else " (pacing not judged)"))
        elif c.id == "P10" and prod and v.head.get("carry"):
            cr = v.head["carry"]
            g = stage_gain((cr["pts_lo"] or 0.0) / 100)
            c.gain_max = stage_gain((cr["pts_hi"] or 0.0) / 100)
            why = (f"the head's carry to stage {cr['stage']}'s upstream wait removed (c 0.5; {c.gain_max:,.0f} at c 0.7), "
                   "E: a cause inside P4's floor and the gates' loss, not additive to them")
        elif c.id == "P8" and prod and c.value is not None and float(c.value) < 1 and p.get("avoidable"):
            x, rb = float(c.value), p["avoidable"]["rebuild"]
            g = tok * x / (1 - x)
            c.gain_upper = g - tok * rb / (1 - rb)  # the big prefix losses' part only
            why = (f"avoidable compute freed: the rebuild's {tok * rb / (1 - rb):,.0f} measured, counted in full as P4's is, "
                   f"the big prefix losses' {c.gain_upper:,.0f} an upper bound (counts half in the ranking)")
        elif c.id in ("D1", "D3", "D4", "D5", "D6", "D7") and c.scope in dec and v.binding_role in ("decode", "handoff"):
            d = dec[c.scope]
            share_nodes = 1 / len(dec)
            if c.id == "D1" and d["busy_pct"]:
                g, why = tok * share_nodes * (100 / d["busy_pct"] - 1), "GPU idle removed on this node"
            elif c.id == "D3" and d["pad_share_E"]:
                g, why = tok * share_nodes * (1 / (1 - d["pad_share_E"]) - 1), "padding removed, upper bound"
            elif c.id == "D6" and (x := next((x for x in (v.decode_peers.get(c.scope), v.decode_index.get(c.scope))
                                              if x and x.get("slow")), None)):
                ex = x["excess_ms"]
                g = tok * share_nodes * (ex / max(d["wall_ms"] - ex, 1e-9))
                why = "the node at its peers' step time" if "peers" in x else "the node at the reference's step time"
            elif c.id == "D4" and d.get("host_split") and d["gap_ms"] is not None:
                hg = min(d["host_split"]["wait_next_ms"], d["gap_ms"])
                g = tok * share_nodes * (hg / max(d["wall_ms"] - hg, 1e-9))
                why = "the host gap hidden behind the forward, at most the non-forward gap: upper bound"
            elif c.id == "D5" and d["parked_share"]:
                g, why = tok * share_nodes * d["parked_share"], "parked seats running"
            elif c.id == "D7" and v.binding_role == "decode" and d["beta_ms_per_row"] and d["N"] and d["N"] < (nf := _n_full(d)):
                # one node's retention caps the concurrency every node gets: the whole decode tier gains
                wall_t = d["wall_ms"] + d["beta_ms_per_row"] * (nf - d["N"])
                g = tok * ((nf / wall_t) / (d["N"] / d["wall_ms"]) - 1)
                why = f"every decode N {d['N']:.0f} -> {nf:.0f} at the run's fwd-vs-N slope (TPOT bound not modeled)"
        elif c.id == "S9" and p and v.decode and (gpus_p is None or gpus_d is None):
            why = "the producer's and the decodes' GPUs not known (no launch argv for a server): not quantified"
        elif c.id == "S9" and p and v.decode:
            if v.binding_role != "producer":
                g = tok * gpus_p / (gpus_p + gpus_d) * float(c.value)
                why = f"the producer's spare GPU share given to the limiting role ({gpus_p} producer, {gpus_d} decode GPUs)"
            else:
                eff = []
                for d in v.decode:
                    if d["beta_ms_per_row"] and d["N"]:
                        wall_t = d["wall_ms"] + d["beta_ms_per_row"] * (_n_full(d) - d["N"])
                        eff.append(1 - (d["N"] / d["wall_ms"]) / (_n_full(d) / wall_t))
                if eff:
                    g = tok * gpus_d / (gpus_p + gpus_d) * sum(eff) / len(eff)
                    why = (f"decode GPUs at full seats, upper bound (TPOT bound not modeled; {gpus_p} producer, "
                           f"{gpus_d} decode GPUs)")
        elif c.id in ("S2", "S8"):
            g, why = 0.0, "a measurement gap, no throughput of its own"
        elif c.id == "C" and v.fill.get("fills_first"):  # the loop scales with C until its first side is full
            h, k = v.fill["headroom"], v.fill["fills_first"]
            g = tok * (h[k] - 1)
            why = (f"C raised until the {k} fills (x{h[k]:.3f}: " + ("producer at its full rate" if k == "producer" else
                                                                    f"decode N to {N_FULL:g} x seats at the run's fwd-vs-N slope")
                   + "".join(f"; the {o} x{x:.3f}" for o, x in h.items() if o != k and x)
                   + "), upper bound: TTFT / TPOT bounds not modeled")
        c.gain_tok_s_gpu, c.gain_basis = (None if g is None else max(0.0, g)), why


def _levers(v: Verdict, register: str | None) -> None:
    if not register or not Path(register).is_file():
        return
    rows = [ln for ln in Path(register).read_text(errors="replace").splitlines() if re.match(r"\| S\d+ \|", ln)]
    for c in v.criteria:
        if c.passed is not False:
            continue
        if c.id in LEVER_FIXED:
            c.lever = LEVER_FIXED[c.id]
            continue
        hit = []
        for ln in rows:
            cells = ln.split("|")
            rid, text = cells[1].strip(), "|".join(cells[2:])
            if c.id != "V1" and any(t in text for t in LEVER_TOPIC["V1"]):
                continue  # a KFD eviction row is V1's (the point is invalid), no other criterion's lever
            named = re.search(rf"(?<![A-Za-z0-9]){c.id}(?![0-9])", text) and ("判据" in text or "不过" in text)
            topic = any(t in text for t in LEVER_TOPIC.get(c.id, ()))
            if named or topic:
                hit.append(rid)
        c.lever = ", ".join(dict.fromkeys(hit))


def _status(c: Criterion) -> str:
    """pass / FAIL; else 'not judged' when its note says why (device time not compute: V2; too few cells, ...), 'not
    decided' when it has a value whose bound straddles the target, else 'not measured'."""
    if c.passed is not None:
        return "pass" if c.passed else "FAIL"
    return "not judged" if "not judged" in c.note else "not measured" if c.value is None else "not decided"


def _fail_label(c: Criterion, long: bool = False) -> str:
    e = " (E)" if c.confidence == "E" else ""
    gain = "" if c.gain_tok_s_gpu is None else f" ~+{c.gain_tok_s_gpu:,.0f} tok/s/GPU"
    lever = f" [lever {c.lever}]" if c.lever else ""
    if long:
        return f"{c.id}{e} {c.scope}: {c.value} (target {c.target}){gain}{lever}"
    return f"{c.id}{e}{gain}{lever}"


def _rank_key(c: Criterion) -> float:
    """By estimated gain; an E / upper-bound criterion counts half, so a measured one of comparable gain ranks first."""
    if c.gain_tok_s_gpu is None:
        return -1.0
    if c.gain_upper:  # only that part of the gain is an upper bound
        return c.gain_tok_s_gpu - 0.5 * c.gain_upper
    half = c.confidence == "E" or "upper bound" in c.gain_basis or "counts half" in c.gain_basis
    return c.gain_tok_s_gpu * (0.5 if half else 1.0)


def _judge(v: Verdict) -> None:
    """The limiting role's criteria (1a / 1b) then the system's (1c) decide; hand-off: S3, S4, S5, D5, D7 first; demand: C
    first, no P / D. Kernel-level items and V1 / V2 not recorded never decide; an invalid point (V1) ranks nothing."""
    if v.binding_role == "handoff":
        order = ["S3", "S11", "S4", "S5", "S10", "D5", "D7"]
        relevant = sorted((c for c in v.criteria if c.id in order), key=lambda c: order.index(c.id))
        relevant += [c for c in v.criteria if c.role == "system" and c.id not in order]
    elif v.binding_role == "demand":
        relevant = [c for c in v.criteria if c.role in ("demand", "system")]
    else:
        prefix = "P" if v.binding_role == "producer" else "D"
        relevant = [c for c in v.criteria if c.id.startswith(prefix)] + [c for c in v.criteria if c.role == "system"]
    kernel = {"D2"}
    flags = ("V3", "V4")  # validity flags: confounds of the point, never levers
    v.flags = [f"{c.id} {c.note}" for c in v.criteria if c.id in flags and c.passed is False]
    relevant = [c for c in relevant if c.id not in flags]
    # S9 (the non-limiting role's spare, i.e. the P:D ratio) is a topology lever: listed apart (spec 1.0)
    v.structural = [c for c in relevant if c.passed is False and c.id == "S9"]
    fails = sorted((c for c in relevant if c.passed is False and c.id != "S9"), key=_rank_key, reverse=True)
    fails.sort(key=lambda c: c.id != "C")  # demand: the client limits, whatever the others' gains
    seen: dict[str, Criterion] = {}
    for c in fails:  # one entry per id: its largest-gain scope
        seen.setdefault(c.id, c)
    v.ranked = list(seen.values())
    v.failing = [_fail_label(c) for c in v.ranked]
    if fails or v.structural:
        v.gpu_bound = "no"
        v.first_fail = _fail_label(fails[0], long=True) if fails else None
    elif any(c.passed is None and c.id not in kernel and c.id not in ("V1", "V2")
             and not c.note.startswith("not applicable") for c in relevant):
        v.gpu_bound, v.first_fail = "undetermined", None
    else:
        v.gpu_bound, v.first_fail = "yes", None
    if v.invalid:
        v.gpu_bound, v.first_fail, v.ranked, v.failing, v.structural = "invalid", None, [], [], []
    elif v.unjudged:  # failing criteria stay listed, unranked: no gain model on device time that is not compute
        v.gpu_bound, v.first_fail = "undetermined", None


def _handoff_losses(v: Verdict, tok_s_gpu: float | None) -> None:
    """The hand-off's own losses: its part of the kv gate on the binding stage (S11) and the decodes' parked loads."""
    s11 = next((c for c in v.criteria if c.id == "S11" and c.value is not None), None)
    p = v.producer
    if s11 and p:
        fb = p["stages"][p["binding_stage"]]["F"]
        v.losses.append(Loss("kv gate excess held by the hand-off (S11)", "handoff", s11.scope, "wall", float(s11.value),
                             tok_s_gpu * float(s11.value) / fb if tok_s_gpu and v.binding_role in ("producer", "handoff") else None,
                             "serving (P->D hand-off release)", "atom_v_feed_seg, kv blocks held by finished requests", "E"))
    for d in v.decode:
        if d["parked_share"]:
            v.losses.append(Loss("parked P->D loads (share of resident seats)", "handoff", d["node"], "seats", d["parked_share"],
                                 None, "serving (P->D transfer)", "waiting_kv", "M"))


def _decode_losses(v: Verdict, tok_s_gpu: float | None) -> None:
    for d in v.decode:
        for name, share, conf, src in (("non-forward gap, upper bound (draft + sampling GPU time is compute)", d["gap_share"], "E",
                                         "wall - target forward"),
                                        ("graph padding (upper bound)", d["pad_share_E"], "E", "the next capture size - N"),
                                        ("GPU idle (host-caused upper bound)", None if d["busy_pct"] is None else 1 - d["busy_pct"] / 100, "M", "busy %"),
                                        ("parked P->D loads (share of resident seats)", d["parked_share"], "M", "waiting_kv")):
            if share is None:
                continue
            dt = (tok_s_gpu * (1 / (1 - share) - 1)
                  if tok_s_gpu and v.binding_role == "decode" and "seats" not in name and share < 1 else None)
            v.losses.append(Loss(name, "decode", d["node"], "wall" if "seats" not in name else "seats", share, dt,
                                 "serving", src, conf))
        if d["seats_used"] is not None:  # an absent running gauge: no seat loss (S9 says why)
            v.losses.append(Loss("empty seats", "decode", d["node"], "seats", 1 - d["seats_used"], None,
                                 "serving (KV retention / P:D)", f"running / {d['seats']} ({d['seats_source']})", "M",
                                 f"N {d['N']:.1f}" if d["N"] is not None else "N not measured"))


def _reprice_padding(v: Verdict) -> None:
    """A slow decode node steepens the run's own forward-vs-N slope (over 1.5x the reference build's):
    padding is then priced at the reference build's slope, and the page says so; only on a node of the reference's
    decode config (another verify width has another slope)."""
    rb = v.decode_ref_beta
    for d in v.decode:
        b = d["beta_ms_per_row"]
        if rb and b and b > 1.5 * rb and d["node"] not in v.decode_ref_why and d["pad_rows"] is not None:
            d["beta_run_ms_per_row"], d["beta_ms_per_row"] = b, rb
            d["pad_ms_E"] = rb * d["pad_rows"]
            d["pad_share_E"] = d["pad_ms_E"] / d["wall_ms"]
            d["pad_note"] = f"priced at the reference slope {rb:.3f} ms/row (the run's {b:.3f} is steepened by a slow node)"


def build(trace: str, ceiling: float | None = None, spans: str | None = None, register: str | None = None,
          stage_ref: str | None = None, decode_ref: str | None = None, held_ok: float | None = None) -> Verdict:
    """One point's verdict; ``ceiling`` None takes the run's own (full-feed rate at F = 1, else the stage fit, else none);
    ``held_ok`` overrides D7's labelled default HELD_OK."""
    from hostview.cli import _tp, overlay_check, overlay_problems

    spans_res: dict = {}
    th = None
    same = bool(spans) and Path(spans).resolve() == Path(trace).resolve()  # profile analyze: one trace, a detail cut
    if spans and not same:  # the spans trace in its own trace processor, beside the run trace's queries

        def read_spans() -> None:
            try:
                spans_res["d"] = _spans_read(spans)
            except Exception as e:  # noqa: BLE001 - re-raised below, in the caller's thread
                spans_res["error"] = e

        overlay_check()  # once, here: the spans thread and this one would both run the check
        th = threading.Thread(target=read_spans, name="verdict-spans", daemon=True)
        th.start()
    tp = _tp(trace)
    ref = None
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.verdict")
        v = Verdict(run="", point="", binding_role="", binding_why="", gpu_bound="", first_fail=None)
        v.notes += overlay_problems()
        v.thresholds["held_ok"] = ({"value": held_ok, "source": "given (--held-ok)"} if held_ok is not None else
                                   {"value": HELD_OK, "source": HELD_OK_SOURCE})
        _read_coverage(tp, v)
        pj = _point(tp, v)
        _read_launch(tp, v)
        v.tool = {"tool": "atom.sysprof", "contract": CONTRACT, "verdict_version": VERDICT_VERSION, "source_digest": source_digest()}
        _store(tp, v, pj)
        _producer(tp, v)
        _avoidable(tp, v)
        _decode(tp, v)
        hold = _decode_hold(tp, v)
        v.quantiles = _quantiles(tp)
        _ttft(tp, v)
        _health(tp, v)
        _tp_read(tp, v, "run trace")
        if v.decode:
            tp.query("INCLUDE PERFETTO MODULE atom.decode_bins")
            v.decode_peers = decode_index.peer_index(tp)
        if decode_ref and v.decode and Path(decode_ref).is_file():
            dref = json.loads(Path(decode_ref).read_text())
            v.decode_ref_loaded = True
            v.decode_ref_why = {d["node"]: w for d in v.decode if (w := decode_index.config_diff(dref, d["config"]))}
            v.decode_index = {r["node"]: r for r in decode_index.node_index(tp, dref) if r["node"] not in v.decode_ref_why}
            v.decode_ref_beta = dref.get("beta_ms_per_row")
            _reprice_padding(v)
        if stage_ref and v.producer and Path(stage_ref).is_file():
            from hostview import stagefit

            ref = stagefit.load_reference(stage_ref)
            r = stagefit.ratio(tp, ref, (v.producer["full_step_tok"], v.producer["full_step_source"]))
            v.stagefit = {k: r.get(k) for k in ("skipped", "intervals", "full_step_tok", "full_step_source", "tok_step",
                                                "ctx_step", "outside_ref_share", "stages", "binding", "spread", "matched")}
        if v.producer:
            _capacity(tp, v)
            _p3_fit(v)
        if not (v.capacity or {}).get("store"):  # no ledger: the Store's start logs alone (V3's cause)
            from hostview.capacity import store_shrink

            try:
                v.store["shrink"] = store_shrink(v.run or None, tp=tp)
            except Exception as e:  # noqa: BLE001 - V3 stands without its cause
                v.notes.append(f"Store shrink cause not computed: {type(e).__name__}: {e}")
        _storeload_log(tp, v)
        if same:
            spans_res["d"] = _spans_query(tp, run_trace=True)
    finally:
        tp.close()
    _ceiling(v, ceiling, ref)
    ceiling = v.ceiling["tok_s"]
    _old_import(v, pj)
    _binding(v, hold, pj, ceiling)
    _criteria(v, hold, pj, ceiling)
    _validity(v)
    _device_time(v)
    if th:
        th.join()
        if "error" in spans_res:
            raise spans_res["error"]
    if spans:
        _spans(spans_res["d"], v)  # P9-P12 read spans alone; P5 says when F is not measured
        _decode_spans(spans_res["d"], v)
        _s4_again(v, hold, pj, spans_res["d"].get("pdsend") or {})
    _tp_criteria(v)
    if not v.invalid and not v.unjudged:  # no gains or levers on a role the metrics cannot judge
        _gains(v, pj, ceiling)
        _levers(v, register)
    _judge(v)
    tok_gpu = None if v.invalid or v.unjudged else (pj.get("infx") or {}).get("tok_s_gpu")
    if v.producer:
        _producer_losses(v, ceiling, tok_gpu)
    _handoff_losses(v, tok_gpu)
    _decode_losses(v, tok_gpu)
    for x in v.losses:  # no loss row goes negative: 0, with the value it computed
        if x.share < 0:
            x.note = "; ".join(n for n in (x.note, f"computed {x.share * 100:.2f} pts: shown as 0, not subtracted") if n)
            x.share, x.tok_s = 0.0, (0.0 if x.tok_s is not None else None)
    _health_notes(v)
    tps = _cov_status(v, "tracepoints")
    if not v.tp and tps not in (None, "present"):  # what the absent notes would have given, and why they are absent
        v.notes.append("engine tracepoints (per-request TTFT chain, decode prefix hit per request, exact P->D send "
                       f"queue / write, PP pass): {tps}")
    return v


def _fmt(x) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.4g}"
    return str(x)


def render_md(v: Verdict) -> str:
    wall = sorted((x for x in v.losses if x.measure == "wall" and x.role == v.binding_role), key=lambda x: -x.share)
    toks = sorted((x for x in v.losses if x.measure == "tok/s"), key=lambda x: -x.share)
    steady = [x for x in wall if not x.bucket.startswith("demand")]
    top = steady[:3]
    top_s = "; ".join(f"{x.bucket} ({x.scope}) {x.share * 100:.2f} pts" + (f" ~{x.tok_s:,.0f} tok/s/GPU" if x.tok_s else "")
                      for x in top) or "none of the limiting role's"
    pk = max((x for x in v.losses if x.measure == "seats" and x.role == "handoff"), key=lambda x: x.share, default=None)
    if v.binding_role == "handoff" and pk:  # a share of seats, apart from the wall points
        top_s += f"; parked P->D loads up to {pk.share:.1%} of resident seats ({pk.scope})"
    used = [d["seats_used"] for d in v.decode if d["seats_used"] is not None]
    if v.binding_role == "decode" and v.decode:
        top_s += (f"; seats used {min(used):.2f}-{max(used):.2f} of {_seats_text(v)}" if used else
                  "; seats used not measured (no running gauge)")
    dev = _device_time_text(v)
    if v.invalid:
        out = [f"INVALID point: {v.invalid}" + (f"; {dev}" if dev else "") + ".", "",
               ("> **Not a performance result.** Its GPUs were not running for part of the window (V1). The criteria and losses "
                "below describe that state for diagnosis only: nothing is ranked as a lever and no gain is estimated."), "",
               f"Run `{v.run}` point `{v.point}`. Role the metrics read (an artifact of V1, not judged): {v.binding_role}: {v.binding_why}.", ""]
        out += _health_md(v)
    elif v.unjudged:
        parts = [x for x in v.unjudged_parts if x.startswith(UNJUDGED_SHOWN)]  # V2's own parts: dev says them
        why = "; ".join(x for x in ("; ".join(parts), dev) if x)
        read = f"the metrics read {v.binding_role}" if v.binding_role else "no engine metrics to read"
        by = ": V2" if dev else ""
        tail = f"fills: {_fill_short(v)}" if v.binding_role == "demand" else f"top losses: {top_s}"
        out = [(f"**limiting role not judged ({read}); GPU-compute-bound: {v.gpu_bound}; {why}"
                f"{f'; failing (not ranked{by}): ' + '; '.join(v.failing) if v.failing else ''}"
                f"{'; structural: ' + '; '.join(_fail_label(c) for c in v.structural) if v.structural else ''}; {tail}**"), "",
               f"Run `{v.run}` point `{v.point}`. Role the metrics read (not judged{by}): {v.binding_role or 'none'}: {v.binding_why}.", ""]
    else:
        demand = v.binding_role == "demand"  # no limiting GPU: both fills instead of its losses
        tail = f"raise C, neither side is full: {_fill_short(v)}" if demand else f"top losses: {top_s}"
        rank = "failing, C first, then by estimated gain: " if demand else "failing, by estimated gain: "
        out = [(f"**{v.binding_role} limits; GPU-compute-bound: {v.gpu_bound}{'; ' + dev if dev else ''}; first failing: {v.first_fail or 'none'}"
                f"{' (' + rank + '; '.join(v.failing) + ')' if v.failing else ''}"
                f"{'; structural: ' + '; '.join(_fail_label(c) for c in v.structural) if v.structural else ''}; {tail}**"), "",
               f"Run `{v.run}` point `{v.point}`. {v.binding_why}.", ""]
    if v.flags:
        fl = "; validity flags: " + "; ".join(f.split(";")[0] for f in v.flags)
        out[0] = out[0][:-2] + fl + "**" if out[0].endswith("**") else out[0].removesuffix(".") + fl + "."
        out += ["> **Validity flags** (confounds, not levers; the role stands): " + " | ".join(v.flags), ""]
    t = v.tool
    if t:
        out += [f"sysprof verdict v{t['verdict_version']} ({t['contract']}), source digest `{t['source_digest']}`.", ""]
    out += ["## Criteria (spec order)", "",
            "| id | role | scope | value | target | pass | confidence | gain if passed, tok/s/GPU (E) | lever | source | note |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in v.criteria:
        ps = "**FAIL**" if c.passed is False else _status(c)
        gain = "" if c.gain_tok_s_gpu is None else f"{c.gain_tok_s_gpu:,.0f} ({c.gain_basis})"
        out.append(f"| {c.id} | {c.role} | {c.scope} | {_fmt(c.value)} | {c.target} | {ps} | {c.confidence} | {gain} | {c.lever} | "
                   f"{c.source} | {c.note} |")
    whose = "each GPU's wall (demand: no limiting GPU)" if v.binding_role == "demand" else "the limiting GPU's wall"
    out += ["", f"## Losses: share of {whose} (ledger measure)", "",
            "| bucket | role | scope | share (pts) | tok/s/GPU if removed (E, limiting role only) | confidence | note |",
            "|---|---|---|---|---|---|---|"]
    for x in sorted((x for x in v.losses if x.measure in ("wall", "seats")), key=lambda x: (x.role, x.scope, -x.share)):
        out.append(f"| {x.bucket} | {x.role} | {x.scope} | {x.share * 100:.2f}{' (seats)' if x.measure == 'seats' else ''} | "
                   f"{_fmt(round(x.tok_s) if x.tok_s else None)} | {x.confidence} | {x.note} |")
    for x in (x for x in v.losses if x.measure == "A pts"):  # not a share of the GPU's wall: its own line
        out += ["", (f"Closed-loop demand (benchmark; points of the capacity ledger's A, {x.confidence}): "
                     f"{x.share * 100:.2f} pts; {x.note}.")]
    if toks:
        out += ["", f"## Losses by feed segment: producer computed tok/s below the ceiling ({v.ceiling['tok_s']:,.0f})", "",
                f"The {_ceiling_text(v)}.", "", "| bucket | points | tok/s | note |", "|---|---|---|---|"]
        out += [f"| {x.bucket} | {x.share * 100:.2f} | {x.tok_s:,.0f} | {x.note} |" for x in toks]
    elif v.producer:
        out += ["", "## Losses by feed segment", "", f"The {_ceiling_text(v)}; the tok/s losses below it are not measured."]
    p = v.producer
    if p:
        out += ["", (f"## Producer ({p['intervals']} intervals, {p['window_s']:.0f} s; computed {p['computed_tok_s']:,.0f} tok/s; "
                     f"{p['tok_per_pass'] or 0:,.0f} tok/pass; binding stage {p['binding_stage']})"), "",
                *([f"F per stage: {p['F_source']}.", ""] if p.get("F_upper") else []),
                "| stage | F | R | I | imbalance | inherited | ms/step | busy % | busy-F-R |", "|---|---|---|---|---|---|---|---|---|"]
        for s in p["stages"]:
            out.append(f"| {s['stage']}{' (V2: not compute)' if s.get('device_not_compute') else ''} | {s['F']:.3f} | {_fmt(s['R'])} | {_fmt(s['I'])} | {s['imbalance']:.3f} | {s['inherited']:.3f} | "
                       f"{s['gpu_ms_per_step']:.1f} | {_fmt(s['busy_pct'])} | {_fmt(s['side_work'])} |")
        out += ["", "| segment (binding stage) | time | F | share of wall (1-F_b) | tok/pass |", "|---|---|---|---|---|"]
        for k, d in sorted(p["segments"].items(), key=lambda kv: -kv[1]["loss"]):
            out.append(f"| {k} | {d['time']:.3f} | {d['F']:.3f} | {d['loss']:.4f} | {_fmt(d['tok_per_pass'])} |")
    if v.capacity:
        from hostview.capacity import render_md as capacity_md

        out += [""] + capacity_md(v.capacity).rstrip("\n").splitlines()
    if v.decode:
        out += ["", "## Decode", "", "| node | busy % | N | running/seats | parked/resident | wall ms | fwd ms | gap ms | pad ms (E) | us/seq-step | retention s | held |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for d in v.decode:
            out.append(f"| {d['node']} | {_fmt(d['busy_pct'])} | {_fmt(d['N'])} | {_fmt(d['seats_used'])} of {d['seats']} | "
                       f"{_fmt(d['parked_share'])} | {d['wall_ms']:.2f} | {_fmt(d['fwd_ms'])} | {_fmt(d['gap_ms'])} | "
                       f"{_fmt(d['pad_ms_E'])} | {_fmt(d['us_per_seq_step'])} | {_fmt(d.get('retention_s'))} | {_fmt(d.get('held'))} |")
        out += [""] + [f"{d['node']}: steps {d['steps_source']}; seats {d['seats_source']}; graph sizes "
                       f"{_sizes_text(d['graph_sizes'])} ({d['graph_sizes_source']})"
                       + (f"; forward {d['fwd_why']}" if d["fwd_why"] else "") + "." for d in v.decode]
    if v.ttft:
        t = v.ttft
        out += ["", f"## TTFT (means over {t['requests']} requests in the window)", "", "| segment | s | share of client TTFT |", "|---|---|---|"]
        out += [f"| {k} | {x:.2f} | {x / t['client_mean_s']:.1%} |" if x is not None else f"| {k} | {t['unmeasured'][k]} | - |"
                for k, x in t["segments"].items()]
        out += [f"| sum / client | {t['sum_s']:.2f} / {t['client_mean_s']:.2f} | {t['closure']:+.1%} |"]
    if v.hold:
        h = v.hold
        bs = h.get("by_segment_s") or {}
        out += ["", f"## Hand-off hold per finished request ({h['total_s'] * 1e3:,.0f} ms, {h['definition']})", "",
                "| part | ms | confidence |", "|---|---|---|"]
        out += [f"| {r['part']} | {'not measured' if r['s'] is None else format(r['s'] * 1e3, ',.0f')} | {r['confidence']} |"
                for r in h["rows"]]
        if bs:
            out += ["", "By segment (Little on the gauge within the segment): "
                    + ", ".join(f"{k} {x * 1e3:,.0f} ms" for k, x in bs.items()) + "."]
        if h.get("path"):
            out += ["", "Report path (spans): " + "; ".join(f"{r['node']}: {r['path']} ({r['note']})" for r in h["path"]) + "."]
        if h.get("split_status"):
            out += ["", f"Hand-off steps from spans not measured: {h['split_status']}."]
    elif v.producer:
        out += ["", "## Hand-off hold per finished request", "",
                "Not measured: no requests_deferred_free / requests finished series in the trace."]
    if v.tp:
        out += [""] + _tp_md(v.tp)
    if not v.invalid:
        out += [""] + _health_md(v)
    if v.notes:
        out += ["", "## Notes", ""] + [f"- {n}" for n in v.notes]
    return "\n".join(out) + "\n"


def _f1(x) -> str:
    return "-" if x is None else f"{x:.1f}"


def _tp_md(t: dict) -> list[str]:
    """The page's per-request section from the engine's tracepoints (v.tp, atom.tp_summary)."""
    ch = t.get("chains") or {}
    out = [f"## Per request (tracepoints, {_tp_src(t)})", ""]
    if t["split"]:
        out += [f"Request chains (P arrive -> D first token, atom_req_chain): {_tp_cover(ch, missing=True)}.", "",
                "| segment | p50 ms | p90 ms | mean ms | share of the mean e2e |", "|---|---|---|---|---|"]
        for k, d in t["split"].items():
            share = "-" if d["share_of_e2e"] is None else f"{d['share_of_e2e']:.1%}"
            label = f"{k} (inside pd wait, D clock)" if k == "decode queue" else k
            out.append(f"| {label} | {_f1(d['p50_ms'])} | {_f1(d['p90_ms'])} | {_f1(d['mean_ms'])} | {share} |")
        c = t.get("client_ttft")
        if c:
            p50 = "-" if t.get("closure_p50") is None else f"{t['closure_p50']:+.1%}"
            out.append(f"| client TTFT ({c['requests']} requests sent and answered in the window) | {_f1(1e3 * c['p50_s'])} | "
                       f"{_f1(1e3 * c['p90_s'])} | {_f1(1e3 * c['mean_s'])} | e2e vs client: mean {t['closure_mean']:+.1%}, p50 {p50} |")
    else:
        out.append(f"No complete request chain to split in the window ({_tp_cover(ch, missing=True)}).")
    if t["route"]:
        out += ["", "| decode node | landed | hit < 0.5 | warm on P, >= 0.25 less here | token hit |", "|---|---|---|---|---|"]
        for n, r in t["route"].items():
            hit = "-" if r["hit_share_tok"] is None else f"{r['hit_share_tok']:.2f}"
            out.append(f"| {n} | {r['requests']} | {r['low_hit']} ({r['low_hit_share']:.0%}) | {r['missed']} ({r['missed_share']:.0%}) | {hit} |")
    if t["pd_send"]:
        out += ["", ("| pd-send | sends (paired, failed) | queue p50 / p90 ms | write p50 / p90 ms (ok sends) | "
                     "ready wait mean ms (ok sends) | dst blocks |"), "|---|---|---|---|---|---|"]
        out += [f"| {r['node']} stage {_stage_label(r['stage'])} | {r['sends']} ({r['paired']}, {r['failed']}) | "
                f"{_f1(r['queue_p50_ms'])} / {_f1(r['queue_p90_ms'])} | "
                f"{_f1(r['write_p50_ms'])} / {_f1(r['write_p90_ms'])} | {_f1(r['ready_wait_mean_ms'])} | {_f1(r['blocks_mean'])} |"
                for r in t["pd_send"]]
    return out + [""]


def _health_md(v: Verdict) -> list[str]:
    """The page's GPU process evictions (KFD) and node memory section."""
    h = v.health
    out = ["## GPU process evictions (KFD) and node memory in the window", ""]
    if not h.get("kfd_nodes") and not h.get("kfd_partial"):
        out.append("GPU process evictions: " + (_absent(v, "node telemetry")
                                                or "not recorded (no kfd telemetry in the trace)") + ".")
    elif not h["evicted"]:
        out.append(f"No GPU process evicted ({sum(h['gpu_processes'].values())} GPU processes on {', '.join(sorted(h['gpu_processes']))}).")
    else:
        out += ["| process | pid | evicted s | share of window | sampled s | peak minute | eviction |", "|---|---|---|---|---|---|---|"]
        out += [f"| {r['process']} | {r['pid']} | {r['evicted_s']:,.0f} | {r['share']:.1%} | {r['sampled_s']:,.0f} | "
                f"{_fmt(r['peak_minute_share'])} | {_onset(r)} |" for r in h["evicted"][:12]]
        if len(h["evicted"]) > 12:
            out.append(f"| ... {len(h['evicted']) - 12} more | | | | | | |")
    gaps = [f"{n} (sampled {c:.0%} of the window)" for n, c in sorted(h.get("kfd_partial", {}).items())]
    if gaps or (h.get("kfd_nodes") and h.get("kfd_missing")):
        out += ["", "GPU process evictions not recorded on " + ", ".join(gaps + [f"{n} (no kfd csv)" for n in h["kfd_missing"]]) + "."]
    if h.get("memory"):
        out += ["", "| node | " + " | ".join(f"{label}/s mean (max)" for _, label in MEM_RATES[:7]) + " | free 2 MiB GiB mean (min) |",
                "|---|" + "---|" * 8]
        for n, m in sorted(h["memory"].items()):
            cells = [f"{m[k]['mean']:.2f} ({m[k]['max']:.0f})" if k in m else "-" for k, _ in MEM_RATES[:7]]
            free = ", ".join(f"{k.split(' ')[0]} {x['mean']:,.0f} ({x['min']:,.0f})" for k, x in sorted(m.items()) if k.endswith("free 2 MiB GiB"))
            out.append(f"| {n} | " + " | ".join(cells) + f" | {free or '-'} |")
    else:
        out += ["", "Node memory: not recorded in this trace."]
    return out + [""]


def main_verdict(args) -> int:
    v = build(args.trace, getattr(args, "ceiling", None), getattr(args, "spans", None), getattr(args, "register", None),
              getattr(args, "stage_ref", None), getattr(args, "decode_ref", None), getattr(args, "held_ok", None))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    judged = not v.invalid and not v.unjudged  # else the role the metrics read is only binding_role_as_read
    js = {"run": v.run, "point": v.point, "binding_role": v.binding_role if judged else "", "binding_role_as_read": v.binding_role,
          "binding_why": v.binding_why,
          "gpu_bound": v.gpu_bound, "first_fail": v.first_fail, "failing": v.failing,
          "failing_ranked": [{"id": c.id, "scope": c.scope, "value": c.value, "confidence": c.confidence,
                              "gain_tok_s_gpu": c.gain_tok_s_gpu, "gain_upper": c.gain_upper, "gain_basis": c.gain_basis,
                              "lever": c.lever} for c in v.ranked],
          "structural": [{"id": c.id, "value": c.value, "gain_tok_s_gpu": c.gain_tok_s_gpu, "gain_basis": c.gain_basis,
                          "lever": c.lever} for c in v.structural],
          "criteria": [{**asdict(c), "pass": c.passed, "status": _status(c)} for c in v.criteria],
          "losses": [asdict(x) for x in v.losses], "producer": v.producer, "decode": v.decode, "avoidable": v.avoidable,
          "ttft": v.ttft, "stagefit": v.stagefit, "quantiles": v.quantiles, "thresholds": v.thresholds,
          "schema": v.schema, "launch": v.launch, "not_measured": v.why,
          "decode_index": v.decode_index, "decode_peers": v.decode_peers, "decode_ref_why": v.decode_ref_why,
          "notes": v.notes, "invalid": v.invalid, "unjudged": v.unjudged, "health": v.health,
          "fill": v.fill, "ceiling": v.ceiling, "account": v.account, "flags": v.flags, "store": v.store, "hold": v.hold,
          "pacing": v.pace, "capacity": v.capacity, "storeload": v.storeload, "head": v.head, "tool": v.tool}
    if v.tp:  # only with tp notes: a page without them stays as it was
        js["tp"] = v.tp
    for c in js["criteria"]:
        c.pop("passed")
    (out / "verdict.json").write_text(json.dumps(js, indent=1, default=str))
    md = render_md(v)
    (out / "verdict.md").write_text(md)
    print(md.splitlines()[0])
    return 0

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Every verdict criterion, declared once: ``CRITERIA`` holds one row per criterion id in the page's order.

A row names the criterion's group (V validity, P producer, D decode, one row per decode node, S system, C demand),
its role on the page, the scope of the row when no input made it, the target's name in ``atom_threshold``, the inputs
it needs (coverage keys, and ``spans`` for the spans trace: a row no input made names the missing ones), its flags,
its lever (register topic words, or a fixed text) and its gain model. ``verdict.py`` builds each criterion from its
row, fills, orders, judges, prices and maps them by the table.

A gain model takes the verdict's gain context (``verdict._gains``: the run's tok/s/GPU ``tok``, the producer ``p``,
its binding stage's F ``fb``, ``prod`` when the producer limits, ``stage(share)`` the binding stage computing through
that much more of its wall, the decodes by node ``dec`` and one node's share of them ``node_share``, each side's GPUs
``gpus_p`` / ``gpus_d``, a full decode's N ``n_full(d)`` at ``n_full_share`` of its seats) and the failing criterion, and
returns its estimated tok/s/GPU if it passed (None: no model applies) and the basis.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from hostview import coverage as cov
from hostview.query import thresholds

FLAGS = ("kernel", "structural", "validity")  # never decides; listed apart (a topology lever); a confound, never a lever
NEEDS = (*cov.FAMILY_KEY, "spans")


@dataclass(frozen=True)
class Row:
    id: str
    group: str  # V, P, D, S, C
    role: str  # producer, decode, system, demand
    scope: str  # the scope of the row when no input made it
    target: str | None  # the target's name in atom_threshold (its other parts: <name>.<part>); None: no target
    needs: tuple[str, ...] = ()  # coverage keys (or 'spans') whose absence leaves the row with no value
    flags: tuple[str, ...] = ()  # of FLAGS
    lever: tuple[str, ...] | str = ()  # register topic words (a row whose text holds one is a lever), or a fixed text
    gain: Callable | None = None  # (context, criterion) -> (tok/s/GPU or None, basis)
    handoff: int = 0  # its place among the hand-off role's own criteria (1 first); 0: not one of them
    instead_of: str = ""  # the row it stands in for: it exists only when its own input made it
    unmade_target: str = "-"  # the target the row shows when no input made it

    def __post_init__(self) -> None:
        bad = [x for x in self.flags if x not in FLAGS] + [x for x in self.needs if x not in NEEDS]
        if bad or self.group not in ("V", "P", "D", "S", "C"):
            raise ValueError(f"criterion {self.id}: unknown group, flag or need {bad or self.group}")


def row(cid: str) -> Row:
    """The row of criterion ``cid``; an id without one fails here."""
    for r in CRITERIA:
        if r.id == cid:
            return r
    raise KeyError(f"criterion {cid}: no row in CRITERIA")


# -- gain models --------------------------------------------------------------------------------
NONE = (None, "")


def _p1(k, c):
    f = thresholds()["stage_f"]
    return (k.stage(f - k.fb), f"binding stage F to {f:g}") if k.prod else NONE


def _p2(k, c):  # in full, not an upper bound: a rebalanced layer split realized 0.87 of the model
    if not k.prod:
        return NONE
    r = k.p["step_ratio"]
    return k.tok * (r - 1), f"balanced step (x{r:.3f}), counted in full: a measured rebalance realized 0.87 of this model"


def _p3(k, c):
    fx = k.p.get("partial_step_fixed") if k.prod else None
    return (k.stage(fx), "partial-step fixed cost removed") if fx else NONE


def _p4(k, c):
    if not k.prod:
        return NONE
    return k.stage(float(c.value)), ("the per-step floor removed, upper bound (its cause is not split)"
                                     if k.p.get("floor_split") else "named non-compute on the binding stage removed")


def _p6(k, c):
    if not k.prod:
        return NONE
    sw = k.p["stages"][k.p["binding_stage"]]["side_work"] or 0.0
    return k.stage(sw), "binding stage's side work, upper bound (its slowdown of the forward is kernel-level)"


def _p7(k, c):
    if not (k.prod and c.value is not None and float(c.value) > thresholds()["per_token_vs_reference"]):
        return NONE
    return k.tok * (float(c.value) - 1), "binding stages at the reference's per-token time"


def _p8(k, c):
    av = k.p.get("avoidable") if k.p else None
    if not (k.prod and c.value is not None and float(c.value) < 1 and av):
        return NONE
    x, rb = float(c.value), av["rebuild"]
    g = k.tok * x / (1 - x)
    c.gain_upper = g - k.tok * rb / (1 - rb)  # the big prefix losses' part only
    return g, (f"avoidable compute freed: the rebuild's {k.tok * rb / (1 - rb):,.0f} measured, counted in full as P4's is, "
               f"the big prefix losses' {c.gain_upper:,.0f} an upper bound (counts half in the ranking)")


def _p9(k, c):
    if not k.prod:
        return NONE
    pace = k.v.pace
    pc = pace.get("pacer")
    if pc == "device" or (pc and pc.startswith("device time")):
        return 0.0, f"no wall-time gain: stage {pace['stage']}'s device paces the pipeline (spans trace)"
    return k.stage(float(c.value)), "GC of the worst process removed, upper bound" + ("" if pc else " (pacing not judged)")


def _p10(k, c):
    cr = k.v.head.get("carry") if k.prod else None
    if not cr:
        return NONE
    c.gain_max = k.stage((cr["pts_hi"] or 0.0) / 100)
    return k.stage((cr["pts_lo"] or 0.0) / 100), (
        f"the head's carry to stage {cr['stage']}'s upstream wait removed (c 0.5; {c.gain_max:,.0f} at c 0.7), "
        "E: a cause inside P4's floor and the gates' loss, not additive to them")


def _s5(k, c):
    return (k.stage(float(c.value)), "the gates' loss below the floor removed") if k.prod else NONE


def _s10(k, c):
    return (k.stage(float(c.value)), "Store-load seats' loss below the floor removed") if k.prod else NONE


def _s11(k, c):
    if not (k.v.binding_role in ("producer", "handoff") and c.value is not None):
        return NONE
    hk = k.p.get("handoff") or {}
    c.gain_max = k.stage(hk["upper"]) if hk.get("upper") is not None else None
    hi = k.stage(hk["excess_vs_floor"] * (hk.get("marginal_share") or 0.0)) if hk.get("excess_vs_floor") is not None else None
    return k.stage(float(c.value)), ("the kv gate's excess over the other gates x the hand-off's marginal KV share"
                                     + (f"; {hi:,.0f} against the floor" if hi is not None else "")
                                     + (f"; upper bound {c.gain_max:,.0f} (kv F -> 1, all of it the hand-off's)"
                                        if c.gain_max is not None else ""))


def _s4(k, c):
    v = k.v
    if not (v.binding_role in ("producer", "handoff") and v.hold.get("total_s")):
        return NONE
    s11 = next((x for x in v.criteria if x.id == "S11" and x.value is not None), None)
    pd = next((r["s"] for r in v.hold["rows"] if r["part"].startswith("pd-send queue")), None)
    if not s11 or pd is None:
        return NONE
    return k.stage(float(s11.value)) * min(1.0, pd / v.hold["total_s"]), (
        f"S11's gain x the pd-send part of the hold ({pd * 1e3:.0f} of {v.hold['total_s'] * 1e3:.0f} ms "
        "per finished request), E: counts half in the ranking, as S11")


def _node(k, c) -> dict | None:
    """The decode node a D criterion judges, when a decode or the hand-off limits."""
    return k.dec.get(c.scope) if k.v.binding_role in ("decode", "handoff") else None


def _d1(k, c):
    d = _node(k, c)
    if not (d and d["busy_pct"]):
        return NONE
    return k.tok * k.node_share * (100 / d["busy_pct"] - 1), "GPU idle removed on this node"


def _d3(k, c):
    d = _node(k, c)
    if not (d and d["pad_share_E"]):
        return NONE
    return k.tok * k.node_share * (1 / (1 - d["pad_share_E"]) - 1), "padding removed, upper bound"


def _d4(k, c):
    d = _node(k, c)
    if not (d and d.get("host_split") and d["gap_ms"] is not None):
        return NONE
    hg = min(d["host_split"]["wait_next_ms"], d["gap_ms"])
    return (k.tok * k.node_share * (hg / max(d["wall_ms"] - hg, 1e-9)),
            "the host gap hidden behind the forward, at most the non-forward gap: upper bound")


def _d5(k, c):
    d = _node(k, c)
    return (k.tok * k.node_share * d["parked_share"], "parked seats running") if d and d["parked_share"] else NONE


def _d6(k, c):
    d = _node(k, c)
    x = d and next((x for x in (k.v.decode_peers.get(c.scope), k.v.decode_index.get(c.scope)) if x and x.get("slow")), None)
    if not x:
        return NONE
    ex = x["excess_ms"]
    return (k.tok * k.node_share * (ex / max(d["wall_ms"] - ex, 1e-9)),
            "the node at its peers' step time" if "peers" in x else "the node at the reference's step time")


def _d7(k, c):  # one node's retention caps the concurrency every node gets: the whole decode tier gains
    d = _node(k, c)
    if not (d and k.v.binding_role == "decode" and d["beta_ms_per_row"] and d["N"] and d["N"] < k.n_full(d)):
        return NONE
    nf = k.n_full(d)
    wall_t = d["wall_ms"] + d["beta_ms_per_row"] * (nf - d["N"])
    return (k.tok * ((nf / wall_t) / (d["N"] / d["wall_ms"]) - 1),
            f"every decode N {d['N']:.0f} -> {nf:.0f} at the run's fwd-vs-N slope (TPOT bound not modeled)")


def _s9(k, c):
    v = k.v
    if not (k.p and v.decode):
        return NONE
    if k.gpus_p is None or k.gpus_d is None:
        return None, "the producer's and the decodes' GPUs not known (no launch argv for a server): not quantified"
    gp, gd = k.gpus_p, k.gpus_d
    if v.binding_role != "producer":
        return (k.tok * gp / (gp + gd) * float(c.value),
                f"the producer's spare GPU share given to the limiting role ({gp} producer, {gd} decode GPUs)")
    eff = []
    for d in v.decode:
        if d["beta_ms_per_row"] and d["N"]:
            wall_t = d["wall_ms"] + d["beta_ms_per_row"] * (k.n_full(d) - d["N"])
            eff.append(1 - (d["N"] / d["wall_ms"]) / (k.n_full(d) / wall_t))
    if not eff:
        return NONE
    return (k.tok * gd / (gp + gd) * sum(eff) / len(eff),
            f"decode GPUs at full seats, upper bound (TPOT bound not modeled; {gp} producer, {gd} decode GPUs)")


def _gap(k, c):
    return 0.0, "a measurement gap, no throughput of its own"


def _c(k, c):  # the loop scales with C until its first side is full
    f = k.v.fill
    h, s = f.get("headroom"), f.get("fills_first")
    if not s:
        return NONE
    return k.tok * (h[s] - 1), (f"C raised until the {s} fills (x{h[s]:.3f}: "
                                + ("producer at its full rate" if s == "producer" else
                                   f"decode N to {k.n_full_share:g} x seats at the run's fwd-vs-N slope")
                                + "".join(f"; the {o} x{x:.3f}" for o, x in h.items() if o != s and x)
                                + "), upper bound: TTFT / TPOT bounds not modeled")


# -- the table ----------------------------------------------------------------------------------
_SPANS_P = ("spans", "pp-stage")
_GATES = ("pp-stage", "prefill-admission")
_DEC = ("forward-steps",)

CRITERIA: tuple[Row, ...] = (
    Row("V1", "V", "system", "GPU processes", "kfd_evicted_share", ("node telemetry",), lever=("KFD",)),
    Row("V2", "V", "system", "device time", "busy_vs_device_compute", ("gpus", "device timer")),
    Row("V3", "V", "system", "Store", "store_usable_share", ("log",), ("validity",)),
    Row("V4", "V", "system", "Store", "store_stranded_objects", ("store lookups",), ("validity",)),
    Row("P1", "P", "producer", "producer", "stage_f", ("pp-stage",), gain=_p1),
    Row("P2", "P", "producer", "producer", "stage_imbalance", ("pp-stage",), lever=("层划分", "切层", "不均"), gain=_p2),
    Row("P3", "P", "producer", "producer", "partial_step_fixed", ("pp-stage",), gain=_p3),
    Row("P4", "P", "producer", "producer", "step_floor", ("pp-stage",), gain=_p4),
    Row("P5", "P", "producer", "producer", "host_paced_own", _SPANS_P),
    Row("P6", "P", "producer", "producer", "side_work", ("pp-stage",), gain=_p6),
    Row("P7", "P", "producer", "producer", "per_token_vs_reference", ("pp-stage",), lever=("慢节点",), gain=_p7),
    Row("P8", "P", "producer", "producer", "avoidable_compute", ("records",),
        lever="draft window reuse; Store retention", gain=_p8),
    Row("P9", "P", "producer", "producer", "gc_share", (*_SPANS_P, "gc-pause"), gain=_p9),
    Row("P10", "P", "producer", "producer", "head_share", _SPANS_P, gain=_p10),
    Row("P11", "P", "producer", "producer", "head_gil_off_cpu", _SPANS_P),
    Row("P12", "P", "producer", "producer", "head_blocks", _SPANS_P),
    Row("D1", "D", "decode", "decode", "decode_gpu_active", _DEC, gain=_d1),
    Row("D2", "D", "decode", "decode", "collective_waits", _DEC, ("kernel",)),
    Row("D3", "D", "decode", "decode", "padding_share", _DEC, gain=_d3),
    Row("D4", "D", "decode", "decode", "decode_host_gap", _DEC, gain=_d4),
    Row("D5", "D", "decode", "decode", "parked_share", _DEC, lever=("交接塌陷",), gain=_d5, handoff=6),
    Row("D6", "D", "decode", "decode", "decode_slow_index", _DEC, lever=("慢节点",), gain=_d6),
    Row("D7", "D", "decode", "decode", "held_ok", _DEC, gain=_d7, handoff=7),
    Row("S2", "S", "system", "window", "account_unexplained", ("pp-stage", "forward-steps"),
        lever="measurement: per-step spans of the producer and decode (--spans)", gain=_gap),
    Row("S3", "S", "system", "window", "degraded_minutes", ("pd-send-phase",), lever=("交接塌陷",), handoff=1),
    Row("S4", "S", "system", "window", "pd_send", ("pd-send-phase",), lever=("交接塌陷", "pd-send", "P->D"), gain=_s4,
        handoff=3),
    Row("S5", "S", "system", "window", "gate_loss", _GATES, gain=_s5, handoff=4),
    Row("S10", "S", "system", "window", "store_load_seat_loss", _GATES, gain=_s10, handoff=5),
    Row("S11", "S", "system", "window", "handoff_kv_loss", _GATES, gain=_s11, handoff=2),
    Row("S6", "S", "system", "window", "ttft_closure", ("records",)),
    Row("S7", "S", "system", "window", "errors_per_request", ("records", "log"), lever=("路由", "GoAway")),
    Row("S8", "S", "system", "window", None, ("node telemetry",),
        lever="measurement: the node sampler (gpuclk) on every host", gain=_gap),
    Row("C", "C", "demand", "client", None, ("records",), lever="raise C (a concurrency sweep)", gain=_c,
        instead_of="S9"),
    Row("S9", "S", "system", "spare", "spare_share", ("pp-stage", "forward-steps"), ("structural",),
        lever="topology (P:D ratio)", gain=_s9, unmade_target=f"<= {thresholds()['spare_share']:g}"),
)

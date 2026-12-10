# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Capacity ledger: how far a P/D point is from being bound by GPU compute alone, and where the gap goes.

From the point's trace (engine metrics, client records; ``atom.capacity``) and, when the run directory is
readable, the producer's per-pass log, its launch env (both through the run's ``RunSource``: a skill run's prefill
log slice and launch snapshot, a kit run's p/server.log and p/env.txt) and the Store start logs:

1. **Pass time** per PP stage, ``t = a + b x new tokens + c x context`` (a: the per-pass fixed cost). With the
   per-pass log: each 10 s scrape's GPU seconds of the stage (F x wall) = a x its steps + b x the new tokens + c x
   the context of the passes it ran, the passes taken from the log in FIFO order (a stage runs them in the order
   the head sent them; the in-flight lag at the first scrape is scanned, best R2). Context two ways: the position
   work sum(new x (done + new / 2)) a pass (attention; the primary) and sum(done + new) (the engine's context
   metric). Without the log: the 30 s fit of ``atom.stagefit``'s intervals (no alignment). Quality: R2, standard
   errors, a split-half cross prediction and the pass sizes the fit saw (its range of validity).
2. **Ceilings** (new tok/s of the producer): A = the binding stage at F = 1 at the window's pass mix (new tokens /
   its GPU s; measured / A = its F); C = full steps (the token budget) at F = 1, the slowest stage there; B1 = A x
   the reachable F (1 - the binding stage's non-forward share when fed: no upstream wait, large passes); B2 = a
   pipeline model fed the window's passes back to back (in-flight cap, ring slots, reply lag, the fed non-forward
   time; a PP hop's transfer only when given). The binding stage's wall in points of its full-step rate: what it
   computed, the partial-pass fixed cost (inside F), the upstream wait R and the rest X.
3. **Closed loop** (Little on the client): Z = (C - in service) / finished per s; the bound with the producer queue
   gone (decode unchanged, or slowing with its batch at the run's own step-vs-batch slope), the knee N* = a
   ceiling's req/s x that cycle, and so whether a higher concurrency can still help.

Store shrink: when the Store came up below its plan, the per NUMA node free memory, page cache and compaction its
start logs printed ('[numa-budget]' lines), and the likely cause; a launcher's owner autosize lines only through the
overlay's line patterns (``logs.json`` "capacity": named-group regexes "owners_autosized" (numa, free_2m, planned,
factor, owners), "owners_fit" (numa, owners, free_2m), "owners" (role, host, gib, planned), "host" (host)).

    python -m hostview.capacity TRACE [--run DIR] [--json OUT] [--md OUT] [--hop-us X] [--aux-us X,...]
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from bisect import bisect_left, bisect_right
from pathlib import Path

from hostview.stagefit import token_budget

LEDGER_VERSION = 1
FULL_STEP_TOK = 16384.0  # a step's tokens when the run does not say (older builds)
LAG_SCAN = (-8, 40)  # in-flight passes scanned for the FIFO alignment (below 0: the log's 1 s stamps)
DECODE_FIT_FROM = 0.75  # the decode slope is fitted on intervals at >= this share of the node's mean batch
FIT_MIN_R2 = 0.8  # a stage's pass-time fit below this R2 does not predict its time: no C, B2 or wall split from it
FED_R = 0.01  # fed: the binding stage waited on its upstream under this share of an interval ...
FED_TOK = 0.75  # ... and the passes carried at least this share of a full step on average
FED_MIN_S = 60.0  # seconds of fed intervals the reachable F needs
FULL_PASS = 0.998  # a log pass of at least this share of the budget is a full pass
SMALL_PASS = 4096  # new tokens: a small pass (the pass-size summary)
RING_SLOTS = 3  # IPC ring slots between two stages
REPLY_LAG = 1  # the head forms pass j after stage 0 took pass j - REPLY_LAG
DISPATCH_S = 0.002  # head -> stage 0 dispatch (E)
RETURN_S = 0.005  # last stage -> head completion (E)
KNEE_BAND = 0.05  # C within this share of the knee range reads "at the knee"
STORE_SHORT = 0.95  # the verdict's V3: usable / planned below this is a shrunk Store

_PASS = re.compile(r"\[\w+ (\d\d):(\d\d):(\d\d)\] Scheduled prefill batch: (\d+) reqs, (\d+) new tokens "
                   r"\(done: \[([^\]]*)\], new: \[([^\]]*)\]\)")
_INFLIGHT = re.compile(r"ATOM_PP_MAX_INFLIGHT[ =](\d+)")
_IPC_READY = "PP IPC sender ready"  # the engine's log line once a stage boundary runs over HIP IPC


def _rows(tp, sql: str) -> list[dict]:
    return [dict(r.__dict__) for r in tp.query(sql)]


# -- linear algebra (stdlib) ----------------------------------------------------------------
def _solve(m: list[list[float]], v: list[float]) -> list[float]:
    n = len(v)
    a = [row[:] + [v[i]] for i, row in enumerate(m)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(a[r][i]))
        a[i], a[p] = a[p], a[i]
        if a[i][i] == 0:
            raise ZeroDivisionError("singular normal equations")
        for r in range(n):
            if r != i:
                f = a[r][i] / a[i][i]
                for c in range(i, n + 1):
                    a[r][c] -= f * a[i][c]
    return [a[i][n] / a[i][i] for i in range(n)]


def _ols(x: list[list[float]], y: list[float]) -> dict:
    """y = x . beta by least squares (no intercept column added): beta, standard errors, R2 (centered)."""
    k, n = len(x[0]), len(y)
    xtx = [[sum(r[i] * r[j] for r in x) for j in range(k)] for i in range(k)]
    beta = _solve(xtx, [sum(r[i] * yy for r, yy in zip(x, y)) for i in range(k)])
    pred = [sum(b * xi for b, xi in zip(beta, r)) for r in x]
    sse = sum((u - p) ** 2 for u, p in zip(y, pred))
    my = statistics.fmean(y)
    sst = sum((u - my) ** 2 for u in y)
    s2 = sse / (n - k) if n > k else float("nan")
    inv = [_solve(xtx, [1.0 if i == j else 0.0 for i in range(k)]) for j in range(k)]
    return {"beta": beta, "se": [(s2 * inv[i][i]) ** 0.5 if inv[i][i] > 0 else None for i in range(k)],
            "r2": 1 - sse / sst if sst else None, "pred": pred, "n": n}


def _corr(a: list[float], b: list[float]) -> float | None:
    if len(a) < 3:
        return None
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    sa = sum((x - ma) ** 2 for x in a) ** 0.5
    sb = sum((x - mb) ** 2 for x in b) ** 0.5
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb) if sa and sb else None


def _pct(v: list[float], p: float) -> float | None:
    v = sorted(v)
    if not v:
        return None
    x = p / 100 * (len(v) - 1)
    i = int(x)
    return v[i] if i + 1 >= len(v) else v[i] + (v[i + 1] - v[i]) * (x - i)


# -- inputs ---------------------------------------------------------------------------------
def _contract(tp) -> tuple[str | None, str | None]:
    r = _rows(tp, "SELECT EXTRACT_ARG(arg_set_id, 'debug.run') AS run, EXTRACT_ARG(arg_set_id, 'debug.point') AS point "
                  "FROM slice WHERE name = 'atom.contract' LIMIT 1")
    return (r[0]["run"], r[0]["point"]) if r else (None, None)


def _source(run: str | None):
    """The run dir's RunSource (runsrc.open_run), None when it is not readable as a run."""
    from hostview.runsrc import open_run

    try:
        return open_run(run) if run else None
    except (OSError, ValueError):
        return None


def _log_name(src) -> str:
    return "p/server.log" if getattr(src, "schema", "") == "kit" else "the prefill log"


def _ipc_boundary(run: str | None, point: str | None = None) -> bool | None:
    """Whether the producer's log shows the IPC stage boundary (read up to the first prefill pass); None without it."""
    log = src.log("prefill", point) if (src := _source(run)) else None
    if log is None or log.fmt != "atom":
        return None
    try:
        with log.path.open(errors="replace") as f:
            for _t, line in log.stamped(f, (_IPC_READY, "Scheduled prefill batch")):
                return _IPC_READY in line
    except OSError:
        return None
    return False


def _env_inflight(run: str | None, pp: int, point: str | None = None) -> tuple[int, str]:
    """The PP head's in-flight cap as ATOM sets it: ATOM_PP_MAX_INFLIGHT when > 0, else the stage count, twice it
    over the IPC stage boundary. Read from the producer's launch env (absent: ATOM main's default 0)."""
    src = _source(run)
    snap = src.launch("prefill") if src else None
    where = (snap or {}).get("source") or "the producer's launch env"
    raw = ((snap or {}).get("env") or {}).get("ATOM_PP_MAX_INFLIGHT")
    m = _INFLIGHT.search(f"ATOM_PP_MAX_INFLIGHT={raw}") if raw is not None else None
    if m and int(m.group(1)) > 0:
        return int(m.group(1)), where
    ipc = _ipc_boundary(run, point)
    env = (f"ATOM_PP_MAX_INFLIGHT=0 in {where}" if m else f"no ATOM_PP_MAX_INFLIGHT in {where} (ATOM main's default 0)"
           if snap else "no launch env of the producer (ATOM main's default 0 assumed)")
    if ipc:
        return 2 * pp, f"{env}: 2 x {pp} stages (the IPC stage boundary, {_log_name(src)})"
    return pp, f"{env}: {pp} stages" + ("" if ipc is False else
                                        f" (the IPC boundary unknown: no {_log_name(src)}; 2 x over it)")


def log_passes(run: str | None, t_lo: float, t_hi: float,
               point: str | None = None) -> tuple[list[tuple[float, int, int, int, float]], str]:
    """The head's prefill passes in [t_lo, t_hi] from the producer's log on its clock (RunSource.log): (epoch, new
    tokens, context = sum over its rows of done + new, rows, position work = sum of new x (done + new / 2))."""
    src = _source(run)
    log = src.log("prefill", point) if src else None
    if log is None or log.fmt != "atom":
        return [], f"no per-pass log ({_log_name(src) if src else 'no readable run dir'}" + (
            f": {log.fmt} format, not parsed)" if log else ")")
    out = []
    try:
        with log.path.open(errors="replace") as f:
            for t, line in log.stamped(f, "Scheduled prefill batch"):
                g = _PASS.search(line)
                if not g or not t_lo <= t <= t_hi:
                    continue
                done = [int(x) for x in g.group(6).split(",") if x.strip()]
                new = [int(x) for x in g.group(7).split(",") if x.strip()]
                out.append((float(t), int(g.group(5)), sum(d + n for d, n in zip(done, new)), int(g.group(4)),
                            sum(n * (d + n / 2) for d, n in zip(done, new))))
    except OSError as e:
        return [], f"{_log_name(src)} unreadable ({e.strerror})"
    return out, f"{_log_name(src)} 'Scheduled prefill batch' ({len(out)} passes in the imported range)"


# -- part 1: pass time ----------------------------------------------------------------------
class _Knots:
    """Cumulative head passes -> cumulative new / context tokens, linear between knots."""

    def __init__(self, p: list[float], t: list[float], c: list[float]):
        self.p, self.t, self.c = p, t, c

    def at(self, x: float) -> tuple[float, float] | None:
        if x < self.p[0] - 1e-9 or x > self.p[-1] + 1e-9:
            return None
        i = min(max(bisect_left(self.p, x), 1), len(self.p) - 1)
        p0, p1 = self.p[i - 1], self.p[i]
        f = 0.0 if p1 == p0 else (x - p0) / (p1 - p0)
        return self.t[i - 1] + f * (self.t[i] - self.t[i - 1]), self.c[i - 1] + f * (self.c[i] - self.c[i - 1])


def _log_knots(passes: list[tuple], col: int) -> _Knots:
    """Knots of the log's passes, the context from column ``col`` (2: done + new, 4: position work)."""
    p, t, c = [0.0], [0.0], [0.0]
    for x in passes:
        p.append(p[-1] + 1)
        t.append(t[-1] + x[1])
        c.append(c[-1] + x[col])
    return _Knots(p, t, c)


def _aligned_rows(stage: list[dict], kn: _Knots, origin: float, lag: float) -> list[dict]:
    """The stage's in-window scrapes with the head's tokens of the passes it ran: its steps from its first scrape
    are the head's passes origin - lag + (0, 1, ...)."""
    out, cum = [], 0.0
    for r in stage:
        s0, cum = cum, cum + r["steps"]
        if not r["in_window"]:
            continue
        a, b = kn.at(origin - lag + s0), kn.at(origin - lag + cum)
        if a is None or b is None:
            continue
        out.append({"ts": r["ts"], "dt": r["dt"], "n": r["steps"], "tok": b[0] - a[0], "ctx": b[1] - a[1],
                    "y": r["f"] * r["dt"], "f": r["f"], "r": r["r"]})
    return out


def _fit_rows(rows: list[dict]) -> dict | None:
    """Through the origin: GPU s = a x steps + b x new tokens + c x context; a in ms, b in us, c in ns a unit."""
    x = [[r["n"], r["tok"], r["ctx"]] for r in rows if r["n"] > 0]
    y = [r["y"] for r in rows if r["n"] > 0]
    if len(y) < 10:
        return None
    try:
        f = _ols(x, y)
    except ZeroDivisionError:
        return None
    b, se = f["beta"], f["se"]
    q = [u / p for u, p in zip(y, f["pred"]) if p > 0]
    return {"a_ms": b[0] * 1e3, "b_us": b[1] * 1e6, "c_ns": b[2] * 1e9,
            "se_a_ms": se[0] * 1e3 if se[0] is not None else None, "se_b_us": se[1] * 1e6 if se[1] is not None else None,
            "se_c_ns": se[2] * 1e9 if se[2] is not None else None, "r2": f["r2"], "n": f["n"],
            "ratio_sd": statistics.pstdev(q) if len(q) > 1 else None}


def _t_ms(f: dict, n: float, ctx: float) -> float:
    return f["a_ms"] + f["b_us"] * n / 1e3 + f["c_ns"] * ctx / 1e6


def _split_half(rows: list[dict]) -> dict | None:
    """Fit each half of the window, predict the other: total measured / predicted GPU s and the interval ratios."""
    h = len(rows) // 2
    out = {}
    for name, fit_on, test in (("first->second", rows[:h], rows[h:]), ("second->first", rows[h:], rows[:h])):
        f = _fit_rows(fit_on)
        if not f or not test:
            return None
        pred = [(f["a_ms"] * r["n"] + f["b_us"] * r["tok"] / 1e3 + f["c_ns"] * r["ctx"] / 1e6) / 1e3 for r in test]
        q = [r["y"] / p for r, p in zip(test, pred) if p > 0]
        out[name] = {"total": sum(r["y"] for r in test) / sum(pred), "median": statistics.median(q),
                     "q25": _pct(q, 25), "q75": _pct(q, 75)}
    return out


def _fifo_fit(stages: dict[int, list[dict]], kn: _Knots, origin: float) -> dict:
    """Per stage the in-flight lag with the best R2 and its fit; the lag-0 R2 beside it."""
    per = {}
    for s, rows in stages.items():
        best = None
        for lag in range(LAG_SCAN[0], LAG_SCAN[1] + 1):
            rr = _aligned_rows(rows, kn, origin, lag)
            f = _fit_rows(rr)
            if f and f["r2"] is not None and (best is None or f["r2"] > best[1]["r2"]):
                best = (lag, f, rr)
        if best is None:
            continue
        lag, f, rr = best
        f0 = _fit_rows(_aligned_rows(rows, kn, origin, 0))
        tps = [r["tok"] / r["n"] for r in rr if r["n"] > 0]
        per[s] = {**f, "lag": lag, "r2_lag0": f0["r2"] if f0 else None, "split_half": _split_half(rr),
                  "tok": sum(r["tok"] for r in rr), "ctx": sum(r["ctx"] for r in rr), "gpu_s": sum(r["y"] for r in rr),
                  "steps": sum(r["n"] for r in rr), "window_s": sum(r["dt"] for r in rr),
                  "tok_step_range": [_pct(tps, p) for p in (0, 5, 95, 100)],
                  "corr_tok_ctx": _corr(tps, [r["ctx"] / r["n"] for r in rr if r["n"] > 0]),
                  "rows": rr}
    return per


# -- part 2: pipeline model -----------------------------------------------------------------
def pipeline(seq: list[tuple[float, float]], fit: dict[int, dict], o_ms: dict[int, float], o_tok: float, *,
             inflight: int, slots: int = RING_SLOTS, reply_lag: int = REPLY_LAG,
             hop_us: float = 0.0, aux_us: list[float] | None = None, clone_us: float = 0.0,
             release: list[float] | None = None, window_s: float | None = None) -> dict:
    """The producer's PP pipeline fed ``seq`` = [(new tokens, context tokens)] in order: stage s runs pass j after its
    previous pass and its non-forward time o (o_ms at o_tok tokens, linear in tokens), after the input landed (the
    upstream forward's end + hop_us a token + the receiver's clone_us a token), and after stage s+1 took pass
    j - slots - 1 (its ring slot); its forward ends no earlier than the aux copy (aux_us a token, per hop) landed.
    The head issues pass j while fewer than ``inflight`` are out, after stage 0 took pass j - reply_lag, and not
    before ``release[j]`` (s, replay). Returns new tok/s over the makespan (or window_s) and per stage busy share."""
    st = sorted(fit)
    S, P = len(st), len(seq)
    aux = aux_us or [0.0] * (S - 1)
    t = [[_t_ms(fit[s], n, c) / 1e3 for n, c in seq] for s in st]
    o = [[o_ms.get(s, 0.0) / 1e3 * n / o_tok for n, _ in seq] for s in st]
    gs = [[0.0] * P for _ in range(S)]
    ge = [[0.0] * P for _ in range(S)]
    rdy = [[0.0] * P for _ in range(S)]
    axl = [[0.0] * P for _ in range(S)]
    issue, done = [0.0] * P, [0.0] * P
    for j, (n, _) in enumerate(seq):
        iss = issue[j - 1] if j else 0.0
        if release is not None:
            iss = max(iss, release[j])
        if j >= inflight:
            iss = max(iss, done[j - inflight])
        if reply_lag and j >= reply_lag:
            iss = max(iss, gs[0][j - reply_lag])
        issue[j] = iss
        for k in range(S):
            arr = iss + DISPATCH_S if k == 0 else rdy[k - 1][j] + clone_us * n / 1e6
            g = max(arr, ge[k][j - 1] + o[k][j - 1]) if j else arr
            if k < S - 1 and j - slots - 1 >= 0:  # the sender's host waits for its ring slot
                g = max(g, gs[k + 1][j - slots - 1] if k < S - 2 else ge[S - 1][j - slots - 1])
            gs[k][j] = g
            e = g + t[k][j]
            if k >= 1:
                e = max(e, axl[k - 1][j])
            ge[k][j] = e
            if k < S - 1:
                c0 = max(e, axl[k][j - 1] if j else 0.0)
                if j - slots >= 0:
                    c0 = max(c0, ge[k + 1][j - slots])
                rdy[k][j] = c0 + hop_us * n / 1e6
                axl[k][j] = rdy[k][j] + aux[k] * n / 1e6
        done[j] = ge[S - 1][j] + o[S - 1][j] + RETURN_S
    span = window_s or (done[-1] - issue[0])
    tok = sum(n for n, _ in seq)
    busy = {s: sum(t[k]) / span for k, s in enumerate(st)}
    return {"tok_s": tok / span, "span_s": span, "passes": P, "busy": busy, "binding": max(busy, key=busy.get),
            "inflight_mean": sum(d - i for d, i in zip(done, issue)) / span}


def _fed(stages: dict[int, list[dict]], head: dict[int, dict], b: int, budget: float) -> dict | None:
    """Intervals the binding stage was fed (R_b < FED_R, passes >= FED_TOK of a full step; else R_b alone):
    per stage the non-forward share X = 1 - F - R and its ms/step, and the passes' size."""
    rb = {r["ts"]: r for r in stages[b] if r["in_window"]}
    for rule, need_tok in ((f"R_{b} < {FED_R:g}, >= {FED_TOK:g} x a full step a pass", True), (f"R_{b} < {FED_R:g}", False)):
        sel = []
        for ts, r in rb.items():
            h = head.get(ts)
            if r["r"] is None or r["r"] >= FED_R or not h or not h["passes"]:  # R not measured: not known fed
                continue
            if need_tok and h["tok"] / h["passes"] < FED_TOK * budget:
                continue
            sel.append(ts)
        T = sum(rb[ts]["dt"] for ts in sel)
        if T >= FED_MIN_S:
            break
    else:
        return None
    sel = set(sel)
    out = {"rule": rule, "seconds": T, "tok_per_pass": sum(head[t]["tok"] for t in sel) / sum(head[t]["passes"] for t in sel),
           "stages": {}}
    for s, rows in stages.items():
        rr = [r for r in rows if r["in_window"] and r["ts"] in sel]
        dt = sum(r["dt"] for r in rr)
        if not dt:
            continue
        f = sum(r["f"] * r["dt"] for r in rr) / dt
        steps = sum(r["steps"] for r in rr)
        if any(r["r"] is None for r in rr):  # this stage's R not measured: its non-forward time is not modelled
            out["stages"][s] = {"F": f, "R": None, "X": None, "x_ms_step": None}
            continue
        rw = sum(r["r"] * r["dt"] for r in rr) / dt
        out["stages"][s] = {"F": f, "R": rw, "X": 1 - f - rw, "x_ms_step": 1e3 * (1 - f - rw) * dt / steps if steps else None}
    return out


# -- part 3: closed loop --------------------------------------------------------------------
def _decode_model(tp) -> dict | None:
    """Decode step time vs batch: per node the 10 s intervals' wall ms/step against rows a batch (those at >=
    DECODE_FIT_FROM of its mean batch: the range the bound extrapolates from), slope pooled within nodes; N0 = mean
    batch, t0 = mean wall ms/step (step-weighted, mean over nodes)."""
    rows = [r for r in _rows(tp, "SELECT node, dt, steps_per_s, rows_per_s, batches_per_s FROM atom_v_decode_iv")
            if r["steps_per_s"] and r["rows_per_s"] and r["batches_per_s"]]
    if not rows:
        return None
    nodes = sorted({r["node"] for r in rows})
    xs, ys, n0, t0 = [], [], [], []
    for nd in nodes:
        rr = [r for r in rows if r["node"] == nd]
        w = [r["steps_per_s"] * r["dt"] for r in rr]
        n0.append(sum(r["rows_per_s"] / r["batches_per_s"] * x for r, x in zip(rr, w)) / sum(w))
        t0.append(sum(r["dt"] for r in rr) / sum(w) * 1e3)
        rr = [r for r in rr if r["rows_per_s"] / r["batches_per_s"] >= DECODE_FIT_FROM * n0[-1]]
        if len(rr) < 3:
            continue
        n = [r["rows_per_s"] / r["batches_per_s"] for r in rr]
        t = [1e3 / r["steps_per_s"] for r in rr]
        mn, mt = statistics.fmean(n), statistics.fmean(t)
        xs += [x - mn for x in n]
        ys += [y - mt for y in t]
    sxx = sum(x * x for x in xs)
    if not sxx:
        return None
    return {"slope_ms_per_row": sum(x * y for x, y in zip(xs, ys)) / sxx, "N0": statistics.fmean(n0),
            "t0_ms": statistics.fmean(t0), "nodes": len(nodes), "intervals": len(rows), "r_batch_step": _corr(xs, ys)}


def _decode_at(dm: dict | None, r: float) -> tuple[float, float]:
    """Batch per node and step ms when arrivals scale by r: N = N0 r t(N) / t0 (Little), t(N) = t0 + s (N - N0)."""
    s, n0, t0 = dm["slope_ms_per_row"], dm["N0"], dm["t0_ms"]
    den = t0 - n0 * r * s
    if den <= 0:
        return float("inf"), float("inf")
    n = n0 * r * (t0 - s * n0) / den
    return n, t0 + s * (n - n0)


def _loop(lp: dict, dm: dict | None, levels: dict[str, float], measured: float) -> dict:
    """The closed-loop bounds (fixed point of lambda = C / cycle(lambda)) and the knee of each ceiling."""
    conc, lam0, lat, ttft, z = lp["conc"], lp["finished_per_s"], lp["latency_s"], lp["ttft_s"], lp["z_s"]
    pq, prun, park = lp["producer_queue_s"], lp["producer_running_s"], lp["store_park_s"]  # None: not measured
    dec = lat - ttft
    per_req = measured / lam0  # new tokens per finished request

    def cycle(lam: float, kept: float, slows: bool, cut: float = 0.0) -> float:
        slow = _decode_at(dm, lam / lam0)[1] / dm["t0_ms"] if slows else 1.0
        return (ttft - (pq or 0.0)) + kept - cut + dec * slow + z

    def bound(kept: float, slows: bool, cut: float = 0.0) -> float:
        lam = lam0
        for _ in range(400):
            lam = 0.5 * lam + 0.5 * conc / cycle(lam, kept, slows, cut)
        return lam

    out = {"conc": conc, "req_s": lam0, "inflight": lp["inflight"], "latency_s": lat, "ttft_s": ttft, "after_ttft_s": dec,
           "z_s": z, "think_per_req_s": lp["think_per_req_s"], "follow_ups": lp["follow_ups"], "requests": lp["requests"],
           "producer_queue_s": pq, "producer_running_s": prun, "store_park_s": park, "cycle_s": lat + z,
           "new_tok_per_req": per_req, "decode": dm, "bounds": {}, "knee": {}}
    scen = [("queue 0, decode unchanged", 0.0, False, 0.0), ("queue 0, decode slows", 0.0, True, 0.0),
            ("queue 0 but the Store-load park, decode unchanged", park, False, 0.0),
            ("queue 0 but the Store-load park, decode slows", park, True, 0.0),
            ("producer time 0, decode unchanged", 0.0, False, prun), ("producer time 0, decode slows", 0.0, True, prun)]
    for name, kept, slows, cut in scen:
        # a scenario that removes an unmeasured term is not computed (its bound would be today's rate)
        if (slows and not dm) or pq is None or kept is None or cut is None:
            continue
        lam = bound(kept, slows, cut)
        n, t = _decode_at(dm, lam / lam0) if slows else ((dm["N0"], dm["t0_ms"]) if dm else (None, None))
        out["bounds"][name] = {"req_s": lam, "new_tok_s": lam * per_req, "gain": lam / lam0 - 1, "cycle_s": conc / lam,
                               "decode_batch": n, "decode_step_ms": t}
    for k, tok in levels.items():
        if pq is None:  # the knee is the cycle without the producer queue
            break
        lam = tok / per_req
        out["knee"][k] = {"req_s": lam, "decode unchanged": lam * cycle(lam, 0.0, False),
                          "decode slows": lam * cycle(lam, 0.0, True) if dm else None}
    ka = out["knee"].get("A") or {}
    if ka:
        lo = min(x for x in (ka["decode unchanged"], ka["decode slows"]) if x is not None)
        hi = max(x for x in (ka["decode unchanged"], ka["decode slows"]) if x is not None)
        out["knee_range"] = [lo, hi]
        if conc < lo * (1 - KNEE_BAND):
            out["regime"] = "below the knee: the loop's demand caps the producer; a higher C can still add"
        elif conc > hi * (1 + KNEE_BAND):
            out["regime"] = "above the knee: the producer caps; a higher C only queues"
        else:
            out["regime"] = "at the knee: demand and the producer cap together"
    return out


# -- Store shrink ---------------------------------------------------------------------------
_NB = re.compile(r"\[numa-budget\](?:\[WARN\])? NUMA node (\d+): pins (\d+) GiB, keeps (\d+) GiB in reserve, of (\d+) GiB; "
                 r"(\d+) GiB free, (\d+) GiB page cache")
_CT = re.compile(r"compacting NUMA node (\d+) did not finish in (\d+) s")


LAUNCHER_GROUPS = {"owners_autosized": ("numa", "free_2m", "planned", "factor", "owners"),
                   "owners_fit": ("numa", "owners", "free_2m"), "owners": ("role", "host", "gib", "planned"),
                   "host": ("host",)}  # the named groups each overlay pattern needs (cli.overlay_check)


def _launcher_patterns() -> dict[str, re.Pattern]:
    """The overlay's Store launcher line patterns (named groups; module docstring), {} without an overlay."""
    from hostview.cli import overlay_logs

    return {k: re.compile(v) for k, v in overlay_logs("capacity").items()}


def _store_log(path: Path) -> dict | None:
    """One Store start log: per NUMA node free / page cache / pinned / reserve / total GiB before the Store started,
    a compaction that timed out; with the overlay's patterns the owners' autosize and the owners each node came up with."""
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return None
    pat = _launcher_patterns()
    numa: dict[int, dict] = {}
    for m in _NB.finditer(text):
        numa.setdefault(int(m.group(1)), {}).update(
            {"pins_gib": int(m.group(2)), "reserve_gib": int(m.group(3)), "total_gib": int(m.group(4)),
             "free_gib": int(m.group(5)), "page_cache_gib": int(m.group(6))})
    for m in _CT.finditer(text):
        numa.setdefault(int(m.group(1)), {})["compaction_timed_out_s"] = int(m.group(2))
    for m in pat["owners_autosized"].finditer(text) if "owners_autosized" in pat else ():
        numa.setdefault(int(m["numa"]), {}).update({"free_2m_gib": int(m["free_2m"]), "owners_planned_gib": int(m["planned"]),
                                                    "owners_factor": float(m["factor"]), "owners_gib": int(m["owners"])})
    for m in pat["owners_fit"].finditer(text) if "owners_fit" in pat else ():
        numa.setdefault(int(m["numa"]), {}).update({"owners_planned_gib": int(m["owners"]), "owners_gib": int(m["owners"]),
                                                    "owners_factor": 1.0, "free_2m_gib": int(m["free_2m"])})
    owners = [{"role": m["role"], "host": m["host"], "gib": int(m["gib"]), "planned_gib": int(m["planned"])}
              for m in (pat["owners"].finditer(text) if "owners" in pat else ())]
    if not numa and not owners:
        return None
    h = pat["host"].search(text) if "host" in pat else None
    return {"file": path.name, "host": h["host"] if h else None, "numa": numa, "owners": owners}


_NUMA_KEYS = ("free_gib", "page_cache_gib", "pins_gib", "reserve_gib", "total_gib", "compaction_timed_out_s",
              "free_2m_gib", "owners_factor", "owners_gib", "owners_planned_gib")


def _store_logs(run: str | None) -> list[Path]:
    d = Path(run) if run else None
    return sorted(d.glob("store-start.log")) + sorted(d.glob("store-d*.log")) if d and d.is_dir() else []


def store_start_nodes(run: str | None) -> list[dict]:
    """One flat dict per Store start log (an importer's ``atom.store_start`` instant args): file, host, per NUMA
    node k ``numa<k>_<key>`` (_NUMA_KEYS), per owner line i ``owner<i>_{role,host,gib,planned_gib}``."""
    out = []
    for f in _store_logs(run):
        nd = _store_log(f)
        if not nd:
            continue
        a: dict = {"file": nd["file"], "host": nd["host"] or ""}
        for k, x in sorted(nd["numa"].items()):
            a.update({f"numa{k}_{key}": x[key] for key in _NUMA_KEYS if x.get(key) is not None})
        for i, o in enumerate(nd["owners"]):
            a.update({f"owner{i}_{key}": o[key] for key in ("role", "host", "gib", "planned_gib")})
        out.append(a)
    return out


def _nodes_from_trace(tp) -> list[dict]:
    """_store_log's shape from the trace's ``atom.store_start`` instants ([] without them)."""
    rows = _rows(tp, "SELECT s.id, substr(a.key, 7) AS k, coalesce(a.int_value, a.real_value, a.string_value) AS x "
                     "FROM slice s JOIN args a USING (arg_set_id) WHERE s.name = 'atom.store_start' AND a.key GLOB 'debug.*'")
    by: dict[int, dict] = {}
    for r in rows:
        by.setdefault(r["id"], {})[r["k"]] = r["x"]
    out = []
    for _, a in sorted(by.items()):
        numa: dict[int, dict] = {}
        owners: dict[int, dict] = {}
        for k, x in a.items():
            m = re.fullmatch(r"numa(\d+)_(\w+)", k) or re.fullmatch(r"owner(\d+)_(\w+)", k)
            if m:
                (numa if k.startswith("numa") else owners).setdefault(int(m.group(1)), {})[m.group(2)] = x
        out.append({"file": a.get("file"), "host": a.get("host") or None, "numa": numa,
                    "owners": [owners[i] for i in sorted(owners)]})
    return out


def store_shrink(run: str | None, capacity: dict | None = None, tp=None) -> dict:
    """Why the Store came up below its plan: per Store node and NUMA node the free memory and page cache before the
    Store started, compaction, and the owners' autosize, from the trace's ``atom.store_start`` instants, else the
    kit's Store start logs; {"measured": False, "needs": ...} when neither has them."""
    if capacity is None and tp is not None:
        r = _rows(tp, "SELECT substr(a.key, 7) AS k, coalesce(a.real_value, a.int_value, a.string_value) AS x FROM slice s "
                      "JOIN args a USING (arg_set_id) WHERE s.name = 'atom.store_capacity' AND a.key GLOB 'debug.*'")
        capacity = {x["k"]: x["x"] for x in r} or None
    if capacity is None and run:
        try:
            from hostview.legacy.kit_run import store_capacity

            capacity = store_capacity(run)
        except Exception:  # noqa: BLE001 - no Store check: the ratio is not known
            capacity = {}
    cap = capacity or {}
    ratio = cap["usable_gib"] / cap["planned_gib"] if cap.get("usable_gib") and cap.get("planned_gib") else None
    out = {"usable_gib": cap.get("usable_gib"), "planned_gib": cap.get("planned_gib"), "have_gib": cap.get("have_gib"),
           "usable_over_plan": ratio, "short": ratio is not None and ratio < STORE_SHORT,
           "limiting_pool": cap.get("limiting_pool")}
    nodes = _nodes_from_trace(tp) if tp is not None else []
    src = "trace (atom.store_start)"
    if not nodes:
        nodes, src = [x for x in (_store_log(p) for p in _store_logs(run)) if x], "run dir Store start logs"
    if not nodes:
        out.update({"measured": False, "needs": (
            "per Store node and NUMA node before the Store started (free and page cache GiB, pinned + reserve, "
            "compaction, the owners' autosize): no atom.store_start instant in the trace and no Store start log "
            "in the run dir")})
        return out
    out["measured"] = True
    out["source"] = src
    out["nodes"] = nodes
    causes = []
    for nd in nodes:
        for k, x in sorted(nd["numa"].items()):
            need = (x.get("pins_gib") or 0) + (x.get("reserve_gib") or 0)
            free, pc = x.get("free_gib"), x.get("page_cache_gib") or 0
            f = x.get("owners_factor")
            # shrunk: autosized below plan; without autosize lines, free memory short of pinned + reserve
            if (f is not None and f >= 0.999) or (f is None and (free is None or free >= need)):
                continue
            # page cache: free memory alone was short of pinned + reserve, free + page cache was not
            by_pc = free is not None and free < need <= free + pc
            why = []
            if free is not None:
                why.append(f"free {free:,} GiB + page cache {pc:,} GiB before the start, {need:,} GiB needed (pinned + reserve)")
            if x.get("compaction_timed_out_s"):
                why.append(f"compaction did not finish in {x['compaction_timed_out_s']} s")
            causes.append({"file": nd["file"], "host": nd["host"], "numa": k, "factor": f,
                           "owners_gib": x.get("owners_gib"), "owners_planned_gib": x.get("owners_planned_gib"),
                           "free_gib": free, "page_cache_gib": pc, "need_gib": need, "page_cache": by_pc,
                           "why": "; ".join(why) or "free 2 MiB blocks short (the log printed no budget line)"})
    out["shrunk_numa"] = causes
    if causes and all(c["page_cache"] for c in causes):
        out["cause"] = "page cache: free memory short of the owners' pin while page cache held the rest"
    elif any(c["page_cache"] for c in causes):
        out["cause"] = "page cache on some NUMA nodes; the others were short of free 2 MiB blocks"
    elif causes:
        out["cause"] = "free 2 MiB blocks short, not page cache (memory used or fragmented)"
    else:
        out["cause"] = ("no NUMA node short of its owners' memory before the start"
                        + (": the shortfall is in the pool sizes" if out["short"] else ""))
    return out


# -- the ledger -----------------------------------------------------------------------------
POS, CTX = "position", "context"  # the context regressor: position work a pass, or sum of done + new


def ledger(tp, run_dir: str | None = None, *, budget: float | None = None, hop_us: float = 0.0,
           aux_us: list[float] | None = None, clone_us: float = 0.0, keep_rows: bool = False) -> dict:
    """The capacity ledger of the trace's point as a dict (see the module docstring); ``run_dir`` defaults to the trace's
    own (atom.contract). A part whose inputs are missing carries {"measured": False, "why": ...}."""
    tp.query("INCLUDE PERFETTO MODULE atom.capacity")
    run, point = _contract(tp)
    run = run_dir or run
    out: dict = {"version": LEDGER_VERSION, "run": run, "point": point}
    a = _rows(tp, "SELECT * FROM atom_cap_a")
    if not a:
        from hostview.coverage import ENGINE_CHANGE

        return {**out, "skipped": ("no PP stage engine metrics (atom:pp_stage_seconds_total arrives with "
                                   f"{ENGINE_CHANGE}); a device-busy share alone is an upper bound of compute")}
    a = a[0]
    b = a["binding_stage"]
    measured, T = a["measured_tok_s"], a["window_s"]
    head_all = _rows(tp, "SELECT * FROM atom_cap_head_scrape")
    # one producer: the node with the most passes in the window (the verdict's intervals, A's, pool the producers)
    prods: dict[str, float] = {}
    for h in head_all:
        prods[h["node"]] = prods.get(h["node"], 0.0) + (h["passes"] if h["in_window"] else 0.0)
    prod = max(sorted(prods), key=lambda n: prods[n]) if prods else None
    head_all = [h for h in head_all if h["node"] == prod]
    st_all = [r for r in _rows(tp, "SELECT * FROM atom_cap_stage_scrape") if prod is None or r["node"] == prod]
    stages: dict[int, list[dict]] = {}
    for r in st_all:
        stages.setdefault(r["stage"], []).append(r)
    head_win = {h["ts"]: h for h in head_all if h["in_window"]}
    ctx_ok = bool(head_win) and all(h["ctx"] is not None for h in head_win.values())
    hp = sum(h["passes"] for h in head_win.values())
    ht = sum(h["tok"] for h in head_win.values())
    w = _rows(tp, "SELECT ts, ts_end FROM atom_window")[0]
    t_lo = min([h["ts_prev"] for h in head_all] + [w["ts"]]) / 1e9 - 1
    t_hi = max([h["ts"] for h in head_all] + [w["ts_end"]]) / 1e9 + 1
    passes, psrc = log_passes(run, t_lo, t_hi, point)
    win_passes = [p for p in passes if w["ts"] / 1e9 <= p[0] < w["ts_end"] / 1e9]
    bsrc = "given"
    if not budget:
        budget, bsrc = token_budget(run)
    if not budget and win_passes:
        budget, bsrc = float(max(p[1] for p in win_passes)), "largest pass in the log"
    big = [h["tok"] / h["passes"] for h in head_win.values() if h["passes"] >= 5]
    if not budget and big:
        budget, bsrc = max(big), "largest 10 s mean tok/pass (a lower bound: the run dir does not say)"
    if not budget:
        budget, bsrc = FULL_STEP_TOK, f"default {FULL_STEP_TOK:,.0f}"
    inflight, isrc = _env_inflight(run, len(stages), point)
    full = [p for p in win_passes if p[1] >= FULL_PASS * budget]
    # context a new token, per regressor: over the window and over its full passes
    per_tok = {CTX: {"window": sum(h["ctx"] for h in head_win.values()) / ht if ctx_ok and ht else None,
                     "full passes": sum(p[2] for p in full) / sum(p[1] for p in full) if full else None},
               POS: {"window": sum(p[4] for p in win_passes) / sum(p[1] for p in win_passes) if win_passes else None,
                     "full passes": sum(p[4] for p in full) / sum(p[1] for p in full) if full else None}}
    out["inputs"] = {"window_s": T, "producer": prod, "producers": sorted(prods), "budget_tok": budget, "budget_source": bsrc,
                     "inflight": inflight,
                     "inflight_source": isrc, "passes_log": psrc, "window_log_passes": len(win_passes),
                     "context_track": ctx_ok, "head_scrapes": len(head_win), "context_per_new_tok": per_tok,
                     "run_dir_readable": bool(run and Path(run).is_dir())}

    # part 1: pass time
    fits: dict[str, dict] = {}
    origin_ts = min(r["ts_prev"] for r in st_all) if st_all else None
    if passes and origin_ts is not None:
        i0 = float(bisect_right([p[0] for p in passes], origin_ts / 1e9))
        for kind, col in ((POS, 4), (CTX, 2)):
            lf = _fifo_fit(stages, _log_knots(passes, col), i0)
            if lf:
                fits[f"10 s, FIFO on the per-pass log, {kind}"] = {"kind": kind, "source": psrc, "stages": lf}
    f30 = {r["stage"]: r for r in _rows(tp, "SELECT * FROM atom_cap_fit30")}
    if f30:
        fits["30 s, unaligned, context"] = {"kind": CTX, "stages": f30,
                                            "source": "atom_cap_fit30 (atom.stagefit's ok 30 s intervals: ms/step on tok/step, ctx/step)"}
    if not fits:
        return {**out, "skipped": "no pass-time fit (no per-pass log and no 30 s interval with context)"}
    primary = next(iter(fits))
    kind, fit = fits[primary]["kind"], fits[primary]["stages"]
    poor = sorted(s for s in stages if s not in fit or (fit[s].get("r2") or 0) < FIT_MIN_R2)
    poor_why = ("pass-time fit poor on stage " + ", ".join(f"{s} (R2 {fit[s]['r2']:.2f})" if s in fit else f"{s} (none)" for s in poor)
                + f" < {FIT_MIN_R2:g}: its time does not follow its passes' tokens") if poor else ""
    xw = per_tok[kind]["window"]
    sizes = [p[1] for p in win_passes]
    ps = {"passes": len(sizes), "min": min(sizes), "p5": _pct(sizes, 5), "p50": _pct(sizes, 50), "p95": _pct(sizes, 95),
          "max": max(sizes), "full_share": len(full) / len(sizes),
          "small_share": sum(n < SMALL_PASS for n in sizes) / len(sizes)} if sizes else None
    fb = fit.get(b) or {}
    if ps:
        validity = (f"linear per pass over the passes the window ran ({ps['min']:,}..{ps['max']:,} new tokens, "
                    f"{ps['full_share']:.0%} full): " + ("a full step is inside" if full else
                                                        f"no pass reached a full step {budget:,.0f}: C extrapolates"))
    else:
        hi = fb.get("tok_max")
        validity = (f"30 s means {fb.get('tok_min') or 0:,.0f}..{hi or 0:,.0f} new tokens a step: a full step {budget:,.0f} is "
                    + ("inside" if hi and budget <= hi else "an extrapolation"))
    out["fit"] = {"primary": primary, "kind": kind, "binding_stage": b, "validity": validity, "pass_sizes": ps,
                  "poor_stages": poor,
                  "methods": {k: {"kind": v["kind"], "source": v["source"],
                                  "stages": {s: {kk: vv for kk, vv in x.items() if kk != "rows"} for s, x in v["stages"].items()}}
                              for k, v in fits.items()}}

    # part 2: ceilings
    lv: dict[str, float] = {"A": a["a_tok_s"]}
    out["A"] = {"tok_s": a["a_tok_s"], "us_tok": a["us_tok"], "stage": b, "F": a["f"], "R": a["r"], "X": a["x"],
                "measured_over": a["measured_over_a"],
                "fifo_tok_s": fb["tok"] / fb["gpu_s"] if fb.get("gpu_s") else None,
                "source": "atom_cap_a: the head's new tokens / the binding stage's GPU s over the window"}
    cmeth = {}
    for name, ff in fits.items():
        for where, xx in per_tok[ff["kind"]].items():
            if xx is None:
                continue
            tms = {s: _t_ms(v, budget, xx * budget) for s, v in ff["stages"].items()}
            slow = max(tms, key=tms.get)
            cmeth[f"{name} @ {where}"] = {"tok_s": budget / tms[slow] * 1e3, "stage": slow, "ms_step": tms[slow],
                                          "context_per_tok": xx, "stage_b_tok_s": budget / tms[b] * 1e3 if b in tms else None}
    ckey = next((k for k in (f"{primary} @ window", f"{primary} @ full passes") if k in cmeth), None)
    if poor:
        out["C"] = {"measured": False, "why": poor_why}
    elif ckey:
        vals = [x["tok_s"] for x in cmeth.values()]
        out["C"] = {**cmeth[ckey], "method": ckey, "budget_tok": budget, "range": [min(vals), max(vals)], "methods": cmeth,
                    "full_passes": len(full)}
        lv["C"] = out["C"]["tok_s"]
    else:
        out["C"] = {"measured": False, "why": "no context track and no per-pass log: a full step's context is unknown"}
    fed = _fed(stages, head_win, b, budget)
    if fed and b in fed["stages"]:
        xb = fed["stages"][b]["X"]
        out["B1"] = {"tok_s": a["a_tok_s"] * (1 - xb), "F_reach": 1 - xb, "fed": fed}
        lv["B1"] = out["B1"]["tok_s"]
    elif a["r"] is None:
        out["B1"] = {"measured": False, "why": f"R_{b} (upstream wait) not measured: no upstream-wait part, no fed interval"}
    else:
        out["B1"] = {"measured": False, "why": f"under {FED_MIN_S:.0f} s of intervals with R_{b} < {FED_R:g}"}
    o_ms = {s: x["x_ms_step"] or 0.0 for s, x in fed["stages"].items()} if fed else {}
    o_tok = fed["tok_per_pass"] if fed else 1.0
    kw = {"inflight": inflight, "hop_us": hop_us, "aux_us": aux_us, "clone_us": clone_us}
    hop_note = (f"PP hop: {hop_us:g} us a token blocking, aux {aux_us or 0} us, clone {clone_us:g} us"
                if hop_us or aux_us or clone_us else "no PP hop transfer modelled: an upper bound")
    if win_passes and not poor:
        seq = [(float(p[1]), float(p[4] if kind == POS else p[2])) for p in win_passes]
        sat = pipeline(seq, fit, o_ms, o_tok, **kw)
        sat0 = pipeline(seq, fit, {}, 1.0, **kw)
        out["B2"] = {"tok_s": sat["tok_s"], "binding": sat["binding"], "F_binding": sat["busy"][sat["binding"]],
                     "without_nonforward_tok_s": sat0["tok_s"], "inflight": inflight, "slots": RING_SLOTS,
                     "reply_lag": REPLY_LAG, "transfer": hop_note, "o_ms_step": o_ms, "o_tok": o_tok}
        lv["B2"] = sat["tok_s"]
        if xw:
            nfull = max(1, round(sum(p[1] for p in win_passes) / budget))
            fs = pipeline([(budget, xw * budget)] * nfull, fit, o_ms, o_tok, **kw)
            out["C_pipeline"] = {"tok_s": fs["tok_s"], "binding": fs["binding"], "F_binding": fs["busy"][fs["binding"]],
                                 "transfer": hop_note}
    else:
        out["B2"] = {"measured": False, "why": "no per-pass log in the run dir (the pass sequence)" if not win_passes
                     else poor_why}
    out["measured_tok_s"] = measured
    out["levels"] = {k: {"tok_s": v, "measured_over": measured / v} for k, v in lv.items() if v}

    # the binding stage's wall in points of its own full-step rate (sums to 100 up to the fit's residual)
    if fb.get("a_ms") is not None and xw and b not in poor and a["r"] is not None:  # the wall split needs R
        cb = budget / _t_ms(fb, budget, xw * budget) * 1e3
        p_fixed = max(0.0, hp - ht / budget) * fb["a_ms"] / 1e3 / T
        F, R, X = a["f"], a["r"], a["x"]
        useful = measured / cb
        out["wall"] = {"C_b": cb, "stage": b,
                       "pts": {"computed at the full-step rate": 100 * useful, "partial-pass fixed cost (inside F)": 100 * p_fixed,
                               "R: waiting for upstream": 100 * R, "X: other": 100 * X,
                               "residual (fit)": 100 * (1 - useful - p_fixed - (1 - F))},
                       "tok_s_order_free": {"partial-pass fixed cost": p_fixed * cb, "R": R * cb, "X": X * cb},
                       "tok_s_C_then_A": {"C_b - A": cb - a["a_tok_s"], "R": R * a["a_tok_s"], "X": X * a["a_tok_s"]},
                       "fixed_share_of_gap": [p_fixed * cb / (cb - measured), (cb - a["a_tok_s"]) / (cb - measured)]
                       if cb > measured else None}

    # part 3: closed loop
    lp = _rows(tp, "SELECT * FROM atom_cap_loop")
    if lp and lp[0]["finished_per_s"] and lp[0]["z_s"] is not None and lp[0]["z_s"] < 0:
        out["loop"] = {"measured": False, "why": f"more requests in service ({lp[0]['inflight']:.0f}) than the point's C "
                       f"({lp[0]['conc']:.0f}): requests overlap in a conversation, the client is not a closed loop of C"}
    elif lp and lp[0]["finished_per_s"] and lp[0]["z_s"] is not None and lp[0]["latency_s"] is not None:
        dm = _decode_model(tp)
        out["loop"] = _loop(lp[0], dm, {k: v for k, v in lv.items() if k in ("A", "B1", "B2", "C")}, measured)
        bl = out["loop"]["bounds"]
        cen = bl.get("queue 0, decode slows") or bl.get("queue 0, decode unchanged")
        if cen:
            out["levels"]["closed-loop bound"] = {"tok_s": cen["new_tok_s"], "measured_over": measured / cen["new_tok_s"]}
            pts = [max(0.0, 100 * (1 - x["new_tok_s"] / a["a_tok_s"])) for k, x in bl.items() if k.startswith("queue 0")]
            out["loop"]["demand_pts_of_A"] = {"central": max(0.0, 100 * (1 - cen["new_tok_s"] / a["a_tok_s"])),
                                              "range": [min(pts), max(pts)]}
    else:
        out["loop"] = {"measured": False, "why": "no client records or no point concurrency in the trace"}

    try:  # the Store's start logs only: a failure there keeps the rest of the ledger
        out["store"] = store_shrink(run, tp=tp)
    except Exception as e:  # noqa: BLE001 - said in the ledger
        out["store"] = {"measured": False, "needs": f"Store shrink not computed: {type(e).__name__}: {e}"}
    if keep_rows:
        out["fit_rows"] = {k: {s: x.get("rows") for s, x in v["stages"].items()} for k, v in fits.items()}
    return out


# -- rendering ------------------------------------------------------------------------------
def _k(x: float | None) -> str:
    return "-" if x is None else f"{x:,.0f}"


def render_md(led: dict) -> str:
    """The ledger as a Markdown section (the verdict page can append it)."""
    if led.get("skipped"):
        return f"## Capacity ledger\n\nnot measured: {led['skipped']}\n"
    m, inp, A, C, B1, B2 = led["measured_tok_s"], led["inputs"], led["A"], led["C"], led["B1"], led["B2"]
    L = ["## Capacity ledger", "",
         (f"Producer computed {m:,.0f} new tok/s over {inp['window_s']:,.0f} s; a full step {inp['budget_tok']:,.0f} tokens "
          f"({inp['budget_source']}); passes: {inp['passes_log']}; PP in-flight cap {inp['inflight']} ({inp['inflight_source']})."
          + (f" {len(inp['producers'])} producers: the fit and the pipeline read {inp['producer']} (most passes); A and the "
             "closed loop pool them." if len(inp.get("producers") or []) > 1 else "")), "",
         "| level | new tok/s | measured / level | definition |", "|---|---|---|---|"]
    defs = {
        "C": "full steps at F = 1, the slowest stage there" + (
            f" (stage {C['stage']}, {C['method']}; methods {_k(C['range'][0])}..{_k(C['range'][1])})" if C.get("range") else ""),
        "A": f"stage {A['stage']} at F = 1, the window's pass mix ({A['us_tok']:.3f} us a new token)",
        "B1": "A x the reachable F" + (f" {B1['F_reach']:.3f} (fed: {B1['fed']['rule']}, {B1['fed']['seconds']:.0f} s)"
                                       if B1.get("F_reach") else ""),
        "B2": "pipeline model, the window's passes back to back" + (f" ({B2['transfer']})" if B2.get("transfer") else ""),
        "closed-loop bound": "the point's C with the producer queue gone, the decode slowing with its batch"
        + ("; above A: the loop does not cap this point" if (led["levels"].get("closed-loop bound") or {}).get("tok_s", 0)
           > A["tok_s"] else "")}
    for k in ("C", "A", "B1", "B2", "closed-loop bound"):
        x = led["levels"].get(k)
        if x:
            L.append(f"| {k} | {_k(x['tok_s'])} | {x['measured_over']:.1%} | {defs[k]} |")
        else:
            why = (led.get(k) or {}).get("why") or (led.get("loop") or {}).get("why") or "inputs missing"
            L.append(f"| {k} | - | - | not measured: {why} |")
    f = led["fit"]
    pos = f["kind"] == POS
    L += ["", f"Pass time per stage ({f['primary']}; {f['validity']}):", "",
          "| stage | a ms | b us/new tok | c " + ("ps/(new tok x position)" if pos else "ns/context tok")
          + " | R2 | lag (passes) | split-half measured / predicted |", "|---|---|---|---|---|---|---|"]
    for s, x in sorted(f["methods"][f["primary"]]["stages"].items()):
        sh = x.get("split_half") or {}
        L.append(f"| {s}{' (binding)' if s == f['binding_stage'] else ''} | {x['a_ms']:.1f} +- {x['se_a_ms'] or 0:.1f} | "
                 f"{x['b_us']:.3f} +- {x['se_b_us'] or 0:.3f} | {x['c_ns'] * (1e3 if pos else 1):.2f} | {x['r2']:.3f} | "
                 f"{x.get('lag', '-')} | " + (" / ".join(f"{v['total']:.3f}" for v in sh.values()) if sh else "-") + " |")
    if f.get("poor_stages"):
        L += ["", (f"Poor fits (R2 < {FIT_MIN_R2:g}) on stage {', '.join(map(str, f['poor_stages']))}: C, B2 and the wall "
                   "split are not derived from them.")]
    oth = [f"{k}: stage {f['binding_stage']} a {v['stages'][f['binding_stage']]['a_ms']:.1f} ms, b "
           f"{v['stages'][f['binding_stage']]['b_us']:.3f} us, R2 {v['stages'][f['binding_stage']]['r2']:.3f}"
           for k, v in f["methods"].items() if k != f["primary"] and f["binding_stage"] in v["stages"]]
    if oth:
        L += ["", "Other fits: " + "; ".join(oth) + "."]
    wl = led.get("wall")
    if wl:  # a negative loss part is shown as 0, never subtracted; the fit's residual keeps its sign
        neg = {k: v for k, v in wl["pts"].items() if v < 0 and not k.startswith("residual")}
        L += ["", f"Stage {wl['stage']}'s wall in points of its full-step rate {wl['C_b']:,.0f} new tok/s: "
              + "; ".join(f"{k} {0.0 if k in neg else v:.2f}" for k, v in wl["pts"].items()) + "."
              + "".join(f" {k} computed {v:.2f}: shown as 0." for k, v in neg.items())]
    lp = led.get("loop") or {}
    if lp.get("bounds"):
        sp = lp["store_park_s"]
        L += ["", (f"Closed loop: C {lp['conc']:.0f}, {lp['inflight']:.1f} in service, {lp['req_s']:.3f} req/s, out of "
                   f"service Z {lp['z_s']:.2f} s (think {lp['think_per_req_s']:.2f} s a request); producer queue "
                   f"{lp['producer_queue_s']:.2f} s (Store-load park "
                   + ("not measured" if sp is None else f"{sp:.2f} s") + f" of it); {lp.get('regime', '')}."), "",
              "| bound | req/s | new tok/s | vs now |", "|---|---|---|---|"]
        L += [f"| {k} | {x['req_s']:.2f} | {x['new_tok_s']:,.0f} | {x['gain']:+.1%} |" for k, x in lp["bounds"].items()]
        L += ["", "Knee N* (a ceiling's req/s x the cycle without the producer queue; decode unchanged - slowing): " + "; ".join(
            f"{k} {x['decode unchanged']:.0f}" + (f"-{x['decode slows']:.0f}" if x.get("decode slows") else "")
            for k, x in lp["knee"].items())]
    elif lp.get("conc") is not None and lp.get("producer_queue_s") is None:
        L += ["", "Closed loop: bounds and knee not measured: the producer queue time (atom:request_queue_time_seconds of "
                  "the prefill server) is absent, and every bound removes it."]
    st = led.get("store") or {}
    if st.get("usable_over_plan") is not None:
        L += ["", f"Store: usable {st['usable_gib']:,.0f} of {st['planned_gib']:,.0f} GiB planned ({st['usable_over_plan']:.3f}); "
              + (f"cause: {st['cause']}" if st.get("measured") else "cause not measured: the run dir has no Store start logs")]
        L += [f"- {c['file']} NUMA {c['numa']}: " + (f"owners x{c['factor']:.3f} = {c['owners_gib']:,} of "
                                                       f"{c['owners_planned_gib']:,} GiB; " if c["factor"] is not None else "")
              + c["why"] for c in st.get("shrunk_numa") or []]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hostview.capacity", description=__doc__.split("\n")[0])
    ap.add_argument("trace")
    ap.add_argument("--run", help="the kit run dir (default: the trace's own)")
    ap.add_argument("--budget", type=float, help="tokens a full step (default: the run's max-num-batched-tokens)")
    ap.add_argument("--hop-us", type=float, default=0.0, help="PP hop transfer that blocks the receiver, us a token")
    ap.add_argument("--aux-us", help="per hop, comma list: transfer that lands before the receiver's forward ends, us a token")
    ap.add_argument("--clone-us", type=float, default=0.0, help="the receiver's local copy, us a token")
    ap.add_argument("--json")
    ap.add_argument("--md")
    args = ap.parse_args(argv)
    from hostview.cli import _tp

    tp = _tp(args.trace)
    try:
        led = ledger(tp, args.run, budget=args.budget, hop_us=args.hop_us, clone_us=args.clone_us,
                     aux_us=[float(x) for x in args.aux_us.split(",")] if args.aux_us else None)
    finally:
        tp.close()
    md = render_md(led)
    if args.json:
        Path(args.json).write_text(json.dumps(led, indent=1, default=str))
    if args.md:
        Path(args.md).write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Session turns and avoidable prefill per request, from the client's request records (``atom.sessions``).

``python -m hostview.sessions TRACE [TRACE_B] [--records profile_export.jsonl] [--json]``

Each window request (aiperf profiling phase, start inside the profiling window) is paired with turn - 1 of its
session instance (aiperf ``x_correlation_id``). Per turn: computed = ISL - cached tokens, growth = ISL - the
previous ISL, lost = the previous ISL - cached (the previous prompt the producer did not find cached). The
avoidable part of computed is split into big prefix losses (lost >= 4,096 tokens after the previous turn ended:
the prefix was evicted or not found; an upper bound) and draft window rebuilds (a turn that grew less than the
draft window yet computed one window). ``sql/atom/sessions.sql`` holds every definition; this module reports it.

Sources, in order: the trace's request slices when they carry ``x_correlation_id``; else the aiperf records
(``--records``, or the ``profile_export.jsonl`` of the run / point the trace names), streamed into a request-only
trace with the trace's window; else the trace's slices paired by conversation (replays of one conversation get
mixed: ``pairing`` says so). Two traces: both reports, the computed-per-request split between them and the same
logical turns side by side.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import resource
import shutil
import sys
import tempfile
import time
from pathlib import Path

MODULE = "atom.sessions"
AVOIDABLE_COLS = ("requests", "computed", "small_growth", "at_floor", "rebuild_tok", "big_n", "big_tok")
LEGACY_COLS = ("requests", "computed", "rebuild_tok", "big_n", "big_tok", "rebuild_share", "big_share", "avoidable_share")
FOLLOW = ("big_loss", "block_tail", "covered", "draft_rebuild", "mid_loss", "shorter")
# A record's first fields (read_records: aiperf.Record); the slice args add the importer's names (request_args).
REC_FIELDS = ("t0", "t1", "profiling", "instance", "parent", "conversation", "turn", "depth", "isl", "osl", "cached",
              "ttft_ms", "latency_ms", "cancelled")
COVERAGE_OK = 0.02  # records whose window requests differ from the trace's request slices by more are not used
REC_MATCH_OK = 0.98  # ... and records used only when they match this share of the trace's window requests one to one
REC_MATCH_TOL_NS = 1_000_000  # a match: the same ISL and cached tokens, the start within this (after a clock offset)
REC_OFFSET_MIN_N = 20  # a clock offset needs this many requests unique by (ISL, cached) on both sides ...
REC_OFFSET_AGREE = 0.5  # ... this share of them within REC_MATCH_TOL_NS of their median start difference


def read_records(path: str | Path) -> tuple[list[tuple], dict]:
    """The records of an aiperf profile_export.jsonl that have a start and an end, sorted by start: aiperf.Record
    tuples, whose first fields are REC_FIELDS (one streaming reader for the importer and this module)."""
    from hostview.aiperf import read_records as read_all

    recs, st = read_all(path)
    out = [r for r in recs if r.t1]
    out.sort(key=lambda r: tuple(-1 if x is None else x for x in r[: len(REC_FIELDS)]))  # cached may be None
    stats = {"lines": st["lines"], "bad_lines": st["bad_lines"], "no_times": st["no_start"] + len(recs) - len(out),
             "records": len(out), "profiling": sum(1 for r in out if r[2])}
    return out, stats


def request_args(r: tuple) -> dict:
    """A record's request slice args: the importer's names, plus the session instance and its parent."""
    a = {"isl": r[8], "osl": r[9], "cached_tokens": r[10], "ttft_ms": round(r[11], 1), "latency_ms": round(r[12], 1),
         "conversation": r[5], "turn": r[6], "agent_depth": r[7], "phase": "profiling" if r[2] else "warmup",
         "cancelled": r[13], "x_correlation_id": r[3], "parent_correlation_id": r[4]}
    if r[10] is None:  # the record has no cached tokens: no arg, so readers see NULL (not measured), never 0
        del a["cached_tokens"]
    return a


def write_request_lanes(w, parent: int, records: list[tuple]) -> int:
    """Request slices on lanes under ``parent`` (a lane takes the next request after its last one ended);
    records sorted by start. Returns the lane count."""
    free: list[tuple[int, int]] = []  # (end, lane) of the lanes in use
    tracks: list[int] = []
    for r in records:
        if free and free[0][0] <= r[0]:
            lane = heapq.heappop(free)[1]
        else:
            lane = len(tracks)
            tracks.append(w.track(parent, f"slot {lane:03d}", rank=lane))
        heapq.heappush(free, (r[1], lane))
        w.slice(tracks[lane], r[0], r[1] - r[0], "request" if r[2] else "request (warm-up)", request_args(r))
    return len(tracks)


def write_request_trace(records: list[tuple], out: str, window: tuple[int, int], conc: int | None = None) -> int:
    """A request-only trace: the profiling window (epoch ns) and one slice per record, as the importer names them."""
    from hostview.trace.writer import TraceWriter, node_pid

    with TraceWriter(out) as w:
        w.clock_identity(min(window[0], records[0][0]) if records else window[0])
        run = w.process(node_pid(511, 1), "run", ["role=run"], rank=0)
        w.slice(w.track(run, "run phases"), window[0], window[1] - window[0], "profiling window", {"conc": conc or 0})
        up = w.process(node_pid(510, 1), "client · requests (aiperf, one lane per in-flight slot)", ["role=client"], rank=5)
        return write_request_lanes(w, up, records)


def _rows(tp, sql: str) -> list[dict]:
    return [dict(r.__dict__) for r in tp.query(sql)]


def _tp(trace: str):
    from hostview.cli import _tp as open_tp

    return open_tp(trace)


def _meta(tp) -> dict:
    """The trace's window (ns), C and the aiperf records of the run / point it names (None when absent)."""
    m: dict = {"window": None, "window_name": None, "conc": None, "records": None, "label": None}
    w = _rows(tp, "SELECT name, ts, dur, EXTRACT_ARG(arg_set_id, 'debug.conc') AS conc FROM slice "
                  "WHERE name IN ('full window', 'profiling window') ORDER BY name = 'full window' DESC, ts")
    if w:  # the point's window (atom_sess_window); C is an arg of the profiling window
        m["window"], m["window_name"] = (w[0]["ts"], w[0]["ts"] + w[0]["dur"]), w[0]["name"]
        m["conc"] = next((int(x["conc"]) for x in w if x["conc"]), None)
    k = _rows(tp, "SELECT EXTRACT_ARG(arg_set_id, 'debug.run') AS run, EXTRACT_ARG(arg_set_id, 'debug.point') AS point "
                  "FROM slice WHERE name = 'atom.contract' AND EXTRACT_ARG(arg_set_id, 'debug.run') IS NOT NULL LIMIT 1")
    if k and k[0]["run"] and k[0]["point"]:
        m["label"] = f"{Path(k[0]['run']).name} {k[0]['point']}"
        f = Path(k[0]["run"]) / "points" / k[0]["point"] / "profile_export.jsonl"
        m["records"] = str(f) if f.is_file() else None
    return m


def summarize(tp, turns: bool = False) -> dict:
    """The module's tables of one loaded trace; {} when it has no window request."""
    tp.query(f"INCLUDE PERFETTO MODULE {MODULE}")
    s = _rows(tp, "SELECT * FROM atom_sess_summary")
    if not s:
        return {}
    res = {"summary": s[0], "param": _rows(tp, "SELECT * FROM atom_sess_param")[0],
           "classes": _rows(tp, "SELECT * FROM atom_sess_class"),
           "bands": _rows(tp, "SELECT * FROM atom_sess_band"), "minutes": _rows(tp, "SELECT * FROM atom_sess_minute"),
           "big_kind": _rows(tp, "SELECT * FROM atom_sess_big_kind"),
           "loop": (_rows(tp, "SELECT * FROM atom_sess_loop") or [{}])[0]}
    if turns:
        res["turns"] = _rows(tp, "SELECT conversation, turn, instance, t_s, age_s, idle_s, gap_s, ttft_s, class, lost, "
                                 "kids FROM atom_sess_turn WHERE prev_id IS NOT NULL AND turn > 0")
    return res


def from_records(records: str, window: tuple[int, int] | None = None, conc: int | None = None, turns: bool = False,
                 keep: str | None = None, loaded: tuple[list[tuple], dict] | None = None) -> dict:
    """The module's tables from aiperf records: streamed into a request-only trace (``keep``: its path, else a
    temporary file), window = the given one, else the profiling records' start span; ``loaded``: read_records' result."""
    t = time.time()
    recs, stats = loaded or read_records(records)
    timing = {"read_s": time.time() - t}
    if not recs:
        return {"notes": [f"not measured: {records} has no request record"]}
    if window is None:
        prof = [r[0] for r in recs if r[2]] or [r[0] for r in recs]
        window = (min(prof), max(prof))
    shm = "/dev/shm" if os.access("/dev/shm", os.W_OK) else None
    tmp = None if keep else tempfile.mkdtemp(prefix="atom-sessions-", dir=shm)
    out = keep or os.path.join(tmp, "requests.pftrace")
    try:
        t = time.time()
        lanes = write_request_trace(recs, out, window, conc)
        timing["write_s"] = time.time() - t
        del recs
        t = time.time()
        tp = _tp(out)
        try:
            res = summarize(tp, turns)
        finally:
            tp.close()
        timing["query_s"] = time.time() - t
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    res["records"] = {**stats, "lanes": lanes, "path": str(records)}
    res["timing"] = timing
    return res


def load(trace: str | None = None, records: str | None = None, window: tuple[int, int] | None = None,
         conc: int | None = None, turns: bool = False, keep: str | None = None) -> dict:
    """One point's session numbers from the first source that pairs by instance (module docstring)."""
    t0 = time.time()
    res: dict = {}
    reqs: list[tuple[int, int, int]] = []
    if trace:
        tp = _tp(trace)
        try:
            res = summarize(tp, turns)
            meta = _meta(tp)
            reqs = [(x["ts"], x["isl"], x["cached"] or 0) for x in _rows(tp, "SELECT ts, isl, cached FROM atom_sess_turn")]
        finally:
            tp.close()
        label = meta["label"] or Path(trace).stem
        if res and res["summary"]["pairing"] == "instance":
            res["source"], res["label"] = "trace request slices", label
            res["timing"] = {"total_s": time.time() - t0}
            return res
        records = records or meta["records"]
        own_window = window is None
        wname = "given window" if window else f"{meta['window_name']} of {trace}"
        window, conc = window or meta["window"], conc or meta["conc"]
        if not records:
            if not res:
                why = "no client request in its window" if meta["window"] else "no profiling window"
                return {"label": label, "notes": [f"not measured: the trace has {why} and no aiperf records were found"]}
            res["source"], res["label"] = "trace request slices (no instance id; no aiperf records found)", label
            res["notes"] = [("pairing by conversation: replays of one conversation pair with each other; re-import with "
                             "x_correlation_id on the request slices, or pass --records")]
            return res
    if not records:
        return {"notes": ["not measured: no trace and no aiperf records"]}
    loaded = None
    if trace and own_window and reqs and window:  # the same one-to-one check as the verdict (avoidable)
        loaded = read_records(records)
        m = match_records(loaded[0], reqs)
        if m["rate"] is not None and m["rate"] < REC_MATCH_OK:
            why = (f"aiperf records {records} not used: they match {m['matched']:,} of the trace's "
                   f"{m['requests']:,} window requests ({m['rate']:.1%}, under {REC_MATCH_OK:.0%})")
            print(f"sysprof sessions: {why}", file=sys.stderr)
            if not res:
                return {"label": label, "notes": [f"not measured: {why}"]}
            res["source"], res["label"] = "trace request slices (conversation pairing)", label
            res["notes"] = [f"{why}; pairing by conversation"]
            return res
        if m["offset_ns"]:
            window = (window[0] - m["offset_ns"], window[1] - m["offset_ns"])
            wname += f", records clock {m['offset_ns'] / 1e9:+.3f} s off the trace's (matched after it)"
    rec = from_records(records, window, conc, turns, keep, loaded=loaded)
    rec["source"] = f"aiperf records {records}" + (f"; {wname}" if trace else "")
    rec["label"] = label if trace else Path(records).parent.name
    if res.get("summary"):  # the trace's own conversation pairing, as the verdict read it before
        rec["conversation_pairing"] = {k: res["summary"][k] for k in LEGACY_COLS}
    rec.setdefault("timing", {})["total_s"] = time.time() - t0
    return rec


def match_records(recs: list[tuple], reqs: list[tuple[int, int, int]]) -> dict:
    """The trace's window requests (start ns, ISL, cached tokens) matched one to one to profiling records of the same ISL
    and cached tokens starting within REC_MATCH_TOL_NS, after a clock offset: the median start difference (trace -
    record) of the requests unique by (ISL, cached) on both sides, when REC_OFFSET_MIN_N of them agree on it."""
    by: dict[tuple[int, int], list[int]] = {}
    for r in recs:
        if r[2]:
            by.setdefault((r[8], r[10] or 0), []).append(r[0])
    want: dict[tuple[int, int], list[int]] = {}
    for ts, isl, cached in reqs:
        want.setdefault((isl, cached), []).append(ts)
    d = sorted(ts[0] - by[k][0] for k, ts in want.items() if len(ts) == 1 and len(by.get(k, ())) == 1)
    off = d[len(d) // 2] if len(d) >= REC_OFFSET_MIN_N else 0
    if abs(off) <= REC_MATCH_TOL_NS or sum(abs(x - off) <= REC_MATCH_TOL_NS for x in d) < REC_OFFSET_AGREE * len(d):
        off = 0
    matched = 0
    for k, ts in want.items():  # both sides sorted: the greedy pairing is the largest one-to-one match
        rs, i, j = sorted(by.get(k, ())), 0, 0
        ts.sort()
        while i < len(ts) and j < len(rs):
            dt = ts[i] - (rs[j] + off)
            if abs(dt) <= REC_MATCH_TOL_NS:
                matched, i, j = matched + 1, i + 1, j + 1
            elif dt > 0:
                j += 1
            else:
                i += 1
    return {"matched": matched, "requests": len(reqs), "rate": matched / len(reqs) if reqs else None,
            "offset_ns": off, "unique": len(d)}


def avoidable(tp, records: str | None = None) -> dict | None:
    """P8's inputs for the verdict (AVOIDABLE_COLS plus pairing, match_rate and source): from the trace when it
    pairs by instance, else from the aiperf records (given, or the run / point's), else the trace. The records are
    used only when they match REC_MATCH_OK of the trace's window requests one to one (match_records) and their window
    count is within COVERAGE_OK of the trace's; else the fallback says why, with the match rate. A torn records file
    that passes is used at confidence E (warning); a trace without request slices to check them against too."""
    tp.query(f"INCLUDE PERFETTO MODULE {MODULE}")
    r = _rows(tp, "SELECT * FROM atom_sess_avoidable")
    par = _rows(tp, "SELECT * FROM atom_sess_param")[0]
    if r and r[0]["pairing"] == "instance":
        return {**r[0], "source": "trace request slices", "param": par}
    meta = _meta(tp)
    path = records or meta["records"]
    why = "no aiperf records found (the run / point's profile_export.jsonl)" if not path else "the trace has no window"
    if path and meta["window"]:
        recs, st = read_records(path)
        reqs = [(x["ts"], x["isl"], x["cached"] or 0) for x in _rows(tp, "SELECT ts, isl, cached FROM atom_sess_turn")]
        m = match_records(recs, reqs)
        off = m["offset_ns"]
        tail = f"; {st['bad_lines']:,} unreadable lines (a torn file)" if st.get("bad_lines") else ""
        mtxt = (f"the records match {m['matched']:,} of the trace's {m['requests']:,} window requests"
                + (f" ({m['rate']:.1%})" if m["rate"] is not None else "")
                + f" by start (within {REC_MATCH_TOL_NS / 1e6:g} ms"
                + (f", after a clock offset of {off / 1e9:+.3f} s" if off else "") + "), ISL and cached tokens")
        res, s, cov = {}, None, None
        if m["rate"] is None or m["rate"] >= REC_MATCH_OK:
            w = meta["window"]
            res = from_records(path, (w[0] - off, w[1] - off), meta["conc"], loaded=(recs, st))
            s = res.get("summary")
            cov = s["requests"] / m["requests"] if s and m["requests"] else None
        del recs
        if m["rate"] is not None and m["rate"] < REC_MATCH_OK:
            why = (f"{mtxt}: under {REC_MATCH_OK:.0%} ({st['records']:,} records, {st['profiling']:,} profiling){tail}")
        elif not s:
            why = (f"the records have no request starting in the window ({st['records']:,} records, "
                   f"{st['profiling']:,} profiling){tail}")
        elif cov is not None and abs(cov - 1) > COVERAGE_OK:
            why = (f"the records cover {s['requests']:,} of the trace's {m['requests']:,} window requests ({cov:.1%}; "
                   f"more than {COVERAGE_OK:.0%} apart); {mtxt}{tail}")
        else:
            out = {**{k: s[k] for k in ("pairing", "match_rate", "followups", "cached_n", *AVOIDABLE_COLS)},
                   "source": f"aiperf records {path}",
                   "coverage": cov, "records_match": m["rate"], "records_matched": m["matched"],
                   "clock_offset_s": off / 1e9 if off else None, "param": par}
            warn = ([f"records torn ({st['bad_lines']:,} unreadable lines)"] if st.get("bad_lines") else []) + (
                ["no request slices in the trace to check the records against"] if m["rate"] is None else [])
            if off:
                warn.append(f"the records' clock is {off / 1e9:+.3f} s off the trace's (matched after it)")
            if m["rate"] is not None:
                out["source"] += f" ({mtxt})"
            if warn:
                out["warning"] = "; ".join(warn)
                print(f"sysprof sessions: {path}: {out['warning']}", file=sys.stderr)
            if st.get("bad_lines") or m["rate"] is None:
                out["confidence"] = "E"
            return out
        print(f"sysprof sessions: {path}: not used: {why}", file=sys.stderr)
    if not r:
        return None
    return {**r[0], "source": "trace request slices (conversation pairing)", "param": par,
            "fallback": f"conversation pairing: the records are not used: {why}"}


# -- two points -------------------------------------------------------------------------------------------
def _parts(res: dict) -> dict:
    s, n = res["summary"], res["summary"]["requests"]
    cl = {c["class"]: c for c in res["classes"]}
    return {"c": s["computed_per_req"], "t0_share": (s["turn0"] or 0) / n, "t0_isl": s["turn0_isl_mean"] or 0.0,
            "t0_cached": s["turn0_cached_mean"] or 0.0, "growth": s["growth_per_req"],
            "over": {k: cl.get(k, {}).get("over_per_req", 0.0) for k in FOLLOW},
            "no_prev": cl.get("no_prev", {}).get("per_req", 0.0)}


def decompose(a: dict, b: dict) -> dict:
    """A -> B in log points (100 ln ratio): tok/s/GPU = lambda x (ISL + OSL) / GPUs = producer computed tok/s
    (lambda x c) / c x (ISL + OSL); c's change split by source (tok/request, exact), priced pro rata of c's term."""
    A, B = a["summary"], b["summary"]
    lam = [x["requests"] / x["window_s"] for x in (A, B)]
    io = [x["isl_mean"] + x["osl_mean"] for x in (A, B)]
    c = [x["computed_per_req"] for x in (A, B)]
    pts = {"total": 100 * math.log(lam[1] * io[1] / (lam[0] * io[0])),
           "producer computed tok/s": 100 * math.log(lam[1] * c[1] / (lam[0] * c[0])),
           "computed per request": -100 * math.log(c[1] / c[0]), "ISL + OSL": 100 * math.log(io[1] / io[0])}
    pa, pb = _parts(a), _parts(b)
    rows = {"turn 0: share of requests": (pb["t0_share"] - pa["t0_share"]) * (pa["t0_isl"] - pa["t0_cached"]),
            "turn 0: ISL": pb["t0_share"] * (pb["t0_isl"] - pa["t0_isl"]),
            "turn 0: cached": -pb["t0_share"] * (pb["t0_cached"] - pa["t0_cached"]),
            "follow-up growth (new prompt)": pb["growth"] - pa["growth"]}
    rows |= {f"follow-up over growth: {k}": pb["over"][k] - pa["over"][k] for k in FOLLOW}
    rows["no predecessor"] = pb["no_prev"] - pa["no_prev"]
    dc = c[1] - c[0]
    k = pts["computed per request"] / dc if dc else 0.0
    return {"req_per_s": lam, "isl_osl": io, "computed_per_req": c, "log_points": pts, "split_tok_per_req": rows,
            "split_log_points": {x: v * k for x, v in rows.items()}, "residual_tok_per_req": dc - sum(rows.values())}


def _match_index(res: dict) -> dict:
    by: dict = {}
    for t in res.get("turns") or []:
        by.setdefault((t["conversation"], t["turn"]), []).append(t)
    return {k: v[0] for k, v in by.items() if len(v) == 1 and k[0] is not None}


def _match_side(xs: list[dict]) -> dict:
    n = len(xs)
    return {"age_mean_s": sum(x["age_s"] for x in xs) / n, "idle_mean_s": sum(x["idle_s"] for x in xs) / n,
            "gap_mean_s": sum(x["gap_s"] for x in xs) / n, "ttft_mean_s": sum(x["ttft_s"] for x in xs) / n,
            "big": sum(x["class"] == "big_loss" for x in xs),
            "lost": sum(x["lost"] for x in xs if x["class"] == "big_loss")}


def match(a: dict, b: dict) -> dict:
    """The same logical follow-up (conversation, turn; once among each point's paired follow-ups) in A and B."""
    ia, ib = _match_index(a), _match_index(b)
    keys = sorted(set(ia) & set(ib))
    if not keys:
        return {"matched": 0}
    A, B = [ia[k] for k in keys], [ib[k] for k in keys]
    out = {"matched": len(keys), "of_a": len(ia), "of_b": len(ib), "a": _match_side(A), "b": _match_side(B)}
    kk = [i for i in range(len(keys)) if (A[i]["kids"] or 0) > 0 and (B[i]["kids"] or 0) > 0]
    if kk:
        out["with_sub_agents"] = {"n": len(kk), "a": _match_side([A[i] for i in kk]), "b": _match_side([B[i] for i in kk])}
    for lo, hi in ((300, 600), (600, 900), (900, 1e12)):
        ii = [i for i in range(len(keys)) if lo <= A[i]["idle_s"] < hi]
        out[f"a_idle_{lo}_{hi:g}"] = {"n": len(ii), "big_a": sum(A[i]["class"] == "big_loss" for i in ii),
                                      "big_b": sum(B[i]["class"] == "big_loss" for i in ii)}
    x = [i for i in range(len(keys)) if A[i]["idle_s"] < 600 <= B[i]["idle_s"]]
    out["crossed_600s"] = {"n": len(x), "big_b": sum(B[i]["class"] == "big_loss" for i in x)}
    return out


# -- report -----------------------------------------------------------------------------------------------
def _f(x, fmt=",.0f") -> str:
    return "n/a" if x is None else format(x, fmt)


def render(res: dict, title: str = "") -> str:
    out = [f"# Sessions{': ' + title if title else ''}", ""]
    out += [f"- note: {n}" for n in res.get("notes", [])]
    s = res.get("summary")
    if not s:
        return "\n".join(out)
    n, k = s["requests"], res["param"]
    agree = (f"; conversation pairing picks the instance's predecessor for {s['conversation_agrees']:.2%}"
             if s["conversation_agrees"] is not None else "")
    out += [f"- source: {res.get('source')}; window {s['window_s']:,.0f} s; pairing: **{s['pairing']}**",
            (f"- {n:,} window requests, {s['followups']:,} follow-ups (turn > 0), {s['paired']:,} paired (match "
             f"{_f(s['match_rate'], '.2%')}); {_f(s['instances'], ',')} instances; "
             f"{_f(s['multi_instance_conversations'], ',')} of {s['conversations']:,} conversations run by several "
             f"instances, {_f(s['dup_conversation_turns'], ',')} duplicate (conversation, turn){agree}")]
    if not s.get("cached_n"):  # computed = ISL - cached: nothing to split without the records' cached tokens
        return "\n".join(out + ["- computed and avoidable prefill: not measured: the records carry no "
                                "usage_prompt_cache_read_tokens (the server's usage.prompt_tokens_details.cached_tokens)"])
    out += [f"- computed {s['computed_per_req']:,.1f} tok/request (ISL {s['isl_mean']:,.0f} - cached {s['cached_mean']:,.0f})",
            (f"- **avoidable {s['avoidable_share']:.2%} of computed** ({s['avoidable_per_req']:,.1f} tok/request): big "
             f"prefix losses {s['big_share']:.2%} ({s['big_n']:,} turns, {s['big_tok'] / n:,.1f} tok/request, an upper "
             f"bound) + draft window rebuild {s['rebuild_share']:.2%} ({s['at_floor']:,} of {s['small_growth']:,} turns "
             f"that grew < {k['draft_lo']:,} tokens, {s['rebuild_tok'] / n:,.1f} tok/request)")]
    lg = res.get("conversation_pairing")
    if lg:
        out.append(f"- the trace's conversation pairing reads {lg['avoidable_share']:.2%} ({lg['big_share']:.2%} big, "
                   f"{lg['big_n']:,} turns, + {lg['rebuild_share']:.2%} rebuild) over {lg['requests']:,} requests")
    out.append("")
    out += ["| class | requests | share | computed tok/req | over growth tok/req | big lost tok/req |",
            "|---|---|---|---|---|---|"]
    out += [f"| {c['class']} | {c['requests']:,} | {c['share']:.4f} | {c['per_req']:,.1f} | {c['over_per_req']:,.1f} | "
            f"{c['lost_per_req']:,.1f} |" for c in res["classes"]]
    for basis, what in (("idle", "idle (the previous prefill's age at arrival)"), ("gap", "gap (think + sub-agents)")):
        out += ["", f"Follow-ups by {what}:", "", "| from s | follow-ups | big | rate | lost tok/req | with sub-agents |",
                "|---|---|---|---|---|---|"]
        out += [f"| {r['lo_s']:,.0f} | {r['followups']:,} | {r['big_n']:,} | {r['big_rate']:.3f} | {r['lost_per_req']:,.1f} | "
                f"{_f(r['kids_share'], '.2f')} |" for r in res["bands"] if r["basis"] == basis and r["followups"]]
    if res["big_kind"]:
        out += ["", "Big prefix losses by turn:", "", "| kind | turns | lost tok | share | gap >= 300 s |",
                "|---|---|---|---|---|"]
        out += [f"| {k['kind']} | {k['big_n']:,} | {k['lost']:,} | {k['share']:.3f} | {k['gap_ge_300']:,} |"
                for k in res["big_kind"]]
    top = sorted(res["minutes"], key=lambda m: -(m["avoidable"] or 0))[:5]
    out += ["", "Minutes with the most avoidable tokens: " + "; ".join(
        f"min {m['minute']}: {m['avoidable'] / 1e6:.2f}M of {m['computed'] / 1e6:.2f}M computed, TTFT {m['ttft_mean_s']:.1f} s"
        for m in top)]
    lp = res.get("loop") or {}
    if lp:
        out += ["", (f"Closed loop: {lp['req_per_s']:.3f} req/s, latency {lp['latency_mean_s']:.2f} s, TTFT "
                     f"{lp['ttft_mean_s']:.2f} s, in flight {lp['inflight_little']:.1f} (time-weighted "
                     f"{_f(lp['inflight_tw'], '.1f')}), C {_f(lp['conc'], ',')}: outside service {_f(lp['outside_s'], '.2f')} "
                     f"s/request; think {lp['think_n']:,} follow-ups, mean {_f(lp['think_mean_s'], '.1f')} s, p50 "
                     f"{_f(lp['think_p50_s'], '.1f')}, p90 {_f(lp['think_p90_s'], '.1f')}")]
    if res.get("records"):
        r = res["records"]
        out += ["", (f"Records: {r['records']:,} ({r['profiling']:,} profiling) of {r['lines']:,} lines, {r['bad_lines']} "
                     f"unreadable, {r['no_times']} without start / end; {r['lanes']} lanes")]
    if res.get("timing"):
        out.append("Timing (s): " + ", ".join(f"{k} {v:.1f}" for k, v in res["timing"].items()))
    return "\n".join(out)


def render_pair(d: dict, m: dict, la: str, lb: str) -> str:
    out = [f"# {la} -> {lb}", "", "Log points: " + ", ".join(f"{k} {v:+.2f}" for k, v in d["log_points"].items()),
           f"computed tok/request {d['computed_per_req'][0]:,.1f} -> {d['computed_per_req'][1]:,.1f}", "",
           "| source | tok/request | log points |", "|---|---|---|"]
    out += [f"| {k} | {v:+,.1f} | {d['split_log_points'][k]:+.2f} |" for k, v in d["split_tok_per_req"].items()]
    out.append(f"| residual | {d['residual_tok_per_req']:+.2f} | |")
    if m.get("matched"):
        a, b = m["a"], m["b"]
        out += ["", (f"Same logical follow-ups: {m['matched']:,} (of {m['of_a']:,} / {m['of_b']:,}): idle "
                     f"{a['idle_mean_s']:.1f} -> {b['idle_mean_s']:.1f} s, age {a['age_mean_s']:.1f} -> "
                     f"{b['age_mean_s']:.1f} s, TTFT {a['ttft_mean_s']:.1f} -> {b['ttft_mean_s']:.1f} s, big losses "
                     f"{a['big']} -> {b['big']}")]
        if m.get("with_sub_agents"):
            w = m["with_sub_agents"]
            out.append(f"- with sub-agents in the gap in both: {w['n']}, age {w['a']['age_mean_s']:.0f} -> "
                       f"{w['b']['age_mean_s']:.0f} s")
        out.append("- by idle at A: " + "; ".join(f"{k[7:]} s: {v['n']} turns, big {v['big_a']} -> {v['big_b']}"
                                                  for k, v in m.items() if k.startswith("a_idle_")))
        out.append(f"- crossed 600 s idle: {m['crossed_600s']['n']}, big at B {m['crossed_600s']['big_b']}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hostview.sessions", description=__doc__.split("\n\n")[0])
    ap.add_argument("traces", nargs="*", help="one point's trace, or two (A B) to compare")
    ap.add_argument("--records", action="append", default=[],
                    help="aiperf profile_export.jsonl, one per trace in order (default: the run / point the trace names)")
    ap.add_argument("--window", help="without a trace: T0:T1 epoch seconds (default: the profiling records' starts)")
    ap.add_argument("--conc", type=int, help="without a trace: the point's concurrency C")
    ap.add_argument("--write-trace", help="one point from records: keep the request-only trace here")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if len(a.traces) > 2 or (not a.traces and not a.records):
        ap.error("give one or two traces, or --records")
    win = tuple(int(float(x) * 1e9) for x in a.window.split(":")) if a.window else None
    srcs = a.traces or [None]
    recs = a.records + [None] * (len(srcs) - len(a.records))
    res = [load(t, r, win, a.conc, turns=len(srcs) == 2, keep=a.write_trace if len(srcs) == 1 else None)
           for t, r in zip(srcs, recs, strict=False)]
    pair = None
    if len(res) == 2 and all(x.get("summary") and x["summary"].get("cached_n") for x in res):  # computed needs cached
        pair = (decompose(res[0], res[1]), match(res[0], res[1]))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    if a.json:
        for x in res:
            x.pop("turns", None)
        print(json.dumps({"points": res, "decompose": pair and pair[0], "match": pair and pair[1], "peak_rss_mb": peak,
                          "tp_peak_rss_mb": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024},
                         indent=1, default=str))
        return 0
    names = [x.get("label") or "" for x in res]
    print("\n\n".join(render(x, n) for x, n in zip(res, names, strict=False)))
    if pair:
        print("\n" + render_pair(pair[0], pair[1], names[0], names[1]))
    tps = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    print(f"\npeak RSS {peak:,.0f} MB (this process), {tps:,.0f} MB (largest trace_processor)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Store-load path per request, from the producer's log (``SkillRun.log``, stdlib only).

The trace's spans cannot see a load from its queueing at the head to its data being
ready on a stage: no span covers a load thread's whole load, and the head's dispatch
stamp lives only in the load request. The Store worker logs one ``[OFFLOAD-LOAD-PROF]``
line per rank and load (``OFFLOAD_PROFILE=1``): rank, req, status, windows,
in_place_windows (windows unpacked in place, the rest staged), get_ms, unpack_ms and
total_ms (the load thread's time on the load). A build may log two more fields, named
by the overlay (``logs.json`` under $ATOM_SYSPROF_OVERLAY: "storeload": {"fields":
{field: [key, type]}}):

  d2g        the head's dispatch stamp -> the load's first get (ms)
  slot_wait  the load thread's slot waits inside the load (ms; 0 when not logged)

Derived (the boundary "load queued -> data ready"): W = d2g - slot_wait, the wait before
a load thread took the load (exact for a one-window load, a lower bound otherwise);
E = W + total, queued -> ready on that rank. Per request (every rank logged): L = max
over ranks of E, and the critical rank's split W + slot_wait + get + unpack + other;
without d2g the per-request part is not measured. A load thread's busy time is split
by the same fields: slot_wait, get, unpack of loads with a staged window
(the staged copy ends in a fence on the forward's stream), unpack of loads all in
place, other.

``summarize`` returns {"status": "measured", ...} or {"status": "not measured",
"reason": ...}; ``summary_args`` flattens it into instant args for an importer
(``write_summary``), which ``atom.storeload`` reads back. Lines without windows /
get_ms / unpack_ms (the dense and hybrid connectors' format) give the load count and
total time only: their split is not measured (``split_status``), never read as 0.

    python -m hostview.storeload RUN --point P [--skip-s 300] [--json]
    python -m hostview.storeload RUN --window-from E0 --window-to E1
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

MARK = "[OFFLOAD-LOAD-PROF]"
_KV = re.compile(r"(\w+)=(\S+)")
# line field -> (row key, type); fields an engine does not log stay absent
_FIELDS = {
    "rank": ("rank", int),
    "dp_rank": ("dp_rank", int),
    "pid": ("pid", int),
    "req": ("req", str),
    "status": ("status", str),
    "windows": ("windows", int),
    "in_place_windows": ("inplace", int),
    "get_ms": ("get", float),
    "unpack_ms": ("unpack", float),
    "total_ms": ("total", float),
}
FIELD_TYPES = {"int": int, "float": float, "str": str}  # an overlay field's type names (overlay.overlay_check)


def fields() -> dict[str, tuple[str, type]]:
    """The line fields read: the public ones and the overlay's (module "storeload")."""
    from hostview.overlay import overlay_logs

    extra = {k: (v[0], FIELD_TYPES[v[1]]) for k, v in overlay_logs("storeload").get("fields", {}).items()}
    return {**_FIELDS, **extra}
_WORKERS = re.compile(r"worker rank=(\d+) world=(\d+):.* load_workers=(\d+)")
_SPLIT = ("windows", "get", "unpack")  # the kv_store worker's fields; the dense / hybrid formats lack them
SLOT_WAIT_BINS_MS = (
    0.0,
    0.01,
    5.0,
    50.0,
)  # slot-wait bins for the staged share of 1-window loads


def point_window(run: Path, point: str) -> tuple[float, float]:
    """The phase's window (epoch s) through the recording's source (its phase summary)."""
    from hostview.runsrc import open_run

    return open_run(run).window(point)


def parse_loads(pairs, t0: float, t1: float) -> dict:
    """The rows of the (epoch, line) pairs' load lines in [t0, t1], and the load workers per rank."""
    rows, workers, worker_rows, world = [], {}, [], None
    fmap = fields()
    for t, line in pairs:
        if MARK not in line:
            w = _WORKERS.search(line)
            if w:
                workers[int(w.group(1))], world = int(w.group(3)), int(w.group(2))
                worker = {"rank": int(w.group(1)), "world": world, "threads": int(w.group(3))}
                raw = dict(_KV.findall(line))
                for name in ("dp_rank", "pid"):
                    try:
                        if name in raw:
                            worker[name] = int(raw[name])
                    except ValueError:
                        pass
                worker_rows.append(worker)
            continue
        if not t0 <= t <= t1:
            continue
        r: dict = {"t": t}
        try:
            for k, v in _KV.findall(line[line.index(MARK) :]):
                if k in fmap:
                    r[fmap[k][0]] = fmap[k][1](v)
        except ValueError:
            continue  # a torn line
        if {"rank", "req", "status", "total"} <= r.keys():
            rows.append(r)
    return {"rows": rows, "workers": workers, "world": world, "worker_rows": worker_rows}


def _worker_key(row):
    """Preserve legacy rank keys and identify every explicitly labelled process."""
    if "dp_rank" not in row and "pid" not in row:
        return row["rank"]
    return f"dp{row.get('dp_rank', 'unknown')}.rank{row['rank']}.pid{row.get('pid', 'unknown')}"


def _identity_problem(rows, worker_rows, identified):
    if identified:
        if any(r.get("dp_rank", -1) < 0 or r.get("pid", 0) <= 0 for r in rows):
            return "mixed or incomplete DP/process identity in the load records"
        processes = defaultdict(set)
        for row in rows:
            processes[(row["dp_rank"], row["rank"])].add(row["pid"])
        if any(len(pids) > 1 for pids in processes.values()):
            return "a DP/rank has multiple process IDs with no request-generation identity"
    elif len({r["rank"] for r in worker_rows}) < len(worker_rows):
        return "multiple worker announcements share an unqualified rank with no DP/process identity"
    return None


def _q(v: list[float], p: float) -> float | None:
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))] if v else None


def _stat(v: list[float]) -> dict:
    return {
        "n": len(v),
        "mean": sum(v) / len(v) if v else None,
        "p50": _q(v, 0.5),
        "p90": _q(v, 0.9),
        "p99": _q(v, 0.99),
    }


def _mean(v) -> float | None:
    v = list(v)
    return sum(v) / len(v) if v else None


def summarize(data: dict, window_s: float, threads: int | None = None) -> dict:
    """Per rank-load, per rank and per request numbers (see the module doc); threads = load
    threads per rank (default: what the worker logged)."""
    rows = [dict(r) for r in data["rows"]]
    if not rows:
        return {
            "status": "not measured",
            "reason": "no [OFFLOAD-LOAD-PROF] line in the window (OFFLOAD_PROFILE off, or no Store loads)",
        }
    status = Counter(r["status"] for r in rows)
    st = [r for r in rows if r["status"] == "ok"]
    if not st:
        return {"status": "not measured", "status_counts": dict(status), "reason": "no successful load in the window"}
    # the dispatch stamp: absent from an engine that does not stamp loads, -1 off this host's clock
    sp = [r for r in st if r.get("d2g", -1.0) >= 0]
    identified = any("dp_rank" in r or "pid" in r for r in rows)
    worker_rows = data.get("worker_rows", [])
    identity_problem = _identity_problem(rows, worker_rows, identified)
    supplied_threads = threads
    wk = {w["threads"] for w in worker_rows} if identified else set(data["workers"].values())
    threads = threads or (wk.pop() if len(wk) == 1 else None)
    sw = any("slot_wait" in r for r in st)  # not logged: its time stays in other
    miss = sorted({k for r in st for k in _SPLIT if k not in r})  # before the defaults below fill them
    split = not miss
    for r in st:
        for k in ("get", "unpack", "windows", "inplace", "slot_wait"):
            r.setdefault(k, 0)
        r["other"] = r["total"] - r["slot_wait"] - r["get"] - r["unpack"]
        r["staged"] = r["windows"] > r["inplace"]
    for r in sp:
        r["W"] = r["d2g"] - r["slot_wait"]
        r["E"] = r["W"] + r["total"]
    win = sum(r["windows"] for r in st)
    out: dict = {
        "status": "measured",
        "window_s": window_s,
        "rank_loads": len(st),
        "status_counts": dict(status),
        "identity_status": "ambiguous" if identity_problem else "identified" if identified else "legacy",
        "identity_reason": identity_problem or ("DP and process identity recorded" if identified else
                            "legacy rank-only records retain historical grouping, DP identity is unavailable"),
        "load_threads_per_rank": threads,
        "staged_window_share": 1 - sum(r["inplace"] for r in st) / win if win else None,
        "per_load_ms": {
            **{k: _stat([r[k] for r in st]) for k in ("slot_wait", "get", "unpack", "other", "total")},
            **{k: _stat([r[k] for r in sp]) for k in ("d2g", "W", "E")},
        },
    }
    if not split:  # total_ms alone: a split of 0 get / 0 unpack would be made up
        out["split_status"] = (f"not measured: the [OFFLOAD-LOAD-PROF] lines log no {' / '.join(miss)} (a dense or "
                               "hybrid Store connector's format): only the load count and total_ms are read")
        out["per_load_ms"] = {k: v for k, v in out["per_load_ms"].items() if k in ("total", "d2g", "W", "E")}
        out["one_window"] = {"share": None, "staged_unpack_ms": _stat([]), "in_place_unpack_ms": _stat([]),
                             "staged_share_by_slot_wait_ms": []}
    # one-window loads: the staged copy against the in-place unpack, and what precedes a staged one
    one = [r for r in st if r["windows"] == 1] if split else []
    out["one_window"] = out.get("one_window") or {
        "share": len(one) / len(st),
        "staged_unpack_ms": _stat([r["unpack"] for r in one if r["inplace"] == 0]),
        "in_place_unpack_ms": _stat([r["unpack"] for r in one if r["inplace"] == 1]),
        "staged_share_by_slot_wait_ms": [] if not sw else [
            {
                "from": lo,
                "to": hi,
                "n": len(b),
                "staged": sum(r["inplace"] == 0 for r in b) / len(b) if b else None,
            }
            for lo, hi in zip(SLOT_WAIT_BINS_MS, (*SLOT_WAIT_BINS_MS[1:], math.inf))
            for b in [[r for r in one if lo <= r["slot_wait"] < hi]]
        ],
    }
    # load threads: busy share and its split by the logged fields
    per_rank, tot = {}, Counter()
    for rk in sorted({_worker_key(r) for r in st}, key=str):
        v = [r for r in st if _worker_key(r) == rk]
        matching_threads = {w["threads"] for w in worker_rows if _worker_key(w) == rk}
        if identified:
            rank_threads = supplied_threads or (next(iter(matching_threads)) if len(matching_threads) == 1 else None)
        else:
            rank_threads = None if identity_problem else threads
        busy = sum(r["total"] for r in v)
        part = Counter()
        for r in v:
            if sw:
                part["slot_wait"] += r["slot_wait"]
            part["get"] += r["get"]
            part["unpack_staged" if r["staged"] else "unpack_in_place"] += r["unpack"]
            part["other"] += r["other"]
        tot.update(part)
        rw = sum(r["windows"] for r in v)
        per_rank[rk] = {
            "n": len(v),
            "loads_per_s": len(v) / window_s,
            "W_ms": _mean(r["W"] for r in v if "W" in r),
            "slot_wait_ms": _mean(r["slot_wait"] for r in v),
            "get_ms": _mean(r["get"] for r in v) if split else None,
            "unpack_ms": _mean(r["unpack"] for r in v) if split else None,
            "total_ms": busy / len(v),
            "thread_busy": busy / 1000 / window_s / rank_threads if rank_threads else None,
            "load_threads": rank_threads,
            "dp_rank": v[0].get("dp_rank"), "rank": v[0]["rank"], "pid": v[0].get("pid"),
            "busy_split": {k: x / busy for k, x in part.items()} if busy and split else {},
            "staged_window_share": (
                1 - sum(r["inplace"] for r in v) / rw if rw else None
            ),
        }
    out["per_rank"] = per_rank
    s = sum(tot.values())
    out["thread_busy_split"] = {k: x / s for k, x in tot.items()} if s and split else {}
    # A request's quorum belongs to one DP replica. Process identity keeps
    # separate workers' busy time separate and detects unlabelled restarts.
    by = defaultdict(list)
    for r in sp:
        by[(r.get("dp_rank"), r["req"])].append(r)
    nrank = data["world"] or len(per_rank)
    if not sp:
        out["request"] = {"status": "not measured",
                          "reason": "the load lines carry no dispatch stamp (no d2g field in the overlay's map, or -1)"}
        return out
    if identity_problem:
        out["request"] = {"status": "not measured", "reason": identity_problem}
        return out
    worlds = {}
    if identified:
        for dp in {r["dp_rank"] for r in sp}:
            candidates = {w["world"] for w in worker_rows if w.get("dp_rank") == dp}
            if len(candidates) != 1:
                out["request"] = {"status": "not measured", "reason":
                                  f"DP {dp} has no unambiguous logged worker world"}
                return out
            worlds[dp] = candidates.pop()
    else:
        worlds[None] = nrank
    # Repeated successful load lines can be retries or reused request IDs.
    # They have no attempt/generation key, so taking their maximum invents a
    # request. Leave aggregate load statistics available and expose the gap.
    if any(len({r["rank"] for r in v}) != len(v) for v in by.values()):
        out["request"] = {"status": "not measured", "reason":
                          "duplicate DP/request/rank load records have no attempt or generation identity"}
        return out
    reqs = [v for (dp, _), v in by.items()
            if ({r["rank"] for r in v} == set(range(worlds[dp])) if identified else len(v) == nrank)]
    if not reqs:
        out["request"] = {
            "status": "not measured",
            "reason": (f"no request has a load line from all {nrank} ranks" if not identified else
                       "no request has all worker ranks within the same DP replica"),
        }
        return out
    crit = [max(v, key=lambda r: r["E"]) for v in reqs]
    exact = [max(r["E"] for r in v) for v in reqs if all(r["windows"] == 1 for r in v)]
    out["request"] = {
        "status": "measured",
        "n": len(reqs),
        "of": len(by),
        "ranks": nrank if not identified else {str(dp): n for dp, n in worlds.items()},
        "per_dp_requests": dict(Counter(str(v[0].get("dp_rank", "legacy")) for v in reqs)),
        "per_s": len(reqs) / window_s,
        "L_ms": _stat([c["E"] for c in crit]),
        "L_upper_ms": _stat([max(r["d2g"] + r["total"] for r in v) for v in reqs]),
        "L_exact_one_window_ms": _stat(exact),
        "critical_split_ms": {
            k: _mean(c[k] for c in crit)
            for k in ("W", "slot_wait", "get", "unpack", "other")
        },
        "critical_rank_share": {
            rk: n / len(crit)
            for rk, n in sorted(Counter(_worker_key(c) for c in crit).items(), key=lambda x: str(x[0]))
        },
        "fastest_rank_W_ms": _stat([min(r["W"] for r in v) for v in reqs]),
        "critical_load_staged": sum(c["staged"] for c in crit) / len(crit),
    }
    return out


def summary_args(s: dict) -> dict[str, float | int | str]:
    """The summary as flat instant args (numbers; 'status' / 'reason' strings)."""
    a: dict[str, float | int | str] = {"status": s["status"]}
    if s.get("reason"):
        a["reason"] = s["reason"]
    if s.get("split_status"):
        a["split_status"] = s["split_status"]
    for name in ("identity_status", "identity_reason"):
        if name in s:
            a[name] = s[name]
    if s["status"] != "measured":
        return a

    def put(k, x):
        if x is not None:
            a[k] = x

    put("window_s", s["window_s"])
    put("rank_loads", s["rank_loads"])
    put("load_threads_per_rank", s["load_threads_per_rank"])
    put("staged_window_share", s["staged_window_share"])
    for k in ("W", "slot_wait", "get", "unpack", "total"):
        put(f"load_{k}_ms_mean", (s["per_load_ms"].get(k) or {}).get("mean"))
    o = s["one_window"]
    for k in ("staged_unpack_ms", "in_place_unpack_ms"):
        for q in ("n", "mean", "p50", "p90"):
            put(f"one_window_{k[:-3]}_{q}" + ("" if q == "n" else "_ms"), o[k][q])
    for b in o["staged_share_by_slot_wait_ms"]:
        put(f"staged_share_slot_wait_ge_{b['from']:g}ms", b["staged"])
    for k, x in s["thread_busy_split"].items():
        put(f"busy_split_{k}", x)
    for rk, d in s["per_rank"].items():
        put(f"rank{rk}_thread_busy", d["thread_busy"])
        put(f"rank{rk}_W_ms", d["W_ms"])
    r = s["request"]
    a["request_status"] = r["status"]
    if r["status"] != "measured":
        a["request_reason"] = r["reason"]
        return a
    put("requests", r["n"])
    for q in ("mean", "p50", "p90", "p99"):
        put(f"L_{q}_ms", r["L_ms"][q])
    put("L_upper_mean_ms", r["L_upper_ms"]["mean"])
    put("L_exact_one_window_mean_ms", r["L_exact_one_window_ms"]["mean"])
    for k, x in r["critical_split_ms"].items():
        put(f"critical_{k}_ms", x)
    for rk, x in r["critical_rank_share"].items():
        put(f"critical_rank{rk}_share", x)
    put("fastest_rank_W_mean_ms", r["fastest_rank_W_ms"]["mean"])
    put("critical_load_staged_share", r["critical_load_staged"])
    return a


def write_summary(w, parent: int, ts_ns: int, s: dict) -> None:
    """Importer hook: the summary as one 'store load summary' instant on a 'store load (server.log)'
    track under ``parent`` (the producer's scheduler process), at the window end."""
    w.instant(
        w.track(parent, "store load (server.log)"),
        ts_ns,
        "store load summary",
        summary_args(s),
    )


def analyze(run: Path, t0: float, t1: float, threads: int | None = None, point: str | None = None) -> dict:
    """summarize() of the run's prefill log over ``point`` (SkillRun.log) over [t0, t1]."""
    from hostview.runsrc import open_run

    return analyze_log(open_run(run).log("prefill", point), t0, t1, threads)


def analyze_log(log, t0: float, t1: float, threads: int | None = None) -> dict:
    """summarize() of a producer log on its own clock (a runsrc.LogSlice) over [t0, t1]."""
    if log is None:
        return {"status": "not measured", "reason": "no producer log"}
    if log.fmt != "atom":
        return {"status": "not measured", "reason": f"{log.path.name}: {log.fmt} format: not parsed"}
    with log.path.open(errors="replace") as f:
        return summarize(parse_loads(log.stamped(f, (MARK, "load_workers=")), t0, t1), t1 - t0, threads)


def _fmt(x, d=1) -> str:
    return "n/a" if x is None else f"{x:,.{d}f}"


def render(s: dict) -> str:
    if s["status"] != "measured":
        return f"Store load: not measured ({s['reason']})"
    o, L = [], s.get("request", {})
    if s.get("identity_reason"):
        o.append(s["identity_reason"])
    sw = s["staged_window_share"]
    o.append(
        f"Store load (server.log), {s['window_s']:.0f} s, {s['rank_loads']:,} rank-loads, "
        f"{s['load_threads_per_rank']} load threads a rank; staged windows "
        + ("not measured (no windows logged)" if sw is None else f"{_fmt(100 * sw)}%")
    )
    if L.get("status") == "measured":
        c = L["critical_split_ms"]
        o.append(
            f"per request ({L['n']:,}): queued -> ready L mean {_fmt(L['L_ms']['mean'], 0)} p50 {_fmt(L['L_ms']['p50'], 0)} "
            f"p90 {_fmt(L['L_ms']['p90'], 0)} p99 {_fmt(L['L_ms']['p99'], 0)} ms (upper {_fmt(L['L_upper_ms']['mean'], 0)}, "
            f"all one-window {_fmt(L['L_exact_one_window_ms']['mean'], 0)})"
        )
        o.append(
            f"  critical rank: waiting for a load thread {_fmt(c['W'], 0)} + slot wait {_fmt(c['slot_wait'], 0)} + get "
            f"{_fmt(c['get'], 0)} + unpack {_fmt(c['unpack'], 0)} + other {_fmt(c['other'], 0)} ms; ranks "
            + ", ".join(f"r{k} {x:.1%}" for k, x in L["critical_rank_share"].items())
        )
    else:
        o.append(f"per request: not measured ({L.get('reason')})")
    b = s["thread_busy_split"]
    o.append(
        "load-thread busy time: "  # no split from lines without get / unpack / windows: its status, never 0
        + (s.get("split_status") or ", ".join(f"{k} {x:.1%}" for k, x in sorted(b.items(), key=lambda kv: -kv[1])))
    )
    ow = s["one_window"]
    o.append(
        f"one-window unpack: staged {_fmt(ow['staged_unpack_ms']['mean'])} ms (n {ow['staged_unpack_ms']['n']:,}) vs "
        f"in place {_fmt(ow['in_place_unpack_ms']['mean'])} ms; staged share by slot wait: "
        + ("not logged" if not ow["staged_share_by_slot_wait_ms"] else "")
        + ", ".join(
            f">= {x['from']:g} ms {_fmt(100 * x['staged'] if x['staged'] is not None else None)}%"
            for x in ow["staged_share_by_slot_wait_ms"]
        )
    )
    o.append(
        "per rank busy / W: "
        + ", ".join(
            f"r{k} {_fmt(d['thread_busy'], 2)} / {_fmt(d['W_ms'], 0)} ms"
            for k, d in s["per_rank"].items()
        )
    )
    return "\n".join(o)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m hostview.storeload", description=__doc__.split("\n\n")[0]
    )
    ap.add_argument("run", type=Path)
    ap.add_argument(
        "--point", help="the phase's label (RUN is a recording, <run_dir>/host: the phase's window)"
    )
    ap.add_argument("--window-from", type=float)
    ap.add_argument("--window-to", type=float)
    ap.add_argument(
        "--skip-s",
        type=float,
        default=0.0,
        help="drop this many seconds at the window start",
    )
    ap.add_argument(
        "--threads",
        type=int,
        help="load threads per rank (default: the worker's log line)",
    )
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.point:
        t0, t1 = point_window(a.run, a.point)
    elif a.window_from is not None and a.window_to is not None:
        t0, t1 = a.window_from, a.window_to
    else:
        ap.error("give --point or --window-from / --window-to")
    s = analyze(a.run, t0 + a.skip_s, t1, a.threads, a.point)
    s["window"] = [t0 + a.skip_s, t1]
    print(json.dumps(s, indent=1, default=str) if a.json else render(s))
    return 0


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The sweep's stop rules over each point's sysprof-point.json, in this order (stdlib only):

  failed   the point has no result (AIPerf exit, watchdog, no profile_export_aiperf.json, no records): stop
  errors   errors / (completed + errors) above max_error_rate (default 0.10, the threshold ATOM's agentic CI passes to
           AIPerf): stop. A point above it measures a failing deployment and a higher C will not be better;
           on_errors = "continue" only logs it and runs the next point.
  tpot     P90 TPOT above tpot_p90_limit_ms, when set and the point has TPOT: stop
  flat     the throughput not above best x (1 + min_gain) for flat_points points in a row: stop. Total tok/s (the GPU
           count is fixed within a sweep) from one source for the whole sweep: interactivity.agentic_throughput
           (InferenceX method) when the servers' ATOM tree has it, else AIPerf's total_token_throughput.
The driver adds: a server down, the time budget, gate.check non-zero (before a point).
"""

from __future__ import annotations

SOURCES = {"tok_s": "interactivity.agentic_throughput (InferenceX method)",
           "aiperf_total_tok_s": "AIPerf total_token_throughput (AIPerf method)"}


def error_rate(pj: dict) -> float | None:
    c, e = pj.get("completed"), pj.get("errors")
    if c is None or e is None or c + e == 0:
        return None
    return e / (c + e)


def judge(pj: dict, sweep: dict, state: dict) -> dict:
    """{stop, rule, reason, notes} after one point; ``state`` (source, best, best_point, flat) is updated."""
    notes: list[str] = []
    point = pj.get("point")
    if pj.get("status") != "ok":
        return {"stop": True, "rule": "failed", "reason": f"{point}: {pj.get('status')}", "notes": notes}
    er = error_rate(pj)
    if er is None:
        notes.append(f"{point}: error rate not measured (no completed or failed profiling record)")
    elif er > sweep["max_error_rate"]:
        why = f"{point}: errors {er:.1%} > {sweep['max_error_rate']:.0%}"
        if sweep["on_errors"] == "stop":
            return {"stop": True, "rule": "errors", "reason": why, "notes": notes}
        notes.append(why + " (on_errors = continue: the next point runs)")
    lim, tpot = sweep["tpot_p90_limit_ms"], pj.get("tpot_p90_ms")
    if lim > 0:
        if tpot is None:
            notes.append(f"{point}: TPOT rule not judged (tpot_p90_ms not measured: {pj.get('tok_s_source')})")
        elif tpot > lim:
            return {"stop": True, "rule": "tpot", "reason": f"{point}: P90 TPOT {tpot:.1f} ms > {lim:g} ms",
                    "notes": notes}
    value = pj.get(state["source"])
    if value is None:
        notes.append(f"{point}: flat rule not judged ({SOURCES[state['source']]} not measured)")
        return {"stop": False, "rule": None, "reason": None, "notes": notes}
    best = state.get("best")
    if best is None or value > best * (1 + sweep["min_gain"]):
        state.update(best=value, best_point=point, flat=0)
    else:
        state["flat"] = state.get("flat", 0) + 1
        notes.append(f"{point}: {value:.1f} tok/s not above best {best:.1f} x (1 + {sweep['min_gain']:g}) "
                     f"({state['flat']} of {sweep['flat_points']})")
        if state["flat"] >= sweep["flat_points"]:
            return {"stop": True, "rule": "flat", "reason": f"throughput stopped rising (best {state['best_point']})",
                    "notes": notes}
    return {"stop": False, "rule": None, "reason": None, "notes": notes}


def row(pj: dict) -> dict:
    """A sweep.json row of a point record."""
    keys = ("point", "conc", "status", "tok_s", "aiperf_total_tok_s", "tok_s_gpu", "gpus", "tpot_p90_ms",
            "ttft_p50_s", "ttft_p90_s", "req_s", "completed", "errors", "cancelled")
    out = {k: pj.get(k) for k in keys}
    out["error_rate"] = None if (er := error_rate(pj)) is None else round(er, 4)
    return out


def render_md(sweep: dict) -> str:
    """sweep.md: the rows in order, the stop reason, the throughput source and the best point."""
    def f(v, nd=1):
        return "not measured" if v is None else f"{v:.{nd}f}" if isinstance(v, float) else str(v)

    out = [f"# Sweep {sweep.get('run')}", "",
           f"Throughput source: {SOURCES.get(sweep.get('throughput_source'), sweep.get('throughput_source'))}", ""]
    best = sweep.get("best") or {}
    out.append(f"Best: {best.get('point')} {f(best.get('value'))} tok/s" if best.get("point") else "Best: none")
    stop = sweep.get("stop")
    out += [f"Stop: {stop.get('rule') or 'none'}: {stop.get('reason') or 'every point ran'}" if stop
            else "Stop: none yet (the sweep has not ended)", "",
            ("| point | C | status | tok/s | AIPerf tok/s | tok/s/GPU | P90 TPOT ms | TTFT p50 s | errors "
             "| error rate |"),
            "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sweep.get("rows") or []:
        out.append(f"| {r['point']} | {f(r.get('conc'))} | {r.get('status')} | {f(r.get('tok_s'))} | "
                   f"{f(r.get('aiperf_total_tok_s'))} | {f(r.get('tok_s_gpu'))} | {f(r.get('tpot_p90_ms'))} | "
                   f"{f(r.get('ttft_p50_s'), 3)} | {f(r.get('errors'))} | {f(r.get('error_rate'), 3)} |")
    for n in sweep.get("notes") or []:
        out.append(f"\n- {n}")
    return "\n".join(out) + "\n"

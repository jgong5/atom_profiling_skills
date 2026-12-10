# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Producer stage time normalized by load composition (the stage reference).

Is a PP stage slower because of its node / kernel path, or only because its
steps carried other tokens and context? Per stage, ``t_step = a + b*tok +
c*ctx`` is fitted on the pooled 30 s intervals of reference runs (``atom.stagefit``;
unweighted least squares, one point per interval). A run's ratio is each interval's measured ms/step over the
prediction at its own tok/step and ctx/step: median and IQR per stage, and for
the binding stages (the reference's heaviest) their mean ms/step against the
fit of that mean. ``matched`` is the model-free check:
each interval over the mean of the reference intervals within +-400 tok/step and
+-40K ctx/step, the run's own intervals left out. The intercept a is a step's
fixed cost: a pass that is not full pays it for the tokens it did not carry,
(passes - tok/budget) * a, budget = the run's tokens per step (verdict's P3 step, else
``token_budget``, else 16,384; in the output). When the trace has the gpuclk sampler, each stage
carries its running sclk: a ratio its clock explains (sclk_ref / sclk_run) is
the node's clock, one it does not is the kernel path.

    python -m hostview.stagefit fit OUT.json TRACE[=LABEL] ...
    python -m hostview.stagefit ratio REF.json TRACE[=LABEL] ...
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

FULL_STEP_TOK = 16384.0  # tokens per step when the run dir does not say (older builds)
BINDING_SHARE = 0.97  # binding stages: reference mean ms/step >= this x the heaviest stage's
MATCH_DTOK, MATCH_DCTX, MATCH_MIN = 400.0, 40000.0, 3  # the matched check's window and its minimum matches


def _rows(tp, sql: str) -> list[dict]:
    return [dict(r.__dict__) for r in tp.query(sql)]


def _include(tp) -> None:
    tp.query("INCLUDE PERFETTO MODULE atom.stagefit")


MNBT_DEFAULT = 16384.0  # ATOM main's --max-num-batched-tokens default (engine/arg_utils.py)


def token_budget(run: str | None) -> tuple[float | None, str]:
    """The producer's tokens per step (--max-num-batched-tokens) from its launch argv (the run's RunSource: a skill
    run's launch snapshot, a kit run's p/env.txt ARGS line, else the kit's P_MNBT); a skill run's full argv without
    the flag is ATOM main's default. (None, "") when nothing says. verdict.py's P3 reads it the same way."""
    from hostview.runsrc import open_run

    try:
        src = open_run(run) if run else None
    except (OSError, ValueError):
        return None, ""
    snap = src.launch("prefill") if src else None
    argv = [str(x) for x in (snap or {}).get("argv") or []]
    for i, a in enumerate(argv):
        v = a.partition("=")[2] if a.startswith("--max-num-batched-tokens=") else (
            argv[i + 1] if a == "--max-num-batched-tokens" and i + 1 < len(argv) else None)
        if v and v.isdigit():
            return float(v), snap["source"]
    if src is not None and src.schema == "kit":
        try:
            m = re.search(r"P_MNBT=(\d+)", (Path(run) / "kit.env").read_text(errors="replace"))
        except OSError:
            m = None
        return (float(m.group(1)), "kit.env") if m else (None, "")
    if argv:
        return MNBT_DEFAULT, f"ATOM main's default (no --max-num-batched-tokens in {snap['source']})"
    return None, ""


def identity(tp) -> dict:
    """The trace's run, point and producer node; label = '<run dir>/<point>'."""
    c = _rows(tp, "SELECT EXTRACT_ARG(arg_set_id, 'debug.run') AS run, EXTRACT_ARG(arg_set_id, 'debug.point') AS point "
                  "FROM slice WHERE name = 'atom.contract' LIMIT 1")
    n = _rows(tp, "SELECT DISTINCT substr(name, 1, instr(name, ' · ') - 1) AS node FROM process "
                  "WHERE name GLOB '* · PP stage * (engine metrics)'")
    run, point = (c[0]["run"], c[0]["point"]) if c else (None, None)
    return {"run": run, "point": point, "node": n[0]["node"] if n else None,
            "label": f"{Path(run).name}/{point}" if run else None}


def intervals(tp) -> list[dict]:
    """The ok 30 s intervals: atom_sf_iv's columns plus ms = {stage: GPU ms/step}."""
    _include(tp)
    iv = {r["k"]: r for r in _rows(tp, "SELECT * FROM atom_sf_iv WHERE ok")}
    for r in _rows(tp, "SELECT k, stage, ms_step FROM atom_sf_stage_iv"):
        if r["k"] in iv:
            iv[r["k"]].setdefault("ms", {})[r["stage"]] = r["ms_step"]
    return [iv[k] for k in sorted(iv)]


def _ols(t: list[float], c: list[float], y: list[float]) -> tuple[float, float, float]:
    """y = a + b*t + c*c by least squares (centered normal equations)."""
    mt, mc, my = statistics.fmean(t), statistics.fmean(c), statistics.fmean(y)
    dt = [x - mt for x in t]
    dc = [x - mc for x in c]
    dy = [x - my for x in y]
    stt, scc, stc = sum(x * x for x in dt), sum(x * x for x in dc), sum(x * z for x, z in zip(dt, dc))
    sty, scy = sum(x * z for x, z in zip(dt, dy)), sum(x * z for x, z in zip(dc, dy))
    det = stt * scc - stc * stc
    b = (sty * scc - scy * stc) / det
    cc = (scy * stt - sty * stc) / det
    return my - b * mt - cc * mc, b, cc


def _pred(f: dict, tok: float, ctx: float) -> float:
    return f["a_ms"] + f["b_ms_per_tok"] * tok + f["c_ms_per_ctx"] * ctx


def _summary(q: list[float], method: str = "inclusive") -> dict:
    """Median and IQR; 'inclusive' is numpy's default (the ratios), 'exclusive' statistics' (the matched check)."""
    if not q:
        return {"n": 0, "ratio": None, "q25": None, "q75": None, "mean": None}
    lo, _, hi = statistics.quantiles(q, n=4, method=method) if len(q) > 1 else (q[0], q[0], q[0])
    return {"n": len(q), "ratio": statistics.median(q), "q25": lo, "q75": hi, "mean": statistics.fmean(q)}


def _binding_ms(x: dict, stages: list[int]) -> float:
    return statistics.fmean(x["ms"][s] for s in stages)


def _sclk(tp) -> dict[int, float | None]:
    return {r["stage"]: r["sclk_active"] for r in _rows(tp, "SELECT stage, sclk_active FROM atom_sf_stage")}


def _open(path: str):
    from hostview.cli import _tp

    return _tp(path)


def fit_reference(traces: list[str], labels: list[str] | None = None) -> dict:
    """Fit every stage (and the binding stages' mean) on the traces' pooled ok intervals.
    The result is the JSON ``ratio`` takes (``load_reference``)."""
    runs, pooled = [], []
    for i, path in enumerate(traces):
        tp = _open(path)
        try:
            ident = identity(tp)
            ivs = [x for x in intervals(tp) if x["ctx_step"] is not None]
            sclk = _sclk(tp)
        finally:
            tp.close()
        if not ivs:
            raise ValueError(f"{path}: no 30 s interval with context tokens (import it with the current importer)")
        runs.append({"label": labels[i] if labels else ident["label"], "run": ident["run"], "point": ident["point"],
                     "node": ident["node"], "trace": str(path), "n": len(ivs),
                     "sclk_active": {str(s): v for s, v in sorted(sclk.items())}})
        pooled += [(len(runs) - 1, x) for x in ivs]
    stages = sorted(pooled[0][1]["ms"])
    if any(sorted(x["ms"]) != stages for _, x in pooled):
        raise ValueError("reference runs differ in their PP stages")
    mean_ms = {s: statistics.fmean(x["ms"][s] for _, x in pooled) for s in stages}
    top = max(mean_ms.values())
    binding = [s for s in stages if mean_ms[s] >= BINDING_SHARE * top]
    tok = [x["tok_step"] for _, x in pooled]
    ctx = [x["ctx_step"] for _, x in pooled]
    fit = {}
    for key in [*map(str, stages), "binding"]:
        y = [_binding_ms(x, binding) if key == "binding" else x["ms"][int(key)] for _, x in pooled]
        a, b, c = _ols(tok, ctx, y)
        f = {"a_ms": a, "b_ms_per_tok": b, "c_ms_per_ctx": c}
        pred = [_pred(f, t, z) for t, z in zip(tok, ctx)]
        my = statistics.fmean(y)
        r2 = 1 - sum((u - p) ** 2 for u, p in zip(y, pred)) / sum((u - my) ** 2 for u in y)
        fit[key] = {**f, "b_us_per_tok": b * 1e3, "c_ns_per_ctx": c * 1e6, "r2": r2,
                    "ratio_sd": statistics.pstdev(u / p for u, p in zip(y, pred))}
    # sclk_ref: the reference runs' mean running sclk per stage, only when every run recorded it
    sclk_ref = {}
    for s in stages:
        v = [r["sclk_active"].get(str(s)) for r in runs]
        sclk_ref[str(s)] = statistics.fmean(v) if all(x is not None for x in v) else None
    # the largest token budget of the reference runs: verdict's ceiling extrapolates past it
    step = max(token_budget(r["run"])[0] or FULL_STEP_TOK for r in runs)
    return {
        "version": 1, "interval_s": 30.0, "full_step_tok": step, "stages": stages, "binding_stages": binding,
        "runs": runs, "fit": fit, "sclk_ref": sclk_ref,
        "tok_range": [min(tok), max(tok)], "ctx_range": [min(ctx), max(ctx)],
        "match": {"dtok": MATCH_DTOK, "dctx": MATCH_DCTX, "min_n": MATCH_MIN},
        # pooled intervals for the matched ratio: [run index, tok/step, ctx/step, ms/step per stage...]
        "intervals": [[i, round(x["tok_step"], 1), round(x["ctx_step"], 1), *(round(x["ms"][s], 4) for s in stages)]
                      for i, x in pooled],
    }


def save_reference(ref: dict, path: str) -> None:
    """The fit readable, one pooled interval a line."""
    head = json.dumps({k: v for k, v in ref.items() if k != "intervals"}, indent=1)
    rows = ",\n  ".join(json.dumps(r) for r in ref["intervals"])
    Path(path).write_text(f'{head[:-2]},\n "intervals": [\n  {rows}\n ]\n}}\n')


def load_reference(path: str) -> dict:
    return json.loads(Path(path).read_text())


def intercepts_ms(ref: dict) -> tuple[float, ...]:
    """Per stage a (ms): a step's fixed cost (verdict.py's REF_INTERCEPT_MS)."""
    return tuple(ref["fit"][str(s)]["a_ms"] for s in ref["stages"])


def _matched(ivs: list[dict], ref: dict, own: dict) -> dict:
    stages, binding, m = ref["stages"], ref["binding_stages"], ref["match"]
    skip = {i for i, r in enumerate(ref["runs"]) if own["run"] and (r["run"], r["point"]) == (own["run"], own["point"])}
    pool = [r for r in ref["intervals"] if r[0] not in skip]
    col = {s: 3 + j for j, s in enumerate(stages)}
    per = {s: [] for s in stages}
    rb = []
    for x in ivs:
        near = [r for r in pool if abs(r[1] - x["tok_step"]) <= m["dtok"] and abs(r[2] - x["ctx_step"]) <= m["dctx"]]
        if len(near) < m["min_n"]:
            continue
        for s in stages:
            per[s].append(x["ms"][s] / statistics.fmean(r[col[s]] for r in near))
        rb.append(_binding_ms(x, binding) / statistics.fmean(statistics.fmean(r[col[s]] for s in binding) for r in near))
    return {"binding": _summary(rb, "exclusive"), "stages": {s: _summary(per[s], "exclusive")["ratio"] for s in stages},
            "own_run_excluded": bool(skip)}


def ratio(tp, ref: dict, budget: tuple[float, str] | None = None) -> dict:
    """The run's measured / reference ms/step at its own composition, per stage and for the binding
    stages (median, IQR, n), the model-free matched ratio, and each stage's partial-step fixed cost
    (share of wall: sum over intervals of max(0, passes - tok/budget) x a / window). budget: the caller's
    (tokens, source), as verdict's P3 step; else ``token_budget``, else 16,384; kept as full_step_tok / _source."""
    own = identity(tp)
    ivs = intervals(tp)
    out = {"label": own["label"], "node": own["node"], "skipped": None}
    if not ivs:
        return {**out, "skipped": "no ok 30 s producer interval"}
    ivs = [x for x in ivs if x["ctx_step"] is not None]
    if not ivs:
        return {**out, "skipped": "no 'prefill context tok/s' track (import the run with the current importer)"}
    stages = sorted(ivs[0]["ms"])
    if stages != ref["stages"]:
        return {**out, "skipped": f"PP stages {stages} differ from the reference's {ref['stages']}"}
    fit, binding = ref["fit"], ref["binding_stages"]
    sclk = _sclk(tp)
    T = sum(x["dt"] for x in ivs)
    step, step_src = budget or token_budget(own["run"])
    if not step:
        step, step_src = FULL_STEP_TOK, f"default {FULL_STEP_TOK:,.0f}"
    short = sum(max(0.0, x["passes"] - x["tok"] / step) for x in ivs)
    per = []
    for s in stages:
        q = [x["ms"][s] / _pred(fit[str(s)], x["tok_step"], x["ctx_step"]) for x in ivs]
        run_clk, ref_clk = sclk.get(s), ref["sclk_ref"].get(str(s))
        per.append({"stage": s, **_summary(q), "sclk_run": run_clk, "sclk_ref": ref_clk,
                    "clock_ratio": ref_clk / run_clk if run_clk and ref_clk else None,
                    "partial_step_fixed": short * fit[str(s)]["a_ms"] / 1e3 / T})
    qb = [_binding_ms(x, binding) / _pred(fit["binding"], x["tok_step"], x["ctx_step"]) for x in ivs]
    meds = [p["ratio"] for p in per]
    lo_t, hi_t = ref["tok_range"]
    lo_c, hi_c = ref["ctx_range"]
    return {
        **out, "intervals": len(ivs), "window_s": T, "full_step_tok": step, "full_step_source": step_src,
        "tok_step": sum(x["tok"] for x in ivs) / sum(x["passes"] for x in ivs),
        "ctx_step": sum(x["ctx"] for x in ivs) / sum(x["passes"] for x in ivs),
        "outside_ref_share": sum(not (lo_t <= x["tok_step"] <= hi_t and lo_c <= x["ctx_step"] <= hi_c) for x in ivs) / len(ivs),
        "stages": per, "binding": {"stages": binding, **_summary(qb)}, "spread": max(meds) - min(meds),
        "matched": _matched(ivs, ref, own),
    }


def stage_rows(tp, ref: dict | None = None) -> list[dict]:
    """Per stage over the ok intervals: tok/step, ctx/step, F, GPU ms/step, us/token, sclk_run;
    with a reference also the ratio and its IQR (None without one or when ``ratio`` skips)."""
    _include(tp)
    rows = _rows(tp, "SELECT * FROM atom_sf_stage")
    r = ratio(tp, ref) if ref else None
    by = {p["stage"]: p for p in r["stages"]} if r and not r["skipped"] else {}
    out = []
    for x in rows:
        p = by.get(x["stage"], {})
        out.append({"stage": x["stage"], "intervals": x["n"], "tok_step": x["tok_step"], "ctx_step": x["ctx_step"],
                    "f": x["f"], "ms_step": x["ms_step"], "us_tok": x["us_tok"], "ratio": p.get("ratio"),
                    "q25": p.get("q25"), "q75": p.get("q75"), "sclk_run": x["sclk_active"], "sclk_ref": p.get("sclk_ref"),
                    "gpus": x["gpus"]})
    return out


# -- CLI ------------------------------------------------------------------------------------
def _split(specs: list[str]) -> tuple[list[str], list[str] | None]:
    paths = [s.split("=", 1)[0] for s in specs]
    labels = [s.split("=", 1)[1] if "=" in s else None for s in specs]
    return paths, labels


def _fmt_ratio(d: dict) -> str:
    return "-" if d.get("ratio") is None else f"{d['ratio']:.3f}[{d['q25']:.3f},{d['q75']:.3f}]"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hostview.stagefit", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fit", help="fit the reference on traces, write its JSON")
    p.add_argument("out")
    p.add_argument("traces", nargs="+", help="TRACE[=LABEL]")
    p = sub.add_parser("ratio", help="each trace's ratio against a reference JSON")
    p.add_argument("ref")
    p.add_argument("traces", nargs="+", help="TRACE[=LABEL]")
    args = ap.parse_args(argv)
    paths, labels = _split(args.traces)
    if args.cmd == "fit":
        ref = fit_reference(paths, labels if all(labels) else None)
        save_reference(ref, args.out)
        print(f"reference: {', '.join(r['label'] for r in ref['runs'])}  n={len(ref['intervals'])}  "
              f"binding stages {ref['binding_stages']}")
        for k, f in ref["fit"].items():
            print(f"  stage {k}: t = {f['a_ms']:7.2f} ms + {f['b_us_per_tok']:6.3f} us/tok + {f['c_ns_per_ctx']:7.3f} ns/ctx-tok"
                  f"   R2 {f['r2']:.3f}  ratio sd {f['ratio_sd']:.4f}")
        return 0
    ref = load_reference(args.ref)
    for path, label in zip(paths, labels):
        tp = _open(path)
        try:
            r = ratio(tp, ref)
        finally:
            tp.close()
        name = label or r["label"]
        if r["skipped"]:
            print(f"{name}: skipped ({r['skipped']})")
            continue
        m = r["matched"]["binding"]
        print(f"{name:14s} {r['node'] or '':7s} n {r['intervals']:3d}  binding {_fmt_ratio(r['binding'])}  "
              f"matched {_fmt_ratio(m)} n {m['n']}  spread {r['spread']:.3f}  outside-ref {r['outside_ref_share']:.2f}")
        print("    " + " ".join(f"st{p['stage']} {_fmt_ratio(p)}" for p in r["stages"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

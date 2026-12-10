# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Decode step time by batch N per node, and a decode node speed index.

``bins`` reads ``atom.decode_bins`` (N bins per decode node).
``peer_index`` compares each decode node's step time with the run's other
decodes at the same N (within-run peers): it needs at least MIN_PEERS of them,
since with one peer the pair is symmetric by construction (one reads fast
exactly as much as the other reads slow). ``node_index`` compares it with a
reference pooled from several runs' decodes at the same N, the median over many
(run, node) cells; ``build_reference`` makes that reference (a small JSON-able
dict) from traces and records their decode config (``decode_config``: the
model, compilation level, CUDA-graph mode and sizes or eager, quantization,
speculative method and tokens per step, the forced acceptance length, block
size, TP / DCP, KV and index cache dtypes, seats). A run is compared with a
reference only when that config matches (``config_diff``, on parsed values):
another step shape is not a slower node.

Matching: 8-row N cells in [64, 128), each with >= 3 10 s intervals. Above 128
rows (> 512 MTP verify rows) the forward depends on the build (N 148: 50 ms in
one build, 63 ms in another), so it would read builds as nodes. A reference bin
holds the median N and the median wall / forward ms of its cells, each moved to
that N along the reference's forward-vs-N slope; a node cell is compared with
the reference at its own N along the same slope (peers: the run's slope inside
each node, so a slow node moves its level, not the slope). Nodes that read slow
against a first pass over every cell are left out of the reference
(``excluded_slow``).
The reference stands for the build and workload of its traces: rebuild it when
the decode build changes (every node of a run reading slow is that sign).
"""

from __future__ import annotations

import json
import re
import statistics

from hostview.launchfacts import FALLBACK

MIN_N, MAX_N = 64, 128  # cells inside [MIN_N, MAX_N): see the module doc
MIN_INTERVALS = 3  # 10 s intervals in a cell, node and reference side alike; peers: in the node's matched cells
MIN_CELLS = 3  # (run, node) cells in a reference bin: a median of three outvotes one slow node
MIN_PEERS = 2  # within-run: other decodes in a node's cell
SLOW_INDEX = 1.03
# A decode's launch config (key, flag): the reference records it; MATCH must be equal to compare with it.
CONFIG = (("model", "model"), ("level", "level"), ("graph_mode", "cudagraph-mode"), ("eager", "enforce-eager"),
          ("quant", "online-quant-config"), ("spec_method", "method"), ("spec_tokens", "num-speculative-tokens"),
          ("acceptance_length", "spec-decode-acceptance-length"), ("block_size", "block-size"),
          ("tp", "tensor-parallel-size"), ("dcp", "decode-context-parallel-size"), ("kv_cache_dtype", "kv-cache-dtype"),
          ("index_cache_dtype", "index-cache-dtype"), ("graph_sizes", "cudagraph-capture-sizes"), ("seats", "max-num-seqs"))
MATCH = tuple(k for k, _ in CONFIG if k != "seats")  # seats cap N; they do not change the step at a given N
# ATOM's EngineArgs defaults of the flags the verdict reads: an ARGS line without the flag ran them
DEFAULTS = {"seats": str(FALLBACK["max_num_seqs"]),
            "graph_sizes": "[" + ",".join(map(str, FALLBACK["cudagraph_capture_sizes"])) + "]"}


def _rows(tp, sql: str) -> list[dict]:
    return [dict(r.__dict__) for r in tp.query(sql)]


def _cells(tp, min_intervals: int) -> list[dict]:
    return _rows(tp, f"SELECT * FROM atom_decode_cells WHERE cell_lo >= {MIN_N} AND cell_lo + 8 <= {MAX_N} "
                     f"AND intervals >= {min_intervals} AND fwd_ms IS NOT NULL")


def decode_config(run: str | None, node: str) -> dict | None:
    """Decode node D<i>-*'s launch config from its launch argv (the run's RunSource: a skill run's launch snapshot of
    decode<i>, a kit run's d<i>/env.txt ARGS line): {key: the flag's value as launched, "on" for a flag without one,
    DEFAULTS or None when absent} per CONFIG key; None without the argv."""
    from hostview.runsrc import open_run

    m = re.match(r"D(\d+)-", node)
    try:
        snap = open_run(run).launch(f"decode{m.group(1)}") if run and m else None
    except (OSError, ValueError):
        return None
    if not snap or snap.get("argv") is None:
        return None
    args = "ARGS " + " ".join(str(x) for x in snap["argv"])
    flags = {}
    for part in re.split(r"\s+--(?=[A-Za-z])", args)[1:]:  # a value runs to the next flag: lists and JSON keep spaces
        name, val = (re.split(r"[ =]", part.strip(), maxsplit=1) + [""])[:2]
        flags[name.replace("_", "-")] = val.strip() or "on"
    return {k: flags.get(f, DEFAULTS.get(k)) for k, f in CONFIG}


def config_from_argv(argv: list[str], facts: dict | None = None) -> dict:
    """decode_config from a launch argv (a skill run's atom.launch): each CONFIG flag as launched, "on" for a flag
    without a value; seats and graph sizes from ``facts`` (launchfacts.resolve) when the argv lacks them."""
    flags: dict[str, str] = {}
    for i, a in enumerate(argv):
        if not a.startswith("--"):
            continue
        name, eq, val = a[2:].partition("=")
        nxt = argv[i + 1] if i + 1 < len(argv) else None
        flags[name.replace("_", "-")] = val if eq else nxt if nxt is not None and not nxt.startswith("--") else "on"
    out = {k: flags.get(f, DEFAULTS.get(k)) for k, f in CONFIG}
    for k, fact in (("seats", "max_num_seqs"), ("graph_sizes", "cudagraph_capture_sizes")):
        if dict(CONFIG)[k] not in flags and (facts or {}).get(fact):
            v = facts[fact]["value"]
            out[k] = "[" + ",".join(map(str, v)) + "]" if isinstance(v, list) else str(v)
    return out


def _norm(key: str, v):
    """A config value as compared: graph sizes a sorted int tuple, the model its basename, JSON canonical, numbers
    floats, else the text with its spaces collapsed."""
    if v is None:
        return None
    v = " ".join(str(v).split())
    if key == "graph_sizes":
        return tuple(sorted({int(x) for x in re.findall(r"\d+", v)}))
    if key == "model":
        return v.rstrip("/").rsplit("/", 1)[-1]
    try:
        return float(v)
    except ValueError:
        pass
    try:
        return json.dumps(json.loads(v), sort_keys=True)
    except ValueError:
        return v


def _common(cfgs: list[dict | None]) -> dict | None:
    """One config for several decodes ('mixed: a, b' where they differ); None when one is unknown."""
    if not cfgs or any(c is None for c in cfgs):
        return None
    out = {}
    for k, _ in CONFIG:
        vs = {_norm(k, c.get(k)): c.get(k) for c in cfgs}
        out[k] = next(iter(vs.values())) if len(vs) == 1 else "mixed: " + ", ".join(sorted(map(str, vs.values())))
    return out


def config_diff(ref: dict, cfg: dict | None) -> str:
    """'' when the reference's decode config matches ``cfg`` on MATCH (parsed values, ``_norm``); else why the run is
    not compared with it."""
    rc = ref.get("config")
    if not rc:
        return "the reference records no decode config (an older reference: rebuild it with decode_index.build_reference)"
    if cfg is None:
        return "the run's decode config is not readable (no launch argv of the decode: snapshot or ARGS line)"
    diff = [f"{k} {rc.get(k)} vs the run's {cfg.get(k)}" if len(str(rc.get(k)) + str(cfg.get(k))) < 40 else f"{k} differ"
            for k in MATCH if _norm(k, rc.get(k)) != _norm(k, cfg.get(k))]
    return f"reference config differs ({', '.join(diff)})" if diff else ""


def bins(tp, pooled: bool = False) -> list[dict]:
    """Per decode node and N bin (``atom_decode_bins``); ``pooled`` adds node 'all' (every decode)."""
    return [r for r in _rows(tp, "SELECT * FROM atom_decode_bins") if pooled or r["node"] != "all"]


def _match(cells: list[dict], ref: dict) -> dict | None:
    """One node's matched cells against the reference, step-weighted; None when none match."""
    rb, beta = {b["lo"]: b for b in ref["bins"]}, ref["beta_ms_per_row"]
    cs = [(c, rb[c["cell_lo"]]) for c in cells if c["cell_lo"] in rb]
    st = sum(c["steps"] for c, _ in cs)
    if not st:
        return None

    def mean(f):
        return sum(f(c, b) * c["steps"] for c, b in cs) / st

    wall, fwd = mean(lambda c, b: c["wall_ms"]), mean(lambda c, b: c["fwd_ms"])
    rwall = mean(lambda c, b: b["wall_ms"] + beta * (c["n"] - b["n"]))
    rfwd = mean(lambda c, b: b["fwd_ms"] + beta * (c["n"] - b["n"]))
    cx = [(c, b) for c, b in cs if c["ctx_k"] is not None and b["ctx_k"] is not None]
    sx = sum(c["steps"] for c, _ in cx)
    return {
        "cells": len(cs), "intervals": sum(c["intervals"] for c, _ in cs), "steps": st, "n": mean(lambda c, b: c["n"]),
        "wall_ms": wall, "ref_wall_ms": rwall, "index": wall / rwall, "excess_ms": wall - rwall,
        "fwd_ms": fwd, "ref_fwd_ms": rfwd, "index_fwd": fwd / rfwd, "excess_fwd_ms": fwd - rfwd,
        "ctx_k": sum(c["ctx_k"] * c["steps"] for c, _ in cx) / sx if sx else None,
        "ref_ctx_k": sum(b["ctx_k"] * c["steps"] for c, b in cx) / sx if sx else None,
    }


def _medians(cells: list[tuple[int, dict]], beta: float, min_cells: int = MIN_CELLS) -> list[dict]:
    pool: dict[int, list] = {}
    for i, c in cells:
        pool.setdefault(c["cell_lo"], []).append((i, c))
    out = []
    for lo, cs in sorted(pool.items()):
        if len(cs) < min_cells:
            continue
        n = statistics.median(c["n"] for _, c in cs)
        ctx = [c["ctx_k"] for _, c in cs if c["ctx_k"] is not None]
        out.append({
            "lo": lo, "hi": lo + 8, "n": n,
            "wall_ms": statistics.median(c["wall_ms"] - beta * (c["n"] - n) for _, c in cs),
            "fwd_ms": statistics.median(c["fwd_ms"] - beta * (c["n"] - n) for _, c in cs),
            "ctx_k": statistics.median(ctx) if ctx else None,
            "cells": [f"{i}:{c['node']}" for i, c in cs],  # source index : decode node
        })
    return out


def _slope(bins_: list[dict]) -> float:
    """Least-squares forward ms per row over the reference bins."""
    if len(bins_) < 2:
        return 0.0
    mx = sum(b["n"] for b in bins_) / len(bins_)
    my = sum(b["fwd_ms"] for b in bins_) / len(bins_)
    sxx = sum((b["n"] - mx) ** 2 for b in bins_)
    return sum((b["n"] - mx) * (b["fwd_ms"] - my) for b in bins_) / sxx if sxx else 0.0


def build_reference(traces: list[str]) -> dict:
    """Pool every trace's decode cells into per-bin medians and record the decodes' config (JSON-able; see the
    module doc)."""
    from hostview.cli import _tp

    sources, cells = [], []
    for i, trace in enumerate(traces):
        tp = _tp(trace)
        try:
            tp.query("INCLUDE PERFETTO MODULE atom.decode_bins")
            w = _rows(tp, "SELECT EXTRACT_ARG(arg_set_id, 'debug.run') AS run, EXTRACT_ARG(arg_set_id, 'debug.point') "
                          "AS point FROM slice WHERE name = 'atom.contract' AND EXTRACT_ARG(arg_set_id, 'debug.run') "
                          "IS NOT NULL LIMIT 1")
            cs = _cells(tp, MIN_INTERVALS)
        finally:
            tp.close()
        run, point = (w[0]["run"] or "", w[0]["point"] or "") if w else ("", "")
        decodes = sorted({c["node"] for c in cs})
        sources.append({"run": run.rstrip("/").split("/")[-1], "point": point, "trace": trace, "decodes": decodes,
                        "config": _common([decode_config(run, n) for n in decodes])})
        cells += [(i, c) for c in cs]
    first = {"bins": _medians(cells, 0.0)}  # pass 1: every cell, no N shift
    beta = first["beta_ms_per_row"] = _slope(first["bins"])
    slow = {}
    for key in sorted({f"{i}:{c['node']}" for i, c in cells}):
        m = _match([c for i, c in cells if f"{i}:{c['node']}" == key], first)
        if m and m["index"] > SLOW_INDEX:
            slow[key] = round(m["index"], 3)
    keep = [(i, c) for i, c in cells if f"{i}:{c['node']}" not in slow]
    return {"version": 2, "min_n": MIN_N, "max_n": MAX_N, "min_intervals": MIN_INTERVALS, "min_cells": MIN_CELLS,
            "beta_ms_per_row": beta, "config": _common([s["config"] for s in sources]), "sources": sources,
            "excluded_slow": slow, "bins": _medians(keep, beta)}


def node_index(tp, ref: dict) -> list[dict]:
    """Per decode node: step time over the reference's at the node's N (index), and the ms/step excess.

    wall = the node's step time (``index``, ``excess_ms``; slow = index > SLOW_INDEX), fwd = TP
    rank 0's forward; matched_share = the node's decode steps in cells the reference covers.
    """
    total = {r["node"]: r["steps"] for r in _rows(tp, "SELECT node, sum(steps) AS steps FROM atom_decode_iv_n GROUP BY node")}
    by: dict[str, list] = {}
    for c in _cells(tp, MIN_INTERVALS):
        by.setdefault(c["node"], []).append(c)
    out = []
    for node, cs in sorted(by.items()):
        m = _match(cs, ref)
        if m:
            out.append({"node": node, "matched_share": m["steps"] / total[node], **m, "slow": m["index"] > SLOW_INDEX})
    return out


def _within_slope(tp) -> float:
    """Forward ms per row, least squares inside each decode node (its own mean N and forward removed), N in the cells."""
    by: dict[str, list] = {}
    for r in _rows(tp, f"SELECT node, n, fwd_ms FROM atom_decode_iv_n WHERE n >= {MIN_N} AND n < {MAX_N} AND fwd_ms IS NOT NULL"):
        by.setdefault(r["node"], []).append((r["n"], r["fwd_ms"]))
    sxy = sxx = 0.0
    for pts in by.values():
        mx, my = sum(x for x, _ in pts) / len(pts), sum(y for _, y in pts) / len(pts)
        sxy += sum((x - mx) * (y - my) for x, y in pts)
        sxx += sum((x - mx) ** 2 for x, _ in pts)
    return sxy / sxx if sxx else 0.0


def peer_index(tp) -> dict[str, dict]:
    """Per decode node: its step time over its peers' (the run's other decodes) at matched N, as node_index reads the
    reference: per 8-row cell the median of the peers with an interval there (>= MIN_PEERS), moved to the node's N
    along the within-node slope; judged on >= MIN_INTERVALS matched intervals, else {"why": ...}. Two passes, as
    build_reference: peers slow in the first are left out of the second (``slow_peers``); a node left with fewer than
    MIN_PEERS keeps a first-pass failure (slow peers only raised its bar), else is not judged."""
    total = {r["node"]: r["steps"] for r in _rows(tp, "SELECT node, sum(steps) AS steps FROM atom_decode_iv_n GROUP BY node")}
    cells, beta = _cells(tp, 1), _within_slope(tp)

    def judge(node: str, peers: list[str]) -> dict:
        if len(peers) < MIN_PEERS:
            return {"why": f"{len(peers)} other decode(s) in the run (>= {MIN_PEERS} needed)"}
        ref = {"bins": _medians([(0, c) for c in cells if c["node"] in peers], beta, MIN_PEERS), "beta_ms_per_row": beta}
        m = _match([c for c in cells if c["node"] == node], ref)
        if not m or m["intervals"] < MIN_INTERVALS:
            return {"why": f"{m['intervals'] if m else 0} intervals in N cells shared with >= {MIN_PEERS} other decodes "
                           f"(>= {MIN_INTERVALS} needed)"}
        return {"peers": peers, "beta_ms_per_row": beta, "matched_share": m["steps"] / total[node], **m,
                "slow": m["index"] > SLOW_INDEX}

    first = {node: judge(node, [n for n in sorted(total) if n != node]) for node in sorted(total)}
    slow = {n for n, x in first.items() if x.get("slow")}
    out = {}
    for node, x in first.items():
        drop = sorted(slow - {node})
        if not drop or "why" in x:
            out[node] = x
            continue
        clean = [n for n in sorted(total) if n != node and n not in slow]
        y = judge(node, clean)
        why = f"{len(clean)} other decode(s) left (>= {MIN_PEERS} needed)" if len(clean) < MIN_PEERS else y.get("why")
        out[node] = ({**y, "slow_peers": drop} if "index" in y else {**x, "slow_peers": drop} if x["slow"] else
                     {"why": f"a peer is slow ({', '.join(drop)}): {why}", "slow_peers": drop})
    return out

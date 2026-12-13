#!/usr/bin/env python3
"""Rank x step table and one rank's breakdown over per-rank kineto traces.

    l2_steps.py <trace>... [--breakdown RANK [--kind KIND] [--kernel NAME]...]

Each trace is one rank's `*.pt.trace.json(.gz)`; the rank is named after the
trace's directory (`rank_0`, `dp1_tp0`, ...). A step is a `user_annotation`
whose label matches STEP_LABEL; its window is the label's GPU annotation
range and its kernels are the kernels starting inside it, both found by
ATOM's `tools/parse_trace.py`. Prints one JSON object:

- `ranks`, `rank_steps`: per rank and step, step time (the GPU window),
  compute (union of non-collective kernels), collective (union of collective
  kernels) and pre-collective wait (this rank's collective time minus the
  smallest across ranks at the same step index), all in ms; a rank is a
  straggler when its mean step time exceeds the cross-rank median by more
  than 10%; `dummy_share` is the fraction of its steps that are DP dummies.
- `input_dims`: whether any `cpu_op` event carries `Input Dims`, i.e.
  whether the server recorded shapes.
- with `--breakdown RANK`, `breakdown` and `kernel_verdict` over that rank's
  steps of kind KIND (a label prefix such as `decode`; default every
  non-dummy step).
- with `--kernel NAME` (repeatable), `breakdown.named`: per name, its
  (grid, block) groups with `top_kernels`' fields. A named kernel counts in
  the step whose GPU window start is the last at or before its own start, over
  every step label, inside the window or not; KIND then keeps that rank's
  steps as above. A name that never ran in a kept step has an empty list.
"""

import argparse
import bisect
import importlib.util
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))
import atomprof  # noqa: E402

STEP_LABEL = re.compile(r"^(dummy_)?(eager_)?(prefill|decode)\[")
# ponytail: name patterns cover RCCL/NCCL and aiter's custom collectives;
# a new collective library needs its kernel names added here.
COLLECTIVE = re.compile(r"nccl|rccl|all_?reduce|all_?gather|reduce_?scatter|"
                        r"cross_device_reduce|all_?to_?all|quick_?reduce", re.I)
# First match wins; anything unmatched is "other".
CATEGORIES = [
    ("collective", COLLECTIVE),
    ("moe", re.compile(r"moe|expert|topk", re.I)),
    ("attention", re.compile(r"attn|attention|fmha|mha_|mla|paged|flash|pa_", re.I)),
    ("gemm", re.compile(r"gemm|gemv|matmul|Cijk|wvSplitK|mfma", re.I)),
    ("norm_elementwise", re.compile(r"norm|elementwise|act_and_mul|silu|gelu|rope|rotary|"
                                    r"quant|softmax|reduce", re.I)),
    ("copy", re.compile(r"copy|memcpy|memset|cat_|concat|scatter|gather|index", re.I)),
]
TOP = 10


def _atom_tool(name):
    path = atomprof.atom_root() / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"atom_tools_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


summary = _atom_tool("analyze_trace_summary")
parse_trace = _atom_tool("parse_trace")


def category(name):
    return next((cat for cat, pattern in CATEGORIES if pattern.search(name)), "other")


def _span(kernel):
    return float(kernel["ts"]), parse_trace.event_end(kernel)


def load_rank(path):
    """Steps of one rank trace, in time order, and whether shapes were recorded."""
    events = summary.load_trace_events(str(path))
    labels = sorted((e for e in events if e.get("ph") == "X" and e.get("cat") == "user_annotation"
                     and STEP_LABEL.match(e.get("name", ""))), key=lambda e: e["ts"])
    gpu_labels = [e for e in events if e.get("cat") == "gpu_user_annotation"]
    kernels = [e for e in events if e.get("cat") == "kernel"]
    steps = []
    for label in labels:
        start, end = parse_trace.decode_gpu_window(gpu_labels, label)
        in_window = parse_trace.replay_kernels_in_window(kernels, start, end)
        coll = [_span(k) for k in in_window if COLLECTIVE.search(k["name"])]
        comp = [_span(k) for k in in_window if not COLLECTIVE.search(k["name"])]
        compute = parse_trace.union_duration(comp)
        collective = parse_trace.union_duration(coll)
        busy = parse_trace.union_duration(comp + coll)
        steps.append({"label": label["name"], "kind": summary.parse_label(label["name"])["type"],
                      "start_us": start, "window_us": end - start, "kernels": in_window,
                      "span_kernels": [], "compute_us": compute,
                      "collective_us": collective, "overlap_us": compute + collective - busy,
                      "gap_us": max(end - start - busy, 0.0)})
    # A step's span runs from its window start to the next step's, so kernels
    # launched after the window (the sampler's) still belong to a step.
    by_start = sorted(steps, key=lambda s: s["start_us"])
    starts = [s["start_us"] for s in by_start]
    for k in kernels:
        i = bisect.bisect_right(starts, float(k["ts"])) - 1
        if i >= 0:
            by_start[i]["span_kernels"].append(k)
    input_dims = any(e.get("cat") == "cpu_op" and "Input Dims" in (e.get("args") or {})
                     for e in events)
    return steps, input_dims


def _ms(us):
    return round(us / 1000, 4)


def rank_table(ranks):
    """`rank_steps` rows for {rank: steps}."""
    depth = max(len(steps) for steps in ranks.values())
    floor = [min(s[i]["collective_us"] for s in ranks.values() if i < len(s)) for i in range(depth)]
    means = {r: statistics.mean(s["window_us"] for s in steps) if steps else 0.0
             for r, steps in ranks.items()}
    median = statistics.median(means.values())
    return [{"rank": rank, "steps": [s["label"] for s in steps],
             "step_ms": [_ms(s["window_us"]) for s in steps],
             "compute_ms": [_ms(s["compute_us"]) for s in steps],
             "collective_ms": [_ms(s["collective_us"]) for s in steps],
             "wait_ms": [_ms(s["collective_us"] - floor[i]) for i, s in enumerate(steps)],
             "mean_step_ms": _ms(means[rank]),
             "straggler": means[rank] > 1.1 * median,
             "dummy_share": (sum(s["kind"].startswith("dummy_") for s in steps) / len(steps)
                             if steps else None)}
            for rank, steps in ranks.items()]


def _add_call(groups, k, step):
    """Count kernel `k` of `step` into its (name, grid, block) group."""
    args = k.get("args") or {}
    key = (k["name"], tuple(args.get("grid", ())), tuple(args.get("block", ())))
    g = groups.setdefault(key, {
        # ROCm kineto records no registers or shared memory, and no grid
        # or block on graph replays; each stays null where missing.
        "name": k["name"], "grid": args.get("grid"), "block": args.get("block"),
        "registers": args.get("registers per thread"),
        "shared_memory": args.get("shared memory"),
        "calls": 0, "total_us": 0.0, "step_regime": step["label"]})
    g["calls"] += 1
    g["total_us"] += k["dur"]


def _rows(groups, window):
    return [{**{k: v for k, v in g.items() if k != "total_us"},
             "total_ms": _ms(g["total_us"]), "per_call_ms": _ms(g["total_us"] / g["calls"]),
             "time_share": round(g["total_us"] / window, 4)} for g in groups]


def breakdown(rank, steps, kind=None, names=()):
    """`breakdown` and `kernel_verdict` over the steps of one rank."""
    steps = [s for s in steps if s["kind"] == kind] if kind else \
        [s for s in steps if not s["kind"].startswith("dummy_")]
    if not steps:
        raise SystemExit(f"rank {rank}: no steps of kind {kind or 'non-dummy'}")
    window = sum(s["window_us"] for s in steps)
    categories, groups = defaultdict(float), {}
    for step in steps:
        for k in step["kernels"]:
            categories[category(k["name"])] += k["dur"]
            _add_call(groups, k, step)
    kernel_us = sum(categories.values())
    top = sorted(groups.values(), key=lambda g: -g["total_us"])
    kinds = {s["kind"] for s in steps}
    graphs = {k for k in kinds if "eager" not in k and "prefill" not in k}
    gap_share = sum(s["gap_us"] for s in steps) / window
    if gap_share > 0.2:
        verdict = "between kernels"
    elif sum(g["total_us"] for g in top[:5]) > kernel_us / 2:
        verdict = "few kernels"
    else:
        verdict = "spread"
    out = {"rank": rank, "steps": len(steps),
           "categories": {c: _ms(us) for c, us in sorted(categories.items(), key=lambda x: -x[1])},
           "top_kernels": _rows(top[:TOP], window),
           "overlap_ms": _ms(sum(s["overlap_us"] for s in steps)),
           "graph_mode": "graph" if graphs == kinds else "eager" if not graphs else "mixed",
           "launch_gap_share": round(gap_share, 4)}
    if names:
        named = {name: {} for name in names}
        for step in steps:
            for k in step["span_kernels"]:
                if k["name"] in named:
                    _add_call(named[k["name"]], k, step)
        out["named"] = {name: _rows(sorted(g.values(), key=lambda g: -g["total_us"]), window)
                        for name, g in named.items()}
    return out, verdict


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("traces", nargs="+", help="one kineto trace per rank, in its rank directory")
    p.add_argument("--breakdown", metavar="RANK", help="rank directory name to break down")
    p.add_argument("--kind", help="label kind to break down, e.g. decode or eager_decode")
    p.add_argument("--kernel", action="append", default=[], metavar="NAME",
                   help="kernel name to time per (grid, block) under breakdown.named; repeatable")
    a = p.parse_args(argv)
    if a.kernel and a.breakdown is None:
        p.error("--kernel needs --breakdown")
    ranks, traces, input_dims = {}, {}, False
    for trace in a.traces:
        rank = Path(trace).parent.name
        if rank in ranks:
            p.error(f"two traces for rank {rank}")
        ranks[rank], dims = load_rank(trace)
        traces[rank] = trace
        input_dims |= dims
    if not any(ranks.values()):
        p.error("no step labels in any trace")
    out = {"ranks": [{"rank": r, "trace": traces[r]} for r in ranks],
           "rank_steps": rank_table(ranks), "input_dims": input_dims}
    if a.breakdown is not None:
        if a.breakdown not in ranks:
            p.error(f"--breakdown {a.breakdown}: not one of {sorted(ranks)}")
        out["breakdown"], out["kernel_verdict"] = breakdown(a.breakdown, ranks[a.breakdown], a.kind,
                                                        a.kernel)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

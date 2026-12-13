#!/usr/bin/env python3
"""Put chosen L1, L2 and L3 profiling runs on one self-contained HTML page.

    overview.py --lang zh|en --out <dir> RUN_DIR...

Reads each run's findings.md (its last json block and the prose before it),
an L1 run's `inputs/report-data.json`, an L3 run's `inputs/l2_findings.md`
and an L3 run's ktrace summary, which its block names. Writes
`<out>/overview.html` and `<out>/inputs.json` (`{"lang", "runs"}`, each run
relative to `<out>`). The page loads nothing: inline SVG with hover titles,
colour through classes, links relative to `<out>`. It holds nothing that
depends on when, where or in which argument order it was made, so the same
runs give the same bytes. A run with no findings.md, no parseable last
block or a layer other than l1, l2, l3 stops the generator with one line
per run on stderr and exit status 1. So does an L1 run's report-data.json
or an L3 run's ktrace summary that is present but does not read,
parse or hold a JSON object (an absent one shows as not recorded), and,
with L1 and L3 but no L2 chosen, an L3 run's `inputs/l2_findings.md` with
no parseable last block. Each line starts with the bad file's path, and
nothing is written.
"""

import argparse
import html
import json
import os
import posixpath
import re
import statistics
import sys
from collections import namedtuple
from pathlib import Path
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "shared"), str(HERE.parent / "l1-serving")]
from atomprof import JSON_BLOCK, findings_block  # noqa: E402
from l1_timeline import bundles, points  # noqa: E402

LAYERS = ("l1", "l2", "l3")  # the layers a page covers; findings_block refuses any other

# Every fixed string on the page; identifiers, values, units and prose are not translated.
STRINGS = {
    "title": {"zh": "性能总览", "en": "Performance overview"},
    "summary": {"zh": "摘要", "en": "Summary"},
    "runs": {"zh": "运行", "en": "Runs"},
    "col_layer": {"zh": "层", "en": "Layer"},
    "col_run": {"zh": "运行目录", "en": "Run"},
    "col_deployment": {"zh": "部署", "en": "Deployment"},
    "col_verdict": {"zh": "结论", "en": "Verdict"},
    "same_analysis": {"zh": "是否同一次分析", "en": "Same analysis"},
    "result_one": {"zh": "所选运行属于同一次分析。", "en": "The chosen runs belong to one analysis."},
    "result_partial": {"zh": "能核对的配对都一致，其余无法核对。",
                       "en": "Every pair that could be checked matches; the others could not be checked."},
    "result_mismatch": {"zh": "所选运行可能不属于同一次分析。",
                        "en": "The chosen runs may not belong to one analysis."},
    "result_none": {"zh": "只选了一层，没有可核对的配对。",
                    "en": "Only one layer was chosen; there is no pair to check."},
    "col_field": {"zh": "字段", "en": "Field"},
    "col_value": {"zh": "本运行的值", "en": "Value here"},
    "col_against": {"zh": "对比的运行与值", "en": "Compared runs and values"},
    "col_status": {"zh": "状态", "en": "Status"},
    "status_match": {"zh": "一致", "en": "match"},
    "status_mismatch": {"zh": "不一致", "en": "mismatch"},
    "status_unchecked": {"zh": "未核对", "en": "not checked"},
    "intrusions": {"zh": "侵入记录", "en": "Intrusions"},
    "none": {"zh": "无", "en": "none"},
    "not_recorded": {"zh": "未记录", "en": "not recorded"},
    "ttft_split": {"zh": "TTFT 拆分", "en": "TTFT split"},
    "itl_vs_batch": {"zh": "ITL 与批大小", "en": "ITL against batch size"},
    "throughput": {"zh": "吞吐", "en": "Throughput"},
    "failures": {"zh": "失败计数", "en": "Failures"},
    "per_instance": {"zh": "各实例均值", "en": "Per-instance means"},
    "anomalies": {"zh": "异常窗口", "en": "Anomaly windows"},
    "clock_offsets": {"zh": "时钟偏移", "en": "Clock offsets"},
    "host": {"zh": "主机视图", "en": "Host view"},
    "time_series": {"zh": "关键指标时间序列（阴影为异常窗口）",
                    "en": "Key metrics over time (anomaly windows shaded)"},
    "rank_steps": {"zh": "各 rank 的步耗时（每步均值）", "en": "Steps per rank (mean over steps)"},
    "categories": {"zh": "内核类别", "en": "Kernel categories"},
    "top_kernels": {"zh": "主要内核", "en": "Top kernels"},
    "inflation": {"zh": "窗口膨胀", "en": "Window inflation"},
    "l3_handoff": {"zh": "L3 交接", "en": "L3 handoff"},
    "consistency": {"zh": "一致性", "en": "Consistency"},
    "perturbation": {"zh": "扰动", "en": "Perturbation"},
    "stall_share": {"zh": "停顿占比", "en": "Stall shares"},
    "hotspots": {"zh": "热点指令", "en": "Hotspots"},
    "counters": {"zh": "计数器", "en": "Counters"},
    "roofline": {"zh": "Roofline", "en": "Roofline"},
    "evidence": {"zh": "证据", "en": "Evidence"},
    "directions": {"zh": "优化方向", "en": "Directions"},
    "phase_totals": {"zh": "各阶段总耗时", "en": "Phase totals"},
    "stage_overview": {"zh": "各阶段每波次平均耗时（按类别标注）", "en": "Mean per-wave time per phase, by class"},
    "phase_sources": {"zh": "阶段与源码", "en": "Phases and their source"},
    "proposals": {"zh": "优化提案", "en": "Proposals"},
    "ktrace_ranks": {"zh": "各 rank 的追踪与视图", "en": "Traces and views per rank"},
    "viewers": {"zh": "查看器", "en": "Viewers"},
    "prose": {"zh": "发现原文", "en": "Findings prose"},
}

PALETTE = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2")
STYLE = (
    "body{font-family:sans-serif;margin:0 auto;max-width:80em;padding:0 16px;"
    "color:#222;background:#fff}"
    "table{border-collapse:collapse;margin:4px 0;display:block;overflow-x:auto}"
    "th,td{border:1px solid #ccc;padding:2px 6px;text-align:left;vertical-align:top;font-size:13px}"
    "td,code{overflow-wrap:anywhere}"
    "pre{white-space:pre-wrap;background:#f6f6f6;padding:8px}"
    "section{border-top:2px solid #888;margin-top:16px}"
    "svg{max-width:100%;height:auto;display:block}"
    "svg text{font-size:11px;fill:#333}"
    ".r{text-anchor:end}"
    ".axis{stroke:#999}"
    ".band{fill:#f5a623;fill-opacity:0.3}"
    "polyline{fill:none;stroke-width:1.5}"
    + "".join(f"polyline.c{i}{{stroke:{c}}}rect.c{i},circle.c{i},text.c{i}{{fill:{c}}}"
              for i, c in enumerate(PALETTE))
)

# L1 time-series panels and the statistic each plots, in page order.
TS_PANELS = (("decode_itl", "mean"), ("decode_batch_size", "mean"),
             *((f"{role}_{m}", "mean") for m in ("gpu_forward", "queue_time")
               for role in ("standalone", "prefill", "decode")),
             ("pd_kv_transfer", "mean"), ("decode_queues", "waiting_kv"), ("mesh_ttft", "mean"))
STEP_COLS = ("rank", "steps", "mean_step_ms", "compute_ms", "collective_ms", "wait_ms", "straggler",
             "dummy_share")
DEPLOYMENT = {"l1": ("meta.model", "meta.instances"),  # from report-data.json
              "l2": ("capture.instance", "capture.host", "l3_handoff.tp"),
              "l3": ("run.venue", "run.arch")}
VERDICT = {"l1": "forward_verdict.verdict", "l2": "kernel_verdict", "l3": "verdict.class"}
W, H, L, B = 640, 160, 56, 18  # chart width, height, left and bottom margins

Run = namedtuple("Run", "layer rel dir block prose report")


def get(d, path):
    """The value at a dotted `path` of nested objects, None where any step is absent."""
    for key in path.split("."):
        d = d.get(key) if isinstance(d, dict) else None
    return d


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def same_analysis(run_dirs):
    """(result, pairs): whether the runs may belong to one analysis.

    Each L2 run is paired with the chosen L1 runs on its
    `capture.l1_baseline_forward_ms` against their `l2_handoff.baseline_forward_ms`.
    Each L3 run is paired with the chosen L2 runs on its `inputs/l2_findings.md`
    against their findings.md, byte for byte, or, with L1 but no L2 chosen,
    with the L1 runs on that copy's `capture.l1_baseline_forward_ms`. A pair
    is a match when it equals some side, a mismatch when it differs from all,
    unchecked when either side is null or absent. The result is `mismatch`
    when any pair mismatches, else `one` when all match, else `partial`;
    `none` with no pair. A pair is a dict: `run`, `field`, `value`,
    `against` [(run dir, value)] and `status`.
    """
    runs = {k: [] for k in LAYERS}
    for d in map(Path, run_dirs):
        block = findings_block(d, LAYERS)
        runs[block["layer"]].append((d, block))
    l1 = [(d, get(b, "l2_handoff.baseline_forward_ms")) for d, b in runs["l1"]]
    l2 = [(d, d / "findings.md") for d, _ in runs["l2"]]
    pairs = []

    def pair(run, field, value, against, same):
        sides = [v for _, v in against if v is not None]
        status = ("unchecked" if value is None or not sides
                  else "match" if any(same(value, v) for v in sides) else "mismatch")
        pairs.append({"run": run, "field": field, "value": value, "against": against,
                      "status": status})

    def equal(a, b):
        return a == b

    def same_bytes(a, b):
        return a.read_bytes() == b.read_bytes()

    field = "capture.l1_baseline_forward_ms"
    if l1:
        for d, b in runs["l2"]:
            pair(d, field, get(b, field), l1, equal)
    for d, _ in runs["l3"]:
        copy = d / "inputs" / "l2_findings.md"
        if l2:
            pair(d, "inputs/l2_findings.md", copy if copy.is_file() else None, l2, same_bytes)
        elif l1:
            value = get(findings_block(copy, LAYERS), field) if copy.is_file() else None
            pair(d, f"inputs/l2_findings.md: {field}", value, l1, equal)
    statuses = {p["status"] for p in pairs}
    result = ("none" if not pairs else "mismatch" if "mismatch" in statuses
              else "one" if statuses == {"match"} else "partial")
    return result, pairs


def esc(v):
    return html.escape(str(v))


def T(key):
    """A fixed string's element; `render` fills in its text in the page's language."""
    return f'<span data-t="{key}"></span>'


def fmt(v):
    """A recorded scalar as recorded: numbers by repr, null as "not recorded"."""
    if v is None:
        return T("not_recorded")
    return esc(v if isinstance(v, str) else json.dumps(v))


def show(v):
    """Any recorded JSON value: an object as a key table, a list of objects as a row table."""
    if isinstance(v, (dict, list)) and not v:
        return T("none")
    if isinstance(v, dict):
        rows = "".join(f"<tr><th>{esc(k)}</th><td>{show(x)}</td></tr>" for k, x in v.items())
        return f"<table>{rows}</table>"
    if isinstance(v, list):
        if all(isinstance(x, dict) for x in v):
            cols = list(dict.fromkeys(k for x in v for k in x))
            head = "".join(f"<th>{esc(k)}</th>" for k in cols)
            rows = "".join("<tr>" + "".join(f"<td>{show(x.get(k))}</td>" for k in cols) + "</tr>"
                           for x in v)
            return f"<table><tr>{head}</tr>{rows}</table>"
        if all(isinstance(x, str) for x in v):
            return "<ul>" + "".join(f"<li>{esc(x)}</li>" for x in v) + "</ul>"
        return ", ".join(show(x) for x in v)
    return fmt(v)


def link(rel, text=None):
    return f'<a href="{esc(quote(rel))}">{esc(rel if text is None else text)}</a>'


def file_link(run_rel, path):
    """A link to `path` inside a run, relative to the overview; plain text when not relative."""
    if not isinstance(path, str) or posixpath.isabs(path):
        return show(path)
    return link(posixpath.normpath(posixpath.join(run_rel, path)), path)


def part(key, source, content):
    return f"<h3>{T(key)} <code>{esc(source)}</code></h3>{content}"


def n1(x):
    return f"{x:.1f}"


def line_chart(lines, x0, x1, bands, xunit):
    """Lines of (name, [(x, y, title)]) over x0..x1, y from 0 to their max.

    Each point is a circle holding its title; each band (start, end, title)
    is shaded under the lines across the plot's height.
    """
    ymax = max((y for _, pts in lines for _, y, _ in pts), default=0) or 1
    span = (x1 - x0) or 1

    def X(x):
        return L + (W - L - 8) * (x - x0) / span

    def Y(y):
        return H - B - (H - B - 6) * y / ymax

    out = [f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}">']
    for start, end, title in bands:
        a, b = (min(max(X(t), L), W - 8) for t in (start, end))
        out.append(f'<rect class="band" x="{n1(a)}" y="6" width="{n1(b - a)}" '
                   f'height="{H - B - 6}"><title>{esc(title)}</title></rect>')
    out.append(f'<line class="axis" x1="{L}" y1="{H - B}" x2="{W - 8}" y2="{H - B}"></line>'
               f'<line class="axis" x1="{L}" y1="6" x2="{L}" y2="{H - B}"></line>'
               f'<text class="r" x="{L - 4}" y="14">{ymax:.4g}</text>'
               f'<text class="r" x="{L - 4}" y="{H - B}">0</text>'
               f'<text x="{L}" y="{H - 4}">{x0:.4g}</text>'
               f'<text class="r" x="{W - 8}" y="{H - 4}">{x1:.4g} {esc(xunit)}</text>')
    for i, (name, pts) in enumerate(lines):
        c = f"c{i % len(PALETTE)}"
        xy = [(n1(X(x)), n1(Y(y)), title) for x, y, title in pts]
        out.append(f'<polyline class="{c}" points="{" ".join(f"{x},{y}" for x, y, _ in xy)}">'
                   f'<title>{esc(name)}</title></polyline>')
        out += [f'<circle class="{c}" cx="{x}" cy="{y}" r="2"><title>{esc(t)}</title></circle>'
                for x, y, t in xy]
        out.append(f'<text class="{c} r" x="{W - 8}" y="{18 + 12 * i}">{esc(name)}</text>')
    return "".join(out) + "</svg>"


def bar_chart(bars):
    """Horizontal bars of (label, value, shown value), scaled to the largest."""
    if not bars:
        return T("not_recorded")
    top = max(v for _, v, _ in bars) or 1
    x0, room = 3 * L, W - 3 * L - 120
    out = [f'<svg viewBox="0 0 {W} {16 * len(bars) + 4}" width="{W}" height="{16 * len(bars) + 4}">']
    for i, (label, v, shown) in enumerate(bars):
        y = 4 + 16 * i
        width = room * max(v, 0) / top
        out.append(f'<text class="r" x="{x0 - 4}" y="{y + 11}">{esc(label)}</text>'
                   f'<rect class="c{i % len(PALETTE)}" x="{x0}" y="{y}" width="{n1(width)}" '
                   f'height="12"><title>{esc(label)}: {esc(shown)}</title></rect>'
                   f'<text x="{n1(x0 + width + 4)}" y="{y + 11}">{esc(shown)}</text>')
    return "".join(out) + "</svg>"


def stacked_bar(segments):
    """One bar of (label, value) segments, each with its title, and a legend under it."""
    if not segments:
        return ""
    total = sum(v for _, v in segments) or 1
    height = 28 + 14 * len(segments)
    out, x = [f'<svg viewBox="0 0 {W} {height}" width="{W}" height="{height}">'], 0.0
    for i, (label, v) in enumerate(segments):
        width = (W - 8) * max(v, 0) / total
        c = f"c{i % len(PALETTE)}"
        out.append(f'<rect class="{c}" x="{n1(x)}" y="4" width="{n1(width)}" height="16">'
                   f'<title>{esc(label)}: {esc(json.dumps(v))}</title></rect>'
                   f'<text class="{c}" x="0" y="{36 + 14 * i}">{esc(label)}: {esc(json.dumps(v))}</text>')
        x += width
    return "".join(out) + "</svg>"


def per_step(v):
    """A per-step list as its mean (4 decimals), or its length when it holds labels."""
    if not isinstance(v, list):
        return v
    nums = [x for x in v if isnum(x)]
    return f"{statistics.fmean(nums):.4f}" if nums else len(v)


def time_series(report, anomalies):
    """One chart per report-data panel present, one line per instance, anomalies shaded."""
    if report is None:
        return T("not_recorded")
    t0, t1 = report["meta"]["start"], report["meta"]["end"]
    bands = [(a["start_us"] / 1e6 - t0, a["end_us"] / 1e6 - t0,
              f"{a.get('series')} [{a.get('instance')}] {json.dumps(a['start_us'])}-"
              f"{json.dumps(a['end_us'])} us") for a in anomalies
             if isinstance(a, dict) and isnum(a.get("start_us")) and isnum(a.get("end_us"))]
    panels = {p["id"]: p for p in report.get("panels") or []}
    charts = []
    for pid, stat in TS_PANELS:
        if pid not in panels:
            continue
        unit = panels[pid].get("unit", "")
        lines = [(inst, [(t - t0, v, f"{inst} +{t - t0:.1f} s: {json.dumps(v)} {unit}")
                         for t, v in points(series, stat, (t0, t1))])
                 for inst, series in bundles(panels[pid])]
        lines = [line for line in lines if line[1]]
        if lines:
            charts.append(f"<p><code>{esc(pid)}.{esc(stat)}</code> ({esc(unit)})</p>"
                          + line_chart(lines, 0, t1 - t0, bands, "s"))
    return "".join(charts) or T("none")


def host_summary(run_rel, host):
    """(key, text, href or None) of each value the host part shows of an L1 block's `host`, in page order: spans on
    or off, the verdict's GPU-bound and binding role, its ranked failing ids, one item per missing input, the L2
    target's reason, and links to the trace, the card and the verdict. `accept.py overview` reads them back."""
    def text(v):
        return v if isinstance(v, str) else json.dumps(v)

    spans = get(host, "spans")
    items = [("spans", "on" if spans is True else "off" if spans is False else text(spans), None)]
    items += [(k, text(get(host, k)), None) for k in ("verdict.gpu_bound", "verdict.binding_role", "verdict.failing")]
    missing = get(host, "missing")
    items += [("missing", f"{get(m, 'input')}: {get(m, 'status')}", None)
              for m in (missing if isinstance(missing, list) else [])]
    items.append(("l2_target.reason", text(get(host, "l2_target.reason")), None))
    for k in ("trace", "card", "verdict.path"):
        v = get(host, k)
        rel = isinstance(v, str) and not posixpath.isabs(v)
        items.append((k, text(v), quote(posixpath.normpath(posixpath.join(run_rel, v))) if rel else None))
    return items


def host_part(r):
    """The host view's part: each value of `host_summary` in an element of its own, keyed by `data-host`."""
    rows = "".join(
        f"<tr><th>{esc(k)}</th><td>"
        + (f'<a data-host="{k}" href="{esc(href)}">{esc(t)}</a>' if href else f'<span data-host="{k}">{esc(t)}</span>')
        + "</td></tr>" for k, t, href in host_summary(r.rel, r.block["host"]))
    return part("host", "host", f"<table>{rows}</table>")


def l1_parts(r):
    b = r.block
    split = get(b, "e2e.ttft_split_ms")
    segments = [(k, v) for k, v in split.items() if isnum(v)] if isinstance(split, dict) else []
    rows = get(b, "e2e.itl_vs_batch")
    pts = [(row["batch_size"], row["itl_mean_ms"],
            f"batch_size {json.dumps(row['batch_size'])}: {json.dumps(row['itl_mean_ms'])} ms")
           for row in rows or [] if isinstance(row, dict)
           and isnum(row.get("batch_size")) and isnum(row.get("itl_mean_ms"))]
    itl = line_chart([("itl_mean_ms", pts)], min(p[0] for p in pts), max(p[0] for p in pts),
                     [], "batch_size") if pts else ""
    return [part("ttft_split", "e2e.ttft_split_ms", stacked_bar(segments) + show(split)),
            part("itl_vs_batch", "e2e.itl_vs_batch", itl + show(rows)),
            *(part(key, f"e2e.{key}", show(get(b, f"e2e.{key}")))
              for key in ("throughput", "failures", "per_instance")),
            *(part(key, key, show(b.get(key))) for key in ("anomalies", "clock_offsets")),
            part("time_series", "inputs/report-data.json",
                 time_series(r.report, b.get("anomalies") or [])),
            *([host_part(r)] if "host" in b else [])]


def l2_parts(r):
    b = r.block
    steps = b.get("rank_steps")
    if isinstance(steps, list):
        steps = [{k: per_step(row.get(k)) for k in STEP_COLS} for row in steps if isinstance(row, dict)]
    cats = get(b, "breakdown.categories")
    cats = {k: v for k, v in cats.items() if isnum(v)} if isinstance(cats, dict) else {}
    total = sum(cats.values())
    bars = [(k, v, f"{json.dumps(v)} ({100 * v / total:.1f}%)") for k, v in cats.items()] if total else []
    return [part("rank_steps", "rank_steps", show(steps)),
            part("categories", "breakdown.categories", bar_chart(bars)
                 + show({"launch_gap_share": get(b, "breakdown.launch_gap_share")})),
            part("top_kernels", "breakdown.top_kernels", show(get(b, "breakdown.top_kernels"))),
            part("inflation", "capture.inflation", show(get(b, "capture.inflation"))),
            part("l3_handoff", "l3_handoff", show(b.get("l3_handoff")))]


def summary_phases(r):
    """The ktrace summary's phases, name to object; empty when it is absent or holds none."""
    phases = r.report.get("phases") if r.report else None
    return {k: p for k, p in phases.items() if isinstance(p, dict)} if isinstance(phases, dict) else {}


def phase_totals(r):
    bars = [(k, p["total_ns"], f"{json.dumps(p['total_ns'])} ns") for k, p in summary_phases(r).items()
            if isnum(p.get("total_ns"))]
    return part("phase_totals", "pipeline.ktrace_summary", bar_chart(bars))


def ktrace_part(r):
    """Mean per-wave time per phase with its class, phase totals, phase sources, perturbation,
    proposals and every rank's native trace and view."""
    b = r.block
    phases = get(b, "pipeline.ktrace.phases")
    cls = ({p["name"]: p.get("class") for p in phases if isinstance(p, dict) and isinstance(p.get("name"), str)}
           if isinstance(phases, list) else {})
    stage = [(f"{k} ({cls[k]})" if cls.get(k) else k, p["total_ns"] / p["count"],
              f"{p['total_ns'] / p['count']:.1f} ns") for k, p in summary_phases(r).items()
             if isnum(p.get("total_ns")) and isnum(p.get("count")) and p["count"] > 0]
    ranks = get(b, "pipeline.ktrace.ranks")
    rows = "".join(f"<tr><td>{fmt(x.get('rank'))}</td><td>{file_link(r.rel, x.get('trace'))}</td>"
                   f"<td>{file_link(r.rel, x.get('view'))}</td></tr>"
                   for x in (ranks if isinstance(ranks, list) else []) if isinstance(x, dict))
    ranks = f"<table><tr><th>rank</th><th>trace</th><th>view</th></tr>{rows}</table>" if rows else show(ranks)
    return ('<details open class="ktrace"><summary>KTRACE <code>pipeline.ktrace</code></summary>'
            + part("stage_overview", "pipeline.ktrace_summary", bar_chart(stage)) + phase_totals(r)
            + part("phase_sources", "pipeline.ktrace.phases", show(phases))
            + part("perturbation", "run.perturbation", show(get(b, "run.perturbation")))
            + part("proposals", "directions", show(b.get("directions")))
            + part("ktrace_ranks", "pipeline.ktrace.ranks", ranks) + "</details>")


def l3_parts(r):
    b = r.block
    ktrace = get(b, "pipeline.ktrace")
    stall = get(b, "pipeline.att.stall_share")
    stall = [(k, v, f"{100 * v:.1f}%") for k, v in stall.items() if isnum(v)] if isinstance(stall, dict) else []
    # With KTRACE, perturbation and directions show once, inside the KTRACE part.
    parts = [part("consistency", "run.consistency", show(get(b, "run.consistency"))),
             *([] if ktrace else [part("perturbation", "run.perturbation", show(get(b, "run.perturbation")))]),
             part("stall_share", "pipeline.att.stall_share", bar_chart(stall)),
             part("hotspots", "pipeline.att.hotspots", show(get(b, "pipeline.att.hotspots"))),
             part("counters", "pipeline.counters", show(get(b, "pipeline.counters"))),
             part("roofline", "pipeline.roofline", show(get(b, "pipeline.roofline"))),
             part("evidence", "verdict.evidence", show(get(b, "verdict.evidence"))),
             *([] if ktrace else [part("directions", "directions", show(b.get("directions")))])]
    if ktrace:
        parts.append(ktrace_part(r))
    elif get(b, "run.venue") == "standalone":
        parts.append(phase_totals(r))
    return parts


PARTS = {"l1": l1_parts, "l2": l2_parts, "l3": l3_parts}


def section(r):
    viewers = r.block.get("viewers")
    if isinstance(viewers, list) and viewers:
        viewers = "<ul>" + "".join(
            f"<li>{file_link(r.rel, v.get('path'))} {fmt(v.get('open_with'))}</li>"
            for v in viewers if isinstance(v, dict)) + "</ul>"
    else:
        viewers = show(viewers)
    return (f'<section data-run="{esc(r.rel)}" data-layer="{r.layer}"><details open>'
            f"<summary>{r.layer.upper()} <code>{esc(r.rel)}</code></summary>"
            + "".join(PARTS[r.layer](r))
            + f"<h3>{T('viewers')}</h3>{viewers}"
            f"<details><summary>{T('prose')}</summary><pre>{esc(r.prose)}</pre></details>"
            "</details></section>")


def summary(runs, result, pairs, out):
    def rel(path):
        return os.path.relpath(os.path.abspath(path), os.path.abspath(out))

    def cell(v):
        return link(rel(v)) if isinstance(v, Path) else fmt(v)

    head = "".join(f"<th>{T(k)}</th>" for k in ("col_layer", "col_run", "col_deployment", "col_verdict"))
    rows = "".join(
        f"<tr><td>{r.layer.upper()}</td><td>{link(posixpath.join(r.rel, 'findings.md'), r.rel)}</td>"
        f"<td>{show({k: get(r.report if r.layer == 'l1' else r.block, k) for k in DEPLOYMENT[r.layer]})}</td>"
        f"<td>{show(get(r.block, VERDICT[r.layer]))}</td></tr>" for r in runs)
    pair_head = "".join(f"<th>{T(k)}</th>" for k in ("col_run", "col_field", "col_value",
                                                     "col_against", "col_status"))
    pair_rows = "".join(
        f"<tr><td>{esc(rel(p['run']))}</td><td><code>{esc(p['field'])}</code></td>"
        f"<td>{cell(p['value'])}</td>"
        f"<td>{'; '.join(f'{esc(rel(d))}: {cell(v)}' for d, v in p['against'])}</td>"
        f"<td>{T('status_' + p['status'])}</td></tr>" for p in pairs)
    intrusions = [{"run": r.rel, **i} for r in runs for i in r.block.get("intrusions") or []
                  if isinstance(i, dict)]
    return (f"<section id=\"summary\"><h2>{T('summary')}</h2>"
            f"<h3>{T('runs')}</h3><table><tr>{head}</tr>{rows}</table>"
            f'<div id="same-analysis" data-result="{result}"><h3>{T("same_analysis")}</h3>'
            f"<p>{T('result_' + result)}</p>"
            + (f"<table><tr>{pair_head}</tr>{pair_rows}</table>" if pairs else "")
            + f"</div><h3>{T('intrusions')}</h3>{show(intrusions)}</section>")


def render(runs, lang, result, pairs, out):
    """The page for runs sorted by layer and path."""
    page = (f'<!DOCTYPE html>\n<html lang="{lang}"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title data-t="title"></title><style>{STYLE}</style></head>\n<body>'
            '<h1 data-t="title"></h1>\n' + summary(runs, result, pairs, out) + "\n"
            + "\n".join(section(r) for r in runs) + "\n</body></html>\n")
    # Prose and values are escaped, so only T's empty elements match.
    return re.sub(r'data-t="(\w+)"></', lambda m: f'data-t="{m[1]}">{esc(STRINGS[m[1]][lang])}</', page)


def side_file(d, block):
    """The file `load` reads into Run.report: L1's report-data, an L3's ktrace summary in any venue."""
    if block["layer"] == "l1":
        return d / "inputs" / "report-data.json"
    rel = get(block, "pipeline.ktrace_summary")
    if block["layer"] == "l3" and isinstance(rel, str):
        return d / rel
    return None


def read_object(path):
    """The JSON object in `path`, None when absent; ValueError `<path>: <reason>` when it does not read."""
    if path is None or not path.is_file():
        return None
    try:
        value = json.loads(path.read_text())
    except OSError as e:
        raise ValueError(f"{path}: {e.strerror}") from None
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def load(run_dirs, out):
    """(runs sorted by layer and path relative to `out`, one error line per bad run)."""
    runs, bad = [], []
    for d in map(Path, run_dirs):
        path = d / "findings.md"
        try:
            block = findings_block(path, LAYERS)
            text = path.read_text()
            report = read_object(side_file(d, block))
        except OSError as e:
            bad.append(f"{path}: {e.strerror}")
            continue
        except ValueError as e:
            bad.append(str(e))
            continue
        prose = text[:list(JSON_BLOCK.finditer(text))[-1].start()]
        rel = os.path.relpath(os.path.abspath(d), os.path.abspath(out))
        runs.append(Run(block["layer"], rel, d, block, prose, report))
    return sorted(runs, key=lambda r: (r.layer, r.rel)), bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", choices=("zh", "en"), required=True, help="language of the fixed text")
    ap.add_argument("--out", type=Path, required=True, help="./atomprof_runs/overview-<UTC stamp>/")
    ap.add_argument("runs", nargs="+", help="L1, L2 and L3 run directories")
    args = ap.parse_args(argv)
    runs, bad = load(args.runs, args.out)
    if bad:
        print("\n".join(bad), file=sys.stderr)
        return 1
    try:
        result, pairs = same_analysis([r.dir for r in runs])
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    page = args.out / "overview.html"
    page.write_text(render(runs, args.lang, result, pairs, args.out), encoding="utf-8")
    (args.out / "inputs.json").write_text(json.dumps(
        {"lang": args.lang, "runs": [r.rel for r in runs]}, indent=1) + "\n")
    print(f"{page} ({result})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

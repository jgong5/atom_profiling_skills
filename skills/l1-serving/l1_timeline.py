#!/usr/bin/env python3
"""Build the L1 serving timeline and breakdown from AIPerf and report-data.json.

    l1_timeline.py --aiperf profile_export.jsonl --report report-data.json \\
        --out <run_dir>/artifacts [--anomalies] [--phase profiling] \\
        [--aiperf-offset-us X] [--report-offset-us Y] [--chunked-transfer] \\
        [--decode-log server.log ...] [--aiperf-log aiperf/logs/aiperf.log]

Writes `<out>/l1_timeline.json.gz`: ATOM's AIPerf Chrome trace with every
`ts` moved to Unix-epoch microseconds, plus one counter track per
report-data panel and instance. Writes `<out>/l1_breakdown.json` and prints
it: the TTFT split, ITL against decode batch size, throughput, the
inside/outside-forward verdict, per-instance means, a suggested L2 handoff,
and with `--anomalies` the anomaly windows. Means and the handoff cover only
the report points whose rate window lies inside the AIPerf phase. `e2e.failures`
counts failed KV transfers from the PD servers' logs, requests AIPerf
cancelled from its log, and empty replies from its records; a count whose
input was not given is null. Its keys are named as in the L1 findings block.

With a host view (`<out>/host/host.json`, which `hostview analyze` writes)
no Chrome file is written: the breakdown carries that block whole as
`host`, its `trace` is the timeline, its `l2_target` picks the L2 handoff,
and KV-transfer failures are the host view's count over every server log
of the recording (`<run_dir>/host/logs/`), so `--decode-log` is refused.

Each offset is the `offset_us` that `clock_offset` recorded for the host the
input came from; it is subtracted from every time of that input as it loads,
so both inputs sit on this host's clock.
"""

import argparse
import functools
import gzip
import importlib.util
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))
from aiperf_log import phase_done  # noqa: E402
from atomprof import atom_root  # noqa: E402

COUNTER_PID = 2
ANOMALY_FACTOR = 2.0
L2_WINDOW_S = 4
REGIME = {"decode": ("decode_batch_size", "decode_context_tokens"),  # an L2 target's step regime panels
          "prefill": ("prefill_batch_tokens", "prefill_context_tokens")}
# ATOM's request-level lines for a failed KV transfer, on the decode (consumer) and the prefill (producer) side,
# logged once per TP rank; the request id is the one group that matched. Sub-request lines (a block, a slot) are
# not here: whether each ends in a request-level line is not known.
KV_FAILED = re.compile(r"\[CONSUMER\] req (\S+) failed;"
                       r"|\[CONSUMER\] Producer reported transfer failure for req (\S+)"
                       r"|KV receive failed for request (\S+); aborting it"
                       r"|\[PRODUCER\] transfer (?:failed|FAILED) for req (\S+)")


@functools.cache
def load_converter():
    """ATOM's aiperf_to_chrome_trace module, loaded by path as ATOM's own loader does."""
    path = atom_root() / ".github" / "scripts" / "aiperf_to_chrome_trace.py"
    spec = importlib.util.spec_from_file_location("aiperf_to_chrome_trace", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def bundles(panel):
    """(instance, series) per instance of a panel, or ("all", aggregate) when it has none."""
    scoped = [(i, b.get("series") or {}) for i, b in (panel.get("instances") or {}).items()]
    return scoped or [("all", panel.get("series") or {})]


def tracks(panel):
    """("all", aggregate) then (instance, series) for each instance of a panel."""
    return [("all", panel.get("series") or {})] + [
        (i, b.get("series") or {}) for i, b in (panel.get("instances") or {}).items()]


def points(series, stat="mean", span=None):
    """Non-null (t, v) of a statistic, only those with t inside `span` (lo, hi) when given."""
    return [(t, v) for t, v in series.get(stat) or []
            if v is not None and (span is None or span[0] <= t <= span[1])]


def panel_series(panels):
    """(track name '<panel> <statistic> [<instance>]', unit, points) per panel, instance and statistic with points:
    the host view's report-data counter tracks."""
    for panel in panels:
        for instance, series in bundles(panel):
            for stat in series:
                if pts := points(series, stat):
                    yield f"{panel['id']} {stat} [{instance}]", panel.get("unit") or "", pts


def mean(pts):
    return statistics.fmean(v for _, v in pts) if pts else None


def sub(a, b):
    return None if a is None or b is None else a - b


def ratio(a, b):
    return None if a is None or not b else a / b


def shift_records(records, offset_us):
    """AIPerf records with every `*_ns` metadata time moved back by `offset_us`."""
    shift = round(offset_us * 1000)
    for r in records:
        md = r.get("metadata")
        if isinstance(md, dict):
            for k, v in md.items():
                if k.endswith("_ns") and isinstance(v, (int, float)):
                    md[k] = v - shift
    return records


def shift_report(report, offset_us):
    """report-data with every series point's time moved back by `offset_us`."""
    for p in report["panels"]:
        for _, series in tracks(p):
            for pts in series.values():
                for pt in pts:
                    pt[0] -= offset_us / 1e6
    return report


def counter_events(report):
    """One `ph: C` track per panel and instance; series points are [unix_s, value]."""
    events = [{"name": "process_name", "ph": "M", "pid": COUNTER_PID, "tid": 0,
               "args": {"name": "ATOM Prometheus (report-data.json)"}}]
    for panel in report["panels"]:
        unit = panel.get("unit", "")
        for instance, series in tracks(panel):
            by_t = defaultdict(dict)
            for stat in series:
                for t, v in points(series, stat):
                    by_t[t][stat] = v
            name = f"{panel['id']} [{instance}] ({unit})"
            events += [{"name": name, "ph": "C", "pid": COUNTER_PID, "ts": t * 1e6, "args": args}
                       for t, args in sorted(by_t.items())]
    return events


def build_timeline(records, report, phase="profiling"):
    """ATOM's `build_trace` on epoch microseconds, with the report-data counter tracks."""
    trace = load_converter().build_trace(records, phase=phase)
    shift = trace["metadata"]["origin_ns"] / 1000
    for event in trace["traceEvents"]:
        if "ts" in event:
            event["ts"] += shift
    trace["traceEvents"] += counter_events(report)
    return trace


def phase_rows(records, phase="profiling"):
    return [r for r in records if isinstance(r.get("metadata"), dict)
            and phase in (None, r["metadata"].get("benchmark_phase"))]


def phase_span(rows):
    """(first start, last end) of the records in Unix seconds, or None without a start."""
    starts = [r["metadata"]["request_start_ns"] for r in rows if "request_start_ns" in r["metadata"]]
    ends = [r["metadata"].get("request_end_ns", 0) for r in rows]
    return (min(starts) / 1e9, max(ends + starts) / 1e9) if starts else None


def means_window(report, records, phase="profiling"):
    """The report points the run means average: (lo, hi) in Unix seconds, or None.

    Each point summarizes the preceding `meta.window` seconds, so lo is the
    phase's first start plus that window and hi its last end: no point mixes
    warmup or the ramp before the phase. A phase shorter than the window has
    no such point; lo is then the phase start.
    """
    span = phase_span(phase_rows(records, phase))
    if span is None:
        return None
    start, end = span
    lo = start + report["meta"].get("window", 0)
    return (lo if lo <= end else start, end)


def throughput(records, phase="profiling"):
    """Requests and tokens per second over the phase's first start to last end."""
    metric = load_converter().metric_value
    rows = phase_rows(records, phase)
    errors = sum(1 for r in rows if r.get("error"))
    span = phase_span(rows)
    span_s = span[1] - span[0] if span else 0
    if not span_s:
        return {"requests": len(rows), "errors": errors, "duration_s": span_s}
    tokens = {k: sum(metric(r.get("metrics") or {}, k) or 0 for r in rows)
              for k in ("input_sequence_length", "output_sequence_length")}
    return {"requests": len(rows), "errors": errors, "duration_s": span_s,
            "requests_per_s": len(rows) / span_s,
            "input_tok_per_s": tokens["input_sequence_length"] / span_s,
            "output_tok_per_s": tokens["output_sequence_length"] / span_s}


def untimed(path):
    """(None, line) of each line of a log: a log given whole, without its clock."""
    with open(path, errors="replace") as f:
        for line in f:
            yield None, line


def cancelled(aiperf_log, phase="profiling"):
    """Requests AIPerf cancelled: the sum of the phase's `Phase <phase> complete` lines of its log.

    ValueError when the log has no such line: the AIPerf run did not finish that phase.
    """
    text = Path(aiperf_log).read_text(errors="replace")
    done = [d["cancelled"] for d in phase_done(text, phase)]
    if not done:
        raise ValueError(f"{aiperf_log}: no `Phase {phase or '<phase>'} complete` line; "
                         f"the AIPerf run did not finish that phase")
    return sum(done)


def failures(records, pd, logs=(), aiperf_log=None, phase="profiling", window=None):
    """KV transfer failures, cancelled requests and empty replies, each an int or None.

    `kv_transfer` is the distinct request ids of the KV_FAILED lines over every
    server log given, prefill and decode: a request's producer and consumer, and
    each TP rank, log the same id, so it counts once. `logs` holds one iterable
    of (t, line) per log, t the line's Unix seconds on this host's clock or None;
    with `window` (lo, hi) a line counts only when t lies in it, without one
    every line counts (logs that cover the run alone). None when aggregated or
    with no log. `cancelled` is `cancelled(aiperf_log)`; None with no log.
    `empty_replies` counts the phase's records AIPerf failed with
    `InvalidInferenceResultError`.
    """
    kv = None
    if pd and logs:
        ids = set()
        for lines in logs:
            for t, line in lines:
                if window is None or (t is not None and window[0] <= t <= window[1]):
                    m = KV_FAILED.search(line)
                    if m:
                        ids.add(m[m.lastindex])
        kv = len(ids)
    empty = sum(1 for r in phase_rows(records, phase)
                if (r.get("error") or {}).get("type") == "InvalidInferenceResultError")
    return {"kv_transfer": kv, "cancelled": cancelled(aiperf_log, phase) if aiperf_log else None,
            "empty_replies": empty}


def host_kv_transfer(recording):
    """KV-transfer failures as the host view of a recording (`<run_dir>/host`) counts them, its phase summary's
    `events.kv_transfer`: over the server logs it reads, dated on its clocks, inside its window. None when it read
    no log (it skips one in ATOM_LOG_MORE's format) or the run is aggregated."""
    from hostview.runsrc import PHASE, SkillRun  # hostview imports this module: only the host view path needs it

    return (SkillRun(recording).point(PHASE)["events"] or {}).get("kv_transfer")


def roles(panels):
    """(prefill role, decode role, PD?) of a report: `api_ttft` exists only when aggregated."""
    if "api_ttft" in panels:
        return "standalone", "standalone", False
    return "prefill", "decode", True


def breakdown(report, span=None, chunked=False, topology_guard=None):
    """TTFT split, ITL against batch size, forward verdict and per-instance means.

    Means average the report points inside `span` (`means_window`); ITL
    against batch size groups every point by its batch size. PD routing is
    mesh TTFT minus both servers' TTFT on the relay path, where the router
    sends decode only after prefill answers, and mesh minus decode TTFT when
    `chunked` (prefill and decode sent together).
    """
    panels = {p["id"]: p for p in report["panels"]}
    pre, dec, pd = roles(panels)

    def m(pid):
        return mean(points(panels[pid].get("series") or {}, span=span)) if pid in panels else None

    ttft = m("mesh_ttft" if pd else "api_ttft")
    kv = m("pd_kv_transfer") if pd else None
    routing = sub(m("mesh_ttft"), m("decode_ttft"))
    if not chunked:
        routing = sub(routing, m("prefill_ttft"))
    split = {"routing": routing if pd else None,
             "prefill_queue": m(f"{pre}_queue_time"),
             "prefill_forward": m(f"{pre}_request_gpu_forward"),
             "kv_transfer_wait": kv,
             "first_decode": sub(m("decode_ttft"), kv) if pd else None}
    shares = {"itl_forward_share": ratio(m(f"{dec}_gpu_forward"), m("decode_itl")),
              "ttft_forward_share": ratio(split["prefill_forward"], ttft),
              "ttft_queue_share": ratio(split["prefill_queue"], ttft)}
    missing = [k for k, v in shares.items() if v is None]
    if missing and not topology_guard:
        raise ValueError(f"report-data lacks the panels or points for {', '.join(missing)} "
                         f"(TTFT {ttft}, split {split}, points within {span})")
    if topology_guard:
        split = {key: None for key in split}
        verdict = {"verdict": "not judged", **{key: None for key in shares}, "reason": topology_guard["reason"]}
    else:
        inside = shares["itl_forward_share"] > 0.5 and shares["ttft_forward_share"] > 0.5
        verdict = {"verdict": "inside" if inside else "outside", **shares}

    itl = panels.get("decode_itl", {}).get("series") or {}
    batch = dict(points(panels.get("decode_batch_size", {}).get("series") or {}))
    p90 = dict(points(itl, "p90"))
    groups = defaultdict(list)
    for t, v in points(itl):
        if t in batch:
            groups[round(batch[t])].append((t, v))
    itl_vs_batch = [{"batch_size": b, "steps": len(g), "itl_mean_ms": mean(g),
                     "itl_p90_ms": mean([(t, p90[t]) for t, _ in g if t in p90])}
                    for b, g in sorted(groups.items())]
    if topology_guard:
        itl_vs_batch = []

    per_instance = defaultdict(dict)
    for p in report["panels"]:
        if p.get("unit") == "ms" and p.get("instances"):
            for instance, series in bundles(p):
                per_instance[(p["role"], instance)][p["id"]] = mean(points(series, span=span))
    per_instance = [{"role": r, "instance": i, "means_ms": v}
                    for (r, i), v in sorted(per_instance.items())]
    if topology_guard:
        # These panels may combine DP ranks before an instance is attached.
        # Client throughput and failures below are independently scoped.
        ttft = None
        per_instance = []
    return {"ttft_ms": ttft, "ttft_split_ms": split, "itl_ms": None if topology_guard else m("decode_itl"),
            "itl_vs_batch": itl_vs_batch, "per_instance": per_instance}, verdict


def anomalies(report):
    """Report steps whose p90 TTFT, ITL or queue time exceeds twice the run median.

    Adjacent flagged steps merge into one window; each window carries the
    mean batch-size and context-token panels of its instance over it.
    """
    step = report["meta"]["step"]
    panels = {p["id"]: p for p in report["panels"]}
    regime_ids = ("decode_batch_size", "prefill_context_tokens", "decode_context_tokens")
    windows = []
    for p in report["panels"]:
        if not (p["id"].endswith("_ttft") or p["id"] == "decode_itl"
                or p["id"].endswith("_queue_time")):
            continue
        for instance, series in bundles(p):
            pts = points(series, "p90")
            median = statistics.median(v for _, v in pts) if pts else 0
            flagged = [t for t, v in pts if median > 0 and v > ANOMALY_FACTOR * median]
            runs = []
            for t in flagged:
                if runs and t - runs[-1][1] <= step:
                    runs[-1][1] = t
                else:
                    runs.append([t, t])
            for first, last in runs:
                start = first - step
                regime = {}
                for rid in regime_ids:
                    if rid in panels:
                        src = dict(bundles(panels[rid])).get(instance) or panels[rid].get("series") or {}
                        regime[rid] = mean([(t, v) for t, v in points(src) if start < t <= last])
                windows.append({"start_us": start * 1e6, "end_us": last * 1e6, "role": p["role"],
                                "instance": instance, "series": f"{p['id']}.p90",
                                "median": median, "peak": max(v for t, v in pts if first <= t <= last),
                                "regime": regime})
    return sorted(windows, key=lambda w: w["start_us"])


def l2_handoff(report, span=None, target=None):
    """An L2 target: the host view's `target` (its `l2_target`: role, instance, reason, stage) when given, else the
    decode role's instance with the longest mean forward step. The target's role names the report's own role: a
    standalone server is the decode role.

    Baseline and regime come from the instance's own panels; means and medians cover the report points inside
    `span` (`means_window`). ValueError when the target's instance has no forward step there.
    """
    panels = {p["id"]: p for p in report["panels"]}
    pre, dec, _ = roles(panels)
    role = {"prefill": pre, "decode": dec}[target["role"]] if target else dec
    fwd = dict(bundles(panels[f"{role}_gpu_forward"]))
    if target:
        instance = target["instance"]
        baseline = mean(points(fwd.get(instance) or {}, span=span))
        if baseline is None:
            raise ValueError(f"host.l2_target: {role} instance {instance} has no {role}_gpu_forward points "
                             f"within {span} in report-data")
    else:
        means = [(mean(points(s, span=span)), i) for i, s in fwd.items()]
        baseline, instance = max((v, i) for v, i in means if v is not None)
    kind = "prefill" if role == "prefill" else "decode"
    regime = {"kind": kind}
    for rid in REGIME[kind]:
        if rid in panels:
            src = dict(bundles(panels[rid])).get(instance) or panels[rid].get("series") or {}
            vals = [v for _, v in points(src, span=span)]
            regime[rid] = statistics.median(vals) if vals else None
    out = {"role": role, "instance": instance, "suggested_window_s": L2_WINDOW_S,
           "step_regime": regime, "baseline_forward_ms": baseline}
    if target:
        out.update(reason=target["reason"], stage=target["stage"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aiperf", type=Path, required=True, help="AIPerf profile_export.jsonl")
    ap.add_argument("--report", type=Path, required=True, help="ATOM report-data.json")
    ap.add_argument("--out", type=Path, required=True, help="<run_dir>/artifacts")
    ap.add_argument("--phase", default="profiling", help="AIPerf benchmark phase; 'all' for every phase")
    ap.add_argument("--anomalies", action="store_true", help="add anomaly windows")
    ap.add_argument("--aiperf-offset-us", type=float, default=0.0,
                    help="clock offset of the AIPerf host (clock_offset's offset_us)")
    ap.add_argument("--report-offset-us", type=float, default=0.0,
                    help="clock offset of the Prometheus host (clock_offset's offset_us)")
    ap.add_argument("--chunked-transfer", action="store_true",
                    help="PD prefill uses Mooncake chunked transfer: routing excludes prefill TTFT")
    ap.add_argument("--decode-log", type=Path, action="append", default=[],
                    help="a PD server's log, prefill or decode, covering this run alone (repeatable; "
                         "not with a host view, whose server logs L1 reads)")
    ap.add_argument("--aiperf-log", type=Path, help="AIPerf's <artifact dir>/logs/aiperf.log")
    args = ap.parse_args(argv)
    phase = None if args.phase == "all" else args.phase
    host_json = args.out / "host" / "host.json"
    host = json.loads(host_json.read_text()) if host_json.is_file() else None
    recording = args.out.parent / "host"
    if host is not None and args.decode_log:
        ap.error(f"--decode-log: {host_json} exists, so L1 reads every server log of the recording, "
                 f"{recording / 'logs'}/")

    records = shift_records(load_converter().load_records(args.aiperf), args.aiperf_offset_us)
    report = shift_report(json.loads(args.report.read_text()), args.report_offset_us)
    args.out.mkdir(parents=True, exist_ok=True)
    if host is None:
        timeline = args.out / "l1_timeline.json.gz"
        with gzip.open(timeline, "wt") as f:
            json.dump(build_timeline(records, report, phase), f, separators=(",", ":"))
        rel = f"{args.out.name}/{timeline.name}"
        logs = [untimed(p) for p in args.decode_log]
    else:
        rel, logs = host["trace"], ()

    span = means_window(report, records, phase)
    from hostview.topology import guard_from_recording

    topology_guard = guard_from_recording(recording) or (host or {}).get("topology_guard")
    e2e, verdict = breakdown(report, span, args.chunked_transfer, topology_guard)
    if topology_guard:
        e2e["topology_guard"] = topology_guard
    e2e["means_window_s"] = span and list(span)
    e2e["throughput"] = throughput(records, phase)
    pd = roles({p["id"] for p in report["panels"]})[2]
    e2e["failures"] = failures(records, pd, logs, args.aiperf_log, phase)
    if host is not None:
        e2e["failures"]["kv_transfer"] = host_kv_transfer(recording)
    out = {"timeline": rel, "e2e": e2e, "forward_verdict": verdict,
           "l2_handoff": {} if topology_guard else l2_handoff(report, span, host and host["l2_target"]),
           "viewers": [{"path": rel, "open_with": "Perfetto UI (https://ui.perfetto.dev)"}]}
    if host is not None:
        out["host"] = host
    if args.anomalies:
        out["anomalies"] = [] if topology_guard else anomalies(report)
    text = json.dumps(out, indent=2)
    (args.out / "l1_breakdown.json").write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

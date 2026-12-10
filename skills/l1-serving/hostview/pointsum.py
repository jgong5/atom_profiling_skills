# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A recording's phase summary (schema runsrc.POINT_SCHEMA): the 'profiling window' slice's args, computed from its
AIPerf dir, the servers' launch snapshots and their log slices (stdlib only; ATOM is not imported); ``point`` is the
phase's label. The window, the KV-transfer failures and the cancelled count are L1's (``l1_timeline.py``: the same
functions on the same inputs).

Fields and their sources:
  window_s           l1_timeline.phase_span of the profiling records (first start .. last end, failed ones too), on
                     the AIPerf host's clock (SkillRun.window shifts it by that host's offset); window_source says
                     when the profiling phase's range stands in (no profiling record); window_ns the same in ns
  phase_ns           server_metrics_export.json phase_time_ranges, else the dated phase lines of logs/aiperf.log
  conc               profile_export_aiperf.json (input_config.phases, else run_info.cli_command)
  completed, errors  the successful / failed profiling records; null without one (records_status: M-REC)
  cancelled          l1_timeline.cancelled: the phase-complete lines of the AIPerf log (a cancelled request leaves no
                     record); null without one (cancelled_source says why)
  tok_s              interactivity.agentic_throughput (the InferenceX method) of inputs/atom/interactivity.py, the
                     ATOM file the harness copies from the servers' tree; null without it (tok_s_source says M-IA)
  aiperf_total_tok_s AIPerf's total_token_throughput.avg, its own method: never compared with tok_s
  gpus, tok_s_gpu    tp x pp x (dp unless --enable-dp-attention) of each server's launch argv (launchfacts), once per
                     server
  tpot_p90_ms        interactivity.agentic_interactivity itl_latency_s x 1000; null without the file
  ttft_p50_s/_p90_s  the successful profiling records' TTFT, linear percentiles (interactivity.percentile_linear,
                     the same rule without the file); req_s = those records / the window
  events             over each server's log slice, in the window on the log's clock: kv_transfer, the requests
                     l1_timeline.failures counts (PD only), and the line counts of LOG_EVENTS (the Store taint stays
                     a Store count); LOG_EVENTS and l1_timeline.KV_FAILED lines outside it in events_outside_window
                     (a line before the slice's first stamp too); sub-request transfer lines (SUB_EVENTS) in
                     transfer_sub_failures, in the window; null when no server log was read (events_status: M-LOG)
                     or there is no window
  log_slices, status: the recorder's (run.json's phase record)
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
from pathlib import Path

import launchfacts
from hostview.aiperf import AiperfDir
from l1_timeline import KV_FAILED, cancelled, failures, phase_rows, phase_span
from hostview.runsrc import LOG_ATOM, POINT_SCHEMA, SkillRun

S = 1_000_000_000
LOG_EVENTS = (  # ATOM main's failure lines other than a request's KV transfer (l1_timeline.KV_FAILED)
    ("store_taint", re.compile(r"holds the taint marker")),
    ("traceback", re.compile(r"^Traceback \(most recent call last\)")),
)
SUB_EVENTS = (  # parts of one transfer; informational, whether each ends in a request-level line is not known
    ("block", re.compile(r"\[PRODUCER\] block transfer failed for req")),
    ("slot", re.compile(r"\[PRODUCER\] slot transfer failed for req")),
    ("staged_index", re.compile(r"\[PRODUCER\] staged index transfer failed for req")),
    ("labelled", re.compile(r"\[PRODUCER\] (?!block |slot |staged index |transfer )\S+ transfer failed for req")),
    ("chunked", re.compile(r"Chunked KV transfer failed for ")),
    ("receive_not_waiting", re.compile(r"KV receive failed for request \S+, which is not waiting for it")),
)
_ANY = re.compile(r"fail|FAIL|Traceback|taint")


def interactivity(run: Path):
    """The run's copy of ATOM main's interactivity module (inputs/atom/interactivity.py), loaded by path; None
    without it."""
    p = Path(run) / "inputs" / "atom" / "interactivity.py"
    if not p.is_file():
        return None
    spec = importlib.util.spec_from_file_location(f"atom_sysprof_interactivity_{abs(hash(str(p)))}", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def percentile_linear(values: list[float], pct: float) -> float:
    """Linear interpolation between the ranks around (n - 1) x pct / 100 (numpy's default, the InferenceX rule)."""
    v = sorted(values)
    r = (len(v) - 1) * pct / 100
    lo, hi = math.floor(r), math.ceil(r)
    return float(v[lo] + (v[hi] - v[lo]) * (r - lo))


def count_events(lines, w0: float, w1: float) -> tuple[dict, int, dict]:
    """(LOG_EVENTS counts inside [w0, w1], LOG_EVENTS and KV_FAILED lines outside it, sub-request counts inside) of
    (t, line) pairs."""
    inside = dict.fromkeys((k for k, _ in LOG_EVENTS), 0)
    sub = dict.fromkeys((k for k, _ in SUB_EVENTS), 0)
    outside = 0
    for t, line in lines:
        if not _ANY.search(line):
            continue
        hit = t is not None and w0 <= t <= w1
        for k, rx in LOG_EVENTS:
            if rx.search(line):
                if hit:
                    inside[k] += 1
                else:
                    outside += 1
        if not hit and KV_FAILED.search(line):
            outside += 1
        if hit:
            for k, rx in SUB_EVENTS:
                sub[k] += bool(rx.search(line))
    return inside, outside, sub


def summarize(src: SkillRun, point: str, harness: dict | None = None) -> dict:
    """The phase's summary, labelled ``point``; ``harness``: status, log_slices ({server: {path, start, end, t0}})."""
    h = harness or {}
    d = src.aiperf_dir(point)
    ad = AiperfDir(d) if d is not None else None
    out: dict = {"schema": POINT_SCHEMA, "point": point,
                 "aiperf_dir": str(d.relative_to(src.root)) if d is not None else None,
                 "clock": f"AIPerf host {src.load_host() or '(the driver)'}: raw epoch ns"}
    notes: list[str] = []
    rows = phase_rows(_records(ad.records_path), "profiling") if ad is not None and ad.has_records() else []
    recs = ad.records() if ad is not None and ad.has_records() else []
    prof = [r for r in recs if r.profiling]  # warm-up records alone measure nothing of the point
    out["records_status"] = "present" if prof else f"not measured: no AIPerf records for point {point}"
    ok = [r for r in prof if r.error is None and r.t1]
    ranges = ad.phase_ranges() if ad is not None else {}
    if ranges:
        out["phase_ns"] = {k: [a, b] for k, (a, b) in sorted(ranges.items())}
        out["phase_source"] = "server_metrics_export.json phase_time_ranges"
    elif ad is not None and ad.log_path is not None:
        ph = {k: [round(a * S), round(b * S)] for k, (a, b) in ad.phases().items() if a is not None and b is not None}
        out["phase_ns"], out["phase_source"] = ph, f"AIPerf log phase lines ({ad.zone()[1]})"
    else:
        out["phase_ns"], out["phase_source"] = {}, "not measured: no phase ranges and no AIPerf log"
    win = phase_span(rows)
    out["window_s"] = list(win) if win else None
    out["window_ns"] = [round(t * S) for t in win] if win else None
    if not win and "profiling" in out["phase_ns"]:
        out["window_source"] = "the profiling phase's range (no profiling record)"
    c, csrc = ad.concurrency() if ad is not None else (None, "")
    out["conc"], out["conc_source"] = c, csrc or "not measured: no concurrency"
    out["completed"] = len([r for r in prof if r.error is None]) if prof else None
    out["errors"] = len([r for r in prof if r.error is not None]) if prof else None
    out["cancelled"], out["cancelled_source"] = None, "not measured: no AIPerf log"
    if ad is not None and ad.log_path is not None:
        try:
            out["cancelled"], out["cancelled_source"] = cancelled(ad.log_path), "AIPerf log phase-complete line"
        except ValueError as e:
            out["cancelled_source"] = f"not measured: {e}"
    ia = interactivity(src.root)
    out["tok_s"] = out["tpot_p90_ms"] = None
    if ia is None:
        out["tok_s_source"] = src.coverage().get("interactivity")
    elif ad is not None and ad.has_records():
        try:
            out["tok_s"] = round(ia.agentic_throughput(ad.records_path)["total_tput_tps"], 3)
            out["tok_s_source"] = "interactivity.agentic_throughput (InferenceX method)"
            out["tpot_p90_ms"] = round(ia.agentic_interactivity(ad.records_path)["itl_latency_s"] * 1000, 4)
        except ValueError as e:
            out["tok_s_source"] = f"not measured: interactivity: {e}"
    else:
        out["tok_s_source"] = out["records_status"]
    out["aiperf_total_tok_s"] = ad.total_tok_s() if ad is not None else None
    pct = getattr(ia, "percentile_linear", None) or percentile_linear
    ttft = [r.ttft_ms / 1000 for r in ok if r.ttft_ms > 0]
    out["ttft_p50_s"] = round(pct(ttft, 50.0), 4) if ttft else None
    out["ttft_p90_s"] = round(pct(ttft, 90.0), 4) if ttft else None
    out["req_s"] = round(len(ok) / (win[1] - win[0]), 4) if win and win[1] > win[0] else None
    _gpus(src, out)
    out["tok_s_gpu"] = round(out["tok_s"] / out["gpus"], 3) if out["tok_s"] and out["gpus"] else None
    roles = [s.get("role") for s in src.servers() if s["kind"] == "server"]
    out["topo"] = "".join(f"{roles.count(r)}{k}" for r, k in (("prefill", "p"), ("decode", "d"), ("standalone", "s"))
                          if roles.count(r))
    _events(src, point, out, h, rows, win or [t / S for t in out["phase_ns"].get("profiling") or []])
    for k in ("log_slices", "status"):
        out[k] = h.get(k)
    out["status"] = out["status"] or ("ok" if prof else "no records")
    out["notes"] = notes
    return out


def _gpus(src: SkillRun, out: dict) -> None:
    """gpus from each server's launch argv."""
    total, missing = 0, []
    if not any(s["kind"] == "server" for s in src.servers()):
        out["gpus"], out["gpus_source"] = None, "not measured: run.json names no server"
        return
    for s in src.servers():
        if s["kind"] != "server":
            continue
        argv = (src.launch(s["name"]) or {}).get("argv")
        if not argv:
            missing.append(s["name"])
            continue
        try:
            total += launchfacts.server_gpus(argv)
        except ValueError:
            missing.append(s["name"])
    if missing:
        out["gpus"], out["gpus_source"] = None, f"not measured: no launch argv for {', '.join(missing)}"
        return
    out["gpus"], out["gpus_source"] = total or None, "launch argv: tp x pp x dp (dp unless --enable-dp-attention)"


def _records(path: Path) -> list[dict]:
    """profile_export.jsonl as the record dicts l1_timeline reads; a torn line (a recording cut mid-write) is
    skipped, as AiperfDir skips it."""
    out = []
    with open(path, errors="replace") as f:
        for line in f:
            try:
                d = json.loads(line) if line.strip() else None
            except ValueError:
                continue
            if isinstance(d, dict):
                out.append(d)
    return out


def _timed(log):
    """(reference-clock s or None, line) of a log slice (runsrc.LogSlice.timed), read from its file."""
    with log.path.open(errors="replace") as f:
        yield from log.timed(f)


def _events(src: SkillRun, point: str, out: dict, h: dict, rows: list[dict], win) -> None:
    """events / events_outside_window / transfer_sub_failures over the servers' log slices, in ``win`` (epoch s on
    the AIPerf host's clock: the records' window, else the profiling phase's range); a slice is dated from its start
    in ``h``, else as SkillRun.log dates it. ``rows``: the profiling records."""
    if not win:
        out["events"] = out["events_outside_window"] = out["transfer_sub_failures"] = None
        out["events_status"] = "not measured: no window (no profiling record and no profiling phase range)"
        return
    sh = src.shift(src.load_host())
    w0, w1 = win[0] - sh, win[1] - sh
    slices = h.get("log_slices") or {}
    inside: dict[str, int] = {}
    sub: dict[str, int] = {}
    outside, missing, read = 0, [], []
    servers = [s for s in src.servers() if s["kind"] == "server"]
    for s in servers:
        t0 = (slices.get(s["name"]) or {}).get("t0")
        log = src.log(s["name"], point, ref=float(t0) if t0 else None)
        if log is None or log.fmt != LOG_ATOM:
            missing.append(f"not measured: no log for {s['name']} ({src.log_reason(s['name'], point)})")
            continue
        try:
            a, b, c = count_events(_timed(log), w0, w1)
        except OSError:
            missing.append(f"not measured: no log for {s['name']} (not readable)")
            continue
        read.append(log)
        outside += b
        for k, n in a.items():
            inside[k] = inside.get(k, 0) + n
        for k, n in c.items():
            sub[k] = sub.get(k, 0) + n
    pd = any(s.get("role") in ("prefill", "decode") for s in servers)
    kv = failures(rows, pd, [_timed(log) for log in read], window=(w0, w1))["kv_transfer"]
    out["events"] = ({"kv_transfer": kv} if kv is not None else {}) | inside if read else None
    out["events_outside_window"] = outside if read else None
    out["transfer_sub_failures"] = sub if read else None
    out["events_status"] = "; ".join(missing) or "present"

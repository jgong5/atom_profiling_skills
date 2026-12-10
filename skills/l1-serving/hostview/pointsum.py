# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A point's summary: ``points/<P>/sysprof-point.json`` (schema runsrc.POINT_SCHEMA), from the point's AIPerf dir,
the servers' launch snapshots and their point logs (stdlib only; ATOM is not imported).

    python -m hostview pointsum RUN --point P [--write] [--json]

Fields and their sources:
  window_ns          first request_start_ns .. last request_end_ns of the successful profiling records, on the
                     AIPerf host's clock (SkillRun.window shifts it by that host's offset); window_source says
                     when the profiling phase's range stands in (no successful record)
  phase_ns           server_metrics_export.json phase_time_ranges, else the dated phase lines of logs/aiperf.log
  conc               profile_export_aiperf.json (input_config.phases, else run_info.cli_command), else the harness's
  completed, errors  the successful / failed profiling records; null without one (records_status: M-REC)
  cancelled          only the phase-complete line of the AIPerf log (a cancelled request leaves no record)
  tok_s              interactivity.agentic_throughput (the InferenceX method) of inputs/atom/interactivity.py, the
                     ATOM file the harness copies from the servers' tree; null without it (tok_s_source says M-IA)
  aiperf_total_tok_s AIPerf's total_token_throughput.avg, its own method: never compared with tok_s
  gpus, tok_s_gpu    tp x pp x (dp unless --enable-dp-attention) of each server's launch argv, once per server
  tpot_p90_ms        interactivity.agentic_interactivity itl_latency_s x 1000; null without the file
  ttft_p50_s/_p90_s  the successful profiling records' TTFT, linear percentiles (interactivity.percentile_linear,
                     the same rule without the file); req_s = those records / the window
  events             request-level ATOM log lines (REQUEST_EVENTS) of each server's point log stamped inside the
                     window (else the profiling phase's range) on the log clock; the others count in
                     events_outside_window (a line before the slice's first stamp too); sub-request transfer lines
                     (SUB_EVENTS) in transfer_sub_failures, in the window; null when no server log was read
                     (events_status: M-LOG) or there is no window
  log_slices, aiperf_argv, aiperf_rc, status, stop_rule: the harness's
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path

from hostview.aiperf import AiperfDir
from hostview.runsrc import LOG_ATOM, POINT_SCHEMA, SkillRun

S = 1_000_000_000
REQUEST_EVENTS = (  # ATOM main's request-level failure lines (the hand-off and the Store)
    ("kv_receive_failed", re.compile(r"KV receive failed for request \S+; aborting it")),
    ("producer_transfer_failed", re.compile(r"\[PRODUCER\] transfer (?:failed|FAILED) for req")),
    ("consumer_failed", re.compile(r"\[CONSUMER\] req \S+ failed;")),
    ("producer_reported_failure", re.compile(r"\[CONSUMER\] Producer reported transfer failure for req")),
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


def option(argv: list[str], names: tuple[str, ...], default: str | None = None) -> str | None:
    """A flag's last value, '--flag value' or '--flag=value', '_' read as '-' (ATOM main's benchmark metadata
    rule)."""
    out = default
    for i, a in enumerate(argv):
        flag, eq, val = a.partition("=")
        if flag.replace("_", "-") in names:
            if eq:
                out = val
            elif i + 1 < len(argv):
                out = argv[i + 1]
    return out


def server_gpus(argv: list[str]) -> int:
    """tp x pp x (dp unless --enable-dp-attention) of one server's argv."""
    tp = int(option(argv, ("-tp", "--tensor-parallel-size"), "1"))
    pp = int(option(argv, ("-pp", "--pipeline-parallel-size"), "1"))
    dp = int(option(argv, ("-dp", "--data-parallel-size"), "1"))
    return tp * pp * (1 if any(a.replace("_", "-") == "--enable-dp-attention" for a in argv) else dp)


def count_events(lines, w0: float, w1: float) -> tuple[dict, int, dict]:
    """(request-level counts inside [w0, w1], those outside it, sub-request counts inside) of (t, line) pairs."""
    inside = dict.fromkeys((k for k, _ in REQUEST_EVENTS), 0)
    sub = dict.fromkeys((k for k, _ in SUB_EVENTS), 0)
    outside = 0
    for t, line in lines:
        if not _ANY.search(line):
            continue
        hit = t is not None and w0 <= t <= w1
        for k, rx in REQUEST_EVENTS:
            if rx.search(line):
                if hit:
                    inside[k] += 1
                else:
                    outside += 1
        if hit:
            for k, rx in SUB_EVENTS:
                sub[k] += bool(rx.search(line))
    return inside, outside, sub


def summarize(src: SkillRun, point: str, harness: dict | None = None) -> dict:
    """sysprof-point.json's content for ``point``; ``harness``: conc, aiperf_argv, aiperf_rc, status, stop_rule,
    log_slices ({server: {path, start, end, t0}})."""
    h = harness or {}
    d = src.aiperf_dir(point)
    ad = AiperfDir(d) if d is not None else None
    out: dict = {"schema": POINT_SCHEMA, "point": point,
                 "aiperf_dir": str(d.relative_to(src.root)) if d is not None else None,
                 "clock": f"AIPerf host {src.load_host() or '(the driver)'}: raw epoch ns"}
    notes: list[str] = []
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
    win = ad.window() if ad is not None else None
    out["window_ns"] = list(win) if win else None
    if not win and "profiling" in out["phase_ns"]:
        out["window_source"] = "the profiling phase's range (no successful profiling record)"
    c, csrc = ad.concurrency() if ad is not None else (None, "")
    if c is None and h.get("conc") is not None:
        c, csrc = int(h["conc"]), "the harness's concurrency"
    out["conc"], out["conc_source"] = c, csrc or "not measured: no concurrency"
    out["completed"] = len([r for r in prof if r.error is None]) if prof else None
    out["errors"] = len([r for r in prof if r.error is not None]) if prof else None
    done = ad.phase_counts("profiling") if ad is not None else None
    out["cancelled"] = done.get("cancelled") if done else None
    out["cancelled_source"] = ("AIPerf log phase-complete line" if done else
                               "not measured: no 'Phase profiling (profiling) complete' line in the AIPerf log")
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
    out["req_s"] = round(len(ok) / ((win[1] - win[0]) / S), 4) if win and win[1] > win[0] else None
    _gpus(src, out, notes)
    out["tok_s_gpu"] = round(out["tok_s"] / out["gpus"], 3) if out["tok_s"] and out["gpus"] else None
    roles = [s.get("role") for s in src.servers() if s["kind"] == "server"]
    out["topo"] = "".join(f"{roles.count(r)}{k}" for r, k in (("prefill", "p"), ("decode", "d"), ("standalone", "s"))
                          if roles.count(r))
    _events(src, point, out, h, win or out["phase_ns"].get("profiling"), ranges)
    for k in ("log_slices", "aiperf_argv", "aiperf_rc", "status", "stop_rule"):
        out[k] = h.get(k)
    out["status"] = out["status"] or ("ok" if prof else "no records")
    out["notes"] = notes
    return out


def _gpus(src: SkillRun, out: dict, notes: list[str]) -> None:
    """gpus from each server's launch argv; a KFD GPU set of another size is a note."""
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
            total += server_gpus(argv)
        except ValueError:
            missing.append(s["name"])
    if missing:
        out["gpus"], out["gpus_source"] = None, f"not measured: no launch argv for {', '.join(missing)}"
        return
    out["gpus"], out["gpus_source"] = total or None, "launch argv: tp x pp x dp (dp unless --enable-dp-attention)"
    kfd = sum(len(n.gpus) for n in src.nodes() if n.gpu_source == "kfd")
    if kfd and total and kfd != total:
        notes.append(f"gpus: argv gives {total}, the KFD GPU sets {kfd}")


def _events(src: SkillRun, point: str, out: dict, h: dict, win, ranges: dict) -> None:
    """events / events_outside_window / transfer_sub_failures over the servers' point logs, in ``win`` (the
    records' window, else the profiling phase's range)."""
    if not win:
        out["events"] = out["events_outside_window"] = out["transfer_sub_failures"] = None
        out["events_status"] = "not measured: no window (no successful profiling record and no profiling phase range)"
        return
    sh = src.shift(src.load_host())
    w0, w1 = win[0] / S - sh, win[1] / S - sh
    first = min((a for a, _ in ranges.values()), default=None)
    slices = h.get("log_slices") or {}
    inside: dict[str, int] = {}
    sub: dict[str, int] = {}
    outside, missing, read = 0, [], 0
    for s in src.servers():
        if s["kind"] != "server":
            continue
        t0 = (slices.get(s["name"]) or {}).get("t0")
        ref = float(t0) if t0 else first / S - sh if first else None
        log = src.log(s["name"], point, ref=ref)
        if log is None or log.fmt != LOG_ATOM:
            missing.append(f"not measured: no log for {s['name']} ({src.log_reason(s['name'], point)})")
            continue
        try:
            with log.path.open(errors="replace") as f:
                a, b, c = count_events(log.timed(f), w0, w1)
        except OSError:
            missing.append(f"not measured: no log for {s['name']} (not readable)")
            continue
        read += 1
        outside += b
        for k, n in a.items():
            inside[k] = inside.get(k, 0) + n
        for k, n in c.items():
            sub[k] = sub.get(k, 0) + n
    out["events"] = inside if read else None
    out["events_outside_window"] = outside if read else None
    out["transfer_sub_failures"] = sub if read else None
    out["events_status"] = "; ".join(missing) or "present"


def write(src: SkillRun, point: str, harness: dict | None = None) -> Path:
    """summarize() into points/<P>/sysprof-point.json (replaced whole)."""
    p = src.root / "points" / point / "sysprof-point.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summarize(src, point, harness), indent=1) + "\n")
    os.replace(tmp, p)
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hostview pointsum",
                                 description="a point's summary (sysprof-point.json) of a sysprof run dir")
    ap.add_argument("run")
    ap.add_argument("--point", required=True)
    ap.add_argument("--write", action="store_true", help="write points/<P>/sysprof-point.json")
    ap.add_argument("--json", action="store_true", help="print the whole summary as JSON")
    a = ap.parse_args(argv)
    src = SkillRun(a.run)
    harness = None
    p = src.root / "points" / a.point / "sysprof-point.json"
    if p.exists():  # keep the harness's fields of an earlier record
        old = json.loads(p.read_text())
        harness = {k: old.get(k) for k in ("log_slices", "aiperf_argv", "aiperf_rc", "status", "stop_rule", "conc")}
    d = summarize(src, a.point, harness)
    if a.write:
        write(src, a.point, harness)
    if a.json:
        print(json.dumps(d, indent=1))
        return 0
    for k in ("window_ns", "conc", "completed", "errors", "cancelled", "tok_s", "aiperf_total_tok_s", "gpus",
              "tok_s_gpu", "tpot_p90_ms", "ttft_p50_s", "ttft_p90_s", "req_s", "topo", "events", "events_status"):
        src_note = d.get(f"{k}_source") if d.get(k) is None else None
        print(f"{k}: {d.get(k)}" + (f" ({src_note})" if src_note else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())

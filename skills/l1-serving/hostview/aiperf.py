# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""An AIPerf artifact dir (``--output-artifact-dir``) as sysprof reads it (stdlib only).

- Records: ``profile_export.jsonl`` streams once into ``Record`` tuples, which feed the request lanes, the client
  health and the session turns. A record without a start is dropped; one without an end is kept for the client
  health, while lanes and sessions need both.
- Window: first start .. last end of the successful profiling records (the InferenceX throughput rule).
- Log: ``logs/aiperf.log`` (dated lines), else a console capture beside it (``aiperf.log``); both are in the AIPerf
  host's local time (``aiperf_log``). The zone is a phase-start line's stamp minus that phase's start on
  the epoch clock (``server_metrics_export.json``, else its first credit), in whole quarter hours. A console line's
  date: the first line's day is the one nearest a reference time, and it steps where the clock goes back 12 h.
- Phases: ``server_metrics_export.json`` ``summary.phase_time_ranges`` (epoch ns), else the log's phase lines.
- A phase's completed / cancelled / errors: only its phase-complete log line (separators stripped). A cancelled
  request leaves no record, so no record count stands in for it.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import sys
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared"))
import aiperf_log as LOG  # noqa: E402

S = 1_000_000_000
ZONE_STEP_S = 900  # UTC offsets are whole quarter hours
_RANGES_MAX = 1 << 24  # bytes of server_metrics_export.json read to find its summary (its series follow it)


class Record(NamedTuple):
    """One request; its first fields are sessions.REC_FIELDS."""

    t0: int  # request_start_ns
    t1: int | None  # request_end_ns
    profiling: bool
    instance: str  # x_correlation_id: the session instance
    parent: str  # parent_correlation_id
    conversation: str
    turn: int
    depth: int  # agent_depth
    isl: int
    osl: int
    cached: int | None  # usage_prompt_cache_read_tokens; None when the record has none (not measured, never 0)
    ttft_ms: float
    latency_ms: float
    cancelled: bool  # was_cancelled
    x_request_id: str
    phase: str  # benchmark_phase as written
    credit_ns: int | None  # credit_issued_ns
    error: tuple[str, str] | None  # (type, message) of a failed request
    error_isl: int  # a failed request's error_isl, else its ISL; 0 for a success


def _num(x, cast=int):
    try:
        return cast(x) if x not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _metric(mt: dict, k: str, cast=int):
    x = mt.get(k)
    return _num(x.get("value"), cast) if isinstance(x, dict) else None


def read_records(path: str | Path) -> tuple[list[Record], dict]:
    """Stream a profile_export.jsonl into Records, in file order. Memory follows the record count, not the file:
    one line is decoded at a time and ids are shared strings. Stats: lines, bad_lines (torn), no_start, records."""
    ids: dict[str, str] = {}
    out: list[Record] = []
    stats = {"lines": 0, "bad_lines": 0, "no_start": 0}

    def intern(s) -> str:
        return ids.setdefault(str(s), str(s)) if s else ""

    with open(path, "rb") as f:
        for line in f:
            if not line.strip():
                continue
            stats["lines"] += 1
            try:
                d = json.loads(line)
                md, mt = d.get("metadata") or {}, d.get("metrics") or {}
            except (ValueError, AttributeError):
                stats["bad_lines"] += 1  # a torn last line
                continue
            t0 = _num(md.get("request_start_ns"))
            if not t0:
                stats["no_start"] += 1
                continue
            err = d.get("error") or None
            if err is not None:
                err = (str(err.get("type", "")), str(err.get("message", ""))) if isinstance(err, dict) else ("", str(err))
            isl = _metric(mt, "input_sequence_length") or 0
            out.append(Record(
                t0, _num(md.get("request_end_ns")), md.get("benchmark_phase") == "profiling",
                intern(md.get("x_correlation_id")), intern(md.get("parent_correlation_id")),
                intern(md.get("conversation_id")), _num(md.get("turn_index")) or 0, _num(md.get("agent_depth")) or 0,
                isl, _metric(mt, "output_sequence_length") or 0, _metric(mt, "usage_prompt_cache_read_tokens"),
                _metric(mt, "time_to_first_token", float) or 0.0, _metric(mt, "request_latency", float) or 0.0,
                bool(md.get("was_cancelled")), intern(md.get("x_request_id")), intern(md.get("benchmark_phase")),
                _num(md.get("credit_issued_ns")), err, (_metric(mt, "error_isl") or isl) if err else 0))
    stats["records"] = len(out)
    return out, stats


def _phase_ranges(path: Path) -> dict[str, tuple[int, int]]:
    """server_metrics_export.json summary.phase_time_ranges, read from the file's head (its series follow and can
    run to 100 MB): {phase: (start_ns, end_ns)}; {} without it."""
    key, buf, obj = '"phase_time_ranges"', "", None
    try:
        f = path.open(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    with f:
        while obj is None and len(buf) < _RANGES_MAX:
            chunk = f.read(1 << 20)
            buf += chunk
            i = buf.find(key)
            j = buf.find("{", i + len(key)) if i >= 0 else -1
            if j >= 0:
                try:
                    obj = json.JSONDecoder().raw_decode(buf, j)[0]
                except ValueError:
                    obj = None  # cut by the chunk: read on
            if not chunk:
                break
    return {k: (v["start_ns"], v["end_ns"]) for k, v in (obj or {}).items()
            if isinstance(v, dict) and isinstance(v.get("start_ns"), int) and isinstance(v.get("end_ns"), int)}


def _midnight(date: str) -> float:
    return dt.datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=dt.UTC).timestamp()


class AiperfDir:
    """One AIPerf artifact dir. ``records`` / ``log``: other paths for the records file and the log."""

    def __init__(self, path: str | Path, records: str | Path | None = None, log: str | Path | None = None):
        self.path = Path(path)
        self.records_path = Path(records) if records else self.path / "profile_export.jsonl"
        logs = [Path(log)] if log else [self.path / "logs" / "aiperf.log", self.path / "aiperf.log"]
        self.log_path = next((p for p in logs if p.is_file()), None)
        self.record_stats: dict = {}
        self._records: list[Record] | None = None
        self._parsed: list[tuple] | None = None
        self._ranges: dict | None = None

    # -- records ---------------------------------------------------------------------------------
    def has_records(self) -> bool:
        return self.records_path.is_file()

    def records(self) -> list[Record]:
        """Every record with a start, in file order (read once); [] without the file."""
        if self._records is None:
            self._records, self.record_stats = read_records(self.records_path) if self.has_records() else ([], {})
        return self._records

    def window(self) -> tuple[int, int] | None:
        """(first start, last end) ns of the successful profiling records; None without one."""
        ok = [r for r in self.records() if r.profiling and r.t1 and r.error is None]
        return (min(r.t0 for r in ok), max(r.t1 for r in ok)) if ok else None

    # -- summary files ------------------------------------------------------------------------------
    def summary(self) -> dict | None:
        """profile_export_aiperf.json; None when absent or unreadable."""
        try:
            d = json.loads((self.path / "profile_export_aiperf.json").read_text())
        except (OSError, ValueError):
            return None
        return d if isinstance(d, dict) else None

    def concurrency(self) -> tuple[int | None, str]:
        """(C of the profiling phase, its source): input_config.phases, else run_info.cli_command."""
        s = self.summary() or {}
        for ph in (s.get("input_config") or {}).get("phases") or []:
            if isinstance(ph, dict) and "profiling" in (ph.get("kind"), ph.get("name")) and ph.get("concurrency"):
                return int(ph["concurrency"]), "profile_export_aiperf.json input_config.phases[profiling].concurrency"
        if m := re.search(r"--concurrency[ =]'?(\d+)", (s.get("run_info") or {}).get("cli_command") or ""):
            return int(m.group(1)), "profile_export_aiperf.json run_info.cli_command"
        return None, "not measured: no concurrency in profile_export_aiperf.json"

    def total_tok_s(self) -> float | None:
        """AIPerf's own total_token_throughput.avg (its method, not InferenceX's); None without it."""
        x = (self.summary() or {}).get("total_token_throughput")
        return float(x["avg"]) if isinstance(x, dict) and x.get("avg") is not None else None

    def phase_ranges(self) -> dict[str, tuple[int, int]]:
        if self._ranges is None:
            self._ranges = _phase_ranges(self.path / "server_metrics_export.json")
        return self._ranges

    # -- log -------------------------------------------------------------------------------------------
    def parsed(self) -> list[tuple[str | None, float, str, str]]:
        """The log's lines in a known format (aiperf_log.parse), read once; [] without a log."""
        if self._parsed is None:
            self._parsed = []
            if self.log_path is not None:
                with self.log_path.open(errors="replace") as f:
                    self._parsed = [p for line in f if (p := LOG.parse(line))]
        return self._parsed

    def anchor(self) -> tuple[float, str, str] | None:
        """(epoch s, phase, source) of a phase start on the epoch clock: profiling, else warm-up; from
        phase_time_ranges, else the phase's first credit_issued_ns. None without either."""
        ranges = self.phase_ranges()
        for ph in ("profiling", "warmup"):
            if ph in ranges:
                return ranges[ph][0] / S, ph, "server_metrics_export.json phase_time_ranges"
        for ph in ("profiling", "warmup"):
            if c := [r.credit_ns for r in self.records() if r.phase == ph and r.credit_ns]:
                return min(c) / S, ph, "the first credit_issued_ns"
        return None

    def zone(self) -> tuple[int, str]:
        """(the log clock's offset east of UTC in s, how it was found); 0 (UTC assumed) without an anchor."""
        a = self.anchor()
        if a is None:
            return 0, "UTC assumed (no phase start on the epoch clock)"
        t, ph, src = a
        lines = [(p, e[2]) for p in self.parsed() if (e := LOG.phase_event(p[3])) and ph in (e[0], e[1])]
        p = next((p for p, ev in lines if ev == "started"), None) or next((p for p, ev in lines if ev == "credit start"), None)
        if p is None:
            return 0, f"UTC assumed (no {ph} start line in the log)"
        off = _midnight(p[0]) + p[1] - t if p[0] else (p[1] - t % 86400 + 43200) % 86400 - 43200
        off = int(round(off / ZONE_STEP_S)) * ZONE_STEP_S
        return off, f"UTC{off / 3600:+g} h ({ph} start line vs {src})"

    def lines(self, ref: float | None = None) -> list[tuple[float, str, str]]:
        """(epoch s, level, message) of the log's parsed lines. A console line's date: the first line's day is the one
        that puts it nearest ``ref`` (default: the anchor); a console log with neither gives []."""
        off = self.zone()[0]
        if ref is None and (a := self.anchor()):
            ref = a[0]
        out, day, prev = [], None, 0.0
        for date, sod, level, msg in self.parsed():
            if date is not None:
                loc = _midnight(date) + sod
            elif ref is None:
                continue
            else:
                if day is None:
                    r = ref + off
                    d0 = r - r % 86400
                    day = min((d0 - 86400, d0, d0 + 86400), key=lambda d: abs(d + sod - r))
                elif sod < prev - 43200:
                    day += 86400
                prev, loc = sod, day + sod
            out.append((loc - off, level, msg))
        return out

    def client_start(self) -> float | None:
        """The log's first line ('Starting AIPerf System'): the client's start."""
        ls = self.lines()
        return ls[0][0] if ls else None

    def phases(self, lines: list | None = None) -> dict[str, list]:
        """{phase: [start s, end s or None]}: phase_time_ranges where it has the phase, else the log's started and
        complete lines (a 'Credit phase start' line when there is no started line)."""
        out: dict[str, list] = {}
        credit: dict[str, float] = {}
        for t, _lv, msg in self.lines() if lines is None else lines:
            if not (e := LOG.phase_event(msg)):
                continue
            if e[2] == "credit start":
                credit.setdefault(e[0], t)
                continue
            span = out.setdefault(e[0], [None, None])
            if e[2] == "started":
                span[0] = t
            elif e[2] == "complete":
                span[1] = t
        for name, t in credit.items():
            if out.setdefault(name, [None, None])[0] is None:
                out[name][0] = t
        for name, (a, b) in self.phase_ranges().items():
            out[name] = [a / S, b / S]
        return out

    def phase_counts(self, phase: str = "profiling") -> dict | None:
        """completed / cancelled / errors of the phase's last complete line; None without one (cancelled is then
        not measured: nothing else counts it)."""
        if self.log_path is None:
            return None
        done = LOG.phase_done(self.log_path.read_text(errors="replace"), phase)
        return done[-1] if done else None

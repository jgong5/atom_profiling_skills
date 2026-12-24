# SPDX-License-Identifier: MIT
"""Read captured logs and metrics to diagnose warmup and Store transfer stalls.

This module performs no remote operations and does not stop a workload.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import zlib
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
GLOG = re.compile(r"^[IWEF](\d{4})(\d{2})(\d{2}) (\d\d:\d\d:\d\d(?:\.\d+)?)\s+(\d+)\s")
CLASSIC_GLOG = re.compile(r"^[IWEF](\d{2})(\d{2}) (\d\d:\d\d:\d\d(?:\.\d+)?)\s+(\d+)\s")
LONG_CLOCK = re.compile(
    r"\b(\d{4}-\d\d-\d\d)[T ](\d\d:\d\d:\d\d(?:\.\d+)?)(Z|[+-]\d\d:\d\d)?"
)
SHORT_CLOCK = re.compile(r"\[[^\]\n]*?\b(\d\d:\d\d:\d\d(?:\.\d+)?)\]")
ATOM_START = re.compile(r"\[atom\b")
ATOM_HEADER = re.compile(
    r"^\[atom (?:(\d{4}-\d\d-\d\d)[T ])?"
    r"\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)?\]"
)
TIMEOUT = re.compile(
    r"Failed to complete transfers after (\d+) milliseconds for batch (\d+)"
)
BUSY = re.compile(r"Batch (\d+) is still busy; cleanup has been deferred")
KEY = re.compile(r"\bkey(?:=|:\s*|\s+)'?([^'\s:]+)")
PROGRESS = re.compile(
    r"Phase (\w+) progress \| returned=(\d+)/(\d+) \| sent=(\d+) \| in_flight=(\d+) \| errors=(\d+) \| elapsed=([0-9.]+)s"
)
PHASE = re.compile(r"Phase (\w+) \([^)]+\) (started|completed|finished)\b")
ENGINE = re.compile(
    r"Engine (\d+): Avg prompt throughput: ([0-9.]+) tokens/s, Avg generation throughput: ([0-9.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs"
)
METRIC = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^\n]*\})?\s+([^\s]+)(?:\s+[^\s]+)?$"
)
NATIVE = "[BATCH-PUT-TRACE]"


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def records(path, read_errors=None):
    """Keep LF/CR provenance and optionally retain a readable damaged-gzip prefix."""
    opener = gzip.open if str(path).endswith(".gz") else open
    number, last_line = 0, 0
    try:
        with opener(path, "rb") as handle:
            for line, raw in enumerate(handle, 1):
                last_line = line
                for part, text in enumerate(raw.rstrip(b"\r\n").split(b"\r"), 1):
                    number += 1
                    yield (
                        {"line": line, "cr_part": part, "record": number},
                        ANSI.sub("", text.decode("utf-8", "replace")),
                    )
    except (EOFError, gzip.BadGzipFile, zlib.error) as error:
        if read_errors is None:
            raise
        read_errors.append(
            {
                "type": type(error).__name__,
                "error": str(error),
                "last_read_line": last_line,
                "last_read_record": number,
            }
        )


def log_fragments(path, read_errors=None):
    """Split ATOM records while retaining their physical LF and CR provenance.

    Prefixes before the first ATOM marker remain independent fragments. The
    generic records reader is shared with metrics and native trace readers and
    deliberately keeps its existing one-record-per-CR-part behavior.
    """
    for ref, text in records(path, read_errors):
        starts = sorted({0, *(match.start() for match in ATOM_START.finditer(text))})
        for part, (start, end) in enumerate(zip(starts, starts[1:] + [len(text)]), 1):
            yield {**ref, "atom_part": part}, text[start:end]


class LogClock:
    def __init__(self, day=None, utc_offset_hours=0):
        self.day = date.fromisoformat(day) if day else None
        self.offset = timedelta(hours=utc_offset_hours)
        self.previous_seconds = None

    def parse(self, text):
        atoms = list(ATOM_START.finditer(text))
        if len(atoms) > 1:
            return None, None, "ambiguous"
        if atoms:
            # An ATOM timestamp belongs to its own header. Payload dates and
            # times cannot replace a missing or malformed header clock.
            header = ATOM_HEADER.match(text)
            if header is None:
                return None, None, "invalid"
            text = header[0]
        glog = GLOG.search(text)
        classic = CLASSIC_GLOG.search(text) if not glog else None
        full = LONG_CLOCK.search(text) if not glog and not classic else None
        short = (
            SHORT_CLOCK.search(text) if not glog and not classic and not full else None
        )
        tid = int(glog[5]) if glog else int(classic[4]) if classic else None
        try:
            offset = self.offset
            if glog:
                day = date(int(glog[1]), int(glog[2]), int(glog[3]))
                clock = glog[4]
            elif classic and self.day:
                day = date(self.day.year, int(classic[1]), int(classic[2]))
                if abs((day - self.day).days) > 180:
                    return None, tid, "year_ambiguous"
                clock = classic[3]
            elif full:
                day, clock = date.fromisoformat(full[1]), full[2]
                if full[3]:
                    if full[3] == "Z":
                        offset = timedelta()
                    else:
                        hours, minutes = map(int, full[3][1:].split(":"))
                        if hours > 23 or minutes > 59:
                            return None, tid, "invalid"
                        offset = timedelta(hours=hours, minutes=minutes)
                        if full[3][0] == "-":
                            offset = -offset
            elif short and self.day:
                day, clock = self.day, short[1]
            else:
                return None, tid, "missing"
            hour, minute, seconds = clock.split(":")
            second = Decimal(seconds)
            if not (0 <= int(hour) < 24 and 0 <= int(minute) < 60 and 0 <= second < 60):
                return None, tid, "invalid"
            daytime = Decimal(int(hour) * 3600 + int(minute) * 60) + second
            inferred_rollover = (
                short
                and self.previous_seconds is not None
                and self.previous_seconds - daytime > 43200
            )
            if inferred_rollover:
                day += timedelta(days=1)
            self.day, self.previous_seconds = day, daytime
            midnight = datetime.combine(day, datetime.min.time(), UTC) - offset
            epoch = midnight - datetime(1970, 1, 1, tzinfo=UTC)
            quality = (
                "rollover_inferred"
                if inferred_rollover
                else "date_inferred"
                if short
                else "year_inferred"
                if classic
                else "date_bearing"
            )
            return (
                (epoch.days * 86400 + epoch.seconds) * 10**9 + int(daytime * 10**9),
                tid,
                quality,
            )
        except (ValueError, ArithmeticError):
            return None, tid, "invalid"


def key_family(key):
    if key is None:
        return "unknown"
    if "/state-" in key:
        return "state"
    if re.search(r"/w\d+of\d+/[0-9a-f]+$", key):
        return "paged"
    return "unknown"


def native_fields(row):
    names = (
        "pid",
        "native_tid",
        "batch_id",
        "key_count",
        "requested_bytes",
        "slice_count",
        "result_count",
        "ok_count",
        "error_count",
        "already_exists_count",
        "mono_start_ns",
        "mono_end_ns",
    )
    result = {name: row.get(name) for name in names}
    for name, value in result.items():
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError("invalid native integer " + name)
    result.update(
        {
            name: row.get(name)
            for name in ("api", "results_known", "exception", "group_by_target")
        }
    )
    for name in ("results_known", "exception", "group_by_target"):
        if result[name] is not None and type(result[name]) is not bool:
            raise ValueError("invalid native boolean " + name)
    phases = row.get("phases", {})
    if not isinstance(phases, dict):
        raise TypeError("native phases is not an object")
    phase = phases.get("wait")
    if phase is not None and not isinstance(phase, dict):
        raise ValueError("native wait is not an object")
    wait = phase.get("duration_ns") if phase is not None else None
    if wait is not None and (type(wait) is not int or wait < 0):
        raise ValueError("invalid native wait duration")
    result["wait_ns"] = wait
    result["results_consistent"] = (
        (row.get("result_count") == row.get("ok_count", 0) + row.get("error_count", 0))
        if all(
            type(row.get(k)) is int for k in ("result_count", "ok_count", "error_count")
        )
        else None
    )
    result["result_count_matches_keys"] = (
        result["result_count"] == result["key_count"]
        if result["result_count"] is not None and result["key_count"] is not None
        else None
    )
    if result["error_count"] or result["exception"]:
        result["outcome"] = "failure_reported"
    elif (
        result["results_known"] is True
        and result["results_consistent"] is True
        and result["result_count_matches_keys"] is True
    ):
        result["outcome"] = "success_reported"
    else:
        result["outcome"] = "unknown"
    return result


def scan_log(path, day=None, utc_offset_hours=0, limit=1000):
    if type(limit) is not int or limit < 1:
        raise ValueError("positive integer event limit required")
    clock = LogClock(day, utc_offset_hours)
    counts, quality = Counter(), Counter()
    events, first, last = [], {}, {}
    native_totals, family_failures = Counter(), Counter()
    latest_engines, native_seen = {}, {}
    progress, phase_events = [], []
    phase_instance = 0

    def emit(kind, base, fields=None):
        event = {**base, "kind": kind, **(fields or {})}
        counts[kind] += 1
        if kind not in first:
            first[kind] = event
        last[kind] = event
        if counts[kind] <= limit:
            events.append(event)
        return event

    read_errors = []
    for ref, text in log_fragments(path, read_errors):
        # Avoid running timestamp regexes over unrelated compilation and HTTP logs.
        interesting = any(
            token in text
            for token in (
                "transfer",
                "Transfer",
                "TRANSFER_FAIL",
                "BatchGet failed",
                "Operation for key",
                "LEASE_EXPIRED",
                "lease_expired",
                "cleanup",
                NATIVE,
                "Phase ",
                "Engine ",
                "state tier",
                "state offload",
                "[OFFLOAD",
                "[SAVE-PROF]",
                "[STAGE",
                "stage=",
                "aiperf rc=",
                "AIPerf System is PROFILING",
            )
        )
        if not interesting:
            continue
        stamp, tid, clock_kind = clock.parse(text)
        quality["clock_" + clock_kind] += 1
        base = {
            **ref,
            "path": str(path),
            "timestamp_ns": stamp,
            "clock": clock_kind,
            "native_tid": tid,
            "text": text,
        }
        match = KEY.search(text)
        key = match[1].rstrip(",") if match else None
        family = key_family(key)
        if match := TIMEOUT.search(text):
            emit(
                "te_timeout",
                base,
                {"te_batch_id": match[2], "timeout_ms": int(match[1])},
            )
        if match := BUSY.search(text):
            emit(
                "busy_cleanup",
                base,
                {"te_batch_id": match[1], "underlying_buffer_quiescence": "unproven"},
            )
        if "lease_expired_before_data_transfer_completed" in text:
            emit("lease_expiry", base, {"key": key, "data_family": family})
        if key and (
            "BatchGet failed" in text
            or "Operation for key" in text
            and "failed:" in text
            or "Transfer failed for key" in text
        ):
            operation = (
                "get"
                if "BatchGet failed" in text
                else "write_result"
                if "Operation for key" in text
                else "transfer_result"
            )
            code = (
                "LEASE_EXPIRED"
                if "LEASE_EXPIRED" in text
                else "TRANSFER_FAIL"
                if "TRANSFER_FAIL" in text or "error: -800" in text
                else "unknown"
            )
            emit(
                "key_failure",
                base,
                {
                    "key": key,
                    "data_family": family,
                    "operation": operation,
                    "error_code": code,
                },
            )
            family_failures[family + "/" + operation + "/" + code] += 1
        if "retired for good" in text or "retired a staging slot" in text:
            emit(
                "buffer_retired",
                base,
                {
                    "data_family": "state"
                    if "state tier" in text
                    else "stage"
                    if "staging slot" in text
                    else "unknown"
                },
            )
        if (
            "state image load failed" in text
            or "state offload: a state load took" in text
        ):
            emit("state_load_report", base)
        if "[STAGE" in text or "stage=" in text:
            emit(
                "stage_report",
                base,
                {"recorded_fields": dict(re.findall(r"\b([\w]+)=([^\s]+)", text))},
            )
        if "[OFFLOAD-STORE-STATS]" in text:
            marker = "[OFFLOAD-STORE-STATS]"
            pairs = re.findall(r"\b([\w]+)=([^\s]+)", text.split(marker, 1)[1])
            fields = dict(pairs)
            if text.count(marker) != 1 or len(fields) != len(pairs):
                quality["ambiguous_store_counter_record"] += 1
                emit("parse_error", base, {"error": "multiple Store stats markers or duplicate fields"})
            else:
                emit(
                    "store_counter_snapshot",
                    base,
                    {
                        "recorded_fields": fields,
                        "interpretation": "raw cumulative snapshot, no rate or event-count conversion",
                    },
                )
        if NATIVE in text:
            try:
                row = json.loads(text.split(NATIVE, 1)[1].strip())
                if not isinstance(row, dict):
                    raise TypeError("native trace is not an object")
                fields = native_fields(row)
                identity = tuple(
                    fields.get(k) for k in ("pid", "native_tid", "batch_id")
                )
                canonical = json.dumps(row, sort_keys=True)
                if all(value is not None for value in identity):
                    if identity in native_seen:
                        quality[
                            "identical_native_duplicate"
                            if native_seen[identity] == canonical
                            else "conflicting_native_identity"
                        ] += 1
                        if native_seen[identity] == canonical:
                            continue
                    native_seen[identity] = canonical
                native_totals["observed_trace_records"] += 1
                native_totals[fields["outcome"]] += 1
                for name in (
                    "key_count",
                    "ok_count",
                    "error_count",
                    "already_exists_count",
                ):
                    if fields[name] is not None:
                        native_totals[name] += fields[name]
                    else:
                        quality["missing_native_" + name] += 1
                native_totals["calls_with_key_errors"] += bool(fields["error_count"])
                if (
                    fields["results_consistent"] is False
                    or fields["result_count_matches_keys"] is False
                    and fields["results_known"] is True
                ):
                    quality["inconsistent_native_results"] += 1
                emit(
                    "native_failure"
                    if fields["outcome"] == "failure_reported"
                    else "native_call",
                    base,
                    fields,
                )
            except (ValueError, TypeError, AttributeError) as error:
                quality["invalid_native_trace"] += 1
                emit("parse_error", base, {"error": str(error)})
        if match := ENGINE.search(text):
            latest_engines[match[1]] = {
                **base,
                "engine": match[1],
                "prompt_throughput_reported": match[2],
                "generation_throughput_reported": match[3],
                "running": int(match[4]),
                "waiting": int(match[5]),
                "instantaneous_progress_verified": False,
            }
        if "PhaseRunner" in text and (match := PROGRESS.search(text)):
            fields = dict(
                zip(
                    (
                        "phase",
                        "returned",
                        "target",
                        "sent",
                        "in_flight",
                        "errors",
                        "elapsed_s",
                    ),
                    match.groups(),
                )
            )
            fields["phase_instance"] = phase_instance
            fields.update(
                {
                    key: int(fields[key])
                    for key in ("returned", "target", "sent", "in_flight", "errors")
                }
            )
            try:
                fields["elapsed_s"] = Decimal(fields["elapsed_s"])
            except ArithmeticError:
                quality["invalid_progress"] += 1
                continue
            if not fields["elapsed_s"].is_finite():
                quality["invalid_progress"] += 1
            else:
                progress.append(emit("client_progress", base, fields))
        if "PhaseRunner" in text and (match := PHASE.search(text)):
            phase_instance += 1
            phase_events.append(
                emit("client_phase", base, {"phase": match[1], "transition": match[2]})
            )
        if "AIPerf System is PROFILING" in text:
            quality["system_profiling_status_ignored_for_phase"] += 1
        if match := re.search(r"aiperf rc=(-?\d+)", text):
            emit("client_exit", base, {"return_code": int(match[1])})
    return {
        "path": str(path),
        "sha256": digest(path),
        "read_complete": not read_errors,
        "read_errors": read_errors,
        "count_scope": "readable prefix only" if read_errors else "supplied file",
        "events": events,
        "event_counts": dict(counts),
        "first_observed": first,
        "last_observed": last,
        "omitted_event_rows": {
            kind: count - limit for kind, count in counts.items() if count > limit
        },
        "quality": dict(quality),
        "native_totals": dict(native_totals),
        "key_failure_log_counts_by_family": dict(family_failures),
        "latest_engine_reports": latest_engines,
        "client_progress": progress,
        "client_phase_events": phase_events,
    }


def progress_streaks(rows):
    streaks, current = [], None
    for row in rows:
        signature = tuple(
            row[k]
            for k in ("phase", "returned", "target", "sent", "in_flight", "errors")
        ) + (row.get("phase_instance", 0),)
        if (
            current is None
            or signature != current["signature"]
            or row["elapsed_s"] < current["last"]["elapsed_s"]
        ):
            current = {"signature": signature, "first": row, "last": row, "samples": 1}
            streaks.append(current)
        else:
            current["last"], current["samples"] = row, current["samples"] + 1
    return [
        {
            "phase": s["first"]["phase"],
            "returned": s["first"]["returned"],
            "target": s["first"]["target"],
            "sent": s["first"]["sent"],
            "in_flight": s["first"]["in_flight"],
            "errors": s["first"]["errors"],
            "observed_plateau_s": s["last"]["elapsed_s"] - s["first"]["elapsed_s"],
            "samples": s["samples"],
            "first": s["first"],
            "last": s["last"],
        }
        for s in streaks
        if s["samples"] > 1 and s["first"]["in_flight"] > 0
    ]


def scan_metrics(path):
    rows, seen, quality = [], {}, Counter()
    read_errors = []
    for ref, text in records(path, read_errors):
        if not text or text.startswith("#"):
            continue
        match = METRIC.fullmatch(text)
        if not match:
            quality["malformed_rows"] += 1
            continue
        try:
            value = Decimal(match[3])
            if not value.is_finite():
                raise ValueError("nonfinite metric")
        except (ValueError, ArithmeticError):
            quality["invalid_values"] += 1
            continue
        name, labels = match[1], match[2] or ""
        identity = name, labels
        if identity in seen:
            quality[
                "identical_duplicates"
                if seen[identity] == value
                else "conflicting_duplicates"
            ] += 1
        seen[identity] = value
        if (
            name.startswith("atom:")
            and any(
                word in name
                for word in (
                    "refresh",
                    "snapshot_available",
                    "requests_running",
                    "requests_waiting",
                    "requests_parked",
                    "requests_finished",
                    "requests_deferred",
                    "dp_",
                    "scheduler_requests",
                    "kv_cache_blocks",
                    "pd_admission",
                    "generation_tokens",
                    "prompt_tokens",
                )
            )
            and "_bucket" not in name
        ):
            rows.append({**ref, "name": name, "labels_raw": labels, "value": value})
    return {
        "path": str(path),
        "sha256": digest(path),
        "read_complete": not read_errors,
        "read_errors": read_errors,
        "count_scope": "readable prefix only" if read_errors else "supplied file",
        "rows": rows,
        "quality": dict(quality),
        "rank_snapshot_freshness": "unknown",
        "exporter_refresh_proves_rank_liveness": False,
        "queue_rate": None,
    }


def profile_phase_counts(path):
    counts, bad = Counter(), []
    read_errors = []
    for ref, raw in records(path, read_errors):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
            meta = row.get("metadata")
            if not isinstance(meta, dict):
                raise TypeError("metadata missing")
            counts[str(meta.get("benchmark_phase", "unknown"))] += 1
        except (ValueError, TypeError, AttributeError) as error:
            bad.append({**ref, "error": str(error)})
    return {
        "path": str(path),
        "sha256": digest(path),
        "read_complete": not read_errors,
        "read_errors": read_errors,
        "count_scope": "readable prefix only" if read_errors else "supplied file",
        "phase_counts": dict(counts),
        "malformed": bad,
    }


def analyze(
    p_logs,
    client_logs=(),
    metrics=(),
    profile=None,
    day=None,
    utc_offset_hours=0,
    stagnation_seconds=90,
    limit=1000,
    input_scope="unknown",
):
    if (
        not Decimal(str(stagnation_seconds)).is_finite()
        or stagnation_seconds < 0
        or type(limit) is not int
        or limit < 1
    ):
        raise ValueError(
            "finite nonnegative stagnation threshold and positive integer event limit required"
        )
    if input_scope not in ("complete_run", "capture", "tail", "unknown"):
        raise ValueError("invalid input scope")
    server = [scan_log(path, day, utc_offset_hours, limit) for path in p_logs]
    clients = [scan_log(path, day, utc_offset_hours, limit) for path in client_logs]
    phase_export = profile_phase_counts(profile) if profile else None
    explicit = any(
        row["phase"] == "profiling"
        for stream in clients
        for row in stream["client_progress"] + stream["client_phase_events"]
    )
    exported = bool(phase_export and phase_export["phase_counts"].get("profiling", 0))
    plateaus = [
        row for stream in clients for row in progress_streaks(stream["client_progress"])
    ]
    snapshots = [scan_metrics(path) for path in metrics]
    sources = server + clients + snapshots + ([phase_export] if phase_export else [])
    alarms = [
        {
            "kind": "incomplete_input",
            "source": source["path"],
            "recommendation": "preserve the readable prefix and inspect the damaged archive before making completeness claims",
        }
        for source in sources
        if not source["read_complete"]
    ]
    for stream in server:
        if stream["event_counts"].get("te_timeout", 0):
            alarms.append(
                {
                    "kind": "te_timeout_observed",
                    "source": stream["path"],
                    "recommendation": "capture diagnostics and review an orderly stop of this run",
                    "proof_of_quiescence": False,
                }
            )
        if stream["event_counts"].get("busy_cleanup", 0):
            alarms.append(
                {
                    "kind": "buffer_quiescence_unproven",
                    "source": stream["path"],
                    "recommendation": "preserve failure state and avoid reusing unsettled buffers",
                }
            )
    for row in plateaus:
        if row["observed_plateau_s"] >= stagnation_seconds:
            alarms.append(
                {
                    "kind": "client_progress_plateau",
                    "phase": row["phase"],
                    "observed_seconds": row["observed_plateau_s"],
                    "in_flight": row["in_flight"],
                    "recommendation": "correlate request and transfer state across P, D and router",
                    "deadlock_proven": False,
                }
            )
    ordering = []
    for stream in server:
        first = stream["first_observed"]
        lease, timeout = first.get("lease_expiry"), first.get("te_timeout")
        ordering.append(
            {
                "path": stream["path"],
                "first_lease_expiry": lease,
                "first_te_timeout": timeout,
                "timeout_minus_lease_ns": timeout["timestamp_ns"]
                - lease["timestamp_ns"]
                if timeout
                and lease
                and timeout["timestamp_ns"] is not None
                and lease["timestamp_ns"] is not None
                else None,
                "causality_established": False,
            }
        )
    return {
        "schema_version": 1,
        "input_scope": input_scope,
        "all_inputs_read_complete": all(source["read_complete"] for source in sources),
        "clock_assumption": {
            "log_date_for_short_records": day,
            "utc_offset_hours": utc_offset_hours,
            "cross_host_clock_alignment_performed": False,
        },
        "server_logs": server,
        "client_logs": clients,
        "metric_snapshots": snapshots,
        "profile_export": phase_export,
        "formal_profiling_observed": explicit or exported,
        "formal_phase_basis": "explicit phase records or metadata.benchmark_phase only",
        "absence_interpretation": "not observed within supplied captures, capture completeness must be checked",
        "client_plateaus": plateaus,
        "first_failure_order": ordering,
        "alarms": alarms,
        "automatic_actions_performed": [],
        "threshold_policy": {
            "stagnation_seconds": stagnation_seconds,
            "scope": "configurable diagnostic choice, not a correctness or benchmark requirement",
        },
        "limitations": [
            "ATOM records sharing a CR part are parsed as independent fragments with line, cr_part, record and atom_part provenance.",
            "Unstamped and malformed-clock fragments retain unknown timestamps and never borrow another fragment's clock or fields.",
            "First events refer to supplied file order and scope, not necessarily the lifetime of the run.",
            "Damaged gzip input retains only its readable prefix. Event counts then give lower bounds on the full file, and no whole-run completeness is asserted.",
            "Log event counts are not failed request counts. Several lines may describe one failed transfer.",
            "TE batch IDs and native BatchPut IDs are different identifier domains and are not joined.",
            "Key data family is inferred only from explicit key structure. Native key count does not identify state or paged data. Pipeline stage needs topology or an explicit field.",
            "Native traces may be threshold-filtered and do not enumerate all calls. Conflicting native identities make their aggregates ambiguous.",
            "Time-only records need a supplied or earlier explicit date. Backward jumps over 12 hours infer midnight rollover and may also indicate reordered logs.",
            "Cached exporter refresh does not establish per-rank liveness. Raw queue counts are not rates.",
            "A plateau is a symptom. GPU traces and dependencies are needed to establish a deadlock.",
        ],
    }


def render(result):
    lines = [
        "# Warmup and transfer stall analysis",
        "",
        f"Formal profiling observed is {result['formal_profiling_observed']}. This uses explicit phase records and exported request metadata.",
        "",
        f"Declared input scope is `{result['input_scope']}`. All inputs were read completely is {result['all_inputs_read_complete']}.",
        "",
        "## Observed server events",
        "",
        "| Input | TE timeout lines | Lease expiry lines | Busy cleanup lines | Native calls with key errors |",
        "| --- | --- | --- | --- | --- |",
    ]
    for stream in result["server_logs"]:
        c = stream["event_counts"]
        lines.append(
            f"| `{stream['path']}` | {c.get('te_timeout', 0)} | {c.get('lease_expiry', 0)} | {c.get('busy_cleanup', 0)} | {stream['native_totals'].get('calls_with_key_errors', 0)} |"
        )
    lines += ["", "## Diagnostic recommendations", ""]
    for alarm in result["alarms"]:
        lines.append(f"- {alarm['kind']} — {alarm['recommendation']}.")
    lines += [
        "",
        "No workload was stopped or changed by this analysis.",
        "",
        "## Limits",
        "",
    ] + ["- " + item for item in result["limitations"]]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p-log", action="append", type=Path, required=True)
    parser.add_argument("--aiperf-log", action="append", type=Path, default=[])
    parser.add_argument("--metrics", action="append", type=Path, default=[])
    parser.add_argument("--profile-export", type=Path)
    parser.add_argument("--log-date")
    parser.add_argument("--utc-offset-hours", type=int, default=0)
    parser.add_argument("--stagnation-seconds", type=int, default=90)
    parser.add_argument("--event-limit", type=int, default=1000)
    parser.add_argument(
        "--input-scope",
        choices=("complete_run", "capture", "tail", "unknown"),
        default="unknown",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(
        args.p_log,
        args.aiperf_log,
        args.metrics,
        args.profile_export,
        args.log_date,
        args.utc_offset_hours,
        args.stagnation_seconds,
        args.event_limit,
        args.input_scope,
    )
    result["analysis_source_sha256"] = digest(__file__)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "warmup_stall.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n"
    )
    (args.output / "warmup_stall.md").write_text(render(result))
    print(
        json.dumps(
            {
                "output": str(args.output),
                "alarms": len(result["alarms"]),
                "formal_profiling_observed": result["formal_profiling_observed"],
            }
        )
    )


if __name__ == "__main__":
    main()

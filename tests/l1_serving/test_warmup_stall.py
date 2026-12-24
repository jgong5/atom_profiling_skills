"""CPU-only tests for captured-log warmup and Store failure diagnostics."""

import gzip
import json
from decimal import Decimal

import pytest
from hostview.warmup_stall import (
    LogClock,
    analyze,
    key_family,
    main,
    native_fields,
    profile_phase_counts,
    progress_streaks,
    records,
    scan_log,
    scan_metrics,
)


def write(tmp_path, text, name="server.log"):
    path = tmp_path / name
    path.write_text(text)
    return path


def native(**extra):
    row = {
        "pid": 42,
        "native_tid": 7,
        "batch_id": 3,
        "key_count": 26,
        "requested_bytes": 129392640,
        "slice_count": 26,
        "result_count": 26,
        "ok_count": 26,
        "error_count": 0,
        "already_exists_count": 0,
        "mono_start_ns": 10,
        "mono_end_ns": 100,
        "results_known": True,
        "exception": False,
        "group_by_target": False,
        "phases": {"wait": {"duration_ns": 80}},
    }
    row.update(extra)
    return row


def trace(row, stamp="09:57:34.453385"):
    return f"I20261223 {stamp} 7 batch_put_trace.h:156] [BATCH-PUT-TRACE] {json.dumps(row)}\n"


def progress(elapsed, returned=355, in_flight=186, phase="warmup", **extra):
    return dict(
        phase=phase,
        returned=returned,
        target=541,
        sent=541,
        in_flight=in_flight,
        errors=0,
        elapsed_s=Decimal(str(elapsed)),
        **extra,
    )


def progress_line(elapsed, phase="warmup", returned=355, in_flight=186):
    return f"2026-12-23 10:00:00 - PhaseRunner - INFO - Phase {phase} progress | returned={returned}/541 | sent=541 | in_flight={in_flight} | errors=0 | elapsed={elapsed}s\n"


def test_record_provenance_ansi_cr_and_gzip(tmp_path):
    raw = b"\x1b[31mfirst\x1b[0m\rsecond\r\nthird\n"
    path = tmp_path / "x.log.gz"
    path.write_bytes(gzip.compress(raw))
    result = list(records(path))
    assert result == [
        ({"line": 1, "cr_part": 1, "record": 1}, "first"),
        ({"line": 1, "cr_part": 2, "record": 2}, "second"),
        ({"line": 2, "cr_part": 1, "record": 3}, "third"),
    ]


def test_clock_nanoseconds_offset_and_explicit_zone():
    a = LogClock(utc_offset_hours=8)
    stamp, tid, quality = a.parse("E20261223 17:57:25.339005123 16790 x")
    expected, _, _ = LogClock().parse("2026-12-23T09:57:25.339005123Z x")
    assert stamp == expected
    assert (tid, quality) == (16790, "date_bearing")
    assert (
        LogClock(utc_offset_hours=-6).parse("2026-12-23T17:57:25.339005123+08:00")[0]
        == stamp
    )


@pytest.mark.parametrize(
    "line",
    [
        "E20261323 09:57:25 2 x",
        "2026-02-31 09:57:25 x",
        "2026-12-23 25:00:00 x",
        "2026-12-23T09:00:00+25:00",
    ],
)
def test_invalid_clock_is_reported_without_throwing(line):
    assert LogClock().parse(line)[2] == "invalid"


def test_short_clock_requires_date_and_rollover_is_explicit():
    assert LogClock().parse("[atom 09:00:00] x")[0] is None
    clock = LogClock("2026-12-23")
    first = clock.parse("[atom 23:59:59] x")[0]
    second, _, kind = clock.parse("[atom 00:00:01] x")
    assert second - first == 2_000_000_000
    assert kind == "rollover_inferred"
    earlier = clock.parse("[atom 00:00:00] x")[0]
    assert earlier == second - 1_000_000_000


@pytest.mark.parametrize("compressed", [False, True])
def test_mixed_atom_failures_keep_time_operation_key_and_half_open_selection(tmp_path, compressed):
    text = (
        "[atom 00:00:01] Operation for key 'request/state-1' failed: TRANSFER_FAIL "
        "[atom 00:00:04] BatchGet failed for key 'request/w1of1/abcd': LEASE_EXPIRED\n"
    )
    path = tmp_path / ("mixed.log.gz" if compressed else "mixed.log")
    path.write_bytes(gzip.compress(text.encode()) if compressed else text.encode())
    stream = scan_log(path, day="2026-01-01")
    events = stream["events"]
    midnight = LogClock().parse("2026-01-01T00:00:00Z")[0]
    assert [(e["timestamp_ns"]-midnight, e["operation"], e["key"], e["data_family"], e["error_code"])
            for e in events] == [
        (1_000_000_000, "write_result", "request/state-1", "state", "TRANSFER_FAIL"),
        (4_000_000_000, "get", "request/w1of1/abcd", "paged", "LEASE_EXPIRED"),
    ]
    assert [(e["line"], e["cr_part"], e["record"], e["atom_part"]) for e in events] == [
        (1, 1, 1, 1), (1, 1, 1, 2)]
    selected = [e for e in events if midnight <= e["timestamp_ns"] < midnight + 2_000_000_000]
    assert [e["operation"] for e in selected] == ["write_result"]
    assert stream["key_failure_log_counts_by_family"] == {
        "state/write_result/TRANSFER_FAIL": 1, "paged/get/LEASE_EXPIRED": 1}


@pytest.mark.parametrize("compressed", [False, True])
def test_atom_fragments_preserve_lf_cr_and_stats_identity(tmp_path, compressed):
    text = (
        "progress\r[atom 00:00:01] [OFFLOAD-STORE-STATS] dp_rank=0 pid=10 puts=1 "
        "[atom 00:00:02] [OFFLOAD-STORE-STATS] dp_rank=1 pid=11 puts=100\r"
        "[atom 00:00:03] [OFFLOAD-STORE-STATS] dp_rank=0 pid=10 puts=3\n"
        "[atom 00:00:04] [OFFLOAD-STORE-STATS] dp_rank=1 pid=11 puts=104\n"
    )
    path = tmp_path / ("stats.log.gz" if compressed else "stats.log")
    path.write_bytes(gzip.compress(text.encode()) if compressed else text.encode())
    events = scan_log(path, day="2026-01-01")["events"]
    assert [(e["line"], e["cr_part"], e["record"], e["atom_part"]) for e in events] == [
        (1, 2, 2, 1), (1, 2, 2, 2), (1, 3, 3, 1), (2, 1, 4, 1)]
    assert [e["recorded_fields"] for e in events] == [
        {"dp_rank":"0", "pid":"10", "puts":"1"},
        {"dp_rank":"1", "pid":"11", "puts":"100"},
        {"dp_rank":"0", "pid":"10", "puts":"3"},
        {"dp_rank":"1", "pid":"11", "puts":"104"},
    ]


@pytest.mark.parametrize("prefix,clock_kind", [
    ("", "missing"), ("[atom invalid] ", "invalid"),
    ("[atom 25:00:00] ", "invalid"), ("[atom 00:60:00] ", "invalid"),
    ("[atom 00:00:60] ", "invalid"),
])
def test_bad_clock_or_unstamped_prefix_does_not_borrow_later_fields_or_clock(tmp_path, prefix, clock_kind):
    text = (prefix + "Operation for key 'request/state-prefix' failed: TRANSFER_FAIL "
            "[atom 00:00:04] BatchGet failed for key 'request/w1of1/abcd': LEASE_EXPIRED\n")
    stream = scan_log(write(tmp_path,text), day="2026-01-01")
    first, second = stream["events"]
    assert first["timestamp_ns"] is None and first["clock"] == clock_kind
    assert first["operation"] == "write_result" and first["key"] == "request/state-prefix"
    assert second["timestamp_ns"] == LogClock("2026-01-01").parse("[atom 00:00:04]")[0]
    assert second["operation"] == "get" and second["key"] == "request/w1of1/abcd"
    assert stream["quality"]["clock_" + clock_kind] == 1


def test_stats_prefix_cannot_supply_missing_identity(tmp_path):
    text = ("[OFFLOAD-STORE-STATS] dp_rank=9 pid=99 puts=999 "
            "[atom 00:00:02] prefix_pid=77 dp_rank=7 [OFFLOAD-STORE-STATS] puts=2\n")
    first, second = scan_log(write(tmp_path,text),day="2026-01-01")["events"]
    assert first["recorded_fields"] == {"dp_rank":"9", "pid":"99", "puts":"999"}
    assert first["timestamp_ns"] is None
    assert second["recorded_fields"] == {"puts":"2"}


@pytest.mark.parametrize("header,kind", [("[atom invalid]", "invalid"), ("[atom 00:00:02]", "date_inferred")])
def test_atom_payload_date_cannot_replace_own_header(header,kind):
    stamp, tid, quality = LogClock("2026-01-01").parse(header + " diagnostic_date=2026-02-01T09:00:00Z")
    assert quality == kind and tid is None
    expected = None if kind == "invalid" else LogClock().parse("2026-01-01T00:00:02Z")[0]
    assert stamp == expected


def test_direct_clock_rejects_multiple_atom_headers():
    assert LogClock("2026-01-01").parse("[atom 00:00:01] x [atom 00:00:04] y") == (None,None,"ambiguous")


@pytest.mark.parametrize("body", [
    "[OFFLOAD-STORE-STATS] pid=1 puts=1 [OFFLOAD-STORE-STATS] pid=2 puts=20",
    "[OFFLOAD-STORE-STATS] pid=1 pid=2 puts=20",
])
def test_unsplit_ambiguous_store_stats_are_explicitly_excluded(tmp_path,body):
    stream = scan_log(write(tmp_path,"[atom 00:00:01] " + body), day="2026-01-01")
    assert stream["event_counts"] == {"parse_error":1}
    assert stream["quality"]["ambiguous_store_counter_record"] == 1


def test_native_prefix_and_atom_stats_keep_independent_thread_identity(tmp_path):
    text = trace(native()).rstrip("\n") + " [atom 09:57:35] [OFFLOAD-STORE-STATS] pid=90 puts=2\n"
    first, second = scan_log(write(tmp_path,text))["events"]
    assert first["kind"] == "native_call" and first["native_tid"] == 7 and first["pid"] == 42
    assert second["kind"] == "store_counter_snapshot" and second["native_tid"] is None
    assert second["recorded_fields"] == {"pid":"90", "puts":"2"}
    assert second["timestamp_ns"] - first["timestamp_ns"] == 546615000


def test_date_bearing_atom_header_retains_its_zone_and_nanoseconds():
    stamp, tid, quality = LogClock().parse("[atom 2026-01-01T08:00:01.123456789+08:00] key_date=2027-01-01T00:00:00Z")
    assert stamp == LogClock().parse("2026-01-01T00:00:01.123456789Z")[0]
    assert quality == "date_bearing" and tid is None


@pytest.mark.parametrize(
    ("key", "family"),
    [
        (None, "unknown"),
        ("atom/w0of1/state-ab/cd", "state"),
        ("atom/w0of1/stage-ab/cd", "unknown"),
        ("atom/w0of1/staging-ab/cd", "unknown"),
        ("atom/w0of1/abcdef012345", "paged"),
        ("26 keys", "unknown"),
        ("arbitrary_key", "unknown"),
    ],
)
def test_key_family_only_uses_explicit_key(key, family):
    assert key_family(key) == family


def test_first_lease_precedes_timeout_and_failure_families(tmp_path):
    text = """W20261223 09:51:04.474228 16790 x] lease_expired_before_data_transfer_completed key=atom/w0of1/state-ab/1234
E20261223 09:51:04.474267 16790 x] BatchGet failed for key 'atom/w0of1/state-ab/1234': LEASE_EXPIRED
E20261223 09:57:25.339005 16790 x] Failed to complete transfers after 60000 milliseconds for batch 118133545303760
E20261223 09:57:25.339039 16790 x] Transfer failed for key: atom/w0of1/state-ab/5678 with error: -800
W20261223 09:57:25.339138 16790 x] Batch 118133545303760 is still busy; cleanup has been deferred
E20261223 09:57:25.339143 16790 x] BatchGet failed for key 'atom/w0of1/state-ab/5678': TRANSFER_FAIL
[atom 09:57:25] Mooncake Store state tier: load lane 4 retired for good: TRANSFER_FAIL
[atom 09:57:25] state offload: a state load took 60002ms from submission to its report
E20261223 09:57:34.453294 15387 x] Operation for key atom/w0of1/stage-ab/abc failed: TRANSFER_FAIL
E20261223 09:57:35.000000 15386 x] Operation for key atom/w0of1/abcdef0123 failed: TRANSFER_FAIL
"""
    result = analyze([write(tmp_path, text)], day="2026-12-23", input_scope="capture")
    stream = result["server_logs"][0]
    first = stream["first_observed"]
    assert first["lease_expiry"]["line"] == 1
    assert first["te_timeout"]["line"] == 3
    assert first["busy_cleanup"]["underlying_buffer_quiescence"] == "unproven"
    assert result["first_failure_order"][0]["timeout_minus_lease_ns"] == 380_864_777_000
    assert result["first_failure_order"][0]["causality_established"] is False
    assert stream["key_failure_log_counts_by_family"] == {
        "state/get/LEASE_EXPIRED": 1,
        "state/transfer_result/TRANSFER_FAIL": 1,
        "state/get/TRANSFER_FAIL": 1,
        "unknown/write_result/TRANSFER_FAIL": 1,
        "paged/write_result/TRANSFER_FAIL": 1,
    }
    assert stream["event_counts"]["buffer_retired"] == 1
    assert stream["event_counts"]["state_load_report"] == 1
    assert result["automatic_actions_performed"] == []


def test_cumulative_stats_do_not_become_expiry_events(tmp_path):
    result = scan_log(
        write(
            tmp_path,
            "[atom 09:59:00] [OFFLOAD-STORE-STATS] lease_expired=5 load_failed=7\n",
        ),
        "2026-12-23",
    )
    assert result["event_counts"] == {"store_counter_snapshot": 1}
    assert (
        result["first_observed"]["store_counter_snapshot"]["recorded_fields"][
            "lease_expired"
        ]
        == "5"
    )


def test_native_results_and_missing_fields(tmp_path):
    rows = [
        native(),
        native(batch_id=4, ok_count=20, error_count=6),
        native(batch_id=5, results_known=False, result_count=0, ok_count=0),
        {"pid": 42, "native_tid": 7, "batch_id": 6},
    ]
    stream = scan_log(write(tmp_path, "".join(map(trace, rows))))
    totals = stream["native_totals"]
    assert totals["observed_trace_records"] == 4
    assert totals["success_reported"] == 1
    assert totals["failure_reported"] == 1
    assert totals["unknown"] == 2
    assert totals["error_count"] == 6
    assert totals["calls_with_key_errors"] == 1
    assert stream["first_observed"]["native_failure"]["key_count"] == 26
    assert "data_family" not in stream["first_observed"]["native_failure"]
    assert stream["quality"]["missing_native_key_count"] == 1


@pytest.mark.parametrize(
    "patch",
    [
        {"key_count": True},
        {"error_count": -1},
        {"requested_bytes": 1.1},
        {"phases": []},
        {"phases": {"wait": []}},
        {"phases": {"wait": {"duration_ns": -1}}},
        {"results_known": "true"},
    ],
)
def test_invalid_native_trace_is_retained_as_parse_error(tmp_path, patch):
    stream = scan_log(write(tmp_path, trace(native(**patch))))
    assert stream["quality"]["invalid_native_trace"] == 1
    assert stream["event_counts"]["parse_error"] == 1
    assert not stream["native_totals"]


def test_native_absent_wait_and_inconsistent_counts(tmp_path):
    assert native_fields(native(phases={"wait": None}))["wait_ns"] is None
    assert native_fields(native(phases={}))["wait_ns"] is None
    stream = scan_log(write(tmp_path, trace(native(result_count=25))))
    assert stream["quality"]["inconsistent_native_results"] == 1
    assert stream["native_totals"]["unknown"] == 1


def test_native_exception_is_failure(tmp_path):
    stream = scan_log(
        write(tmp_path, trace(native(results_known=False, exception=True)))
    )
    assert stream["event_counts"]["native_failure"] == 1


def test_native_duplicate_and_conflicting_identity(tmp_path):
    same = trace(native())
    stream = scan_log(
        write(tmp_path, same + same + trace(native(error_count=6, ok_count=20)))
    )
    assert stream["quality"]["identical_native_duplicate"] == 1
    assert stream["quality"]["conflicting_native_identity"] == 1
    assert stream["native_totals"]["observed_trace_records"] == 2


def test_limited_rows_preserve_totals_and_first_last(tmp_path):
    rows = "".join(trace(native(batch_id=i)) for i in range(7))
    stream = scan_log(write(tmp_path, rows), limit=2)
    assert len(stream["events"]) == 2
    assert stream["event_counts"]["native_call"] == 7
    assert stream["omitted_event_rows"]["native_call"] == 5
    assert stream["first_observed"]["native_call"]["batch_id"] == 0
    assert stream["last_observed"]["native_call"]["batch_id"] == 6
    assert stream["native_totals"]["key_count"] == 182


def test_system_profiling_and_initial_plan_do_not_establish_formal_phase(tmp_path):
    path = write(
        tmp_path,
        """2026-12-23 09:46:08.270 - PhaseOrchestrator - INFO - Initialized 2 phase(s): ['Warmup', 'Profiling']
2026-12-23 09:46:08.689 - PhaseRunner - NOTICE - Phase warmup (warmup) started | target: 541 requests
2026-12-23 09:46:09.689 - system_controller - INFO - All services started profiling successfully
2026-12-23 09:46:09.689 - system_controller - INFO - AIPerf System is PROFILING
"""
        + progress_line(600)
        + progress_line(690),
    )
    result = analyze([], [path], input_scope="capture")
    assert result["formal_profiling_observed"] is False
    assert (
        result["client_logs"][0]["quality"]["system_profiling_status_ignored_for_phase"]
        == 1
    )
    assert "not observed" in result["absence_interpretation"]
    assert result["client_plateaus"][0]["observed_plateau_s"] == 90
    assert result["alarms"][0]["deadlock_proven"] is False


@pytest.mark.parametrize(
    "line",
    [
        "2026-12-23 10:00:00 - PhaseRunner - NOTICE - Phase profiling (profiling) started\n",
        progress_line(30, phase="profiling"),
    ],
)
def test_explicit_profiling_phase_is_observed(tmp_path, line):
    assert analyze([], [write(tmp_path, line)])["formal_profiling_observed"] is True


def test_other_logger_cannot_assert_phase(tmp_path):
    assert (
        analyze([], [write(tmp_path, "example Phase profiling (profiling) started\n")])[
            "formal_profiling_observed"
        ]
        is False
    )


def test_export_phase_is_used_and_malformed_rows_reported(tmp_path):
    export = write(
        tmp_path,
        '\n{"metadata":{"benchmark_phase":"profiling"}}\n{}\n[]\n{"metadata":{}}\n',
        "profile.jsonl",
    )
    result = profile_phase_counts(export)
    assert result["phase_counts"] == {"profiling": 1, "unknown": 1}
    assert len(result["malformed"]) == 2
    assert analyze([], profile=export)["formal_profiling_observed"] is True


def test_plateau_resets_counts_phases_and_elapsed():
    rows = [
        progress(30),
        progress(60),
        progress(0),
        progress(30),
        progress(60, returned=356),
        progress(90, returned=356),
        progress(90, phase="profiling"),
        progress(120, phase="profiling"),
        progress(150, in_flight=0),
        progress(180, in_flight=0),
    ]
    result = progress_streaks(rows)
    assert [row["observed_plateau_s"] for row in result] == [30, 30, 30, 30]
    assert all(row["in_flight"] > 0 for row in result)


def test_phase_transition_breaks_same_phase_plateau(tmp_path):
    text = (
        progress_line(30)
        + "2026-12-23 10:00:00 - PhaseRunner - NOTICE - Phase warmup (warmup) started\n"
        + progress_line(150)
    )
    assert analyze([], [write(tmp_path, text)])["client_plateaus"] == []


def test_engine_reports_and_metric_refresh_are_not_rank_liveness(tmp_path):
    log = write(
        tmp_path,
        "[atom 09:59:00] Engine 0: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 0.0 tokens/s, Running: 0 reqs, Waiting: 0 reqs\n",
    )
    assert (
        scan_log(log, "2026-12-23")["latest_engine_reports"]["0"][
            "instantaneous_progress_verified"
        ]
        is False
    )
    metrics = write(
        tmp_path,
        """# HELP atom:requests_running Number of requests
atom:metrics_last_refresh_timestamp_seconds 1798019950.645
atom:metrics_snapshot_available 1
atom:dp_queued_prefill_tokens{rank="0"} 1234
atom:requests_deferred_free 2
atom:dp_queued_prefill_tokens{rank="0"} 1234
atom:dp_queued_prefill_tokens{rank="0"} 4567
atom:requests_running NaN
malformed
""",
        "metrics.prom",
    )
    result = scan_metrics(metrics)
    assert result["rank_snapshot_freshness"] == "unknown"
    assert result["exporter_refresh_proves_rank_liveness"] is False
    assert result["queue_rate"] is None
    assert [row["value"] for row in result["rows"] if "queued" in row["name"]] == [
        1234,
        1234,
        4567,
    ]
    assert result["quality"] == {
        "identical_duplicates": 1,
        "conflicting_duplicates": 1,
        "invalid_values": 1,
        "malformed_rows": 1,
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"stagnation_seconds": -1},
        {"stagnation_seconds": float("nan")},
        {"limit": 0},
        {"limit": 1.5},
        {"input_scope": "guess"},
    ],
)
def test_invalid_analysis_parameters(kwargs):
    with pytest.raises(ValueError):
        analyze([], **kwargs)


def test_cli_outputs_json_and_markdown(tmp_path, monkeypatch):
    server = write(tmp_path, trace(native()))
    client = write(tmp_path, "2026-12-23 10:01:58 aiperf rc=1\n", "aiperf.log")
    output = tmp_path / "out"
    monkeypatch.setattr(
        "sys.argv",
        [
            "warmup_stall",
            "--p-log",
            str(server),
            "--aiperf-log",
            str(client),
            "--input-scope",
            "capture",
            "--output",
            str(output),
        ],
    )
    main()
    result = json.loads((output / "warmup_stall.json").read_text())
    assert result["input_scope"] == "capture"
    assert result["client_logs"][0]["first_observed"]["client_exit"]["return_code"] == 1
    assert len(result["analysis_source_sha256"]) == 64
    assert "No workload was stopped" in (output / "warmup_stall.md").read_text()


def test_truncated_gzip_retains_events_and_reports_incomplete(tmp_path):
    path = tmp_path / "truncated.log.gz"
    raw = b"E20261223 09:57:25.339005 16790 x] Failed to complete transfers after 60000 milliseconds for batch 1\n"
    path.write_bytes(gzip.compress(raw)[:-8])
    result = analyze([path], input_scope="complete_run")
    stream = result["server_logs"][0]
    assert stream["event_counts"]["te_timeout"] == 1
    assert stream["read_complete"] is False
    assert stream["read_errors"][0]["type"] == "EOFError"
    assert stream["count_scope"] == "readable prefix only"
    assert result["all_inputs_read_complete"] is False
    assert any(alarm["kind"] == "incomplete_input" for alarm in result["alarms"])


def test_invalid_gzip_header_reports_empty_prefix(tmp_path):
    path = tmp_path / "invalid.log.gz"
    path.write_bytes(b"invalid gzip\n")
    stream = scan_log(path)
    assert stream["read_errors"][0]["type"] == "BadGzipFile"
    assert stream["read_errors"][0]["last_read_record"] == 0
    assert stream["event_counts"] == {}


def test_truncated_metric_and_profile_gzip_report_partial(tmp_path):
    metric = tmp_path / "m.prom.gz"
    metric.write_bytes(gzip.compress(b"atom:requests_running 2\n")[:-8])
    assert scan_metrics(metric)["read_complete"] is False
    export = tmp_path / "p.jsonl.gz"
    export.write_bytes(
        gzip.compress(b'{"metadata":{"benchmark_phase":"warmup"}}\n')[:-8]
    )
    result = profile_phase_counts(export)
    assert result["read_complete"] is False
    assert result["phase_counts"] == {"warmup": 1}


def test_classic_glog_uses_explicit_year_or_stays_unknown():
    line = "E1223 09:57:25.339005 16790 transfer_task.cpp:1137] failed"
    unknown = LogClock().parse(line)
    assert unknown == (None, 16790, "missing")
    stamp, tid, kind = LogClock("2026-12-23").parse(line)
    full = LogClock().parse("E20261223 09:57:25.339005 16790 x")[0]
    assert stamp == full
    assert tid == 16790
    assert kind == "year_inferred"


def test_truncated_plain_native_line_is_parse_error(tmp_path):
    stream = scan_log(write(tmp_path, '[BATCH-PUT-TRACE] {"pid":42,'))
    assert stream["read_complete"] is True
    assert stream["quality"]["invalid_native_trace"] == 1
    assert stream["event_counts"]["parse_error"] == 1


def test_classic_glog_year_boundary_stays_ambiguous_until_explicit_date():
    clock = LogClock("2026-12-31")
    assert clock.parse("W1231 23:59:50 7 x")[2] == "year_inferred"
    assert clock.parse("E0101 00:00:00 7 x") == (None, 7, "year_ambiguous")
    assert clock.parse("E0101 00:00:01 7 x") == (None, 7, "year_ambiguous")
    explicit = clock.parse("E20270101 00:00:02 7 x")[0]
    assert clock.parse("E0101 00:00:03 7 x")[0] - explicit == 1_000_000_000

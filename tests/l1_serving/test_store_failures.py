import datetime as dt
import math

import pytest

from hostview import store_failures as analysis


def save(**changes):
    row = dict(rank="0", req="req-a", status="ok", path="save_thread", segments=1,
               windows=4, put_ms=10, total_ms=12, wall_ms=15, put_chunks=3)
    row.update(changes)
    return analysis.SAVE + " " + " ".join(f"{key}={value}" for key, value in row.items() if value is not None)


def snapshot(t, failures, **changes):
    row = dict(t=t, rank="0", dp_rank="unrecorded", pid="unrecorded", stream_id="log",
               failures=failures, counts={}, invalid_guard=False, line_number=1)
    row.update(changes)
    return row


def test_status_and_segment_groups_do_not_use_windows():
    lines = [save(segments=0, windows=99, put_ms=0, put_chunks=0),
             save(segments=1, windows=99, put_ms=2000),
             save(segments=2, windows=1, put_ms=1500),
             save(segments=1, status="put_failed", put_ms=5000)]
    rows, _, _ = analysis.parse_records([(i+1, i, line) for i, line in enumerate(lines)], 0, 5, "log")
    groups = analysis.grouped_saves(rows, False)
    by = {(row["status"], row["segment_class"]): row for row in groups}
    assert set(by) == {("ok", "0"), ("ok", "1"), ("ok", ">1"), ("put_failed", "1")}
    assert by["ok", "1"]["fields"]["put_ms"]["p99"] == 2000
    assert by["put_failed", "1"]["fields"]["put_ms"]["p99"] == 5000
    assert by["ok", "1"]["put_tails"][1]["count"] == 1


def test_all_recorded_identity_fields_are_preserved():
    lines = [save(dp_rank=0, rank=0, pid=10), save(dp_rank=1, rank=0, pid=11),
             save(dp_rank=1, rank=0, pid=12), save(rank=0)]
    rows, _, _ = analysis.parse_records([(i+1, i, line) for i, line in enumerate(lines)], 0, 5, "log")
    groups = analysis.grouped_saves(rows, True)
    assert len(groups) == 4
    assert {(row["dp_rank"], row["rank"], row["pid"]) for row in groups} == {
        ("0", "0", "10"), ("1", "0", "11"), ("1", "0", "12"),
        ("unrecorded", "0", "unrecorded")}


def test_save_duplicates_are_visible_and_not_deduplicated_by_request():
    lines = [save(toks=100, skip=80), save(toks=100, skip=80), save(toks=120, skip=100)]
    rows, _, quality = analysis.parse_records([(i+1, 1, line) for i, line in enumerate(lines)], 0, 2, "log")
    assert len(rows) == 3
    assert quality["exact_duplicate_save_candidates_kept"] == 1


def test_missing_values_stay_unrecorded_and_missing_status_is_invalid():
    rows, _, quality = analysis.parse_records([
        (1, 1, save(segments=None, put_ms=None)),
        (2, 1, save(status=None)),
        (3, 1, save(put_ms="nan")),
        (4, 1, save(segments=-1)),
    ], 0, 2, "log")
    assert len(rows) == 1
    assert quality["invalid_save_rows"] == 3
    (group,) = analysis.grouped_saves(rows, False)
    assert group["segment_class"] == "unrecorded"
    assert group["fields"]["put_ms"]["mean"] is None


def test_completion_window_is_half_open():
    rows, _, quality = analysis.parse_records([
        (1, -1, save()), (2, 0, save()), (3, 1, save()), (4, 2, save())], 0, 2, "log")
    assert len(rows) == 2 and quality["save_rows_outside_window"] == 2


def test_negative_residual_is_not_clamped():
    rows, _, _ = analysis.parse_records([(1, 1, save(wall_ms=1))], 0, 2, "log")
    (group,) = analysis.grouped_saves(rows, False)
    assert group["invalid_residual_rows"] == 1
    assert group["submitted_to_method_start_ms"]["n"] == 0


def test_behind_forward_has_no_executor_residual():
    rows, _, _ = analysis.parse_records([(1, 1, save(path="behind_forward"))], 0, 2, "log")
    assert analysis.grouped_saves(rows, False)[0]["submitted_to_method_start_ms"]["n"] == 0


@pytest.mark.parametrize("value,expected", [
    ("-", {}), ("put:NO_AVAILABLE_HANDLE(-200)x12", {"put:NO_AVAILABLE_HANDLE(-200)": 12}),
    (None, None), ("", None), ("bad", None),
    ("put:NO_AVAILABLE_HANDLE(-200)x12,truncated", None),
    ("put:X(-1)x3,put:X(-1)x4", None),
])
def test_failure_map_is_complete_or_invalid(value, expected):
    assert analysis.parse_failure_map(value) == expected


def test_counter_intervals_keep_actual_coverage_and_discard_crossing_boundaries():
    rows = [snapshot(-1, {"put:X(-1)": 1}), snapshot(1, {"put:X(-1)": 10}),
            snapshot(3, {"put:X(-1)": 13}), snapshot(5, {"put:X(-1)": 15})]
    (group,) = analysis.counter_intervals(rows, 0, 5)
    assert group["failure_key_deltas"] == {"put:X(-1)": 3}
    assert group["covered_interval_s"] == 2
    assert group["fraction_of_requested_window"] == 0.4
    assert group["rejected_reasons"] == {"endpoint_outside_window": 2}
    assert group["extrapolated"] is False


def test_counter_exact_duplicates_do_not_inflate_deltas_or_coverage():
    rows = [snapshot(0, {}), snapshot(0, {}), snapshot(1, {"put:X(-1)": 3})]
    (group,) = analysis.counter_intervals(rows, 0, 2)
    assert group["exact_duplicate_snapshots_removed"] == 1
    assert group["failure_key_deltas"] == {"put:X(-1)": 3}
    assert group["covered_interval_s"] == 1


def test_conflicting_same_second_counter_rows_are_a_barrier():
    rows = [snapshot(0, {}), snapshot(1, {"put:X(-1)": 1}),
            snapshot(1, {"put:X(-1)": 2}), snapshot(2, {"put:X(-1)": 4})]
    (group,) = analysis.counter_intervals(rows, 0, 3)
    assert group["status"] == "not measured"
    assert group["covered_interval_s"] == 0
    assert group["rejected_reasons"] == {"conflicting_same_timestamp": 2}


def test_counter_reset_rejects_interval_and_resumes_after_reset():
    rows = [snapshot(0, {"put:X(-1)": 10}), snapshot(1, {"put:X(-1)": 12}),
            snapshot(2, {}), snapshot(3, {"put:X(-1)": 4})]
    (group,) = analysis.counter_intervals(rows, 0, 4)
    assert group["failure_key_deltas"] == {"put:X(-1)": 6}
    assert group["covered_interval_s"] == 2
    assert group["rejected_reasons"] == {"counter_decrease_or_restart": 1}


def test_guard_counter_detects_reset_hidden_by_failure_growth():
    rows = [snapshot(0, {"put:X(-1)": 2}, counts={"puts": 100}),
            snapshot(1, {"put:X(-1)": 4}, counts={"puts": 1})]
    (group,) = analysis.counter_intervals(rows, 0, 2)
    assert group["status"] == "not measured"
    assert group["rejected_intervals"][0]["decreasing_fields"] == ["puts"]


def test_pid_restart_creates_distinct_instance_groups():
    rows = [snapshot(0, {}, pid="10"), snapshot(1, {"put:X(-1)": 2}, pid="10"),
            snapshot(2, {}, pid="11"), snapshot(3, {"put:X(-1)": 1}, pid="11")]
    groups = analysis.counter_intervals(rows, 0, 4)
    assert len(groups) == 2
    assert [group["failure_key_deltas"]["put:X(-1)"] for group in groups] == [2, 1]


def test_missing_failure_field_is_a_barrier_and_is_not_zero():
    rows = [snapshot(0, {}), snapshot(1, None), snapshot(2, {"put:X(-1)": 10}),
            snapshot(3, {"put:X(-1)": 11})]
    (group,) = analysis.counter_intervals(rows, 0, 4)
    assert group["failure_key_deltas"] == {"put:X(-1)": 1}
    assert group["covered_interval_s"] == 1
    assert group["rejected_reasons"] == {"missing_or_malformed_failures": 2}


def test_counter_rows_are_sorted_without_request_dedup():
    rows = [snapshot(2, {"put:X(-1)": 5}), snapshot(0, {}), snapshot(1, {"put:X(-1)": 3})]
    (group,) = analysis.counter_intervals(rows, 0, 3)
    assert group["failure_key_deltas"] == {"put:X(-1)": 5}
    assert group["covered_interval_s"] == 2


def test_stats_missing_failures_survives_parser_as_barrier():
    records = [(1, 0, analysis.STORE + " rank=0 puts=1"),
               (2, 1, analysis.STORE + " rank=0 puts=2 failures=-")]
    _, counters, quality = analysis.parse_records(records, 0, 2, "log")
    assert counters[0]["failures"] is None
    assert quality["stats_rows_missing_or_malformed_failures"] == 1
    assert analysis.counter_intervals(counters, 0, 2)[0]["status"] == "not measured"


def test_clock_handles_utc_offset_midnight_and_out_of_order_rows():
    anchor = dt.datetime(2026, 1, 1, 16, tzinfo=dt.UTC).timestamp()
    lines = ["[atom 00:00:01] " + save(), "[atom 23:59:59] " + save(),
             "[atom 00:00:00] " + save()]
    stamps = [row[1] for row in analysis.stamped_records(lines, anchor, 28800)]
    assert stamps == [anchor + 1, anchor - 1, anchor]


@pytest.mark.parametrize("start,end", [(0, 0), (1, 0), (math.nan, 1), (0, math.inf)])
def test_invalid_window(start, end):
    with pytest.raises(ValueError):
        analysis.counter_intervals([], start, end)


def test_analyze_empty_gzip_and_missing_clock(tmp_path):
    import gzip

    path = tmp_path / "capture.gz"
    with gzip.open(path, "wt") as stream:
        stream.write(save() + "\n")
    result = analysis.analyze(path, 1, 0, 2)
    assert result["rank_save_operations"] == 0
    assert result["quality"]["missing_or_invalid_clock"] == 1
    assert result["native_attribution"]["status"] == "not measured"


def test_missing_process_identity_is_unverified_by_default_and_data_is_preserved():
    rows = [snapshot(0, {}), snapshot(1, {"put:X(-1)": 2})]
    (group,) = analysis.counter_intervals(rows, 0, 2)
    assert group["delta_attribution_status"] == "unverified identity"
    assert group["failure_key_deltas"] == {"put:X(-1)": 2}
    assert group["identity_warnings"]


def test_verified_legacy_topology_scope_is_explicit_and_optional():
    rows = [snapshot(0, {}), snapshot(1, {"put:X(-1)": 2})]
    (group,) = analysis.counter_intervals(rows, 0, 2, "verified PP2 single worker per rank")
    assert group["delta_attribution_status"] == "verified scope"
    (strict,) = analysis.counter_intervals(rows, 0, 2, "verified PP2", True)
    assert strict["delta_attribution_status"] == "unverified identity"


def test_interleaved_unknown_processes_with_same_rank_remain_unverified():
    rows = [snapshot(0, {"put:X(-1)": 100}), snapshot(1, {"put:X(-1)": 2}),
            snapshot(2, {"put:X(-1)": 101}), snapshot(3, {"put:X(-1)": 3})]
    (group,) = analysis.counter_intervals(rows, 0, 4, "topology claim")
    assert group["delta_attribution_status"] == "unverified identity"
    assert group["counter_decrease_intervals"] == 2
    assert any("interleaved" in warning for warning in group["identity_warnings"])


def test_complete_dp_pid_identity_needs_no_topology_declaration():
    rows = [snapshot(0, {}, dp_rank="1", pid="10"),
            snapshot(1, {"put:X(-1)": 2}, dp_rank="1", pid="10")]
    (group,) = analysis.counter_intervals(rows, 0, 2)
    assert group["delta_attribution_status"] == "verified scope"


def test_command_dispatch_writes_artifacts(tmp_path):
    import json
    from hostview import cli

    source = tmp_path / "worker.log"
    source.write_text("[atom 00:08:01] " + save(dp_rank="1", pid="123") + "\n")
    prefix = tmp_path / "output"
    assert cli.main([
        "store-failures", str(source),
        "--profile-t0-ns", "0", "--output", str(prefix),
    ]) == 0
    result = json.loads(prefix.with_suffix(".json").read_text())
    assert result["rank_save_operations"] == 1
    assert prefix.with_suffix(".md").is_file()


def test_command_dispatch_keeps_missing_identity_unverified(tmp_path):
    import json
    from hostview import cli

    source = tmp_path / "worker.log"
    source.write_text(
        "[atom 00:08:01] [OFFLOAD-STORE-STATS] rank=0 puts=1 failures=-\n"
        "[atom 00:08:03] [OFFLOAD-STORE-STATS] rank=0 puts=2 failures=put:X(-1)x2\n"
    )
    prefix = tmp_path / "output"
    assert cli.main([
        "store-failures", str(source), "--profile-t0-ns", "0",
        "--require-process-identity", "--output", str(prefix),
    ]) == 0
    result = json.loads(prefix.with_suffix(".json").read_text())
    assert result["failure_counters"][0]["delta_attribution_status"] == "unverified identity"

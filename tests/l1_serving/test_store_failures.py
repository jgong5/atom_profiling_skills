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


def stats_record(**changes):
    fields = dict(rank=0, dp_rank=0, pid=10, puts=1, failures="-")
    fields.update(changes)
    return analysis.STORE + " " + " ".join(f"{key}={value}" for key, value in fields.items())


def test_same_lf_saves_keep_each_clock_identity_and_completion_window():
    first = "[atom 00:00:01] " + save(req="first", dp_rank=0, pid=10, put_ms=10)
    second = "[atom 00:00:04] " + save(req="second", dp_rank=1, pid=11, put_ms=2000)
    records = list(analysis.stamped_records([first + " " + second + "\n"], 0))
    assert [(number, stamp) for number, stamp, _ in records] == [(1, 1), (1, 4)]
    rows, counters, quality = analysis.parse_records(records, 0, 2, "log")
    assert [(r["req"], r["dp_rank"], r["pid"], r["t"], r["put_ms"], r["line_number"])
            for r in rows] == [("first", "0", "10", 1, 10, 1)]
    assert counters == [] and quality["save_rows_outside_window"] == 1
    rows, _, _ = analysis.parse_records(records, 0, 5, "log")
    assert [(r["req"], r["dp_rank"], r["pid"], r["put_ms"]) for r in rows] == [
        ("first", "0", "10", 10), ("second", "1", "11", 2000)]


@pytest.mark.parametrize("prefix", ["", "[atom invalid] ", "[atom 25:00:00] ",
                                    "[atom 00:60:00] ", "[atom 00:00:60] "])
def test_unstamped_or_bad_clock_fragment_cannot_borrow_later_clock(prefix):
    line = prefix + save(req="unclocked", pid=77) + " " + "[atom 00:00:02] " + save(req="valid", pid=11)
    records = list(analysis.stamped_records([line], 0))
    assert [(r[0], r[1]) for r in records] == [(1, None), (1, 2)]
    rows, _, quality = analysis.parse_records(records, 0, 3, "log")
    assert [(r["req"], r["pid"]) for r in rows] == [("valid", "11")]
    assert quality["missing_or_invalid_clock"] == 1


def test_unrelated_atom_fragment_and_bad_later_clock_do_not_supply_fields():
    line = ("[atom 00:00:01] unrelated pid=999 dp_rank=9 "
            "[atom 00:00:02] " + save(req="valid", pid=11, dp_rank=1) + " "
            "[atom invalid] " + save(req="bad", pid=77, dp_rank=7))
    rows, _, quality = analysis.parse_records(analysis.stamped_records([line], 0), 0, 3, "log")
    assert [(r["req"], r["pid"], r["dp_rank"], r["t"]) for r in rows] == [("valid", "11", "1", 2)]
    assert quality["missing_or_invalid_clock"] == 1


def test_mixed_save_stats_fragments_preserve_counter_identity_and_deltas():
    line = " ".join([
        "[atom 00:00:00] " + stats_record(),
        "[atom 00:00:00] " + stats_record(dp_rank=1, pid=11, puts=20, failures="put:X(-1)x100"),
        "[atom 00:00:01] " + save(req="save", dp_rank=2, pid=12),
        "[atom 00:00:02] " + stats_record(puts=3, failures="put:X(-1)x2"),
        "[atom 00:00:02] " + stats_record(dp_rank=1, pid=11, puts=24, failures="put:X(-1)x103"),
    ])
    rows, counters, quality = analysis.parse_records(analysis.stamped_records([line], 0), 0, 3, "log")
    assert [(r["req"], r["pid"]) for r in rows] == [("save", "12")]
    assert len(counters) == 4 and {r["line_number"] for r in counters} == {1}
    groups = analysis.counter_intervals(counters, 0, 3)
    assert [(r["dp_rank"], r["pid"], r["covered_interval_s"], r["failure_key_deltas"]) for r in groups] == [
        ("0", "10", 2, {"put:X(-1)": 2}), ("1", "11", 2, {"put:X(-1)": 3})]
    assert not quality.get("ambiguous_record_fragments", 0)


@pytest.mark.parametrize("line", [
    "[atom 00:00:01] " + save() + " [atom 00:00:04] " + save(req="second"),
    "[atom 00:00:01] unrelated [atom 00:00:04] " + save(req="second"),
    "[atom 00:00:01] " + save() + " " + stats_record(),
    stats_record() + " " + save(),
    stats_record() + " " + stats_record(puts=2),
])
def test_direct_parser_rejects_ambiguous_fragments(line):
    rows, counters, quality = analysis.parse_records([(1, 1, line)], 0, 5, "log")
    assert rows == [] and counters == []
    assert quality["ambiguous_record_fragments"] == 1


def test_timestamped_prefix_fields_cannot_supply_missing_record_identity():
    line = "[atom 00:00:01] pid=999 dp_rank=9 " + save()
    rows, _, _ = analysis.parse_records(analysis.stamped_records([line], 0), 0, 2, "log")
    assert rows[0]["pid"] == rows[0]["dp_rank"] == "unrecorded"


@pytest.mark.parametrize("missing", ["rank", "req", "status"])
def test_prefix_cannot_supply_required_save_fields(missing):
    line = "[atom 00:00:01] rank=999 req=prefix status=ok " + save(**{missing: None})
    rows, _, quality = analysis.parse_records(analysis.stamped_records([line], 0), 0, 2, "log")
    assert rows == [] and quality["invalid_save_rows"] == 1


@pytest.mark.parametrize("compressed", [False, True])
def test_file_reader_keeps_physical_lf_numbers_across_cr_and_atom_fragments(tmp_path, compressed):
    import gzip

    path = tmp_path / ("worker.log.gz" if compressed else "worker.log")
    content = ("progress\r" + "[atom 00:00:01] " + save(req="a", pid=10) + "\r"
               "[atom 00:00:02] " + save(req="b", pid=11) + "\n"
               "[atom 00:00:03] " + save(req="c", pid=12) + "\n").encode()
    path.write_bytes(gzip.compress(content) if compressed else content)
    result = analysis.analyze(path, 0, 0, 4)
    examples = [e for g in result["save_summary_by_instance_status_segment"] for e in g["top_put_examples"]]
    assert sorted((r["req"], r["t"], r["line_number"]) for r in examples) == [
        ("a", 1, 1), ("b", 2, 1), ("c", 3, 2)]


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

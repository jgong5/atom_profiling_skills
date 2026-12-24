"""Frozen Store transfer trace fixtures with no native or GPU dependencies."""

import copy
import gzip
import json

import pytest
from hostview.transfer_timing import MARKER, analyze, duration_stats, main, validate


def event(**changes):
    row = {
        "schema_version": 1,
        "clock_domain": "CLOCK_MONOTONIC",
        "task_id": 1,
        "parent_task_id": 0,
        "pid": 41,
        "submit_tid": 7,
        "context_tid": 7,
        "api": "BatchGet",
        "api_call_id": 90,
        "batch_put_id": 0,
        "parent_batch_put_id": 0,
        "op": "READ",
        "path": "TRANSFER_ENGINE",
        "intent": 1,
        "bytes": 16,
        "slice_count": 2,
        "transfers": [
            {
                "source_endpoint": "host:222",
                "destination_endpoint": "host:111",
                "bytes": 16,
                "slice_count": 2,
            }
        ],
        "submit_ns": 100,
        "event_ns": 200,
        "result_published_ns": 200,
        "event": "result_published",
        "error_code": 0,
        "backend_terminal": True,
        "timed_out": False,
        "relay_fallback": False,
        "te_batch_id": 900,
        "metadata_valid": True,
        "clock_valid": True,
    }
    row.update(changes)
    return row


def line(row):
    return (
        "I20261223 10:00:00.000001 7 transfer_trace.h] "
        + MARKER
        + " "
        + json.dumps(row)
        + "\n"
    )


def source(tmp_path, rows, name="p.log"):
    path = tmp_path / name
    path.write_text("".join(line(row) for row in rows))
    return path


def run(tmp_path, rows):
    return analyze([("node-p", source(tmp_path, rows))])


def test_frozen_schema_fixture_and_publication_duration(tmp_path):
    report = run(tmp_path, [event()])
    row = report["records"][0]
    assert validate(row["data"]) == []
    assert row["submit_to_result_publication_ns"] == 100
    assert row["data"]["transfers"][0]["source_endpoint"] == "host:222"
    assert row["data"]["transfers"][0]["destination_endpoint"] == "host:111"
    assert row["transfer_engine_protocol"] is None
    assert row["logical_result"] == "success"
    assert row["backend_terminal_interpretation"] == "true"
    assert report["publication_duration_distributions"][0]["p50_ns"] == 100
    assert report["automatic_id_domain_joins"] == []
    assert report["bandwidth_computed"] is False


def test_write_direction_is_preserved_without_host_equality_inference(tmp_path):
    row = event(
        op="WRITE",
        path="LOCAL_MEMCPY",
        api="BatchPut",
        api_call_id=900,
        batch_put_id=900,
        parent_batch_put_id=22,
        te_batch_id=None,
    )
    row["transfers"] = [
        {
            "source_endpoint": "same-host:1",
            "destination_endpoint": "same-host:2",
            "bytes": 16,
            "slice_count": 2,
        }
    ]
    report = run(tmp_path, [row])
    assert report["records"][0]["data"]["transfers"] == row["transfers"]
    assert report["records"][0]["data"]["path"] == "LOCAL_MEMCPY"
    # The parser reports the producer's selected path. It does not reselect one.
    assert report["records"][0]["data"]["batch_put_id"] == 900


def test_explicit_node_and_pid_namespaces_do_not_deduplicate(tmp_path):
    p = source(tmp_path, [event()])
    q = source(tmp_path, [event(), event(pid=42)], "q.log")
    report = analyze([("node-p", p), ("node-q", q)])
    assert len(report["records"]) == 3
    assert report["counts"]["eligible_duration_records"] == 3
    assert len(report["publication_duration_distributions"]) == 3


def test_identical_duplicates_across_files_retain_provenance(tmp_path):
    a = source(tmp_path, [event()])
    b = source(tmp_path, [event()], "copy.log")
    report = analyze([("node-p", a), ("node-p", b)])
    assert len(report["records"]) == 1
    assert len(report["records"][0]["observations"]) == 2
    assert report["quality"]["identical_duplicate_records"] == 1
    assert report["counts"]["eligible_duration_records"] == 1


def test_conflicting_event_identity_excludes_every_variant(tmp_path):
    report = run(tmp_path, [event(), event(error_code=-800, backend_terminal=None)])
    assert report["quality"]["conflicting_event_identities"] == 1
    assert len(report["records"]) == 2
    assert all("conflicting_event_identity" in r["issues"] for r in report["records"])
    assert report["publication_duration_distributions"] == []


def test_task_identity_with_different_events_is_ambiguous(tmp_path):
    failed = event(
        event="submission_failed",
        result_published_ns=None,
        error_code=None,
        backend_terminal=None,
    )
    report = run(tmp_path, [event(), failed])
    assert report["quality"]["conflicting_task_event_kinds"] == 1
    assert report["counts"]["eligible_duration_records"] == 0


def test_malformed_record_with_known_task_identity_quarantines_valid_variant(tmp_path):
    malformed = event()
    del malformed["metadata_valid"]
    report = run(tmp_path, [event(), malformed])
    assert report["counts"]["eligible_duration_records"] == 0
    assert "malformed_record_for_task_identity" in report["records"][0]["issues"]


@pytest.mark.parametrize(
    "changes",
    [
        {"schema_version": 2},
        {"schema_version": True},
        {"task_id": True},
        {"task_id": 0},
        {"pid": -1},
        {"submit_tid": 0},
        {"bytes": 2**64},
        {"event_ns": 1.25},
        {"clock_valid": 1},
        {"backend_terminal": 0},
        {"clock_domain": "wall"},
        {"path": "HIP"},
        {"op": "GET"},
        {"te_batch_id": -1},
        {"intent": 2**31},
        {"error_code": "-800"},
        {"transfers": {}},
        {"transfers": [None]},
        {"transfers": [{"bytes": 1}]},
    ],
)
def test_structural_schema_failures_have_no_duration(tmp_path, changes):
    report = run(tmp_path, [event(**changes)])
    assert len(report["malformed_records"]) == 1
    assert report["records"] == []
    assert report["publication_duration_distributions"] == []


@pytest.mark.parametrize(
    "changes,issue",
    [
        ({"clock_valid": False}, "producer_clock_invalid"),
        ({"metadata_valid": False}, "producer_metadata_invalid"),
        ({"submit_ns": 0}, "invalid_clock_values"),
        ({"submit_ns": 201}, "invalid_clock_values"),
        ({"result_published_ns": None}, "inconsistent_result_publication"),
        ({"result_published_ns": 199}, "inconsistent_result_publication"),
        ({"error_code": None}, "inconsistent_result_publication"),
        ({"bytes": 15}, "inconsistent_endpoint_aggregates"),
        ({"slice_count": 3}, "inconsistent_endpoint_aggregates"),
    ],
)
def test_semantic_quality_preserves_record_but_excludes_duration(
    tmp_path, changes, issue
):
    report = run(tmp_path, [event(**changes)])
    assert issue in report["records"][0]["issues"]
    assert report["records"][0]["submit_to_result_publication_ns"] is None


def test_duplicate_endpoint_groups_are_quality_error(tmp_path):
    row = event(bytes=32, slice_count=4)
    row["transfers"] *= 2
    report = run(tmp_path, [row])
    assert report["records"][0]["issues"] == ["inconsistent_endpoint_aggregates"]


def test_partial_metadata_never_becomes_payload_or_timing_statistic(tmp_path):
    row = event(metadata_valid=False, bytes=999)
    report = run(tmp_path, [row])
    assert report["records"][0]["data"]["bytes"] == 999
    assert report["counts"]["eligible_duration_records"] == 0
    assert "sum_ns" not in json.dumps(report)


def test_submission_failure_has_no_result_duration(tmp_path):
    row = event(
        event="submission_failed",
        result_published_ns=None,
        error_code=None,
        backend_terminal=None,
    )
    report = run(tmp_path, [row])
    rec = report["records"][0]
    assert rec["issues"] == []
    assert rec["logical_result"] == "submission_failed"
    assert rec["backend_terminal_interpretation"] == "unknown"
    assert rec["submit_to_result_publication_ns"] is None
    bad = copy.deepcopy(row)
    bad["error_code"] = -800
    assert (
        "inconsistent_submission_failure"
        in run(tmp_path, [bad])["records"][0]["issues"]
    )


def test_timeout_backend_unknown_false_and_terminal_failure_stay_distinct(tmp_path):
    rows = [
        event(task_id=1, error_code=-800, timed_out=True, backend_terminal=None),
        event(task_id=2, error_code=-800, timed_out=True, backend_terminal=False),
        event(task_id=3, error_code=-800, backend_terminal=True),
    ]
    report = run(tmp_path, rows)
    assert [r["backend_terminal_interpretation"] for r in report["records"]] == [
        "unknown",
        "false",
        "true",
    ]
    assert len(report["publication_duration_distributions"]) == 3
    assert all(r["logical_result"] == "failure" for r in report["records"])


def test_split_and_relay_parent_relationships_do_not_add_intervals(tmp_path):
    split = event(
        task_id=1,
        path="SPLIT",
        backend_terminal=None,
        te_batch_id=None,
        event_ns=1000,
        result_published_ns=1000,
    )
    relay = event(
        task_id=2,
        parent_task_id=1,
        path="DEVICE_RELAY",
        backend_terminal=None,
        relay_fallback=True,
        te_batch_id=None,
        submit_ns=110,
        event_ns=900,
        result_published_ns=900,
    )
    child = event(
        task_id=3,
        parent_task_id=2,
        submit_ns=120,
        event_ns=800,
        result_published_ns=800,
    )
    report = run(tmp_path, [child, split, relay])
    assert [r["relationship"] for r in report["parent_relationships"]] == [
        "split_child",
        "relay_fallback_child",
    ]
    assert len(report["publication_duration_distributions"]) == 3
    assert "total_duration_ns" not in report
    assert all("sum_ns" not in d for d in report["publication_duration_distributions"])


def test_missing_parent_is_unobserved_and_child_duration_remains_valid(tmp_path):
    report = run(tmp_path, [event(task_id=8, parent_task_id=3)])
    relation = report["parent_relationships"][0]
    assert relation["parent_observation"] == "unobserved"
    assert relation["relationship"] == "unclassified"
    assert report["records"][0]["issues"] == []
    assert report["records"][0]["duration_eligible"] is True
    assert "leaf" not in report["records"][0]


def test_same_pid_parent_on_other_node_does_not_join(tmp_path):
    a = source(tmp_path, [event(task_id=1, path="SPLIT")])
    b = source(tmp_path, [event(task_id=2, parent_task_id=1)], "b.log")
    report = analyze([("a", a), ("b", b)])
    assert report["parent_relationships"][0]["parent_observation"] == "unobserved"


def test_conflicting_parent_is_ambiguous_without_invalidating_child_clock(tmp_path):
    report = run(
        tmp_path, [event(), event(error_code=-800), event(task_id=2, parent_task_id=1)]
    )
    assert report["parent_relationships"][0]["parent_observation"] == "ambiguous"
    assert report["counts"]["eligible_duration_records"] == 1


def test_parent_cycle_invalidates_cyclic_records(tmp_path):
    report = run(
        tmp_path,
        [event(task_id=1, parent_task_id=2), event(task_id=2, parent_task_id=1)],
    )
    assert report["quality"]["tasks_in_parent_cycles"] == 2
    assert report["counts"]["eligible_duration_records"] == 0
    self_parent = run(tmp_path, [event(parent_task_id=1)])
    assert "self_parent" in self_parent["records"][0]["issues"]


def test_gzip_ansi_cr_records_and_readable_truncated_prefix(tmp_path):
    raw = (
        "\x1b[31m" + line(event()).rstrip("\n") + "\x1b[0m\r" + line(event(task_id=2))
    ).encode()
    path = tmp_path / "p.log.gz"
    path.write_bytes(gzip.compress(raw)[:-8])
    report = analyze([("p", path)])
    assert report["all_inputs_read_complete"] is False
    assert len(report["records"]) == 2
    refs = [r["observations"][0] for r in report["records"]]
    assert [(r["line"], r["cr_part"], r["record"]) for r in refs] == [
        (1, 1, 1),
        (1, 2, 2),
    ]
    assert report["inputs"][0]["read_errors"][0]["type"] == "EOFError"


def test_unrelated_logs_and_old_native_trace_do_not_create_new_trace(tmp_path):
    p = tmp_path / "old.log"
    p.write_text(
        '[BATCH-PUT-TRACE] {"pid":1}\nFailed to complete transfers after 60000 milliseconds for batch 123\n'
    )
    report = analyze([("p", p)])
    assert report["trace_observed"] is False
    assert report["records"] == []
    assert report["publication_duration_distributions"] == []


def test_unknown_payload_and_duplicate_json_keys_are_not_retained(tmp_path):
    row = event()
    row["raw_key"] = "sensitive-key-do-not-retain"
    report = run(tmp_path, [row])
    assert "sensitive-key-do-not-retain" not in json.dumps(report)
    assert "raw_key" not in json.dumps(report)
    p = tmp_path / "dupe.log"
    p.write_text(
        MARKER
        + ' {"pid":1,"pid":2}\n'
        + MARKER
        + ' {"pid":NaN}\n'
        + MARKER
        + ' {"pid":'
    )
    report = analyze([("p", p)])
    assert len(report["malformed_records"]) == 3
    assert report["records"] == []


def test_quantiles_use_nearest_rank_without_additive_sum():
    stats = duration_stats([4, 1, 3, 2])
    assert stats == {
        "count": 4,
        "min_ns": 1,
        "max_ns": 4,
        "p50_ns": 2,
        "p95_ns": 4,
        "p99_ns": 4,
    }
    assert duration_stats([])["p50_ns"] is None
    assert duration_stats([2**63])["p99_ns"] == 2**63


def test_missing_explicit_node_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        analyze([("", source(tmp_path, [event()]))])


def test_cli_outputs_reports_and_does_not_change_existing_cli(tmp_path):
    p = source(tmp_path, [event()])
    out = tmp_path / "output"
    assert main(["--log", "p=" + str(p), "--output", str(out)]) == 0
    result = json.loads((out / "transfer_timing.json").read_text())
    assert len(result["analysis_source_sha256"]) == 64
    assert result["counts"]["eligible_duration_records"] == 1
    md = (out / "transfer_timing.md").read_text()
    assert "threshold" in md
    assert "DMA completion" in md
    assert "SPLIT" in md
    with pytest.raises(SystemExit):
        main(["--log", str(p), "--output", str(out)])

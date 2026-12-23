import pytest
from hostview.storeput import parse_saves, render, summarize


def record(**kw):
    data = {
        "rank": "1",
        "req": "a",
        "status": "ok",
        "path": "save_thread",
        "total_ms": 10.0,
        "wall_ms": 110.0,
        "put_ms": 8.0,
        "pack_ms": 2.0,
        "put_bytes": 42,
    }
    data.update(kw)
    return "[OFFLOAD-SAVE-PROF] " + " ".join(f"{k}={v}" for k, v in data.items())


def test_successful_tail_and_residual_are_separate():
    rows, bad = parse_saves(
        [
            (1, record()),
            (2, record(req="b", total_ms=2010, wall_ms=2210, put_ms=2000)),
            (3, record(req="c", status="put_failed", put_ms=1)),
        ],
        0,
        4,
    )
    result = summarize(rows, 0, 4, bad)
    (group,) = result["per_rank_path"]
    assert group["submitted_to_method_start_ms"]["sum"] == 400
    assert group["put_tails"][0]["count"] == 1
    assert group["put_tails"][0]["statuses"] == {"ok": 1}
    assert group["put_tails"][0]["fraction_of_put_sum"] == pytest.approx(2000 / 2009)
    assert result["native_attribution"]["status"] == "not measured"
    assert "Native phase attribution is unmeasured" in render(result)


def test_behind_forward_residual_is_unmeasured():
    rows, bad = parse_saves(
        [(1, record(path="behind_forward", total_ms=10, wall_ms=100, slot_wait_ms=90))],
        0,
        2,
    )
    (group,) = summarize(rows, 0, 2, bad)["per_rank_path"]
    assert group["submitted_to_method_start_ms"]["n"] == 0
    assert group["residual_status"] == "not measured"


def test_missing_and_bad_fields_do_not_become_zero():
    rows, bad = parse_saves(
        [
            (1, record(put_ms="nan")),
            (1, record(put_bytes=-5)),
            (1, "[OFFLOAD-SAVE-PROF] rank=1 req=a status=ok total_ms=3"),
        ],
        0,
        2,
    )
    assert bad == 2
    result = summarize(rows, 0, 2, bad)
    (group,) = result["per_rank_path"]
    assert group["fields"]["put_ms"]["mean"] is None
    assert group["residual_status"] == "not measured"


def test_end_is_exclusive_and_request_ids_stay_strings():
    rows, _ = parse_saves(
        [(0, record(req="abc-def")), (1, record()), (2, record())], 0, 2
    )
    assert len(rows) == 2 and rows[0]["req"] == "abc-def"


def test_dp_processes_with_same_store_rank_are_separate():
    rows, _ = parse_saves(
        [
            (1, record(rank=0, dp_rank=0, pid=10)),
            (1, record(rank=0, dp_rank=1, pid=11)),
            (1, record(rank=0, dp_rank=1, pid=12)),
        ],
        0,
        2,
    )
    assert len(summarize(rows, 0, 2)["per_rank_path"]) == 3


def test_negative_residual_is_reported_without_clamping():
    rows, _ = parse_saves([(1, record(wall_ms=1))], 0, 2)
    (group,) = summarize(rows, 0, 2)["per_rank_path"]
    assert group["invalid_residual_rows"] == 1
    assert group["submitted_to_method_start_ms"]["n"] == 0


def test_no_data_and_bad_window():
    assert summarize([], 0, 2)["status"] == "not measured"
    with pytest.raises(ValueError):
        summarize([], 2, 1)


def test_module_cli_is_registered():
    from hostview import cli

    assert "storeput" in cli.MODULE_CMDS


@pytest.mark.parametrize("reverse", [False, True])
def test_native_histograms_keep_populations_and_units_separate(tmp_path, reverse):
    import json
    from types import SimpleNamespace

    from hostview.storeput import native_summary

    p = tmp_path / "scrape.jsonl"
    prefix = "mooncake_transfer_write_operation_latency"
    labels = '{op_name="batch_put_from",client="p0"}'
    data = []
    for t, count, total in [(0, 10, 1000), (1, 12, 6000), (2, 1, 100), (3, 2, 1100)]:
        data.append(
            {
                "t": t,
                "target": "p0",
                "m": {
                    prefix + "_count" + labels: count,
                    prefix + "_sum" + labels: total,
                },
            }
        )
    p.write_text(
        "\n".join(json.dumps(r) for r in (reversed(data) if reverse else data))
    )
    src = SimpleNamespace(
        shift=lambda h: 0,
        scrape_host=lambda: "p",
        scrape_files=lambda: [p],
        targets_json=lambda: {
            "p0": {"kind": "mooncake_client", "keep": "atom.sysprof.keep/3"}
        },
    )
    result = native_summary(src, 0, 3)
    (group,) = result["families"]
    assert group["calls"] == 3
    assert group["sum_ms"] == 6
    assert group["mean_ms"] == 2
    assert group["rejected_intervals"] == 1
    assert group["covered_interval_s"] == 2
    assert group["sample_bounds"] == [0, 3]
    assert group["labels"]["op_name"] == "batch_put_from"
    assert result["client_targets"]["p0"]["kind"] == "mooncake_client"


def test_native_missing_counters_are_unmeasured(tmp_path):
    from types import SimpleNamespace

    from hostview.storeput import native_summary

    src = SimpleNamespace(
        shift=lambda h: 0, scrape_host=lambda: "p", scrape_files=list, targets_json=dict
    )
    assert native_summary(src, 0, 3)["status"] == "not measured"


def test_analyze_uses_log_timezone_offset_midnight_and_lf(tmp_path):
    import datetime
    import json

    from hostview.storeput import analyze

    midnight = datetime.datetime(2026, 1, 1, 16, tzinfo=datetime.UTC).timestamp()
    root = tmp_path / "host"
    (root / "logs").mkdir(parents=True)
    (root / "launch").mkdir()
    manifest = {
        "schema": "atom.sysprof.run/1",
        "created_utc": "2026-01-01T15:59:58Z",
        "hosts": [
            {
                "name": "p",
                "clock": {"start": {"offset_us": 250000}, "end": {"offset_us": 250000}},
            }
        ],
        "nodes": [{"name": "P", "host": "p", "tag": "P"}],
        "servers": [{"name": "prefill", "node": "P", "role": "prefill"}],
        "phase": {"log_slices": {"prefill": {"t0": midnight - 2}}},
    }
    (root / "run.json").write_text(json.dumps(manifest))
    (root / "launch/prefill.json").write_text(
        json.dumps({"log_clock": {"gmtoff": 28800}})
    )
    lines = [
        "[atom 23:59:59] " + record(req="a") + "\rprogress\n",
        "[atom 00:00:00] " + record(req="b") + "\n",
        "[atom 00:00:01] " + record(req="c") + "\n",
    ]
    (root / "logs/prefill.log").write_bytes("".join(lines).encode())
    result = analyze(root, midnight - 2, midnight + 0.5)
    assert result["rank_save_operations"] == 2
    (group,) = result["per_rank_path"]
    assert {r["req"]: r["t"] for r in group["top_put_examples"]} == {
        "a": midnight - 1.25,
        "b": midnight - 0.25,
    }
    assert result["log_clock"]["offset_s"] == 0.25

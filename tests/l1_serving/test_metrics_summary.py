"""Raw scrape summaries preserve DP identity and common histogram support."""

import gzip
import json

import pytest
from hostview.metrics_summary import analyze, main, render, series_key, summarize
from hostview.runsrc import RUN_SCHEMA

F = "atom:gpu_forward_seconds"
B = "atom:decode_batch_size"
G = "atom:scheduler_kv_cache_blocks"


def key(name, rank=0, **labels):
    return (
        name
        + "{"
        + ",".join(f'{k}="{v}"' for k, v in {"dp_rank": str(rank), **labels}.items())
        + "}"
    )


def row(t, metrics=None, target="d", **extra):
    return {"t": t, "target": target, "m": metrics or {}, **extra}


def test_two_targets_four_dp_ranks_never_share_forward_or_rows():
    rows = []
    for target in ("p", "d"):
        for t in (0, 10, 20):
            values = {}
            for rank in range(4):
                labels = {"tp_rank": "0", "pp_rank": "0", "engine_role": "decode"}
                values[key(F + "_sum", rank, **labels)] = t * (rank + 1)
                values[key(F + "_count", rank, **labels)] = t * 10
                values[key(B + "_sum", rank)] = t * 100 * (rank + 1)
                values[key(B + "_count", rank)] = t * 10
            rows.append(row(t, values, target))
    result = summarize(rows, 0, 20)
    assert len(result["series"]) == 32 and len(result["histograms"]) == 16
    for item in result["histograms"]:
        rank = int(item["labels"]["dp_rank"])
        expected = (rank + 1) / 10 if item["family"] == F else (rank + 1) * 10
        assert item["mean_in_metric_units"] == expected
        assert item["count_delta"] == 200 and item["covered_interval_s"] == 20
    assert result["targets"]["p"]["dp_ranks"] == ["0", "1", "2", "3"]


def test_histogram_joint_support_cannot_use_separate_sum_and_count_windows():
    s, c = key(F + "_sum"), key(F + "_count")
    result = summarize(
        [
            row(0, {s: 0, c: 0}),
            row(10, {s: 10, c: 2}),
            row(20, {s: 20}),
            row(30, {s: 30, c: 6}),
            row(40, {s: 40, c: 8}),
        ],
        0,
        40,
    )
    hist = result["histograms"][0]
    assert hist["sum_delta"] == 20 and hist["count_delta"] == 4
    assert hist["interval_bounds"] == [[0, 10], [30, 40]]
    assert hist["rejected_intervals"] == {"missing_or_invalid_series": 2}
    assert next(r for r in result["series"] if r["metric"] == F + "_sum")["delta"] == 40


def test_histograms_need_identical_full_labels():
    a = key(F + "_sum", 0, engine_role="prefill")
    b = key(F + "_count", 0, engine_role="decode")
    result = summarize([row(0, {a: 0, b: 0}), row(10, {a: 1, b: 2})], 0, 10)
    assert len(result["series"]) == 2 and result["histograms"] == []


def test_label_order_and_prometheus_escapes_preserve_identity():
    a = 'x{dp_rank="0",note="a\\n\\"b\\\\c"}'
    b = 'x{note="a\\n\\"b\\\\c",dp_rank="0"}'
    assert series_key(a) == series_key(b)
    assert dict(series_key(a)[1])["note"] == 'a\n"b\\c'
    result = summarize(
        [row(0, {a: 1}), row(10, {b: 3})], 0, 10, patterns=["x"], kinds={"x": "counter"}
    )
    assert len(result["series"]) == 1 and result["series"][0]["delta"] == 2


@pytest.mark.parametrize(
    "raw", ['x{dp_rank="0",dp_rank="1"}', 'x{dp_rank="0",bad}', 'x{dp_rank="0"}garbage']
)
def test_invalid_labels_are_rejected(raw):
    with pytest.raises(ValueError):
        series_key(raw)


def test_failed_scrape_and_reset_break_intervals():
    name = key("atom:preemptions_total")
    result = summarize(
        [
            row(0, {name: 0}),
            row(5, {name: 2}),
            row(10, error="down"),
            row(15, {name: 8}),
            row(20, {name: 1}),
            row(25, {name: 3}),
        ],
        0,
        25,
    )
    item = result["series"][0]
    assert item["delta"] == 4 and item["covered_interval_s"] == 10
    assert item["rejected_intervals"] == {"failed_scrape": 2, "counter_decrease": 1}
    assert item["rate_per_covered_s"] == 0.4


def test_partial_window_does_not_interpolate_counter_or_gauge():
    g, c = key(G, state="vacant"), key("atom:preemptions_total")
    result = summarize([row(t, {g: 100 - t, c: t}) for t in (0, 10, 20, 30)], 5, 25)
    gauge = next(r for r in result["series"] if r["kind"] == "gauge")
    counter = next(r for r in result["series"] if r["kind"] == "counter")
    assert gauge["covered_interval_s"] == counter["covered_interval_s"] == 10
    assert gauge["time_weighted_mean"] == 90 and gauge["min_sample"] == 80
    assert counter["delta"] == 10 and counter["window_coverage_fraction"] == 0.5


def test_aggregate_gauges_keep_their_scope():
    name = "atom:kv_cache_blocks_free"
    result = summarize([row(0, {name: 80}), row(10, {name: 40})], 0, 10)
    item = result["series"][0]
    assert item["labels"] == {} and item["scope"] == "target_aggregate"
    assert item["time_weighted_mean"] == 80


def test_conflicting_duplicate_time_is_a_barrier_but_exact_duplicate_is_deduplicated():
    k = key(G, state="used")
    rows = [
        row(0, {k: 1}),
        row(0, {k: 1}),
        row(10, {k: 2}),
        row(10, {k: 3}),
        row(20, {k: 4}),
    ]
    result = summarize(rows, 0, 20)
    assert result["series"][0]["status"] == "not measured"
    assert result["diagnostics"]["duplicate_records"] == 2
    assert result["diagnostics"]["conflicting_duplicate_records"] == 1


def test_sum_without_count_increment_is_rejected():
    s, c = key(F + "_sum"), key(F + "_count")
    result = summarize([row(0, {s: 0, c: 0}), row(10, {s: 1, c: 0})], 0, 10)
    item = result["histograms"][0]
    assert item["mean_in_metric_units"] is None and item["status"] == "not measured"
    assert item["rejected_intervals"] == {"sum_increased_without_count": 1}


def test_nonfinite_values_do_not_produce_nonfinite_json():
    k = key(G, state="used")
    result = summarize(
        [row(0, {k: 1}), row(10, {k: float("nan")}), row(20, {k: 3})], 0, 20
    )
    assert result["series"][0]["intervals"] == 0
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("name", [F + "_sum", F + "_count", "atom:preemptions_total"])
def test_negative_counters_are_invalid_but_negative_gauges_are_allowed(name):
    k = key(name)
    result = summarize([row(0, {k: -2}), row(10, {k: 2})], 0, 10)
    assert result["series"][0]["status"] == "not measured"
    assert result["series"][0]["delta"] is None
    assert result["diagnostics"]["invalid_metric_values"] == 1
    result = summarize(
        [row(0, {"g": -2}), row(10, {"g": 2})],
        0,
        10,
        patterns=["g"],
        kinds={"g": "gauge"},
    )
    assert result["series"][0]["time_weighted_mean"] == -2


def test_missing_defaults_and_unknown_metrics_are_explicit():
    result = summarize(
        [row(0, {"x": 1}), row(10, {"x": 5})], 0, 10, patterns=["x", "absent"]
    )
    assert result["series"][0]["status"] == "untyped"
    assert "delta" not in result["series"][0]
    assert result["missing_exact_metrics"] == ["absent"]


@pytest.mark.parametrize("window", [(10, 0), (10, 10), (0, float("nan"))])
def test_invalid_window_fails(window):
    with pytest.raises(ValueError):
        summarize([], *window)


def test_saved_gzip_plain_duplicates_and_cli(tmp_path, capsys):
    run = tmp_path / "run" / "host"
    telemetry = run / "telemetry"
    telemetry.mkdir(parents=True)
    (run / "run.json").write_text(
        json.dumps({"schema": RUN_SCHEMA, "nodes": [], "hosts": []})
    )
    (telemetry / "targets.json").write_text(
        json.dumps({"d": {"kind": "atom", "role": "decode"}})
    )
    k = key(G, state="used")
    lines = "".join(json.dumps(row(t, {k: t})) + "\n" for t in (0, 10, 20))
    with gzip.open(telemetry / "scrape.jsonl.gz", "wt") as stream:
        stream.write(lines)
    (telemetry / "scrape.jsonl").write_text(lines + "{bad\n")
    result = analyze(run.parent, 0, 20)
    assert result["series"][0]["time_weighted_mean"] == 5
    assert result["targets"]["d"]["metadata"]["role"] == "decode"
    assert (
        result["diagnostics"]["duplicate_records"] == 3
        and len(result["malformed_json_lines"]) == 1
    )
    assert "complete labels" in render(result)
    assert "Malformed JSON lines total 1" in render(result)
    assert main([str(run), "--window-from", "0", "--window-to", "20", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["series"][0]["labels"]["dp_rank"] == "0"
    from hostview import cli

    assert (
        cli.main(
            [
                "metrics-summary",
                str(run),
                "--window-from",
                "0",
                "--window-to",
                "20",
                "--json",
            ]
        )
        == 0
    )
    assert (
        json.loads(capsys.readouterr().out)["schema"]
        == "atom.sysprof.metrics-summary/1"
    )

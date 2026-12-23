"""Native histogram components must share identity, counters and scrape support."""

import gzip
import json

import pytest
from hostview.native_histograms import FAMILIES, analyze, main, summarize
from hostview.runsrc import RUN_SCHEMA

F = FAMILIES[2]
BOUNDS = [100, 100_000, 1_000_000, "+Inf"]


def key(family, suffix, labels=None, bound=None):
    labels = dict(labels or {})
    if bound is not None:
        labels["le"] = str(bound)
    return (
        family
        + "_"
        + suffix
        + (
            "{" + ",".join(f'{k}="{v}"' for k, v in labels.items()) + "}"
            if labels
            else ""
        )
    )


def values(counts=(0, 0, 0, 0), total=0, *, family=F, labels=None, static=False):
    labels = (
        labels
        if labels is not None
        else {"client_mode": "real", "rpc_name": "BatchPutStart"}
    )
    result = {
        key(family, "bucket", labels, bound): n for bound, n in zip(BOUNDS, counts)
    }
    result[key(family, "sum", {} if static else labels)] = total
    result[key(family, "count", {} if static else labels)] = counts[-1]
    return result


def row(t, m=None, target="p0", **kwargs):
    return {"t": t, "target": target, "m": m or {}, **kwargs}


def one(records, **kwargs):
    return summarize(records, 0, 20, **kwargs)["histograms"][0]


def test_joint_histogram_counts_tails_and_quantile_bounds():
    got = one([row(0, values()), row(20, values((50, 90, 99, 100), 2_000_000))])
    assert got["count_delta"] == 100 and got["sum_delta_us"] == 2_000_000
    assert got["mean_us"] == 20_000 and got["covered_interval_s"] == 20
    assert got["quantile_bounds"]["0.5"] == {
        "lower_us": 0,
        "upper_us": 100,
        "lower_inclusive": True,
        "upper_inclusive": True,
        "overflow": False,
    }
    assert got["quantile_bounds"]["0.99"]["lower_us"] == 100_000
    assert got["quantile_bounds"]["0.99"]["upper_us"] == 1_000_000
    assert [tail["count"] for tail in got["tails"]] == [10, 1]


def test_overflow_is_a_lower_bound_with_no_finite_upper_bound():
    got = one([row(0, values()), row(20, values((0, 0, 0, 10), 30_000_000))])
    assert got["quantile_bounds"]["0.99"]["overflow"]
    assert got["quantile_bounds"]["0.99"]["lower_us"] == 1_000_000
    assert got["quantile_bounds"]["0.99"]["upper_us"] is None
    json.dumps(got, allow_nan=False)


def test_targets_and_complete_rpc_labels_stay_separate():
    records = []
    for target in ("p0", "p1"):
        for t in (0, 20):
            m = {}
            for rpc, n in [("BatchPutStart", 2), ("BatchPutEnd", 3)]:
                m.update(
                    values(
                        (0, 0, t * n, t * n),
                        t * n * 500_000,
                        labels={"client_mode": "real", "rpc_name": rpc},
                    )
                )
            records.append(row(t, m, target))
    got = summarize(records, 0, 20)["histograms"]
    assert len(got) == 4
    assert {item["target"] for item in got} == {"p0", "p1"}
    assert {item["count_delta"] for item in got} == {40, 60}


@pytest.mark.parametrize("mode", [None, "fake", "real"])
def test_static_exporter_label_adapter_is_explicit(mode):
    args = {"family": FAMILIES[0], "labels": {"client_mode": "real"}, "static": True}
    records = [row(0, values(**args)), row(20, values((0, 4, 5, 5), 500_000, **args))]
    got = summarize(records, 0, 20, static_client_mode=mode)["histograms"]
    if mode == "real":
        assert len(got) == 1 and got[0]["count_delta"] == 5
        assert got[0]["static_label_adapter"] == "real"
    else:
        assert len(got) == 2 and all(item["status"] == "not measured" for item in got)


def test_static_adapter_rejects_ambiguous_extra_client_population():
    records = []
    for t in (0, 20):
        m = values(
            (0, t, t, t),
            t * 1000,
            family=FAMILIES[0],
            labels={"client_mode": "real"},
            static=True,
        )
        m[key(FAMILIES[0], "bucket", {"client_mode": "fake"}, "+Inf")] = 0
        records.append(row(t, m))
    got = summarize(records, 0, 20, static_client_mode="real")["histograms"]
    assert got[0]["rejected_intervals"] == {"static_label_ambiguity": 1}
    assert got[0]["status"] == "not measured"


def test_adapter_does_not_remove_dynamic_rpc_labels():
    a = values()
    b = values((0, 0, 1, 1), 200_000)
    got = one([row(0, a), row(20, b)], static_client_mode="real")
    assert got["labels"] == {"client_mode": "real", "rpc_name": "BatchPutStart"}
    assert got["static_label_adapter"] is None


@pytest.mark.parametrize(
    "defect,reason",
    [
        ("missing", "missing_components"),
        ("infinite", "infinite_bucket_count_mismatch"),
        ("bucket_order", "nonmonotonic_buckets"),
        ("fraction", "noninteger_counts"),
        ("nan", "invalid_values"),
        ("negative", "invalid_values"),
        ("sum_only", "sum_increased_without_count"),
    ],
)
def test_invalid_components_reject_joint_intervals(defect, reason):
    a = values((0, 1, 2, 2), 300_000)
    b = values((0, 2, 4, 4), 600_000)
    labels = {"client_mode": "real", "rpc_name": "BatchPutStart"}
    if defect == "missing":
        b.pop(key(F, "sum", labels))
    if defect == "infinite":
        b[key(F, "count", labels)] = 5
    if defect == "bucket_order":
        b[key(F, "bucket", labels, 100)] = 3
    if defect == "fraction":
        b[key(F, "bucket", labels, 100)] = 0.5
    if defect == "nan":
        b[key(F, "sum", labels)] = float("nan")
    if defect == "negative":
        b[key(F, "sum", labels)] = -1
    if defect == "sum_only":
        b = values((0, 1, 2, 2), 600_000)
    got = one([row(0, a), row(20, b)])
    assert got["rejected_intervals"] == {reason: 1}
    assert got["status"] == "not measured" and got["count_delta"] is None
    json.dumps(got, allow_nan=False)


def test_counter_reset_and_nonmonotonic_delta_are_rejected():
    got = one([row(0, values((0, 2, 2, 2), 1000)), row(20, values((0, 1, 1, 1), 500))])
    assert got["rejected_intervals"] == {"counter_decrease": 1}
    got = one(
        [
            row(0, values((0, 0, 5, 5), 750_000)),
            row(20, values((0, 4, 6, 6), 1_000_000)),
        ]
    )
    assert got["rejected_intervals"] == {"nonmonotonic_bucket_deltas": 1}


def test_missing_failed_scrape_and_window_edges_are_not_bridged():
    records = [row(t, values((0, t, t, t), t * 1000)) for t in (-1, 0, 5, 15, 20, 21)]
    records += [row(10, error="timeout")]
    got = one(records)
    assert got["interval_bounds"] == [[0, 5], [15, 20]]
    assert got["count_delta"] == 10 and got["covered_interval_s"] == 10
    assert got["rejected_intervals"] == {"failed_scrape": 2}


def test_conflicting_duplicates_and_component_aliases_reject_intervals():
    a, b = values(), values((0, 1, 1, 1), 1000)
    records = [row(0, a), row(0, a), row(20, b), row(20, values((0, 2, 2, 2), 2000))]
    got = summarize(records, 0, 20)
    assert got["histograms"][0]["status"] == "not measured"
    assert got["diagnostics"]["duplicate_records"] == 2
    b[
        'mooncake_client_rpc_latency_bucket{le="100.0",rpc_name="BatchPutStart",client_mode="real"}'
    ] = 0
    got = summarize([row(0, a), row(20, b)], 0, 20)
    assert got["histograms"][0]["status"] == "not measured"
    assert got["diagnostics"]["duplicate_components"] == 1


def test_no_events_have_zero_count_and_no_latency_or_fraction():
    got = one([row(0, values()), row(20, values())])
    assert got["status"] == "measured" and got["count_delta"] == 0
    assert got["mean_us"] is None
    assert all(value is None for value in got["quantile_bounds"].values())
    assert got["tails"][0]["count"] == 0 and got["tails"][0]["fraction"] is None


@pytest.mark.parametrize("window", [(1, 0), (0, 0), (0, float("inf"))])
def test_invalid_window(window):
    with pytest.raises(ValueError):
        summarize([], *window)


def test_gzip_run_cli_and_input_diagnostics(tmp_path, capsys):
    run = tmp_path / "run" / "host"
    telemetry = run / "telemetry"
    telemetry.mkdir(parents=True)
    (run / "run.json").write_text(
        json.dumps({"schema": RUN_SCHEMA, "nodes": [], "hosts": []})
    )
    (telemetry / "targets.json").write_text("{}")
    text = "".join(
        json.dumps(row(t, values((0, t, t, t), t * 1000))) + "\n" for t in (0, 10, 20)
    )
    with gzip.open(telemetry / "scrape.jsonl.gz", "wt") as stream:
        stream.write(text)
    (telemetry / "scrape.jsonl").write_text(text + "{bad\n")
    got = analyze(run.parent, 0, 20)
    assert got["histograms"][0]["count_delta"] == 20
    assert got["diagnostics"]["duplicate_records"] == 3
    assert len(got["malformed_json_lines"]) == 1
    assert main([str(run.parent), "--window-from", "0", "--window-to", "20"]) == 0
    assert (
        json.loads(capsys.readouterr().out)["schema"]
        == "atom.sysprof.native-histograms/1"
    )
    from hostview import cli

    assert (
        cli.main(
            [
                "native-histograms",
                str(run.parent),
                "--window-from",
                "0",
                "--window-to",
                "20",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["histograms"][0]["count_delta"] == 20


def test_missing_infinite_bucket_is_explicit():
    records = []
    for t in (0, 20):
        m = values((0, t, t, t), t * 1000)
        m.pop(
            key(
                F,
                "bucket",
                {"client_mode": "real", "rpc_name": "BatchPutStart"},
                "+Inf",
            )
        )
        records.append(row(t, m))
    got = one(records)
    assert got["rejected_intervals"] == {"missing_infinite_bucket": 1}


def test_absent_threshold_cannot_be_estimated_from_neighboring_buckets():
    records = []
    for t in (0, 20):
        m = values((0, t, t, t), t * 1000)
        m.pop(
            key(
                F,
                "bucket",
                {"client_mode": "real", "rpc_name": "BatchPutStart"},
                100_000,
            )
        )
        records.append(row(t, m))
    got = one(records)
    assert got["status"] == "measured"
    assert got["tails"][0]["count"] is None
    assert got["tails"][1]["count"] == 0


@pytest.mark.parametrize("counts,total", [((0, 0, 0, 1), 1), ((1, 1, 1, 1), 1_000_000)])
def test_impossible_endpoint_sum_is_rejected(counts, total):
    got = one([row(0, values()), row(20, values(counts, total))])
    assert got["rejected_intervals"] == {"sum_outside_bucket_bounds": 1}
    assert got["mean_us"] is None


def test_impossible_delta_sum_between_plausible_endpoints_is_rejected():
    # Both endpoint means fit their cumulative buckets. The new observation
    # is >1s but the sum only increases by one microsecond.
    got = one(
        [
            row(0, values((0, 10, 10, 10), 100_000)),
            row(20, values((0, 10, 10, 11), 1_100_001)),
        ]
    )
    assert got["status"] == "measured"
    got = one(
        [
            row(0, values((0, 10, 10, 10), 999_999)),
            row(20, values((0, 10, 10, 11), 1_000_001)),
        ]
    )
    # The second endpoint must itself include 10 observations >100us and
    # one >1s, so use an endpoint total comfortably above that lower bound.
    assert got["status"] == "not measured"
    got = one(
        [
            row(0, values((0, 10, 10, 10), 999_999)),
            row(20, values((0, 10, 10, 11), 1_002_000)),
        ]
    )
    assert got["rejected_intervals"] == {"sum_delta_outside_bucket_bounds": 1}


def test_sum_near_bucket_boundary_allows_serialization_roundoff():
    got = one([row(0, values()), row(20, values((1, 1, 1, 1), 100 + 1e-8))])
    assert got["status"] == "measured"

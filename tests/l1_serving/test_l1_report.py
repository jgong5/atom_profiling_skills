import gzip
import json
import statistics

import pytest

import l1_report
import l1_timeline

T0 = 1_788_854_400.0
ROUNDS = 19  # one scrape every 10 s over 180 s
GRID = [T0 + 5 * i for i in range(37)]  # every 5 s from the first record to the last
B_TTFT = (("0.1", 0), ("0.5", 10), ("+Inf", 10))  # per round: p50 300 ms, p90 460 ms
B_ITL = (("0.005", 0), ("0.02", 100), ("+Inf", 100))  # per round: p90 18.5 ms
TARGETS = {"prefill": {"url": "http://10.0.0.1:8010/metrics", "kind": "atom", "role": "prefill"},
           "decode": {"url": "http://10.0.0.2:8020/metrics", "kind": "atom", "role": "decode"},
           "router": {"url": "http://10.0.0.1:29000/metrics", "kind": "router", "role": "router"}}


def hist(name, c, count, total, buckets=(), labels=""):
    """A histogram's series after `c` rounds of `count` observations summing to `total` s each."""
    def key(suffix, extra=""):
        inner = ",".join(x for x in (extra, labels) if x)
        return f"{name}_{suffix}" + (f"{{{inner}}}" if inner else "")
    return {key("sum"): c * total, key("count"): c * count,
            **{key("bucket", f'le="{le}"'): c * per for le, per in buckets}}


def prefill(k):
    c = k + 1
    return {**hist("atom:time_to_first_token_seconds", c, 10, 2.5, B_TTFT, 'streaming="false"'),
            **hist("atom:time_to_first_token_seconds", c, 1, 9.0, B_TTFT, 'streaming="true"'),
            **hist("atom:request_queue_time_seconds", c, 10, 0.3),
            **hist("atom:prefill_request_gpu_forward_seconds", c, 10, 1.0),
            **hist("atom:gpu_forward_seconds", c, 10, 0.5),
            'atom:scheduler_requests{state="running"}': 3, 'atom:scheduler_requests{state="waiting"}': k,
            'atom:scheduler_requests{state="waiting_kv"}': 0,
            **{f'atom:scheduler_kv_cache_blocks{{state="{s}"}}': v
               for s, v in (("used", 40), ("evictable", 35), ("vacant", 25), ("total", 100))},
            "atom:prefix_cache_cached_tokens_total": 50 * c, "atom:prefix_cache_offload_tokens_total": 20 * c,
            "atom:prefix_cache_full_tokens_total": 100 * c}


def decode(k):
    c = k + 1 if k < 10 else k - 9  # the server restarts after round 9: its counters start again
    ttft = 0.7 if k < 10 else 0.5  # and its TTFT drops from 70 ms to 50 ms
    return {**hist("atom:time_to_first_token_seconds", c, 10, ttft, (), 'streaming="true"'),
            **hist("atom:inter_token_latency_seconds", c, 100, 1.0, B_ITL),
            **hist("atom:pd_kv_transfer_seconds", c, 10, 0.4),
            **hist("atom:gpu_forward_seconds", c, 100, 0.4),
            **hist("atom:decode_batch_size", c, 100, 3200)}


def router(k):
    return {**hist("mesh_router_ttft_seconds", k + 1, 10, 4.0, (), 'router_type="http",backend_type="pd"'),
            **hist("mesh_router_ttft_seconds", k + 1, 10, 50.0, (), 'router_type="grpc",backend_type="pd"')}


def make_run(tmp_path, targets=TARGETS, series=None):
    """A run dir whose host/telemetry holds the scrape: gzip records, then a scrape.jsonl ending in a torn line."""
    series = series or {"prefill": prefill, "decode": decode, "router": router}
    tel = tmp_path / "run" / "host" / "telemetry"
    tel.mkdir(parents=True)
    (tel / "targets.json").write_text(json.dumps(targets))
    lines = []
    for k in range(ROUNDS):
        for name, fn in series.items():
            rec = ({"t": T0 + 10 * k, "target": name, "error": "URLError: refused"} if (name, k) == ("decode", 5)
                   else {"t": T0 + 10 * k, "target": name, "m": fn(k), "t_fetch_ms": 1.0, "node": "P"})
            lines.append(json.dumps(rec) + "\n")
    cut = len(lines) - 6
    with gzip.open(tel / "scrape.jsonl.gz", "wt") as f:
        f.writelines(lines[:cut])
    (tel / "scrape.jsonl").write_text("".join(lines[cut:]) + '{"t": 1788854590, "target": "pre')
    return tel.parents[1]


def values(series, start=2):
    """The points' values, after checking they sit on the grid from its `start`th point."""
    assert [t for t, _ in series] == GRID[start:]
    return [v for _, v in series]


def test_scrape_report_passes_validate_data_and_l1_timeline_reads_it(tmp_path):
    run = make_run(tmp_path)
    assert l1_report.main([str(run)]) == 0
    data = json.loads((run / "inputs" / "report-data.json").read_text())
    l1_report.load_exporter().validate_data(data)
    meta = data["meta"]
    assert (meta["step"], meta["window"], meta["kind"], meta["start"], meta["end"]) == (5, 60, "scrape", T0, T0 + 180)
    p = {x["id"]: x for x in data["panels"]}
    n = len(GRID) - 2  # a window needs two samples for an increase

    # Histogram means and quantiles from increases, the selector's labels picking the series.
    assert values(p["prefill_ttft"]["series"]["mean"]) == pytest.approx([250] * n)
    assert values(p["prefill_ttft"]["series"]["p50"]) == pytest.approx([300] * n)
    assert values(p["prefill_ttft"]["series"]["p90"]) == pytest.approx([460] * n)
    assert values(p["decode_itl"]["series"]["p90"]) == pytest.approx([18.5] * n)
    assert values(p["mesh_ttft"]["series"]["mean"]) == pytest.approx([400] * n)
    assert values(p["decode_batch_size"]["series"]["mean"]) == pytest.approx([32] * n)
    # A counter reset counts from zero: across the decode restart each mean lies between the two regimes.
    decode_ttft = values(p["decode_ttft"]["series"]["mean"])
    assert decode_ttft[:9] == pytest.approx([70] * 9) and decode_ttft[-9:] == pytest.approx([50] * 9)
    assert all(50 - 1e-9 <= v <= 70 + 1e-9 for v in decode_ttft)
    # States are the last sample, so they have a point from the first record on.
    assert values(p["prefill_queues"]["series"]["waiting"], 0) == [(t - T0) // 10 for t in GRID]
    assert values(p["prefill_kv_blocks"]["series"]["used"], 0) == pytest.approx([40] * len(GRID))
    cache = p["prefill_cache_hit"]["series"]
    assert [values(cache[s])[-1] for s in ("reuse", "gpu", "lmcache")] == pytest.approx([70, 50, 20])

    # Instances are the targets' addresses; the router's panel has none.
    assert values(p["prefill_ttft"]["instances"]["10.0.0.1:8010"]["series"]["mean"]) == pytest.approx([250] * n)
    assert p["mesh_ttft"]["instances"] == {}
    assert {"role": "decode", "instance": "10.0.0.2:8020"} in meta["instances"]

    # What the scrape cannot give: empty points and one note each.
    assert p["decode_gpu_forward"]["series"]["p90"] == [] and p["prefill_request_tokens"]["series"]["mean"] == []
    assert p["decode_gpu_forward"]["instances"]["10.0.0.2:8020"]["series"]["p90"] == []
    no_buckets = [x for x in meta["notes"] if x.startswith("decode_gpu_forward p90:")]
    assert no_buckets == ["decode_gpu_forward p90: atom:gpu_forward_seconds has no buckets in the scrape, "
                          "so its quantiles are not measured"]
    assert ("prefill_request_tokens mean: atom:prefill_request_tokens_sum, atom:prefill_request_tokens_count "
            "absent from the scrape") in meta["notes"]
    assert not any(x.startswith(("prefill_ttft", "decode_itl mean", "decode_itl p90")) for x in meta["notes"])

    e2e, verdict = l1_timeline.breakdown(data)
    assert e2e["ttft_ms"] == pytest.approx(400) and e2e["itl_ms"] == pytest.approx(10)
    assert e2e["ttft_split_ms"]["routing"] == pytest.approx(400 - statistics.fmean(decode_ttft) - 250)
    assert e2e["ttft_split_ms"]["kv_transfer_wait"] == pytest.approx(40)
    assert verdict["verdict"] == "outside" and verdict["itl_forward_share"] == pytest.approx(0.4)
    assert [(r["batch_size"], r["itl_p90_ms"]) for r in e2e["itl_vs_batch"]] == [(32, pytest.approx(18.5))]
    handoff = l1_timeline.l2_handoff(data)
    assert (handoff["instance"], handoff["baseline_forward_ms"]) == ("10.0.0.2:8020", pytest.approx(4))
    names = {e["name"] for e in l1_timeline.counter_events(data)}
    assert {"decode_itl [10.0.0.2:8020] (ms)", "mesh_ttft [all] (ms)"} <= names


def test_a_standalone_target_takes_the_standalone_panels(tmp_path):
    run = make_run(tmp_path, {"api": {**TARGETS["prefill"], "role": "standalone"}}, {"api": prefill})
    data = l1_report.report(run)
    p = {x["id"]: x for x in data["panels"]}
    assert "mesh_ttft" not in p
    assert values(p["api_ttft"]["series"]["mean"]) == pytest.approx([9000] * (len(GRID) - 2))  # streaming="true"


def test_a_cache_tier_missing_on_one_target_gives_that_tier_no_value(tmp_path):
    no_offload = lambda k: {key: v for key, v in prefill(k).items() if "offload" not in key}  # noqa: E731
    targets = {"prefill": TARGETS["prefill"], "prefill2": {**TARGETS["prefill"], "url": "http://10.0.0.3:8010/metrics"}}
    data = l1_report.report(make_run(tmp_path, targets, {"prefill": prefill, "prefill2": no_offload}))
    panel = {x["id"]: x for x in data["panels"]}["prefill_cache_hit"]
    assert panel["series"]["reuse"] == panel["series"]["lmcache"] == []
    assert values(panel["series"]["gpu"])[-1] == pytest.approx(50)
    alone = panel["instances"]["10.0.0.3:8010"]["series"]
    assert alone["lmcache"] == [] and values(alone["gpu"])[-1] == pytest.approx(50)


def test_a_selector_with_a_negative_matcher_is_refused(tmp_path, monkeypatch):
    er = l1_report.load_exporter()
    panels_for = er.panels_for

    def negated(mode):
        panels = panels_for(mode)
        panels[0]["selector"] += ',streaming!="true"'
        return panels

    monkeypatch.setattr(er, "panels_for", negated)
    first = panels_for("pd")[0]["id"]
    with pytest.raises(ValueError, match=f"^{first}: selector .*streaming!="):
        l1_report.report(make_run(tmp_path))

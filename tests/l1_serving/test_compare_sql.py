# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The SQL views, the card and the engine rows on a synthetic trace with ATOM main's series only (ROCm/ATOM#4369
absent) and with its families: every absent input reads its status, never a silent 0, 'no collapse' or
'gate none'; TTFT reads the successful requests with linear percentiles; the device-busy interim is an upper bound."""

import math

import pytest

import synth_trace as st


def _linear(v: list[float], p: float) -> float:
    v = sorted(v)
    r = (len(v) - 1) * p
    lo, hi = math.floor(r), math.ceil(r)
    return v[lo] + (v[hi] - v[lo]) * (r - lo)


def _open(sp, path):
    query = sp.load("hostview.query")
    tp = query._tp(path)
    tp.query("INCLUDE PERFETTO MODULE atom.card")
    tp.query("INCLUDE PERFETTO MODULE atom.metrics")
    tp.query("INCLUDE PERFETTO MODULE atom.verdict")
    return tp, (lambda sql: query._rows(tp, sql))


@pytest.fixture
def main_run(sp, tp_bin, tmp_path):
    """ATOM main's series only, with coverage instants."""
    tp, q = _open(sp, st.build(tmp_path / "main.pftrace", coverage=st.MAIN_COVERAGE))
    try:
        yield q
    finally:
        tp.close()


@pytest.fixture
def pr_run(sp, tp_bin, tmp_path):
    """With ROCm/ATOM#4369's families (pp-stage, pd-send with two sender pools, admission, legs) and a Store."""
    tp, q = _open(sp, st.build(tmp_path / "pr.pftrace", pp_stage=True, pd_send=True, gate=True, pools=2, store=True))
    try:
        yield q
    finally:
        tp.close()


def _card(q) -> dict[tuple[str, str], dict]:
    return {(r["section"], r["item"]): r for r in q("SELECT * FROM atom_card")}


def test_ttft_reads_successful_requests_with_linear_percentiles(main_run):
    s = main_run("SELECT * FROM atom_request_summary")[0]
    ok = [st.ttft_ms(i) / 1000 for i in range(30) if i not in st.ERRORS]
    assert (s["requests"], s["errors"]) == (27, 3)
    assert s["ttft_p50_s"] == pytest.approx(_linear(ok, 0.5), rel=1e-9)
    assert s["ttft_p90_s"] == pytest.approx(_linear(ok, 0.9), rel=1e-9)
    assert s["ttft_p90_s"] != pytest.approx(sorted(ok)[math.ceil(0.9 * len(ok)) - 1])  # not the nearest rank
    card = _card(main_run)
    assert card[("run", "requests / span")]["note"].endswith("; 3 failed (not in TTFT, req/s or tokens)")
    assert "linear percentiles" in card[("run", "TTFT p50 / p90")]["note"]
    m = {r["metric"]: r["value"] for r in main_run("SELECT metric, value FROM atom_metrics WHERE section = 'run'")}
    assert m["errors (client records)"] == 3 and m["requests"] == 27 and m["event kv_receive_failed"] == 2
    assert "tok/s/GPU (AIPerf records, InferenceX method)" in m and not any("(kit)" in k for k in m)


def test_card_lists_what_was_not_measured(main_run):
    rows = main_run("SELECT item, value, note FROM atom_card WHERE section = 'not measured' ORDER BY ord")
    by = {r["item"]: r for r in rows}
    assert by["pp-stage (prefill)"]["value"] == "M-PR"
    assert by["pp-stage (prefill)"]["note"] == st.MAIN_COVERAGE["pp-stage prefill"]
    assert by["gc-pause (decode0, prefill)"]["note"].startswith("not measured: needs atom:gc_pause_seconds")
    assert by["device timer (decode0)"]["value"] == "M-DT"
    assert rows[-1]["item"] == "store lookups (prefill)" and rows[-1]["value"] == "M-NA"  # not applicable last
    assert not any(r["item"].startswith(("records", "scrape")) for r in rows)  # present entries are not listed


def test_no_silent_zero_without_the_pr(main_run):
    card = _card(main_run)
    p = card[("AgentX handoff", "producer computed tok/s")]["note"]
    assert "starved not measured (M-PR pp-stage" in p and "starved 0.00" not in p
    assert "Store not measured" in p
    held = card[("AgentX handoff", "producer KV held by finished requests")]
    assert "kv_blocks gate closed not measured" in held["value"] and "send leg not measured" in held["note"]
    assert card[("AgentX handoff", "pd-send stage 0 utilization / queue")]["value"] == "not measured"
    for key, fam in ((("admission gates (closed time)", "gates"), "prefill-admission"),
                     (("deferred free (engine metrics)", "finished requests still holding blocks, by leg"), "deferred-free"),
                     (("GC pauses (engine metrics)", "engine processes"), "gc-pause")):
        assert card[key]["value"] == "not measured"
        assert card[key]["note"].startswith(st.MAIN_COVERAGE[f"{fam} prefill"])
    pd = card[("P->D send", "queue / write per send")]  # no tracepoints either: both inputs named, then the family's
    assert pd["value"] == "not measured" and pd["note"] == (
        "not measured: needs ROCm/ATOM#4348 tracepoints or ROCm/ATOM#4369 pd_send_phase_seconds; "
        + st.MAIN_COVERAGE["pd-send-phase prefill"])


def test_collapse_detector_is_not_judged_without_the_queue_leg(main_run):
    legs = {r["leg"]: r for r in main_run("SELECT * FROM atom_agentx_collapse_legs")}
    assert legs["in-flight"]["measured"] > 0 and legs["decode prefix hit"]["measured"] > 0
    assert legs["pd-send queue"]["measured"] == 0
    assert legs["pd-send queue"]["status"] == "pd-send queue leg " + st.MAIN_COVERAGE["pd-send-phase prefill"]
    s = main_run("SELECT * FROM atom_agentx_collapse_status")[0]
    assert s["state"] == "not judged"
    # three-valued: the measured hit leg does not hold (hit 0.75), so no minute is wrong way, whatever the queue
    m = main_run("SELECT count(*) AS n, sum(wrong_way = 0) AS no, sum(queue_up IS NULL) AS q FROM atom_agentx_collapse_minute")
    assert m[0]["n"] == s["minutes"] == m[0]["no"] == m[0]["q"] and s["minutes_not_judged"] == 0
    row = _card(main_run)[("AgentX handoff", "collapse detector")]
    assert row["value"].startswith("not judged: pd-send queue leg not measured: needs atom:pd_send_phase_seconds")
    unmeasured = {r["signal"] for r in main_run("SELECT signal FROM atom_agentx_chain_unmeasured")}
    assert {"kv_blocks gate closed", "pd-send queue ms (worst stage)", "pd-send stage 0 utilization"} <= unmeasured
    assert "decode prefix hit" not in unmeasured


def test_a_collapse_leg_names_its_own_coverage_entry(sp, tp_bin, tmp_path):
    """The decode prefix leg reads the decode servers' scrapes, never another target's (a router down)."""
    router = "not measured: no /metrics scrape of router (target down 60 of 60 rounds)"
    dec = "not measured: no /metrics scrape of decode0 (target down 60 of 60 rounds)"
    snap = (["python3", "-m", "atom.entrypoints.openai_server"], {})
    for name, cov, want in (
            ("router", {"scrape router": router}, "not measured: no decode prompt / prefix-cached token series "
                                                  "(atom:prompt_tokens_total, atom:prefix_cache_cached_tokens_total)"),
            ("decode", {"scrape router": router, "scrape decode0": dec}, dec)):
        tp, q = _open(sp, st.build(tmp_path / f"{name}.pftrace", coverage={**st.MAIN_COVERAGE, **cov}, prefix_cached=False,
                                   launches={"prefill": snap, "decode0": snap}))
        try:
            legs = {r["leg"]: r for r in q("SELECT * FROM atom_agentx_collapse_legs")}
            assert legs["decode prefix hit"]["measured"] == 0
            assert legs["decode prefix hit"]["status"] == f"decode prefix hit leg {want}", name
        finally:
            tp.close()


def test_collapse_detector_judges_with_every_leg(pr_run):
    s = pr_run("SELECT * FROM atom_agentx_collapse_status")[0]
    assert s["state"] == "no collapse" and s["why"] is None
    assert _card(pr_run)[("AgentX handoff", "collapse detector")]["value"].startswith("no collapse")


def test_feed_intervals_stand_on_the_scheduler_without_pp_stage(main_run):
    feed = main_run("SELECT * FROM atom_v_feed_iv")
    assert len(feed) >= st.WIN_S // 10 - 2 and all(r["tok_per_s"] == 8000.0 for r in feed)
    assert main_run("SELECT count(*) AS n FROM atom_v_stage_iv")[0]["n"] == 0
    segs = {r["seg_ledger"] for r in main_run("SELECT seg_ledger FROM atom_v_feed_seg")}
    assert segs == {"gate unmeasured"}  # never 'gate none' without a gate source


def test_gate_seconds_from_the_metric_delta(pr_run):
    g = pr_run("SELECT gate, secs FROM atom_v_gate_summary ORDER BY ts LIMIT 3")
    assert {r["gate"] for r in g} == {"kv_blocks"} and all(r["secs"] == pytest.approx(4.0) for r in g)
    segs = {r["seg_ledger"] for r in pr_run("SELECT seg_ledger FROM atom_v_feed_seg")}
    assert segs == {"gate kv_blocks"}
    assert pr_run("SELECT count(*) AS n FROM atom_v_stage_iv")[0]["n"] > 0


def test_device_busy_interim_is_an_upper_bound(main_run):
    s = main_run("SELECT * FROM atom_pp_stage")[0]
    assert s["compute"] is None and s["busy"] is None and s["busy_upper"] == pytest.approx(0.7)
    b = main_run("SELECT * FROM atom_v_stage_busy_iv")
    assert b and all(r["busy_upper"] == pytest.approx(0.7) for r in b)
    card = _card(main_run)
    row = card[("producer PP stage", "stage 0")]
    assert row["value"].startswith("device busy 0.700 (compute + upstream wait: an upper bound of compute)")
    assert row["note"].startswith("compute, upstream wait and the host parts: " + st.MAIN_COVERAGE["pp-stage prefill"])
    assert not [k for k in card if k[1] == "busy is not compute"]  # finding 10 needs the split
    eng = {r["metric"]: r for r in main_run("SELECT * FROM atom_metrics_engine WHERE scope = 'P'")}
    assert eng["producer GPU us/token, busiest stage (engine computed tokens)"]["value"] is None
    assert eng["producer GPU us/token, busiest stage (engine computed tokens)"]["absent"] == "atom:pp_stage_seconds_total"
    assert eng["producer computed tok/s"]["value"] == pytest.approx(8000.0)


def test_pd_send_utilization_is_over_its_sender_pools(pr_run):
    s = pr_run("SELECT * FROM atom_agentx_pdsend_stage WHERE stage = 0")[0]
    assert s["util"] == pytest.approx((0.4 + 0.4 + 4.0) / (16 * 2))
    assert pr_run("SELECT pd0_util FROM atom_agentx_summary")[0]["pd0_util"] == pytest.approx(s["util"])


def test_nics_and_gpus_per_node(main_run):
    m = {(r["section"], r["metric"], r["scope"]): r["value"] for r in main_run("SELECT * FROM atom_metrics")}
    assert m[("node", "NIC rx GB/s (all NICs)", "D0")] == pytest.approx(2.0)  # a NIC not named rdma*
    rps = m[("run", "req/s (client)", "run")]
    assert m[("P->D transfer", "P->D GB/request (decode NIC rx / client req/s)", "run")] == pytest.approx(2.0 / rps)
    assert main_run("SELECT d_rx_gbs FROM atom_agentx_summary")[0]["d_rx_gbs"] == pytest.approx(2.0)  # not the host's
    gpus = main_run("SELECT node, gpu FROM atom_v_gpu_busy")
    assert gpus == [{"node": "D0-h2", "gpu": "0000:85:00.0"}]  # the host-level GPU is no node's


def test_gc_from_spans_beside_the_engine_metric(main_run):
    g = main_run("SELECT * FROM atom_gc_pause")
    assert [r["source"] for r in g] == ["spans"]
    w = st.WIN_S
    assert g[0]["share"] == pytest.approx((90 * 0.003 + 10 * 0.030) / w, rel=1e-6)
    assert g[0]["gen2_per_s"] == pytest.approx(10 / w) and g[0]["gen0_per_s"] == pytest.approx(90 / w)
    sec = {r["section"] for r in main_run("SELECT section FROM atom_metrics WHERE section GLOB 'GC*'")}
    assert sec == {"GC (spans)"}
    card = _card(main_run)
    assert card[("GC pauses (spans)", "EngineCore_PP0 (head)")]["value"].startswith("0.10% of the window in GC")
    assert "from spans: see GC pauses (spans)" in card[("GC pauses (engine metrics)", "engine processes")]["note"]


def test_decode_steps_source_on_the_card(main_run):
    row = [r for r in main_run("SELECT * FROM atom_card WHERE section = 'decode'")][0]
    assert row["note"].endswith("; forward not measured (no atom:gpu_forward_seconds: device timer off); steps: "
                                + st.STAND_IN)


# -- absent inputs on the card and in the metrics: a status, never printf's 0 -----------------------------
def _built(sp, tmp_path, name: str, **kw):
    """A synthetic trace with options, opened: (tp, query)."""
    return _open(sp, st.build(tmp_path / f"{name}.pftrace", **kw))


def test_card_number_helper_reads_null_as_na(main_run):
    r = main_run("SELECT _atom_card_num(NULL, '%.0f') AS a, _atom_card_num(12.4, '%.0f') AS b")[0]
    assert (r["a"], r["b"]) == ("n/a", "12")


def test_decode_seats_without_waiting_kv_or_transfer(main_run):
    row = _card(main_run)[("AgentX handoff", "decode seats")]["value"]
    assert row.startswith("running 30 + waiting for KV not measured (no atom:scheduler_requests{state=waiting_kv})")
    assert "KV transfer not measured (no atom:pd_kv_transfer_seconds)" in row
    assert "waiting for KV 0" not in row and "KV transfer 0.0 s" not in row


def test_stage_parts_absent_read_not_measured(sp, tp_bin, tmp_path, pr_run):
    tp, q = _built(sp, tmp_path, "noup", pp_stage=True, upstream_wait=False)
    try:
        card = _card(q)
    finally:
        tp.close()
    row, a = card[("producer PP stage", "stage 0")], card[("capacity", "compute-bound rate A")]
    assert "measured / A = its F (R upstream wait and X other not measured: no upstream-wait part)" in a["note"]
    assert "R 0.100 upstream wait, X 0.300 other" in _card(pr_run)[("capacity", "compute-bound rate A")]["note"]
    assert row["value"].startswith("compute 0.600 · upstream wait not measured · idle not measured")
    assert row["note"].startswith("device busy (compute + upstream wait) not measured; prepare (incl. staging-gate wait "
                                  "for its GPU) not measured, launch not measured, send (incl. downstream wait) not measured")
    gate = _card(pr_run)[("admission gates (closed time)", "kv_blocks")]["value"]  # no stops series: not 0 stops/s
    assert gate == "closed 40.0% of the time · stops not measured (no atom:prefill_admission_stops_total)"
    full = _card(pr_run)[("producer PP stage", "stage 0")]  # the parts present: their numbers
    assert full["value"].startswith("compute 0.600 · upstream wait 0.100 · idle 0.300")
    assert full["note"].startswith("device busy (compute + upstream wait) 0.700")


def test_aiperf_total_shown_without_interactivity(sp, tp_bin, tmp_path, main_run):
    mia = "not measured: interactivity.py not found in /r (non-checkout install); AIPerf total_token_throughput shown instead"
    tp, q = _built(sp, tmp_path, "noia", interactivity=False, coverage={**st.MAIN_COVERAGE, "interactivity": mia})
    try:
        row = _card(q)[("run", "total tok/s (AIPerf)")]
    finally:
        tp.close()
    assert row["value"] == "2,000" and row["note"].endswith("not comparable with an InferenceX tok/s/GPU; " + mia)
    assert ("run", "total tok/s (AIPerf)") not in _card(main_run)  # the InferenceX result is there


def test_client_cached_share_absent_without_cached_tokens(sp, tp_bin, tmp_path, main_run):
    tp, q = _built(sp, tmp_path, "nocache", cached=False)
    try:
        m = {r["metric"] for r in q("SELECT metric FROM atom_metrics WHERE section = 'run'")}
    finally:
        tp.close()
    gone = {"prompt cached share (client)", "uncached prompt tok/s (client, ~ producer computed)",
            "uncached prompt tokens / request"}
    assert not gone & m and "prompt tok/s (client)" in m
    assert gone <= {r["metric"] for r in main_run("SELECT metric FROM atom_metrics WHERE section = 'run'")}

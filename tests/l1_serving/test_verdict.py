# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The verdict on synthetic runs (the skill-run fixture with ATOM main's metrics, or ROCm/ATOM#4369's where it says so):
every criterion keeps its row, an absent input prints its exact status and is never a pass, no deleted constant
stands in, and seats and graph sizes come from the launch facts."""

import gzip
import importlib.util
import json
import os
from pathlib import Path

import pytest

import host_fixture as sf

ROOT = Path(__file__).resolve().parents[2]
P_IDS = [f"P{i}" for i in range(1, 13)]
S_IDS = ["S2", "S3", "S4", "S5", "S6", "S7", "S8", "S10", "S11"]
D_IDS = [f"D{i}" for i in range(1, 8)]
V_IDS = ["V1", "V2", "V3", "V4"]
PR = "(ROCm/ATOM#4369 (open)); this ATOM build does not export it"
NEEDS = "not measured: needs ROCm/ATOM#4348 tracepoints or ROCm/ATOM#4369 pd_send_phase_seconds"
PP_STAGE = f"not measured: needs atom:pp_stage_seconds_total, atom:pp_stage_steps_total {PR}"
DT1 = "not measured: device timer off on decode1 (set ATOM_ENABLE_METRICS_DEVICE_TIMER=1)"
UPPER = ("F includes upstream wait: F is the device timer's busy share per stage (atom:gpu_forward_seconds, tp_rank 0: "
         f"compute + the wait for the upstream stage), an upper bound of F; R not measured ({PP_STAGE})")
GATES = ("not measured: needs atom:prefill_admission_stops_total, atom:prefill_admission_gate_seconds_total "
         f"{PR}")
AGENT_ROOT = {"defaults": {
    "max_num_seqs": {"value": 256, "source": "ast /opt/atom/atom/model_engine/arg_utils.py"},
    "cudagraph_capture_sizes": {"value": [1, 2, 4, 8, 16, 32], "source": "ast /opt/atom/atom/model_engine/arg_utils.py"},
    "max_num_batched_tokens": {"value": 16384, "source": "fallback", "miss": "--max-num-batched-tokens not found"}}}


def _need_tp() -> None:
    path = os.environ.get("ATOM_SYSPROF_TP_BIN") or ""
    if not path or not os.access(path, os.X_OK):
        pytest.skip("trace_processor_shell not found (ATOM_SYSPROF_TP_BIN)")
    pytest.importorskip("perfetto", reason="the perfetto package (v59.1) is not importable")


def _rewrite_scrape(run: Path, fn) -> None:
    """telemetry/scrape.jsonl.gz with fn(record) -> record | None applied to every record."""
    p = run / "telemetry" / "scrape.jsonl.gz"
    with gzip.open(p, "rt") as f:
        rows = [json.loads(x) for x in f]
    rows = [r for r in map(fn, rows) if r is not None]
    p.write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode()))


def _json(p: Path, fn) -> None:
    p.write_text(json.dumps(fn(json.loads(p.read_text())), indent=1))


def _export(run: Path, out: Path, point: str = sf.POINT) -> str:
    from hostview.export.run import export_run

    export_run(str(run), str(out), point=point, agg_jobs=1)
    return str(out)


@pytest.fixture(scope="module")
def skill(tmp_path_factory):
    """The skill run (P/D, PP2 producer, ATOM main's metrics), decode0 launched with --max-num-seqs 96 and decode1's
    defaults read by atom-root; its verdict and page."""
    _need_tp()
    from hostview import verdict

    tmp = tmp_path_factory.mktemp("verdict-skill")
    run = sf.build(tmp / "runs")
    _json(run / "launch" / "decode0.json", lambda d: {**d, "argv": d["argv"] + ["--max-num-seqs", "96"]})
    _json(run / "launch" / "decode1.json", lambda d: {**d, "atom_root": AGENT_ROOT})
    trace = _export(run, tmp / "run.pftrace")
    v = verdict.build(trace)
    return v, verdict.render_md(v), trace


@pytest.fixture(scope="module")
def no_steps(tmp_path_factory):
    """The skill run with no decode step counter on either decode, and the decode queue time the TTFT split reads."""
    _need_tp()
    from hostview import verdict

    tmp = tmp_path_factory.mktemp("verdict-nosteps")
    run = sf.build(tmp / "runs")

    def fn(r):
        if r.get("target", "").startswith("decode") and "m" in r:
            m = {k: x for k, x in r["m"].items() if not k.startswith("atom:decode_batch_size")}
            k = round(r["t"] - sf.TA)  # the round's seconds since the first: a counter that grows
            r["m"] = {**m, "atom:request_queue_time_seconds_sum": 0.002 * k, "atom:request_queue_time_seconds_count": 0.3 * k}
        return r

    _rewrite_scrape(run, fn)
    v = verdict.build(_export(run, tmp / "run.pftrace"))
    return v, verdict.render_md(v)


@pytest.fixture(scope="module")
def aggregated(tmp_path_factory):
    """The skill run cut to one aggregated server (node S0, role standalone) on decode0's GPUs and scrape."""
    _need_tp()
    from hostview import verdict

    tmp = tmp_path_factory.mktemp("verdict-agg")
    run = sf.build(tmp / "runs")

    def manifest(d):
        d["nodes"] = [{"name": "S0", "host": sf.HOST_A, "tag": "S0", "gpus": [g for g, _ in sf.GPUS_D0],
                       "gpu_source": "spec"}]
        d["servers"] = [{"name": "agg0", "role": "standalone", "node": "S0", "url": "http://10.0.0.2:8000",
                         "snapshot": "launch/decode0.json", "log": {"kind": "pipe"}}]
        d.pop("router")
        d["load"], d["observers"] = {"node": "S0", "host": sf.HOST_A}, [{"kind": "scraper", "host": sf.HOST_A}]
        return d

    _json(run / "run.json", manifest)
    _json(run / "telemetry" / "targets.json", lambda d: {"agg0": {**d["decode0"], "node": "S0", "role": "standalone"}})
    _rewrite_scrape(run, lambda r: {**r, "target": "agg0"} if r.get("target") == "decode0" else None)
    (run / "nodes" / "D0").rename(run / "nodes" / "S0")
    trace = _export(run, tmp / "run.pftrace")
    v = verdict.build(trace)
    return v, verdict.render_md(v), trace


def _pr_variant(tmp: Path, scrape=None, plog=None):
    """The skill run with ROCm/ATOM#4369's families, fn(record) applied to its scrape and fn(text) to the producer
    log: (verdict, page, trace)."""
    from hostview import verdict

    run = sf.build(tmp / "runs", pr=True)
    if scrape:
        _rewrite_scrape(run, scrape)
    if plog:
        p = run / "logs" / "prefill.log"
        p.write_text(plog(p.read_text()))
    trace = _export(run, tmp / "run.pftrace")
    v = verdict.build(trace)
    return v, verdict.render_md(v), trace


@pytest.fixture(scope="module")
def pr(tmp_path_factory):
    """The skill run whose scrape carries ROCm/ATOM#4369's families (stage F without its upstream wait, the decodes'
    own step counter, admission stops without gate seconds) and whose producer logs 'Gates closed' summaries."""
    _need_tp()
    return _pr_variant(tmp_path_factory.mktemp("verdict-pr"))


@pytest.fixture(scope="module")
def pr_no_timer(tmp_path_factory):
    """That run with the producer's stage steps but no device compute: no gpu_forward part, no device timer."""
    _need_tp()

    def drop(r):
        if r.get("target") == "prefill" and "m" in r:
            r["m"] = {k: x for k, x in r["m"].items()
                      if 'part="gpu_forward"' not in k and not k.startswith("atom:gpu_forward_seconds")}
        return r

    return _pr_variant(tmp_path_factory.mktemp("verdict-pr-notimer"), scrape=drop)[0]


@pytest.fixture(scope="module")
def pr_no_gates(tmp_path_factory):
    """That run whose producer log has no 'Gates closed' summary (its scrape has no gate seconds either)."""
    _need_tp()
    return _pr_variant(tmp_path_factory.mktemp("verdict-pr-nogates"),
                       plog=lambda t: "".join(x.partition(" Gates closed:")[0] + ("\n" if x.endswith("\n") else "")
                                              for x in t.splitlines(keepends=True)))[0]


def _by(v, cid: str, scope: str | None = None):
    rows = [c for c in v.criteria if c.id == cid and scope in (None, c.scope)]
    assert len(rows) == 1, f"{cid} {scope}: {[(c.id, c.scope) for c in rows]}"
    return rows[0]


def _honest(v) -> None:
    """No row passes with a term it did not measure, and every row without a verdict says why."""
    from hostview.verdict import _status

    for c in v.criteria:
        if c.passed is True:
            assert "not judged" not in c.note, f"{c.id} {c.scope} passes not judged: {c.note}"
        if c.passed is None and c.id != "D2":
            assert c.note, f"{c.id} {c.scope}: no status"
            assert _status(c) in ("not measured", "not judged", "not decided"), (c.id, _status(c))


# -- every row, never a silent pass ------------------------------------------------------------
def test_every_criterion_keeps_its_row(skill, no_steps, aggregated, pr):
    for v, decodes in ((skill[0], ["D0-a", "D1-b"]), (no_steps[0], ["decode"]), (aggregated[0], ["S0-a"]),
                       (pr[0], ["D0-a", "D1-b"])):
        ids = {(c.id, c.scope) for c in v.criteria if c.role == "decode"}
        assert {c.id for c in v.criteria} >= set(P_IDS + S_IDS + V_IDS)
        assert any(c.id in ("S9", "C") for c in v.criteria)
        assert ids == {(i, n) for i in D_IDS for n in decodes}
        _honest(v)


def test_the_deleted_constants_are_gone():
    from hostview import verdict

    for name in ("CEILING_TOK_S", "REF_INTERCEPT_MS", "SEATS", "D_CG", "_reconcile"):
        assert not hasattr(verdict, name), name


def test_a_run_without_its_own_fit_has_no_ceiling(pr):
    v, md, _ = pr
    assert v.producer and v.ceiling["tok_s"] is None
    assert v.ceiling["source"] == ("not measured: no producer ceiling (no full-feed intervals and no stage fit; give "
                                   "--ceiling or a stage reference)")
    assert "legacy constant" not in md and "readout" not in md
    assert v.fill["producer_spare"] is None and "the producer's spare is not measured" in v.unjudged
    assert not [x for x in v.losses if x.measure == "tok/s"]


def test_a_given_ceiling_is_used(pr):
    from hostview import verdict

    v = verdict.build(pr[2], ceiling=4000.0)
    assert v.ceiling["tok_s"] == 4000.0 and v.ceiling["source"] == "--ceiling"
    assert v.fill["producer_spare"] == pytest.approx(1 - v.producer["computed_tok_s"] / 4000.0)


# -- engine families on ATOM main: M-PR, M-DT, the decode stand-in ------------------------------
def test_the_producer_reads_the_device_busy_interim_as_an_upper_bound(skill):
    """No atom:pp_stage_* series, but the device timer: F is its busy share (F + R), labelled, R not measured."""
    from hostview.verdict import _status

    v, md, _ = skill
    p = v.producer
    assert p["F_upper"] and p["F_source"] == UPPER and [s["stage"] for s in p["stages"]] == [0]
    s0 = p["stages"][0]
    assert s0["F"] == pytest.approx(0.5, rel=0.02) and s0["R"] is None and s0["steps_per_s"] == pytest.approx(4.0, rel=0.02)
    p1 = _by(v, "P1")  # below the target: an upper bound still fails
    assert (p1.value, p1.passed, p1.source) == (pytest.approx(0.5, rel=0.02), False, "atom_v_stage_busy_iv (F upper bound)")
    assert p1.note.endswith(f"; {UPPER}: F is at most this")
    for i in ("P2", "P4", "P6"):  # imbalance, the floor (a lower bound) and the R-based side work are not judged
        c = _by(v, i)
        assert c.passed is None and UPPER in c.note and _status(c) == "not judged", (i, c.note)
    assert _by(v, "P6").note == f"not judged: {UPPER}"
    for i in ("S5", "S10", "S11"):
        assert _by(v, i).note == GATES and _by(v, i).passed is None
    assert v.ceiling["tok_s"] is None and v.ceiling["source"] == (
        f"not measured: no producer ceiling (full-feed tok/s / F would be a lower bound: {UPPER}; give --ceiling or a "
        "stage reference)")
    assert f"producer stage F not read ({UPPER})" in _by(v, "V2").note
    assert "the producer's spare is not measured" in v.unjudged and v.gpu_bound == "undetermined"
    assert f"F per stage: {UPPER}." in md and f"producer: {UPPER}" in v.notes
    _honest(v)


def test_without_the_device_timer_the_producer_names_the_pp_stage_family():
    """No pp-stage series and no busy interim on the producer: every producer row says the family's status."""
    from hostview import verdict

    v = verdict.Verdict(run="", point="", binding_role="", binding_why="", gpu_bound="", first_fail=None)
    v.schema, v.nodes = "skill", ["P-a"]
    v.coverage = {("pp-stage", "prefill"): PP_STAGE}

    class TP:
        def query(self, sql):
            return []

    verdict._producer(TP(), v)
    assert not v.producer and v.why["producer"] == PP_STAGE


def test_the_decode_steps_stand_in_with_dp_rank_0(skill):
    v = skill[0]
    assert [d["node"] for d in v.decode] == ["D0-a", "D1-b"]
    for d in v.decode:
        assert d["steps_source"].startswith('atom:decode_batch_size_count{dp_rank="0"} (stand-in')
        assert d["steps_per_s"] == pytest.approx(8.0, rel=0.02)  # 80 batches per 10 s scrape
        assert d["N"] == pytest.approx(7.5, rel=0.02)


def test_the_device_timer_off_is_m_dt_not_a_crash(skill):
    v = skill[0]
    d1 = next(d for d in v.decode if d["node"] == "D1-b")
    assert d1["fwd_ms"] is None and d1["gap_share"] is None and d1["fwd_why"] == DT1
    for i in ("D3", "D4"):
        c = _by(v, i, "D1-b")
        assert c.passed is None and DT1 in c.note
    d0 = next(d for d in v.decode if d["node"] == "D0-a")
    assert d0["fwd_ms"] == pytest.approx(75.0, rel=0.02)  # 6 s of forward per 80 steps


def test_seats_and_graph_sizes_from_the_launch_then_atom_root_then_the_fallback(skill):
    v = skill[0]
    d0, d1 = (next(d for d in v.decode if d["node"] == n) for n in ("D0-a", "D1-b"))
    assert d0["seats"] == 96 and d0["seats_source"] == "launch argv --max-num-seqs"
    assert d0["graph_sizes"] == [1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 48, 64]  # the fallback, past 96 dropped
    assert d0["graph_sizes_source"].startswith("fallback: ATOM main f8b83d0805")
    assert d1["seats"] == 256 and d1["seats_source"] == "atom-root: ast /opt/atom/atom/model_engine/arg_utils.py"
    assert d1["graph_sizes"] == [1, 2, 4, 8, 16, 32] and d1["graph_sizes_source"].startswith("atom-root: ")
    assert "seats 96 (launch argv --max-num-seqs)" in _by(v, "D3", "D0-a").note


def test_the_engines_own_step_counter_and_the_logged_gates(pr):
    v, md, _ = pr
    assert [d["steps_source"] for d in v.decode] == ["atom:forward_steps_total"] * 2
    assert _by(v, "P9").note.endswith("engine GC pauses: in the trace (atom.gc, the card); P9 reads the spans' gc slices")
    assert v.producer["gates_measured"] and v.producer["kv_gate_time"] is not None  # the log's summaries
    assert "re-import" not in v.unjudged


def test_stage_steps_without_device_compute_are_m_dt(pr_no_timer):
    v = pr_no_timer
    dt = v.coverage[("device timer", "prefill")]
    assert dt == "not measured: device timer off on prefill (set ATOM_ENABLE_METRICS_DEVICE_TIMER=1)"
    assert not v.producer and v.why["producer"] == dt
    for i in ("P1", "P2", "P3", "P4", "P6"):
        assert _by(v, i).passed is None and _by(v, i).note == dt
    _honest(v)


def test_gates_not_measured_are_none_not_zero(pr_no_gates):
    v = pr_no_gates
    p = v.producer
    assert p and not p["gates_measured"] and p["kv_gate_time"] is None and p["store_load_gate_time"] is None
    gates = f"not measured: needs atom:prefill_admission_gate_seconds_total {PR}"  # the scrape keeps the stops
    assert v.why["gates"] == gates
    for i in ("S5", "S10", "S11"):
        assert _by(v, i).passed is None and _by(v, i).note == gates
    assert f"kv gate not measured ({gates})" in v.binding_why
    assert not any(k == "gate none" for k in p["segments"])
    _honest(v)


def test_s3_and_s4_need_their_signals(skill):
    v = skill[0]
    s3, s4 = _by(v, "S3"), _by(v, "S4")
    assert s3.passed is None and s3.value is None and "clean" not in s3.note
    assert s3.note.startswith("not judged: decode prefix hit (no atom:prefix_cache_cached_tokens_total over "
                              "atom:prompt_tokens_total of a decode), pd-send queue (not measured: needs "
                              "atom:pd_send_phase_seconds")
    assert s4.passed is None and "model" not in s4.target
    assert "GB/req is shown, never compared with a model size (the verdict holds none)" in s4.note
    pd = f"not measured: needs atom:pd_send_phase_seconds {PR}"
    assert s4.note.endswith(
        f"; not judged: pool util not measured ({pd}); queue vs write not measured (engine metrics {pd}; tracepoints: "
        "no tracepoint notes (ROCm/ATOM#4348); spans: no pd.xfer span in the detail window); transfer p99 not measured (no "
        "decode atom:pd_kv_transfer_seconds quantiles)")
    assert f"; queue vs write {NEEDS};" in s4.note and not v.tp  # no engine phases, no tracepoints: both named


def test_s7_with_partial_logs_and_v3_v4_store(skill):
    v = skill[0]
    s7 = _by(v, "S7")
    assert s7.passed is False and s7.value == 2
    assert s7.note.endswith("transfer events of some servers not measured (not measured: no log for decode0 (stdout "
                            "is a pipe))")
    v3, v4 = _by(v, "V3"), _by(v, "V4")
    assert v3.passed is None and v3.note == ("not measured: Store plan (no mooncake_client command line and no Mooncake "
                                             "master target recorded)")
    assert v4.passed is None and v4.note.startswith("70 stranded objects (peak minute); not judged: the Store's puts "
                                                    "not measured: no master_key_count rows: the Mooncake master's "
                                                    "/metrics (master_key_count, master_evicted_key_count) is a scrape "
                                                    "target off by default: [record] mooncake = true")


def test_ttft_first_decode_step_not_measured_and_no_decode_names_its_input(no_steps):
    v, md = no_steps
    assert not v.decode
    why = v.why["decode"]
    assert why == ("D0-a: not measured: no atom:forward_steps_total or atom:decode_batch_size_count series; D1-b: "
                   "not measured: no atom:forward_steps_total or atom:decode_batch_size_count series")
    assert v.ttft["segments"]["first decode step"] is None
    s6 = _by(v, "S6")
    assert s6.passed is None and f"first decode step not measured (no decode steps: {why})" in s6.note
    assert "not judged: first decode step not measured" in s6.note and "| first decode step | not measured" in md
    assert all(_by(v, i, "decode").note == why for i in D_IDS)
    assert f"the decode is not measured ({why})" in v.unjudged


def test_aggregated_servers_judge_decode_views_and_no_hand_off(aggregated):
    v, md, _ = aggregated
    assert v.aggregated and v.nodes == ["S0-a"] and [d["node"] for d in v.decode] == ["S0-a"]
    assert v.binding_role == "decode" and not v.unjudged and v.binding_why.startswith("aggregated servers")
    for i in ("S3", "S4"):
        assert _by(v, i).note == "not applicable: aggregated server: no P/D hand-off" and _by(v, i).passed is None
    assert _by(v, "S6").note.startswith("not applicable: aggregated server")
    assert _by(v, "P1").note == "not applicable: no prefill server in the deployment"
    assert _by(v, "D4", "S0-a").value == pytest.approx(0.4, abs=0.01)  # the decode views run on an S node


def test_a_placeholder_s10_keeps_the_store_load_busy_note(aggregated, monkeypatch):
    """S10 with no gate input is filled before the spans are read, so the Store load threads' busy split reaches it."""
    from hostview import verdict

    busy = {"stage": None, "threads": 8, "busy_threads": 2.0, "fence": 0.5, "slot_wait": 0.1, "get": 0.2,
            "host_offcpu": 0.1}
    real = verdict._spans_query

    def query(tp):
        return {**real(tp), "storeload": {"busy": [busy]}}

    monkeypatch.setattr(verdict, "_spans_query", query)
    trace = aggregated[2]
    s10 = _by(verdict.build(trace), "S10")
    assert s10.value is None
    assert s10.note.endswith(f"; {verdict._storeload_busy_text({**busy, 'stages': 0})}")


def test_one_trace_with_the_hook_s_spans_judges_host_pacing_and_the_store_load_threads(tmp_path):
    """The run with a drain file per hooked process and the runners' Store load thread sampled, exported once: the
    verdict of that one trace judges P5 and gives S10 the load threads' busy split."""
    _need_tp()
    import test_parity as par
    from hostview import verdict

    run = sf.build(tmp_path / "runs")
    _json(run / "run.json", lambda d: {**d, "record": {"austin": "/usr/bin/austin"}})
    for node, procs in (("P", sf.PROCS_P), ("D0", sf.PROCS_D0)):
        for proc in procs:
            if proc[7] in par.LOOPS:
                par._drain(run / "nodes" / node / "spans" / f"spans-{proc[6]}.bin", sf.HOST_A, proc)
            if proc[7] == "model_worker":
                par._mojo(run / "nodes" / node / "samples" / f"{proc[6]}.mojo", proc[6], "offload-load-0")
    v = verdict.build(_export(run, tmp_path / "run.pftrace"))
    p5 = _by(v, "P5")
    assert p5.passed is True and p5.value == pytest.approx(0.375, abs=0.01)
    assert p5.source.startswith("atom_pp_stage_split (")
    busy = v.storeload["busy"]
    assert busy["threads"] and _by(v, "S10").note.endswith(f"; {verdict._storeload_busy_text(busy)}")


def test_without_the_hook_s_spans_host_pacing_is_not_measured_naming_them(skill, tmp_path):
    from hostview import cli

    v, md, trace = skill
    p5, p9 = _by(v, "P5"), _by(v, "P9")
    assert (p5.value, p5.passed, p9.value, p9.passed) == (None, None, None, None)
    assert "without the hook's spans" in p5.note and "in-forward launch gaps <= 1%" in p5.target
    assert p5.note.endswith(": engine metrics cannot tell host from device pacing")
    assert "without the hook's spans" in p9.note and f"; engine GC pauses: {v.why['engine gc']}" in p9.note
    assert "--spans" not in md and not [c.id for c in v.criteria if "--spans" in c.note + c.source]
    with pytest.raises(SystemExit):  # the verdict takes one trace
        cli.main(["verdict", trace, "-o", str(tmp_path), "--spans", trace])


def test_aggregated_nics_are_the_decodes_and_no_p_to_d_bytes(aggregated):
    """An aggregated server's NICs are the AgentX decode rx / tx; its bytes per request are no P->D bytes."""
    from hostview.query import _rows, _tp

    tp = _tp(aggregated[2])
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.card")
        (sm,) = _rows(tp, "SELECT d_rx_gbs, d_tx_gbs, pd_gb_per_req FROM atom_agentx_summary")
        rx = _rows(tp, "SELECT DISTINCT node FROM atom_agentx_decode_minute WHERE rx_gbs > 0")
        card = _rows(tp, "SELECT value, note FROM atom_card WHERE item = 'P->D bytes per request'")
    finally:
        tp.close()
    assert sm["d_rx_gbs"] > 0 and sm["d_tx_gbs"] > 0 and sm["pd_gb_per_req"] is None
    assert [r["node"] for r in rx] == ["S0-a"]
    assert len(card) == 1 and card[0]["value"] == "not applicable"
    assert card[0]["note"].startswith("not applicable: aggregated server: no P/D hand-off; the servers' NIC rx ")


def test_s4_queue_vs_write_sources_in_order():
    """S4's queue vs write: the engine's series, else the tracepoints' exact sends, else the spans' summary, each
    named; none: every source's cause."""
    from hostview import verdict

    v = verdict.Verdict(run="", point="", binding_role="", binding_why="", gpu_bound="", first_fail=None)
    v.schema, v.coverage = "skill", {("pd-send-phase", "prefill"): "not measured: needs atom:pd_send_phase_seconds (x)"}
    eng = {"pdsend": [{"stage": 0, "queue_ms": 4.0, "write_ms": 2.0}]}
    tps = [{"node": "P-a", "stage": 0, "paired": 40, "queue_mean_ms": 1.0, "write_mean_ms": 3.0}]
    spans = {"summary": [{"stage": 0, "queue_mean_ms": 9.0, "xfer_mean_ms": 3.0, "queue_source": "spans"}]}
    ok, txt, src = verdict._pd_queue_write(v, eng, {}, spans)
    assert ok is False and src.startswith("engine metrics (atom:pd_send_phase_seconds")
    v.tp = {"source": "run trace", "window_s": 60.0, "pd_send": tps}
    ok, txt, src = verdict._pd_queue_write(v, {}, {}, spans)
    assert ok is True and "1.0 vs 3.0" in txt
    assert src.startswith("tracepoints (run trace, 60 s window; ROCm/ATOM#4348, atom_tp_pd_send_stage")
    v.tp = {}
    ok, txt, src = verdict._pd_queue_write(v, {}, {}, spans)
    assert ok is False and src.startswith("spans (atom_pd_send_summary over the detail window") and "9.0 vs 3.0" in txt
    runner = {"summary": [{"stage": 0, "queue_mean_ms": None, "xfer_mean_ms": 3.0, "queue_source": None}]}
    ok, txt, src = verdict._pd_queue_write(v, {}, {}, runner)
    assert ok is None and txt == f"queue vs write {NEEDS}"
    assert src == ("engine metrics not measured: needs atom:pd_send_phase_seconds (x); tracepoints: no tracepoint notes "
                   "(ROCm/ATOM#4348); spans: the sends run in the runner (ATOM_PD_SEND_PROCESS=0): no submit span, "
                   "queue not measured")
    # a runner's summary queue from the tracepoints is not a listener-span queue: no spans source, and why
    by_tp = {"summary": [{"stage": 0, "queue_mean_ms": 9.0, "xfer_mean_ms": 3.0, "queue_source": "tracepoints"}]}
    ok, txt, src = verdict._pd_queue_write(v, {}, {}, by_tp)
    assert ok is None and src.endswith("spans: no send paired with a listener submit span; the queues there come from "
                                       "the tracepoints (read above)")
    c = verdict._s4(v, {"summary": {"pd_util_max": 0.5}}, spans)
    assert c.passed is False and "queue vs send per stage (mean): worst stage 0 9.0 vs 3.0 ms" in c.note
    assert "(source: spans (atom_pd_send_summary" in c.note


def test_held_ok_is_labelled_and_overridable(pr):
    from hostview import verdict

    d7 = _by(pr[0], "D7", "D1-b")
    assert d7.target.endswith("held >= 0.73 (calibrated on one workload, not derived)") and d7.passed is True
    v = verdict.build(pr[2], held_ok=0.95)
    d7 = _by(v, "D7", "D1-b")
    assert d7.target.endswith("held >= 0.95 (given (--held-ok))") and d7.passed is False  # held 0.9 < 0.95
    assert v.thresholds["held_ok"] == {"value": 0.95, "source": "given (--held-ok)"}


def test_the_page_and_json_render(skill, pr, tmp_path):
    from types import SimpleNamespace

    from hostview import verdict

    for trace in (skill[2], pr[2]):
        out = tmp_path / Path(trace).stem
        args = SimpleNamespace(trace=trace, out_dir=str(out), ceiling=None, register=None, stage_ref=None,
                               decode_ref=None, held_ok=None)
        assert verdict.main_verdict(args) == 0
        js = json.loads((out / "verdict.json").read_text())
        assert "reconcile" not in js and js["thresholds"]["held_ok"]["value"] == 0.73
        assert {c["id"] for c in js["criteria"]} >= set(P_IDS + S_IDS + V_IDS)
        for c in js["criteria"]:
            assert not (c["pass"] is True and c["status"] != "pass")


# -- pure parts ---------------------------------------------------------------------------------
def _s4_verdict(verdict, tp_rows: list[dict]):
    """A P/D verdict with no engine pd-send phases (util 0.4, transfer p99 0.5 s), a hold (one leg, 0.2 s per
    finished request) with no pd-send series, and the tracepoints' per-stage sends; S4 and the hold read them."""
    v = verdict.Verdict(run="", point="", binding_role="", binding_why="", gpu_bound="", first_fail=None)
    v.schema, v.coverage = "skill", {("pd-send-phase", "prefill"): "not measured: engine why"}
    v.quantiles = {"D0-a · decode0": {"pd_kv_transfer_p99_s": 0.5}}
    v.producer = {"handoff": {"finished_per_s": 5.0, "deferred_free": None}, "segments": {}}
    verdict._hold(v, {"legs": {"send": 1.0}, "pdsend": []})
    v.tp = {"source": "run trace", "pd_send": tp_rows}
    v.criteria.append(verdict._s4(v, {"summary": {"pd_util_max": 0.4}}, {}))
    verdict._tp_criteria(v)
    return v


def test_the_closed_loop_reading_needs_the_producer_s_spare_and_a_small_queue():
    """The closed loop's reading: Z or decode leading reads demand / latency bound only with the producer's spare over
    its full threshold and its queue at most loop_queue_share of R + Z; a larger queue share is admission (the loop
    bound with it gone); a full producer, an unmeasured spare or queue, TTFT leading or no producer (aggregated) say
    so."""
    from hostview import verdict

    def read(dominant="decode", spare=0.3, producer=True, nodes=("P-a", "D0-b"), queue=0.05) -> str:
        v = verdict.Verdict(run="", point="", binding_role="", binding_why="", gpu_bound="", first_fail=None)
        v.little = {"dominant": dominant, "decode_share": 0.6, "z_share": 0.3, "ttft_share": 0.1, "queue_share": queue,
                    "req_s": 1.0, "bound_req_s": None if queue is None else 1 / (1 - queue)}
        v.producer, v.nodes = ({"binding_stage": 0} if producer else {}), list(nodes)
        v.fill, v.ceiling = {"producer_spare": spare}, {"source": "not measured: no producer ceiling (M-CEIL)"}
        v.why["producer"] = "not measured: no stage intervals"
        v.little["reading"] = verdict._little_read(v)
        return verdict._little_why(v)

    lead = "; closed loop X = N / (R + Z): decode leads (60.0% of R + Z)"
    assert read() == lead + (": demand / latency bound, not an admission bottleneck: the producer has spare 0.300 "
                             "(> 0.1 of its full rate) and its queue is 5.0% of R + Z (<= 0.1)")
    assert read(queue=0.25) == lead + (": not demand alone: admission (the producer queue) is 25.0% of R + Z (> 0.1); "
                                       "the loop bound with it gone +33.3%")
    assert read(queue=None) == lead + (": demand / latency vs admission not told: the producer queue is not measured "
                                       "(no atom:request_queue_time_seconds of the prefill server)")
    assert read(spare=0.05, queue=0.25) == lead + (": the producer is full (spare 0.050 <= 0.1): the loop's lead term "
                                                   "does not cap it")
    assert read(spare=0.05) == lead + (": the producer is full (spare 0.050 <= 0.1): the loop's lead term does not "
                                       "cap it")
    assert read(spare=None) == lead + (": demand / latency vs admission not told: the producer's spare is not measured "
                                       "(not measured: no producer ceiling (M-CEIL))")
    assert read(dominant="TTFT") == ("; closed loop X = N / (R + Z): TTFT leads (10.0% of R + Z): the way to the first "
                                     "token sets the cycle (the TTFT split says which part)")
    assert read(producer=False) == lead + (": demand / latency vs admission not told: the producer is not measured "
                                           "(not measured: no stage intervals)")
    assert read(producer=False, nodes=("S0-a",)) == lead


def _tp_stage(stage, paired, queue, write, ready=0.5) -> dict:
    return {"node": "P-a", "stage": stage, "sends": paired, "paired": paired, "failed": 0, "queue_p50_ms": queue,
            "queue_p90_ms": queue, "queue_mean_ms": queue, "write_p50_ms": write, "write_p90_ms": write,
            "write_mean_ms": write, "ready_wait_mean_ms": ready}


def test_s4_and_the_hold_take_queue_vs_write_from_the_tracepoints():
    from hostview import verdict

    v = _s4_verdict(verdict, [])
    (s4,) = v.criteria
    assert s4.passed is None and s4.note.startswith(f"util 0.40; queue vs write {NEEDS}; GB/req ")
    assert s4.note.endswith("; not judged: queue vs write not measured (engine metrics not measured: engine why; "
                            "tracepoints: no send paired in the window; spans: no pd.xfer span in the detail window)")
    assert v.hold["rows"][2:] == [{"part": f"pd-send queue + write: {NEEDS} (the rest of the hold not split either)",
                                   "s": None, "confidence": "n/a"}]
    v = _s4_verdict(verdict, [_tp_stage(0, 40, 3.0, 5.0), _tp_stage(1, 40, 9.0, 4.0), _tp_stage(2, 5, 99.0, 1.0)])
    (s4,) = v.criteria
    assert s4.passed is False  # stage 1 queues longer than it writes; stage 2 has too few paired sends to count
    assert s4.note.startswith("util 0.40; queue vs write per stage (mean per send; write of the ok sends): worst P-a "
                              "stage 1 9.0 vs 4.0 ms, queue > write on P-a stage 1 (source: tracepoints (run trace; "
                              "ROCm/ATOM#4348, atom_tp_pd_send_stage, exact per send, stages with >= 20 paired sends")
    assert "exact per send (tracepoints, run trace; atom_pd_send_exact" in s4.note and "not judged" not in s4.note
    rows = [(r["part"], r["s"], r["confidence"]) for r in v.hold["rows"]]
    assert rows[2:] == [
        ("pd-send queue + write, slowest stage 1 (per send; ROCm/ATOM#4348 tracepoints: queue + ready wait + write "
         "means of the ok sends)", pytest.approx(0.0135), "M"),
        ("rest: the decode's write request, the release round trip (not split by the tracepoints)",
         pytest.approx(0.2 - 0.0135), "D")]
    v = _s4_verdict(verdict, [_tp_stage(0, 40, 3.0, 5.0)])  # queue <= write: S4 passes on all three parts
    assert v.criteria[0].passed is True and "queue <= write on every stage" in v.criteria[0].note
    v = _s4_verdict(verdict, [_tp_stage(0, 19, 30.0, 5.0)])  # too few sends paired: still not judged, and why
    assert v.criteria[0].passed is None
    assert "tracepoints: fewer than 20 paired sends on every stage (19 in all)" in v.criteria[0].note


def test_engine_family_causes():
    from hostview import verdict

    def v(schema, cov):
        x = verdict.Verdict(run="", point="", binding_role="", binding_why="", gpu_bound="", first_fail=None)
        x.schema, x.coverage = schema, cov
        return x

    no_row = verdict._engine_why(v("skill", {}), "prefill-admission")
    assert no_row == ("not measured: needs atom:prefill_admission_stops_total, atom:prefill_admission_gate_seconds_total "
                      "(ROCm/ATOM#4369 (open)); no coverage row of it in the trace")
    mpr = "not measured: needs atom:pd_send_phase_seconds (x); this ATOM build does not export it"
    assert verdict._engine_why(v("skill", {("pd-send-phase", "prefill"): mpr}), "pd-send-phase") == mpr
    re_import = verdict._engine_why(v("skill", {("pp-stage", "prefill"): "present"}), "pp-stage")
    assert re_import.endswith("but the trace has no track of it (re-import the run)")
    na = "not applicable: no prefill server in the deployment"
    assert verdict._cov_status(v("skill", {("pp-stage", ""): na, ("pp-stage", "x"): "present"}), "pp-stage") == na


def test_s7_rows_from_the_point_facts():
    from hostview import verdict

    def s7(pj):
        x = verdict.Verdict(run="", point="C1", binding_role="", binding_why="", gpu_bound="", first_fail=None)
        rows = []
        verdict._client_errors(x, pj, rows.append)
        return rows[0]

    c = s7({})
    assert c.passed is None and c.note == "not measured: no AIPerf records for point C1"
    log = "not measured: no log for prefill (stdout is a pipe)"
    c = s7({"infx": {"completed": 100, "errors": 0}, "events": None, "events_status": log})
    assert c.passed is None and c.note == f"0 / 100; client errors pass; not judged: transfer events not measured ({log})"
    assert verdict._status(c) == "not judged"
    c = s7({"infx": {"completed": 100, "errors": 3}, "events": None, "events_status": log})
    assert c.passed is False and "client errors fail" in c.note
    c = s7({"infx": {"completed": 100, "errors": 0}, "events": {"traceback": 0}})
    assert c.passed is True and c.note == "0 / 100; client errors pass"
    c = s7({"infx": {"completed": 100, "errors": 0}, "events": {"traceback": 0}, "events_status": "present"})
    assert c.passed is True and c.note == "0 / 100; client errors pass"  # pointsum's 'every log read'
    c = s7({"infx": {"completed": 100, "errors": 0}, "events": {"kv_transfer": 2}})
    assert c.passed is False


def test_no_store_is_not_applicable():
    from hostview import verdict

    x = verdict.Verdict(run="", point="", binding_role="", binding_why="", gpu_bound="", first_fail=None)
    x.store = {"capacity": {}, "stranded_objects": None, "deployed": False}
    v3, v4 = verdict._store_validity(x)
    assert (v3.id, v3.note, v3.passed) == ("V3", "not applicable: no Store in the deployment", None)
    assert (v4.id, v4.note, v4.passed) == ("V4", "not applicable: no Store in the deployment", None)


def test_v4_judges_stranded_objects_against_the_stores_puts():
    from hostview import verdict

    x = verdict.Verdict(run="", point="", binding_role="", binding_why="", gpu_bound="", first_fail=None)
    x.store = {"capacity": {}, "stranded_objects": 70, "lookups": 900, "uneven": 12, "deployed": True,
               "lookups_source": "trace (atom.store_lookups)", "puts_per_min": 1000.0}
    v4 = verdict._store_validity(x)[1]
    assert (v4.id, v4.value, v4.passed, v4.confidence) == ("V4", 0.07, True, "M")
    assert v4.note == ("70 objects present on some ranks past an uneven hit (unusable); 1,000 objects written per "
                       "minute; 12 uneven of 900 lookups")
    x.store["puts_per_min"] = 70 / (verdict.STRANDED_OK * 2)
    assert verdict._store_validity(x)[1].passed is False


def test_store_load_text_names_what_the_load_lines_lack():
    """S10's server.log evidence: ATOM main's load lines log no slot_wait (an overlay field) and no dispatch stamp, a
    dense connector's no get / unpack / windows; each absent part is named, never printed as 0."""
    import types

    from hostview import storeload, verdict

    def text(fields: str) -> str:
        lines = [(100.0 + i, f"[atom 00:00:00] [OFFLOAD-LOAD-PROF] rank={i % 2} req=r{i // 2} status=ok {fields.format(i % 2)} "
                             "total_ms=4.00") for i in range(6)]
        s = storeload.summarize(storeload.parse_loads(lines, 0, 1e9), 60.0, threads=2)
        return verdict._storeload_text(types.SimpleNamespace(storeload={"log": storeload.summary_args(s)}))

    main = text("chunks=4 windows=1 in_place_windows={} total_bytes=1 get_ms=1.00 unpack_ms=2.00 retrieve_ms=3.00")
    assert main.startswith("Store load per request not measured: the load lines carry no dispatch stamp")
    assert main.endswith("load threads (server.log): slot wait not logged (no slot_wait field: an overlay's, ATOM main "
                         "logs none), staged unpack 25% of busy")  # half the loads staged, unpack 2 of 4 ms
    dense = text("hbm=0 lmc=64 retrieved=64 chunks=4 groups=1 total_bytes=1 retrieve_ms=3.00")
    assert "; load threads (server.log): busy split not measured: the [OFFLOAD-LOAD-PROF] lines log no get" in dense
    assert "slot wait" not in dense and "staged unpack" not in dense
    assert "staged windows not measured" in storeload.render(storeload.summarize(storeload.parse_loads(
        [(100.0, "[atom 00:00:00] [OFFLOAD-LOAD-PROF] rank=0 req=r0 status=ok total_ms=4.00")], 0, 1e9), 60.0, threads=2))


def test_p10_without_the_engines_stage_shares_names_the_scale_and_carry():
    """The head share on a producer without per-stage compute shares (ATOM main): the share scaled to the engine's
    idle and the carry read not measured, never 0.00."""
    from hostview import verdict

    v = verdict.Verdict(run="", point="", binding_role="", binding_why="", gpu_bound="", first_fail=None)
    v.why["producer"] = "not measured: no producer stage intervals"
    sh = {"head_share_anchored_pts": 0.4, "head_share_pts": 1.2, "capped_gaps5": 0, "quality": "not judged",
          "quality_why": "too few intervals", "anchored_gaps5": 12, "gaps5": 30, "head_share_scaled_pts": None,
          "gaps5_s": 1.5, "downstream": 0.5, "runner_host": 0.2, "waits_head": 0.3}
    verdict._head_criteria({"share": [sh]}, v, "120 s detail window")
    (p10,) = [c for c in v.criteria if c.id == "P10"]
    assert "scaled to the engine's idle not measured (no engine interval with stage 0's compute share" in p10.note
    assert "; carry not measured: no binding stage (not measured: no producer stage intervals)" in p10.note


def test_launch_facts_order_and_runtime_rewrites():
    import hostview  # noqa: F401 - puts runtime/ on sys.path
    import launchfacts as lf

    f = lf.resolve(["--max-num-seqs=64"], AGENT_ROOT)
    assert f["max_num_seqs"] == {"value": 64, "source": "launch argv --max-num-seqs"}
    assert f["cudagraph_capture_sizes"]["value"] == [1, 2, 4, 8, 16, 32]
    assert f["max_num_batched_tokens"] == {"value": 16384, "source": lf.FALLBACK_SOURCE}  # an atom-root miss
    assert lf.resolve(["--cudagraph-capture-sizes", "[8,1,4]"])["cudagraph_capture_sizes"]["value"] == [1, 4, 8]
    sh = lf.decode_shape(["--enable-tbo", "all", "--max-num-seqs", "15", "--cudagraph-capture-sizes", "[1,2,3,5,15]"],
                         lf.resolve(["--max-num-seqs", "15", "--cudagraph-capture-sizes", "[1,2,3,5,15]"]))
    assert sh["seats"] == 14 and sh["ladder"] == (1, 2, 4, 6)  # even seats; sizes above 2 even, 16 > 14 dropped
    spec = ["--method", "mtp", "--num-speculative-tokens", "3", "--max-num-batched-tokens", "256"]
    assert lf.decode_shape(spec, lf.resolve(spec))["ladder"] == (1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 48, 64)
    eager = lf.decode_shape(["--enforce-eager"], lf.resolve([]))
    assert eager["ladder"] == () and lf.padded(7, eager["ladder"]) == 7
    assert lf.padded(9, (1, 8, 16)) == 16 and lf.padded(20, (1, 8, 16)) == 20  # past the largest: eager, no padding


def test_the_fallback_summary_is_the_agents():
    import launchfacts
    from hostview import decode_index

    spec = importlib.util.spec_from_file_location("sysprof_rt_agent_v", ROOT / "skills/l1-serving/runtime/atom_sysprof_agent.py")
    agent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(agent)
    assert agent.FALLBACK == launchfacts.FALLBACK and agent.FALLBACK_SOURCE == launchfacts.FALLBACK_SOURCE
    assert decode_index.DEFAULTS == {"seats": "512", "graph_sizes": "[1,2,3,4,5,6,7,8,16,32,48,64,128,256,512]"}


def test_decode_steps_pick_dp_rank_0_then_the_stand_in():
    from hostview.export.importer import RunImporter, Sample
    from hostview.export.tracks import STEPS_STAND_IN

    fwd = {'atom:forward_steps_total{model="target",phase="decode",dp_rank="0"}': 10.0,
           'atom:forward_steps_total{model="target",phase="decode",dp_rank="1"}': 12.0,
           'atom:decode_batch_size_count{dp_rank="0"}': 7.0, 'atom:decode_batch_size_count{dp_rank="1"}': 9.0}
    pick, src = RunImporter._decode_steps([(0.0, Sample(fwd))])
    assert (pick(Sample(fwd)), src) == (10.0, "atom:forward_steps_total")  # one DP rank's steps, not their sum
    plain = {'atom:forward_steps_total{model="target",phase="decode"}': 5.0}
    assert RunImporter._decode_steps([(0.0, Sample(plain))])[0](Sample(plain)) == 5.0
    main = {k: x for k, x in fwd.items() if "forward_steps" not in k}
    pick, src = RunImporter._decode_steps([(0.0, Sample(main))])
    assert (pick(Sample(main)), src) == (7.0, STEPS_STAND_IN)
    assert RunImporter._decode_steps([(0.0, Sample({}))])[0] is None


def _bare(verdict):
    return verdict.Verdict(run="", point="C1", binding_role="", binding_why="", gpu_bound="", first_fail=None)


def test_spans_rows_without_producer_metrics():
    from hostview import verdict

    why = "not measured: needs atom:pp_stage_seconds_total (x); this ATOM build does not export it"
    for own, passed in ((0.85, None), (0.5, True)):
        v = _bare(verdict)
        v.why["producer"] = why
        split = [{"process": "P-a · EngineCore_PP0 (head)", "role": "pp_head_engine", "stage": 0, "own": own, "steps": 100,
                  "step_max_ms": 30.0}]
        verdict._spans({"split": split, "gc": [], "win": [{"s": 120.0}], "cnt": [{"n": 10, "thread_n": 10}],
                        "aligned": [], "hold": {}, "storeload": {}, "head": {}}, v)
        p5 = _by(v, "P5")
        assert p5.passed is passed and f"vs F not measured ({why})" in p5.source + p5.note
        if passed is None:  # a stage busy on the host whose device compute is not measured: not judged
            assert p5.note.endswith(f"not judged: F not measured on stage 0 ({why})")
        assert _by(v, "P9").passed is True and _by(v, "P9").value == 0.0  # the spans' own GC: no slice in the window
        assert [_by(v, i).note for i in ("P10", "P11", "P12")] == ["not measured: no head spans"] * 3


def test_the_spare_s_gpu_split_comes_from_the_launch():
    from hostview import verdict

    def gain(launch):
        v = _bare(verdict)
        v.nodes, v.binding_role, v.launch = ["D0-b", "P-a"], "decode", launch
        v.producer = {"stages": [{"F": 0.9}], "binding_stage": 0, "step_ratio": 1.0}
        v.decode = [{"node": "D0-b"}]
        v.criteria = [verdict.Criterion("S9", "producer spare", 0.3, "<= 0.15", False, "-", "M")]
        verdict._gains(v, {"infx": {"tok_s_gpu": 100.0}}, None)
        return v.criteria[0]

    c = gain({})
    assert c.gain_tok_s_gpu is None and "GPUs not known" in c.gain_basis
    c = gain({"P-a": {"gpus": 8}, "D0-b": {"gpus": 4}})
    assert c.gain_tok_s_gpu == pytest.approx(100.0 * 8 / 12 * 0.3) and "(8 producer, 4 decode GPUs)" in c.gain_basis


# -- absent inputs never pass: gauges, cached tokens, pairing, the collapse legs, unmeasured gate time -----------
@pytest.fixture(scope="module")
def no_gauges(tmp_path_factory):
    """The skill run whose decodes export no atom:scheduler_requests and no atom:pd_kv_transfer_seconds, with the
    decode queue time the TTFT split reads."""
    _need_tp()
    from hostview import verdict

    tmp = tmp_path_factory.mktemp("verdict-nogauges")
    run = sf.build(tmp / "runs")

    def fn(r):
        if r.get("target", "").startswith("decode") and "m" in r:
            m = {k: x for k, x in r["m"].items()
                 if not k.startswith(("atom:scheduler_requests", "atom:pd_kv_transfer_seconds"))}
            k = round(r["t"] - sf.TA)
            r["m"] = {**m, "atom:request_queue_time_seconds_sum": 0.002 * k, "atom:request_queue_time_seconds_count": 0.3 * k}
        return r

    _rewrite_scrape(run, fn)
    return verdict.build(_export(run, tmp / "run.pftrace"))


@pytest.fixture(scope="module")
def cached_unpaired(tmp_path_factory):
    """The skill run whose AIPerf records carry cached tokens; its follow-up turns pair with no previous turn (each
    session instance holds one turn index): the verdict and the trace."""
    _need_tp()
    from hostview import verdict

    tmp = tmp_path_factory.mktemp("verdict-cached")
    run = sf.build(tmp / "runs")
    p = run / "aiperf" / "profile_export.jsonl"
    recs = [json.loads(x) for x in p.read_text().splitlines()]
    for r in recs:
        r["metrics"]["usage_prompt_cache_read_tokens"] = {"value": 100}
    p.write_text("".join(json.dumps(r) + "\n" for r in recs))
    trace = _export(run, tmp / "run.pftrace")
    return verdict.build(trace), trace


def _card_rows(trace: str) -> dict:
    from hostview import query

    tp = query._tp(trace)
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.card")
        return {(r["section"], r["item"]): r for r in query._rows(tp, "SELECT * FROM atom_card")}
    finally:
        tp.close()


def test_absent_scheduler_gauges_are_not_a_pass(skill, no_gauges):
    for n, server in (("D0-a", "decode0"), ("D1-b", "decode1")):
        d5 = _by(skill[0], "D5", n)  # waiting / waiting_kv absent: no parked share, never 0 <= 0.02
        assert d5.passed is None and d5.value is None
        assert d5.note == (f"not measured: no atom:scheduler_requests{{state=waiting|waiting_kv}} series of {server} in "
                           "the window (absent from the scrape)")
    assert not [x for x in skill[0].losses if x.bucket.startswith("parked P->D loads")]
    # the producer's spare is not measured (no ceiling: F an upper bound): demand reads C, never a failure on it
    c = _by(no_gauges, "C")  # running absent too: no seats share, never 1 - 0 / seats
    assert c.passed is None and "decode seats not measured" in c.note
    assert c.note.endswith("; not judged: the producer's spare and the decode seats not measured")
    c = _by(skill[0], "C")  # with the running gauge: the seats are read
    assert c.passed is None and "decode seats 0." in c.note and c.note.endswith("not judged: the producer's spare not measured")
    assert not [x for x in no_gauges.losses if x.bucket == "empty seats"]
    _honest(no_gauges)


def test_the_ttft_split_keeps_an_absent_transfer_unsplit(no_gauges):
    t = no_gauges.ttft
    assert t["segments"]["P->D transfer"] is None
    assert t["unmeasured"]["P->D transfer"].startswith("not measured (no atom:pd_kv_transfer_seconds of a decode server)")
    s6 = _by(no_gauges, "S6")
    assert "P->D transfer not measured (no atom:pd_kv_transfer_seconds" in s6.note and "P->D transfer 0.00" not in s6.note


def test_p8_needs_cached_tokens_and_paired_turns(skill, cached_unpaired):
    p8 = _by(skill[0], "P8")  # the fixture's records carry no cached tokens
    assert p8.passed is None and p8.value is None
    assert p8.note.startswith("not measured: the AIPerf records carry no usage_prompt_cache_read_tokens")
    row = _card_rows(skill[2])[("sessions", "avoidable prefill")]
    assert row["value"] == "not measured" and "usage_prompt_cache_read_tokens" in row["note"]
    v, trace = cached_unpaired
    p8 = _by(v, "P8")  # cached tokens, but no follow-up paired with its previous turn
    assert p8.passed is None and p8.value is None
    assert p8.note.startswith("not measured: none of the ") and "follow-up turns paired with its previous turn" in p8.note
    row = _card_rows(trace)[("sessions", "avoidable prefill")]
    assert row["value"] == "not measured" and "follow-up turns paired with its previous turn" in row["note"]


def test_s3_is_clean_only_when_the_detector_judged_every_leg(sp, tp_bin, tmp_path):
    import synth_trace

    verdict = sp.load("hostview.verdict")
    full = verdict.build(synth_trace.build(tmp_path / "full.pftrace", pd_send=True, gate=True, pools=2))
    s3 = next(c for c in full.criteria if c.id == "S3")
    assert s3.passed is True and s3.value == "clean"  # every leg measured, no degraded minute
    blind = verdict.build(synth_trace.build(tmp_path / "blind.pftrace", pd_send=True, gate=True, pools=2,
                                            inflight=False))
    s3 = next(c for c in blind.criteria if c.id == "S3")
    assert s3.passed is None and s3.value is None
    assert "not judged: collapse detector not judged (in-flight leg not measured" in s3.note


def test_unmeasured_gate_time_is_no_gates_loss_and_no_pass():
    from hostview import verdict

    v = verdict.Verdict(run="r", point="C8", binding_role="producer", binding_why="", gpu_bound="", first_fail=None)
    v.schema, v.coverage = "skill", {("prefill-admission", "prefill"): "present"}
    v.producer = {"binding_stage": 0, "gates_measured": True, "handoff": {},
                  "floor_split": {"F_floor": 0.9, "floor": 0.0, "below": {"gate kv_blocks": 0.004, "gate unmeasured": 0.05}},
                  "segments": {"gate kv_blocks": {"time": 0.5, "F": 0.892, "loss": 0.054},
                               "gate unmeasured": {"time": 0.3, "F": 0.733, "loss": 0.08}}}
    out = []
    verdict._gate_criteria(v, out.append)
    c = {x.id: x for x in out}
    assert c["S5"].value == pytest.approx(0.004) and c["S5"].passed is None  # 5 pts belong to no measured gate
    assert "gate seconds not measured on 30.0% of the window" in c["S5"].note and c["S5"].note.endswith("not judged")
    assert c["S10"].passed is None  # load_parked_cap may hide in the unmeasured time
    v.producer["floor_split"]["below"]["gate unmeasured"] = 0.001
    out.clear()
    verdict._gate_criteria(v, out.append)
    assert {x.id: x for x in out}["S5"].passed is True  # all of it counted, still under the bar


def test_side_work_without_upstream_wait_is_an_upper_bound(pr):
    v = pr[0]  # the stages carry F but no upstream-wait part
    assert all(s["R"] is None and s["I"] is None for s in v.producer["stages"])
    p6 = _by(v, "P6")
    assert p6.value > 0.02 and p6.passed is None  # busy - F alone: an upper bound, never a failure
    assert p6.note.endswith("not judged: R (upstream wait) not measured on this stage: busy - F, an upper bound")


def test_d4_takes_the_engine_and_its_workers_from_the_decode_spans():
    from hostview import verdict

    v = _bare(verdict)
    v.decode = [{"node": "D0-a", "gap_ms": None, "fwd_why": "not measured", "device_not_compute": False}]
    v.criteria.append(verdict.Criterion("D4", "D0-a", None, "", None, "", "n/a"))
    split = [{"node": "D0-a", "role": "engine", "steps": 1000, "step_mean_ms": 20.0, "utid": 1, "host": 0.1,
              "step_untracked": 0.0, "gc": 0.0},
             {"node": "D0-a", "role": "model_worker", "steps": 1000, "compute_wait": 0.6, "idle": 0.2, "host": 0.1,
              "step_untracked": 0.0}]
    verdict._decode_spans({"decode": {"split": split, "parts": []}, "win": [{"s": 20.0}]}, v)
    assert (v.decode[0].get("host_split", {}).get("workers"), _by(v, "D4").value) == (1, 0.2)



def test_the_spans_rows_take_their_roles(sp, tp_bin, tmp_path):
    from hostview import verdict
    from hostview.query import _tp
    from hostview.trace.writer import TraceWriter

    out, s = str(tmp_path / "t.pftrace"), 1_000_000_000
    with TraceWriter(out) as w:
        w.clock_identity(0)
        w.slice(w.track(w.process(1, "run", ["role=run"], 0), "run phases"), 10 * s, 60 * s, "profiling window")
        up = w.process(30, "P · TP0 (stage 0)", ["node=P", "role=model_worker", "stage=0", "rank=0"], 40)
        w.slice(w.thread(up, 30, 30, "MainThread"), 20 * s, s // 10, "gc.gen2")
        ec = w.thread(w.process(50, "D · EngineCore", ["node=D", "role=engine"], 10), 50, 50, "MainThread")
        for k in range(10):
            w.slice(ec, (20 + k) * s, s // 2, "ec.step")
    tp = _tp(out)
    try:
        d = verdict._spans_query(tp)
    finally:
        tp.close()
    assert [(r["process"], r["stage"], r["collections"]) for r in d["gc"]] == [("P · TP0 (stage 0)", 0, 1)]
    assert [(r["process"], r["steps"]) for r in d["decode"]["split"]] == [("D · EngineCore", 10)]
    assert {r["name"] for r in d["decode"]["parts"]} == {"ec.step"}

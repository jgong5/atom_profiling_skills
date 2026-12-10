# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ROCm/ATOM#4369's labels in the importer (pp_rank, pd-send per tp_rank / dp_rank, the stage list from both
families) and the module readers that read the run directory's launch snapshots and logs instead of kit file names:
storeload (its window and log, the dense Store format), the capacity ledger's pass log and in-flight env, the token
budget and the decode config; capacity, stage fit, card and compare on the trace of a run with those families."""

import pytest

import host_fixture as sf
import trace_canon


def _with_pr_labels(orig):
    """The fixture's scrape plus the PR's pp-stage (pp_rank) on stages 0-1 and pd-send on stages 0 and 2, stage 0
    over two (tp_rank, dp_rank) series."""
    def scrape(k, t):
        out = orig(k, t)
        pre = out["prefill"]
        for st in ("0", "1"):
            pre[f'atom:pp_stage_seconds_total{{pp_rank="{st}",part="gpu_forward"}}'] = 6.0 * k
            pre[f'atom:pp_stage_seconds_total{{pp_rank="{st}",part="gpu_recv_wait"}}'] = 1.0 * k
            pre[f'atom:pp_stage_steps_total{{pp_rank="{st}"}}'] = 30 * k
        for st, tp in (("0", "0"), ("0", "1"), ("2", "0")):
            for ph in ("queue", "write", "total"):
                lab = f'phase="{ph}",pp_rank="{st}",tp_rank="{tp}",dp_rank="0"'
                pre[f"atom:pd_send_phase_seconds_sum{{{lab}}}"] = 0.01 * k
                pre[f"atom:pd_send_phase_seconds_count{{{lab}}}"] = 2 * k
        return out
    return scrape


def test_pp_rank_label_and_the_stage_union(tmp_path, monkeypatch):
    pytest.importorskip("perfetto", reason="the perfetto package (v59.1) is not importable")
    from hostview.export.run import export_run

    monkeypatch.setattr(sf, "_scrape", _with_pr_labels(sf._scrape))
    run = sf.build(tmp_path / "runs")
    out = str(tmp_path / "t.pftrace")
    export_run(str(run), out, point=sf.POINT, agg_jobs=1)
    tracks = trace_canon.decoded(out)
    stages = sorted(k.split(" / ")[0] for k in tracks if " · PP stage " in k and k.endswith("(engine metrics)"))
    assert stages == [f"P-a · PP stage {i} (engine metrics)" for i in range(3)]  # stage 2: pd-send alone

    def vals(suffix):
        return [v for k, ev in tracks.items() if k.endswith(suffix) for _, _, v in ev]

    assert vals("PP stage 0 (engine metrics) / device: compute share") and all(
        v == pytest.approx(0.6) for v in vals("PP stage 0 (engine metrics) / device: compute share"))
    assert vals("PP stage 1 (engine metrics) / steps/s") and set(vals("PP stage 1 (engine metrics) / steps/s")) == {3.0}
    assert not vals("device: busy share (compute + upstream wait)")  # the PR's split: no interim
    assert set(vals("PP stage 0 (engine metrics) / pd-send sender pools (tp_rank x dp_rank series)")) == {2}
    assert set(vals("PP stage 2 (engine metrics) / pd-send sender pools (tp_rank x dp_rank series)")) == {1}
    assert not vals("PP stage 2 (engine metrics) / device: compute share")


def test_storeload_reads_through_the_run_source(tmp_path):
    from hostview import storeload

    run = sf.build(tmp_path / "runs")
    w = storeload.point_window(run, sf.POINT)  # a skill run: sysprof-point.json's window, not a kit point.json
    assert w[0] == pytest.approx(sf.W0 + 0.2, abs=1e-3) and w[1] == pytest.approx(sf.W1 + 0.4, abs=1e-3)
    s = storeload.analyze(run, *w, point=sf.POINT)
    assert s == {"status": "not measured",
                 "reason": "no [OFFLOAD-LOAD-PROF] line in the window (OFFLOAD_PROFILE off, or no Store loads)"}


def test_storeload_dense_format_has_no_made_up_split(tmp_path):
    from hostview import storeload

    dense = [(100.0 + i, f"[atom 00:00:00] [OFFLOAD-LOAD-PROF] rank={i % 2} req=r{i} hbm=0 lmc=64 retrieved=64 "
                         f"status=ok chunks=4 groups=1 total_bytes=1 retrieve_ms=3.00 total_ms={5 + i}.00")
             for i in range(6)]
    s = storeload.summarize(storeload.parse_loads(dense, 0, 1e9), 60.0, threads=2)
    assert s["status"] == "measured" and s["rank_loads"] == 6
    assert s["split_status"].startswith("not measured: the [OFFLOAD-LOAD-PROF] lines log no get / unpack / windows")
    assert s["thread_busy_split"] == {} and "get" not in s["per_load_ms"] and s["one_window"]["share"] is None
    a = storeload.summary_args(s)
    assert a["split_status"] == s["split_status"] and "load_get_ms_mean" not in a and a["load_total_ms_mean"] == 7.5
    kv = [(100.0, "[atom 00:00:00] [OFFLOAD-LOAD-PROF] rank=0 req=r0 status=ok windows=1 in_place_windows=1 "
                  "get_ms=1.0 unpack_ms=2.0 total_ms=4.0")]
    s2 = storeload.summarize(storeload.parse_loads(kv, 0, 1e9), 60.0, threads=2)
    assert "split_status" not in s2 and s2["per_load_ms"]["get"]["mean"] == 1.0


def test_capacity_inputs_through_the_run_source(tmp_path):
    from hostview import capacity, stagefit

    run = sf.build(tmp_path / "runs")
    passes, src = capacity.log_passes(str(run), sf.W0, sf.W0 + 60, sf.POINT)  # the log is UTC+8, past midnight
    want = [t for t in sf._seconds(sf.TA, sf.TB, 7.0) if sf.W0 <= t <= sf.W0 + 60]
    assert len(passes) == len(want) and passes[0][3] == 2
    assert all(abs(p[0] - t) <= 1.0 for p, t in zip(passes, want))  # whole-second stamps on host-a's clock
    assert src == f"the prefill log 'Scheduled prefill batch' ({len(want)} passes in the imported range)"
    inflight, why = capacity._env_inflight(str(run), 2, sf.POINT)
    assert inflight == 4 and why.startswith("no ATOM_PP_MAX_INFLIGHT in launch/prefill.json (ATOM main's default 0)")
    assert stagefit.token_budget(str(run)) == (
        16384.0, "ATOM main's default (no --max-num-batched-tokens in launch/prefill.json)")


def test_kit_inputs_through_the_run_source(kit_run):
    from hostview import capacity, decode_index, stagefit

    run, point = kit_run
    assert stagefit.token_budget(str(run)) == (16384.0, "p/env.txt")
    inflight, why = capacity._env_inflight(str(run), 2, point)
    assert inflight == 4 and why == "ATOM_PP_MAX_INFLIGHT=0 in p/env.txt: 2 x 2 stages (the IPC stage boundary, p/server.log)"
    cfg = decode_index.decode_config(str(run), "D0-b2")
    assert cfg is not None and cfg["seats"] == "64"


def test_decode_config_from_a_launch_snapshot(tmp_path):
    from hostview import decode_index

    run = sf.build(tmp_path / "runs")
    assert decode_index.decode_config(str(run), "D0-a") is not None  # launch/decode0.json argv
    assert decode_index.decode_config(str(run), "D7-a") is None


@pytest.fixture(scope="module")
def pr_trace(tmp_path_factory) -> str:
    """The trace of the skill run whose scrape carries ROCm/ATOM#4369's families (host_fixture.pr_families)."""
    pytest.importorskip("perfetto", reason="the perfetto package (v59.1) is not importable")
    from hostview.export.run import export_run

    tmp = tmp_path_factory.mktemp("pr")
    out = str(tmp / "pr.pftrace")
    export_run(str(sf.build(tmp / "runs", pr=True)), out, point=sf.POINT, agg_jobs=1)
    return out


def test_feed_rekey_keeps_capacity_and_stagefit(pr_trace, tp_bin):
    from hostview import capacity, stagefit
    from hostview.query import _rows, _tp

    tp = _tp(pr_trace)
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.verdict")
        st0 = {r["ts"] for r in _rows(tp, "SELECT ts FROM atom_v_stage_iv WHERE stage = 0")}
        feed = {r["ts"] for r in _rows(tp, "SELECT ts FROM atom_v_feed_iv")}
        assert st0 and feed == st0  # the scheduler's stamps are stage 0's on one scrape
        led = capacity.ledger(tp)  # the fixture is too short to fit
        assert led["inputs"]["passes_log"] == "the prefill log 'Scheduled prefill batch' (46 passes in the imported range)"
        assert led["inputs"]["inflight"] == 4 and len(feed) == 17 and len(stagefit.intervals(tp)) == 5
    finally:
        tp.close()


def test_verdict_runs_on_steps_without_the_device_timer(sp, tp_bin, tmp_path):
    import synth_trace

    verdict = sp.load("hostview.verdict")
    v = verdict.build(synth_trace.build(tmp_path / "main.pftrace", coverage=synth_trace.MAIN_COVERAGE,
                                        launches={"decode0": None}))
    dt = synth_trace.MAIN_COVERAGE["device timer decode0"]
    d = next(d for d in v.decode if d["node"] == "D0-h2")  # the node keeps its row, with the M-DT status
    assert d["fwd_ms"] is None and d["fwd_why"] == dt
    for cid in ("D3", "D4"):
        c = next(c for c in v.criteria if c.id == cid and c.scope == "D0-h2")
        assert c.passed is None and dt in c.note


def test_card_and_compare(pr_trace, sp, tp_bin):
    query, compare = sp.load("hostview.query"), sp.load("hostview.compare")
    tp = query._tp(pr_trace)
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.card")
        card = {(r["section"], r["item"]): r for r in query._rows(tp, "SELECT * FROM atom_card")}
    finally:
        tp.close()
    nm = {k[1]: r for k, r in card.items() if k[0] == "not measured"}
    families = ("pp-stage", "pd-send-phase", "deferred-free", "gc-pause", "forward-steps", "device timer")
    assert not [k for k in nm if k.startswith(families)]  # the families the scrape carries are measured
    assert nm["prefill-admission (prefill)"]["note"].startswith(
        "not measured: needs atom:prefill_admission_gate_seconds_total (ROCm/ATOM#4369 (open))")  # the stops alone
    assert card[("P->D send", "stage 0")]["value"].startswith("queue ")
    a = compare.load(pr_trace, "a")
    rows = {(r.section, r.metric, r.scope): r for r in compare.diff(a, a, 0.03)}
    eng = {k[1]: r for k, r in rows.items() if k[0] == "engine" and k[2] == "P"}
    tok = rows[("producer scheduler", "prefill computed tok/s", "P")].a
    assert tok > 0 and eng["producer computed tok/s"].a == pytest.approx(tok)  # the same track, not a point file
    assert eng["producer GPU us/token, busiest stage (engine computed tokens)"].a > 0 and not any(r.note for r in rows.values())
    cfg, _inst, notes = compare._config_diff(a, a)
    assert (cfg, notes) == ([], [])  # one run's launches against themselves

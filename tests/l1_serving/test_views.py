# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""SQL views on a synthetic trace: the inline reply wait of ATOM main's call_func (class rule 22,
the PP head replay's reply state), sends in a runner (atom.pdsend on any role; their queue and write
from the ROCm/ATOM#4348 tracepoints when the trace has them, else not measured, in the pd-send
views, the card's P->D rows and the hold) and the card's span-target rows."""

import pytest

S, MS = 1_000_000_000, 1_000_000
T0 = 1_800_000_000 * S
PASSES, SENDS = 400, 100
QUEUE_MS, STUCK_QUEUE_MS = 2, 30  # tracepoint queue (pd.submit -> pd.exec) of a send, of the stuck one
NEEDS = "not measured: needs ROCm/ATOM#4348 tracepoints or ROCm/ATOM#4369 pd_send_phase_seconds"


def _targets(sp, role: str, process: str, absent: list[tuple[str, str, str]], unused: int) -> dict:
    """The exporter's instant args for one process: span_target_summary of a drain header with 40
    armed targets, the absent (label, module, qualname) ones and `unused` in a module never imported."""
    missing = [{"fid": 100 + i, "module": m, "qualname": q, "label": lb, "why": "not found in its module"}
               for i, (lb, m, q) in enumerate(absent)]
    missing += [{"fid": 200 + i, "module": "atom.y", "qualname": f"Y.u{i}", "label": f"u{i}", "why": "module not imported"}
                for i in range(unused)]
    meta = {"targets": [{"fid": i, "label": f"t{i}"} for i in range(40)], "missing": missing, "missing_n": len(missing)}
    return {"process": process, "role": role, **sp.load("hostview.export.process").span_target_summary(meta)}


def _notes(w, listener: int, sender: int, j: int, t: int, dur: int, queue_ms: int) -> None:
    """One send's tracepoints as the exporter writes them (category tp): pd.submit on the listener queue_ms
    before the send, pd.exec as its worker starts it (inside pd.xfer), pd.done (ok) as it ends."""
    def note(track, ts, name, kind, b):
        w.instant(track, ts, name, {"tp": kind, "a": 5000 + j, "b": b, "instance": 77}, category="tp")

    note(listener, t - queue_ms * MS, "pd.submit", 8, 8)
    note(sender, t + MS // 10, "pd.exec", 9, 8)
    note(sender, t + dur - MS // 10, "pd.done", 10, 1)


# start-stamped counters (s since T0 -> value): each holds until the next stamp of its track
COUNTERS = {
    "N0 · PP stage 0 (engine metrics)": {"gpu forward ms/step": {1: 5.0, 4: 7.0, 7: 9.0},
                                         "device: compute share": {1: 0.5, 4: 0.6, 7: 0.7},
                                         "steps/s": {1: 50.0, 4: 50.0, 7: 50.0}},
    "N0 · node (host-n0)": {"rdma0 tx GB/s": {0: 1.0, 5: 5.0, 6: 1.0, 10: 1.0}},
    "N0 · Store masters (metrics)": {"master0 evicted GiB/s": {0: 0.0, 5: 2.0, 6: 0.0, 10: 0.0}},
}


def _trace(sp, path, split_reply: bool, tp: bool = False, counters: bool = False, cpu: bool = True) -> str:
    """A PP head (a pass every 20 ms: a forward RPC waiting 7 ms for its reply, then a connector RPC
    that does not wait, 0.1 ms off CPU) and a stage-0 runner sending P->D from a worker thread;
    split_reply: the wait is its own dispatch.reply_wait span (an older catalog), else inline in
    dispatch.rpc; tp: the sends' tracepoints too; counters: the COUNTERS tracks and the runner's
    forwards; cpu: the RPCs record thread CPU."""
    writer = sp.load("hostview.trace.writer")
    w = writer.TraceWriter(str(path))
    w.clock_identity(T0)
    lane = w.track(w.process(1, "run", ["role=run"], 0), "run phases")
    w.slice(lane, T0, 10 * S, "profiling window", {"what": "synthetic"})
    head_name, runner_name = "N0 · EngineCore_PP0 (head)", "N0 · TP0 (stage 0)"
    head = w.process(1000, head_name, ["node=N0", "role=pp_head_engine", "title=ATOM::EngineCore_PP0", "pid=1000", "stage=0"], 10)
    hm = w.thread(head, 1000, 1000, "MainThread")
    for i in range(PASSES):
        t = T0 + S // 10 + i * 20 * MS
        w.slice(hm, t, 10 * MS, "head.step")
        w.slice(hm, t + MS, 8 * MS, "dispatch.rpc", {"cpu_ms": 1.0, "offcpu_ms": 7.0} if cpu else {})
        w.slice(hm, t + MS, MS // 2, "dispatch.rpc_encode")  # an older catalog's child, before the wait
        if split_reply:
            w.slice(hm, t + 2 * MS, 7 * MS, "dispatch.reply_wait")
        w.slice(hm, t + 9 * MS + MS // 5, 3 * MS // 10, "dispatch.rpc", {"cpu_ms": 0.2, "offcpu_ms": 0.1} if cpu else {})
    runner = w.process(1001, runner_name, ["node=N0", "role=model_worker", "title=ATOM::TP0", "pid=1001", "stage=0", "rank=0"], 40)
    rm = w.thread(runner, 1001, 1001, "MainThread")
    sender = w.thread(runner, 1001, 1002, "pd-send-worker_0")
    listener = w.thread(runner, 1001, 1003, "mooncake-listener")
    for j in range(SENDS):
        t = T0 + S // 10 + j * 50 * MS
        w.slice(sender, t, 4 * MS, "pd.xfer", {"cpu_ms": 1.0, "offcpu_ms": 3.0})
        w.slice(sender, t + MS // 10, 35 * MS // 10, "pd.staged")
        w.slice(sender, t + MS // 5, 3 * MS, "pd.slot")
        w.slice(sender, t + 3 * MS // 10, MS, "pd.build")
        w.slice(sender, t + 3 * MS // 2, 3 * MS // 2, "pd.rdma", {"cpu_ms": 0.5, "offcpu_ms": 1.0})
        if tp:
            _notes(w, listener, sender, j, t, 4 * MS, QUEUE_MS)
    # one stuck send (>= 50 ms, >= 5x the p90): a stall event, its queue wait not measured in a runner
    stuck = T0 + S // 10 + SENDS * 50 * MS
    w.slice(sender, stuck, 80 * MS, "pd.xfer", {"cpu_ms": 1.0, "offcpu_ms": 79.0})
    if tp:
        _notes(w, listener, sender, SENDS, stuck, 80 * MS, STUCK_QUEUE_MS)
    w.instant(lane, T0, "sysprof.span targets",
              _targets(sp, "pp_head_engine", head_name, [("x.a", "atom.x", "X.a"), ("x.b", "atom.x", "X.b")], 6))
    w.instant(lane, T0, "sysprof.span targets", _targets(sp, "model_worker", runner_name, [], 12))
    for i in range(PASSES if counters else 0):  # the stage-0 runner's forward of each pass, for the head replay
        w.slice(rm, T0 + S // 10 + i * 20 * MS + 2 * MS, 6 * MS, "runner.forward")
    for i, (name, tracks) in enumerate(COUNTERS.items() if counters else ()):
        up = w.process(2000 + i, name, ["node=N0"], 50 + i)
        for track, pts in tracks.items():
            tr = w.counter_track(up, track, "")
            for t, v in pts.items():
                w.counter(tr, T0 + t * S, v)
    w.close()
    return str(path)


@pytest.fixture(params=[False, True], ids=["inline_reply", "split_reply"])
def views(request, sp, tp_bin, tmp_path):
    query = sp.load("hostview.query")
    tp = query._tp(_trace(sp, tmp_path / "t.pftrace", request.param))
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.card")
        yield request.param, lambda sql: query._rows(tp, sql)
    finally:
        tp.close()


def test_reply_wait_inside_call_func(views):
    split, q = views
    assert q("SELECT class FROM _atom_name_class WHERE name = 'dispatch.rpc'")[0]["class"] == (
        "host" if split else "compute_wait")
    head = q("SELECT compute_wait, host FROM atom_loop_split WHERE role = 'pp_head_engine'")[0]
    wait_ms = 7 if split else 7.1  # the wait span, or rule 22 on both RPCs' off-CPU time
    assert head["compute_wait"] == pytest.approx(PASSES * wait_ms * MS / (10 * S), rel=1e-6)
    reply = q("SELECT count(*) AS n, sum(dur) AS d FROM _atom_hr_hreply")[0]
    # the stand-in: each RPC's tail capped at its off-CPU time (7 ms, not the 7.5 ms tail after rpc_encode),
    # the call that does not wait 0.1 ms
    assert (reply["n"], reply["d"]) == ((PASSES, PASSES * 7 * MS) if split else (2 * PASSES, PASSES * 71 * MS // 10))
    stand_in = q("SELECT count(*) AS n FROM _atom_hr_hs WHERE name = 'dispatch.rpc (reply wait)'")[0]["n"]
    assert stand_in == (0 if split else 2 * PASSES)
    dispatch = q("SELECT value FROM atom_card WHERE item = 'head: dispatch (下发) share'")
    # the wait is no dispatch work: 33% of the window in dispatch.rpc is 5% once its reply wait is out
    assert [r["value"][:20] for r in dispatch] == (["dispatch* spans 33% "] if split else [])


def test_reply_wait_without_thread_cpu_is_the_whole_tail(sp, tp_bin, tmp_path):
    query = sp.load("hostview.query")
    tp = query._tp(_trace(sp, tmp_path / "t.pftrace", False, cpu=False))
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.headreplay")
        reply = query._rows(tp, "SELECT count(*) AS n, sum(dur) AS d FROM _atom_hr_hreply")[0]
    finally:
        tp.close()
    assert (reply["n"], reply["d"]) == (2 * PASSES, PASSES * 78 * MS // 10)  # 7.5 ms after rpc_encode, 0.3 ms


def test_pdsend_reads_a_runners_sends(views):
    _split, q = views
    s = q("SELECT role, sends, workers, queue_mean_ms FROM atom_pd_send_summary")
    assert s == [{"role": "model_worker", "sends": SENDS + 1, "workers": 1, "queue_mean_ms": None}]
    steps = {r["step"] for r in q("SELECT step FROM atom_pd_xfer_steps")}
    assert {"pd.staged", "pd.slot", "pd.build", "pd.rdma", "pd.xfer (untimed)"} <= steps
    assert q("SELECT sends, pd_send_processes FROM atom_pd_detail_inputs")[0] == {"sends": SENDS + 1, "pd_send_processes": 1}
    row = q("SELECT item, value FROM atom_card WHERE section = 'pd-send (spans)' AND ord = 1400")[0]
    assert row["item"] == "TP0 (stage 0) (sends in the runner)"
    runner = f"{NEEDS} (sends in the runner: no listener span)"
    assert f" · queue wait {runner} · 1 workers" in row["value"] and " · write " not in row["value"]
    assert q("SELECT queue_source, write_mean_ms, queue_status FROM atom_pd_send_summary") == [
        {"queue_source": None, "write_mean_ms": None, "queue_status": runner}]
    # no silent zero for the queue in the deep dive, its stall rows and finding 43 either
    detail = {r["item"]: r for r in q("SELECT item, value, note FROM atom_card WHERE section = 'pd-send detail'")}
    assert detail["TP0 (stage 0): send wall"]["note"].endswith(f"; queue wait {runner}")
    stalls = [r["value"] for k, r in detail.items() if k.startswith("stall at +")]
    per_send = "queue wait not measured (no queue on these sends: needs ROCm/ATOM#4348 tracepoints)"
    assert len(stalls) == 1 and f": {per_send}; cause: " in stalls[0]
    f43 = q("SELECT value FROM atom_card WHERE section = 'finding' AND ord = 43")
    assert len(f43) == 1 and f"; {per_send}; likely cause: " in f43[0]["value"]
    assert q("SELECT status, reason FROM atom_hold_status WHERE part = 'hand-off steps (spans)'") == [
        {"status": "not measured", "reason": "sends run in the runner (ATOM_PD_SEND_PROCESS=0): no listener or report spans there"}]
    # the card's P->D section and the hold say why, never a 0
    pd = q("SELECT item, value, note FROM atom_card WHERE section = 'P->D send'")
    assert pd == [{"item": "queue / write per send", "value": "not measured",
                   "note": f"{NEEDS}; atom:pd_send_phase_seconds not in the trace"}]
    hold = {r["ord"]: r for r in q("SELECT ord, part, ms, source, note FROM atom_hold_split WHERE node = 'N0'")}
    no_rel = "not measured (sends run in the runner (ATOM_PD_SEND_PROCESS=0): no pd.listen.release span there)"
    assert sorted(hold) == [10, 11, 23] and hold[11]["ms"] is None
    assert hold[11]["note"] == f"{NEEDS} ({SENDS + 1} sends, none with a queue wait)"
    assert hold[10]["note"] == hold[23]["note"] == no_rel and hold[10]["ms"] is hold[23]["ms"] is None
    card = {r["item"]: r for r in q("SELECT item, value, note FROM atom_card WHERE section = 'hand-off hold'")}
    assert card["B  write request -> send done (each send, all stages)"]["value"] == "not measured"


@pytest.fixture
def tp_views(sp, tp_bin, tmp_path):
    query = sp.load("hostview.query")
    tp = query._tp(_trace(sp, tmp_path / "t.pftrace", False, tp=True))
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.card")
        yield lambda sql: query._rows(tp, sql)
    finally:
        tp.close()


def test_a_runners_sends_take_queue_and_write_from_the_tracepoints(tp_views):
    q = tp_views
    x = q("SELECT queue_source, count(*) AS n, min(queue_ms) AS lo, max(queue_ms) AS hi, max(write_ms) AS w "
          "FROM atom_pd_xfer GROUP BY queue_source")
    assert x == [{"queue_source": "tracepoints", "n": SENDS + 1, "lo": pytest.approx(QUEUE_MS + 0.1),
                  "hi": pytest.approx(STUCK_QUEUE_MS + 0.1), "w": pytest.approx(79.8)}]
    (s,) = q("SELECT * FROM atom_pd_send_summary")
    queue = (SENDS * QUEUE_MS + STUCK_QUEUE_MS) / (SENDS + 1) + 0.1  # 2.38
    write = (SENDS * 3.8 + 79.8) / (SENDS + 1)  # exec -> done less no ready wait, 4.55
    assert (s["queue_source"], s["queued_sends"]) == ("tracepoints", SENDS + 1)
    assert s["queue_mean_ms"] == pytest.approx(queue) and s["queue_p90_ms"] == pytest.approx(QUEUE_MS + 0.1)
    assert s["write_mean_ms"] == pytest.approx(write) and s["write_p90_ms"] == pytest.approx(3.8)
    assert s["queue_status"] == "present (ROCm/ATOM#4348 tracepoints: pd.submit -> pd.exec, atom_pd_send_exact)"
    row = q("SELECT value, note FROM atom_card WHERE section = 'pd-send (spans)' AND ord = 1400")[0]
    assert " · queue wait 2.4 ms (p90 2.1) (tracepoints) · write 4.6 ms (p90 3.8, tracepoints) · " in row["value"]
    assert row["note"].endswith("; queue present (ROCm/ATOM#4348 tracepoints: pd.submit -> pd.exec, atom_pd_send_exact)")
    detail = {r["item"]: r for r in q("SELECT item, value, note FROM atom_card WHERE section = 'pd-send detail'")}
    vs = (SENDS * (QUEUE_MS + 0.1) + STUCK_QUEUE_MS + 0.1) / (SENDS * 4 + 80)  # 0.50
    assert detail["TP0 (stage 0): send wall"]["note"].endswith(f"; queue wait {vs:.2f}x the send wall (tracepoints)")
    stalls = [r["value"] for k, r in detail.items() if k.startswith("stall at +")]
    assert len(stalls) == 1 and "queue max 30 ms, 0 sends queued >= 100 ms" in stalls[0]
    # the card's P->D section: each stage's sends from the tracepoints, the engine's phases being absent
    pd = q("SELECT item, value, note FROM atom_card WHERE section = 'P->D send'")
    assert [(r["item"], r["value"]) for r in pd] == [("N0 stage 0", "queue 2 ms · write 4.6 ms (tracepoints, mean per send)")]
    assert pd[0]["note"].startswith(f"{SENDS + 1} sends ({SENDS + 1} paired, 0 failed); queue = pd.submit -> pd.exec")
    assert not q("SELECT 1 FROM atom_card WHERE section = 'finding' AND ord = 41")  # finding 53 judges the exact queue
    # the hold's B: the tracepoints' queue + the pd.xfer wall, per send
    (b,) = q("SELECT ms, source, note FROM atom_hold_split WHERE node = 'N0' AND ord = 11")
    assert b["ms"] == pytest.approx((SENDS * (QUEUE_MS + 4) + STUCK_QUEUE_MS + 80) / (SENDS + 1) + 0.1)
    assert b["source"] == "spans + ROCm/ATOM#4348 tracepoints (queue), profiling window"
    assert b["note"] == "pd.xfer queue + write per send (M); the last of a request's sends is later"


def test_card_span_target_rows(views):
    _split, q = views
    rows = {r["item"]: r for r in q("SELECT item, value, note FROM atom_card WHERE section = 'span targets (hook)'")}
    head, runner = rows["pp_head_engine (1 process)"], rows["model_worker (1 process)"]
    assert head["value"] == "8 of 48 missing: 2 absent from this ATOM build, 6 in modules never imported"
    assert head["note"].startswith("not expected: the catalog does not match this ATOM build")
    assert head["note"].endswith("x.a (atom.x:X.a), x.b (atom.x:X.b)")
    assert runner["value"] == "12 of 52 missing: 0 absent from this ATOM build, 12 in modules never imported"
    assert runner["note"] == "expected on this ATOM build"


def _loads_trace(sp, path) -> str:
    """A stage-1 runner that starts Store loads (kv.start_load spans), and nothing else."""
    writer = sp.load("hostview.trace.writer")
    w = writer.TraceWriter(str(path))
    w.clock_identity(T0)
    lane = w.track(w.process(1, "run", ["role=run"], 0), "run phases")
    w.slice(lane, T0, 10 * S, "profiling window", {"what": "synthetic"})
    runner = w.process(1001, "N0 · TP0 (stage 1)", ["node=N0", "role=model_worker", "title=ATOM::TP0", "pid=1001", "stage=1", "rank=0"], 40)
    th = w.thread(runner, 1001, 1003, "load-ahead")
    for j in range(5):
        w.slice(th, T0 + S + j * 100 * MS, MS, "kv.start_load")
    w.close()
    return str(path)


@pytest.mark.parametrize("overlay", [False, True], ids=["no_overlay", "overlay"])
def test_overlay_rows_say_when_no_overlay_names_them(sp, tp_bin, tmp_path, monkeypatch, overlay):
    """The rows a site's overlay names (the thread sending Store loads ahead) print 'not measured (no overlay on this
    engine build)' without one, and read 'measured' with one."""
    if overlay:
        pkg = tmp_path / "ov" / "atom_overlay"
        pkg.mkdir(parents=True)
        (pkg / "patterns.sql").write_text(
            "CREATE PERFETTO TABLE atom_overlay_pattern(module STRING, kind STRING, pattern STRING) AS\n"
            "SELECT 'storeload' AS module, 'ahead thread' AS kind, '*-ahead' AS pattern;\n")
        monkeypatch.setenv("ATOM_SYSPROF_OVERLAY", str(tmp_path / "ov"))
    else:
        monkeypatch.delenv("ATOM_SYSPROF_OVERLAY", raising=False)
    query = sp.load("hostview.query")
    tp = query._tp(_loads_trace(sp, tmp_path / "loads.pftrace"))
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.card")
        st = query._rows(tp, "SELECT part, status, reason FROM atom_storeload_status WHERE part GLOB '*(overlay)'")
        card = query._rows(tp, "SELECT value, note FROM atom_card WHERE section = 'Store load' AND item = 'loads sent ahead (overlay)'")
        lag = query._rows(tp, "SELECT DISTINCT part FROM _atom_sl_lag WHERE part GLOB 'publish -> start*'")
    finally:
        tp.close()
    if overlay:
        assert st == [{"part": "loads sent ahead (overlay)", "status": "measured", "reason": None}] and card == []
        assert lag == [{"part": "publish -> start (sent ahead)"}]
        return
    why = ("no overlay on this engine build: no atom_overlay_pattern (storeload, ahead thread) names the thread that "
           "sends loads ahead (ATOM main sends them with the batch metadata), so publish -> start is not split")
    assert st == [{"part": "loads sent ahead (overlay)", "status": "not measured", "reason": why}]
    assert card == [{"value": "not measured", "note": why}]


def _deployment_trace(sp, path) -> str:
    """Node S0-a with two aggregated servers (keys S0-a/srv0, S0-a/srv1) and node P-b with a decode keyed P-b/d0,
    each node with its KFD and node memory processes; coverage: no prefill server, no Store."""
    writer, cov = sp.load("hostview.trace.writer"), sp.load("hostview.coverage")
    w = writer.TraceWriter(str(path))
    w.clock_identity(T0)
    lane = w.track(w.process(1, "run", ["role=run"], 0), "run phases")
    w.slice(lane, T0, 10 * S, "profiling window", {"what": "synthetic"})
    for k, node in enumerate(("S0-a", "P-b")):
        kfd = w.process(100 + k, f"{node} · kfd", [f"node={node}"], 10 + k)
        w.slice(w.track(kfd, "kfd telemetry"), T0, 10 * S, "kfd sampler")
        mem = w.process(200 + k, f"{node} · node memory (kernel)", [f"node={node}"], 20 + k)
        w.counter(w.counter_track(mem, "compaction stalls/s", "1/s"), T0, 0.0)
    for k, key in enumerate(("S0-a/srv0", "S0-a/srv1", "P-b/d0")):
        up = w.process(300 + k, f"{key} · decode engine (engine metrics)", [f"node={key}"], 30 + k)
        w.counter(w.counter_track(up, "decode steps/s", "1/s"), T0, 10.0)
    cov.write(w, lane, T0, {"pp-stage": "not applicable: no prefill server in the deployment",
                            "store lookups srv0": "not applicable: no Store in the deployment"})
    w.close()
    return str(path)


def test_health_and_the_card_read_the_deployments_nodes(sp, tp_bin, tmp_path):
    """KFD and node memory are a node's: a server key <node>/<server> is its node's, and an aggregated node (S<i>) is
    read too. The card's producer, hand-off and Store sections read not applicable where the deployment has none."""
    query = sp.load("hostview.query")
    tp = query._tp(_deployment_trace(sp, tmp_path / "d.pftrace"))
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.health")
        rec = query._rows(tp, "SELECT node, kfd, kfd_sampled_s, memory FROM atom_health_recorded ORDER BY node")
        tp.query("INCLUDE PERFETTO MODULE atom.card")
        card = query._rows(tp, "SELECT section, item, value, note FROM atom_card WHERE section IN ('capacity', "
                             "'hand-off hold', 'PP head (replay)', 'Store load')")
    finally:
        tp.close()
    assert rec == [{"node": "P-b", "kfd": 1, "kfd_sampled_s": 10.0, "memory": 1},
                   {"node": "S0-a", "kfd": 1, "kfd_sampled_s": 10.0, "memory": 1}]
    assert {r["section"] for r in card} == {"capacity", "hand-off hold", "PP head (replay)", "Store load"}
    for r in card:
        want = "no Store in the deployment" if r["section"] == "Store load" else "no prefill server in the deployment"
        assert (r["value"], r["note"]) == ("not applicable", f"not applicable: {want}"), r


def test_the_hold_names_the_absent_gauge_when_requests_finish(sp, tp_bin, tmp_path):
    """A producer whose scheduler finishes requests but exports neither the deferred-free gauge nor its legs: the
    hold reads not measured naming both metrics, never 'no finished requests'."""
    writer, query = sp.load("hostview.trace.writer"), sp.load("hostview.query")
    w = writer.TraceWriter(str(tmp_path / "h.pftrace"))
    w.clock_identity(T0)
    lane = w.track(w.process(1, "run", ["role=run"], 0), "run phases")
    w.slice(lane, T0, 10 * S, "profiling window", {"what": "synthetic"})
    tr = w.counter_track(w.process(100, "P-b · scheduler (engine metrics)", ["node=P-b"], 10), "requests finished/s")
    for k in range(-1, 12):
        w.counter(tr, T0 + k * S, 20.0)
    w.close()
    tp = query._tp(str(tmp_path / "h.pftrace"))
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.hold")
        (row,) = query._rows(tp, "SELECT status, reason FROM atom_hold_status "
                               "WHERE part = 'hold per finished request (engine metrics)'")
    finally:
        tp.close()
    assert row == {"status": "not measured", "reason": "no requests_deferred_free gauge (atom:requests_deferred_free) "
                   "and no deferred free held leg=* tracks (atom:requests_deferred_free_seconds_total, "
                   "ROCm/ATOM#4369 (open))"}


def test_router_health_burst_seconds_need_a_run_queue(sp, tp_bin, tmp_path):
    """No run-queue series (no sched CSV): the router / client health row's run-queue burst seconds read n/a, not 0."""
    writer, query = sp.load("hostview.trace.writer"), sp.load("hostview.query")
    w = writer.TraceWriter(str(tmp_path / "r.pftrace"))
    w.clock_identity(T0)
    lane = w.track(w.process(1, "run", ["role=run"], 0), "run phases")
    w.slice(lane, T0, 10 * S, "profiling window", {"what": "synthetic"})
    tr = w.counter_track(w.process(100, "P-b · router / client health", ["node=P-b"], 10), "requests started/s")
    for k in range(10):
        w.counter(tr, T0 + k * S, 5.0)
    w.close()
    tp = query._tp(str(tmp_path / "r.pftrace"))
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.card")
        (row,) = query._rows(tp, "SELECT note FROM atom_card WHERE section = 'router / client health' AND item GLOB 'window (*'")
    finally:
        tp.close()
    assert "run-queue max router / API server / client n/a / n/a / n/a ms (n/a burst s)" in row["note"]


def test_the_hold_names_an_absent_finished_rate(sp, tp_bin, tmp_path):
    """A scheduler with the deferred-free gauge but no requests finished/s track: the hold names the absent metric,
    never 'no finished requests in the window'."""
    writer, query = sp.load("hostview.trace.writer"), sp.load("hostview.query")
    w = writer.TraceWriter(str(tmp_path / "f.pftrace"))
    w.clock_identity(T0)
    lane = w.track(w.process(1, "run", ["role=run"], 0), "run phases")
    w.slice(lane, T0, 10 * S, "profiling window", {"what": "synthetic"})
    tr = w.counter_track(w.process(100, "P-b · scheduler (engine metrics)", ["node=P-b"], 10), "requests_deferred_free")
    for k in range(-1, 12):
        w.counter(tr, T0 + k * S, 3.0)
    w.close()
    tp = query._tp(str(tmp_path / "f.pftrace"))
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.hold")
        (row,) = query._rows(tp, "SELECT status, reason FROM atom_hold_status "
                               "WHERE part = 'hold per finished request (engine metrics)'")
    finally:
        tp.close()
    assert row == {"status": "not measured",
                   "reason": "no requests finished/s track (atom:requests_finished_total absent from the scrape)"}


def test_one_definition_spans_views_read_the_interval_after_a_stamp(sp, tp_bin, tmp_path):
    """The head replay's engine G and head share per interval, and a stall's NIC and Store eviction rates, take each
    counter value over [its stamp, the next stamp)."""
    query = sp.load("hostview.query")
    tp = query._tp(_trace(sp, tmp_path / "t.pftrace", False, counters=True))
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.card")
        q = lambda sql: query._rows(tp, sql)  # noqa: E731
        g = {r["l"]: r["g"] for r in q("SELECT l, g FROM _atom_hr_fwd")}
        iv = q("SELECT ts, ts_next, dt, replay_idle FROM atom_head_share_iv")
        gaps = q("SELECT ts, ts_end FROM atom_hr_gap")
        (st,) = q("SELECT dur_ms, nic_tx_gb_per_s, nic_tx_window_gb_per_s, store_evicted_gib_s, "
                  "window_store_evicted_gib_s FROM atom_pd_send_stalls")
    finally:
        tp.close()
    inside = {lo: [x for lo2, x in ((((t - T0) // S), x) for t, x in g.items()) if lo2 in range(lo, lo + 3)]
              for lo in (1, 4)}
    assert inside[1] and set(inside[1]) == {5 * MS} and inside[4] and set(inside[4]) == {7 * MS}
    assert [(r["ts"] - T0, r["ts_next"] - T0) for r in iv] == [(1 * S, 4 * S), (4 * S, 7 * S)]
    for r in iv:  # the replayed idle inside [ts, ts_next)
        idle = sum(max(0, min(x["ts_end"], r["ts_next"]) - max(x["ts"], r["ts"])) for x in gaps)
        assert r["replay_idle"] == pytest.approx(idle / S / r["dt"])
    # the stuck send at +5.1 s is inside the [5, 6) s NIC burst and Store eviction: 5 GB/s, 2 GiB/s over its +-5 s
    assert (st["nic_tx_gb_per_s"], st["nic_tx_window_gb_per_s"]) == (pytest.approx(5.0), pytest.approx(1.4))
    assert st["store_evicted_gib_s"] == pytest.approx(2.0 / (st["dur_ms"] / 1e3 + 10))
    assert st["window_store_evicted_gib_s"] == pytest.approx(0.2)


def _hold_rows(sp, path, recv: bool) -> dict:
    """atom_hold_chain's push rows of a pushing producer: a head lap every 10 ms, poll [2, 6] ms with its ingest
    apply [4.5, 5] ms, and one report a lap. recv: the poll holds poll.recv_kv_status [3.5, 4] ms and every report
    ends at 4.2 ms (after the read, inside the poll); else no read span and the reports end at 1 ms (even laps) or 3 ms
    (odd laps: inside the poll)."""
    writer, query = sp.load("hostview.trace.writer"), sp.load("hostview.query")
    w = writer.TraceWriter(str(path))
    w.clock_identity(T0)
    lane = w.track(w.process(1, "run", ["role=run"], 0), "run phases")
    w.slice(lane, T0, 10 * S, "profiling window", {"what": "synthetic"})
    head = w.thread(w.process(1000, "N0 · EngineCore_PP0 (head)", ["node=N0", "role=pp_head_engine", "pid=1000", "stage=0"], 10),
                    1000, 1000, "MainThread")
    send = w.process(1100, "N0 · pd-send pp0", ["node=N0", "role=kv_sender", "pid=1100", "stage=0"], 140)
    listener, worker = w.thread(send, 1100, 1101, "mooncake-listener"), w.thread(send, 1100, 1102, "pd-send-worker_0")
    for i in range(100):
        t = T0 + S // 10 + i * 10 * MS
        w.slice(head, t + 2 * MS, 4 * MS, "poll")
        if recv:
            w.slice(head, t + 7 * MS // 2, MS // 2, "poll.recv_kv_status")
        w.slice(head, t + 9 * MS // 2, MS // 2, "poll.apply")
        w.slice(listener, t, MS // 10, "pd.listen.release")
        end = t + (21 * MS // 5 if recv else (3 if i % 2 else 1) * MS)
        w.slice(worker, end - MS // 2, MS // 2, "pd.report", {"kind": 4})
        w.slice(worker, end - MS // 4, MS // 4, "pd.report.push", {"ok": 1})
    w.close()
    tp = query._tp(str(path))
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.hold")
        rows = query._rows(tp, "SELECT part, n, mean_ms FROM atom_hold_chain WHERE path = 'push'")
    finally:
        tp.close()
    return {r["part"]: (r["n"], round(r["mean_ms"], 6)) for r in rows}


def test_the_hold_reads_the_heads_poll_as_its_kv_status_read(sp, tp_bin, tmp_path):
    """No poll.recv_kv_status span: the push path's pickup reads the poll, a report picked up by the poll's end
    and the apply searched from its start."""
    # picked up at the poll's end: 5 / 3 ms; its apply 2.5 ms after the poll's start, 3.5 / 1.5 ms after the report
    assert _hold_rows(sp, tmp_path / "k.pftrace", recv=False) == {
        "report -> head kv_status read (push)": (100, 4.0), "kv_status read -> head apply (push)": (100, 2.5),
        "report -> head apply (push)": (100, 2.5)}


def test_the_hold_keeps_reading_poll_recv_kv_status_when_the_trace_has_it(sp, tp_bin, tmp_path):
    """A report that ends after the head's read but inside its poll waits for the next lap's read (9.3 ms), never
    the poll's end (1.8 ms); the last lap's report has no later read."""
    assert _hold_rows(sp, tmp_path / "r.pftrace", recv=True) == {
        "report -> head kv_status read (push)": (99, 9.3), "kv_status read -> head apply (push)": (99, 0.5),
        "report -> head apply (push)": (99, 10.3)}

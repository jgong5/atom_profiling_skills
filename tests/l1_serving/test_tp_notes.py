# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ROCm/ATOM#4348's tracepoint formats in the reader, on synthetic notes: pd.submit / pd.exec / pd.done carry the
consumer TP rank in b's high 32 bits and each rank's sends pair on their own; a note of an older patch (b < 2^32)
reads rank 0 and still pairs; pp.batch noted before the fan-out gives a transit >= 0."""

import pytest

S, MS = 1_000_000_000, 1_000_000
T0 = 1_800_000_000 * S


class _Notes(list):
    """Decoded notes as the drain reader hands them: (ts, slot, kind, a, b) rows and the drain header's names."""

    def __init__(self, rows):
        super().__init__(rows)
        self.names = {}


def _build(sp, path) -> tuple[str, list, dict]:
    """A P head, a pd-send process (a listener and two workers), a D EngineCore and a PP stage 1 on one P node;
    transfer K written by consumer TP ranks 0 and 1 (each its own submit / exec / done, crossing on the workers),
    transfer K2 in an older patch's format, one PP pass. Returns (trace, links, the note index by name)."""
    T = sp.load("hostview.export.tpnotes")
    writer = sp.load("hostview.trace.writer")
    TpNotes = sp.load("hostview.export.tpnotes").TpNotes
    K, K2 = T.key("10.0.0.1", 7000, 42), T.key("10.0.0.1", 7000, 43)
    lives = {  # (node, name, labels, pid): {thread name: [(ms after T0, kind, a, b, note name)]}
        (0, "P-h1 · EngineCore_PP0 (head)", ("node=P-h1", "role=pp_head", "stage=0"), 100): {"MainThread": [
            (1, T.REQ_ARRIVE, 42, T.key("r1"), ""), (2, T.REQ_ADMIT, 42, 1000, ""), (50, T.D_FIRST, 42, 0, ""),
            (51, T.PD_HANDOFF, 42, K, "handoff"), (200, T.PP_BATCH, 5, 3, "batch")]},
        (0, "P-h1 · EngineCore_PP1", ("node=P-h1", "role=pp_stage", "stage=1"), 200): {"MainThread": [
            (200.05, T.PP_STAGE_RECV, 5, 1, "recv"), (210, T.PP_STAGE_DONE, 5, 0, "")]},
        (0, "P-h1 · pd-send pp0", ("node=P-h1", "role=pd_send", "stage=0"), 300): {
            "listener": [(55, T.PD_SUBMIT, K, 0 << 32 | 4, "sub0"), (56, T.PD_SUBMIT, K, 1 << 32 | 4, "sub1"),
                         (100, T.PD_SUBMIT, K2, 4, "sub_old")],
            "worker_a": [(57, T.PD_EXEC, K, 1 << 32 | 4, "ex1"), (67, T.PD_DONE, K, 1 << 32 | 1, "done1"),
                         (101, T.PD_EXEC, K2, 4, "ex_old"), (105, T.PD_DONE, K2, 1, "done_old")],
            "worker_b": [(58, T.PD_EXEC, K, 0 << 32 | 4, "ex0"), (70, T.PD_DONE, K, 0 << 32 | 1, "done0")]},
        (1, "D0-h2 · EngineCore", ("node=D0-h2", "role=engine_core"), 400): {"MainThread": [
            (52, T.REQ_ARRIVE, 9, T.key("r1"), ""), (53, T.REQ_ADMIT, 9, 1000, ""), (54, T.D_RECV, K, 9, "d_recv"),
            (80, T.D_LANDED, 9, 500 << 32 | 1000, "landed"), (90, T.D_FIRST, 9, 0, "")]},
    }
    w = writer.TraceWriter(str(path))
    w.clock_identity(T0)
    lane = w.track(w.process(1, "run", ["role=run"], 0), "run phases")
    w.slice(lane, T0, 10 * S, "profiling window", {"what": "synthetic"})
    tpn = TpNotes()
    for (node, name, labels, pid), threads in lives.items():
        up = w.process(pid, name, [*labels, f"pid={pid}"], pid)
        tracks = {pid + i: w.thread(up, pid, pid + i, tn) for i, tn in enumerate(threads)}
        rows = sorted((round(ms * MS), i, kind, a, b) for i, tn in enumerate(threads)
                      for ms, kind, a, b, _ in threads[tn])
        spans = {"notes": _Notes(rows), "meta": {"host": f"h{node}", "pid": pid, "start_ticks": 7},
                 "mono_to_epoch": T0, "stats": {}}
        tpn.add(spans, name, node, name.split(" · ")[0], (T0, T0 + 10 * S),
                {i: pid + i for i in range(len(threads))}, tracks.__getitem__)
    order = {(ts - T0, kind, a, b): i for i, (ts, kind, a, b) in enumerate(zip(tpn.ts, tpn.kind, tpn.a, tpn.b))}
    idx = {nm: order[(round(ms * MS), kind, a, b)] for threads in lives.values() for notes in threads.values()
           for ms, kind, a, b, nm in notes if nm}
    links = tpn.links()
    tpn.write(w)
    w.close()
    return str(path), links, idx


@pytest.fixture
def notes(sp, tp_bin, tmp_path):
    query = sp.load("hostview.query")
    path, links, idx = _build(sp, tmp_path / "tp.pftrace")
    tp = query._tp(path)
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.tp_summary")
        yield (lambda sql: query._rows(tp, sql)), links, idx
    finally:
        tp.close()


def test_two_consumer_ranks_pair_their_own_sends(notes):
    q, _links, _idx = notes
    rows = q("SELECT ctp, thread, queue_ms, write_ms, blocks, ok, sends FROM atom_pd_send_exact "
             "WHERE exec_ts - (SELECT ts FROM atom_window) < 90000000 ORDER BY ctp")
    assert [(r["ctp"], r["thread"], r["blocks"], r["ok"], r["sends"]) for r in rows] == [
        (0, "worker_b", 4, 1, 1), (1, "worker_a", 4, 1, 1)]
    assert [r["queue_ms"] for r in rows] == [pytest.approx(3.0), pytest.approx(1.0)]  # 55 -> 58, 56 -> 57
    assert [r["write_ms"] for r in rows] == [pytest.approx(12.0), pytest.approx(10.0)]
    (c,) = q("SELECT sends, sends_paired, blocks_sent, crit_submit - (SELECT ts FROM atom_window) AS sub, "
             "notify_landing_ms, complete FROM atom_req_chain")
    assert (c["sends"], c["sends_paired"], c["blocks_sent"], c["sub"], c["complete"]) == (2, 1, 8, 55 * MS, 1)
    assert c["notify_landing_ms"] == pytest.approx(10.0)  # the last done of either rank (70 ms) -> landed (80 ms)
    (st,) = q("SELECT sends, paired, failed, blocks_mean FROM atom_tp_pd_send_stage")
    assert (st["sends"], st["paired"], st["failed"], st["blocks_mean"]) == (3, 3, 0, 4.0)
    args = {r["ctp"]: r["blocks"] for r in q(
        "SELECT EXTRACT_ARG(arg_set_id, 'debug.ctp') AS ctp, EXTRACT_ARG(arg_set_id, 'debug.blocks') AS blocks "
        "FROM slice WHERE name = 'pd.exec'")}
    assert args == {0: 4, 1: 4}  # the note's own args decode b


def test_an_older_note_reads_rank_0_and_still_pairs(notes):
    q, _links, _idx = notes
    (r,) = q("SELECT ctp, queue_ms, write_ms, blocks, ok FROM atom_pd_send_exact "
             "WHERE exec_ts - (SELECT ts FROM atom_window) = 101000000")
    assert (r["ctp"], r["blocks"], r["ok"]) == (0, 4, 1)
    assert (r["queue_ms"], r["write_ms"]) == (pytest.approx(1.0), pytest.approx(4.0))


def test_flows_link_each_ranks_submit_to_its_exec(notes):
    _q, links, i = notes
    assert {(a, b) for a, b, what in links if what == "queue"} == {
        (i["sub0"], i["ex0"]), (i["sub1"], i["ex1"]), (i["sub_old"], i["ex_old"])}
    assert {(a, b) for a, b, what in links if what == "write"} == {
        (i["ex0"], i["done0"]), (i["ex1"], i["done1"]), (i["ex_old"], i["done_old"])}
    assert {(a, b) for a, b, what in links if what == "ask"} == {(i["d_recv"], i["sub0"]), (i["d_recv"], i["sub1"])}
    assert [(a, b) for a, b, what in links if what == "landing"] == [(i["done0"], i["landed"])]


def test_pp_batch_before_the_fan_out_has_no_negative_transit(notes):
    q, links, i = notes
    (r,) = q("SELECT stage, rows, transit_ms, fwd_ms FROM atom_pp_pass")
    assert (r["stage"], r["rows"]) == (1, 3) and r["transit_ms"] == pytest.approx(0.05) and r["transit_ms"] >= 0
    assert r["fwd_ms"] == pytest.approx(9.95)
    assert (i["batch"], i["recv"], "pp.recv") in links


def test_constants_equal_atom(sp):
    atom = pytest.importorskip("atom.utils.tracepoints")
    decoder = sp.load("hostview.export.tpnotes")
    assert decoder.NAMES == atom.NAMES
    for name in atom.NAMES.values():
        symbol = name.upper().replace(".", "_")
        assert getattr(decoder, symbol) == getattr(atom, symbol)
    for parts in [(), (7,), ("node", 42, 123)]:
        assert decoder.key(*parts) == atom.key(*parts)

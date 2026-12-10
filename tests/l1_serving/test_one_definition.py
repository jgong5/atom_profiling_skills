# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""One definition: every counter value holds from its ts to the next, as Perfetto draws it (the importer's rates
at their interval's start, the views read the interval after a stamp), and every cut-off is one row of
``atom.thresholds: atom_threshold`` that the card's findings and the verdict both read."""

import gzip
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import host_fixture as sf

S = 1_000_000_000


class _W:
    """A TraceWriter stand-in that keeps each counter track's (ts, value) points."""

    def __init__(self):
        self.pts: dict[str, list] = {}

    def counter_track(self, parent, name, unit=""):
        self.pts[name] = []
        return name

    def counter(self, tr, ts, value):
        self.pts[tr].append((ts, value))


def _importer(w):
    from hostview.export.importer import RunImporter

    imp = object.__new__(RunImporter)  # the writers alone: no run directory
    imp.w = w
    return imp


def test_one_definition_a_step_lands_at_the_same_ts():
    """A counter whose rate steps from 1/s to 3/s at t = 10 s, scraped every 10 s, and the same rates held over
    their intervals: both write the step at 10 s."""
    from hostview.export.process import _held_counter

    w = _W()
    samples = [(0.0, {"x": 0.0}), (10.0, {"x": 10.0}), (20.0, {"x": 40.0})]
    _importer(w)._emit_rate(1, "rate", "1/s", samples, lambda m: m["x"])
    _held_counter(w, w.counter_track(1, "held"), [(0.0, 10.0, 1.0), (10.0, 20.0, 3.0)])
    assert w.pts["rate"] == [(0, 1.0), (10 * S, 3.0)]
    assert [p for p in w.pts["held"] if p[1] == 3.0] == [(10 * S, 3.0)]


def _window_trace(path: Path, t_end: float, tracks: dict[str, list], process: str = "N-a · probe") -> str:
    """A trace with a 'profiling window' [0, t_end] s and one process's counter tracks of (ts ns, value) points."""
    from hostview.trace.writer import TraceWriter

    w = TraceWriter(str(path))
    w.clock_identity(0)
    w.slice(w.track(w.process(1, "run", ["role=run"], 0), "run phases"), 0, int(t_end * S), "profiling window", {})
    up = w.process(2, process, ["node=N-a"], 1)
    for name, pts in tracks.items():
        tr = w.counter_track(up, name, "")
        for ts, v in pts:
            w.counter(tr, ts, v)
    w.close()
    return str(path)


def test_one_definition_a_rate_holds_across_a_gap(tmp_path, tp_bin):
    """A mean whose denominator does not move over [10, 20) s and a counter reset over [10, 20) s: neither writer
    stamps that interval, so the rate stamped at 0 s holds over [0, 20) s."""
    from hostview.query import _rows, _tp

    w = _W()
    imp = _importer(w)
    t = [0.0, 10.0, 20.0, 30.0]
    mean = [{"n": 0.0, "d": 0.0}, {"n": 50.0, "d": 10.0}, {"n": 50.0, "d": 10.0}, {"n": 150.0, "d": 20.0}]
    imp._emit_ratio(1, "mean", "", list(zip(t, mean)), lambda m: m["n"], lambda m: m["d"])
    imp._emit_rate(1, "rate", "1/s", list(zip(t, [{"x": 0.0}, {"x": 10.0}, {"x": 2.0}, {"x": 32.0}])), lambda m: m["x"])
    assert w.pts == {"mean": [(0, 5.0), (20 * S, 10.0)], "rate": [(0, 1.0), (20 * S, 3.0)]}
    tp = _tp(_window_trace(tmp_path / "gap.pftrace", 30.0, w.pts))
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.base")
        iv = {(r["track"], r["ts"]): (r["dur"], r["value"])
              for r in _rows(tp, "SELECT track, ts, dur, value FROM atom_proc_counter_iv")}
    finally:
        tp.close()
    assert iv == {("mean", 0): (20 * S, 5.0), ("mean", 20 * S): (10 * S, 10.0),
                  ("rate", 0): (20 * S, 1.0), ("rate", 20 * S): (10 * S, 3.0)}


@pytest.fixture(scope="module")
def pr_trace(tmp_path_factory) -> str:
    """The skill run with ROCm/ATOM#4369's families (the producer's 'Gates closed' summaries among them)."""
    pytest.importorskip("perfetto", reason="the perfetto package (v59.1) is not importable")
    from hostview.export.run import export_run

    tmp = tmp_path_factory.mktemp("one-def-pr")
    out = str(tmp / "pr.pftrace")
    export_run(str(sf.build(tmp / "runs", pr=True)), out, point=sf.POINT, agg_jobs=1)
    return out


# track -> its first source sample's time and how far its stamp may be from it (log lines carry whole seconds): each
# moved writer stamps there, not at the next sample
FIRST = {
    "steps/s": (sf.TA, 0.5),  # _emit_rate on the producer's scrape (prefill: the first target of a round)
    "gpu forward ms/step (tp_rank 0)": (sf.TA + 0.05, 0.5),  # _emit_ratio on decode0's
    "prefill passes per interval (server.log)": (sf.TA, 0.5),  # per scrape interval
    "prefill small-pass share (< 16,320 new tok)": (sf.TA, 0.5),
    "rdma0 tx GB/s": (sf.TA, 0.5),  # the node sampler's NIC rows, 1 s
    "cpu cores": (sf.TA - 1.0, 0.5),  # the sched rows' rate covers the tick before the row
    "admission gate closed share gate=kv": (sf.TA + 3, 1.5),  # the 10 s 'Engine 000' summaries
    "gate closed s per summary gate=kv": (sf.TA + 3, 1.5),
    "prefix cache evicted blocks/s": (sf.TA, 1.5),  # decode1's 15 s '[Cache Pool]' lines
    "stranded objects/min (lookup stats)": (sf.W0 - 60, 1.5),  # the producer's per-minute lookup stats
}


def test_one_definition_every_moved_writer_stamps_its_intervals_start(pr_trace, tp_bin):
    from hostview.query import _rows, _tp

    tp = _tp(pr_trace)
    try:
        first = {r["track"]: (r["ts"] / S, r["value"]) for r in _rows(
            tp, "SELECT t.name AS track, c.ts, c.value FROM counter c JOIN process_counter_track t ON c.track_id = t.id "
                "WHERE c.ts = (SELECT min(x.ts) FROM counter x JOIN process_counter_track y ON x.track_id = y.id "
                "WHERE y.name = t.name)")}
    finally:
        tp.close()
    off = {k: round(first[k][0] - t, 2) for k, (t, tol) in FIRST.items() if k in first and abs(first[k][0] - t) > tol}
    assert set(FIRST) <= set(first) and not off, off
    # the first summary's period starts at the first line: its value is the second line's closed seconds
    assert first["gate closed s per summary gate=kv"][1] == pytest.approx(1.3)


def _varying(orig):
    """The fixture's scrape with series that move every round k: the producer's new tokens 1000 (k + 1) in
    [k, k + 1), its waiting gauge k, every KV usage gauge k / 100 and each decode's running gauge k."""
    def scrape(k, t):
        out = orig(k, t)
        out["prefill"].update({"atom:prefill_batch_tokens_sum": 500.0 * k * (k + 1), "atom:requests_waiting": k,
                               "atom:kv_cache_usage_ratio": k / 100})
        for d in ("decode0", "decode1"):
            out[d].update({'atom:scheduler_requests{state="running"}': k, "atom:kv_cache_usage_ratio": k / 100})
        return out
    return scrape


@pytest.fixture(scope="module")
def varying(tmp_path_factory):
    pytest.importorskip("perfetto", reason="the perfetto package (v59.1) is not importable")
    from hostview.export.run import export_run

    mp = pytest.MonkeyPatch()
    mp.setattr(sf, "_scrape", _varying(sf._scrape))
    try:
        tmp = tmp_path_factory.mktemp("one-def-var")
        out = str(tmp / "var.pftrace")
        export_run(str(sf.build(tmp / "runs", pr=True)), out, point=sf.POINT, agg_jobs=1)
    finally:
        mp.undo()
    return out


def _k(ts: int) -> int:
    """The scrape round of a stamp (rounds every 10 s from TA; a target's own offset is under 0.2 s)."""
    return round((ts / S - sf.TA) / 10)


def test_one_definition_views_read_the_interval_after_a_stamp(varying, tp_bin):
    """The verdict, capacity, decode-bin and stage-fit views take a rate from [ts, ts_next) and a gauge at an
    interval's end from its sample at ts_next."""
    from hostview.query import _rows, _tp

    tp = _tp(varying)
    try:
        for m in ("verdict", "capacity", "decode_bins", "stagefit"):
            tp.query(f"INCLUDE PERFETTO MODULE atom.{m}")
        feed = _rows(tp, "SELECT * FROM atom_v_feed_iv")
        head = _rows(tp, "SELECT * FROM atom_cap_head_scrape")
        dec = _rows(tp, "SELECT node, ts, ts_next, running FROM atom_v_decode_iv")
        bins = _rows(tp, "SELECT node, ts, kv_usage FROM atom_decode_iv_n")
        sf30 = _rows(tp, "SELECT ts, ts_end, tok FROM atom_sf_iv")
    finally:
        tp.close()
    assert feed and head and dec and bins and sf30
    for r in feed:
        k = _k(r["ts"])
        assert _k(r["ts_next"]) == k + 1
        assert (r["tok_per_s"] * r["dt"], r["waiting_end"], r["kv_used"]) == (
            pytest.approx(1000 * (k + 1)), k + 1, pytest.approx((2 * k + 1) / 200))
    assert all(h["tok"] == pytest.approx(1000 * (_k(h["ts"]) + 1)) for h in head)
    ends = {(d["node"], d["ts"]): _k(d["ts_next"]) for d in dec}
    assert all(d["running"] == _k(d["ts_next"]) for d in dec)
    assert all(b["kv_usage"] == pytest.approx(ends[(b["node"], b["ts"])] / 100) for b in bins)
    for r in sf30:  # the new tokens of [ts, ts_end): the cumulative counter's difference at its two scrapes
        a, b = _k(r["ts"]), _k(r["ts_end"])
        assert r["tok"] == pytest.approx(500 * (b * (b + 1) - a * (a + 1)))


# -- one threshold table ---------------------------------------------------------------------------
def test_one_definition_every_target_and_cut_off_is_one_row(tmp_path, tp_bin):
    """The table the verdict loads is the one the card reads, a name is one row, and every criterion target names
    one."""
    from hostview import criteria, query

    tp = query._tp(_window_trace(tmp_path / "t.pftrace", 1.0, {}))
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.thresholds")
        rows = query._rows(tp, "SELECT name, value FROM atom_threshold")
        th = query._rows(tp, "SELECT atom_th('pd_send.queue_over_write') AS x")[0]["x"]
    finally:
        tp.close()
    names = [r["name"] for r in rows]
    assert len(names) == len(set(names)) and {r["name"]: r["value"] for r in rows} == query.thresholds()
    assert th == query.thresholds()["pd_send.queue_over_write"]
    assert not [r.id for r in criteria.CRITERIA if r.target and r.target not in names]
    # atom_th returns NULL for a name without a row: every name the SQL reads has one
    read = {n for f in query.SQL_PKG.parent.rglob("*.sql") for n in re.findall(r"atom_th\('([^']+)'\)", f.read_text())}
    assert read and not read - set(names), read - set(names)


def _moved_sql(tmp_path: Path, moved: dict) -> Path:
    """A copy of the SQL packages with each moved row at its new value; returns the atom package."""
    from hostview import query

    shutil.copytree(query.SQL_PKG.parent, tmp_path / "sql")
    p = tmp_path / "sql" / "atom" / "thresholds.sql"
    t = p.read_text()
    for name, x in moved.items():
        t, n = re.subn(rf"\('{re.escape(name)}', [^,]+,", f"('{name}', {x!r},", t)
        assert n == 1, name
    p.write_text(t)
    return p.parent


# the Python readers of the table, run in a process whose table is the moved copy (argv[1]): each module reads it
# once, at import or at its call
READERS = """
import contextlib, io, json, sys
from pathlib import Path
from types import SimpleNamespace as N
sys.path[:0] = json.loads(sys.argv[2])
from hostview import query
query.SQL_PKG = Path(sys.argv[1])
from hostview import capacity, cli, compare, criteria, verdict
from hostview.export import importer
k = N(prod=True, fb=0.5, tok=100.0, stage=lambda x: x)
v = N(health={"kfd_nodes": ["P-a"], "memory": {}, "memory_missing": [], "gpu_processes": {"P-a": 1},
              "evicted": [{"node": "P-a", "process": "p", "share": 0.03, "onset_epoch": None}]}, notes=[])
verdict._health_notes(v)
out = io.StringIO()
with contextlib.redirect_stdout(out), contextlib.suppress(SystemExit):
    cli.main(["verdict", "-h"])
print(json.dumps({"p1": criteria._p1(k, None), "p7": criteria._p7(k, N(value=1.06)), "fit_r2": capacity.FIT_MIN_R2,
                  "store": capacity.STORE_SHORT, "slow": compare.SLOW, "v1": compare.V1_SHARE,
                  "kfd": importer.KFD_EVICTED, "help": " ".join(out.getvalue().split()), "note": v.notes[0],
                  "runs": importer.RunImporter._eviction_runs({0: 1.0, 1: 1.5})}))
"""


def test_one_definition_every_reader_takes_its_row(tmp_path):
    """With the table's rows moved, P1's and P7's gains, the capacity ledger's fit and Store cut-offs, compare's slow
    node and V1 cut-offs, the importer's kfd count and eviction runs, the verdict's eviction note and the --held-ok
    help read the moved values."""
    moved = {"stage_f": 0.93, "per_token_vs_reference": 1.07, "fit_r2": 0.7, "store_usable_share": 0.9,
             "decode_slow_index": 1.05, "kfd_evicted_share": 0.02, "held_ok": 0.6}
    pkg = _moved_sql(tmp_path, moved)
    r = json.loads(subprocess.run([sys.executable, "-c", READERS, str(pkg), json.dumps(sys.path)], check=True,
                                  capture_output=True, text=True).stdout)
    assert r["p1"] == [pytest.approx(0.43), "binding stage F to 0.93"]
    assert r["p7"] == [None, ""]  # 1.06 x the reference is under the moved 1.07
    assert (r["fit_r2"], r["store"], r["v1"], r["kfd"]) == (0.7, 0.9, 0.02, 0.02)
    assert r["slow"] == {"producer": 1.07, "decode": 1.05}
    assert "(default 0.6, calibrated on one workload" in r["help"]
    assert "1 of 1 GPU processes above 2% of the window" in r["note"]
    assert r["runs"] == [[1, 1, 1.5]]  # a minute is in a run past 2% of it (1.2 s), so minute 0's 1 s is not


@pytest.mark.parametrize("cut", [0.05, 0.5])
def test_one_definition_metrics_read_the_client_errors_row(tmp_path, tp_bin, monkeypatch, cut):
    """A client failing 1 of the 10 requests it starts a second (0.1 a request, no 5xx): compare's client errors row
    shows past a 0.05 cut-off, named by it, and not past 0.5."""
    from hostview import query

    ticks = range(10)
    trace = _window_trace(tmp_path / "rh.pftrace", 10.0, {"requests started/s": [(k * S, 10.0) for k in ticks],
                                                          "client request errors/s": [(k * S, 1.0) for k in ticks]},
                          "N-a · router / client health")
    monkeypatch.setattr(query, "SQL_PKG", _moved_sql(tmp_path, {"errors_per_request": cut}))
    tp = query._tp(trace)
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.metrics")
        rows = query._rows(tp, "SELECT metric, value FROM atom_metrics WHERE metric GLOB 'client errors per request*'")
    finally:
        tp.close()
    assert rows == ([{"metric": "client errors per request (past S7: > 0.05 or a 5xx)", "value": pytest.approx(0.1)}]
                    if cut < 0.1 else [])


def _rewrite_scrape(run: Path, fn) -> None:
    p = run / "telemetry" / "scrape.jsonl.gz"
    with gzip.open(p, "rt") as f:
        rows = [fn(json.loads(x)) for x in f]
    p.write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode()))


def _card(trace: str) -> dict:
    from hostview import query

    tp = query._tp(trace)
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.card")
        return {(r["ord"], r["item"]): r for r in query._rows(tp, "SELECT * FROM atom_card WHERE section = 'finding'")}
    finally:
        tp.close()


@pytest.mark.parametrize("queue_x", [1.5, 0.8])
def test_one_definition_card_and_verdict_flag_the_same_send(tmp_path, tp_bin, queue_x):
    """The fixture's P->D sends queue 1.5x (then 0.8x) their write on every stage: the card's finding and the
    verdict's S4 flag them together (the card cut at 2x before), or neither does."""
    from hostview import verdict
    from hostview.export.run import export_run

    run = sf.build(tmp_path / "runs", pr=True)

    def queue(r):
        for k in list(r.get("m") or {}):
            if k.startswith('atom:pd_send_phase_seconds_sum{phase="queue"'):
                w = k.replace('phase="queue"', 'phase="write"')
                r["m"][k] = round(queue_x * r["m"][w], 6)
        return r

    _rewrite_scrape(run, queue)
    trace = str(tmp_path / "run.pftrace")
    export_run(str(run), trace, point=sf.POINT, agg_jobs=1)
    card = _card(trace)
    s4 = next(c for c in verdict.build(trace).criteria if c.id == "S4")
    flagged = (13, "P->D sends queue longer than they write") in card
    assert flagged == ("queue > write on stage 0, 1" in s4.note) == (queue_x > 1)
    assert s4.passed is (False if queue_x > 1 else None)  # pool util and transfer p99 not measured


def _paced_trace(path: Path, busy_pct: float) -> str:
    """Two PP stages over a 600 s window: engine metrics (stage 0 computes 0.85 of its wall, stage 1 0.5), each
    stage GPU's busy % (stage 0's busy_pct, stage 1's 60) and sclk, and a runner loop per stage (own host work 0.3)."""
    from hostview.trace.writer import TraceWriter

    t0, win = 1_800_000_000 * S, 600
    w = TraceWriter(str(path))
    w.clock_identity(t0)
    w.slice(w.track(w.process(1, "run", ["role=run"], 0), "run phases"), t0, win * S, "profiling window", {})
    for st, f, busy in ((0, 0.85, busy_pct), (1, 0.5, 60.0)):
        em = w.process(100 + st, f"P-h1 · PP stage {st} (engine metrics)", ["node=P-h1"], 10 + st)
        gpu = w.process(200 + st, f"P-h1 · PP stage {st} GPU (0000:0{st}:00.0)", ["node=P-h1"], 20 + st)
        for tr, name, v in ((w.counter_track(em, "device: compute share"), "f", f),
                            (w.counter_track(em, "device: upstream wait share"), "r", 0.05),
                            (w.counter_track(em, "steps/s"), "s", 10.0), (w.counter_track(gpu, "gpu busy %"), "b", busy),
                            (w.counter_track(gpu, "gpu sclk MHz"), "c", 2000.0)):
            for k in range(-1, win // 10 + 2):
                w.counter(tr, t0 + k * 10 * S, v)
        runner = w.process(300 + st, f"P-h1 · TP0 (stage {st})", ["node=P-h1", "role=model_worker", f"stage={st}",
                                                                 "rank=0", f"pid={300 + st}"], 30 + st)
        main = w.thread(runner, 300 + st, 300 + st, "MainThread")
        for k in range(win * 10):  # a 30 ms forward every 100 ms
            w.slice(main, t0 + k * S // 10, 30_000_000, "runner.forward")
    w.close()
    return str(path)


@pytest.mark.parametrize("busy_pct", [70.0, 80.0])
def test_one_definition_card_and_verdict_flag_the_same_gpu_active_share(tmp_path, tp_bin, busy_pct):
    """Stage 0's GPU active 70% against a device compute share of 0.85 (0.82x): the verdict's V2 and the card's
    pacing both read its device time as not compute (the card cut at 0.7x before); at 80% (0.94x) neither does."""
    from hostview import verdict

    trace = _paced_trace(tmp_path / "paced.pftrace", busy_pct)
    v = verdict.build(trace)
    card = [r for (o, _), r in _card(trace).items() if o == 30]
    flagged = busy_pct / 100 < verdict.BUSY_VS_F * 0.85
    assert v.producer["device_not_compute"] == ([0] if flagged else [])
    assert [r["item"] for r in card] == [
        "PP stage device time is not compute (GPU idle inside the forward)" if flagged else "PP stage paced by its device (GPU)"]


def _send_trace(path: Path, queue_x: float, build_cpu: float | None = None) -> str:
    """A stage-0 pd-send process over a 60 s window: 40 sends of 10 ms, each queued queue_x x its write by its
    listener span (the xfer's queue_ms) and by its tracepoints (pd.submit -> pd.exec; pd.exec -> pd.done, ok). With
    build_cpu, each send clocks build_cpu x 5 ms of CPU and holds a 5 ms pd.build."""
    from hostview.trace.writer import TraceWriter

    t0, write = 1_800_000_000 * S, 10_000_000
    w = TraceWriter(str(path))
    w.clock_identity(t0)
    w.slice(w.track(w.process(1, "run", ["role=run"], 0), "run phases"), t0, 60 * S, "profiling window", {})
    p = w.process(100, "P-h1 · pd-send pp0", ["node=P-h1", "role=kv_sender", "stage=0", "pid=100"], 10)
    worker, listener = w.thread(p, 100, 101, "pd-send-worker_0"), w.thread(p, 100, 102, "mooncake-listener")
    for j in range(40):
        t = t0 + (j + 1) * S
        cpu = {} if build_cpu is None else {"cpu_ms": 5.0 * build_cpu, "offcpu_ms": 10.0 - 5.0 * build_cpu}
        w.slice(worker, t, write, "pd.xfer", {"queue_ms": queue_x * write / 1e6, **cpu})
        if build_cpu is not None:
            w.slice(worker, t + write // 10, write // 2, "pd.build")
        for tr, ts, name, kind, b in ((listener, t - int(queue_x * write), "pd.submit", 8, 8),
                                      (worker, t, "pd.exec", 9, 8), (worker, t + write, "pd.done", 10, 1)):
            w.instant(tr, ts, name, {"tp": kind, "a": 5000 + j, "b": b, "instance": 77}, category="tp")
    w.close()
    return str(path)


@pytest.mark.parametrize("queue_x", [1.5, 0.8])
def test_one_definition_card_flags_a_send_queued_over_its_write(tmp_path, tp_bin, queue_x):
    """Sends queued 1.5x (then 0.8x) their write: the card's listener-span finding (41, the means) and its tracepoint
    finding (53, the p50s over >= 20 paired sends) flag them at the table's 1x, or neither does (both cut at 2x
    before)."""
    card = _card(_send_trace(tmp_path / "send.pftrace", queue_x))
    flagged = {o for o, _ in card} & {41, 53}
    assert flagged == ({41, 53} if queue_x > 1 else set()), flagged


@pytest.mark.parametrize("cut", [0.3, 0.6])
def test_one_definition_pd_build_view_and_card_read_one_row(tmp_path, tp_bin, monkeypatch, cut):
    """Sends whose pd.build is on CPU at most 0.4 of its wall: atom_pd_build_cpu's verdict and the card's finding 44
    both read the pd_build_cpu row, at the table's 0.6 and moved to 0.3."""
    from hostview import query

    monkeypatch.setattr(query, "SQL_PKG", _moved_sql(tmp_path, {"pd_build_cpu": cut}))
    trace = _send_trace(tmp_path / "build.pftrace", 0.8, build_cpu=0.4)
    tp = query._tp(trace)
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.pdsend_detail")
        rows = query._rows(tp, "SELECT build_cpu_max, verdict FROM atom_pd_build_cpu WHERE grp = -1")
    finally:
        tp.close()
    waits = 0.4 < cut
    assert rows == [{"build_cpu_max": pytest.approx(0.4),
                     "verdict": "pd.build waits more than it runs (GIL or run queue)" if waits else "pd.build may be CPU-bound"}]
    assert (44 in {o for o, _ in _card(trace)}) == waits


def _fit_trace(path: Path) -> str:
    """A producer with one PP stage over 180 s of 10 s scrapes: in each 30 s interval j its GPU ms/step is
    10 + 0.01 tok/step + 0.001 ctx/step plus a residual of at most 0.5 ms (10 passes and 10 steps a second)."""
    from hostview.trace.writer import TraceWriter

    tok, ctx, res = (100, 200, 300, 400, 500, 600), (1000, 3000, 2000, 5000, 4000, 6000), (0.5, -0.5, 0.3, -0.3, 0.2, -0.2)
    w = TraceWriter(str(path))
    w.clock_identity(0)
    w.slice(w.track(w.process(1, "run", ["role=run"], 0), "run phases"), 0, 180 * S, "profiling window", {})
    sch = w.process(2, "P-a · scheduler (engine metrics)", ["node=P-a"], 1)
    st = w.process(3, "P-a · PP stage 0 (engine metrics)", ["node=P-a"], 2)
    series = {(sch, "prefill passes/s"): lambda j: 10.0, (sch, "prefill computed tok/s"): lambda j: 10.0 * tok[j],
              (sch, "prefill context tok/s"): lambda j: 10.0 * ctx[j], (st, "steps/s"): lambda j: 10.0,
              (st, "device: compute share"): lambda j: (10 + 0.01 * tok[j] + 0.001 * ctx[j] + res[j]) / 100}
    for (up, name), fn in series.items():
        tr = w.counter_track(up, name, "")
        for k in range(19):
            w.counter(tr, k * 10 * S, fn(min(k // 3, 5)))
    w.close()
    return str(path)


@pytest.mark.parametrize("cut", [0.5, 0.999])
def test_one_definition_capacity_card_reads_the_fit_row(tmp_path, tp_bin, monkeypatch, cut):
    """The card's 30 s pass-time fit is POOR past the fit_r2 row: not at 0.5, and at 0.999 over a fit that
    explains most but not all of the stage's time."""
    from hostview import query

    monkeypatch.setattr(query, "SQL_PKG", _moved_sql(tmp_path, {"fit_r2": cut}))
    tp = query._tp(_fit_trace(tmp_path / "fit.pftrace"))
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.card")
        (fit,) = query._rows(tp, "SELECT n, r2 FROM atom_cap_fit30")
        (row,) = query._rows(tp, "SELECT note FROM atom_card WHERE ord = 1801")
    finally:
        tp.close()
    assert fit["n"] == 6 and 0.8 < fit["r2"] < 0.999, fit
    assert row["note"].startswith("POOR FIT (R2 < 0.999)") == (cut == 0.999), row


@pytest.mark.parametrize("cut", [0.01, 0.02])
def test_one_definition_eviction_view_and_card_read_one_row(tmp_path, tp_bin, monkeypatch, cut):
    """A GPU process evicted 1.5% of minute 1 and 6% of minute 2 (2.5% of the window): its first minute above the
    kfd_evicted_share row is 1 at 1%, 2 at 2%, and card finding 9 names that row."""
    from hostview import query

    monkeypatch.setattr(query, "SQL_PKG", _moved_sql(tmp_path, {"kfd_evicted_share": cut}))
    trace = _window_trace(tmp_path / "kfd.pftrace", 180.0,
                          {"kfd evicted share": [(0, 0.0), (60 * S, 0.015), (120 * S, 0.06)]}, "P-a · gpu proc")
    first = 1 if cut == 0.01 else 2
    tp = query._tp(trace)
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.health")
        (ev,) = query._rows(tp, "SELECT share, first_minute FROM atom_health_eviction")
    finally:
        tp.close()
    assert (ev["share"], ev["first_minute"]) == (pytest.approx(0.025), first)
    (row,) = [r for (o, _), r in _card(trace).items() if o == 9]
    assert f"first minute above {100 * cut:g}%: {first} " in row["value"], row["value"]

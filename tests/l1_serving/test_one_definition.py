# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""One definition: every counter value holds from its ts to the next, as Perfetto draws it (the importer's rates
at their interval's start, the views read the interval after a stamp), every cut-off is one row of
``atom.thresholds: atom_threshold`` that the card's findings and the verdict both read, and each fact the card,
the verdict and the capacity ledger share is one SQL view: stage F and R, the degraded minutes, the fed interval,
the TTFT split."""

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


def test_one_definition_capacity_b1_names_a_missing_upstream_wait(tmp_path, tp_bin):
    """A stage with no upstream-wait part: B1 says R is not measured, not that the full feed is short."""
    from hostview import capacity, query

    tp = query._tp(_fit_trace(tmp_path / "fit.pftrace"))
    try:
        b1 = capacity.ledger(tp, None)["B1"]
    finally:
        tp.close()
    assert b1 == {"measured": False, "why": "R_0 (upstream wait) not measured: no upstream-wait part, X unknown"}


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


# -- one view per fact -----------------------------------------------------------------------------
def _engine_trace(path: Path, tracks: dict[str, dict[str, list]], requests=(), notes=None, conc=None) -> str:
    """A 600 s window (at concurrency conc) with engine-metric processes ('P-h1 · <role> (engine metrics)': {track:
    (ts s, value) points}), client request slices (ts s, dur s, args) and tracepoint notes ({process: {thread:
    [(ts s, kind, a, b, seq_key)]}})."""
    from hostview.trace.writer import TraceWriter

    t0 = 1_800_000_000 * S
    w = TraceWriter(str(path))
    w.clock_identity(t0)
    w.slice(w.track(w.process(1, "run", ["role=run"], 0), "run phases"), t0, 600 * S, "profiling window",
            {"conc": conc} if conc else {})
    for i, (proc, tr) in enumerate(tracks.items()):
        up = w.process(100 + i, proc, [f"node={proc.split(' · ')[0]}"], 10 + i)
        for name, pts in tr.items():
            ct = w.counter_track(up, name, "")
            for ts, v in pts:
                w.counter(ct, t0 + int(ts * S), v)
    lane = w.track(w.process(3, "client · requests (aiperf, one lane per in-flight slot)", ["role=client"], 3), "slot")
    for ts, dur, args in requests:
        w.slice(lane, t0 + int(ts * S), int(dur * S), "request", args)
    for i, (proc, threads) in enumerate((notes or {}).items()):
        pid = 200 + 10 * i
        up = w.process(pid, proc, [f"node={proc.split(' · ')[0]}", f"pid={pid}"], pid)
        for j, (name, rows) in enumerate(threads.items()):
            tr = w.thread(up, pid, pid + j, name)
            for ts, kind, a, b, seq in rows:
                w.instant(tr, t0 + round(ts * S), kind, {"tp": 0, "a": a, "b": b, "instance": pid,
                                                         **({"seq_key": seq} if seq else {})}, category="tp")
    w.close()
    return str(path)


def _every(a: int, b: int, v) -> list:
    """(ts s, value) every 10 s for rounds a..b."""
    return [(10.0 * k, v(k) if callable(v) else v) for k in range(a, b + 1)]


def test_one_definition_stage_f_is_one_view(tmp_path, tp_bin):
    """Stage 1 computes 0.5, then 0.9 from 300 s, misses its last scrape and has no upstream wait after 290 s: its F
    and R over its own measured intervals are what the verdict, the card's stage table, the capacity ledger and the
    hand-off summary read (the verdict divided by stage 0's time, the card's table took the window mean)."""
    from hostview import query, verdict

    pp = {0: {"device: compute share": _every(-1, 61, 0.6), "device: upstream wait share": _every(-1, 61, 0.1),
              "steps/s": _every(-1, 61, 10.0)},
          1: {"device: compute share": _every(-1, 59, lambda k: 0.5 if k < 30 else 0.9),
              "device: upstream wait share": _every(-1, 29, 0.05), "steps/s": _every(-1, 59, 10.0)}}
    tracks = {f"P-h1 · PP stage {st} (engine metrics)": tr for st, tr in pp.items()}
    tracks["P-h1 · scheduler (engine metrics)"] = {"prefill computed tok/s": _every(-1, 61, 1000.0),
                                                   "prefill passes/s": _every(-1, 61, 1.0)}
    trace = _engine_trace(tmp_path / "fr.pftrace", tracks)
    f1 = (0.5 * 300 + 0.9 * 290) / 590
    v = verdict.build(trace)
    assert {s["stage"]: (s["F"], s["R"]) for s in v.producer["stages"]} == {
        0: (pytest.approx(0.6), pytest.approx(0.1)), 1: (pytest.approx(f1), pytest.approx(0.05))}
    # the scheduler's feed over its own seconds, not over the binding stage's (which missed a scrape)
    assert (v.producer["computed_tok_s"], v.producer["passes_per_s"]) == (pytest.approx(1000.0), pytest.approx(1.0))
    tp = query._tp(trace)
    try:
        for m in ("pp", "capacity"):
            tp.query(f"INCLUDE PERFETTO MODULE atom.{m}")
        card = {r["stage"]: (r["compute"], r["upstream_wait"]) for r in query._rows(tp, "SELECT * FROM atom_pp_stage")}
        cap = query._rows(tp, "SELECT binding_stage, f, r FROM atom_cap_a")[0]
        cap_st = {r["stage"]: (r["f"], r["r"]) for r in query._rows(tp, "SELECT * FROM atom_cap_stage")}
        starved = query._rows(tp, "SELECT p_starved FROM atom_agentx_summary")[0]["p_starved"]
    finally:
        tp.close()
    assert card == {0: (pytest.approx(0.6), pytest.approx(0.1)), 1: (pytest.approx(f1), pytest.approx(0.05))}
    assert (cap["binding_stage"], cap["f"], cap["r"]) == (1, pytest.approx(f1), pytest.approx(0.05))
    assert cap_st == card
    assert starved == pytest.approx(1 - f1)


def test_one_definition_s3_counts_the_views_degraded_minutes(tmp_path, tp_bin, monkeypatch):
    """S3 counts the minutes atom_agentx_degraded_minute marks: with every measured minute marked, the trace whose
    legs never cross the rule fails S3 on them."""
    import synth_trace
    from hostview import verdict

    real = verdict._tp

    class TP:  # the run's trace processor, its degraded-minute view read as 'every measured minute degraded'
        def __init__(self, path):
            self.tp = real(path)

        def query(self, sql):
            return self.tp.query(sql.replace("SELECT bin, degraded FROM", "SELECT bin, degraded IS NOT NULL AS degraded FROM"))

        def close(self):
            self.tp.close()

    trace = synth_trace.build(tmp_path / "t.pftrace", pd_send=True, gate=True, pools=2)
    assert next(c for c in verdict.build(trace).criteria if c.id == "S3").passed is True
    monkeypatch.setattr(verdict, "_tp", TP)
    s3 = next(c for c in verdict.build(trace).criteria if c.id == "S3")
    assert s3.passed is False and re.search(r"degraded (\d+) of \1 min", s3.note), s3.note


def test_one_definition_capacity_and_verdict_read_one_fed_interval(tmp_path, tp_bin, monkeypatch):
    """The producer has >= 50 requests waiting every other scrape, its passes fill the budget and its stages wait
    upstream 0.5% of the time: the capacity ledger's B1 is fed over the verdict's full-feed (floor) intervals, not
    over every interval with a low upstream wait."""
    from hostview import capacity, verdict
    from hostview.export.run import export_run

    orig = sf._scrape

    def scrape(k, t):
        out = orig(k, t)
        out["prefill"]["atom:requests_waiting"] = 60 * (k % 2)
        for st in ("0", "1"):
            out["prefill"][f'atom:pp_stage_seconds_total{{pp_rank="{st}",part="gpu_recv_wait"}}'] = 0.05 * k
        return out

    monkeypatch.setattr(sf, "_scrape", scrape)
    monkeypatch.setattr(sf, "PREFILL_LOG", [x for x in sf.PREFILL_LOG if "Scheduled prefill batch" not in x[1]] + [
        (t, "Scheduled prefill batch: 2 reqs, 16384 new tokens (done: [1], new: [2])") for t in sf._seconds(sf.TA, sf.TB, 7.0)])
    # a poor pass-time fit on every stage: the ledger reaches B1 without C or B2
    monkeypatch.setattr(capacity, "_fifo_fit", lambda st, *a: {s: {"r2": 0.0, "a_ms": 1.0, "b_us": 1.0, "c_ns": 0.0} for s in st})
    run = sf.build(tmp_path / "runs", pr=True)
    trace = str(tmp_path / "run.pftrace")
    export_run(str(run), trace, point=sf.POINT, agg_jobs=1)
    v = verdict.build(trace)
    fed, floor = v.capacity["B1"]["fed"], v.producer["full_feed"]
    assert fed["seconds"] == pytest.approx(floor["seconds"]) and floor["time"] < 0.6
    # the token budget is the launch facts' (ATOM's default here), never the full feed's 4,000 tok/pass
    assert v.producer["full_step_tok"] == v.capacity["inputs"]["budget_tok"] == 16384


def test_one_definition_the_ttft_split_reads_the_phases_requests(tmp_path, tp_bin):
    """Requests that ended in the window with a TTFT, successful: the verdict's split and the hand-off summary read
    the same client mean and producer queue (the verdict took the requests started in the window, failed ones too;
    the summary averaged a request without a TTFT as 0)."""
    from hostview import query, verdict

    tracks = {"P-h1 · scheduler (engine metrics)": {
        "request queue seconds/s": _every(-1, 61, 1.5), "requests queued/s": _every(-1, 61, 3.0),
        "requests_running": _every(-1, 61, 6.0), "requests finished/s": _every(-1, 61, 3.0)},
        "D0-h2 · decode engine (engine metrics)": {"request queue seconds/s": _every(-1, 61, 0.3),
                                                    "requests queued/s": _every(-1, 61, 3.0)}}
    reqs = [(-5, 10, {"ttft_ms": 1000.0}), (100, 10, {"ttft_ms": 3000.0}), (200, 10, {"ttft_ms": 5000.0, "error": 1}),
            (300, 10, {"ttft_ms": 0.0}), (595, 10, {"ttft_ms": 500.0})]
    trace = _engine_trace(tmp_path / "ttft.pftrace", tracks, reqs)
    v = verdict.build(trace)
    tp = query._tp(trace)
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.agentx")
        s = query._rows(tp, "SELECT ttft_mean_s, p_queue_s FROM atom_agentx_summary")[0]
    finally:
        tp.close()
    assert (v.ttft["requests"], v.ttft["client_mean_s"], s["ttft_mean_s"]) == (2, pytest.approx(2.0), pytest.approx(2.0))
    assert v.ttft["segments"]["producer queue (incl. Store-load waits)"] == pytest.approx(0.5) == s["p_queue_s"]


# One request chain (s): P queues 0.2, prefills 0.5, hands off; the send waits 0.1 for its ask, queues 0.05 and
# writes 0.1; D lands it 0.05 later and decodes its first token 0.1 after that (P arrive -> D first token 1.1 s).
_CHAIN = {
    "P-h1 · EngineCore_PP0 (head)": {"MainThread": [(100.0, "req.arrive", 42, 0, 1), (100.2, "req.admit", 42, 1000, 1),
                                                    (100.7, "d.first", 42, 0, 1), (100.71, "pd.handoff", 42, 77, 1)]},
    "P-h1 · pd-send pp0": {"listener": [(100.8, "pd.submit", 77, 4, 0)],
                           "worker": [(100.85, "pd.exec", 77, 4, 0), (100.95, "pd.done", 77, 1, 0)]},
    "D0-h2 · EngineCore": {"MainThread": [(100.72, "req.arrive", 9, 0, 2), (100.73, "d.recv", 77, 9, 2),
                                          (101.0, "d.landed", 9, 500 << 32 | 1000, 2), (101.1, "d.first", 9, 0, 2)]},
}
_LITTLE = {"P-h1 · scheduler (engine metrics)": {  # Little: producer queue 1.5 / 3 = 0.5 s, running 1.5 / 3
    "request queue seconds/s": _every(-1, 61, 1.5), "requests queued/s": _every(-1, 61, 3.0),
    "requests_running": _every(-1, 61, 1.5), "requests finished/s": _every(-1, 61, 3.0),
    "requests_parked_kv_load": _every(-1, 61, 0.0)},
    "D0-h2 · decode engine (engine metrics)": {"request queue seconds/s": _every(-1, 61, 0.9),
                                                "requests queued/s": _every(-1, 61, 3.0)}}


def _split_and_loop(trace: str) -> tuple[dict, dict, dict]:
    """atom_ttft_split, the hand-off summary and the closed loop of a trace."""
    from hostview import query

    tp = query._tp(trace)
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.capacity")
        return tuple(query._rows(tp, f"SELECT * FROM {t}")[0]
                     for t in ("atom_ttft_split", "atom_agentx_summary", "atom_cap_loop"))
    finally:
        tp.close()


def test_one_definition_the_ttft_split_takes_the_tracepoint_chain(tmp_path, tp_bin):
    """A complete request chain in the window beside the queue counters: the verdict's split, the hand-off summary
    and the closed loop read the chain's means (producer queue 0.2 s), not Little's (0.5 s)."""
    from hostview import verdict

    trace = _engine_trace(tmp_path / "chain.pftrace", _LITTLE, [(100, 10, {"ttft_ms": 1200.0})], _CHAIN, conc=8)
    split, summary, loop = _split_and_loop(trace)
    v = verdict.build(trace)
    assert split["source"] == v.ttft["source"] == "tracepoints"
    assert v.ttft["segments"] == {"producer queue (incl. Store-load waits)": pytest.approx(0.2),
                                  "producer running (prefill)": pytest.approx(0.5),
                                  "decode queue excl. P->D transfer": pytest.approx(0.15),
                                  "P->D transfer": pytest.approx(0.15), "first decode step": pytest.approx(0.1)}
    assert (summary["p_queue_s"], summary["d_xfer_s"]) == (pytest.approx(0.2), pytest.approx(0.15))
    assert (loop["producer_queue_s"], loop["producer_running_s"]) == (pytest.approx(0.2), pytest.approx(0.5))


def test_one_definition_the_closed_loop_reads_the_ttft_split(tmp_path, tp_bin):
    """No requests_running and no request parked on a Store load: the split and the closed loop both leave the
    producer's running time not measured (never 0 s) and measure a park of 0 s."""
    tracks = {k: {t: x for t, x in tr.items() if t != "requests_running"} for k, tr in _LITTLE.items()}
    trace = _engine_trace(tmp_path / "little.pftrace", tracks, [(100, 10, {"ttft_ms": 1200.0})], conc=8)
    split, _summary, loop = _split_and_loop(trace)
    assert split["source"] == "little"
    for r in (split, loop):
        assert (r["producer_queue_s"], r["producer_running_s"], r["store_park_s"]) == (pytest.approx(0.5), None, 0.0)
    # the verdict keeps the split's measured segments and leaves S6 not judged
    from hostview import verdict

    v = verdict.build(trace)
    assert (v.ttft["segments"][verdict.PQ], v.ttft["segments"][verdict.PR]) == (pytest.approx(0.5), None)
    assert next(c for c in v.criteria if c.id == "S6").passed is None


def _loop_trace(path: Path, inflight: float | None = 1.0, conc: int | None = 8) -> str:
    """60 requests ending in the 600 s window, 10 s each with a 0.8 s TTFT (X 0.1 req/s, R 10 s), _LITTLE's producer
    queue (0.5 s), the client's requests in flight at ``inflight`` (None: no track) and C = ``conc``, and one PP stage
    computing half its wall at 1,000 tok/s: Z = (8 - 1) / 0.1 = 70 s leads the cycle of 80 s."""
    tracks = {**_LITTLE, "P-h1 · scheduler (engine metrics)": {
        **_LITTLE["P-h1 · scheduler (engine metrics)"], "prefill computed tok/s": _every(-1, 61, 1000.0),
        "prefill passes/s": _every(-1, 61, 1.0)},
        "P-h1 · PP stage 0 (engine metrics)": {"device: compute share": _every(-1, 61, 0.5),
                                               "device: upstream wait share": _every(-1, 61, 0.1),
                                               "steps/s": _every(-1, 61, 1.0)}}
    if inflight is not None:
        tracks["client · requests (aiperf)"] = {"requests in flight": _every(-1, 61, inflight)}
    reqs = [(10.0 * k - 5, 10.0, {"ttft_ms": 800.0}) for k in range(60)]
    return _engine_trace(path, tracks, reqs, conc=conc)


def _little_card(trace: str) -> tuple[dict, dict]:
    """atom_cap_little and the card's closed-loop section (item -> (value, note))."""
    from hostview import query

    tp = query._tp(trace)
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.card")
        row = query._rows(tp, "SELECT * FROM atom_cap_little")[0]
        card = {r["item"]: (r["value"], r["note"]) for r in query._rows(
            tp, "SELECT * FROM atom_card WHERE section = 'closed loop X = N / (R + Z)' ORDER BY ord")}
    finally:
        tp.close()
    return row, card


def test_one_definition_the_closed_loop_decomposition_is_one_view(tmp_path, tp_bin):
    """X = N / (R + Z) with R = TTFT + decode and Z out of service: the card's section and the verdict's readout and
    role read atom_cap_little (atom_cap_loop's terms); Z leads, and with the producer's spare high against the given
    ceiling and its queue 0.6% of R + Z the verdict reads demand / latency bound, not an admission bottleneck, while
    the producer is full by its queue alone. The card has no reading: against a ceiling the producer nearly reaches
    the verdict reads it full, which A (half its wall) would not tell."""
    from hostview import verdict

    trace = _loop_trace(tmp_path / "loop.pftrace")
    row, card = _little_card(trace)
    assert (row["conc"], row["req_s"], row["latency_s"], row["ttft_s"]) == (
        8.0, pytest.approx(0.1), pytest.approx(10.0), pytest.approx(0.8))
    assert (row["decode_s"], row["z_s"], row["cycle_s"]) == (
        pytest.approx(9.2), pytest.approx(70.0), pytest.approx(80.0))
    assert row["little_req_s"] == pytest.approx(8 / 80) and row["dominant"] == "Z" and row["status"] is None
    assert row["z_share"] == pytest.approx(70 / 80) and row["queue_share"] == pytest.approx(0.5 / 80)
    assert card["X = N / (R + Z)"][0] == "0.100 req/s = 8 / (10.00 + 70.00 s)"
    assert "R the client's mean latency (TTFT 0.80 s + decode 9.20 s)" in card["X = N / (R + Z)"][1]
    assert card["R + Z split"][0] == "Z leads: TTFT 1.0% · decode 11.5% · Z 87.5% of R + Z = 80.00 s"
    assert card["R + Z split"][1] == ("producer queue 0.50 s = 0.6% of R + Z; with it gone the loop bound is 0.101 "
                                      "req/s (+0.6%); demand / latency bound or admission: the verdict's closed-loop "
                                      "line")
    assert "reading" not in card
    v = verdict.build(trace, ceiling=2000.0)  # 1,000 computed tok/s: spare 0.5 of its full rate
    assert {k: v.little[k] for k in row} == {k: pytest.approx(x) if isinstance(x, float) else x for k, x in row.items()}
    full = v.fill["producer_full"]  # its queue signals alone, never its spare
    assert v.binding_role == "producer" and "queue > 0.5 x TTFT" in full and not [s for s in full if "spare" in s]
    read = ("demand / latency bound, not an admission bottleneck: the producer has spare 0.500 (> 0.1 of its full "
            "rate) and its queue is 0.6% of R + Z (<= 0.1)")
    lead = "closed loop X = N / (R + Z): Z (the clients' time out of service) leads (87.5% of R + Z): "
    assert lead + read in v.binding_why
    page = verdict.render_md(v)
    assert ("Closed loop (Little): X = N / (R + Z) = 0.100 req/s = 8 / (TTFT 0.80 + decode 9.20 + Z 70.00 s), measured "
            "0.100 req/s; Z (the clients' time out of service) leads (87.5% of R + Z); producer queue 0.50 s = 0.6% of "
            "R + Z, the loop bound with it gone 0.101 req/s (+0.6%); " + read + ".") in page.splitlines()
    v = verdict.build(trace, ceiling=1050.0)  # spare 1 - 1,000 / 1,050 of its full rate
    assert lead + "the producer is full (spare 0.048 <= 0.1): the loop's lead term does not cap it" in v.binding_why


@pytest.mark.parametrize("absent", ["inflight", "conc"])
def test_one_definition_the_closed_loop_names_an_absent_input(tmp_path, tp_bin, absent):
    """No client requests-in-flight track (Z) or no point concurrency (N): the card's section, the verdict's readout
    and its role name the absent input, never a 0."""
    from hostview import verdict

    status = {"inflight": "Z not measured: no client 'requests in flight' track (Z = (N - in service) / X)",
              "conc": "N not measured: the profiling window carries no client concurrency (conc)"}[absent]
    trace = _loop_trace(tmp_path / "loop.pftrace", **({"inflight": None} if absent == "inflight" else {"conc": None}))
    row, card = _little_card(trace)
    assert (row["little_req_s"], row["dominant"], row["status"]) == (None, None, status)
    assert card["X = N / (R + Z)"] == ("not measured", status) and card["R + Z split"] == ("not measured", status)
    assert "reading" not in card
    v = verdict.build(trace, ceiling=2000.0)
    assert f"; closed loop X = N / (R + Z): the leading term not measured: {status}" in v.binding_why
    assert f"Closed loop (Little): X = N / (R + Z) not measured: {status}." in verdict.render_md(v).splitlines()


def _decode_trace(path: Path, forward: bool, lo: int = 64, step: int = 4) -> str:
    """A decode at N = lo + step x (0..15) whose wall grows 0.07 ms a row and, with forward, its forward 0.05 (the
    gap grows too)."""
    n = {k: lo + step * (k % 16) for k in range(-1, 62)}
    sps = {k: 1000 / (12 + 0.07 * n[k]) for k in n}
    tr = {"decode steps/s": sps, "decode batches/s (dp_rank 0)": sps,
          "decode batch rows/s (dp_rank 0)": {k: n[k] * sps[k] for k in n}}
    if forward:
        tr |= {"gpu forwards/s (tp_rank 0)": sps,
               "gpu forward share (tp_rank 0)": {k: (10 + 0.05 * n[k]) * sps[k] / 1000 for k in n}}
    return _engine_trace(path, {"D0-h2 · decode engine (engine metrics)": {
        name: [(10.0 * k, x) for k, x in pts.items()] for name, pts in tr.items()}})


def _decode_model(trace: str) -> dict:
    from hostview import capacity, query

    tp = query._tp(trace)
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.verdict")
        return capacity._decode_model(tp)
    finally:
        tp.close()


def test_one_definition_capacity_reads_the_decode_slope(tmp_path, tp_bin):
    """The capacity ledger's decode model takes the run's forward slope (atom_decode_slope), as the verdict's D3
    does, not its own wall fit."""
    from hostview import verdict

    trace = _decode_trace(tmp_path / "dec.pftrace", forward=True)
    dm = _decode_model(trace)
    assert dm["slope_ms_per_row"] == pytest.approx(0.05) == verdict.build(trace).decode[0]["beta_ms_per_row"]
    assert dm["slope_source"] == "TP rank 0's forward" and dm["r_batch_step"] == pytest.approx(1.0)


def test_one_definition_capacity_falls_back_to_the_wall_slope(tmp_path, tp_bin):
    """Without the device timer (no forward share) the decode model takes the wall's slope from the same view, so
    the closed loop keeps its 'decode slows' bounds and knee."""
    from hostview import capacity

    dm = _decode_model(_decode_trace(tmp_path / "dec.pftrace", forward=False))
    assert dm["slope_ms_per_row"] == pytest.approx(0.07) and dm["slope_source"].startswith("the wall per step")
    lp = {"conc": 64.0, "finished_per_s": 2.0, "latency_s": 20.0, "ttft_s": 2.0, "z_s": 12.0, "producer_queue_s": 1.0,
          "producer_running_s": 0.5, "store_park_s": None, "inflight": 40.0, "think_per_req_s": 0.0, "follow_ups": 0,
          "requests": 100}
    loop = capacity._loop(lp, dm, {"A": 5000.0}, 1000.0)
    assert "queue 0, decode slows" in loop["bounds"] and loop["knee"]["A"]["decode slows"] is not None


def test_one_definition_capacity_fits_a_decode_batch_under_64(tmp_path, tp_bin):
    """A decode whose batch stays under 64 (N 16..46) keeps capacity's wall slope: the 64-row floor is the
    verdict's alone."""
    dm = _decode_model(_decode_trace(tmp_path / "dec.pftrace", forward=False, lo=16, step=2))
    assert dm["slope_ms_per_row"] == pytest.approx(0.07) and dm["slope_source"].startswith("the wall per step")


def test_one_definition_the_small_pass_cut_follows_the_token_budget():
    """A producer launched with an 8,192-token budget: a pass under 8,128 new tokens is small."""
    from types import SimpleNamespace

    w = _W()
    imp = _importer(w)
    imp.sources = {}
    imp.src = SimpleNamespace(launch=lambda name: {"argv": ["--max-num-batched-tokens", "8192"]})
    imp._log_lines = lambda server, marker: [(1.5, f"Scheduled prefill batch: 1 reqs, {x} new tokens") for x in (8000, 8192)]
    imp._passes_from_log(1, [(0.0, {}), (10.0, {})])
    assert w.pts["prefill small-pass share (< 8,128 new tok)"] == [(0, 0.5)]


@pytest.fixture(scope="module")
def l1_facts(tmp_path_factory):
    """The skill run whose last profiling record fails and ends last, and whose AIPerf log completes the profiling
    phase twice, exported with its card and verdict: (run, trace, window slice args, card's run rows, S7)."""
    pytest.importorskip("perfetto", reason="the perfetto package (v59.1) is not importable")
    from hostview import query, verdict
    from hostview.export.run import export_run

    tmp = tmp_path_factory.mktemp("one-def-l1")
    run = sf.build(tmp / "runs")
    recs = sf.records()
    recs[-1]["error"] = {"type": "RequestError", "message": "upstream 503"}
    again = (sf.W1 + 2.0, "NOTICE", "PhaseRunner", "Phase profiling (profiling) complete | completed=0, cancelled=3, "
             "errors=0 | elapsed=1.00s")
    sf.write_aiperf(run / "aiperf", recs=recs, events=[*sf.AIPERF, again])
    trace = str(tmp / "l1.pftrace")
    export_run(str(run), trace, point=sf.POINT, agg_jobs=1)
    tp = query._tp(trace)
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.card")
        args = {r["key"][6:]: r["v"] for r in query._rows(
            tp, "SELECT a.key, coalesce(a.int_value, a.real_value, a.string_value) AS v FROM slice s "
                "JOIN args a USING (arg_set_id) WHERE s.name = 'profiling window'")}
        args.update(query._rows(tp, "SELECT ts, dur FROM slice WHERE name = 'profiling window'")[0])
        card = {r["item"]: r for r in query._rows(tp, "SELECT * FROM atom_card WHERE section = 'run'")}
    finally:
        tp.close()
    s7 = next(c for c in verdict.build(trace).criteria if c.id == "S7")
    return run, args, card, s7


def test_one_definition_the_window_is_l1_s_phase_span(l1_facts):
    """The window is l1_timeline.phase_span of the phase's records, the failed last one included (the host view kept
    the successful records only), on the reference clock."""
    import l1_timeline

    run, args, _, _ = l1_facts
    recs = [json.loads(x) for x in (run / "aiperf" / "profile_export.jsonl").read_text().splitlines()]
    a, b = l1_timeline.phase_span(l1_timeline.phase_rows(recs))
    assert (args["ts"], args["ts"] + args["dur"]) == (pytest.approx((a - sf.OFF_A) * S, abs=1e3),
                                                      pytest.approx((b - sf.OFF_A) * S, abs=1e3))
    assert args["ts"] + args["dur"] == pytest.approx((sf.W1 + 0.4) * S, abs=1e3)


def test_one_definition_the_cancelled_count_is_l1_s(l1_facts):
    """Cancelled requests are l1_timeline.cancelled: every 'Phase profiling complete' line of the AIPerf log (the
    host view took the last one)."""
    import l1_timeline

    run, args, _, _ = l1_facts
    assert args["cancelled"] == l1_timeline.cancelled(run / "aiperf" / "logs" / "aiperf.log") == 5


def test_one_definition_kv_transfer_failures_are_l1_s_count(l1_facts):
    """KV-transfer failures are l1_timeline.failures over every server log of the recording in the window: r9 and
    r10 on the prefill, r20 on decode1 once (its consumer and producer-reported lines); r1's line before the
    window is out. The card's run row and S7 read that count."""
    import l1_timeline
    from hostview.runsrc import SkillRun

    run, args, card, s7 = l1_facts
    src = SkillRun(run)
    logs = []
    for name in ("prefill", "decode1"):  # decode0's stdout is a pipe: no log
        log = src.log(name, sf.POINT)
        with log.path.open() as f:
            logs.append(list(log.timed(f)))
    kv = l1_timeline.failures([], True, logs, window=src.window(sf.POINT))["kv_transfer"]
    assert args["events_kv_transfer"] == kv == 3
    row = card["KV-transfer failures"]
    assert row["value"] == "3 requests" and "not measured: no log for decode0 (stdout is a pipe)" in row["note"]
    assert s7.passed is False and "'kv_transfer': 3" in s7.note

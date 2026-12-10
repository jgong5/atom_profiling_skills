# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``export-run``: a run directory -> one Perfetto trace (contract section 3).

With ``--point``: everything the run importer writes (``legacy.kit_run``: engine
scrape, node CSVs, aiperf request lanes) plus every ``<RUN>/sysprof/<node>/``
node dir. The run dir's source is picked by ``runsrc.open_run``: ``run.json``
(the skill's contract, SkillRun) or ``sweep.json`` (a kit run, KitRun). Without
``--point``: only the node dirs, over a window given in epoch seconds (a bench
run); run.json or sweep.json, when present, still names the nodes.

Clocks: a skill run's hosts carry clock offsets (run.json). The importer shifts
each stream it reads by its host's offset; here every node dir's data (spans,
samples, thread and process CPU, tracepoint notes) is written shifted by its
node's host offset (``TraceWriter.shift_ns``). A drift above 1 ms between a
host's start and end offsets is a note and an ``atom.clock`` warning.

A sysprof process is ``node_pid(node, container pid)``: the pid import-kit
gives a process its registry (the same procs.jsonl) maps to the container, so
the kit's per-process counters and the sysprof threads share one process,
named and labelled here. A kit process that only shares the number (a host
pid, ``pid_ns=host``, of another comm and title) keeps its own process; the
sysprof one then moves to the node's container namespace (``CONTAINER_NS + node``).

Each process is exported on its own: a file it cannot read, or a failure
while writing it, is a problem ("sysprof.export problem" instants on the run's
lane, ``atom_export_problem`` in SQL, "export problem:" lines in the notes),
and the other processes still go out.

Detail and full window: ``cuts`` (seconds after the window start, one or more)
keep span slices, samples and thread CPU only there; the first cut is the
'profiling window' every view reads, and each cut is a 'detail window' slice.
``aggregate`` (on by default with cuts) adds, for the whole uncut range, every
drain file's per-second span sums (``export.aggregate``: counter tracks
``agg ...``) and a 'full window' slice (the point's window in whole seconds);
``atom.ledger`` reads them. With aggregates the cuts are moved to whole seconds
so that each detail window is a whole number of the aggregates' bins.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import os
import resource
import signal
import sys
import time
from pathlib import Path

from hostview import CONTRACT
from hostview import coverage as cov
from hostview.attach.spans import decode
from hostview.export import naming
from hostview.export.aggregate import POOL_TID0, aggregate_spans, write_aggregates
from hostview.export.nodedir import NodeDir, ProcRec, node_dirs
from hostview.export.process import (
    CONTAINER_NS,
    ExportReads,
    JobPool,
    NodeCtx,
    Problem,
    SampleSink,
    austin_interval_ns,
    complete_lines,
    sampler_cost,
    write_process,
)
from hostview.export.tpnotes import TpNotes
from hostview.legacy.kit_run import RunImporter, router_client_health
from hostview.runsrc import KitRun, SkillRun, open_run
from hostview.trace.writer import TraceWriter, node_pid

S = 1_000_000_000
RUN_PID = node_pid(511, 1)
CUT_PAD_S = 2.0  # sysprof data kept around a cut window


def _ns(t: float) -> int:
    return round(t * S)


class MergedWriter(TraceWriter):
    """A TraceWriter whose claimed pids get one process descriptor: the sysprof
    name, labels and order, plus the labels of whoever asked for it first."""

    def __init__(self, path: str):
        super().__init__(path)
        self.claims: dict[int, tuple[str, list[str], int | None]] = {}
        self.claimed_uuid: dict[int, int] = {}
        self.foreign: set[int] = set()  # claimed pids a kit process with a host pid took
        self.threads: dict[tuple[int, int], int] = {}

    def thread(self, parent: int, pid: int, tid: int, name: str) -> int:
        """One track per (pid, tid): trace processor gives a second descriptor of a thread
        its own utid, so a later cut, or the aggregates, would land on another thread."""
        u = self.threads.get((pid, tid))
        if u is None:
            u = self.threads[(pid, tid)] = super().thread(parent, pid, tid, name)
        return u

    def claim(self, pid: int, name: str, labels: list[str], rank: int | None) -> None:
        self.claims[pid] = (name, labels, rank)

    def process(self, pid, name, labels=(), rank=None):
        claim = self.claims.get(pid)
        if claim is not None and "pid_ns=host" in labels and not _same_process(claim[1], labels):
            self.foreign.add(pid)
            claim = None
        if claim is None:
            return super().process(pid, name, labels, rank)
        u = self.claimed_uuid.get(pid)
        if u is None:
            cname, clabels, crank = claim
            keys = {lb.split("=", 1)[0] for lb in clabels}
            extra = [lb for lb in labels if lb.split("=", 1)[0] not in keys]
            if name != cname:
                extra.append(f"kit_name={name.split(' · ', 1)[-1]}")
            u = self.claimed_uuid[pid] = super().process(pid, cname, [*clabels, *extra], crank)
        return u


def _same_process(ours: list[str], kits: list[str]) -> bool:
    """A kit process with a host pid of our number is ours when its comm or title is
    our title's (one pid namespace: a bench, or a container sharing the host's)."""
    title = next((lb[6:] for lb in ours if lb.startswith("title=")), "")
    kv = dict(lb.split("=", 1) for lb in kits if "=" in lb)
    comm = kv.get("comm", "")
    return bool(title) and ((bool(comm) and title.startswith(comm)) or kv.get("title") == title)


class _RunPart(RunImporter):
    """The run importer's steps, writing into the exporter's writer (which stays open)."""

    def __init__(self, run: Path, point: str, w: TraceWriter, src=None):
        super().__init__(run, point, os.devnull, src=src)
        self.w.close()
        self.w = w

    def write(self) -> None:
        lane = self._run_track()
        self.node_tracks()  # as RunImporter.run_all
        for name in ("_probe_tracks", "_engine_tracks", "_requests"):
            getattr(self, name)()
        router_client_health(self)
        self.finish(lane)


def _fill_roles(procs: dict[str, ProcRec], tag: str, problems: list[Problem]) -> None:
    """Role / title / ppid from the drain file's header where procs.jsonl lacks them."""
    for rec in procs.values():
        if (rec.role and rec.title) or not rec.spans:
            continue
        try:
            meta = decode(rec.spans, headers_only=True)["meta"]
        except Exception as e:  # noqa: BLE001 - one file must not end the export
            problems.append(Problem(f"{tag} pid {rec.pid}", rec.spans, f"header unreadable ({type(e).__name__}: {e})"))
            continue
        rec.role = rec.role or meta.get("role") or naming.role_from_labels([t.get("label", "") for t in meta.get("targets", [])])
        rec.title = rec.title or meta.get("title") or ""
        rec.ppid = rec.ppid or int(meta.get("ppid") or 0)


def _proc_counters(w: TraceWriter, up: int, path: str, t_range: tuple[int, int], cpu_name: str) -> None:
    """proc/<key>.csv (whole-process ticks, threads, RSS) -> the kit's process counter names
    (CPU as ``cpu_name``)."""
    f = complete_lines(path)
    first = f.readline()
    clk = int(first.strip().split("=")[1]) if "clk_tck=" in first else 100
    rows = []
    for r in csv.DictReader(f):
        try:
            rows.append((float(r["epoch"]), int(r["ticks"]), int(r["threads"]), int(r["rss_kb"])))
        except (KeyError, TypeError, ValueError):
            continue
    rows = [r for r in rows if t_range[0] <= r[0] * S <= t_range[1]]
    if len(rows) < 2:
        return
    cpu = w.counter_track(up, cpu_name, "cores")
    th = w.counter_track(up, "threads", "threads")
    rss = w.counter_track(up, "rss GiB", "GiB")
    prev = None
    for (ta, ka, na, ra), (tb, kb, _nb, _rb) in itertools.pairwise(rows):
        if tb <= ta or kb < ka:
            continue
        v = round((kb - ka) / clk / (tb - ta), 3)
        if v != prev:
            w.counter(cpu, _ns(ta), v)
            prev = v
        w.counter(th, _ns(ta), na)
        w.counter(rss, _ns(ta), round(ra / 2**20, 3))
    w.counter(cpu, _ns(rows[-1][0]), 0.0)


def _one_session(procs: dict[str, ProcRec], t_range: tuple[int, int], tag: str, notes: list[str]) -> dict[str, ProcRec]:
    """A process seen by several collector sessions (one a kit point: keys <pid>, <pid>-r1 ...,
    same pid and start) is one process with one drain file: keep the session whose time
    (first_seen to the next session's) overlaps t_range most; the others' files are not read."""
    groups: dict[tuple, list[ProcRec]] = {}
    for r in procs.values():
        start = r.extra.get("start_ticks")
        if start is not None and r.spans:
            groups.setdefault((r.pid, start, r.spans), []).append(r)
    drop = set()
    a, b = t_range[0] / S, t_range[1] / S
    for (pid, _start, _spans), recs in groups.items():
        if len(recs) < 2:
            continue
        recs.sort(key=lambda r: r.first_seen)
        ends = [r.first_seen for r in recs[1:]] + [math.inf]
        best = max(range(len(recs)), key=lambda i: (min(b, ends[i]) - max(a, recs[i].first_seen), -i))
        drop.update(r.key for i, r in enumerate(recs) if i != best)
        notes.append(f"{tag} pid {pid}: collector sessions {', '.join(r.key for r in recs)}: {recs[best].key} read "
                     "(its time overlaps the export range most)")
    return {k: r for k, r in procs.items() if k not in drop}


def parse_cut(text: str) -> tuple[float, float]:
    """``A:B`` (seconds after the window start, 0 <= A < B) -> (A, B); ValueError otherwise."""
    a, sep, b = text.partition(":")
    try:
        cut = (float(a), float(b)) if sep else None
    except ValueError:
        cut = None
    if cut is None or not all(math.isfinite(x) for x in cut) or not 0 <= cut[0] < cut[1]:
        raise ValueError(f"--cut {text!r}: give A:B seconds after the window start, 0 <= A < B")
    return cut


def _cut_list(cut) -> list[tuple[float, float]]:
    """None, one (A, B) or several -> sorted (A, B) list."""
    if not cut:
        return []
    if isinstance(cut[0], (int, float)):
        return [(float(cut[0]), float(cut[1]))]
    return sorted((float(a), float(b)) for a, b in cut)


def _detail_windows(win: tuple[float, float], cuts: list[tuple[float, float]], bin_s: int | None,
                    notes: list[str]) -> list[tuple[float, float]]:
    """The cuts as epoch-second windows; with aggregates (bin_s) on whole bins, so each
    detail window is a whole number of the aggregates' bins and its edges are exact in ns."""
    out = []
    for a, b in cuts:
        f, t = win[0] + a, win[0] + b
        if bin_s:
            f2, t2 = bin_s * round(f / bin_s), bin_s * round(t / bin_s)
            t2 = max(t2, f2 + bin_s)
            if (f2, t2) != (f, t):
                notes.append(f"cut {a:g}:{b:g}: moved to whole {bin_s} s bins ({f2 - f:+.3f} s, {t2 - t:+.3f} s)")
            f, t = f2, t2
        out.append((f, t))
    for (_f0, t0), (f1, _t1) in itertools.pairwise(out):
        if f1 < t0:
            raise SystemExit(f"export-run: cuts overlap ({_f0 - win[0]:g}-{t0 - win[0]:g} s and "
                             f"{f1 - win[0]:g}-{_t1 - win[0]:g} s)")
    return out


def _merged(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for r in sorted(ranges):
        if out and r[0] <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], r[1]))
        else:
            out.append(r)
    return out


def _agg_jobs() -> int:
    """Default workers: CPUs allowed, at most 8 (the main process mostly waits for them). Each
    holds one decode window (~TARGET_SLICES slices, ~0.3 GB) or one MOJO's kept samples."""
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    return max(1, min(8, n))


def _worker_pool(jobs: int, tasks: int) -> JobPool | None:
    """The export's spawn workers (reads, aggregates and sample scans), None for one job or task."""
    if jobs <= 1 or tasks <= 1:
        return None
    return JobPool(min(jobs, tasks))


class _Aggregates:
    """Every drain file's aggregates, computed beside the detail export (on the worker pool)."""

    def __init__(self, t_range: tuple[int, int], bin_ns: int, pool=None):
        self.t_range, self.bin_ns = t_range, bin_ns
        self.futures: dict = {}
        self.pool = pool

    def submit(self, path: str) -> None:
        if self.pool is not None and path not in self.futures:
            self.futures[path] = self.pool.submit(aggregate_spans, path, self.t_range, self.bin_ns)

    def get(self, path: str):
        f = self.futures.pop(path, None)
        return self.pool.result(f) if f is not None else aggregate_spans(path, self.t_range, self.bin_ns)


def _write_aggregates(w: MergedWriter, ctx: NodeCtx, rec: ProcRec, tpid: int, u: int, aggs: _Aggregates,
                      pool_next: dict[int, int], problems: list[Problem], tag: str, totals: dict) -> list[str]:
    t = time.perf_counter()
    try:
        agg = aggs.get(rec.spans)
    except Exception as e:  # noqa: BLE001 - its detail is written; only its sums are lost
        problems.append(Problem(tag, rec.spans, f"aggregates failed ({type(e).__name__}: {e}); none written"))
        return []
    t_wait = time.perf_counter() - t
    if agg is None:
        return [f"{tag}: aggregates: none (no readable header or clock anchors, or no life in the range)"]
    for err in agg.errors:
        problems.append(Problem(tag, rec.spans, f"aggregates: spans cut or damaged ({err})"))
    ns = ctx.idx if tpid == node_pid(ctx.idx, rec.pid) else CONTAINER_NS + ctx.idx
    pools: dict[int, int] = {}

    def group_track(g) -> int:
        if g.tid is not None:
            return w.thread(u, tpid, tpid if g.tid == rec.pid else node_pid(ns, g.tid), g.name)
        key = id(g)
        if key not in pools:
            k = pool_next.get(ns, POOL_TID0)
            pool_next[ns] = k + 1
            pools[key] = w.thread(u, tpid, node_pid(ns, k), f"pool[{len(g.members)}] {g.name}")
        return pools[key]

    t = time.perf_counter()
    r = write_aggregates(w, agg, u, group_track)
    t_write = time.perf_counter() - t
    for k in ("decode_s", "agg_s"):
        totals[k] = totals.get(k, 0.0) + getattr(agg, k)
    totals["write_s"] = totals.get("write_s", 0.0) + t_write
    totals["wait_s"] = totals.get("wait_s", 0.0) + t_wait
    for k in ("tracks", "values", "packets"):
        totals[k] = totals.get(k, 0) + r[k]
    totals["slices"] = totals.get("slices", 0) + agg.slices
    notes = [(f"{tag}: aggregates {agg.nbins * agg.bin_ns // S} s in {agg.windows} decode windows (longest {agg.window_s} s) "
              f"({agg.slices} slices, at most {agg.max_window_slices} a window; carried {agg.carried}; lost "
              f"{agg.lost}): {r['tracks']} tracks, {r['values']} values in {r['packets']} packets; decode "
              f"{agg.decode_s:.1f} s, sums {agg.agg_s:.1f} s, write {t_write:.1f} s")]
    pooled = [g for g in agg.groups if g.tid is None]
    if pooled:
        notes.append(f"{tag}: aggregates of thread pools as one thread: "
                     + ", ".join(f"pool[{len(g.members)}] {g.name}" for g in pooled))
    return notes


def export_run(
    run: str,
    out: str,
    point: str | None = None,
    window: tuple[float, float] | None = None,
    pad_s: float = 60.0,
    cut: tuple[float, float] | list[tuple[float, float]] | None = None,
    aggregate: bool | None = None,
    agg_bin_s: int = 1,
    agg_jobs: int | None = None,
) -> list[str]:
    """``cut`` (seconds after the window start; one (A, B) or several): those parts are
    exported in detail (+-``CUT_PAD_S``), the first is the profiling window, each a
    'detail window'; kit data keeps its range. ``aggregate`` (default: on with a cut)
    adds the whole uncut range's per-second span sums (``export.aggregate``) and a
    'full window'. An hour of PP8 spans is ~10^8 slices: cut it, aggregate the rest."""
    runp = Path(run)
    notes: list[str] = []
    if point is None and window is None:
        raise SystemExit("export-run: give --point (a run's point) or --window-from/--window-to (epoch s)")
    cuts = _cut_list(cut)
    agg_on = bool(cuts) if aggregate is None else bool(aggregate)
    if int(agg_bin_s) != agg_bin_s or agg_bin_s < 1 or 60 % int(agg_bin_s):
        raise SystemExit(f"export-run: --agg-bin {agg_bin_s!r}: whole seconds that divide 60 (the per-minute ledgers)")
    bin_s = int(agg_bin_s)
    w = MergedWriter(out)
    try:
        n = _export(w, run, runp, point, window, pad_s, cuts, agg_on, bin_s, agg_jobs, notes)
    except BaseException:
        w.abort()  # a failed export leaves no trace, under any name
        raise
    w.close(partial=n > 0)
    if n:
        raise ExportIncomplete(notes, n, f"{out}.partial")
    return notes


class ExportIncomplete(Exception):
    """An export that lost data (export problems): its trace is <out>.partial, never <out>."""

    def __init__(self, notes: list[str], problems: int, path: str):
        super().__init__(f"export-run: {problems} export problems: data is missing; the trace is {path}, not the output name")
        self.notes, self.problems, self.path = notes, problems, path


def _export(w: MergedWriter, run: str, runp: Path, point: str | None, window: tuple[float, float] | None, pad_s: float,
            cuts: list[tuple[float, float]], agg_on: bool, bin_s: int, agg_jobs: int | None, notes: list[str]) -> int:
    """export_run's body: everything into w (left open); the number of export problems."""
    src = open_run(runp) if point or SkillRun.detect(runp) or KitRun.detect(runp) else None
    kit = _RunPart(runp, point, w, src) if point else None  # the run importer's part
    full = kit.win if kit is not None else window  # the point's (uncut) window
    if kit is not None:
        full_range = (_ns(kit.t0), _ns(kit.t1))
        kit_nodes = kit.nodes
    else:
        full_range = (_ns(full[0] - pad_s), _ns(full[1] + pad_s))
        kit_nodes = src.nodes() if src is not None else []
    details = _detail_windows(full, cuts, bin_s if agg_on else None, notes)
    win = details[0] if details else full
    if details:
        if kit is not None:
            kit.win = win  # import-kit's 'profiling window' slice: the SQL's window
        for k, (f, t) in enumerate(details):
            notes.append(f"cut {k + 1}: {'profiling' if k == 0 else 'detail'} window {f:.0f}-{t:.0f} "
                         f"({t - f:g} s, +{f - full[0]:g} s)")
        ranges = _merged([(_ns(f - CUT_PAD_S), _ns(t + CUT_PAD_S)) for f, t in details])
    else:
        ranges = [full_range]

    # node dir -> (index, tag): the run's nodes by name (a kit's: its hosts, also by short name), else appended
    by_host = {n.name: n for n in kit_nodes}
    by_short = {n.short: n for n in kit_nodes} if isinstance(src, KitRun) else {}
    spans_of = {n.name: str(d) for n, d in src.spans_dirs()} if isinstance(src, SkillRun) else {}
    offset_of = {n.idx: src.clock_offsets().get(n.host, 0.0) for n in kit_nodes} if src is not None else {}
    placed: list[tuple[NodeDir, NodeCtx]] = []
    next_idx = len(kit_nodes)
    for nd in node_dirs(run):
        short = nd.host.rsplit("-", 1)[-1]
        n = by_host.get(nd.host) or by_short.get(short)
        if n is not None and spans_of.get(n.name) and spans_of[n.name] != os.path.join(nd.path, "spans"):
            nd.extra_spans.append(spans_of[n.name])  # attach mode: the servers' own spans dir
        if n is not None:
            placed.append((nd, NodeCtx(n.idx, n.tag)))
        else:
            placed.append((nd, NodeCtx(next_idx, f"N{next_idx}-{short}" if kit_nodes else short)))
            next_idx += 1
    if next_idx >= CONTAINER_NS:
        raise SystemExit(f"export-run: {next_idx} nodes, at most {CONTAINER_NS - 1}")

    # claims: every sysprof process's pid, name and labels, before the kit names processes
    plan: list[tuple[NodeDir, NodeCtx, list[tuple[ProcRec, int]]]] = []
    problems: list[Problem] = []
    for nd, ctx in placed:
        procs = _one_session(nd.procs(), full_range, ctx.tag, notes)
        _fill_roles(procs, ctx.tag, problems)
        naming.fill_stage_rank(procs)
        entries = []
        for rec in sorted(procs.values(), key=lambda r: (naming.order(r), r.pid, r.key)):
            tpid = node_pid(ctx.idx, rec.pid)
            lbs = naming.labels(rec, ctx.tag)
            if rec.mojo:
                cost = sampler_cost(rec.mojo)
                every = rec.austin_interval_us * 1000 if rec.austin_interval_us else austin_interval_ns(rec.mojo + ".idx")
                lbs.append(f"sampler=austin every {every / 1e6:g} ms")
                if "austin_cpu_s" in cost:
                    lbs.append(f"sampler_cpu_s={cost['austin_cpu_s'] + cost.get('tap_cpu_s', 0):.2f}")
            w.claim(tpid, f"{ctx.tag} · {naming.label(rec)}", lbs, ctx.idx * 1000 + naming.order(rec))
            entries.append((rec, tpid))
        notes.append(f"{ctx.tag} ({nd.host}): {len(entries)} sysprof processes")
        plan.append((nd, ctx, entries))

    # one worker pool: each process's reads, sample scan and aggregates
    recs = [rec for _nd, _ctx, entries in plan for rec, _t in entries]
    n_tasks = sum(bool(r.mojo and os.path.exists(r.mojo)) + bool(agg_on and r.spans) + bool(r.spans or r.threads_csv)
                  for r in recs)
    pool = _worker_pool(_agg_jobs() if agg_jobs is None else agg_jobs, n_tasks)
    totals: dict = {}
    finished = False
    try:  # an exception or SIGTERM (run_arguments) from here kills the workers and removes their results
        reads = ExportReads(ranges, pool)
        aggs = _Aggregates(full_range, bin_s * S, pool) if agg_on else None
        for r in recs:  # in the order the main loop reads them (biggest first leaves it waiting on the first process)
            reads.prefetch_detail(r)
            if r.mojo and os.path.exists(r.mojo):
                reads.prefetch(r.mojo)
            if aggs is not None and r.spans:
                aggs.submit(r.spans)
        t_first = min(r[0] for r in ranges)
        if agg_on:
            t_first = min(t_first, full_range[0])
        w.claim(RUN_PID, "run", ["role=run"], 0)
        w.clock_identity(min(t_first, _ns(kit.t0)) if kit is not None else t_first)
        if kit is not None:
            kit.write()
            notes.extend(kit.notes)
        run_u = w.process(RUN_PID, "run", ["role=run"], 0)
        lane = w.track(run_u, "sysprof" if kit is not None else "run phases")
        if kit is None:
            w.instant(lane, _ns(win[0]), "atom.contract", {"contract": CONTRACT, "source": "sysprof export-run", "run": run})
            w.slice(lane, _ns(win[0]), _ns(win[1]) - _ns(win[0]), "profiling window", {"what": "window given to export-run"})
            w.ui_state(_ns(win[0]), _ns(win[1]))
        for k, (f, t) in enumerate(details or ([win] if agg_on else [])):
            w.slice(lane, _ns(f), _ns(t) - _ns(f), "detail window",
                    {"cut": k + 1 if details else 0, "from_s": round(f - full[0], 3), "to_s": round(t - full[0], 3)})
        if agg_on:
            fw0, fw1 = bin_s * math.ceil(full[0] / bin_s), bin_s * math.floor(full[1] / bin_s)
            if fw1 > fw0:
                w.slice(lane, _ns(fw0), _ns(fw1) - _ns(fw0), "full window",
                        {"bin_ns": bin_s * S, "what": "the point's window in whole bins: the aggregates' window",
                         "agg_from": full_range[0], "agg_to": full_range[1]})
            notes.append(f"aggregates: {(full_range[1] - full_range[0]) / S:.0f} s of every drain file in {bin_s} s bins; "
                         f"full window {fw0}-{fw1} ({fw1 - fw0} s)")

        sink = SampleSink(w)
        tp_notes = TpNotes()
        span_targets: dict[int, dict] = {}
        pool_next: dict[int, int] = {}
        t_start = time.perf_counter()
        for nd, ctx, entries in plan:
            w.shift_ns = tp_notes.shift_ns = 0  # the run lane is on the reference clock
            coll = nd.collector()
            if coll:
                args = {k: v for k, v in coll.items() if isinstance(v, (int, float, str, bool))}
                w.instant(lane, _ns(win[0]), f"sysprof.collector {ctx.tag}", args)
                if coll.get("status") not in (None, "stopped"):
                    notes.append(f"{ctx.tag}: collector.json status {coll['status']!r}: the collector did not stop cleanly")
            # this node's data onto the reference clock: its host's offset off every stamp it writes
            w.shift_ns = tp_notes.shift_ns = -round(offset_of.get(ctx.idx, 0.0) * S)
            if w.shift_ns:
                notes.append(f"{ctx.tag}: clock offset {-w.shift_ns / 1e6:+.3f} ms applied")
            # the kit's sched CSV counts every process of a node it has: a sysprof process
            # it did not map is there under its host pid, so its own CPU gets another name
            kit_counts_node = kit is not None and bool(kit.procs.get(ctx.idx))
            for rec, tpid in entries:
                tag = f"{ctx.tag} pid {rec.pid}"
                try:
                    name, lbs, rank = w.claims[tpid]
                    kit_named = tpid in w.claimed_uuid
                    if tpid in w.foreign:  # a kit process holds this number as a host pid
                        tpid = node_pid(CONTAINER_NS + ctx.idx, rec.pid)
                        notes.append(f"{tag}: a kit host pid has the same number; moved to {tpid}")
                        w.claim(tpid, name, lbs, rank)
                    u = w.process(tpid, name, lbs, rank)
                    # the threads' summed run-queue wait on the process, unless an imported sched CSV already gives it
                    runq_name = None if kit_named else ("run-queue wait ms/s (sysprof; the kit counts it too)"
                                                        if kit_counts_node else "run-queue wait ms/s")
                    for i, rng in enumerate(ranges):
                        if rec.proc_csv and not kit_named:
                            cpu_name = "cpu cores (sysprof; the kit counts it too)" if kit_counts_node else "cpu cores"
                            try:
                                _proc_counters(w, u, rec.proc_csv, rng, cpu_name)
                            except (OSError, ValueError) as e:
                                problems.append(Problem(tag, rec.proc_csv, f"process CPU unreadable ({e})"))
                        pn = write_process(w, ctx, rec, tpid, u, rng, sink, problems, reads, tp_notes,
                                           runq_name, span_targets)
                        notes.extend(pn if len(ranges) == 1 else [f"[detail {i + 1}] {x}" for x in pn])
                    if tpid in span_targets:  # read by atom.spans' atom_span_targets; no node offset on the run lane
                        w.instant(lane, _ns(win[0]) - w.shift_ns, "sysprof.span targets",
                                  {"process": name, "role": rec.role or "", **span_targets[tpid]})
                    if aggs is not None and rec.spans:
                        notes.extend(_write_aggregates(w, ctx, rec, tpid, u, aggs, pool_next, problems, tag, totals))
                except Exception as e:  # noqa: BLE001 - one process must not end the export
                    problems.append(Problem(tag, rec.spans or rec.mojo or rec.threads_csv or "",
                                            f"export failed ({type(e).__name__}: {e}); what it wrote before stays"))
        finished = True
    finally:
        w.shift_ns = 0
        if pool is not None:
            pool.shutdown(kill=not finished)
        totals["worker_rss_mb"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024
    try:  # every process's notes in: their flows may cross processes and nodes
        notes.extend(tp_notes.write(w))
    except Exception as e:  # noqa: BLE001 - the slices are written; only the notes are lost
        problems.append(Problem("tp notes", "", f"tracepoint notes not written ({type(e).__name__}: {e})"))
    if kit is not None and not len(tp_notes):  # a run's import says what the absent notes would have given
        cov.write(w, lane, _ns(win[0]), {"tracepoints": cov.TP_UNMEASURED})
    for p in problems:
        notes.append(f"export problem: {p.note()}")
        w.instant(lane, _ns(win[0]), "sysprof.export problem",
                  {"process": p.process, "file": os.path.basename(p.path), "path": p.path, "problem": p.what})
    if "slices" in totals:
        notes.append(f"aggregates: {totals['slices']} slices -> {totals['tracks']} tracks, {totals['values']} values in "
                     f"{totals['packets']} packets; worker decode {totals['decode_s']:.1f} s + sums "
                     f"{totals['agg_s']:.1f} s; main waited {totals['wait_s']:.1f} s, wrote {totals['write_s']:.1f} s; "
                     f"process loop {time.perf_counter() - t_start:.1f} s; max RSS main "
                     f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024} MB, a worker {totals['worker_rss_mb']} MB")
    notes.append(f"packets: {w.packets}; export problems: {len(problems)}")
    return len(problems)


def add_arguments(p: argparse.ArgumentParser) -> None:
    """export-run's options (cli.py's ``export-run`` can take them from here)."""
    p.add_argument("run")
    p.add_argument("--point", help="the run's point (points/<P>/): include everything the run importer writes")
    p.add_argument("-o", "--out", required=True, help="output .pftrace (.gz compresses)")
    p.add_argument("--window-from", type=float, help="without --point: profiling window start, epoch s")
    p.add_argument("--window-to", type=float, help="without --point: profiling window end, epoch s")
    p.add_argument("--pad", type=float, default=60.0, help="without --point: seconds kept around the window")
    p.add_argument("--cut", action="append", default=[],
                   help="A:B seconds after the window start, repeatable: only these parts in detail (slices, "
                        "samples, thread CPU); the first is the profiling window. Only they are decoded whole.")
    p.add_argument("--aggregate", action=argparse.BooleanOptionalAction, default=None,
                   help="per-second span sums of the whole range ('agg ...' counters, atom.ledger); "
                        "default: on with --cut")
    p.add_argument("--agg-bin", type=int, default=1, help="aggregate bin, whole seconds dividing 60 (default 1)")
    p.add_argument("--agg-jobs", type=int, default=None,
                   help="worker processes for the reads, aggregates and sample scans (default: CPUs allowed, at "
                        "most 8; 1 = in-process)")


def run_arguments(args: argparse.Namespace) -> int:
    window = None
    if args.window_from is not None or args.window_to is not None:
        if args.window_from is None or args.window_to is None:
            print("give both --window-from and --window-to", file=sys.stderr)
            return 2
        window = (args.window_from, args.window_to)
    try:
        cuts = [parse_cut(c) for c in args.cut]
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    # SIGTERM (systemctl stop, a unit timeout) as an exception: export_run's finally ends its workers and results
    old = signal.signal(signal.SIGTERM, _raise_on_sigterm)
    try:
        notes = export_run(args.run, args.out, point=args.point, window=window, pad_s=args.pad, cut=cuts or None,
                           aggregate=args.aggregate, agg_bin_s=args.agg_bin, agg_jobs=args.agg_jobs)
    except ExportIncomplete as e:  # data lost inside the export: an error, and no trace under the output name
        for note in e.notes:
            print(note)
        print(e, file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGTERM, old)
    for note in notes:
        print(note)
    return 0


def _raise_on_sigterm(signum: int, _frame) -> None:
    raise SystemExit(128 + signum)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hostview.export.run",
                                 description="a run dir (run.json or kit files, and/or sysprof/<node>/ dirs) -> one trace")
    add_arguments(ap)
    return run_arguments(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""One sysprof process -> its thread tracks, spans, GC, stack samples and thread CPU.

Per process: spans become
nested slices on the thread that ran them (the drain file's clock anchors map
them to epoch), GC collections slices ``gc.gen<N>``, austin samples
``stack_sample`` packets on the same threads (a sample inside that thread's GC
gets a ``<GC>`` leaf, an off-CPU one ``<off-CPU>``, an empty stack
``<stack not readable>``), per-thread CPU ticks a ``cpu cores`` counter whose
value holds over the interval it measured (written only when it changes), and the
schedstat run-queue wait a ``run-queue wait ms/s`` counter per thread and, summed
over the threads, per process (when the caller names that track).

Every source is read on its own: a cut or unreadable drain file, MOJO or CSV
(a SIGKILLed teardown, a full disk) costs only what it lost, and each loss is
a ``Problem`` the caller writes into the trace and the export log.

Span args (catalog ``arg:`` / ``ret:`` flags, e.g. pd.build's ``items`` /
``pages`` / ``desc``, pd.xfer's ``nonce`` / ``transfer`` / ``dst_blocks``) become
the slice's int debug annotations (``debug.<name>`` in SQL). A pd-send's queue
wait pairs each pd.xfer with the pd.listen.submit of the same ``nonce`` when
both carry it; without, in FIFO order.

Thread ids: the main thread takes the process's trace pid; other threads
``node_pid(node, tid)``, or ``node_pid(CONTAINER_NS + node, tid)`` when the
process itself moved there (its container pid is a kit host pid's number).
"""

from __future__ import annotations

import bisect
import contextlib
import csv
import io
import itertools
import json
import os
import pickle
import re
import shutil
import tempfile
from array import array
from collections import defaultdict
from dataclasses import dataclass, field

from hostview.attach.spans import _NO_CPU, CLIPPED, FLAGS, decode
from hostview.export.nodedir import ProcRec
from hostview.export.tpnotes import TpNotes
from hostview.sampling.mojo import resolve_tid
from hostview.sampling.mojo import scan_range as scan_mojo
from hostview.trace.stack_samples import GC_FRAME, OFFCPU_FRAME, StackSampleStream
from hostview.trace.writer import TraceWriter, node_pid

S = 1_000_000_000
CONTAINER_NS = 256  # node index offset of a moved process's pid and tids
SYNTH_TID0 = 4_100_000  # threads the registry missed, per node (below the kit's virtual pids)
UNREADABLE = ("<stack not readable>", "")
_SHORT = ("/site-packages/", "/dist-packages/", "/workspace/ATOM/")
_INTERVAL = re.compile(r"^(\d+)(us|ms|s)?$")
_DUR_MAX = (1 << 63) - 1
PAIR_ARG = "nonce"  # the arg pd.listen.submit and pd.xfer share (the consumer's write_nonce)


@dataclass
class Problem:
    """A source the export could not read whole: what it kept is in the trace."""

    process: str  # "<node tag> pid <pid>"
    path: str
    what: str

    def note(self) -> str:
        return f"{self.process}: {os.path.basename(self.path)}: {self.what}"


def short_path(path: str) -> str:
    for mark in _SHORT:
        if mark in path:
            return path.split(mark, 1)[1]
    return path


def austin_interval_ns(idx_path: str) -> int:
    """The sampling interval from the tap header's austin argv (default 10 ms)."""
    try:
        with open(idx_path, "rb") as f:
            argv = json.loads(f.readline())["argv"]
        m = _INTERVAL.match(argv[argv.index("-i") + 1])
    except (OSError, ValueError, KeyError, IndexError):
        return 10_000_000
    if not m:
        return 10_000_000
    return int(m.group(1)) * {"us": 1_000, "ms": 1_000_000, "s": S, None: 1_000}[m.group(2)]


def sampler_cost(mojo: str) -> dict:
    p = mojo + ".end.json"
    if not os.path.exists(p):
        return {}
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def complete_lines(path: str) -> io.StringIO:
    """A text file without a torn last line (one cut mid-write ends without a newline)."""
    with open(path, errors="replace") as f:
        text = f.read()
    return io.StringIO(text if text.endswith("\n") else text[: text.rfind("\n") + 1])


def pd_queue_by_id(spans: dict, amap: dict) -> tuple[dict[int, int], str] | None:
    """Queue wait by id: each pd.xfer from the pd.listen.submit with its PAIR_ARG (a
    nonce a send, so lost records, other submit threads or a submit without a send, e.g.
    a failure notice, cost only their own pair); within one id the earliest submit not
    yet taken at or before the send. None when the slices carry no such ids (FIFO then)."""
    sl = spans["slices"]
    subs: dict[int, list[int]] = defaultdict(list)
    xfers = []
    for i, a in amap.items():
        v = a.get(PAIR_ARG)
        if v is None or sl.flag[i] == CLIPPED:
            continue
        label = sl.label(i)
        if label == "pd.listen.submit":
            subs[v].append(sl.ts[i])
        elif label == "pd.xfer":
            xfers.append((sl.ts[i], v, i))
    if not xfers or not subs:
        return None
    n_x = sum(1 for i in range(len(sl)) if sl.flag[i] != CLIPPED and sl.label(i) == "pd.xfer")
    for ts_list in subs.values():
        ts_list.sort()
    xfers.sort()
    out = {}
    for ts, v, i in xfers:
        ts_list = subs.get(v)
        if ts_list and ts_list[0] <= ts:
            out[i] = ts - ts_list.pop(0)
    left = sum(map(len, subs.values()))
    note = f"queue wait paired by {PAIR_ARG}: {len(out)} of {n_x} sends"
    if n_x - len(out):
        note += f" ({n_x - len(out)} without a submit in the decoded range or without the arg)"
    if left:
        note += f"; {left} submits without a send (failure notices, chunked, or sent after the range)"
    return out, note


def pd_queue_ns(spans: dict, amap: dict | None = None) -> tuple[dict[int, int], str]:
    """A pd-send's queue wait per send, submit (pd.listen.submit, listener) to the send's
    start on a worker (pd.xfer). By id when the slices carry PAIR_ARG (pd_queue_by_id);
    else the k-th submit to the k-th send, one FIFO executor, the decoded region's sends
    and submits offset by the ones before it (decode's "before" counts), and not paired
    (fail closed) when records were lost or submits come from more than one thread: a
    shifted pairing would be wrong for every later send. -> ({slice index: ns}, note)."""
    if amap is None:
        amap = spans["slices"].arg_map()
    keyed = pd_queue_by_id(spans, amap)
    if keyed is not None:
        return keyed
    subs, xfers = [], []
    for i, (slot, label, ts, _dur, _depth, flags, _cpu) in enumerate(spans["slices"]):
        if flags == "clipped":
            continue
        if label == "pd.listen.submit":
            subs.append((ts, slot))
        elif label == "pd.xfer":
            xfers.append((ts, i))
    if not xfers:
        return {}, ""
    lost = spans["stats"].get("lost_total", spans["stats"].get("lost", 0))
    if lost:
        return {}, f"queue wait not paired: {lost} records lost (the ring lapped the drainer)"
    if spans["stats"].get("unwritten"):
        return {}, f"queue wait not paired: {spans['stats']['unwritten']} records lost (never packed when drained)"
    if len({slot for _ts, slot in subs}) > 1:
        return {}, f"queue wait not paired: submits from {len({s for _t, s in subs})} threads, not one listener"
    subs.sort()
    xfers.sort()
    before = spans.get("before") or {}
    shift = before.get("pd.xfer", 0) - before.get("pd.listen.submit", 0)
    out = {}
    for k, (ts, i) in enumerate(xfers):
        j = k + shift
        if 0 <= j < len(subs):
            out[i] = ts - subs[j][0]
    if not out:
        return {}, f"queue wait not paired: {len(subs)} submits for {len(xfers)} sends in the decoded range"
    neg = sum(1 for q in out.values() if q < 0)
    if neg:
        return {}, f"queue wait not paired: {neg} sends start before their submit (not one FIFO executor?)"
    return out, f"queue wait paired: {len(out)} of {len(xfers)} sends"


@dataclass
class NodeCtx:
    idx: int
    tag: str
    synth: dict[int, int] = field(default_factory=dict)  # ns -> next synthetic tid


def _mojo_idx(mojo: str) -> str | None:
    idx = mojo + ".idx"
    return idx if os.path.exists(idx) else None


def _scan_job(mojo: str, ranges: list[tuple[int, int]]) -> tuple[list, dict]:
    """A worker's sample scan of every range (tids resolved by the caller)."""
    info: dict = {}
    return scan_mojo(mojo, _mojo_idx(mojo), ranges, info=info)[1], info


def _slice_order(sl) -> array:
    """write_process's slice order: per thread by start, a parent before its child at the same
    start; one int key a slice (a tuple of three costs ~3x the memory on an hour of a pd-send)."""
    slot_c, ts_c, dur_c = sl.slot, sl.ts, sl.dur
    return array("q", sorted(range(len(sl)), key=lambda i: (slot_c[i] << 128) | (ts_c[i] << 64) | (_DUR_MAX - dur_c[i])))


def _detail_job(spans: str | None, threads_csv: str | None, ranges: list[tuple[int, int]], pd_send: bool) -> tuple:
    """A worker's reads for write_process (each range's decode with its slice order, arg map and
    pd-send queue pairing; the thread CPU CSV); a failed read is returned as its exception."""
    out: dict = {}
    scan: dict = {}
    for rng in ranges if spans else ():
        try:
            d = decode(spans, rng, scan_cache=scan)
        except Exception as e:  # noqa: BLE001 - raised again where write_process reads it
            out[rng] = e
            continue
        if d.get("anchors") and d.get("mono_to_epoch") is not None:
            sl = d["slices"]
            with contextlib.suppress(Exception):  # write_process computes what is missing and raises where it did
                d["order"] = _slice_order(sl)
                d["amap"] = sl.arg_map()
                d["queue"] = pd_queue_ns(d, d["amap"]) if pd_send else None
        out[rng] = d
    cpu: object = None
    if threads_csv:
        try:
            cpu = read_thread_cpu(threads_csv)
        except (OSError, ValueError) as e:
            cpu = e
    return out, cpu


def _job_to_file(dirpath: str, fn, *args) -> str:
    """A worker's job: fn's result pickled to a file in dirpath, its path returned (a big result
    sent down the pool's pipe waits on the main process's GIL, and the worker with it)."""
    r = fn(*args)
    fd, path = tempfile.mkstemp(dir=dirpath, suffix=".pkl")
    with os.fdopen(fd, "wb") as f:
        pickle.dump(r, f, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def _remove_dead_dirs(root: str, prefix: str) -> None:
    """Remove the result dirs (prefix + pid) of exports killed before their cleanup (SIGKILL, OOM)."""
    for name in os.listdir(root):
        if not name.startswith(prefix):
            continue
        try:
            os.kill(int(name[len(prefix):].split("-", 1)[0]), 0)
        except ProcessLookupError:
            shutil.rmtree(os.path.join(root, name), ignore_errors=True)
        except (ValueError, OSError):  # not a pid, or another user's live process
            continue


class JobPool:
    """export-run's spawn workers. Results come back as files (_job_to_file) in a dir named by
    the export's pid namespace and pid; result() runs a job in the calling process, which needs
    it now, when no worker has started it or a worker died."""

    def __init__(self, workers: int):
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        root = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
        try:
            pid_ns = os.stat("/proc/self/ns/pid").st_ino
        except OSError:
            pid_ns = 0
        prefix = f"sysprof-export-{pid_ns}-"
        _remove_dead_dirs(root, prefix)
        self.dir = tempfile.mkdtemp(prefix=f"{prefix}{os.getpid()}-", dir=root)
        self.ex = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))

    def submit(self, fn, *args) -> tuple:
        return self.ex.submit(_job_to_file, self.dir, fn, *args), fn, args

    def result(self, job: tuple):
        from concurrent.futures.process import BrokenProcessPool

        fut, fn, args = job
        if fut.cancel():
            return fn(*args)
        try:
            path = fut.result()
        except BrokenProcessPool:  # a worker died (e.g. OOM-killed), breaking the pool: the job runs here
            return fn(*args)
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        finally:
            os.remove(path)

    def shutdown(self, kill: bool = False) -> None:
        """kill: the export is ending early, so the running jobs are killed, not waited for."""
        if kill:
            for p in list((self.ex._processes or {}).values()):
                p.kill()
        self.ex.shutdown(cancel_futures=True)
        shutil.rmtree(self.dir, ignore_errors=True)


class ExportReads:
    """What export-run reads once for every detail range (write_process runs once a range):
    each MOJO file's samples of all ranges in one streaming pass, on the export's worker
    pool when it has one (prefetch), each drain file's chunk index (span_scan), and on the
    pool each process's decodes and thread CPU (prefetch_detail)."""

    def __init__(self, ranges: list[tuple[int, int]], pool=None):
        self.ranges = list(ranges)
        self.pool = pool
        self._fut: dict = {}
        self._got: dict[str, tuple[dict, dict]] = {}
        self._scans: dict[str, dict] = {}
        self._detail_fut: dict = {}
        self._detail: dict = {}

    def span_scan(self, path: str) -> dict:
        """decode()'s scan_cache of one drain file."""
        return self._scans.setdefault(path, {})

    def prefetch_detail(self, rec: ProcRec) -> None:
        key = (rec.spans, rec.threads_csv)
        if self.pool is not None and (rec.spans or rec.threads_csv) and key not in self._detail_fut:
            self._detail_fut[key] = self.pool.submit(_detail_job, rec.spans, rec.threads_csv, self.ranges,
                                                     rec.role == "pd_send")

    def _details(self, rec: ProcRec) -> tuple | None:
        key = (rec.spans, rec.threads_csv)
        got = self._detail.get(key)
        if got is None:
            fut = self._detail_fut.pop(key, None)
            if fut is None:
                return None
            got = self._detail[key] = [*self.pool.result(fut), set()]
        return got

    def detail_spans(self, rec: ProcRec, t_range: tuple[int, int]):
        """The prefetched decode of t_range (a dict, or the exception decode raised); None: read it here."""
        got = self._details(rec)
        if got is None or t_range not in got[0]:
            return None
        return got[0].pop(t_range)

    def detail_cpu(self, rec: ProcRec, t_range: tuple[int, int]):
        """The prefetched thread CPU (clk, rows, comm) or its OSError / ValueError; None: read it here."""
        got = self._details(rec)
        if got is None or got[1] is None or t_range in got[2]:
            return None
        got[2].add(t_range)
        cpu = got[1]
        if isinstance(cpu, tuple):  # every range reads its own copy (write_process sorts the rows)
            clk, rows, comm = cpu
            cpu = (clk, {t: list(r) for t, r in rows.items()}, comm)
        return cpu

    def prefetch(self, mojo: str) -> None:
        if self.pool is not None and mojo not in self._fut:
            self._fut[mojo] = self.pool.submit(_scan_job, mojo, self.ranges)

    def samples(self, mojo: str, idx: str | None, t_range: tuple[int, int], threads_map: dict, info: dict) -> list:
        if t_range not in self.ranges:
            return scan_mojo(mojo, idx, [t_range], threads_map=threads_map, info=info)[1][0]
        got = self._got.get(mojo)
        if got is None:
            fut = self._fut.pop(mojo, None)
            if fut is not None:
                outs, inf = self.pool.result(fut)
            else:
                inf = {}
                outs = scan_mojo(mojo, idx, self.ranges, info=inf)[1]
            got = self._got[mojo] = (dict(zip(self.ranges, outs, strict=True)), inf)
        part = got[0].pop(t_range, None)
        if not got[0]:
            del self._got[mojo]
        info.update(got[1])
        if part is None:  # a range asked twice: read again
            return scan_mojo(mojo, idx, [t_range], threads_map=threads_map, info=info)[1][0]
        # tids as this call's thread table resolves them
        return [(r[0], r[1], resolve_tid(r[3], r[1], threads_map), *r[3:]) for r in part]


class SampleSink:
    """The run's one stack-sample sequence, opened on the first sample."""

    def __init__(self, w: TraceWriter):
        self._w = w
        self._ss: StackSampleStream | None = None

    def __call__(self) -> StackSampleStream:
        if self._ss is None:
            self._ss = StackSampleStream(self._w)
        return self._ss


def read_thread_cpu(path: str) -> tuple[int, dict[int, list[tuple[float, int, int | None]]], dict[int, str]]:
    """threads/<key>.csv -> (clk_tck, tid -> [(epoch, ticks, runq_ns or None)], tid -> comm)."""
    clk, rows, comm = 100, defaultdict(list), {}
    f = complete_lines(path)
    first = f.readline()
    if "clk_tck=" in first:
        clk = int(first.strip().split("=")[1])
    else:
        f.seek(0)
    for r in csv.DictReader(f):
        try:
            tid = int(r["tid"])
            rq = r.get("runq_ns")  # empty where the collector read stat, not schedstat
            rows[tid].append((float(r["epoch"]), int(r["ticks"]), int(rq) if rq else None))
        except (KeyError, TypeError, ValueError):
            continue
        comm[tid] = r.get("comm") or ""
    return clk, rows, comm


def read_spans(rec: ProcRec, tag: str, t_range: tuple[int, int], problems: list[Problem],
               scan_cache: dict | None = None, decoded=None) -> dict | None:
    """The drain file's records in t_range (epoch ns); None when nothing is readable.
    decoded: that decode, made elsewhere (or the exception it raised)."""
    try:
        if isinstance(decoded, BaseException):
            raise decoded
        d = decoded if decoded is not None else decode(rec.spans, t_range, scan_cache=scan_cache)
    except Exception as e:  # noqa: BLE001 - one file must not end the export
        problems.append(Problem(tag, rec.spans, f"spans unreadable ({type(e).__name__}: {e}); none exported"))
        return None
    st = d["stats"]
    if st.get("error"):
        kept = f"kept {len(d['slices'])} slices" if d.get("anchors") else "nothing kept"
        problems.append(Problem(tag, rec.spans, f"spans cut or damaged ({st['error']}); {kept}"))
    elif st.get("truncated"):
        problems.append(Problem(tag, rec.spans, f"spans: last {st['truncated']} bytes cut (a torn last chunk)"))
    if not d.get("anchors") or d.get("mono_to_epoch") is None:
        return None
    return d


_TARGET_CLASSES = ("absent", "optional", "unused", "unclassified")


def span_target_summary(meta: dict) -> dict:
    """A drain header's targets the hook could not arm, by class: absent = not found in a
    module the process imported (the catalog does not match this ATOM build), optional = the
    same for a target flagged "opt" (expected), unused = its module never imported (a path
    the deployment did not run: expected), unclassified = an older hook's entry without a
    cause, refused = found but not armable (spans.py's reason). -> {"targets": n, "<class>":
    count, "<class>_names": "label (module:qualname), ..."}, the trace args of the process's
    'sysprof.span targets' instant."""
    out: dict = {"targets": len(meta.get("targets") or []) + int(meta.get("missing_n") or len(meta.get("missing") or []))}
    names: dict[str, list[str]] = {k: [] for k in (*_TARGET_CLASSES, "refused")}
    for m in meta.get("missing") or []:
        why = m.get("why")
        cls = ("unclassified" if why is None else "unused" if why == "module not imported"
               else "optional" if m.get("optional") else "absent")
        names[cls].append(f"{m.get('label')} ({m.get('module')}:{m.get('qualname')})")
    names["refused"] = [f"{t.get('label')} ({t.get('refused')})" for t in meta.get("targets") or [] if "refused" in t]
    shed = int(meta.get("missing_n") or 0) - len(meta.get("missing") or [])
    for cls, ns in names.items():
        out[cls] = len(ns) + (shed if cls == "unclassified" and shed > 0 else 0)
        out[f"{cls}_names"] = ", ".join(ns)
    return out


def write_process(
    w: TraceWriter,
    node: NodeCtx,
    rec: ProcRec,
    trace_pid: int,
    proc_uuid: int,
    t_range: tuple[int, int],
    sink: SampleSink,
    problems: list[Problem],
    reads: ExportReads | None = None,
    tp_notes: TpNotes | None = None,
    proc_runq: str | None = None,
    span_targets: dict | None = None,
) -> list[str]:
    """Write one process; a source it cannot read adds a Problem and the rest still goes out.
    reads: the export's ExportReads (each file read once for all its ranges). tp_notes:
    the export's TpNotes, which writes the tracepoint notes once every process is in
    (flows across processes); without, this process's are written here. proc_runq: the
    process counter track that gets its threads' summed run-queue wait (None: none).
    span_targets: gets span_target_summary of the drain header under trace_pid (once a process)."""
    notes: list[str] = []
    tag = f"{node.tag} pid {rec.pid}"
    t0, t1 = t_range
    pre = reads.detail_spans(rec, t_range) if reads is not None and rec.spans else None
    scan = reads.span_scan(rec.spans) if reads is not None and rec.spans and pre is None else None
    spans = read_spans(rec, tag, t_range, problems, scan, pre) if rec.spans else None
    mono_to_epoch = 0
    threads: dict[int, str] = {}  # container tid -> name
    if spans:
        mono_to_epoch = spans["mono_to_epoch"]
        for nat, name in spans["threads"].values():
            if nat:
                threads[nat] = name
        st = spans["stats"]
        notes.append(f"{tag}: {len(spans['slices'])} slices, {len(spans['gc'])} gc, lost {st.get('lost', 0)}, "
                     f"repaired {st.get('repaired', 0)}, orphan exits {st.get('orphan_exits', 0)}, "
                     f"chunks {st.get('chunks_decoded', '?')}/{st.get('chunks_total', '?')}"
                     + (f", unwritten {st['unwritten']} (records never packed when drained)"
                        if st.get("unwritten") else ""))
        tg = span_target_summary(spans["meta"])
        if span_targets is not None:
            span_targets.setdefault(trace_pid, tg)
        for cls, what in (("absent", "not found in its imported module (the catalog does not match this ATOM build)"),
                          ("optional", "not found, flagged opt"), ("unclassified", "missing (an older hook: no cause)"),
                          ("refused", "refused")):
            if tg[cls]:
                notes.append(f"{tag}: span targets {what}: {tg[f'{cls}_names']}")
        if tg["unused"]:
            notes.append(f"{tag}: {tg['unused']} span targets in modules this process never imported")

    clk, cpu_rows, comm = 100, {}, {}
    if rec.threads_csv:
        pre_cpu = reads.detail_cpu(rec, t_range) if reads is not None else None
        try:
            if isinstance(pre_cpu, BaseException):
                raise pre_cpu
            clk, cpu_rows, comm = pre_cpu if pre_cpu is not None else read_thread_cpu(rec.threads_csv)
        except (OSError, ValueError) as e:
            problems.append(Problem(tag, rec.threads_csv, f"thread CPU unreadable ({e}); none exported"))

    same_ns = trace_pid == node_pid(node.idx, rec.pid)
    ns = node.idx if same_ns else CONTAINER_NS + node.idx

    def tmap(tid: int) -> int:
        return trace_pid if tid == rec.pid else node_pid(ns, tid)

    ttrack: dict[int, int] = {}  # container tid -> track uuid

    def thread_track(tid: int) -> int:
        u = ttrack.get(tid)
        if u is None:
            name = threads.get(tid) or comm.get(tid) or f"tid {tid}"
            u = ttrack[tid] = w.thread(proc_uuid, trace_pid, tmap(tid), name)
        return u

    # The main thread first, then the registry's threads by tid.
    main = next((t for t, n in threads.items() if n == "MainThread"), rec.pid)
    thread_track(main)
    for tid in sorted(threads):
        thread_track(tid)

    gc_iv: dict[int, list[tuple[int, int]]] = defaultdict(list)
    if spans:
        sl = spans["slices"]
        slot_tid = {slot: nat for slot, (nat, _n) in spans["threads"].items()}
        queue: dict[int, int] = {}
        amap = spans.get("amap")
        if amap is None:
            amap = sl.arg_map()  # {slice index: {name: int64}}: the few slices with args
        if amap:
            notes.append(f"{tag}: args on {len(amap)} slices ({spans['stats'].get('args', 0)} values)")
        if rec.role == "pd_send":
            queue, note = spans.get("queue") or pd_queue_ns(spans, amap)
            if note:
                notes.append(f"{tag}: {note}")
        n_out = 0
        order = spans.get("order")
        slot_c, ts_c, dur_c, flag_c, cpu_c, fid_c, labels = sl.slot, sl.ts, sl.dur, sl.flag, sl.cpu, sl.fid, sl.labels
        names: dict = {}  # fid -> its slice name
        wslice = w.slice
        for i in _slice_order(sl) if order is None else order:
            tid = slot_tid.get(slot_c[i])
            ts, dur = ts_c[i], dur_c[i]
            e0 = ts + mono_to_epoch
            if tid is None or e0 > t1 or e0 + dur < t0:  # kept when it overlaps the range: a parent with its child
                continue
            args: dict = {}
            cpu = cpu_c[i]
            if cpu != _NO_CPU:
                args["cpu_ms"] = round(cpu / 1e6, 3)
                args["offcpu_ms"] = round((dur - cpu) / 1e6, 3)
            flags = FLAGS[flag_c[i]]
            if flags:
                args["flags"] = flags
            if i in queue:
                args["queue_ms"] = round(queue[i] / 1e6, 3)
            a = amap.get(i)
            if a:
                args.update(a)
            u = ttrack.get(tid) or thread_track(tid)
            name = names.get(fid_c[i])
            if name is None:
                name = names[fid_c[i]] = str(labels.get(fid_c[i], fid_c[i]))
            wslice(u, e0, dur, name, args or None)
            n_out += 1
        for slot, name, ts, dur, collected in spans["gc"]:
            tid = slot_tid.get(slot)
            e0 = ts + mono_to_epoch
            if tid is None or e0 > t1 or e0 + dur < t0:
                continue
            w.slice(thread_track(tid), e0, dur, name, {"collected": collected})
            gc_iv[tid].append((e0, e0 + dur))
        for iv in gc_iv.values():
            iv.sort()
        if n_out < len(sl):
            notes.append(f"{tag}: {len(sl) - n_out} slices outside the trace range")
        if len(spans["notes"]):
            tpn = TpNotes() if tp_notes is None else tp_notes
            note = tpn.add(spans, rec.spans, node.idx, tag, t_range, slot_tid, thread_track)
            if note:
                notes.append(note)
            if tp_notes is None:
                notes.extend(tpn.write(w))

    n_cpu = n_rq = 0
    all_rq: list[tuple[float, float, float]] = []  # every thread's (from, to, run-queue ms/s)
    for tid, rows in sorted(cpu_rows.items()):
        rows.sort()
        pts, rq = [], []
        for (ta, ka, qa), (tb, kb, qb) in itertools.pairwise(rows):
            if tb > ta and t0 <= ta * S <= t1:
                if kb >= ka:
                    pts.append((ta, tb, round((kb - ka) / clk / (tb - ta), 3)))
                if qa is not None and qb is not None and qb >= qa:
                    rq.append((ta, tb, round((qb - qa) / 1e6 / (tb - ta), 2)))
        all_rq += rq
        ran = any(v for _a, _b, v in pts)
        if ran:  # never on a CPU in range (pd-send's idle native threads): no track
            _held_counter(w, w.counter_track(thread_track(tid), "cpu cores", "cores"), pts)
            n_cpu += 1
        if rq and (ran or any(v for _a, _b, v in rq)):  # a thread that ran and never waited: a measured 0
            _held_counter(w, w.counter_track(thread_track(tid), "run-queue wait ms/s", "ms"), rq)
            n_rq += 1
    if cpu_rows:
        notes.append(f"{tag}: cpu counters for {n_cpu} of {len(cpu_rows)} threads (the rest never ran)")
    if all_rq:
        summed = _summed(all_rq) if proc_runq else []
        if summed:
            tr = w.counter_track(proc_uuid, proc_runq, "ms")
            for t, v in summed:
                w.counter(tr, int(t * S), v)
        notes.append(f"{tag}: run-queue wait counters for {n_rq} threads"
                     + (f", summed on '{proc_runq}'" if summed else " (no process sum)"))

    if rec.mojo and os.path.exists(rec.mojo):
        notes.extend(_write_samples(rec, tag, trace_pid, threads, gc_iv, (t0, t1), node, ns, tmap, thread_track, sink,
                                    problems, reads))
    notes.append(f"{tag}: {len(ttrack)} thread tracks")
    return notes


def _held_counter(w: TraceWriter, tr: int, pts: list[tuple[float, float, float]]) -> None:
    """(from, to, value) intervals as a counter that holds each value over its interval, written where it
    changes, and 0 at the end when the last value is not: nothing measured after."""
    prev = None
    for ta, _tb, v in pts:
        if v != prev:
            w.counter(tr, int(ta * S), v)
            prev = v
    if prev:
        w.counter(tr, int(pts[-1][1] * S), 0.0)


def _summed(parts: list[tuple[float, float, float]]) -> list[tuple[float, float]]:
    """The sum of interval-held values: (time, value) where the rounded sum changes, ending at 0."""
    ev: dict[float, float] = defaultdict(float)
    for a, b, v in parts:
        ev[a] += v
        ev[b] -= v
    out: list[tuple[float, float]] = []
    acc, prev = 0.0, None
    for t in sorted(ev):
        acc += ev[t]
        v = round(acc, 2) + 0.0  # no -0.0 from float residue
        if v != prev:
            out.append((t, v))
            prev = v
    return out


def _write_samples(rec, tag, trace_pid, threads, gc_iv, t_range, node, ns, tmap, thread_track, sink, problems,
                   reads=None) -> list[str]:
    """The MOJO's samples in t_range, streamed (mojo.scan_range): never the whole file in memory."""
    idx = rec.mojo + ".idx"
    tmap_names = {str(rec.pid): {name: tid for tid, name in threads.items()}}
    info: dict = {}
    idx_arg = _mojo_idx(rec.mojo)
    try:
        if reads is None:
            samples = scan_mojo(rec.mojo, idx_arg, [t_range], threads_map=tmap_names, info=info)[1][0]
        else:
            samples = reads.samples(rec.mojo, idx_arg, t_range, tmap_names, info)
    except Exception as e:  # noqa: BLE001 - one file must not end the export
        problems.append(Problem(tag, rec.mojo, f"samples unreadable ({type(e).__name__}: {e}); none exported"))
        return []
    n_all = info.get("samples", 0)
    if info.get("cut"):
        problems.append(Problem(tag, rec.mojo, f"samples cut: {info['cut']}; kept {n_all} samples, "
                                               f"{info['kept_bytes']} of {info['bytes']} bytes"))
    if n_all and info.get("no_time") == n_all:
        problems.append(Problem(tag, idx, f"no sample has a time anchor (index: {info.get('arrivals')}); "
                                          f"{n_all} samples dropped"))
    default_w = rec.austin_interval_us * 1000 if rec.austin_interval_us else austin_interval_ns(idx)
    ss = sink()
    timed = info.get("timed", {})
    n_gc = n_idle = n_in = 0
    n_drop = info.get("no_time", 0)
    n_other = sum(v for p, v in timed.items() if p != rec.pid)  # austin -C children: their own mojo carries them
    synthetic: dict[str, int] = {}
    for ts, spid, tid, tname, frames, flags, weight in samples:
        if spid != rec.pid:
            continue
        n_in += 1
        if tid is None:  # a thread the registry missed: keep it under its Python name
            tid = synthetic.get(tname)
            if tid is None:
                k = node.synth.get(ns, SYNTH_TID0)
                node.synth[ns] = k + 1
                tid = synthetic[tname] = k
                threads[tid] = f"{tname} (tid unknown)"
        fr = [(fn, short_path(path)) for fn, path, _line in frames] or [UNREADABLE]
        leaf = None
        iv = gc_iv.get(tid)
        if iv:
            j = bisect.bisect_right(iv, (ts, 1 << 62)) - 1
            if j >= 0 and iv[j][0] <= ts < iv[j][1]:
                leaf = GC_FRAME
                n_gc += 1
        if leaf is None and "idle" in flags:
            leaf = OFFCPU_FRAME
            n_idle += 1
        thread_track(tid)
        ss.sample(ts, trace_pid, tmap(tid), fr, weight or default_w, leaf)
    n_out = timed.get(rec.pid, 0) - n_in
    note = (f"{tag}: samples {n_all} (gc {n_gc}, off-CPU {n_idle}, outside range {n_out}, "
            f"no time {n_drop}, other pids {n_other}, unknown threads {len(synthetic)})")
    return [note]

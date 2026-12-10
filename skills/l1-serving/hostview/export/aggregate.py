# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Full-window span aggregates: a whole drain file as per-second sums, in bounded memory.

An hour of a PP8 producer is ~10^8 slices (~6 GB of trace): export-run writes slices
only for its detail window(s) and, beside them, these sums over the whole range. The
file is read with ``decode(path, t_range)`` one window of chunks at a time (each closed
at the first bin edge where the chunks' record counts reach ~``TARGET_SLICES`` slices, so
memory follows the window, never the file, however bursty the file is).

Per second (epoch-aligned bins of ``bin_ns``) and key (thread group, parent label,
label, resumed): ``total`` = wall ns inside the span, ``self`` = total minus its direct
children's (GC slices are children, as in ``atom_span``), ``n`` = spans that start in
the bin, ``cpu`` = thread CPU ns of spans that record it (spread over their wall time);
per process ``gc`` = ns in GC on any thread. Nesting is by containment per thread,
exactly as trace processor nests the exported slices, so on a detail window the sums
equal ``atom_span_ledger``'s (``atom.ledger``'s ``atom_agg_vs_detail`` checks it).

Window edges: decode cuts a span open across its region ("clipped"). A span open at a
window's end is carried into the next window with its true start, and that window's
clipped copy gets the true start back (or, when the process recorded nothing there,
the carried span alone covers the window): a long idle wait counts whole. A span still
open when the file ends counts until its last chunk.

Encoding (counter tracks; ledger.sql parses the names):
  thread-scoped, under the thread that ran the spans (the exporter's own thread track):
    ``agg self · <path>`` ns/s, ``agg n · <path>`` /s, ``agg total · <path>`` ns/s (only
    when it ever differs from self: the span has children), ``agg cpu · <path>`` ns/s
    (only spans that record CPU); values per bin (units ns/<bin>s, /<bin>s for bins
    > 1 s); <path> = ``<parent> > <label>`` or ``<label>`` at top level,
    `` (resumed)`` appended for a generator span's later segments.
  a thread pool (>= 2 threads whose names differ only in their last number, e.g. a
    pd-send's ``ThreadPoolExecutor-0_<n>`` workers) is one synthetic thread
    ``pool[<threads>] <GLOB of the member names>``: its sums cover every member.
  process-scoped: ``agg gc`` ns/s.
  Values are integer ns, written only when they change (a value holds until the next
  one; a series ends with 0); a process's changes in a second go out up to 9 to a
  packet: a counter event (its own value may be 0) carrying up to 8 nonzero extra
  counter values (trace processor v59 takes at most 8, and reads every extra from the
  first 0 on as 0).
"""

from __future__ import annotations

import bisect
import operator
import re
import time
from array import array
from collections import defaultdict
from dataclasses import dataclass, field

from hostview.attach.spans import CLIPPED, RESUMED, decode
from hostview.trace.writer import _TE, TraceWriter

S = 1_000_000_000
BIN_NS = S
PAD_NS = S  # decode pad around each window (>= one drain chunk)
TARGET_SLICES = 400_000  # per decode window: ~1 KB a slice in flight (measured)
RECORDS_PER_SLICE = 2.2  # ENTER + EXIT, CPU and GC records now and then
MAX_EXTRA = 8  # trace processor drops an event with more extra counter values
POOL_TID0 = 4_190_000  # synthetic pool threads, per node namespace (below pid_max 2**22)
INF = 1 << 62
_NO_CPU = -(1 << 63)
_M63 = 1 << 63
_K0, _K1, _K2 = operator.itemgetter(0), operator.itemgetter(1), operator.itemgetter(2)
_LAST_NUM = re.compile(r"\d+(?=\D*$)")
_GLOB_SPECIAL = re.compile(r"([*?\[])")


def _glob_escape(s: str) -> str:
    return _GLOB_SPECIAL.sub(r"[\1]", s)


def pool_glob(name: str) -> str | None:
    """The GLOB a pool member's name matches: its last number as ``*``; None without one."""
    m = _LAST_NUM.search(name)
    if not m:
        return None
    return _glob_escape(name[: m.start()]) + "*" + _glob_escape(name[m.end():])


@dataclass
class Group:
    """Where a key's spans ran: one thread (tid) or a pool of threads (tid None)."""

    tid: int | None
    name: str
    members: list[int] = field(default_factory=list)


@dataclass
class Key:
    group: int
    parent: str
    label: str
    resumed: bool
    total: array
    self_: array
    n: array
    cpu: array | None = None
    has_children: bool = False

    def path(self) -> str:
        p = f"{self.parent} > {self.label}" if self.parent else self.label
        return p + " (resumed)" if self.resumed else p


@dataclass
class ProcAgg:
    """One process's aggregates over bins [b0, b1) (bin k = [k * bin_ns, (k + 1) * bin_ns))."""

    path: str
    bin_ns: int
    b0: int
    b1: int
    groups: list[Group]
    keys: list[Key] = field(default_factory=list)
    gc: array | None = None
    windows: int = 0
    window_s: int = 0  # the longest decode window
    slices: int = 0
    max_window_slices: int = 0
    carried: int = 0
    lost: int = 0
    decode_s: float = 0.0
    agg_s: float = 0.0
    errors: list[str] = field(default_factory=list)

    @property
    def nbins(self) -> int:
        return self.b1 - self.b0


def _zeros(n: int) -> array:
    return array("q", bytes(8 * n))


class _Acc:
    """Adds intervals [a, b) (epoch ns) into per-bin arrays of one process."""

    def __init__(self, agg: ProcAgg):
        self.agg = agg
        self.bin = agg.bin_ns
        self.base = agg.b0 * agg.bin_ns
        self.index: dict[tuple, Key] = {}
        self.slot_group: dict[int, int] = {}

    def key(self, group: int, parent: str, label: str, resumed: bool) -> Key:
        k = self.index.get((group, parent, label, resumed))
        if k is None:
            n = self.agg.nbins
            k = Key(group, parent, label, resumed, _zeros(n), _zeros(n), _zeros(n))
            self.index[(group, parent, label, resumed)] = k
            self.agg.keys.append(k)
        return k

    def add(self, arr: array, a: int, b: int, sign: int = 1) -> None:
        bn = self.bin
        ia = (a - self.base) // bn
        ib = (b - 1 - self.base) // bn
        if ia == ib:
            arr[ia] += sign * (b - a)
            return
        edge = self.base + (ia + 1) * bn
        arr[ia] += sign * (edge - a)
        for i in range(ia + 1, ib):
            arr[i] += sign * bn
        arr[ib] += sign * (b - (self.base + ib * bn))

    def add_scaled(self, arr: array, a: int, b: int, value: int, over: int) -> None:
        """value spread over [a, b) in proportion to each bin's part of ``over`` ns."""
        bn = self.bin
        ia = (a - self.base) // bn
        ib = (b - 1 - self.base) // bn
        if ia == ib:
            arr[ia] += value * (b - a) // over
            return
        t = a
        for i in range(ia, ib + 1):
            e = min(b, self.base + (i + 1) * bn)
            arr[i] += value * (e - t) // over
            t = e


def _groups(threads: dict[int, tuple[int, str]]) -> tuple[list[Group], dict[int, int]]:
    """slot -> group: a thread, or a pool of >= 2 threads named alike."""
    by_glob: dict[str, set[int]] = defaultdict(set)
    for nat, name in threads.values():
        if nat:
            g = pool_glob(name)
            if g is not None:
                by_glob[g].add(nat)
    groups: list[Group] = []
    gid: dict[object, int] = {}
    slot_group: dict[int, int] = {}
    for slot in sorted(threads):
        nat, name = threads[slot]
        if not nat:
            continue
        g = pool_glob(name)
        if g is not None and len(by_glob[g]) >= 2:
            k: object = ("pool", g)
            if k not in gid:
                gid[k] = len(groups)
                groups.append(Group(None, g, sorted(by_glob[g])))
        else:
            k = ("tid", nat)
            if k not in gid:
                gid[k] = len(groups)
                groups.append(Group(nat, name, [nat]))
        slot_group[slot] = gid[k]
    return groups, slot_group


def _windows(chunk_records: list[tuple[int, int]], b0: int, b1: int, bin_ns: int, target: int) -> list[tuple[int, int]]:
    """Decode windows [w0, w1) in bins over [b0, b1): each closed at the first bin edge where
    the records drained in it reach target slices (RECORDS_PER_SLICE a slice), >= 1 bin."""
    per_bin: dict[int, int] = {}
    for real, n in chunk_records:
        b = (real - 1) // bin_ns  # a chunk holds the records claimed before its drain
        if b0 <= b < b1:
            per_bin[b] = per_bin.get(b, 0) + n
    need = target * RECORDS_PER_SLICE
    out, w0, acc = [], b0, 0
    for b in sorted(per_bin):
        acc += per_bin[b]
        if acc >= need:
            out.append((w0, b + 1))
            w0, acc = b + 1, 0
    if w0 < b1:
        out.append((w0, b1))
    return out


def aggregate_spans(path: str, t_range: tuple[int, int], bin_ns: int = BIN_NS, target: int = TARGET_SLICES,
                    pad_ns: int = PAD_NS) -> ProcAgg | None:
    """A drain file's per-bin sums over t_range (epoch ns), clipped to its life; None when the
    file has no readable header or anchors. decode() problems are in .errors."""
    scan: dict = {}  # one chunk index for every window (a live file is read as one snapshot)
    h = decode(path, headers_only=True, scan_cache=scan)
    st = h["stats"]
    if not h["anchors"] or h["mono_to_epoch"] is None or st.get("life") is None:
        return None
    life_idx = st["life"]
    life = st["lives"][life_idx]
    r0 = max(t_range[0], life["real_first"] - 2 * S)
    r1 = min(t_range[1], life["real_last"] + 2 * S)
    if r1 <= r0:
        return None
    b0, b1 = r0 // bin_ns, -(-r1 // bin_ns)
    groups, slot_group = _groups(h["threads"])
    agg = ProcAgg(path, bin_ns, b0, b1, groups)
    agg.gc = _zeros(agg.nbins)
    acc = _Acc(agg)
    acc.slot_group = slot_group
    m2e = h["mono_to_epoch"]
    wins = _windows(h.get("chunk_records") or [], b0, b1, bin_ns, target)
    agg.window_s = max(wb1 - wb0 for wb0, wb1 in wins) * bin_ns // S
    carry: list[tuple] = []
    seen_err: set[str] = set()
    for wb0, wb1 in wins:
        w0, w1 = wb0 * bin_ns, wb1 * bin_ns
        t = time.perf_counter()
        d = decode(path, (w0, w1), pad_ns=pad_ns, life=life_idx, count_before=False, scan_cache=scan)
        t2 = time.perf_counter()
        agg.decode_s += t2 - t
        err = d["stats"].get("error")
        if err and err not in seen_err:
            seen_err.add(err)
            agg.errors.append(err)
        agg.lost += d["stats"].get("lost", 0)
        carry = _window(acc, d, w0, w1, m2e, pad_ns, carry)
        agg.agg_s += time.perf_counter() - t2
        agg.windows += 1
    return agg


def _pack(slot: int, start: int, end: int, order: int) -> int:
    """(slot, start, -end, order) as one int, for start and end in [0, 2**63) and order >= -1."""
    return (((slot << 64 | start) << 64 | (_M63 - end)) << 33) | (order + 1)


def _window(acc: _Acc, d: dict, w0: int, w1: int, m2e: int, pad_ns: int, carry: list[tuple]) -> list[tuple]:
    """One decode window's slices into the bins of [w0, w1); returns the spans open at w1."""
    agg = acc.agg
    sl = d["slices"]
    n = len(sl)
    agg.slices += n
    agg.max_window_slices = max(agg.max_window_slices, n)
    slot_group = acc.slot_group
    anchors = d["anchors"]
    reaches_end = True
    if anchors and d["mono_to_epoch"] is not None:
        monos = [a[0] for a in anchors]
        e = min(bisect.bisect_left(monos, w1 + pad_ns - d["mono_to_epoch"]), len(monos) - 1)
        reaches_end = e == len(monos) - 1
    # decode appends the spans still open at its region's end last (from clipped_end_from):
    # they are open past w1; every other clipped slice was open at the region's start
    j = d["stats"].get("clipped_end_from", n)
    # items: (sort key, start, end, order, slot, label, resumed, cpu (_NO_CPU: none), counts_start, mono_start, is_gc)
    items: list = []
    early: set[tuple] = set()  # (slot, label, mono start) of whole slices that began before w0
    start_clipped: dict[tuple, list[list]] = defaultdict(list)
    w0m, w1m = w0 - m2e, w1 - m2e
    lab = sl.labels.get
    put = items.append
    cols = (sl.slot, sl.ts, sl.dur, sl.flag, sl.fid, sl.cpu)
    for i, slot, t0, du, f, fid, c in zip(range(j), *cols):  # closed in the region
        if slot not in slot_group:
            continue
        if f == CLIPPED:  # kept wherever it lies: a carried span may claim it
            lb = lab(fid, fid)
            t1 = t0 + du
            start_clipped[(slot, lb)].append([0, t0 + m2e, INF if t1 == INF else t1 + m2e, i, slot, lb, False, c, False,
                                              t0, False])
            continue
        t1 = t0 + du
        if t0 >= w1m or t1 < w0m or (t1 == w0m and t1 > t0):
            continue
        lb = lab(fid, fid)
        if t0 < w0m:
            early.add((slot, lb, t0))
        a = t0 + m2e
        b = INF if t1 == INF else t1 + m2e
        put(((((slot << 64 | a) << 64 | (_M63 - b)) << 33) | (i + 1), a, b, i, slot, lb, f == RESUMED, c, True, t0, False))
    for i in range(j, n):  # open at the region's end
        slot = cols[0][i]
        t0 = cols[1][i]
        if slot not in slot_group or t0 >= w1m:
            continue
        fid = cols[4][i]
        lb = lab(fid, fid)
        if t0 < w0m:
            early.add((slot, lb, t0))
        put((0, t0 + m2e, INF, i, slot, lb, cols[3][i] == RESUMED, cols[5][i], True, t0, False))
    for gi, (slot, gname, t0, dur, _collected) in enumerate(d["gc"]):
        if slot not in slot_group or t0 >= w1m or t0 + dur < w0m or (t0 + dur == w0m and dur > 0):
            continue
        if t0 < w0m:
            early.add((slot, gname, t0))
        put((0, t0 + m2e, t0 + dur + m2e, n + gi, slot, gname, False, _NO_CPU, True, t0, True))
    # spans open at w0 that the previous window saw begin: innermost first
    for slot, lb, mstart, mend, resumed, is_gc in sorted(carry, key=lambda c: -c[2]):
        if (slot, lb, mstart) in early:
            continue  # decoded whole again
        cands = start_clipped.get((slot, lb))
        hit = None
        if cands:
            for x in cands:
                if x[8] is False and (mend is None or x[2] == mend + m2e):
                    hit = x
                    break
        if hit is not None:
            hit[1], hit[9], hit[8] = mstart + m2e, mstart, None  # true start; began before w0
            agg.carried += 1
            continue
        end = INF if mend is None else mend + m2e
        if mend is None and reaches_end:  # still open when the file ends: until its last chunk
            end = anchors[-1][1] if anchors else mstart + m2e
        put((0, mstart + m2e, end, -1, slot, lb, resumed, _NO_CPU, False, mstart, is_gc))
        agg.carried += 1
    for cands in start_clipped.values():
        for x in cands:
            x[8] = False
            put(x)
    # per thread: by start, the longer first, then decode order: trace processor's nesting
    if items and min(map(_K1, items)) >= 0 and max(map(_K2, items)) < _M63:
        for k, x in enumerate(items):
            if x[0] == 0:  # not packed when built
                items[k] = (_pack(x[4], x[1], x[2], x[3]), *x[1:])
        items.sort(key=_K0)
    else:
        items.sort(key=lambda x: (x[4], x[1], -x[2], x[3]))
    stack: list[tuple[int, Key]] = []
    cur_slot = grp = None
    new_carry: list[tuple] = []
    gc = agg.gc
    add, add_scaled = acc.add, acc.add_scaled
    index, base, bn = acc.index, acc.base, acc.bin
    nb = agg.nbins
    for _key, start, end, _order, slot, lb, resumed, cpu, counts, mstart, is_gc in items:
        if slot != cur_slot:
            cur_slot, stack, grp = slot, [], slot_group[slot]
        while stack and stack[-1][0] <= start:
            stack.pop()
        if stack:
            parent = stack[-1][1]
            kk = (grp, parent.label, lb, resumed)
            parent.has_children = True
        else:
            parent = None
            kk = (grp, "", lb, resumed)
        k = index.get(kk)
        if k is None:
            k = acc.key(*kk)
        stack.append((end, k))
        a, b = max(start, w0), min(end, w1)
        if b > a:
            ia = (a - base) // bn
            if (b - 1 - base) // bn == ia:  # within one bin (most spans): _Acc.add inline
                v = b - a
                k.total[ia] += v
                k.self_[ia] += v
                if parent is not None:
                    parent.self_[ia] -= v
                if cpu != _NO_CPU and end > start:
                    if k.cpu is None:
                        k.cpu = _zeros(nb)
                    k.cpu[ia] += cpu * v // (end - start)
                if is_gc:
                    gc[ia] += v
            else:
                add(k.total, a, b)
                add(k.self_, a, b)
                if parent is not None:
                    add(parent.self_, a, b, -1)
                if cpu != _NO_CPU and end > start:
                    if k.cpu is None:
                        k.cpu = _zeros(nb)
                    add_scaled(k.cpu, a, b, cpu, end - start)
                if is_gc:
                    add(gc, a, b)
        if counts and w0 <= start < w1:
            k.n[(start - base) // bn] += 1
        if start < w1 < end:
            new_carry.append((slot, lb, mstart, None if end == INF else end - m2e, resumed, is_gc))
    return new_carry


# -- writing -------------------------------------------------------------------------------
def _counter_set(w: TraceWriter, ts: int, pairs: list[tuple[int, int]]) -> None:
    """One counter event on pairs[0]'s track carrying the others as extra counter values."""
    p, e = w._event(ts, pairs[0][0], _TE.TYPE_COUNTER)
    e.counter_value = pairs[0][1]
    if len(pairs) > 1:
        e.extra_counter_track_uuids.extend(t for t, _v in pairs[1:])
        e.extra_counter_values.extend(v for _t, v in pairs[1:])
    w._write(p)


def write_aggregates(w: TraceWriter, agg: ProcAgg, proc_uuid: int, group_track) -> dict:
    """Counter tracks for one process's aggregates; group_track(group) -> its thread track
    uuid. Returns counts (tracks, values, packets)."""
    series: list[tuple[int, array]] = []
    per = "s" if agg.bin_ns == S else f"{agg.bin_ns // S}s"  # values are per bin
    ns_u, n_u = f"ns/{per}", f"/{per}"
    for k in agg.keys:
        if not any(k.total) and not any(k.n):
            continue
        tu = group_track(agg.groups[k.group])
        path = k.path()
        series.append((w.counter_track(tu, f"agg self · {path}", ns_u), k.self_))
        series.append((w.counter_track(tu, f"agg n · {path}", n_u), k.n))
        if k.has_children and k.total != k.self_:
            series.append((w.counter_track(tu, f"agg total · {path}", ns_u), k.total))
        if k.cpu is not None and any(k.cpu):
            series.append((w.counter_track(tu, f"agg cpu · {path}", ns_u), k.cpu))
    if agg.gc is not None and any(agg.gc):
        series.append((w.counter_track(proc_uuid, "agg gc", ns_u), agg.gc))
    prev = [0] * len(series)
    values = packets = 0
    bn = agg.bin_ns
    for i in range(agg.nbins + 1):
        zeros, nonzero = [], []
        for s, (tr, arr) in enumerate(series):
            v = arr[i] if i < agg.nbins else 0
            if v != prev[s]:
                (nonzero if v else zeros).append((tr, v))
                prev[s] = v
        values += len(zeros) + len(nonzero)
        # a 0 only as the event's own value: an extra 0 zeroes the extras after it
        while zeros or nonzero:
            head = zeros.pop() if zeros else nonzero.pop()
            _counter_set(w, (agg.b0 + i) * bn, [head, *nonzero[-MAX_EXTRA:]])
            del nonzero[-MAX_EXTRA:]
            packets += 1
    return {"tracks": len(series), "values": values, "packets": packets}

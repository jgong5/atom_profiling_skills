# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Austin 4.x MOJO -> timestamped samples .

Output: one record per sample,
    (ts_ns_epoch, pid, tid, thread_name, [frames root->leaf], flags)
where a frame is (function, file, line) and flags is a set drawn from
{"gc", "idle", "invalid", "repeat"}.

Timestamps. A MOJO sample carries no timestamp, only METRIC_TIME = the time
since that process's previous sweep, the same value for every thread of one
sweep (austin src/py_proc.c py_proc__sample: time_delta = gettime() -
timestamp; timestamp += time_delta). So per pid, sweep k starts at
t0_pid + sum(delta_1..delta_k) in austin's clock, CLOCK_BOOTTIME in
microseconds (src/stats.c gettime). t0_pid (set in py_proc__init) is not in
the stream. It is recovered from arrival times: run austin with -P (pipe
mode flushes every sample, src/events.c) through austin_tap.py, which
records (byte offset, CLOCK_BOOTTIME ns) after every read. Every sample
arrives after its sweep started, so t0_pid = min over that pid's samples of
(arrival - rel_ts); the error is the minimal sample+pipe latency.
Without arrival data, --t0-boot-ns gives a coarse anchor.

Requires wall or full mode (no -c/--cpu): -c drops idle samples, and a sweep
whose threads are all idle then emits nothing, so its delta is lost and the
running sum falls behind.

Sweeps: a new delta, or a name seen again that is not a learned shared copy,
starts the next sweep (_next_sweep); info: sweeps, shared_names, sweep_check.

Thread ids: austin 4.1 writes the Python thread name instead of the TID when
it resolved one (src/events.c mojo_event_handler__handle_stack_begin), so the
TID comes from --threads (JSON {pid: {name: tid}}, e.g. from the in-process
registry) or from the hex fallback name austin writes for unnamed threads.

A cut stream (the tap SIGKILLed mid-write, a full disk) ends at its last
complete sample: the sample begun at the cut, and a last one without all its
metrics (time, then idle, then memory in full mode), are dropped, and parse()
reports it (``info``). Samples with no
arrival-based anchor keep ts None (no coarse guess: a shifted sample would
land in the wrong span).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
from array import array
from bisect import bisect_left

# MOJO event ids (austin src/mojo.h; austin-python austin/format/mojo.py)
METADATA, STACK, FRAME, FRAME_INVALID, FRAME_REF, FRAME_KERNEL = 1, 2, 3, 4, 5, 6
GC, IDLE, METRIC_TIME, METRIC_MEMORY, STRING, STRING_REF = 7, 8, 9, 10, 11, 12
STACK_REPEAT, TASK_STACK, TASK_WAITER, TASK_RUNNING = 13, 14, 15, 16


class Mojo:
    def __init__(self, data: bytes):
        self.b = data
        self.i = 0

    def u8(self) -> int:
        v = self.b[self.i]
        self.i += 1
        return v

    def int(self) -> int:
        b = self.u8()
        n = b & 0x3F
        sign = b & 0x40
        s = 6
        while b & 0x80:
            b = self.u8()
            n |= (b & 0x7F) << s
            s += 7
        return -n if sign else n

    def str(self) -> str:
        j = self.b.index(0, self.i)
        v = self.b[self.i : j].decode(errors="replace")
        self.i = j + 1
        return v


def decode(data: bytes):
    """Yield ("meta", key, value) and ("sample", dict) in stream order. A stream
    cut inside an event, or ending in a sample with no time metric, ends with
    ("cut", offset, reason): offset = where the kept part ends."""
    m = Mojo(data)
    if len(data) < 3 and b"MOJ".startswith(data):
        yield ("cut", 0, "stream ends in its header")
        return
    if data[:3] != b"MOJ":
        raise ValueError("not a MOJO stream")
    m.i = 3
    try:
        version = m.int()
    except IndexError:
        yield ("cut", 0, "stream ends in its header")
        return
    strings: dict = {}  # (pid, key) -> str
    frames: dict = {}  # (pid, key) -> str
    prev: dict = {}  # (pid, thread) -> list of frames of the last sample
    cur = None
    task_left = 0  # frame refs that belong to a 3.14+ task report
    full_mode = False  # a full-mode sample ends with its memory metric (after time and idle)

    def finish(end: int):
        """Close the open sample; end = the offset where the next event starts."""
        nonlocal cur
        if cur is not None:
            prev[(cur["pid"], cur["thread"])] = cur["frames"]
            cur["end_offset"] = end
            out = cur
            cur = None
            return out
        return None

    start = m.i
    while m.i < len(data):
        start = m.i
        try:
            ev = m.u8()
            if ev == METADATA:
                k, v = m.str(), m.str()
                s = finish(start)
                if s:
                    yield ("sample", s)
                full_mode = full_mode or (k == "mode" and v == "full")
                yield ("meta", k, v)
            elif ev == STACK:
                s = finish(start)
                if s:
                    yield ("sample", s)
                pid = m.int()
                iid = m.int() if version >= 3 else 0
                thread = m.str()
                cur = {"pid": pid, "iid": iid, "thread": thread, "frames": [], "flags": set(),
                       "time_us": None, "mem": None, "start_offset": start}
            elif ev == STRING:
                key, val = m.int(), m.str()
                strings[(cur["pid"] if cur else 0, key)] = val
            elif ev == STRING_REF:
                m.int()
            elif ev == FRAME:
                key, fn, sc, line = m.int(), m.int(), m.int(), m.int()
                if version >= 2:
                    m.int(), m.int(), m.int()  # line_end, column, column_end
                pid = cur["pid"] if cur else 0

                def lookup(ix, pid=pid):
                    return {0: "", 1: "<unknown>"}.get(ix) or strings.get((pid, ix), "<?>")

                frames[(pid, key)] = (lookup(sc), lookup(fn), line)
            elif ev == FRAME_REF:
                key = m.int()
                if task_left:
                    task_left -= 1
                else:
                    cur["frames"].append(frames.get((cur["pid"], key), ("<?>", "", 0)))
            elif ev == FRAME_INVALID:
                cur["flags"].add("invalid")
                cur["frames"].append(("<INVALID>", "", 0))
            elif ev == FRAME_KERNEL:
                cur["frames"].append((m.str(), "<kernel>", 0))
            elif ev == STACK_REPEAT:
                base = list(prev.get((cur["pid"], cur["thread"]), []))
                cur["frames"] = base + cur["frames"]
                cur["flags"].add("repeat")
            elif ev == GC:
                cur["flags"].add("gc")
            elif ev == IDLE:
                cur["flags"].add("idle")
            elif ev == METRIC_TIME:
                cur["time_us"] = m.int()
            elif ev == METRIC_MEMORY:
                cur["mem"] = m.int()
            elif ev == TASK_STACK:
                m.int(), m.int()
                task_left = m.int()
            elif ev == TASK_WAITER:
                m.int(), m.int()
            elif ev == TASK_RUNNING:
                m.int()
            else:
                raise ValueError(f"unknown MOJO event {ev}")
        except (IndexError, ValueError, TypeError) as e:
            # cut mid-event: drop the sample it belongs to, keep everything before
            if cur is not None:
                start = cur["start_offset"]
            yield ("cut", start, f"unreadable after byte {start} of {len(data)} ({type(e).__name__}: {e})")
            return
    if cur is not None and (cur["time_us"] is None or (full_mode and cur["mem"] is None)):
        # cut before the sample's last metric: its idle flag may be missing too
        yield ("cut", cur["start_offset"], f"last sample ends before its metrics (stream ends at byte {len(data)})")
        return
    s = finish(len(data))
    if s:
        yield ("sample", s)


SWEEP_TOLERANCE = 0.05  # summed deltas vs austin's duration: past it, info["sweep_check"] says so


def _sweep_state() -> list:
    """A pid's sweeps: [T us, {name: copies this sweep}, delta, anchor min candidate, {range: min rel dropped after it},
    {(name, copy)} shared, {name: copies} of a cut delta run (None: not cut), last name, sweeps, unconfirmed shared]."""
    return [0, {}, None, None, None, set(), None, None, 0, None]


def _next_sweep(p: list, d: int) -> None:
    """Start p's next sweep (delta d). Two delta runs cut on the same repeated names, each with its last thread (the
    list tail) once, were single sweeps: those copies are shared names from then on (one run alone can be 2 sweeps)."""
    if p[6] is not None or d == p[2]:  # this delta run is cut: count its names
        run = p[6] = {} if p[6] is None else p[6]
        for n, k in p[1].items():
            run[n] = run.get(n, 0) + k
    if d != p[2]:
        if p[6] is not None and p[6].get(p[7]) == 1:
            cand = frozenset((n, j) for n, k in p[6].items() for j in range(1, k))
            if cand == p[9]:
                p[5] |= cand
            p[9] = cand
        p[6] = None
        p[2] = d
    p[0] += d
    p[1] = {}
    p[8] += 1


def add_relative_times(samples) -> dict:
    """Per pid, rebuild the sweep start time (us since that pid's t0); returns {pid: _sweep_state()}."""
    st: dict = {}
    for s in samples:
        p = st.get(s["pid"])
        if p is None:
            p = st[s["pid"]] = _sweep_state()
        d, th = s["time_us"] or 0, s["thread"]
        j = p[1].get(th, 0)
        if d != p[2] or (j and (th, j) not in p[5]):
            _next_sweep(p, d)
            j = 0
        p[1][th] = j + 1
        p[7] = th
        s["rel_us"] = p[0]
    return st


def sweep_check(meta, st: dict, info: dict) -> None:
    """info: sweeps ({pid: (sweeps, summed deltas s)}), shared_names ({pid: {name: threads}}) and
    sweep_check (None, or why a sum is past SWEEP_TOLERANCE of austin's duration, or none was written)."""
    info["sweeps"] = {pid: (q[8], q[0] / 1e6) for pid, q in st.items()}
    shared: dict = {}
    for pid, q in st.items():
        for n, j in q[5]:
            shared.setdefault(pid, {})[n] = max(shared.get(pid, {}).get(n, 0), j + 1)
    info["shared_names"] = shared
    info["sweep_check"] = None
    if not st:
        return
    durs = [v for k, v in meta if k == "duration"]
    main = max(st, key=lambda pid: st[pid][0])  # the attached pid; -C children start later
    if not durs:
        info["sweep_check"] = (f"sweeps not checked: austin wrote no duration (it did not exit cleanly); "
                               f"pid {main} sums {st[main][0] / 1e6:.1f} s")
        return
    dur = int(durs[-1]) / 1e6
    off = [(pid, q[0] / 1e6 / dur - 1) for pid, q in st.items() if dur > 0]
    bad = [(pid, o) for pid, o in off if o > SWEEP_TOLERANCE or (pid == main and o < -SWEEP_TOLERANCE)]
    if bad:
        info["sweep_check"] = "; ".join(
            f"austin sweeps of pid {pid} sum to {st[pid][0] / 1e6:.1f} s against austin's duration {dur:.1f} s "
            f"({o:+.1%}): its sample times and weights are off" for pid, o in bad)


def load_arrivals(path):
    """austin_tap.py index: header JSON line, then '<QQ' (end_offset, boot_ns); a
    torn last entry is ignored."""
    with open(path, "rb") as f:
        header = json.loads(f.readline())
        raw = f.read()
    pairs = [struct.unpack_from("<QQ", raw, i) for i in range(0, len(raw) - len(raw) % 16, 16)]
    return header, [p[0] for p in pairs], [p[1] for p in pairs]


def anchor(samples, arrivals=None, t0_boot_ns=None):
    """Return {pid: t0_boot_ns} and set s["ts_boot_ns"]."""
    t0 = {}
    if arrivals:
        offs, boots = arrivals
        for s in samples:
            j = bisect_left(offs, s["end_offset"])
            if j == len(offs):
                continue
            cand = boots[j] - s["rel_us"] * 1000
            if s["pid"] not in t0 or cand < t0[s["pid"]]:
                t0[s["pid"]] = cand
    for s in samples:
        base = t0.get(s["pid"], t0_boot_ns)
        s["ts_boot_ns"] = None if base is None else base + s["rel_us"] * 1000
    return t0


def resolve_tid(thread, pid, threads_map):
    m = threads_map.get(str(pid), {})
    if thread in m:
        return m[thread]
    try:
        return int(thread, 16)  # austin's fallback when no name was resolved
    except ValueError:
        return None


def parse(mojo_path, arrivals_path=None, t0_boot_ns=None, threads_map=None,
          epoch_minus_boot_ns=None, info=None):
    """Return (metadata, [(ts_ns_epoch, pid, tid, thread_name, frames, flags, weight_ns)], t0s).

    weight_ns is the sweep's time delta: the wall time this sample stands for.
    ``info`` (a dict, when given) gets: bytes, kept_bytes, cut (None or why the
    stream ends early), arrivals (entries read, or why none), no_time (samples
    left without a timestamp), and sweep_check()'s sweeps / shared_names / sweep_check."""
    with open(mojo_path, "rb") as f:
        data = f.read()
    info = {} if info is None else info
    info.update(bytes=len(data), kept_bytes=len(data), cut=None)
    meta, samples = [], []
    for item in decode(data):
        if item[0] == "meta":
            meta.append((item[1], item[2]))
        elif item[0] == "sample":
            samples.append(item[1])
        else:
            info["kept_bytes"], info["cut"] = item[1], item[2]
    sweep_check(meta, add_relative_times(samples), info)
    arrivals = None
    if arrivals_path:
        try:
            header, offs, boots = load_arrivals(arrivals_path)
        except (OSError, ValueError) as e:  # a torn or missing header line
            info["arrivals"] = f"index unreadable ({type(e).__name__}: {e})"
        else:
            arrivals = (offs, boots)
            info["arrivals"] = len(offs)
            if epoch_minus_boot_ns is None:
                epoch_minus_boot_ns = header.get("epoch_minus_boot_ns")
    else:
        info["arrivals"] = "no index"
    t0s = anchor(samples, arrivals, t0_boot_ns)
    threads_map = threads_map or {}
    out = []
    for s in samples:
        tb = s["ts_boot_ns"]
        ts = None if tb is None or epoch_minus_boot_ns is None else tb + epoch_minus_boot_ns
        out.append((ts, s["pid"], resolve_tid(s["thread"], s["pid"], threads_map),
                    s["thread"], s["frames"], frozenset(s["flags"]), (s["time_us"] or 0) * 1000))
    info["no_time"] = sum(1 for r in out if r[0] is None)
    return meta, out, t0s


# -- streaming: parse() restricted to a time range, in one pass of bounded memory ---------
_VI = rb"[\x80-\xff]*[\x00-\x7f]"  # one varint: every byte but the last has 0x80 set
_STR = rb"[^\x00]*\x00"
_CHUNK = 8 << 20  # bytes read at a time
_LOOKAHEAD = 4 << 20  # a sample starts with at least this much of the file in the buffer
_KEEP_MARGIN_NS = 5_000_000_000  # see scan_range
_UNKNOWN_FRAME = ("<?>", "", 0)
_FLAGSETS = [frozenset(n for n, b in (("repeat", 1), ("gc", 2), ("idle", 4)) if k & b) for k in range(8)]


def _vint(b: bytes, i: int = 0) -> tuple[int, int]:
    """The varint at b[i:] (Mojo.int) -> (value, index after it)."""
    x = b[i]
    i += 1
    n, neg, s = x & 0x3F, x & 0x40, 6
    while x & 0x80:
        x = b[i]
        i += 1
        n |= (x & 0x7F) << s
        s += 7
    return (-n if neg else n), i


def _sample_res(version: int):
    """(fast, generic) sample regexes: a STACK event and the events up to the next STACK /
    METADATA. fast: the shapes austin 4.x writes ([repeat] refs* [gc] time [idle] [memory]),
    with that boundary next; generic: any known events (parsed in Python)."""
    v = _VI
    head = rb"\x02(" + v + rb")" + (rb"(" + v + rb")" if version >= 3 else rb"()") + rb"([^\x00]*)\x00"
    fast = head + rb"(\x0d)?((?:\x05" + v + rb")*)(\x07)?\x09(" + v + rb")(\x08)?(?:\x0a(" + v + rb"))?(?=[\x01\x02]|\Z)"
    ev = [rb"\x03" + v * (7 if version >= 2 else 4), rb"\x04", rb"\x05" + v, rb"\x06" + _STR, rb"\x07", rb"\x08",
          rb"\x09" + v, rb"\x0a" + v, rb"\x0b" + v + _STR, rb"\x0c" + v, rb"\x0d", rb"\x0e" + v * 3,
          rb"\x0f" + v * 2, rb"\x10" + v]
    return re.compile(fast), re.compile(head + rb"((?:" + rb"|".join(ev) + rb")*)")


class _Arrivals:
    """austin_tap.py's index read forward in blocks: load_arrivals' entries in O(1) memory."""

    def __init__(self, path: str):
        self.f = open(path, "rb")  # noqa: SIM115 - closed by close()
        try:
            self.header = json.loads(self.f.readline())
            self.left = self.n = (os.fstat(self.f.fileno()).st_size - self.f.tell()) // 16
        except (OSError, ValueError):
            self.f.close()
            raise

    def block(self) -> tuple[array, array]:
        """The next entries' (offsets, boot ns); empty at the end."""
        m = min(self.left, 1 << 16)
        raw = self.f.read(16 * m) if m else b""
        m = len(raw) // 16
        self.left = self.left - m if m else 0
        a = array("Q")
        a.frombytes(raw[:16 * m])
        if sys.byteorder != "little":
            a.byteswap()
        return a[0::2], a[1::2]

    def close(self) -> None:
        self.f.close()


def scan_range(mojo_path, arrivals_path=None, t_ranges=None, t0_boot_ns=None, threads_map=None,
               epoch_minus_boot_ns=None, info=None, margin_ns=_KEEP_MARGIN_NS):
    """parse(), keeping per range (t_ranges: [(from, to)] epoch ns) only the samples with
    from <= ts <= to (None: one list of all), from one streaming pass: memory holds a
    buffer, the decoder's tables and the kept samples, never the file. A sample's anchor
    is a min over every sample of its pid (anchor()), known only at the end, so while
    reading a sample is dropped when the current min already puts it before a range
    (exact: the min only falls) or more than margin_ns after one; the end checks that no
    later sample moved an anchor that far (else it reads again without dropping after a
    range). Returns (metadata, [samples of each range], t0s), the samples as parse();
    info as parse()'s plus samples (all decoded) and timed ({pid: samples with a ts})."""
    info = {} if info is None else info
    while True:
        meta, outs, t0s, inf, exact = _scan(mojo_path, arrivals_path, t_ranges, t0_boot_ns, threads_map,
                                            epoch_minus_boot_ns, margin_ns)
        if exact or margin_ns is None:
            info.update(inf)
            return meta, outs, t0s
        margin_ns = None


def _scan(path, arrivals_path, t_ranges, t0_boot_ns, threads_map, e2b, margin_ns):
    inf: dict = {"cut": None}
    idx = None
    if arrivals_path:
        try:
            idx = _Arrivals(arrivals_path)
        except (OSError, ValueError) as e:
            inf["arrivals"] = f"index unreadable ({type(e).__name__}: {e})"
        else:
            inf["arrivals"] = idx.n
            if e2b is None:
                e2b = idx.header.get("epoch_minus_boot_ns")
    else:
        inf["arrivals"] = "no index"
    try:
        return _scan_file(path, idx, t_ranges, t0_boot_ns, threads_map or {}, e2b, margin_ns, inf)
    finally:
        if idx is not None:
            idx.close()


def _scan_file(path, idx, t_ranges, t0_boot_ns, threads_map, e2b, margin_ns, inf):
    meta: list = []
    strings: dict = {}
    frames_tab: dict = {}
    prev: dict = {}
    refcache: dict = {}
    names: dict = {}
    vcache: dict = {}
    st: dict = {}  # pid -> _sweep_state()
    kept: list = []  # (pid, thread, frames, flags, time_us, rel_us)
    n_timed: dict = {}  # pid -> samples with a ts, kept or not
    n_samples = no_time = 0
    keep_all = t_ranges is None
    timed = e2b is not None
    los, his = [0], [0]  # the ranges' union, boot ns: keep / drop decisions
    if not keep_all and timed:
        los, his = [], []
        for a, b in sorted((a - e2b, b - e2b) for a, b in t_ranges):
            if los and a <= his[-1]:
                his[-1] = max(his[-1], b)
            else:
                los.append(a)
                his.append(b)
    nr = len(los)
    if margin_ns is None:
        margin_ns = 1 << 62
    offs: array = array("Q")
    boots: array = array("Q")
    ai = na = 0
    lpid, p = None, None
    full_mode = False
    task_left = 0
    cl = None  # a closed sample to take: (pid, thread, frames, flags, time_us, end offset)
    pend = None  # a sample read whose end is not known yet: (pid, thread, frames, flags, time_us, start, mem)
    done = False

    f = open(path, "rb")  # noqa: SIM115 - closed below
    try:
        size = os.fstat(f.fileno()).st_size
        buf = f.read(min(size, _CHUNK))
        base, pos, got = 0, 0, len(buf)
        inf.update(bytes=size, kept_bytes=size, samples=0, no_time=0, outside={})
        if len(buf) < 3 and b"MOJ".startswith(buf):
            inf.update(kept_bytes=0, cut="stream ends in its header")
            return meta, [], {}, inf, True
        if buf[:3] != b"MOJ":
            raise ValueError("not a MOJO stream")
        try:
            version, pos = _vint(buf, 3)
        except IndexError:
            inf.update(kept_bytes=0, cut="stream ends in its header")
            return meta, [], {}, inf, True
        fast_re, gen_re = _sample_res(version)
        fast_match, gen_match = fast_re.match, gen_re.match

        def cut(at: int, why: str) -> None:
            inf["kept_bytes"] = at
            inf["cut"] = f"unreadable after byte {at} of {size} ({why})"

        while True:
            if cl is not None:  # take a closed sample: add_relative_times, anchor(), keep or count
                pid, thread, fr, flags, t, end = cl
                cl = None
                n_samples += 1
                if pid != lpid:
                    p = st.get(pid)
                    if p is None:
                        p = st[pid] = _sweep_state()
                    lpid = pid
                d = t or 0
                j = p[1].get(thread, 0)
                if d != p[2] or (j and (thread, j) not in p[5]):
                    _next_sweep(p, d)
                    j = 0
                p[1][thread] = j + 1
                p[7] = thread
                rel = p[0]
                if idx is not None:
                    while True:
                        while ai < na and offs[ai] < end:
                            ai += 1
                        if ai < na or not idx.left:
                            break
                        offs, boots = idx.block()
                        ai, na = 0, len(offs)
                    if ai < na:
                        c = boots[ai] - rel * 1000
                        if p[3] is None or c < p[3]:
                            p[3] = c
                if keep_all:
                    kept.append((pid, thread, fr, flags, t, rel))
                elif not timed:
                    no_time += 1
                elif p[3] is not None or (idx is None and t0_boot_ns is not None):
                    ub = (p[3] if p[3] is not None else t0_boot_ns) + rel * 1000  # the final anchor is <= it
                    k = nr - 1
                    while k >= 0 and los[k] > ub:
                        k -= 1
                    if k < 0:  # before every range
                        n_timed[pid] = n_timed.get(pid, 0) + 1
                    elif ub - margin_ns > his[k]:  # after range k, before the next
                        n_timed[pid] = n_timed.get(pid, 0) + 1
                        if p[4] is None:
                            p[4] = {}
                        if rel < p[4].get(k, 1 << 62):
                            p[4][k] = rel
                    else:
                        kept.append((pid, thread, fr, flags, t, rel))
                elif idx is None:  # no arrivals and no t0_boot_ns: no timestamp
                    no_time += 1
                else:  # no candidate yet: decided at the end
                    kept.append((pid, thread, fr, flags, t, rel))
            if done:
                break
            if got < size and len(buf) - pos < _LOOKAHEAD:
                more = f.read(min(_CHUNK, size - got))
                got += len(more)
                if not more:
                    size = got
                buf = buf[pos:] + more
                base += pos
                pos = 0
            if pos >= len(buf):  # the end: the last sample needs its metrics
                done = True
                if pend is not None:
                    if pend[4] is None or (full_mode and pend[6] is None):
                        inf["kept_bytes"] = pend[5]
                        inf["cut"] = f"last sample ends before its metrics (stream ends at byte {size})"
                    else:
                        cl = (*pend[:5], base + pos)
                continue
            ev = buf[pos]
            if ev == STACK:
                if pend is not None:
                    cl = (*pend[:5], base + pos)
                    pend = None
                    continue
                m = fast_match(buf, pos) if task_left == 0 else None
                if m is not None and (m.end() < len(buf) or got >= size):
                    pid_b, _iid, th_b, rep, refs, gcf, tb, idle, mb = m.groups()
                    pid = vcache.get(pid_b)
                    if pid is None:
                        pid = vcache[pid_b] = _vint(pid_b)[0]
                    thread = names.get(th_b)
                    if thread is None:
                        thread = names[th_b] = th_b.decode(errors="replace")
                    key = (pid, thread)
                    fr = prev.get(key, ()) if rep else ()
                    if refs:
                        rf = refcache.get((pid, refs))
                        if rf is None:
                            rf = refcache[(pid, refs)] = _resolve_refs(refs, pid, frames_tab)
                        fr = fr + rf
                    prev[key] = fr
                    t = vcache.get(tb)
                    if t is None:
                        t = vcache[tb] = _vint(tb)[0]
                    flags = _FLAGSETS[(1 if rep else 0) | (2 if gcf else 0) | (4 if idle else 0)]
                    e = m.end()
                    if e < len(buf) and buf[e] == STACK:
                        cl = (pid, thread, fr, flags, t, base + e)
                    else:
                        pend = (pid, thread, fr, flags, t, base + pos, mb)
                    pos = e
                    continue
                m = gen_match(buf, pos)
                if m is None:  # the STACK header itself is cut
                    cut(base + pos, "a STACK event cut in its header")
                    break
                e = m.end()
                if e < len(buf) and buf[e] not in (METADATA, STACK):
                    cut(base + pos, f"event {buf[e]} at byte {base + e} unreadable or unknown")
                    break
                pid = _vint(m.group(1))[0]
                thread = m.group(3).decode(errors="replace")
                cur = {"frames": [], "flags": set(), "time_us": None, "mem": None}
                task_left = _body(m.group(4), pid, thread, cur, strings, frames_tab, prev, version, task_left)
                refcache.clear()  # a definition may have changed a key's frame
                fr = tuple(cur["frames"])
                prev[(pid, thread)] = fr
                pend = (pid, thread, fr, frozenset(cur["flags"]), cur["time_us"], base + pos, cur["mem"])
                pos = e
                continue
            if ev == METADATA:  # (decode() reads both strings before it closes the open sample)
                j = buf.find(b"\x00", pos + 1)
                k = buf.find(b"\x00", j + 1) if j >= 0 else -1
                if k < 0:
                    cut(pend[5] if pend is not None else base + pos, "a METADATA event cut")
                    break
                if pend is not None:
                    cl = (*pend[:5], base + pos)
                    pend = None
                key, val = buf[pos + 1:j].decode(errors="replace"), buf[j + 1:k].decode(errors="replace")
                full_mode = full_mode or (key == "mode" and val == "full")
                meta.append((key, val))
                pos = k + 1
                continue
            try:  # an event with no open sample (before the first STACK, or after METADATA)
                pos, task_left = _top_event(buf, pos, strings, frames_tab, version, task_left)
            except (IndexError, ValueError, TypeError) as e:
                cut(base + pos, f"{type(e).__name__}: {e}")
                break
            refcache.clear()
    finally:
        f.close()
    # the anchors, then the kept samples' timestamps
    t0s = {pid: q[3] for pid, q in st.items() if q[3] is not None}
    exact = all(q[4] is None or all(t0s.get(pid, t0_boot_ns) + r * 1000 > his[k] for k, r in q[4].items())
                for pid, q in st.items())
    ranges = [None] if keep_all else list(t_ranges)
    outs: list[list] = [[] for _ in ranges]
    for pid, thread, fr, flags, t, rel in kept:
        b0 = t0s.get(pid, t0_boot_ns)
        ts = None if b0 is None or not timed else b0 + rel * 1000 + e2b
        if ts is None:
            no_time += 1
            if not keep_all:
                continue
        else:
            n_timed[pid] = n_timed.get(pid, 0) + 1
        rec = None
        for i, rg in enumerate(ranges):
            if rg is None or rg[0] <= ts <= rg[1]:
                if rec is None:
                    rec = (ts, pid, resolve_tid(thread, pid, threads_map), thread, list(fr), flags, (t or 0) * 1000)
                outs[i].append(rec)
    inf.update(samples=n_samples, no_time=no_time, timed=n_timed)
    sweep_check(meta, st, inf)
    return meta, outs, t0s, inf, exact


def _resolve_refs(refs: bytes, pid: int, frames_tab: dict) -> tuple:
    out = []
    i, n = 0, len(refs)
    while i < n:
        key, i = _vint(refs, i + 1)
        out.append(frames_tab.get((pid, key), _UNKNOWN_FRAME))
    return tuple(out)


def _cstr(b: bytes, i: int) -> tuple[str, int]:
    j = b.index(0, i)
    return b[i:j].decode(errors="replace"), j + 1


def _body(b, pid, thread, cur, strings, frames_tab, prev, version, task_left) -> int:
    """decode()'s handling of a sample's events (the generic regex matched them whole)."""
    i, n = 0, len(b)

    def lookup(ix):
        return {0: "", 1: "<unknown>"}.get(ix) or strings.get((pid, ix), "<?>")

    while i < n:
        ev = b[i]
        i += 1
        if ev == STRING:
            key, i = _vint(b, i)
            val, i = _cstr(b, i)
            strings[(pid, key)] = val
        elif ev == STRING_REF:
            _, i = _vint(b, i)
        elif ev == FRAME:
            key, i = _vint(b, i)
            fn, i = _vint(b, i)
            sc, i = _vint(b, i)
            line, i = _vint(b, i)
            if version >= 2:
                for _ in range(3):
                    _, i = _vint(b, i)
            frames_tab[(pid, key)] = (lookup(sc), lookup(fn), line)
        elif ev == FRAME_REF:
            key, i = _vint(b, i)
            if task_left:
                task_left -= 1
            else:
                cur["frames"].append(frames_tab.get((pid, key), _UNKNOWN_FRAME))
        elif ev == FRAME_INVALID:
            cur["flags"].add("invalid")
            cur["frames"].append(("<INVALID>", "", 0))
        elif ev == FRAME_KERNEL:
            name, i = _cstr(b, i)
            cur["frames"].append((name, "<kernel>", 0))
        elif ev == STACK_REPEAT:
            cur["frames"] = list(prev.get((pid, thread), ())) + cur["frames"]
            cur["flags"].add("repeat")
        elif ev == GC:
            cur["flags"].add("gc")
        elif ev == IDLE:
            cur["flags"].add("idle")
        elif ev == METRIC_TIME:
            cur["time_us"], i = _vint(b, i)
        elif ev == METRIC_MEMORY:
            cur["mem"], i = _vint(b, i)
        elif ev == TASK_STACK:
            _, i = _vint(b, i)
            _, i = _vint(b, i)
            task_left, i = _vint(b, i)
        elif ev == TASK_WAITER:
            _, i = _vint(b, i)
            _, i = _vint(b, i)
        elif ev == TASK_RUNNING:
            _, i = _vint(b, i)
    return task_left


def _top_event(b, i, strings, frames_tab, version, task_left) -> tuple[int, int]:
    """decode()'s handling of one event with no open sample (pid 0); raises where it does."""
    ev = b[i]
    i += 1
    if ev == STRING:
        key, i = _vint(b, i)
        val, i = _cstr(b, i)
        strings[(0, key)] = val
    elif ev == STRING_REF or ev == TASK_RUNNING:
        _, i = _vint(b, i)
    elif ev == FRAME:
        key, i = _vint(b, i)
        fn, i = _vint(b, i)
        sc, i = _vint(b, i)
        line, i = _vint(b, i)
        if version >= 2:
            for _ in range(3):
                _, i = _vint(b, i)
        look = {0: "", 1: "<unknown>"}
        frames_tab[(0, key)] = (look.get(sc) or strings.get((0, sc), "<?>"),
                                look.get(fn) or strings.get((0, fn), "<?>"), line)
    elif ev == FRAME_REF and task_left:
        _, i = _vint(b, i)
        task_left -= 1
    elif ev == TASK_STACK:
        _, i = _vint(b, i)
        _, i = _vint(b, i)
        task_left, i = _vint(b, i)
    elif ev == TASK_WAITER:
        _, i = _vint(b, i)
        _, i = _vint(b, i)
    elif ev in (FRAME_REF, FRAME_INVALID, FRAME_KERNEL, STACK_REPEAT, GC, IDLE, METRIC_TIME, METRIC_MEMORY):
        raise TypeError(f"event {ev} outside a sample")
    else:
        raise ValueError(f"unknown MOJO event {ev}")
    return i, task_left


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mojo")
    ap.add_argument("--arrivals", help="index written by austin_tap.py")
    ap.add_argument("--t0-boot-ns", type=int)
    ap.add_argument("--epoch-minus-boot-ns", type=int)
    ap.add_argument("--threads", help="JSON {pid: {thread_name: tid}}")
    ap.add_argument("--jsonl", help="write samples as JSON lines here")
    ap.add_argument("--show", type=int, default=5)
    a = ap.parse_args()
    tm = None
    if a.threads:
        with open(a.threads) as f:
            tm = json.load(f)
    info: dict = {}
    meta, out, t0s = parse(a.mojo, a.arrivals, a.t0_boot_ns, tm, a.epoch_minus_boot_ns, info=info)
    print("metadata:", meta)
    print("stream:", info)
    print("t0_boot_ns per pid:", t0s)
    print(f"{len(out)} samples")
    for r in out[: a.show]:
        print(r[0], r[1], r[2], r[3], " ; ".join(f"{f[0]} ({f[1]}:{f[2]})" for f in r[4][-3:]), sorted(r[5]))
    if a.jsonl:
        with open(a.jsonl, "w") as f:
            for r in out:
                f.write(json.dumps([r[0], r[1], r[2], r[3], r[4], sorted(r[5])]) + "\n")


if __name__ == "__main__":
    sys.exit(main())

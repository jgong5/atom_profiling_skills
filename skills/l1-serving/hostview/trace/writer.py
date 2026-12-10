# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Streaming writer for Perfetto protobuf traces (TrackEvent).

Packets are framed as repeated ``Trace.packet`` fields and written as they
are produced, so a run-level trace never sits in memory. One trusted packet
sequence carries every track event; event and annotation names are interned
on first use. Timestamps are nanoseconds in the trace clock; ``clock_identity``
declares that clock equal to REALTIME, so ``TO_REALTIME(ts)`` and the UI's wall
clock show epoch time.

Processes from several nodes live in one file as distinct processes:
``node_pid(node_idx, pid)`` keeps their pids apart, which is what lets flows
cross nodes (Perfetto drops flows that cross files).
"""

from __future__ import annotations

import gzip
import os
import struct
from collections.abc import Iterable, Mapping
from typing import IO, Self

from perfetto.protos.perfetto.trace import perfetto_trace_pb2 as pb

_SEQ = 1
_BOOTTIME = 6
_REALTIME = 1
_CLEARED = pb.TracePacket.SEQ_INCREMENTAL_STATE_CLEARED
_NEEDS = pb.TracePacket.SEQ_NEEDS_INCREMENTAL_STATE
_TE = pb.TrackEvent
# TrackEvent{type: SLICE_END, track_uuid}, TracePacket.trusted_packet_sequence_id + track_event tag,
# TracePacket.sequence_flags: hand-encoded end packets (field numbers 9, 11; 10, 11; 13)
_END_TE = b"\x48" + bytes((_TE.TYPE_SLICE_END,)) + b"\x58"
_END_SEQ = b"\x50" + bytes((_SEQ,)) + b"\x5a"
_END_FLAGS = b"\x68" + bytes((_NEEDS,))

NODE_SHIFT = 22  # pid_max on the pool nodes is 2**22


def node_pid(node_idx: int, pid: int) -> int:
    return (node_idx << NODE_SHIFT) | pid


def _varint(n: int) -> bytes:
    if n < 0x80:
        return bytes((n,))
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


_V14 = [_varint(n) for n in range(1 << 14)]  # every varint below 2**14
_LO14 = [bytes(((n & 0x7F) | 0x80, (n >> 7) | 0x80)) for n in range(1 << 14)]  # 14 low bits, more follow
_HI: dict[int, bytes] = {}  # varint(n >> 28) of timestamps (one value per 0.27 s)
_U64 = 1 << 64
_DOUBLE = struct.Struct("<d").pack


def _uvarint(n: int) -> bytes:
    """_varint(n), n >= 0: tables for small values, and n >= 2**28 as its 28 low bits + varint(n >> 28)."""
    if n < 0x4000:
        return _V14[n]
    if n < 0x10000000:
        return _varint(n)
    hi = n >> 28
    h = _HI.get(hi)
    if h is None:
        if len(_HI) > 1 << 20:
            _HI.clear()
        h = _HI[hi] = _varint(hi)
    return _LO14[n & 0x3FFF] + _LO14[(n >> 14) & 0x3FFF] + h


def _ann_value(v) -> bytes | None:
    """A DebugAnnotation's value field as upb writes it; None for what the protobuf path must take."""
    t = type(v)
    if t is int:
        if 0 <= v < 1 << 63:
            return b"\x20" + _uvarint(v)
        if -(1 << 63) <= v < 0:
            return b"\x20" + _uvarint(v + _U64)
        return None
    if t is float:
        return b"\x29" + _DOUBLE(v)
    if t is str:
        try:
            enc = v.encode()
        except UnicodeEncodeError:
            return None
        return b"\x32" + _uvarint(len(enc)) + enc
    if t is bool:
        return b"\x10\x01" if v else b"\x10\x00"
    return None


ArgValue = int | float | str | bool


def discard(path: str) -> None:
    """What a failed writer of <path> leaves: remove its <path>.tmp."""
    if path != os.devnull and os.path.exists(f"{path}.tmp"):
        os.unlink(f"{path}.tmp")


class TraceWriter:
    def __init__(self, path: str):
        # The writer owns <path>.tmp until close() renames it; an earlier <path> goes first, so a failed run leaves none.
        self.path, self._tmp = path, (path if path == os.devnull else f"{path}.tmp")
        for old in ([] if path == os.devnull else [path, f"{path}.partial"]):
            if os.path.lexists(old):
                os.unlink(old)
        self._raw: IO[bytes] = open(self._tmp, "wb")  # noqa: SIM115
        # the gzip header names the final file, not the .tmp
        self._f: IO[bytes] = (gzip.GzipFile(os.path.basename(path), "wb", 6, self._raw) if path.endswith(".gz")
                              else self._raw)
        self._uuid = 0
        self._names: dict[str, int] = {}
        self._ann: dict[str, int] = {}
        self._first = True
        self.packets = 0
        self._begin_tail: dict[tuple[int, int], bytes] = {}  # (name iid, track) -> a begin's TrackEvent tail
        self._end_te: dict[int, bytes] = {}  # track -> a SLICE_END's TrackEvent
        self._ann_head: dict[int, bytes] = {}  # annotation name iid -> its name_iid field
        self.shift_ns = 0  # added to every event's timestamp (a node's clock offset, while its data is written)

    # -- framing -------------------------------------------------------------
    def _write(self, pkt: pb.TracePacket) -> None:
        data = pkt.SerializeToString()
        self._f.write(b"\x0a" + _varint(len(data)) + data)
        self.packets += 1

    def close(self, partial: bool = False) -> None:
        """<path>.tmp -> <path>; partial (the export lost data): -> <path>.partial, never <path>."""
        if self._raw.closed:
            return
        self._f.close()
        self._raw.close()
        if self._tmp != self.path:
            os.replace(self._tmp, f"{self.path}.partial" if partial else self.path)

    def abort(self) -> None:
        """A failed export: close and remove <path>.tmp."""
        try:
            self._f.close()
        finally:
            self._raw.close()
            discard(self.path)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        if exc[0] is None:
            self.close()
        else:
            self.abort()

    # -- clocks ----------------------------------------------------------------
    def clock_identity(self, ts_ns: int) -> None:
        """Declare trace time == REALTIME (epoch ns)."""
        p = pb.TracePacket()
        p.trusted_packet_sequence_id = 99
        for cid in (_BOOTTIME, _REALTIME):
            c = p.clock_snapshot.clocks.add()
            c.clock_id, c.timestamp = cid, ts_ns
        self._write(p)

    def ui_state(self, start_ns: int, end_ns: int) -> None:
        """Open the Perfetto UI on [start_ns, end_ns] (trace time) instead of the whole trace."""
        p = pb.TracePacket()
        p.trusted_packet_sequence_id = 98
        p.ui_state.timeline_start_ts, p.ui_state.timeline_end_ts = start_ns, end_ns
        self._write(p)

    # -- tracks ----------------------------------------------------------------
    def _new_uuid(self) -> int:
        self._uuid += 1
        return self._uuid

    def process(self, pid: int, name: str, labels: Iterable[str] = (), rank: int | None = None) -> int:
        u = self._new_uuid()
        p = pb.TracePacket()
        d = p.track_descriptor
        d.uuid = u
        d.process.pid, d.process.process_name = pid, name
        d.process.process_labels.extend(labels)
        if rank is not None:
            d.sibling_order_rank = rank
        self._write(p)
        return u

    def thread(self, parent: int, pid: int, tid: int, name: str) -> int:
        u = self._new_uuid()
        p = pb.TracePacket()
        d = p.track_descriptor
        d.uuid, d.parent_uuid = u, parent
        d.thread.pid, d.thread.tid, d.thread.thread_name = pid, tid, name
        self._write(p)
        return u

    def track(self, parent: int, name: str, rank: int | None = None) -> int:
        """A named slice track (a lane) under ``parent`` (0 = global)."""
        u = self._new_uuid()
        p = pb.TracePacket()
        d = p.track_descriptor
        d.uuid, d.name = u, name
        if parent:
            d.parent_uuid = parent
        if rank is not None:
            d.sibling_order_rank = rank
        self._write(p)
        return u

    def counter_track(self, parent: int, name: str, unit: str = "") -> int:
        u = self._new_uuid()
        p = pb.TracePacket()
        d = p.track_descriptor
        d.uuid, d.name = u, name
        if parent:
            d.parent_uuid = parent
        d.counter.SetInParent()
        if unit:
            d.counter.unit_name = unit
        self._write(p)
        return u

    # -- events ------------------------------------------------------------------
    def _event(self, ts: int, track: int, typ: int) -> tuple[pb.TracePacket, pb.TrackEvent]:
        p = pb.TracePacket()
        p.trusted_packet_sequence_id = _SEQ
        p.timestamp = ts + self.shift_ns
        if self._first:
            p.sequence_flags = _CLEARED
            p.first_packet_on_sequence = True
            self._first = False
        else:
            p.sequence_flags = _NEEDS
        e = p.track_event
        e.type, e.track_uuid = typ, track
        return p, e

    def _name_iid(self, p: pb.TracePacket, name: str) -> int:
        iid = self._names.get(name)
        if iid is None:
            iid = self._names[name] = len(self._names) + 1
            n = p.interned_data.event_names.add()
            n.iid, n.name = iid, name
        return iid

    def _args(self, p: pb.TracePacket, e: pb.TrackEvent, args: Mapping[str, ArgValue]) -> None:
        for k, v in args.items():
            iid = self._ann.get(k)
            if iid is None:
                iid = self._ann[k] = len(self._ann) + 1
                n = p.interned_data.debug_annotation_names.add()
                n.iid, n.name = iid, k
            a = e.debug_annotations.add()
            a.name_iid = iid
            if isinstance(v, bool):
                a.bool_value = v
            elif isinstance(v, int):
                a.int_value = v
            elif isinstance(v, float):
                a.double_value = v
            else:
                a.string_value = str(v)

    def _fast_te(self, te: bytes, ts: int) -> bytes:
        """The TracePacket bytes upb writes for a TrackEvent on sequence 1, not its first packet."""
        data = b"\x40" + _uvarint(ts + self.shift_ns) + b"\x50\x01\x5a" + _uvarint(len(te)) + te + b"\x68\x02"
        return b"\x0a" + _uvarint(len(data)) + data

    def counter(self, track: int, ts: int, value: float) -> None:
        t = type(value)
        if not self._first and 0 <= ts + self.shift_ns < _U64 and 0 <= track < _U64 and (t is int or t is float):
            if t is float:
                val = b"\xe1\x02" + _DOUBLE(value)  # double_counter_value (44)
            else:
                val = (b"\xf0\x01" + _uvarint(value if value >= 0 else value + _U64)) if -(1 << 63) <= value < 1 << 63 else None
            if val is not None:  # counter_value (30)
                self._f.write(self._fast_te(b"\x48\x04\x58" + _uvarint(track) + val, ts))
                self.packets += 1
                return
        p, e = self._event(ts, track, _TE.TYPE_COUNTER)
        if isinstance(value, int):
            e.counter_value = value
        else:
            e.double_counter_value = value
        self._write(p)

    def slice(
        self,
        track: int,
        ts: int,
        dur: int,
        name: str,
        args: Mapping[str, ArgValue] | None = None,
        flows: Iterable[int] = (),
        terminating_flows: Iterable[int] = (),
    ) -> None:
        if not (self._first or flows or terminating_flows) and self._fast_slice(track, ts, dur, name, args):
            return
        p, e = self._event(ts, track, _TE.TYPE_SLICE_BEGIN)
        e.name_iid = self._name_iid(p, name)
        if args:
            self._args(p, e, args)
        e.flow_ids.extend(flows)
        e.terminating_flow_ids.extend(terminating_flows)
        self._write(p)
        self._slice_end(ts + max(dur, 0), track)

    def _fast_slice(self, track: int, ts: int, dur: int, name: str, args) -> bool:
        """slice() as bytes when its name and arg names are interned (no interned data); False: not taken."""
        iid = self._names.get(name)
        end = ts + max(dur, 0) + self.shift_ns
        if iid is None or not (0 <= ts + self.shift_ns < _U64 and end < _U64 and 0 < track < 1 << 63):
            return False
        tail = self._begin_tail.get((iid, track))
        if tail is None:
            tail = self._begin_tail[(iid, track)] = (b"\x48" + bytes((_TE.TYPE_SLICE_BEGIN,)) + b"\x50" + _uvarint(iid)
                                                     + b"\x58" + _uvarint(track))
        if args:
            parts = []
            for k, v in args.items():
                kid = self._ann.get(k)
                val = _ann_value(v)
                if kid is None or val is None:
                    return False
                head = self._ann_head.get(kid)
                if head is None:
                    head = self._ann_head[kid] = b"\x08" + _uvarint(kid)
                da = head + val
                parts.append(b"\x22" + _uvarint(len(da)) + da)  # debug_annotations (4)
            parts.append(tail)
            tail = b"".join(parts)
        ete = self._end_te.get(track)
        if ete is None:
            ete = self._end_te[track] = _END_TE + _varint(track)
        data = b"\x40" + _uvarint(end) + _END_SEQ + bytes((len(ete),)) + ete + _END_FLAGS
        self._f.write(self._fast_te(tail, ts) + b"\x0a" + bytes((len(data),)) + data)
        self.packets += 2
        return True

    def _slice_end(self, ts: int, track: int) -> None:
        """A TYPE_SLICE_END packet in the bytes upb writes for it (half of all packets)."""
        te = _END_TE + _varint(track)
        data = b"\x40" + _varint(ts + self.shift_ns) + _END_SEQ + bytes((len(te),)) + te + _END_FLAGS
        self._f.write(b"\x0a" + bytes((len(data),)) + data)
        self.packets += 1

    def instant(
        self,
        track: int,
        ts: int,
        name: str,
        args: Mapping[str, ArgValue] | None = None,
        flows: Iterable[int] = (),
        terminating_flows: Iterable[int] = (),
        category: str | None = None,
    ) -> None:
        p, e = self._event(ts, track, _TE.TYPE_INSTANT)
        e.name_iid = self._name_iid(p, name)
        if category:
            e.categories.append(category)
        if args:
            self._args(p, e, args)
        e.flow_ids.extend(flows)
        e.terminating_flow_ids.extend(terminating_flows)
        self._write(p)

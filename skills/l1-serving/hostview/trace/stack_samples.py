# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Timestamped stack samples as Perfetto ``stack_sample`` packets (field 135).

One extra trusted sequence carries every sample of a run (one sample session):
the UI builds a "Callstacks" track per sampled thread and an area selection
gives a flame graph; SQL reads ``stack_sample`` / ``stack_profile_*``. Frames are
keyed by (function, file) so one function is one flame-graph node. A GC sample
gets a leaf "<GC>" frame (KIND_GC); an off-CPU sample a leaf "<off-CPU>" frame.
"""

from __future__ import annotations

from perfetto.protos.perfetto.trace import perfetto_trace_pb2 as pb

from hostview.trace.writer import TraceWriter

Frame = tuple[str, str]  # (function, file)
GC_FRAME: Frame = ("<GC>", "")
OFFCPU_FRAME: Frame = ("<off-CPU>", "")


class StackSampleStream:
    def __init__(self, w: TraceWriter, seq_id: int = 2, source: str = "python.wall"):
        self._w, self._seq = w, seq_id
        self._fn: dict[str, int] = {}
        self._src: dict[str, int] = {}
        self._frames: dict[Frame, int] = {}
        self._stacks: dict[tuple[Frame, ...], int] = {}
        self._tasks: dict[tuple[int, int], int] = {}
        self.samples = 0
        p = pb.TracePacket()
        p.trusted_packet_sequence_id = seq_id
        p.sequence_flags = pb.TracePacket.SEQ_INCREMENTAL_STATE_CLEARED
        p.first_packet_on_sequence = True
        d = p.trace_packet_defaults.stack_sample_defaults
        d.source = source  # the UI only builds tracks for samples with a source
        d.primary_descriptor.name = "wall-time"
        d.primary_descriptor.unit = pb.StackSample.UNIT_NANOSECONDS
        w._write(p)

    @staticmethod
    def _intern(table: dict, key, add) -> int:
        iid = table.get(key)
        if iid is None:
            iid = table[key] = len(table) + 1
            add(iid)
        return iid

    def _frame(self, idata: pb.InternedData, f: Frame) -> int:
        def add(iid: int) -> None:
            name, path = f
            fr = idata.frames.add()
            fr.iid = iid
            fr.function_name_id = self._intern(self._fn, name, lambda i: _istr(idata.function_names, i, name))
            if path:
                fr.source_path_iid = self._intern(self._src, path, lambda i: _istr(idata.source_paths, i, path))
            fr.kind = pb.Frame.KIND_GC if f == GC_FRAME else pb.Frame.KIND_INTERPRETED

        return self._intern(self._frames, f, add)

    def sample(self, ts: int, pid: int, tid: int, frames: list[Frame], weight_ns: int, leaf: Frame | None = None) -> None:
        """frames root -> leaf; pid/tid already namespaced; ts in trace ns."""
        p = pb.TracePacket()
        p.trusted_packet_sequence_id = self._seq
        p.sequence_flags = pb.TracePacket.SEQ_NEEDS_INCREMENTAL_STATE
        p.timestamp = ts + getattr(self._w, "shift_ns", 0)
        idata = p.interned_data
        s = p.stack_sample

        def add_task(iid: int) -> None:
            tc = idata.stack_sample_task_contexts.add()
            tc.iid, tc.pid, tc.tid = iid, pid, tid

        s.task_context_iid = self._intern(self._tasks, (pid, tid), add_task)
        key = tuple(frames) + ((leaf,) if leaf else ())

        def add_stack(iid: int) -> None:
            fids = [self._frame(idata, f) for f in key]
            cs = idata.callstacks.add()
            cs.iid = iid
            cs.frame_ids.extend(fids)

        s.callstack_iid = self._intern(self._stacks, key, add_stack)
        s.primary_weight = weight_ns
        self._w._write(p)
        self.samples += 1


def _istr(field, iid: int, text: str) -> None:
    e = field.add()
    e.iid, e.str = iid, text.encode()

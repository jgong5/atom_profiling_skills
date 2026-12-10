# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A trace written by hostview as {track: "<events>:<digest>"}, for golden comparisons.

A track's key is its path of names (a process with its pid); its digest covers its descriptor and every event
(slices with their duration, instants, counters, args by name). Track uuids and interning ids do not enter, so two
writers that emit the same tracks and events in another order of interning compare equal.
"""

import gzip
import hashlib
import json
from collections import defaultdict


def _value(a, sub: dict):
    kind = a.WhichOneof("value")
    v = getattr(a, kind) if kind else None
    if isinstance(v, str):
        for old, new in sub.items():
            v = v.replace(old, new)
    return v


def digest(path: str, sub: dict | None = None) -> dict[str, str]:
    """{track key: "<n events>:<sha256[:16]>"}; ``sub`` replaces substrings of string values and labels."""
    from perfetto.protos.perfetto.trace import perfetto_trace_pb2 as pb

    sub = sub or {}
    raw = open(path, "rb").read()
    if path.endswith(".gz"):
        raw = gzip.decompress(raw)
    trace = pb.Trace.FromString(raw)
    names, ann = {}, {}
    desc: dict[int, tuple] = {}
    parent: dict[int, int] = {}
    events: dict[int, list] = defaultdict(list)
    open_: dict[int, list] = defaultdict(list)
    extra = []
    te = pb.TrackEvent
    for p in trace.packet:
        for n in p.interned_data.event_names:
            names[n.iid] = n.name
        for n in p.interned_data.debug_annotation_names:
            ann[n.iid] = n.name
        if p.HasField("track_descriptor"):
            d = p.track_descriptor
            if d.HasField("process"):
                labels = [_sub(x, sub) for x in d.process.process_labels]
                key = (f"process[{d.process.pid}] {_sub(d.process.process_name, sub)}", labels, d.sibling_order_rank)
            elif d.HasField("thread"):
                key = (f"thread[{d.thread.pid}/{d.thread.tid}] {d.thread.thread_name}", [], 0)
            else:
                key = (d.name, d.counter.unit_name if d.HasField("counter") else None, d.sibling_order_rank)
            desc[d.uuid] = key
            if d.parent_uuid:
                parent[d.uuid] = d.parent_uuid
        elif p.HasField("track_event"):
            e = p.track_event
            name = names.get(e.name_iid, e.name)
            args = {ann.get(a.name_iid, a.name): _value(a, sub) for a in e.debug_annotations}
            if e.type == te.TYPE_SLICE_BEGIN:
                open_[e.track_uuid].append((p.timestamp, name, args))
            elif e.type == te.TYPE_SLICE_END:
                ts, name, args = open_[e.track_uuid].pop()
                events[e.track_uuid].append(("S", ts, p.timestamp - ts, name, args))
            elif e.type == te.TYPE_INSTANT:
                events[e.track_uuid].append(("I", p.timestamp, name, args))
            else:
                v = e.double_counter_value if e.HasField("double_counter_value") else e.counter_value
                events[e.track_uuid].append(("C", p.timestamp, v))
        elif p.HasField("clock_snapshot"):
            extra.append(("clock", [(c.clock_id, c.timestamp) for c in p.clock_snapshot.clocks]))
        elif p.HasField("ui_state"):
            extra.append(("ui", p.ui_state.timeline_start_ts, p.ui_state.timeline_end_ts))

    def path_of(u: int) -> str:
        parts = []
        while u:
            parts.append(desc[u][0])
            u = parent.get(u, 0)
        return " / ".join(reversed(parts))

    out: dict[str, str] = {}
    for u in desc:
        key, k = path_of(u), 2
        while key in out:
            key, k = f"{path_of(u)} #{k}", k + 1
        blob = json.dumps([desc[u], events.get(u, [])], sort_keys=True, default=str)
        out[key] = f"{len(events.get(u, []))}:{hashlib.sha256(blob.encode()).hexdigest()[:16]}"
    out["(packets outside tracks)"] = hashlib.sha256(json.dumps(extra).encode()).hexdigest()[:16]
    return out


def by_process(tracks: dict[str, str]) -> dict[str, str]:
    """digest()'s tracks grouped by their top track (a process, or a global track): "<tracks>:<events>:<digest>"."""
    groups: dict[str, list] = defaultdict(list)
    for k, v in tracks.items():
        groups[k.split(" / ", 1)[0]].append((k, v))
    out = {}
    for g, kv in groups.items():
        n = sum(int(v.split(":")[0]) for _, v in kv if ":" in v)
        out[g] = f"{len(kv)}:{n}:{hashlib.sha256(json.dumps(sorted(kv)).encode()).hexdigest()[:16]}"
    return out


def _sub(s: str, sub: dict) -> str:
    for old, new in sub.items():
        s = s.replace(old, new)
    return s


def compare(got: dict, want: dict) -> list[str]:
    """The keys whose digests differ, are missing or are new, one line each."""
    lines = [f"changed {k}: {want[k]} -> {got[k]}" for k in want if k in got and got[k] != want[k]]
    lines += [f"missing {k}" for k in want if k not in got]
    lines += [f"new {k}: {got[k]}" for k in got if k not in want]
    return lines


def events(path: str, track_suffix: str, sub: dict | None = None) -> list:
    """The decoded events of the tracks whose key ends with ``track_suffix`` (to show what a digest covers)."""
    from perfetto.protos.perfetto.trace import perfetto_trace_pb2 as pb

    sub = sub or {}
    raw = open(path, "rb").read()
    raw = gzip.decompress(raw) if path.endswith(".gz") else raw
    names, ann, tracks, out = {}, {}, {}, []
    te = pb.TrackEvent
    for p in pb.Trace.FromString(raw).packet:
        for n in p.interned_data.event_names:
            names[n.iid] = n.name
        for n in p.interned_data.debug_annotation_names:
            ann[n.iid] = n.name
        if p.HasField("track_descriptor") and p.track_descriptor.name.endswith(track_suffix):
            tracks[p.track_descriptor.uuid] = p.track_descriptor.name
        elif p.HasField("track_event") and p.track_event.track_uuid in tracks and p.track_event.type != te.TYPE_SLICE_END:
            e = p.track_event
            out.append((p.timestamp, names.get(e.name_iid, e.name),
                        {ann.get(a.name_iid, a.name): _value(a, sub) for a in e.debug_annotations}))
    return out


def decoded(path: str) -> dict[str, list]:
    """{track path: events} with values, for assertions: ("S", ts, dur, name, args), ("I", ts, name, args),
    ("C", ts, value). A path is its track names from the process down, " / " between them."""
    from perfetto.protos.perfetto.trace import perfetto_trace_pb2 as pb

    raw = open(path, "rb").read()
    raw = gzip.decompress(raw) if path.endswith(".gz") else raw
    names, ann, desc, parent = {}, {}, {}, {}
    events: dict[int, list] = defaultdict(list)
    open_: dict[int, list] = defaultdict(list)
    te = pb.TrackEvent
    for p in pb.Trace.FromString(raw).packet:
        for n in p.interned_data.event_names:
            names[n.iid] = n.name
        for n in p.interned_data.debug_annotation_names:
            ann[n.iid] = n.name
        if p.HasField("track_descriptor"):
            d = p.track_descriptor
            desc[d.uuid] = d.process.process_name if d.HasField("process") else (
                d.thread.thread_name if d.HasField("thread") else d.name)
            if d.parent_uuid:
                parent[d.uuid] = d.parent_uuid
        elif p.HasField("track_event"):
            e = p.track_event
            name = names.get(e.name_iid, e.name)
            args = {ann.get(a.name_iid, a.name): _value(a, {}) for a in e.debug_annotations}
            if e.type == te.TYPE_SLICE_BEGIN:
                open_[e.track_uuid].append((p.timestamp, name, args))
            elif e.type == te.TYPE_SLICE_END:
                ts, name, args = open_[e.track_uuid].pop()
                events[e.track_uuid].append(("S", ts, p.timestamp - ts, name, args))
            elif e.type == te.TYPE_INSTANT:
                events[e.track_uuid].append(("I", p.timestamp, name, args))
            else:
                v = e.double_counter_value if e.HasField("double_counter_value") else e.counter_value
                events[e.track_uuid].append(("C", p.timestamp, v))

    def path_of(u: int) -> str:
        parts = []
        while u:
            parts.append(desc.get(u, "?"))
            u = parent.get(u, 0)
        return " / ".join(reversed(parts))

    out: dict[str, list] = defaultdict(list)
    for u in desc:
        out[path_of(u)] += events.get(u, [])
    return dict(out)

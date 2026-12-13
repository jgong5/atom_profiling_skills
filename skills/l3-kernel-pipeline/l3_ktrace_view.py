#!/usr/bin/env python3
"""Panorama view of one rank's KTRACE step trace, and its validator.

  l3_ktrace_view.py <rank<r>.records.json.gz> --out <rank<r>_view.pftrace.gz>
  l3_ktrace_view.py --validate <rank<r>_view.pftrace.gz>

The view regroups the rank's one FlyDSL timeline as Root / Rank r / group /
kernel / Block / WaveNN / StackedRanges, with a Stage Breakdown of derived
phase envelopes under each group, and writes rank<r>_view.map.json beside it.
Every recorded slice and instant keeps its time, name and payload. --validate
decodes the written file, compares it with a fresh timeline of the records,
prints one line per failure and exits 1 on any.
"""

import argparse
import gzip
import importlib
import json
import os
import re
import struct
import sys
import zlib
from collections import Counter, defaultdict

# Track names FlyDSL's build_timeline writes; a rename fails in native_waves, never silently.
LAUNCH = re.compile(r"launch \d+ \(queue ([0-9a-f]+), dispatch (\d+)\)")
WG = re.compile(r"WG\((\d+), (\d+), (\d+)\)")
WAVE = re.compile(r"Wave(\d+)")
UNCLOSED = " (unclosed)"
SLICE_BEGIN, SLICE_END, INSTANT = 1, 2, 3


# The flydsl modules imported from each path: flydsl's nanobind extension aborts the process when imported twice.
_LOADED = {}


def load_flydsl(path):
    """FlyDSL's trace exporter from the directory holding the flydsl package, not any flydsl imported before."""
    current = {m: mod for m, mod in sys.modules.items() if m.split(".")[0] == "flydsl"}
    for mods in _LOADED.values():
        if current.get("flydsl") is mods.get("flydsl"):
            mods.update(current)
    for name in current:
        del sys.modules[name]
    if path in sys.path:
        sys.path.remove(path)
    sys.path.insert(0, path)
    if path in _LOADED:
        sys.modules.update(_LOADED[path])
    else:
        importlib.invalidate_caches()
        importlib.import_module("flydsl.compiler.backends._rocm_ktrace_trace")
        _LOADED[path] = {m: mod for m, mod in sys.modules.items() if m.split(".")[0] == "flydsl"}
    return sys.modules["flydsl.compiler.backends._rocm_ktrace_trace"]


def load_records(path):
    with gzip.open(path, "rt") as fh:
        return json.load(fh)


def map_path(view):
    return (view[: -len(".pftrace.gz")] if view.endswith(".pftrace.gz") else view) + ".map.json"


def group_name(rec, k):
    if rec["group"] == "layer":
        return f"{rec['model']} Layer {k}"
    if rec["group"] == "invocation":
        return f"Invocation {k}"
    raise ValueError(f"records group is {rec['group']!r}, not layer or invocation")


def block_name(block, one_dim):
    return f"Block {block[0]}" if one_dim else "Block(%d,%d,%d)" % tuple(block)


def native_waves(timeline):
    """Each wave track of a build_timeline result: uuid -> launch (queue, dispatch), block, wave id, lane tracks."""
    tracks = {t["uuid"]: t for t in timeline["tracks"]}
    waves = {}
    for t in timeline["tracks"]:
        wg = tracks.get(t["parent"])
        if wg is None or not WG.fullmatch(wg["name"]):
            continue
        launch = tracks[tracks[wg["parent"]]["parent"]]
        m, w = LAUNCH.fullmatch(launch["name"]), WAVE.fullmatch(t["name"])
        if not (m and w):
            raise ValueError(f"unexpected FlyDSL track names {launch['name']!r} / {t['name']!r}")
        block = tuple(int(x) for x in WG.fullmatch(wg["name"]).groups())
        waves[t["uuid"]] = {"launch": (int(m[1], 16), int(m[2])), "block": block, "wave": int(w[1]), "lanes": []}
    for t in timeline["tracks"]:
        if t["parent"] in waves:
            waves[t["parent"]]["lanes"].append(t)
    owner = {lane["uuid"]: uuid for uuid, w in waves.items() for lane in w["lanes"]}
    owner.update({uuid: uuid for uuid in waves})
    stray = {e["track"] for e in timeline["slices"] + timeline["instants"]} - owner.keys()
    if stray:
        raise ValueError(f"events on tracks {sorted(stray)} that are not FlyDSL wave tracks; its track names changed")
    return waves, owner


def stage_envelopes(timeline, waves, owner, group_of, names):
    """Per group index, (phase, min start, max end, complete range count) in name-table order."""
    env = defaultdict(dict)
    for sl in timeline["slices"]:
        if sl["seq"][0] == -1 or sl["name"].endswith(UNCLOSED):  # the Wave Span, or a range never closed
            continue
        k = group_of[waves[owner[sl["track"]]]["launch"]]
        lo, hi, n = env[k].get(sl["name"], (sl["start"], sl["end"], 0))
        env[k][sl["name"]] = (min(lo, sl["start"]), max(hi, sl["end"]), n + 1)
    order = lambda name: (names.get(name, float("inf")), name)  # noqa: E731
    return {k: [(name, *env[k][name]) for name in sorted(env[k], key=order)] for k in env}


def regroup(timeline, rec):
    """The view timeline and its map from one build_timeline call on the records file's step records."""
    waves, owner = native_waves(timeline)
    launches = {(lc["queue_id"], lc["dispatch_id"]): lc for lc in rec["launches"]}
    for w in waves.values():
        if w["launch"] not in launches:
            raise ValueError("launch (queue %x, dispatch %d) is not in the records file's launches" % w["launch"])
    hardware = {}
    for r in rec["records"]:
        key = (r["queue_id"], r["dispatch_id"], tuple(r["block"]), r["wave_id"])
        hardware.setdefault(key, {f: r[f] for f in ("xcc_id", "se", "sh", "cu", "simd", "wave")})

    tracks, slices = [], list(timeline["slices"])
    next_uuid = [max((t["uuid"] for t in timeline["tracks"]), default=0) + 1]

    def track(name, parent, order, uuid=None):
        if uuid is None:
            uuid, next_uuid[0] = next_uuid[0], next_uuid[0] + 1
        tracks.append({"uuid": uuid, "name": name, "parent": parent, "order": order})
        return uuid

    group_of = {key: lc["group_index"] for key, lc in launches.items()}
    envelopes = stage_envelopes(timeline, waves, owner, group_of, rec["names"])
    root = track("Root", None, 0)
    rank = track(f"Rank {rec['rank']}", root, 0)
    paths = {}
    for k in sorted({group_of[w["launch"]] for w in waves.values()}):
        gname = group_name(rec, k)
        group = track(gname, rank, k)
        stage = track("Stage Breakdown", group, 0)
        for order, (name, start, end, count) in enumerate(envelopes.get(k, [])):
            phase = track(name, stage, order)
            slices.append({"track": phase, "start": start, "end": end, "seq": (0, 0), "name": name,
                           "payload": count, "payload_type": None})
        step = [lc for lc in rec["launches"] if lc["group_index"] == k]
        for order, lc in enumerate(step, 1):
            key = (lc["queue_id"], lc["dispatch_id"])
            mine = {u: w for u, w in waves.items() if w["launch"] == key}
            if not mine:
                continue
            if sum(o["kernel"] == lc["kernel"] for o in step) > 1:
                raise ValueError(f"{gname} holds more than one launch of {lc['kernel']}")
            kernel = track(lc["kernel"], group, order)
            blocks = sorted({w["block"] for w in mine.values()})
            one_dim = all(b[1] == b[2] == 0 for b in blocks)
            block_tracks = {b: track(block_name(b, one_dim), kernel, i) for i, b in enumerate(blocks)}
            for uuid, w in sorted(mine.items(), key=lambda item: (item[1]["block"], item[1]["wave"])):
                wname = f"Wave{w['wave']:02d}"
                wave = track(wname, block_tracks[w["block"]], w["wave"])
                track("StackedRanges", wave, 0, uuid)  # the native wave track, so its events stay unchanged
                for lane in w["lanes"]:
                    track(lane["name"], wave, lane["order"] + 1, lane["uuid"])
                paths[uuid] = {"track": wave, "path": ["Root", f"Rank {rec['rank']}", gname, lc["kernel"],
                                                        block_name(w["block"], one_dim), wname],
                               "queue_id": key[0], "dispatch_id": key[1], "block": list(w["block"]),
                               "wave_id": w["wave"], "hardware": hardware.get((*key, w["block"], w["wave"]))}
    view = {"tracks": tracks, "slices": slices, "instants": list(timeline["instants"])}
    return view, {"rank": rec["rank"], "group": rec["group"], "waves": list(paths.values())}


def write_view(records_path, out):
    rec = load_records(records_path)
    trace = load_flydsl(rec["flydsl"]["path"])
    view, mapping = regroup(trace.build_timeline(rec["records"], rec["names"]), rec)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "wb") as fh:
        fh.write(gzip.compress(trace.encode_pftrace(view), mtime=0))
    mapping = {"records": os.path.relpath(records_path, os.path.dirname(os.path.abspath(out))), **mapping}
    with open(map_path(out), "w") as fh:
        json.dump(mapping, fh, indent=1)


# Standard-library decoder of the Perfetto fields FlyDSL's encode_pftrace writes.
def _varint(buf, i):
    value = shift = 0
    while True:
        if i >= len(buf):
            raise ValueError("truncated varint")
        byte = buf[i]
        value |= (byte & 0x7F) << shift
        i, shift = i + 1, shift + 7
        if byte < 0x80:
            return value, i


def _fields(buf):
    i = 0
    while i < len(buf):
        key, i = _varint(buf, i)
        wire = key & 7
        if wire == 0:
            value, i = _varint(buf, i)
        elif wire in (1, 2, 5):
            n = 8 if wire == 1 else 4 if wire == 5 else None
            if n is None:
                n, i = _varint(buf, i)
            value, i = buf[i : i + n], i + n
            if i > len(buf):
                raise ValueError("truncated field")
        else:
            raise ValueError(f"unsupported wire type {wire}")
        yield key >> 3, value


def _payload(annotation):
    fields = dict(_fields(annotation))
    if fields.get(10) != b"payload":
        return None
    if 2 in fields:
        return bool(fields[2])
    if 3 in fields:
        return fields[3]
    if 4 in fields:
        return fields[4] - (1 << 64) if fields[4] >= 1 << 63 else fields[4]
    if 5 in fields:
        return struct.unpack("<d", fields[5])[0]
    return fields[6].decode() if 6 in fields else None


def read_pftrace(path):
    """Tracks {uuid, name, parent, order} and events {ts, type, track, name, payload} in file order."""
    with gzip.open(path, "rb") as fh:
        data = fh.read()
    tracks, events = [], []
    for field, packet in _fields(data):
        if field != 1:
            continue
        p = dict(_fields(packet))
        if 60 in p:
            d = dict(_fields(p[60]))
            tracks.append({"uuid": d.get(1), "name": d.get(2, b"").decode(), "parent": d.get(5), "order": d.get(12)})
        elif 11 in p:
            e = list(_fields(p[11]))
            ev = dict(e)
            payloads = [_payload(v) for f, v in e if f == 4]
            events.append({"ts": p.get(8), "type": ev.get(9), "track": ev.get(11),
                           "name": ev[23].decode() if 23 in ev else None, "payload": payloads[0] if payloads else None})
    return {"tracks": tracks, "events": events}


def _norm(payload):
    """A payload as read_pftrace returns it after encode_pftrace wrote it."""
    if isinstance(payload, float) and payload != payload or payload in (float("inf"), float("-inf")):
        return str(payload)
    return payload


def _subtree(children, uuid):
    out = [uuid]
    for u in out:
        out.extend(children[u])
    return out


def validate(view):
    """Failure lines for the written view (none when it holds), and a line counting what it holds."""
    try:
        trace = read_pftrace(view)
        with open(map_path(view)) as fh:
            mapping = json.load(fh)
        rec = load_records(os.path.join(os.path.dirname(os.path.abspath(view)), mapping["records"]))
        mapped = mapping["waves"]
    except (OSError, EOFError, zlib.error, struct.error, ValueError, KeyError) as exc:
        return [f"{view}: cannot read the view, its map or its records: {exc}"], ""
    fail = []
    ids = Counter(t["uuid"] for t in trace["tracks"])
    fail += [f"track id {u} is used {n} times" for u, n in ids.items() if n > 1]
    tracks = {t["uuid"]: t for t in trace["tracks"]}
    children = defaultdict(list)
    for t in trace["tracks"]:
        if t["parent"] is not None and t["parent"] not in tracks:
            fail.append(f"track {t['uuid']} ({t['name']}) has parent {t['parent']}, which no track has")
        elif t["parent"] is not None:
            children[t["parent"]].append(t["uuid"])

    # Pair begins and ends per track, in file order.
    open_, last, got = defaultdict(list), {}, defaultdict(Counter)
    for e in trace["events"]:
        t = e["track"]
        if t not in tracks:
            fail.append(f"event {e['name']!r} at {e['ts']} ns is on track {t}, which no descriptor declares")
        if e["ts"] < last.get(t, 0):
            fail.append(f"track {t}: event at {e['ts']} ns follows one at {last[t]} ns")
        last[t] = e["ts"]
        if e["type"] == SLICE_BEGIN:
            open_[t].append(e)
        elif e["type"] == INSTANT:
            got[t]["instant", e["ts"], e["name"], e["payload"]] += 1
        elif not open_[t]:
            fail.append(f"track {t}: an end at {e['ts']} ns closes no slice")
        else:
            b = open_[t].pop()
            if e["ts"] < b["ts"]:
                fail.append(f"track {t}: slice {b['name']!r} ends at {e['ts']} ns before it begins at {b['ts']} ns")
            got[t]["slice", b["ts"], e["ts"], b["name"], b["payload"]] += 1
    fail += [f"track {t}: slice {b['name']!r} at {b['ts']} ns never ends" for t, bs in open_.items() for b in bs]

    try:
        flydsl = load_flydsl(rec["flydsl"]["path"])
        native = flydsl.build_timeline(rec["records"], rec["names"])
        waves, owner = native_waves(native)
    except (ImportError, ValueError, KeyError) as exc:
        return fail + [f"cannot rebuild the timeline from {mapping['records']}: {exc}"], ""
    want = defaultdict(Counter)
    for sl in native["slices"]:
        w = waves[owner[sl["track"]]]
        want[w["launch"], w["block"], w["wave"]]["slice", sl["start"], sl["end"], sl["name"], _norm(sl["payload"])] += 1
    for ins in native["instants"]:
        w = waves[owner[ins["track"]]]
        want[w["launch"], w["block"], w["wave"]]["instant", ins["ts"], ins["name"], _norm(ins["payload"])] += 1

    covered, have = set(), defaultdict(Counter)
    for w in mapped:
        path, u = [], w["track"]
        while u in tracks and len(path) <= len(tracks):
            path.insert(0, tracks[u]["name"])
            u = tracks[u]["parent"]
        if path != w["path"]:
            fail.append(f"wave track {w['track']} sits under {' / '.join(path)}, the map names {' / '.join(w['path'])}")
        key = ((w["queue_id"], w["dispatch_id"]), tuple(w["block"]), w["wave_id"])
        for t in _subtree(children, w["track"]):
            covered.add(t)
            have[key] += got[t]
    derived = Counter()
    for t in trace["tracks"]:
        if t["name"] == "Stage Breakdown":
            group = tracks.get(t["parent"], {}).get("name")
            for u in _subtree(children, t["uuid"]):
                covered.add(u)
                derived.update({(group, *k): n for k, n in got[u].items()})
    fail += [f"track {t} ({tracks[t]['name']}) holds events outside every mapped wave and Stage Breakdown"
             for t in got if got[t] and t in tracks and t not in covered]
    for key in sorted(want.keys() | have.keys()):
        where = "launch (queue %x, dispatch %d) block %s wave %d" % (*key[0], key[1], key[2])
        fail += [f"{where}: recorded {e[0]} {e[-2]!r} at {e[1]} ns is missing" for e in (want[key] - have[key])]
        fail += [f"{where}: {e[0]} {e[-2]!r} at {e[1]} ns is not in the records" for e in (have[key] - want[key])]

    group_of = {(lc["queue_id"], lc["dispatch_id"]): lc["group_index"] for lc in rec["launches"]}
    expect = Counter()
    try:
        for k, env in stage_envelopes(native, waves, owner, group_of, rec["names"]).items():
            expect.update((group_name(rec, k), start, end, name, count) for name, start, end, count in env)
    except (KeyError, ValueError) as exc:
        return fail + [f"cannot derive the stage envelopes: {exc}"], ""
    got_env = Counter({(k[0], *k[2:]): n for k, n in derived.items() if k[1] == "slice"})
    fail += [f"{k[0]}: Stage Breakdown holds an instant {k[3]!r} at {k[2]} ns" for k in derived if k[1] != "slice"]
    fail += [f"{g}: Stage Breakdown {n!r} {s}-{e} ns from {c} ranges is missing" for g, s, e, n, c in expect - got_env]
    fail += [f"{g}: Stage Breakdown {n!r} {s}-{e} ns ({c}) differs from its ranges" for g, s, e, n, c in got_env - expect]
    recorded = sum(sum(c.values()) for c in have.values())
    return fail, f"{view}: ok, {recorded} recorded slices and instants, {sum(derived.values())} derived envelopes"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records", nargs="?", help="rank<r>.records.json.gz")
    ap.add_argument("--out", help="the view, rank<r>_view.pftrace.gz")
    ap.add_argument("--validate", metavar="VIEW", help="check a written view against its records")
    a = ap.parse_args(argv)
    if a.validate:
        if a.records or a.out:
            ap.error("--validate takes only the view")
        failures, ok = validate(a.validate)
        print("\n".join(failures) or ok)
        return 1 if failures else 0
    if not (a.records and a.out and a.out.endswith(".pftrace.gz")):
        ap.error("give <records> --out <view .pftrace.gz>, or --validate <view>")
    write_view(a.records, a.out)
    print(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

import gzip
import json
import subprocess
import sys

import pytest

import l3_ktrace_view as view_mod

MARK, PUSH, POP, START, STOP = range(5)
UNPAIRED = 0xFFFFFFFF


def native(waves):
    """A build_timeline-shaped dict. Each wave is (queue, dispatch, block, wave id, slices, instants);
    a slice is (name, start, end, seq0), on the wave's token lane when its name starts with "tok"."""
    tl = {"tracks": [], "slices": [], "instants": []}

    def track(name, parent=None, order=0):
        tl["tracks"].append({"uuid": len(tl["tracks"]) + 1, "name": name, "parent": parent, "order": order})
        return len(tl["tracks"])

    root, launches, wgs = track("kernel"), {}, {}
    for q, d, block, w, slices, instants in waves:
        if (q, d) not in launches:
            launch = track(f"launch {len(launches) + 1} (queue {q:x}, dispatch {d})", root, len(launches) + 1)
            launches[q, d] = track("XCD0/SE0/SH0/CU1", launch, 0)
        if (q, d, block) not in wgs:
            wgs[q, d, block] = track("WG(%d, %d, %d)" % block, launches[q, d], len(wgs))
        wave = track(f"Wave{w}", wgs[q, d, block], w)
        lane = None
        for name, start, end, seq0 in slices:
            if name.startswith("tok") and lane is None:
                lane = track("ranges 0", wave, 0)
            tl["slices"].append({"track": lane if name.startswith("tok") else wave, "start": start, "end": end,
                                 "seq": (seq0, seq0 + 1), "name": name, "payload": seq0, "payload_type": None})
        tl["slices"].append({"track": wave, "start": 0, "end": 999, "seq": (-1, 99), "name": "Wave Span",
                             "payload": None, "payload_type": None})
        tl["instants"] += [{"track": wave, "ts": ts, "seq": 5, "name": n, "payload": 7, "payload_type": None}
                           for n, ts in instants]
    return tl


def hw(q, d, block, w):
    return {"queue_id": q, "dispatch_id": d, "block": list(block), "wave_id": w,
            "xcc_id": 1, "se": 2, "sh": 0, "cu": 3, "simd": 1, "wave": w + 4}


def path(view, uuid):
    tracks = {t["uuid"]: t for t in view["tracks"]}
    out = []
    while uuid is not None:
        out.insert(0, tracks[uuid]["name"])
        uuid = tracks[uuid]["parent"]
    return " / ".join(out)


def test_regroup_layout_and_stage_envelopes():
    tl = native([
        (0x10, 1, (2, 0, 0), 0, [("a.load", 100, 200, 0), ("a.load (unclosed)", 300, 400, 2)], [("a.store", 250)]),
        (0x10, 1, (10, 0, 0), 1, [("a.load", 120, 260, 0), ("tok", 130, 140, 1)], []),
        (0x10, 2, (0, 0, 0), 0, [("b.sum", 500, 600, 0)], []),
        (0x10, 3, (2, 0, 0), 0, [("a.load", 900, 950, 0)], []),
    ])
    rec = {"rank": 3, "model": "gpt-oss", "group": "layer",
           "names": {"b.sum": 1, "a.load": 2, "a.store": 3, "tok": 4},
           "records": [hw(0x10, 1, (2, 0, 0), 0)],
           "launches": [{"queue_id": 0x10, "dispatch_id": 1, "kernel": "fold0", "group_index": 0},
                        {"queue_id": 0x10, "dispatch_id": 2, "kernel": "fold1", "group_index": 0},
                        {"queue_id": 0x10, "dispatch_id": 3, "kernel": "fold0", "group_index": 1}]}
    view, mapping = view_mod.regroup(tl, rec)

    # Every recorded slice and instant is unchanged, now under the reference hierarchy.
    assert view["slices"][: len(tl["slices"])] == tl["slices"]
    assert view["instants"] == tl["instants"]
    layer0 = "Root / Rank 3 / gpt-oss Layer 0"
    assert {(path(view, s["track"]), s["name"]) for s in tl["slices"] if s["name"] != "Wave Span"} == {
        (f"{layer0} / fold0 / Block 2 / Wave00 / StackedRanges", "a.load"),
        (f"{layer0} / fold0 / Block 2 / Wave00 / StackedRanges", "a.load (unclosed)"),
        (f"{layer0} / fold0 / Block 10 / Wave01 / StackedRanges", "a.load"),
        (f"{layer0} / fold0 / Block 10 / Wave01 / ranges 0", "tok"),
        (f"{layer0} / fold1 / Block 0 / Wave00 / StackedRanges", "b.sum"),
        ("Root / Rank 3 / gpt-oss Layer 1 / fold0 / Block 2 / Wave00 / StackedRanges", "a.load"),
    }
    order = {path(view, t["uuid"]): t["order"] for t in view["tracks"]}
    assert order[f"{layer0} / fold0 / Block 2"] < order[f"{layer0} / fold0 / Block 10"]
    assert order[f"{layer0} / Stage Breakdown"] < order[f"{layer0} / fold0"] < order[f"{layer0} / fold1"]
    assert order[f"{layer0} / fold0 / Block 10 / Wave01 / ranges 0"] > order[f"{layer0} / fold0 / Block 10 / Wave01 / StackedRanges"]

    # One envelope per phase with complete ranges, in name-table order; marks and unclosed ranges add none.
    derived = view["slices"][len(tl["slices"]):]
    assert [(path(view, s["track"]), s["start"], s["end"], s["payload"]) for s in derived] == [
        (f"{layer0} / Stage Breakdown / b.sum", 500, 600, 1),
        (f"{layer0} / Stage Breakdown / a.load", 100, 260, 2),
        (f"{layer0} / Stage Breakdown / tok", 130, 140, 1),
        ("Root / Rank 3 / gpt-oss Layer 1 / Stage Breakdown / a.load", 900, 950, 1),
    ]
    assert [order[path(view, s["track"])] for s in derived[:3]] == [0, 1, 2]

    first = mapping["waves"][0]
    assert path(view, first["track"]) == " / ".join(first["path"]) == f"{layer0} / fold0 / Block 2 / Wave00"
    assert (first["queue_id"], first["dispatch_id"], first["block"], first["wave_id"]) == (0x10, 1, [2, 0, 0], 0)
    assert first["hardware"] == {"xcc_id": 1, "se": 2, "sh": 0, "cu": 3, "simd": 1, "wave": 4}
    assert mapping["group"] == "layer" and len(mapping["waves"]) == 4


def test_regroup_invocation_and_multidimensional_blocks():
    tl = native([(0x10, 1, (1, 2, 0), 0, [("a", 1, 2, 0)], []), (0x10, 1, (0, 0, 0), 0, [("a", 1, 2, 0)], [])])
    rec = {"rank": 0, "model": "m", "group": "invocation", "names": {"a": 1}, "records": [],
           "launches": [{"queue_id": 0x10, "dispatch_id": 1, "kernel": "k", "group_index": 4}]}
    view, _ = view_mod.regroup(tl, rec)
    assert {path(view, s["track"]) for s in tl["slices"]} == {
        "Root / Rank 0 / Invocation 4 / k / Block(0,0,0) / Wave00 / StackedRanges",
        "Root / Rank 0 / Invocation 4 / k / Block(1,2,0) / Wave00 / StackedRanges",
    }


@pytest.mark.parametrize("change, message", [
    (lambda tl, rec: tl["tracks"][3].update(name="Workgroup(0, 0, 0)"), "track names changed"),
    (lambda tl, rec: rec["launches"].pop(), "not in the records file's launches"),
    (lambda tl, rec: rec["launches"].append({**rec["launches"][0], "dispatch_id": 2}), "more than one launch of k"),
    (lambda tl, rec: rec.update(group="layers"), "not layer or invocation"),
])
def test_regroup_refuses_what_it_cannot_place(change, message):
    tl = native([(0x10, 1, (0, 0, 0), 0, [("a", 1, 2, 0)], []), (0x10, 2, (0, 0, 0), 0, [("a", 3, 4, 0)], [])])
    rec = {"rank": 0, "model": "m", "group": "invocation", "names": {"a": 1}, "records": [],
           "launches": [{"queue_id": 0x10, "dispatch_id": 1, "kernel": "k", "group_index": 0},
                        {"queue_id": 0x10, "dispatch_id": 2, "kernel": "j", "group_index": 0}]}
    change(tl, rec)
    with pytest.raises(ValueError, match=message):
        view_mod.regroup(tl, rec)


def _field(number, data):
    """One length-delimited protobuf field (number < 16, data < 128 bytes)."""
    return bytes([number << 3 | 2, len(data)]) + data


# A packet whose event's payload annotation holds a 4-byte double: what a damaged file can decode to.
SHORT_DOUBLE = _field(1, _field(11, _field(4, _field(10, b"payload") + bytes([5 << 3 | 5]) + bytes(4))))


@pytest.mark.parametrize("damaged", [
    gzip.compress(SHORT_DOUBLE * 50)[:-30],  # truncated: gzip ends before its end-of-stream marker
    gzip.compress(SHORT_DOUBLE)[:10] + b"\xff" + gzip.compress(SHORT_DOUBLE)[11:],  # a deflate block of no valid type
    gzip.compress(SHORT_DOUBLE),
], ids=["truncated", "corrupt deflate", "short double"])
def test_damaged_view_is_one_failure_line(tmp_path, capsys, damaged):
    out = tmp_path / "rank1_view.pftrace.gz"
    out.write_bytes(damaged)
    assert view_mod.main(["--validate", str(out)]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1 and "cannot read the view, its map or its records" in lines[0], lines


# Through FlyDSL's real build_timeline, encode_pftrace and write_trace.

def step_records(flydsl_path):
    """Two layers of two kernels (fold0, fold1), two blocks of two waves each, with typed payloads,
    equal-tick neighbours, a token range and one unclosed range."""
    records, launches, slot = [], [], 0
    for k in range(2):
        for f, kernel in enumerate(("fold0", "fold1")):
            d = 1 + 2 * k + f
            launches.append({"queue_id": 0x20, "dispatch_id": d, "kernel": kernel, "group_index": k, "ordinal": k})
            for b in range(2):
                for w in range(2):
                    t = 10**12 + 1000 * d + 100 * b + 10 * w
                    events = [(PUSH, 1, t, 1.5, "float64"), (POP, 1, t + 5, 0, None), (PUSH, 2, t + 5, -1, "int64"),
                              (START, 4, t + 6, d, "uint64"), (POP, 2, t + 8, 0, None), (MARK, 3, t + 8, b, "int64"),
                              (STOP, 4, t + 9, 0, None)]
                    if (d, b, w) == (1, 1, 1):
                        events.append((PUSH, 2, t + 9, 0, None))
                    start = None
                    for kind, event, ts, payload, ptype in events:
                        start = slot if kind == START else start
                        records.append({**hw(0x20, d, (b, 0, 0), w), "hw_id": 0, "ts": ts, "payload": payload,
                                        "payload_type": ptype, "event_id": event, "kind": kind, "slot": slot,
                                        "start_slot": start if kind == STOP else UNPAIRED})
                        slot += 1
    return {"rank": 1, "pid": 4242, "model": "gpt-oss-120b", "layers": 2, "group": "layer",
            "flydsl": {"path": flydsl_path, "version": "test"},
            "names": {"argmax.load": 1, "argmax.reduce": 2, "argmax.store": 3, "argmax.pending": 4},
            "records": records, "launches": launches}


def write_records(tmp_path, flydsl_path):
    path = tmp_path / "rank1.records.json.gz"
    with gzip.open(path, "wt") as fh:
        json.dump(step_records(flydsl_path), fh)
    return path


def test_view_validates_end_to_end(flydsl_path, tmp_path, capsys):
    records = write_records(tmp_path, flydsl_path)
    out = tmp_path / "view" / "rank1_view.pftrace.gz"
    assert view_mod.main([str(records), "--out", str(out)]) == 0
    assert view_mod.main(["--validate", str(out)]) == 0
    assert "ok, 81 recorded slices and instants, 6 derived envelopes" in capsys.readouterr().out
    mapping = json.loads((tmp_path / "view" / "rank1_view.map.json").read_text())
    assert mapping["records"] == "../rank1.records.json.gz" and len(mapping["waves"]) == 16

    # The native trace of the same records stays readable beside the view, launches intact.
    from flydsl.compiler.backends._rocm_ktrace_trace import write_trace
    rec = step_records(flydsl_path)
    native = view_mod.read_pftrace(write_trace(rec["records"], rec["names"], kernel="rank1", out_dir=str(tmp_path)))
    assert sum(t["name"].startswith("launch ") for t in native["tracks"]) == 4
    names = [t["name"] for t in view_mod.read_pftrace(str(out))["tracks"]]
    assert {"Root", "Rank 1", "gpt-oss-120b Layer 0", "gpt-oss-120b Layer 1", "Stage Breakdown", "fold0", "fold1",
            "Block 0", "Block 1", "Wave00", "Wave01", "StackedRanges", "ranges 0"} <= set(names)
    assert not any(n.startswith(("launch ", "WG(", "XCD")) for n in names)


def _shift_recorded(view):
    view["slices"][0]["start"] += 10


def _drop_instant(view):
    view["instants"].pop()


def _move_wave(view):
    stacked = next(t for t in view["tracks"] if t["name"] == "StackedRanges")
    wave = next(t for t in view["tracks"] if t["uuid"] == stacked["parent"])
    wave["parent"] = next(t["uuid"] for t in view["tracks"] if t["name"] == "Block 1" and t["uuid"] != wave["parent"])


def _stretch_envelope(view):
    view["slices"][-1]["end"] += 5


@pytest.mark.parametrize("breakage, message", [
    (_shift_recorded, "is missing"),
    (_drop_instant, "recorded instant 'argmax.store'"),
    (_move_wave, "the map names"),
    (_stretch_envelope, "Stage Breakdown 'argmax.pending'"),
])
def test_broken_view_fails_validate(flydsl_path, tmp_path, capsys, breakage, message):
    records = write_records(tmp_path, flydsl_path)
    out = tmp_path / "rank1_view.pftrace.gz"
    assert view_mod.main([str(records), "--out", str(out)]) == 0
    trace = view_mod.load_flydsl(flydsl_path)
    rec = view_mod.load_records(records)
    view, _ = view_mod.regroup(trace.build_timeline(rec["records"], rec["names"]), rec)
    breakage(view)
    out.write_bytes(gzip.compress(trace.encode_pftrace(view)))
    capsys.readouterr()
    assert view_mod.main(["--validate", str(out)]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert any(message in line for line in lines), lines


def test_read_pftrace_needs_no_flydsl(flydsl_path, tmp_path):
    records = write_records(tmp_path, flydsl_path)
    out = tmp_path / "rank1_view.pftrace.gz"
    view_mod.main([str(records), "--out", str(out)])
    code = ("import sys; sys.modules['flydsl'] = None; import l3_ktrace_view as v; "
            "t = v.read_pftrace(sys.argv[1]); print(len(t['tracks']), len(t['events']))")
    run = subprocess.run([sys.executable, "-c", code, str(out)], capture_output=True, text=True,
                         env={"PYTHONPATH": str(view_mod.__file__).rsplit("/", 1)[0]}, check=True)
    t = view_mod.read_pftrace(str(out))
    assert run.stdout.split() == [str(len(t["tracks"])), str(len(t["events"]))]


def test_load_flydsl_drops_an_imported_flydsl(flydsl_path, tmp_path):
    first = view_mod.load_flydsl(flydsl_path)
    (tmp_path / "flydsl").mkdir()
    (tmp_path / "flydsl" / "__init__.py").write_text("STUB = True\n")
    sys.path.insert(0, str(tmp_path))
    for name in [m for m in sys.modules if m.split(".")[0] == "flydsl"]:
        del sys.modules[name]
    import flydsl
    assert flydsl.STUB
    # The real package again, in the same process, after the stub: its extension is not imported twice.
    trace = view_mod.load_flydsl(flydsl_path)
    assert trace is first and trace.__file__.startswith(flydsl_path)
    assert not hasattr(sys.modules["flydsl"], "STUB")

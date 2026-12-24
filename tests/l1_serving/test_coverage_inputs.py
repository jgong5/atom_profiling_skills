"""Saved collector evidence determines coverage with no live process access."""

import json
from pathlib import Path

import pytest
from hostview import coverage
from hostview.runsrc import RUN_SCHEMA, SkillRun


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def run(tmp_path):
    root = tmp_path / "recording" / "host"
    _json(root / "run.json", {
        "schema": RUN_SCHEMA, "created_utc": "2026-12-23T00:00:00Z",
        "nodes": [{"name": "P", "host": "h", "tag": "P"}],
        "record": {"austin": "/opt/austin"},
    })
    directory = root / "nodes" / "P"
    _json(directory / "collector.json", {
        "status": "stopped", "config": {"austin": "/opt/austin"},
        "counters": {"austin_started": 0}, "procs": {},
    })
    (directory / "procs.jsonl").write_text("")
    return root


def _doc(run, **changes):
    path = run / "nodes" / "P" / "collector.json"
    _json(path, json.loads(path.read_text()) | changes)


def _input(run):
    return coverage.collector_inputs(SkillRun(run))["P"]


def _rows(run, rows):
    (run / "nodes" / "P" / "procs.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows))


def _vi(n):
    data = [n & 0x3F | (0x80 if n >> 6 else 0)]
    n >>= 6
    while n:
        data.append(n & 0x7F | (0x80 if n >> 7 else 0))
        n >>= 7
    return bytes(data)


def _mojo(run, count, *, tail=b""):
    from hostview.sampling import mojo

    path = run / "nodes" / "P" / "samples" / "5.mojo"
    path.parent.mkdir(exist_ok=True)
    data = b"MOJ" + _vi(3)
    for _ in range(count):
        data += bytes([mojo.STACK]) + _vi(5) + _vi(0) + b"MainThread\0"
        data += bytes([mojo.METRIC_TIME]) + _vi(1000)
    data += bytes([mojo.METADATA]) + b"duration\0" + str(count * 1000).encode() + b"\0"
    path.write_bytes(data + tail)
    _rows(run, [{"pid": 5, "mojo": "samples/5.mojo"}])
    return path


def _drain_file(run, *, records=1):
    import drain

    path = run / "nodes" / "P" / "spans" / "spans-h-5-100.bin"
    path.parent.mkdir(exist_ok=True)
    ring = bytearray(drain.BASE)
    meta = b'{"role":"model_worker"}'
    drain.HDR.pack_into(ring, 0, drain.HDR_MAGIC, 1, 5, drain.REC.size, 1024,
                       100, 200, 100, len(meta))
    ring[drain.HDR.size:drain.HDR.size + len(meta)] = meta
    with path.open("wb") as stream:
        good = drain.write_header(stream.fileno(), ring, drain.write_block(stream.fileno()))
        if records:
            data = drain.REC.pack(123, 5, 1, 1, 0) * records
            drain.write_records(stream.fileno(), ring, 0, records, [(0, data)], good)
    _rows(run, [{"pid": 5, "drain": "spans/" + path.name}])
    return path


def test_configured_binary_and_started_counter_do_not_prove_samples(run):
    _doc(run, counters={"austin_started": 8})
    d = _input(run)
    assert d["samples"] == 0 and d["category"] == "empty"
    assert "zero complete samples" in d["stacks"]
    assert not SkillRun(run).coverage()["stacks P"].startswith("present")
    instant = coverage.instants({"stacks P": d["stacks"]})[0]
    assert instant["key"] == "M-AUS" and instant["measured"] is False


def test_unconfigured_austin_is_separate_from_a_failed_installation(run):
    manifest = json.loads((run / "run.json").read_text())
    manifest["record"]["austin"] = ""
    _json(run / "run.json", manifest)
    _doc(run, config={"austin": None}, sched={"austin_disabled": "missing: [None, None]"})
    d = _input(run)
    assert d["category"] == "not_configured"
    assert d["stacks"] == "not measured: no stack samples (austin not configured)"
    _doc(run, config={"austin": "/missing/austin"}, sched={"austin_disabled": "missing binary"})
    d = _input(run)
    assert d["category"] == "failed" and "missing binary" in d["stacks"]


def test_manifest_explains_intentional_span_mode_disable(run):
    manifest = json.loads((run / "run.json").read_text())
    status = "not measured: no stack samples (austin off: it runs in span mode only)"
    manifest["austin"] = {"P": status}
    _json(run / "run.json", manifest)
    _doc(run, config={"austin": None}, sched={"austin_disabled": "missing: [None, None]"})
    assert _input(run)["stacks"] == status
    assert _input(run)["category"] == "disabled"


@pytest.mark.parametrize("count", [0, 1, 4])
def test_complete_mojo_samples_determine_coverage(run, count):
    _mojo(run, count)
    d = _input(run)
    assert d["samples"] == count
    assert d["stacks"].startswith("present") is bool(count)
    assert (d["category"] == "measured") is bool(count)


def test_index_reads_and_header_bytes_are_not_samples(run):
    import struct

    path = _mojo(run, 0)
    Path(str(path) + ".idx").write_bytes(b'{}\n' + struct.pack("<QQ", path.stat().st_size, 100))
    assert _input(run)["samples"] == 0
    assert _input(run)["category"] == "empty"


def test_sample_rewrite_invalidates_cached_count(run):
    _mojo(run, 0)
    assert _input(run)["samples"] == 0
    _mojo(run, 2)
    assert _input(run)["samples"] == 2


@pytest.mark.parametrize("payload", [b"wrong-format", b"MOJ\x03\x00"])
def test_invalid_or_truncated_mojo_is_not_measured(run, payload):
    path = _mojo(run, 0)
    path.write_bytes(payload)
    d = _input(run)
    assert d["samples"] == 0 and d["category"] == "failed"
    assert not d["stacks"].startswith("present")


def test_failed_sampler_reason_is_retained(run):
    _doc(run, procs={"5": {"austin": {"status": "failed (no samples)"}}},
         errors=[{"error": "austin wrote no samples"}])
    d = _input(run)
    assert d["category"] == "failed"
    assert d["process_sampler_status"] == {"5": "failed (no samples)"}
    assert d["collector_errors"] == [{"error": "austin wrote no samples"}]


@pytest.mark.parametrize("payload", [None, "{broken", "[]"])
def test_missing_or_invalid_collector_is_unavailable(run, payload):
    path = run / "nodes" / "P" / "collector.json"
    if payload is None:
        path.unlink()
    else:
        path.write_text(payload)
    d = _input(run)
    assert d["category"] == "unavailable"
    assert "collector.json unreadable" in d["collector_problem"]
    assert not d["stacks"].startswith("present")


def test_positive_span_records_and_a_header_without_records(run):
    _drain_file(run, records=0)
    assert _input(run)["drain_records"] == 0
    assert _input(run)["span_files"].startswith("not measured")
    _drain_file(run, records=2)
    d = _input(run)
    assert d["drain_records"] == 2 and d["span_files"].startswith("present")


def test_skipped_old_process_files_cannot_satisfy_span_coverage(run):
    path = _drain_file(run, records=2)
    skipped = {path.name: "no such process", "spans-h-7-80.bin": "pid reused: started at tick 100"}
    _doc(run, skipped=skipped, awaiting_header=["spans-h-8-90.bin"])
    d = _input(run)
    assert d["drain_records"] == 0 and d["skipped"] == skipped
    assert "2 files skipped" in d["span_files"] and "awaiting a header" in d["span_files"]
    text = coverage.render(coverage.audit(run))
    assert "no such process" in text and "pid reused" in text


def test_missing_recorded_span_file_and_torn_process_row_are_visible(run):
    path = _drain_file(run)
    path.unlink()
    procs = run / "nodes" / "P" / "procs.jsonl"
    procs.write_text(procs.read_text() + '{"pid":')
    d = _input(run)
    assert d["drain_records"] == 0
    assert "1 recorded drain files unreadable" in d["span_files"]
    assert "line 2 unreadable" in d["process_record_errors"][0]


def test_unlisted_old_sample_file_does_not_satisfy_current_process_coverage(run):
    _mojo(run, 2)
    _rows(run, [{"pid": 6, "mojo": None}])
    assert _input(run)["samples"] == 0


def test_cli_reports_provenance_and_trace_scope_without_native_claims(run, capsys):
    assert coverage.main([str(run.parent), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["schema"] == "atom.sysprof.coverage/1"
    assert report["generated_utc"]
    assert all(len(digest) == 64 for digest in report["source_sha256"].values())
    assert "pftrace container" in report["trace_scope"]
    assert "Device kernel timelines and native call traces require their own recorded sources" in report["trace_scope"]
    assert report["collectors"]["P"]["samples"] == 0
    assert not any("native" in name for name in report["coverage"])
    assert coverage.main([str(run)]) == 0
    assert "Collection coverage" in capsys.readouterr().out

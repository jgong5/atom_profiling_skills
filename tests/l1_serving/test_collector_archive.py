# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Verified external drains survive a real collector, tar transfer and span export."""

import argparse
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import atom_sysprof_collector as collector
import atom_sysprof_spans as spans
import drain
import harness_fixture as hf
import pytest
from hostview.export.nodedir import NodeDir

RUNTIME = Path(__file__).resolve().parents[2] / "skills" / "l1-serving" / "runtime"


@contextlib.contextmanager
def writer(directory):
    pid = os.getpid()
    life = int(Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()[19])
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / drain.drain_name("h1", pid, life)
    meta = json.dumps({"role": "model_worker", "rank": 2, "title": "ATOM::TP2",
                       "targets": [{"fid": 1, "label": "archive.test"}]}).encode()
    ring = bytearray(drain.BASE)
    mono, real = time.monotonic_ns(), time.time_ns()
    drain.HDR.pack_into(ring, 0, drain.HDR_MAGIC, 1, pid, drain.REC.size, 1024, mono, real,
                        time.clock_gettime_ns(time.CLOCK_BOOTTIME), len(meta))
    ring[drain.HDR.size:drain.HDR.size + len(meta)] = meta
    drain.THR.pack_into(ring, drain.THR_OFF + drain.THR.size, pid, 1, b"MainThread")
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
    good = drain.write_header(fd, ring, drain.write_block(fd))
    seq = 0

    def append():
        nonlocal seq, good
        body = b"".join(drain.REC.pack(mono + (seq + k + 1) * 1_000_000, seq + k, 1, kind, 1)
                        for k, kind in enumerate((spans.ENTER, spans.EXIT)))
        good = drain.write_records(fd, ring, seq, seq + 2, [(seq, body)], good)
        seq += 2

    append()
    try:
        yield path, fd, append, real
    finally:
        os.close(fd)


@contextlib.contextmanager
def local_collector(tmp_path, source):
    out = tmp_path / "host" / "nodes" / "P"
    out.mkdir(parents=True)
    a = argparse.Namespace(out=str(out), spans_dir=str(source), host="h1", rates="", proc="/proc",
                           austin=None, tap=None, cpu_period=1.0, max_austin=0, duration=0,
                           stop_file=None, stop_timeout=5, title_prefix=None)
    c = collector.Collector(a)
    c._open_outputs()
    try:
        yield c, out
    finally:
        for p in c.active.values():
            p.close()
        for fd in c.drain_fds.values():
            os.close(fd)
        c.procs_f.close()
        c.events_f.close()


def pack_and_read(remote, local):
    argv = [sys.executable, "-I", str(RUNTIME / "atom_sysprof_agent.py"), "--run", str(remote), "pack", "nodes/P"]
    result = subprocess.run(argv, capture_output=True, timeout=30, check=False)
    assert result.returncode == 0, result.stderr
    with tarfile.open(fileobj=io.BytesIO(result.stdout), mode="r|*") as archive:
        archive.extractall(local, filter="data")
    shutil.rmtree(remote)
    return NodeDir(str(local / "nodes" / "P"))


@pytest.mark.parametrize("location", ["external", "internal", "replaced_external"])
def test_pack_unpack_export_preserves_verified_spans(tmp_path, location):
    pytest.importorskip("perfetto")
    from hostview.export.process import NodeCtx, SampleSink, write_process
    from hostview.trace.writer import TraceWriter
    from trace_canon import decoded

    remote = tmp_path / "remote" / "host"
    node = remote / "nodes" / "P"
    source = node / "spans" if location == "internal" else tmp_path / "sysprof_spans" / "P"
    process = None
    with writer(source) as (path, fd, append, epoch):
        try:
            process = subprocess.Popen(
                [sys.executable, "-I", str(RUNTIME / "atom_sysprof_collector.py"), "--out", str(node),
                 "--spans-dir", str(source), "--host", "h1", "--stop-file", str(node / "STOP"),
                 "--stop-timeout", "5"], stderr=subprocess.PIPE, text=True)
            procs = node / "procs.jsonl"
            hf.wait_for(lambda: procs.exists() and procs.stat().st_size, "a verified span writer", process, 30)
            append()  # records produced after discovery must survive the final snapshot
            expected = os.pread(fd, os.fstat(fd).st_size, 0)
            if location == "replaced_external":
                path.unlink()
                path.write_bytes(b"unrelated data must never enter the archive")
            (node / "STOP").touch()
            assert process.wait(timeout=30) == 0, process.communicate()[1]
        finally:
            if process is not None and process.poll() is None:
                process.kill()
                process.wait(timeout=10)
        row = json.loads(procs.read_text())
        assert row["drain"] == f"spans/{path.name}"
        assert ".." not in Path(row["drain"]).parts
        summary = json.loads((node / "collector.json").read_text())
        if location == "internal":
            assert summary["drain_archive"] == {}
            assert (node / row["drain"]).stat().st_ino == os.fstat(fd).st_ino
        else:
            saved = summary["drain_archive"][str(os.getpid())]
            assert (saved["status"], saved["bytes"]) == ("saved", len(expected))
            assert (node / row["drain"]).stat().st_ino != os.fstat(fd).st_ino
        node_dir = pack_and_read(remote, tmp_path / "local")
    if source.exists():
        shutil.rmtree(source)
    records = node_dir.procs()
    assert len(records) == 1
    rec = records[str(os.getpid())]
    assert Path(rec.spans).read_bytes() == expected
    result = spans.decode(rec.spans)
    assert (len(result["slices"]), result["stats"]["records"]) == (2, 4)
    assert result["stats"]["error"] is None and result["stats"]["lost_total"] == 0
    trace = str(tmp_path / "archive.pftrace")
    problems = []
    with TraceWriter(trace) as w:
        proc = w.process(rec.pid, "archived worker")
        notes = write_process(w, NodeCtx(0, "P"), rec, rec.pid, proc,
                              (epoch - 1_000_000, epoch + 1_000_000_000), SampleSink(w), problems)
    exported = [event for events in decoded(trace).values() for event in events
                if event[0] == "S" and event[3] == "archive.test"]
    assert len(exported) == 2
    assert problems == [] and any("2 slices" in note for note in notes)


@pytest.mark.parametrize("kind", ["symlink", "fifo", "not_held", "bad_header"])
def test_unverified_external_files_are_never_copied(tmp_path, kind):
    source = tmp_path / "sysprof_spans" / "P"
    with writer(source) as (path, fd, _append, _epoch), local_collector(tmp_path, source) as (c, out):
        if kind == "symlink":
            target = source / "secret"
            path.rename(target)
            path.symlink_to(target)
        elif kind == "fifo":
            path.unlink()
            os.mkfifo(path)
        elif kind == "not_held":
            data = path.read_bytes()
            path.unlink()
            path.write_bytes(data)
            # The collector runs in this test process. Its own newly opened fd
            # must be excluded from the simulated writer's /proc view.
            proc = tmp_path / "writer-proc" / str(os.getpid())
            (proc / "fd").mkdir(parents=True)
            (proc / "stat").symlink_to(f"/proc/{os.getpid()}/stat")
            (proc / "fd" / "writer").symlink_to(f"/proc/{os.getpid()}/fd/{fd}")
            c.a.proc = str(proc.parent)
        else:
            os.pwrite(fd, b"invalid!", 0)
        c.discover(time.time(), time.monotonic())
        c.archive_drains(time.monotonic() + 5)
        assert c.procs == {} and c.drain_archive == {} and c.skipped
        assert not (out / "spans").exists()
        node = pack_and_read(out.parents[1], tmp_path / "local")
        assert node.procs() == {}


@pytest.mark.parametrize("failure", ["deadline", "destination_symlink", "source_truncated", "read_error"])
def test_archive_failures_are_explicit_and_publish_no_partial_file(tmp_path, monkeypatch, failure):
    source = tmp_path / "sysprof_spans" / "P"
    with writer(source) as (path, fd, _append, _epoch), local_collector(tmp_path, source) as (c, out):
        c.discover(time.time(), time.monotonic())
        assert len(c.procs) == len(c.drain_fds) == 1
        deadline = time.monotonic() + 5
        if failure == "deadline":
            deadline = 0
        elif failure == "destination_symlink":
            target = tmp_path / "forbidden"
            target.mkdir()
            (out / "spans").symlink_to(target, target_is_directory=True)
        elif failure == "source_truncated":
            read = os.pread

            def truncated(src, size, offset):
                os.ftruncate(fd, 0)
                return read(src, size, offset)

            monkeypatch.setattr(collector.os, "pread", truncated)
        else:
            def failed_read(*_args):
                raise OSError("synthetic read failure")

            monkeypatch.setattr(collector.os, "pread", failed_read)
        c.archive_drains(deadline)
        c.snapshot(final=True)
        item = c.drain_archive[str(os.getpid())]
        assert item["status"] == "failed" and item["error"]
        assert c.errors[-1]["what"].startswith("span archive failed")
        assert c.drain_fds == {}
        assert not (out / "spans" / path.name).exists()
        assert not list((out / "spans").glob(".*.tmp"))
        if failure == "destination_symlink":
            assert list(target.iterdir()) == []
        node = pack_and_read(out.parents[1], tmp_path / "local")
        assert node.procs()[str(os.getpid())].spans is None
        assert node.collector()["drain_archive"][str(os.getpid())]["status"] == "failed"

"""CPU transport checks using actual agent subprocesses and gzip archives."""

import gzip
import io
import os
import subprocess
import sys
import tarfile

import pytest

from hostview.harness import transport


def test_pack_compresses_before_crossing_transport(tmp_path):
    far = tmp_path / "far"
    (far / "runtime").mkdir(parents=True)
    for source in transport.RUNTIME.glob("*.py"):
        (far / "runtime" / source.name).write_bytes(source.read_bytes())
    (far / "points").mkdir()
    data = b'{"counter":123456,"metric":"request_tokens"}\n' * 25000
    (far / "points" / "metrics.jsonl").write_bytes(data)
    (far / "points" / "link").symlink_to("metrics.jsonl")
    wire = tmp_path / "wire.gz"
    relay = (
        "import pathlib,subprocess,sys\n"
        "r=subprocess.run(sys.argv[2:],capture_output=True)\n"
        "pathlib.Path(sys.argv[1]).write_bytes(r.stdout)\n"
        "sys.stdout.buffer.write(r.stdout)\n"
        "sys.stderr.buffer.write(r.stderr)\n"
        "sys.exit(r.returncode)\n"
    )
    where = transport.Where("cpu", [sys.executable, "-c", relay, str(wire)], sys.executable, str(far))
    result = where.pack(["points"], tmp_path / "dest", timeout=10)
    assert result["ok"] and result["files"] == 1 and result["bytes"] == len(data)
    assert result["skipped"] == ["points/link"]
    assert wire.read_bytes()[:2] == b"\x1f\x8b"
    assert wire.stat().st_size < len(data) / 20
    assert (tmp_path / "dest/points/metrics.jsonl").read_bytes() == data
    assert not (tmp_path / "dest/points/link").exists()


@pytest.mark.parametrize("failure", ["truncated", "destination"])
def test_pack_failure_reaps_transport_and_reports_agent_error(tmp_path, monkeypatch, failure):
    buffer = io.BytesIO()
    payload = os.urandom(512 * 1024)
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        member = tarfile.TarInfo("points/file.bin")
        member.size = len(payload)
        archive.addfile(member, io.BytesIO(payload))
    compressed = gzip.compress(buffer.getvalue())
    wire = tmp_path / "wire.gz"
    wire.write_bytes(compressed[:len(compressed) // 2] if failure == "truncated" else compressed)
    emitter = (
        "import pathlib,sys,time\n"
        "sys.stdout.buffer.write(pathlib.Path(sys.argv[1]).read_bytes())\n"
        "sys.stdout.buffer.flush()\n"
        "sys.stdout.close()\n"
    )
    processes = []
    original = subprocess.Popen

    def track(*args, **kwargs):
        process = original(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(transport.subprocess, "Popen", track)
    if failure == "destination":
        def full_disk(*args, **kwargs):
            raise OSError("simulated destination full")
        monkeypatch.setattr(tarfile.TarFile, "extractall", full_disk)
    where = transport.Where("cpu", [sys.executable, "-c", emitter, str(wire)], sys.executable, str(tmp_path))
    with pytest.raises(transport.AgentError, match="cpu: pack:"):
        where.pack(["points"], tmp_path / "dest", timeout=10)
    assert len(processes) == 1 and processes[0].poll() is not None

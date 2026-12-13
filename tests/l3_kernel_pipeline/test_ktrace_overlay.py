"""The KTRACE capture overlay, loaded by a real child interpreter with stub flydsl and torch packages."""

import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

OVERLAY = Path(__file__).resolve().parents[2] / "skills" / "l3-kernel-pipeline" / "ktrace_overlay"

KTRACE = '''
import json, os

def _log(*ev):
    with open(os.environ["STUB_LOG"], "a") as f:
        f.write(json.dumps(ev) + "\\n")

class Capture:
    def __init__(self, kernel, *, blocks=None, out_dir=None):
        _log("capture", kernel, blocks, out_dir)
        self._records = self._names = None

    def __enter__(self):
        _log("enter")
        if os.environ.get("STUB_RAISE") == "enter":
            raise RuntimeError("no ktrace backend")
        return self

    def __exit__(self, *exc):
        _log("exit")
        if os.environ.get("STUB_RAISE") == "exit":
            raise RuntimeError("ktrace buffer overflow: set FLYDSL_KTRACE_BUFFER_BYTES>=1048576")
        self._records = json.loads(os.environ.get("STUB_RECORDS", "[]"))
        self._names = {"mainloop": 1}
        return False

    def launches(self):
        return [{"queue_id": 1, "dispatch_id": 7, "launch_id": 1}]

    def export(self):
        _log("export")

def capture(kernel="kernel", *, blocks=None, out_dir=None):
    return Capture(kernel, blocks=blocks, out_dir=out_dir)
'''

CHAIN_BACK = '''
import importlib.machinery, importlib.util, os, sys
_me = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.machinery.PathFinder.find_spec(
    "sitecustomize", [p for p in sys.path if os.path.abspath(p or os.curdir) != _me])
_spec.loader.exec_module(importlib.util.module_from_spec(_spec))
'''

RECORDS = [{"kind": 1, "slot": 0, "ts": 100, "queue_id": 1, "dispatch_id": 7},
           {"kind": 2, "slot": 0, "ts": 250, "queue_id": 1, "dispatch_id": 7}]


@pytest.fixture
def child(tmp_path):
    stubs = tmp_path / "stubs"
    (stubs / "flydsl" / "expr").mkdir(parents=True)
    (stubs / "flydsl" / "__init__.py").write_text('__version__ = "9.9.9"\n')
    (stubs / "flydsl" / "expr" / "__init__.py").write_text("")
    (stubs / "flydsl" / "expr" / "ktrace.py").write_text(KTRACE)
    (stubs / "torch").mkdir()
    (stubs / "torch" / "__init__.py").write_text(
        "import types\ncuda = types.SimpleNamespace(current_device=lambda: 3)\n")
    log = tmp_path / "log.jsonl"
    nxt, image = tmp_path / "next", tmp_path / "image"
    for d in (nxt, image):
        d.mkdir()
        (d / "sitecustomize.py").write_text(f"with open({str(log)!r}, 'a') as f:\n    f.write('[\"{d.name}\"]\\n')\n")
    with (nxt / "sitecustomize.py").open("a") as f:  # a site hook that skips only its own dir, so it chains back
        f.write(CHAIN_BACK)
    dump = tmp_path / "dump"

    def run(dump_dir=dump, **env):
        e = {k: v for k, v in os.environ.items() if not k.startswith(("FLYDSL_", "PYTHON"))}
        e.update(PYTHONPATH=os.pathsep.join(map(str, [OVERLAY, stubs, nxt, image])), STUB_LOG=str(log), **env)
        if dump_dir:
            e["FLYDSL_KTRACE_DUMP_DIR"] = str(dump_dir)
        p = subprocess.run([sys.executable, "-c", "import os; print('alive', os.getpid())"], env=e,
                           capture_output=True, text=True, timeout=60, check=False)
        assert p.returncode == 0 and p.stdout.startswith("alive"), p.stderr
        events = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        files = sorted(f.name for f in dump.iterdir()) if dump.exists() else []
        return int(p.stdout.split()[1]), events, files, p.stderr

    run.dump = dump
    return run


def test_a_traced_process_captures_once_writes_its_records_at_exit_and_runs_each_next_hook_once(child):
    pid, events, files, _ = child(STUB_RECORDS=json.dumps(RECORDS))
    assert events == [["capture", f"ktrace_{pid}", None, None], ["enter"], ["next"], ["image"], ["exit"], ["export"]]
    assert files == [f"ktrace_{pid}.json.gz"]
    doc = json.loads(gzip.decompress((child.dump / files[0]).read_bytes()))
    assert doc == {"pid": pid, "device": 3,
                   "flydsl": {"path": str(child.dump.parent / "stubs"), "version": "9.9.9"},
                   "names": {"mainloop": 1}, "launches": [{"queue_id": 1, "dispatch_id": 7, "launch_id": 1}],
                   "records": RECORDS}


def test_a_process_with_no_records_writes_nothing(child):
    _, events, files, _ = child()
    assert events[-1] == ["exit"] and ["export"] not in events
    assert files == []


@pytest.mark.parametrize("where", ["enter", "exit"])
def test_an_exception_writes_the_error_file_and_the_process_runs_on(child, where):
    pid, events, files, _ = child(STUB_RAISE=where, STUB_RECORDS=json.dumps(RECORDS))
    assert ["next"] in events and ["export"] not in events
    assert files == [f"ktrace_{pid}.error"]
    msg = (child.dump / files[0]).read_text()
    assert ("no ktrace backend" if where == "enter" else "FLYDSL_KTRACE_BUFFER_BYTES>=1048576") in msg


def test_without_a_dump_directory_the_process_is_not_traced(child):
    _, events, files, err = child(dump_dir=None)
    assert events == [["next"], ["image"]] and files == []
    assert [line for line in err.splitlines() if "[ktrace]" in line] == [
        "[ktrace] FLYDSL_KTRACE_DUMP_DIR is not set: this process is not traced"]


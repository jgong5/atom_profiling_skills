# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""export-run turns the collector's runq_ns into 'run-queue wait ms/s' per thread and, summed over the
threads, per process, so atom_proc_cpu has a run queue for armed processes without a node sampler.

Runs the package in a subprocess: the tests' interpreter may have ATOM's own `atom` imported."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "skills" / "l1-serving"
THREADS = """\
# clk_tck=100
epoch,tid,comm,ticks,cpu_ns,runq_ns,slices
1000.000,4242,main,0,0,0,0
1000.000,4243,worker,0,0,0,0
1000.000,4244,idle,0,0,0,0
1000.000,4245,statonly,0,,,
1001.000,4242,main,50,500000000,100000000,10
1001.000,4243,worker,10,100000000,20000000,5
1001.000,4245,statonly,5,,,
1002.000,4242,main,100,1000000000,150000000,20
1002.000,4243,worker,20,200000000,20000000,6
1003.000,4242,main,150,1500000000,150000000,30
1003.000,4244,idle,0,0,0,0
"""
PROC = "# clk_tck=100\nepoch,ticks,threads,rss_kb\n1000.000,0,4,1000\n1001.000,60,4,1000\n1002.000,110,4,1000\n" \
       "1003.000,160,4,1000\n"


def sysprof(*args, cwd):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (str(SRC), os.environ.get("PYTHONPATH")) if p))
    p = subprocess.run([sys.executable, "-m", "hostview", *args], cwd=cwd, env=env, capture_output=True,
                       text=True, timeout=300, check=False)
    assert p.returncode == 0, p.stdout + p.stderr
    return p.stdout


@pytest.fixture
def trace(tmp_path):
    if importlib.util.find_spec("perfetto") is None:
        pytest.skip("perfetto package not found (PYTHONPATH)")
    tp = os.environ.get("ATOM_SYSPROF_TP_BIN")
    if not tp or not os.access(tp, os.X_OK):
        pytest.skip("trace_processor_shell not found (ATOM_SYSPROF_TP_BIN)")
    nd = tmp_path / "run" / "sysprof" / "hostA"
    (nd / "threads").mkdir(parents=True)
    (nd / "proc").mkdir()
    rec = {"pid": 4242, "ppid": 1, "role": "engine_core", "title": "ATOM::EngineCore", "host": "hostA",
           "first_seen": 999.0, "key": "4242", "start_ticks": 12345, "threads_csv": "threads/4242.csv",
           "proc_csv": "proc/4242.csv"}
    (nd / "procs.jsonl").write_text(json.dumps(rec) + "\n")
    (nd / "collector.json").write_text(json.dumps({"status": "stopped"}))
    (nd / "threads" / "4242.csv").write_text(THREADS)
    (nd / "proc" / "4242.csv").write_text(PROC)
    out = tmp_path / "run.pftrace"
    notes = sysprof("export-run", str(tmp_path / "run"), "-o", str(out), "--window-from", "1000", "--window-to",
                    "1003", "--agg-jobs", "1", cwd=tmp_path)
    return out, notes, tmp_path


def query(trace, sql):
    out, _notes, cwd = trace
    return json.loads(sysprof("query", str(out), sql, "--include", "atom.cpu", "--json", cwd=cwd))


def test_thread_and_process_run_queue(trace):
    _out, notes, _cwd = trace
    assert "run-queue wait counters for 2 threads, summed on 'run-queue wait ms/s'" in notes
    rows = query(trace, "SELECT t.name AS thread, c.ts / 1000000000 AS s, c.value FROM counter c "
                        "JOIN thread_counter_track tr ON c.track_id = tr.id JOIN thread t USING (utid) "
                        "WHERE tr.name = 'run-queue wait ms/s' ORDER BY t.name, c.ts")
    got = [(r["thread"], r["s"], r["value"]) for r in rows]
    # per thread: the wait over each pair of its rows; an idle thread and a stat-only one get no track
    assert got == [("main", 1000, 100.0), ("main", 1001, 50.0), ("main", 1002, 0.0),
                   ("worker", 1000, 20.0), ("worker", 1001, 0.0)]
    rows = query(trace, "SELECT c.ts / 1000000000 AS s, c.value FROM counter c JOIN process_counter_track tr "
                        "ON c.track_id = tr.id WHERE tr.name = 'run-queue wait ms/s' ORDER BY c.ts")
    assert [(r["s"], r["value"]) for r in rows] == [(1000, 120.0), (1001, 50.0), (1002, 0.0)]
    (cpu,) = query(trace, "SELECT runq_ms_per_s, cores_mean, threads_max FROM atom_proc_cpu")
    assert cpu["runq_ms_per_s"] == pytest.approx(170 / 3, rel=1e-6)  # (120 + 50 + 0) / 3 s of window
    assert cpu["cores_mean"] == pytest.approx(1.6 / 3, rel=1e-6)
    assert cpu["threads_max"] == 4

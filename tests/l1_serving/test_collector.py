# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""runtime/atom_sysprof_collector.py run from an installed runtime dir: it arms the writer of a drain file and stops
on its stop file."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

RUNTIME = Path(__file__).resolve().parents[2] / "skills" / "l1-serving" / "runtime"
sys.path.insert(0, str(RUNTIME))
import drain  # noqa: E402

import harness_fixture as hf  # noqa: E402


def test_collector_arms_the_drain_writer_and_stops_on_its_stop_file(tmp_path):
    rt = shutil.copytree(RUNTIME, tmp_path / "runtime", ignore=shutil.ignore_patterns("__pycache__"))
    nd, pid = tmp_path / "node", os.getpid()
    (nd / "spans").mkdir(parents=True)
    with open(f"/proc/{pid}/stat", "rb") as f:
        life = int(f.read().rsplit(b")", 1)[1].split()[19])
    meta = json.dumps({"role": "model_worker", "rank": 3, "title": "ATOM::TP3"}).encode()
    ring = bytearray(drain.BASE)
    drain.HDR.pack_into(ring, 0, drain.HDR_MAGIC, 1, pid, drain.REC.size, 1024, 0, 0,
                        time.clock_gettime_ns(time.CLOCK_BOOTTIME), len(meta))
    ring[drain.HDR.size : drain.HDR.size + len(meta)] = meta
    (nd / "spans" / "spans-h2-1-1.bin").write_bytes(b"")  # another host's
    fd = os.open(nd / "spans" / drain.drain_name("h1", pid, life), os.O_RDWR | os.O_CREAT)  # held: this is the writer
    p = None
    try:
        drain.write_header(fd, ring, drain.write_block(fd))
        p = subprocess.Popen([sys.executable, "-I", str(rt / "atom_sysprof_collector.py"), "--out", str(nd),
                              "--host", "h1", "--stop-file", str(nd / "STOP"), "--stop-timeout", "5"],
                             stderr=subprocess.PIPE, text=True)
        deadline = time.monotonic() + 30
        while not (nd / "procs.jsonl").exists() or not (nd / "procs.jsonl").stat().st_size:
            assert p.poll() is None, p.communicate()[1]
            assert time.monotonic() < deadline, "the collector armed nothing"
            time.sleep(0.2)
        (nd / "STOP").touch()
        assert p.wait(timeout=30) == 0, p.communicate()[1]
    finally:
        os.close(fd)
        if p is not None and p.poll() is None:
            p.kill()
    rec = json.loads((nd / "procs.jsonl").read_text())
    assert (rec["pid"], rec["role"], rec["rank"], rec["title"], rec["start_ticks"]) == (pid, "model_worker", 3, "ATOM::TP3",
                                                                                        life)
    cj = json.loads((nd / "collector.json").read_text())
    assert (cj["status"], cj["stop_reason"], cj["sched"]["nice"]) == ("stopped", "stop-file", 19)
    assert cj["skipped"] == {"spans-h2-1-1.bin": "not a drain file of host h1"}


def test_collector_samples_the_titled_processes_of_its_procfs(tmp_path):
    rt = shutil.copytree(RUNTIME, tmp_path / "runtime", ignore=shutil.ignore_patterns("__pycache__"))
    nd, prefix = tmp_path / "node", f"Collect{os.getpid()}"
    kids = [subprocess.Popen([f"{prefix}::TP{r}", "-c", "import time; time.sleep(120)"], executable=sys.executable)
            for r in (0, 1)]
    named = tmp_path / "named"  # a third titled by its comm alone, its command line plain python
    kids.append(subprocess.Popen([sys.executable, "-c", f"import pathlib, time; pathlib.Path('/proc/self/comm')"
                                  f".write_text('{prefix}::TP2'); pathlib.Path('{named}').touch(); time.sleep(120)"]))
    p = None
    try:  # its procfs holds TP0 and the comm-titled one: TP1, titled too, is another node's
        hf.wait_for(named.exists, "the comm title", kids[2], 30)
        p = subprocess.Popen([sys.executable, "-I", str(rt / "atom_sysprof_collector.py"), "--out", str(nd),
                              "--title-prefix", prefix, "--proc",
                              str(hf.proc_view(tmp_path / "proc", kids[0], kids[2])),
                              "--austin", str(hf.fake_austin(tmp_path / "austin")), "--tap", str(rt / "austin_tap.py"),
                              "--stop-file", str(nd / "STOP"), "--stop-timeout", "5"], stderr=subprocess.PIPE, text=True)
        mojo = nd / "samples" / f"{kids[0].pid}.mojo"
        hf.wait_for(lambda: mojo.exists() and mojo.stat().st_size > 64, "TP0's samples", p, 30)
        (nd / "STOP").touch()
        assert p.wait(timeout=30) == 0, p.communicate()[1]
    finally:
        for x in [*kids, p]:
            if x is not None and x.poll() is None:
                x.kill()
    recs = [json.loads(x) for x in (nd / "procs.jsonl").read_text().splitlines()]
    assert [(r["pid"], r["role"], r.get("rank"), r["mojo"], "drain" in r) for r in recs] == [
        (k.pid, "model_worker", r, f"samples/{k.pid}.mojo", False) for k, r in ((kids[0], 0), (kids[2], 2))]


def test_collector_skips_a_zombie_titled_by_its_comm(tmp_path):
    rt = shutil.copytree(RUNTIME, tmp_path / "runtime", ignore=shutil.ignore_patterns("__pycache__"))
    nd, prefix = tmp_path / "node", f"Zombie{os.getpid()}"
    live = subprocess.Popen([f"{prefix}::TP0", "-c", "import time; time.sleep(120)"], executable=sys.executable)
    zombie = subprocess.Popen([sys.executable, "-c", f"import pathlib; pathlib.Path('/proc/self/comm')"
                               f".write_text('{prefix}::TP1')"])  # exits; never reaped while the collector runs
    p = None
    try:
        os.waitid(os.P_PID, zombie.pid, os.WEXITED | os.WNOWAIT)  # a zombie now, its comm titled
        p = subprocess.Popen([sys.executable, "-I", str(rt / "atom_sysprof_collector.py"), "--out", str(nd),
                              "--title-prefix", prefix, "--proc", str(hf.proc_view(tmp_path / "proc", live, zombie)),
                              "--austin", str(hf.fake_austin(tmp_path / "austin")), "--tap", str(rt / "austin_tap.py"),
                              "--stop-file", str(nd / "STOP"), "--stop-timeout", "5"], stderr=subprocess.PIPE, text=True)
        procs = nd / "procs.jsonl"
        hf.wait_for(lambda: procs.exists() and procs.stat().st_size, "TP0's row", p, 30)
        (nd / "STOP").touch()  # the titled scan is one pass, done before the collector reads its stop file
        assert p.wait(timeout=30) == 0, p.communicate()[1]
    finally:
        for x in (live, zombie, p):
            if x is not None and x.poll() is None:
                x.kill()
    recs = [json.loads(x) for x in procs.read_text().splitlines()]
    assert [(r["pid"], r.get("rank")) for r in recs] == [(live.pid, 0)]

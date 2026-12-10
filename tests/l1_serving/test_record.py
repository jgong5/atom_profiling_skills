# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`hostview record` in the background over a stub ATOM server and the user's fake AIPerf, through an ssh stand-in
with a skewed clock: it refuses without consent, exits by itself once the phase is recorded and packed, and leaves the
run dir's host/ layout with the clock taken at both ends."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import harness_fixture as hf

SRC = Path(__file__).resolve().parents[2] / "skills" / "l1-serving"
SKEW_US = 2000


def rj(p: Path) -> dict:
    return json.loads(p.read_text())


def test_record_in_the_background_writes_the_host_layout(tmp_path):
    t = hf.tools(tmp_path / "tools")
    port = hf.free_port()
    slog = tmp_path / "srv.log"
    srv = hf.start_server(hf.atom_tree(tmp_path / "atomtree"), port, slog)
    run, adir = tmp_path / "run", tmp_path / "run" / "inputs" / "aiperf"
    d = hf.fast(t, gate={"confirm": "ask"}, nodes=[{"name": "N0", "host": "A"}],
                hosts=[{"name": "A", "exec": hf.ssh(t, skew_ns=SKEW_US * 1000),
                        "sysfs": str(hf.fake_gpus(tmp_path / "gpus"))}],
                servers=[{"name": "srv", "role": "standalone", "url": f"http://127.0.0.1:{port}", "log": str(slog)}])
    spec = hf.write(tmp_path / "spec.toml", d)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(SRC), os.environ.get("PYTHONPATH")])))
    record = [sys.executable, "-m", "hostview", "record", str(run), "--spec", str(spec), "--aiperf-dir", str(adir)]
    rec = aiperf = None
    try:
        r = subprocess.run(record, env=env, capture_output=True, text=True, timeout=60, check=False)
        assert r.returncode == 3 and "--confirm" in r.stderr and not run.exists()  # no consent: nothing created
        rec = subprocess.Popen([*record, "--confirm", "--wait-s", "120", "--growth-s", "0.5"], env=env,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        state, end = run / "host" / "state.json", time.monotonic() + 120
        while not (state.exists() and "aiperf_started" in rj(state)):  # the recorder waits for the user's AIPerf
            assert rec.poll() is None and time.monotonic() < end, "the recorder never waited for AIPerf"
            time.sleep(0.1)
        aiperf = subprocess.Popen([*t["aiperf"], "profile", "--url", f"http://127.0.0.1:{port}", "--concurrency", "4",
                                   "--benchmark-duration", "2", "--output-artifact-dir", str(adir)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert rec.wait(timeout=240) == 0, (run / "host" / "record.log").read_text()  # it ends by itself
        assert aiperf.wait(timeout=60) == 0
    finally:
        hf.stop(srv)
        for p in (rec, aiperf):
            if p is not None and p.poll() is None:
                p.kill()
                p.wait()
    host = run / "host"
    assert {"run.json", "state.json", "record.log", "spec.toml", "runtime", "agent", "hosts", "launch", "logs",
            "nodes", "telemetry", "aiperf"} <= {p.name for p in host.iterdir()}
    assert not [p for p in run.rglob("*") if p.name in ("points", "sweep.json", "sysprof-point.json")]
    assert (host / "hosts/A.json").exists() and rj(host / "launch/srv.json")["argv"]
    assert "Scheduled prefill" in (host / "logs/srv.log").read_text()  # the server log over the phase
    assert rj(host / "nodes/N0/collector.json")["status"] == "stopped"
    assert (host / "telemetry/scrape.jsonl.gz").exists() and (host / "aiperf/profile_export.jsonl").exists()
    m = rj(host / "run.json")
    assert (m["run"], m["status"], rj(host / "state.json")["phase"]) == ("run", "done", "done")
    (a,) = m["hosts"]
    for end in ("start", "end"):  # the ssh stand-in's skew, measured at both ends
        c = a["clock"][end]
        assert c["method"] == "exec" and abs(c["offset_us"] - SKEW_US) <= c["uncertainty_us"] + 1, (end, c)
    assert sorted(i["kind"] for i in m["intrusions"]) == ["collection", "install"]
    (c,) = [i for i in m["intrusions"] if i["kind"] == "collection"]
    assert c["what"] == ("hosts A: node sampler; /metrics scraper; collectors on N0 over the profiling phase; "
                         "spans off") and c["start_us"] < c["end_us"]

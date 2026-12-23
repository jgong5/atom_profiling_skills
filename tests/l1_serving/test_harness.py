# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The recorder: the spec, plan and gate and the AIPerf phase lines as units; then recordings over fake ATOM servers
and the user's fake AIPerf through an ssh stand-in, on a fake sysfs, 'hostview analyze' writing card.md and
verdict.md, and 'hostview stop' tearing a recording down."""

import ast
import json
import os
import signal
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path
from types import SimpleNamespace

import harness_fixture as hf
import pytest
from hostview.runsrc import PHASE, SkillRun

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "skills" / "l1-serving"


@pytest.fixture
def H():
    import types

    from hostview import cli, record
    from hostview.harness import spec

    return types.SimpleNamespace(cli=cli, record=record, spec=spec)


@pytest.fixture
def env(tmp_path):
    t = hf.tools(tmp_path / "tools")
    tree = hf.atom_tree(tmp_path / "atomtree")
    return {"t": t, "tree": tree, "runs": tmp_path / "runs", "tmp": tmp_path}


def hostview(*args) -> tuple[int, str]:
    """`python -m hostview ...` in a child (its own signals, the skill on PYTHONPATH)."""
    e = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(SRC), os.environ.get("PYTHONPATH")])))
    r = subprocess.run([sys.executable, "-m", "hostview", *map(str, args)], capture_output=True,
                       text=True, env=e, timeout=480, check=False)
    return r.returncode, r.stdout + r.stderr


def rj(p: Path) -> dict:
    return json.loads(p.read_text())


# -- units ---------------------------------------------------------------------------------------------------------
def test_spec_refuses_unknown_keys_and_the_removed_modes(H, env):
    d = hf.fast(env["t"], servers=[{"name": "s", "role": "aggregated", "url": "http://h:1"}])
    good = H.spec.parse(tomllib.loads(H.spec.dump(d)))
    assert good["servers"][0]["role"] == "standalone" and good["nodes"] == [
        {"name": "local", "host": "local", "exec": [], "python": "python3"}]
    assert H.spec.parse(tomllib.loads(H.spec.dump(good))) == good  # dump reads back to the same spec
    bad = dict(d, run={**d["run"], "mode": "attach", "dir": "runs"}, record={**d["record"], "bogus": 1},
               servers=[{**d["servers"][0], "launch": ["python3"]}])
    with pytest.raises(H.spec.SpecError) as e:
        H.spec.parse({**tomllib.loads(H.spec.dump(bad)), "sweep": {"concurrency": [2]}})
    text = str(e.value)
    assert "[run] unknown key 'mode'" in text and "[record] unknown key 'bogus'" in text
    assert "[run] unknown key 'dir'" in text  # the run dir is record's argument
    assert "unknown table or key 'sweep'" in text and "[[server]] s: unknown key 'launch'" in text
    with pytest.raises(H.spec.SpecError, match="needs authority"):
        H.spec.parse({**tomllib.loads(H.spec.dump(d)), "gate": {"confirm": "given"}})
    s = H.spec.resolve(good, "runs/r1", "/base")
    assert s["hosts"][0]["run_dir"] == s["nodes"][0]["run_dir"] == "/base/runs/r1"
    own = dict(d, hosts=[{"name": "local", "exec": [], "run_dir": "/base/D"}])  # D holds the place's recordings
    own = H.spec.parse(tomllib.loads(H.spec.dump(own)))
    for run_dir, base, want in (("r1", "/base", "/base/D/r1"), ("r2", "/base", "/base/D/r2"),
                                (".", "/base/r1", "/base/D/r1")):
        s = H.spec.resolve(own, run_dir, base)
        assert s["hosts"][0]["run_dir"] == s["nodes"][0]["run_dir"] == want, run_dir


def test_a_derived_node_takes_its_host_s_procfs_and_sysfs(H, env, tmp_path):
    host = {"name": "A", "exec": [], "procfs": "/fake/proc", "sysfs": "/fake/sys"}

    def discover(**kw) -> dict[str, list[str]]:
        spec = H.spec.resolve(H.spec.parse(tomllib.loads(H.spec.dump(hf.fast(env["t"], hosts=[host], **kw)))), "r",
                              tmp_path)
        return {n: w.argv("discover") for n, w in H.record.Driver(spec, tmp_path / "r" / "host").nodes.items()}

    argv = discover()["A"]
    assert argv[argv.index("--proc") + 1] == "/fake/proc" and argv[argv.index("--sys") + 1] == "/fake/sys"
    listed = discover(nodes=[{"name": "c", "host": "A"}])["c"]  # a listed node keeps only the keys it sets
    assert "--proc" not in listed and "--sys" not in listed


def test_native_client_targets_stay_separate_from_master_and_atom(H, env, tmp_path):
    from atom_sysprof_metrics import load_targets

    services = [{"name": "store", "kind": "mooncake", "metrics": "http://h:9003/metrics"},
                *({"name": f"client{rank}", "kind": "mooncake_client", "metrics": f"http://h:{19300 + rank}/metrics"}
                  for rank in range(2))]
    d = hf.fast(env["t"], record={"mooncake": True}, services=services,
                servers=[{"name": "p", "role": "prefill", "url": "http://h:8000"}])
    spec = H.spec.resolve(H.spec.parse(tomllib.loads(H.spec.dump(d))), "native", tmp_path)
    driver = H.record.Driver(spec, tmp_path / "native" / "host")
    driver.create("given", "the harness test")
    targets = load_targets(driver.targets())
    assert set(targets) == {"p", "store", "client0", "client1"}
    assert targets["p"]["kind"] == "atom" and targets["store"]["kind"] == "mooncake"
    for rank in range(2):
        assert targets[f"client{rank}"] == {
            "url": f"http://h:{19300 + rank}/metrics", "kind": "mooncake_client",
            "node": "local", "host": "local", "role": "mooncake_client"}
    assert H.spec.parse(tomllib.loads(H.spec.dump(spec)))["services"] == spec["services"]
    services[1]["kind"] = "mooncake_clinet"
    with pytest.raises(H.spec.SpecError, match="unsupported metrics kind"):
        H.spec.parse(tomllib.loads(H.spec.dump(d)))


def test_plan_reads_the_spec_alone_and_the_gate_exits_3(H, env, capsys):
    reached = env["tmp"] / "reached"  # the host's prefix leaves it on any command run there
    d = hf.fast(env["t"], gate={"confirm": "ask"}, load={"url": "http://h:1"},
                hosts=[{"name": "A", "exec": ["sh", "-c", f"touch {reached}"]}], nodes=[{"name": "N0", "host": "A"}],
                servers=[{"name": "a", "role": "prefill", "url": "http://h:1"},
                         {"name": "b", "role": "decode", "url": "http://h:2"}])
    path = hf.write(env["tmp"] / "spec.toml", d)
    assert H.cli.main(["plan", str(path)]) == 3
    out = capsys.readouterr().out
    assert "gate: not confirmed" in out and "collector on node N0" in out and not reached.exists()
    assert H.cli.main(["record", str(env["runs"] / "r"), "--spec", str(path)]) == 3  # no consent: nothing created
    assert not env["runs"].exists() and "needs the user's consent (--confirm)" in capsys.readouterr().err
    d["gate"] = {"confirm": "given", "authority": "the task said so"}
    assert H.cli.main(["plan", hf.write(path, d).as_posix()]) == 0
    assert "gate: confirmed by the task: the task said so" in capsys.readouterr().out


def test_the_watch_reads_the_profiling_phase_lines(H):
    w = H.record.Watch()
    w.feed(1.0, "2026-01-01 00:00:01.000 - PhaseRunner - NOTICE - Phase warmup (warmup) started | x\n")
    assert w.started is None
    w.feed(2.0, "2026-01-01 00:00:02.000 - PhaseRunner - NOTICE - Phase profiling (profiling) started | x\n")
    assert w.started == 2.0 and w.completed is None
    w.feed(30.0, "2026-01-01 00:00:30.000 - PhaseRunner - NOTICE - Phase profiling (profiling) complete | "
                 "completed=1,200, cancelled=3, errors=0 | elapsed=1.0s\n")
    assert w.completed == {"phase": "profiling", "kind": "profiling", "completed": 1200, "cancelled": 3, "errors": 0}
    assert w.completed_at == 30.0


# -- whole runs ----------------------------------------------------------------------------------------------------
def hook_env(H, capsys, spans_root: Path, node: str) -> dict:
    """`profile env`'s exports as a dict."""
    import shlex

    assert H.cli.main(["env", "--node", node, "--spans-root", str(spans_root)]) == 0
    out = {}
    for line in capsys.readouterr().out.splitlines():
        if line.startswith("export "):
            for kv in shlex.split(line[7:].split("   #")[0]):
                k, _, v = kv.partition("=")
                out[k] = v.replace("${PYTHONPATH:+:$PYTHONPATH}", "")
    return out


def users_aiperf(t: dict, port: int, out: Path, runs: Path, *, wait_for_scrapes: bool = False
                 ) -> tuple[threading.Thread, list]:
    """Run the user's fake AIPerf once the recorder has taken its log marks.

    C=4 runs for at least two seconds. A decode-analysis test can also wait for
    three in-window counter scrapes. Return the thread and its exit-code list.
    """
    rc = []

    def go():
        end = time.time() + 120
        while not ((st := next(runs.glob("*/host/state.json"), None)) and "aiperf_started" in rj(st)):
            if time.time() > end:
                return
            time.sleep(0.1)
        extra = ["--wait-for-scrapes", str(st.parent / "telemetry" / "scrape.jsonl")] if wait_for_scrapes else []
        rc.append(subprocess.run([*t["aiperf"], "profile", "--url", f"http://127.0.0.1:{port}", "--concurrency", "4",
                                  "--benchmark-duration", "2", "--output-artifact-dir", str(out), *extra],
                                 capture_output=True, timeout=60, check=False).returncode)

    th = threading.Thread(target=go, daemon=True)
    th.start()
    return th, rc


@pytest.mark.parametrize(("samples", "ready"), [
    ([], False),
    ([(9, 1), (11, 2), (12, 3)], False),
    ([(11, 1), (12, 2)], False),
    ([(11, 1), (12, 1), (13, 1)], False),
    ([(11, 1), (12, 2), (13, 3)], True),
])
def test_fake_load_waits_for_in_window_counter_samples(tmp_path, samples, ready):
    # Exercise the exact helper embedded in the subprocess fixture.
    fn = next(n for n in ast.parse(hf.AIPERF).body if isinstance(n, ast.FunctionDef) and n.name == "scrapes_ready")
    path = tmp_path / "scrape.jsonl"
    rows = [{"t": t, "target": "srv0", "m": {'atom:decode_batch_size_count{dp_rank="0"}': v}}
            for t, v in samples]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"incomplete":')
    scope = {"json": json, "a": SimpleNamespace(wait_for_scrapes=str(path), scrape_target="srv0"),
             "p0": 10_000_000_000}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "fake-aiperf", "exec"), scope)  # noqa: S102
    assert scope["scrapes_ready"]() is ready


def test_record_through_ssh_then_analyze(H, env, capsys, tp_bin, monkeypatch):
    from hostview.harness import transport

    t, tree, runs = env["t"], env["tree"], env["runs"]
    hook = hook_env(H, capsys, env["tmp"] / "spans", "N0")
    assert hook["ATOM_SYSPROF_SPANS"] == "1" and hook["ATOM_SYSPROF_SPANS_DIR"] == str(env["tmp"] / "spans" / "N0")
    p0, p1 = hf.free_port(), hf.free_port()
    log0, log1 = env["tmp"] / "s0.log", env["tmp"] / "s1.log"
    s0 = hf.start_server(tree, p0, log0, env=hook)
    s1 = hf.start_server(tree, p1, log1)
    fake = hf.roots(env["tmp"] / "host", s0, s1)
    try:
        # The fake workload waits for three increasing counter scrapes. A fixed
        # two-second phase can end before SCHED_IDLE supplies a full interval.
        d = hf.fast(t, record={"scrape_interval_s": 0.5},
                    hosts=[{"name": "A", "exec": hf.ssh(t, skew_ns=3_000_000), **fake}],
                    nodes=[{"name": "N0", "host": "A", **fake}],
                    servers=[{"name": "srv0", "role": "standalone", "url": f"http://127.0.0.1:{p0}"},
                             {"name": "srv1", "role": "standalone", "url": f"http://127.0.0.1:{p1}",
                              "log_exec": ["cat", str(log1)]}],
                    load={"url": f"http://127.0.0.1:{p0}"})
        spec = hf.write(env["tmp"] / "observe.toml", d)
        assert H.cli.main(["plan", str(spec)]) == 0  # confirm = given: no gate exit
        assert "gate: confirmed by the task" in capsys.readouterr().out
        init = env["tmp"] / "init.toml"
        monkeypatch.setattr(H.cli, "Where", lambda *a: transport.Where(*a, **fake))
        assert H.cli.main(["init", "--discover", "local", "-o", str(init)]) == 0
        assert "analysis: perfetto" in capsys.readouterr().out
        drafted = {x["url"]: x for x in tomllib.loads(init.read_text())["server"]}
        assert drafted[f"http://127.0.0.1:{p0}"]["log"] == str(log0)
        assert drafted[f"http://127.0.0.1:{p1}"]["role"] == "standalone"
        adir = env["tmp"] / "aiperf"
        aiperf, aiperf_rc = users_aiperf(t, p0, adir, runs, wait_for_scrapes=True)
        rc = H.cli.main(["record", str(runs / "r"), "--spec", str(spec), "--aiperf-dir", str(adir), "--wait-s", "120",
                         "--growth-s", "0.5"])
        out = capsys.readouterr().out
        assert rc == 0, out
        assert "[ok] srv0 hook: armed" in out and "hook not armed on srv1" in out and "[ok] srv0 Python" in out
        assert "[ok] host A Python" in out and "[ok] srv0 log: fd 1 -> " + str(log0) in out
        assert "[ok] GPU telemetry A: 2 GPUs readable: 0000:05:00.0, 0000:15:00.0" in out
        assert "[ok] srv0 GPUs: 1 (tp 1 x pp 1 x dp 1; running process argv)" in out and "[ok] GPUs: 2 in all" in out
        assert "disk N0: " + hook["ATOM_SYSPROF_SPANS_DIR"] in out
        aiperf.join(60)
        assert aiperf_rc == [0]
        run = runs / "r" / "host"
        m = rj(run / "run.json")
        assert (m["schema"], m["mode"], m["status"]) == ("atom.sysprof.run/1", "observe", "done")
        (a,) = m["hosts"]
        assert abs(a["clock"]["start"]["offset_us"] - 3000) <= a["clock"]["start"]["uncertainty_us"] + 1
        assert a["clock"]["end"]["method"] == "exec" and (run / "hosts" / "A.json").exists()
        (n,) = m["nodes"]
        assert (n["tag"], n["gpu_source"], n["spans_dir"]) == ("S0", "host-all", hook["ATOM_SYSPROF_SPANS_DIR"])
        assert {s["name"]: s["log"]["kind"] for s in m["servers"]} == {"srv0": "fd1", "srv1": "log_exec"}
        snap = rj(run / "launch" / "srv0.json")
        assert snap["env"]["ATOM_SYSPROF_SPANS"] == "1" and "--server-port" in snap["argv"]
        assert isinstance(snap["log_clock"]["gmtoff"], int) and snap["atom_root"]["sha"] == hf.SHA
        assert "ATOM_SYSPROF_SPANS" not in rj(run / "launch" / "srv1.json")["env"]
        assert (run / "inputs/atom/interactivity.py").exists()
        pj = SkillRun(run).point(PHASE)
        assert (pj["conc"], pj["errors"], pj["gpus"], pj["status"]) == (4, 0, 2, "ok") and pj["tok_s"] > 0
        sl = pj["log_slices"]
        assert sl["srv0"]["kind"] == "fd1" and sl["srv0"]["bytes"] > 0 and sl["srv1"]["kind"] == "log_exec"
        assert "Scheduled prefill batch" in (run / "logs/srv0.log").read_text()
        assert pj["events"] is not None and pj["events_status"] == "present"
        tel = run / "telemetry"
        assert (tel / "scrape.jsonl.gz").exists() and set(rj(tel / "targets.json")) == {"srv0", "srv1"}
        assert rj(tel / "sampler-A.json")["gpus"] == ["0000:05:00.0", "0000:15:00.0"]  # the fake sysfs's
        assert (tel / "sched-A.csv").exists() and rj(run / "nodes/N0/collector.json")["status"] == "stopped"
        assert sorted(i["kind"] for i in m["intrusions"]) == ["collection", "install"]
        (c,) = [i for i in m["intrusions"] if i["kind"] == "collection"]
        assert c["what"] == ("hosts A: node sampler; /metrics scraper; collectors on N0 over the profiling phase; "
                             "spans on (srv0)")
        assert H.cli.main(["status", str(runs / "r")]) == 0 and ": done; phase done" in capsys.readouterr().out
    finally:
        hf.stop(s0)
        hf.stop(s1)
    assert H.cli.main(["analyze", str(runs / "r")]) == 0, capsys.readouterr().out
    art = runs / "r" / "artifacts" / "host"
    assert rj(art / "analysis.json")["status"] == "ok"
    card, verdict = (art / "card.md").read_text(), (art / "verdict.md").read_text()
    assert card.startswith("# Bottleneck card") and "not measured" in card
    assert "not measured" in verdict or "not judged" in verdict
    crit = {(c["id"], c["scope"]): c for c in rj(art / "verdict.json")["criteria"]}
    assert crit[("S7", "client")]["pass"] is True  # every server log read ('present') leaves no gap
    hand_off = "not applicable: aggregated server: no P/D hand-off"
    assert crit[("S3", "window")]["note"] == crit[("S4", "pd-send")]["note"] == hand_off
    assert "(atom-root: " in crit[("S9", "decode spare seats")]["note"]  # seats from the servers' own tree
    na = "not applicable: no prefill server in the deployment"  # aggregated: the producer's spans rows too
    assert crit[("P5", "producer")]["note"] == crit[("P10", "producer")]["note"] == na
    assert f"| compute-bound rate A | not applicable | {na} |" in card
    assert "| tracepoints | M-PR | not measured: needs atom.utils.tracepoints (ROCm/ATOM#4348 (open))" in card
    # two servers on node S0-A: each its own launch facts and decode views, keyed per server
    vj = rj(art / "verdict.json")
    assert "spans_status" in vj["storeload"]  # the verdict reads the spans from its one trace
    assert any(n.startswith("engine tracepoints (") and "ROCm/ATOM#4348 (open)" in n for n in vj["notes"])
    assert {k: x["name"] for k, x in vj["launch_facts"].items()} == {"S0-A/srv0": "srv0", "S0-A/srv1": "srv1"}
    assert "S0-A/srv0" in {d["node"] for d in vj["decode"]} <= {"S0-A/srv0", "S0-A/srv1"}
    d0 = next(d for d in vj["decode"] if d["node"] == "S0-A/srv0")
    assert d0["busy_pct"] is None and d0["busy_why"].startswith("not measured: S0-A runs several servers")
    assert str(crit[("S8", "nodes")]["value"]).endswith("/1 with gpuclk")  # one node, not one per server key
    assert not [x for x in ("kit", "re-import", "camp" + "aign") if x in card.lower() or x in verdict.lower()]
    assert (runs / "r" / "artifacts" / "l1_timeline.pftrace.gz").stat().st_size > 0
    host = rj(art / "host.json")
    assert (host["trace"], host["card"], host["verdict"]["path"]) == (
        "artifacts/l1_timeline.pftrace.gz", "artifacts/host/card.md", "artifacts/host/verdict.md")
    # srv0's env arms the hook, but the fake server is no catalog target: no drain file, so no spans
    assert (host["spans"], host["tp_state"], host["records_lost"]) == (False, None, None)
    assert {"input": "hook srv1", "status": "not measured: srv1 not launched with the sysprof hook env"} in host["missing"]
    assert [(c["host"], c["method"]) for c in host["clocks"]] == [("A", "exec")]
    assert not (run / "findings.md").exists()  # L1's findings carry the host block


def test_record_without_a_shared_fs_installs_and_packs(H, env, capsys, tmp_path):
    t, tree, runs = env["t"], env["tree"], env["runs"]
    port = hf.free_port()
    slog = tmp_path / "srv.log"
    srv = hf.start_server(tree, port, slog)
    far = tmp_path / "far"  # holds the place's recordings: this one goes to far/r
    (far / "host/nodes/N0").mkdir(parents=True)
    (far / "host/nodes/N0/old.txt").write_text("an earlier recording's\n")
    fake = hf.roots(tmp_path / "host", srv)
    try:
        d = hf.fast(t, run={"shared_fs": False},
                    hosts=[{"name": "A", "exec": hf.ssh(t), "run_dir": str(far), **fake}],
                    nodes=[{"name": "N0", "host": "A", **fake}],
                    servers=[{"name": "srv", "role": "standalone", "url": f"http://127.0.0.1:{port}",
                              "log": str(slog)}])
        spec = hf.write(tmp_path / "o.toml", d)
        aiperf, _ = users_aiperf(t, port, far / "r/host/aiperf", runs)  # record's default AIPerf dir on the load node
        rc = H.cli.main(["record", str(runs / "r"), "--spec", str(spec), "--wait-s", "120"])
        out = capsys.readouterr().out
        aiperf.join(60)
    finally:
        hf.stop(srv)
    assert rc == 0, out
    run = runs / "r" / "host"
    assert (run / "nodes/N0").is_dir() and not (run / "nodes/N0/old.txt").exists()  # nothing of the earlier one
    assert f"[note] disk N0: {far}/r/host: " in out  # its own place dir
    assert "spans growth not measured" in out  # no spans dir: free space alone
    m = rj(run / "run.json")
    assert m["status"] == "done" and any(i["kind"] == "install" for i in m["intrusions"])
    place = far / "r" / "host"
    assert (place / "runtime/atom_sysprof_agent.py").exists() and (place / "runtime/sitecustomize.py").exists()
    pj = SkillRun(run).point(PHASE)
    assert (pj["status"], pj["conc"], pj["conc_source"].startswith("profile_export_aiperf.json")) == ("ok", 4, True)
    assert (run / "aiperf/profile_export.jsonl").exists()  # packed back from the far side
    assert (run / "nodes/N0/collector.json").exists() and (run / "telemetry/sched-A.csv").exists()
    assert "Scheduled prefill" in (run / "logs/srv.log").read_text()
    cov = SkillRun(run).coverage(PHASE)
    assert cov["hook srv"] == "not measured: srv not launched with the sysprof hook env"
    assert cov["log srv"] == "present" and cov["stacks N0"] == "not measured: no stack samples (austin not configured)"


def test_without_a_shared_fs_the_load_node_s_own_place_packs_its_scrape_and_node_samples(H, env, capsys, tmp_path):
    t, runs = env["t"], env["runs"]
    port = hf.free_port()
    slog = tmp_path / "srv.log"
    srv = hf.start_server(env["tree"], port, slog)
    fake = hf.roots(tmp_path / "host", srv)
    near = tmp_path / "near"  # the load node's run dir, not its host's: the scraper and its sampler write there
    try:
        d = hf.fast(t, run={"shared_fs": False}, record={"node_telemetry": "container"},
                    hosts=[{"name": "A", "exec": hf.ssh(t), "run_dir": str(tmp_path / "far"), **fake}],
                    nodes=[{"name": "N0", "host": "A", "run_dir": str(near), **fake}],
                    servers=[{"name": "srv", "role": "standalone", "url": f"http://127.0.0.1:{port}",
                              "log": str(slog)}])
        aiperf, _ = users_aiperf(t, port, near / "r/host/aiperf", runs)
        rc = H.cli.main(["record", str(runs / "r"), "--spec", str(hf.write(tmp_path / "o.toml", d)),
                         "--wait-s", "120"])
        out = capsys.readouterr().out
        aiperf.join(60)
    finally:
        hf.stop(srv)
    assert rc == 0, out
    assert (near / "r/host/telemetry/targets.json").exists()  # written on the node's place, not the host's
    tel = runs / "r/host/telemetry"
    assert (tel / "targets.json").exists() and (tel / "scrape.jsonl.gz").exists()
    assert (tel / "sched-A.csv").exists()  # the node sampler's, in container mode


def test_pack_reads_both_pipes_so_a_one_page_pipe_cannot_stall_it(tmp_path):
    from hostview.harness import transport

    far = tmp_path / "far"
    (far / "runtime").mkdir(parents=True)
    for p in transport.RUNTIME.glob("*.py"):  # the agent imports its siblings
        (far / "runtime" / p.name).write_bytes(p.read_bytes())
    # a size whose archive the reading side finishes 8 KiB before the agent has written its end padding
    (far / "points" / "C4").mkdir(parents=True)
    (far / "points" / "C4" / "f.bin").write_bytes(os.urandom(8192))
    shrink = ("import fcntl, os, sys\n"
              "fcntl.fcntl(1, fcntl.F_SETPIPE_SZ, 4096)\n"  # the size Linux gives a user over pipe-user-pages-soft
              "if sys.argv[1] == 'noisy':\n"
              "    sys.stderr.buffer.write(b'x' * 200_000 + b'\\n')\n"  # stderr fills while stdout is read
              "    sys.stderr.flush()\n"
              "os.execv(sys.argv[2], sys.argv[2:])\n")
    for case in ("quiet", "noisy"):
        w = transport.Where("A", [sys.executable, "-c", shrink, case], sys.executable, str(far))
        out = w.pack(["points"], tmp_path / case, timeout=20.0)
        assert (out["ok"], out["files"]) == (True, 1), case
        assert (tmp_path / case / "points/C4/f.bin").read_bytes() == (far / "points/C4/f.bin").read_bytes()


def test_install_gives_up_on_a_place_that_never_answers(tmp_path):
    from hostview.harness import transport

    w = transport.Where("A", [sys.executable, "-c", "import time; time.sleep(30)"], sys.executable, str(tmp_path))
    t0 = time.monotonic()
    with pytest.raises(transport.AgentError, match="timed out after 1"):
        w.install([transport.RUNTIME / transport.AGENT], timeout=1)
    assert time.monotonic() - t0 < 10


def test_the_pre_check_refuses_a_role_mismatch_before_any_observer(H, env, capsys, tmp_path):
    port = hf.free_port()
    srv = hf.start_server(env["tree"], port, tmp_path / "srv.log",
                          kv=json.dumps({"kv_connector": "mooncake", "kv_role": "kv_consumer"}))
    try:
        fake = hf.roots(tmp_path / "host", srv)
        d = hf.fast(env["t"], hosts=[{"name": "A", "exec": [], **fake}], nodes=[{"name": "A", "host": "A", **fake}],
                    servers=[{"name": "p", "role": "prefill", "url": f"http://127.0.0.1:{port}"}])
        assert H.cli.main(["record", str(env["runs"] / "r"), "--spec", str(hf.write(tmp_path / "c.toml", d))]) == 1
        assert "[REFUSED] p role: spec prefill, argv decode: refused" in capsys.readouterr().out
    finally:
        hf.stop(srv)
    m = rj(env["runs"] / "r" / "host" / "run.json")
    assert m["status"] == "stopped" and m["observers"] == [] and "pre-check refused: p role" in m["notes"][-1]


def test_stop_tears_a_recording_down(H, env, tmp_path):
    runs = env["runs"]
    fake = hf.roots(tmp_path / "host")  # no server: the procfs holds only self
    d = hf.fast(env["t"], hosts=[{"name": "A", "exec": [], **fake}], nodes=[{"name": "A", "host": "A", **fake}],
                record={"scrape": False})  # no server to scrape
    spec = hf.write(tmp_path / "d.toml", d)
    e = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(SRC), os.environ.get("PYTHONPATH")])))
    p = subprocess.Popen([sys.executable, "-m", "hostview", "record", str(runs / "r"), "--spec", str(spec)], env=e,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    run = runs / "r" / "host"
    try:
        end = time.time() + 120
        while not ((run / "state.json").exists() and rj(run / "state.json").get("phase") == "observe"):
            assert time.time() < end and p.poll() is None, "the recorder never reached its wait for AIPerf"
            time.sleep(0.2)
        rc, out = hostview("status", runs / "r")
        assert rc == 0 and "running; phase observe" in out and "alive" in out, out
        rc, out = hostview("stop", runs / "r")
        assert rc == 0 and "SIGTERM to the recorder" in out, out
        assert p.wait(timeout=60) == 143
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
    m = rj(run / "run.json")
    assert m["status"] == "terminated" and m["teardown"]["ended"] and rj(run / "state.json")["phase"] == "done"
    assert all(v["stopped"] for o in m["teardown"]["observers"].values() for k, v in o.items() if k != "sampler")


def test_the_recording_s_spec_copy_keeps_its_place_dirs(H, env, tmp_path):
    d = hf.fast(env["t"], hosts=[{"name": "A", "exec": [], "run_dir": str(tmp_path / "far")}])
    path = hf.write(tmp_path / "e.toml", d)
    root = env["runs"] / "r" / "host"
    H.record.Driver(H.spec.resolve(H.spec.load(path), env["runs"] / "r"), root, spec_path=str(path)).create("given", "")
    want = [str(tmp_path / "far" / "r" / "host")]  # host A and its node: one place
    assert [w.run_dir for w in H.cli._driver_for(root, None).places()] == want
    assert [w.run_dir for w in H.cli._driver_for(root, str(root / "spec.toml")).places()] == want
    path.unlink()  # stop and status --agents now rebuild the recorder from host/spec.toml
    assert [w.run_dir for w in H.cli._driver_for(root, None).places()] == want

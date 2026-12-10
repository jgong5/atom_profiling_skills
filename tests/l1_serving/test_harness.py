# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The profile harness: the spec, plan and gate, the stop rules and the watchdog as units; then whole runs on fake
ATOM servers and a fake AIPerf through ssh / docker stand-ins, in observe, attach and launch mode (a launcher with an
EXIT trap too), a driver killed and resumed, and 'profile analyze' writing card.md and verdict.md."""

import json
import os
import signal
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import pytest

import harness_fixture as hf

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "skills" / "l1-serving"


@pytest.fixture
def H():
    import types

    from hostview.harness import cli, driver, load, plan, rules, spec

    return types.SimpleNamespace(cli=cli, driver=driver, load=load, plan=plan, rules=rules, spec=spec)


@pytest.fixture
def env(tmp_path):
    t = hf.tools(tmp_path / "tools")
    tree = hf.atom_tree(tmp_path / "atomtree")
    return {"t": t, "tree": tree, "runs": tmp_path / "runs", "tmp": tmp_path}


def profile(*args) -> tuple[int, str]:
    """`python -m hostview profile ...` in a child (its own signals, the skill on PYTHONPATH)."""
    e = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(SRC), os.environ.get("PYTHONPATH")])))
    r = subprocess.run([sys.executable, "-m", "hostview", "profile", *map(str, args)], capture_output=True,
                       text=True, env=e, timeout=480, check=False)
    return r.returncode, r.stdout + r.stderr


def run_dir(runs: Path) -> Path:
    (d,) = sorted(runs.glob("sysprof-*"))
    return d


def rj(p: Path) -> dict:
    return json.loads(p.read_text())


def accept(run: Path) -> tuple[int, str]:
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "accept.py"), "sysprof", str(run)], capture_output=True,
                       text=True, timeout=120, check=False)
    return r.returncode, r.stdout


# -- units ---------------------------------------------------------------------------------------------------------
def test_spec_refuses_forced_flags_unknown_keys_and_a_weight_cache_shutdown(H, env):
    d = hf.fast("attach", env["runs"], env["t"], servers=[{"name": "s", "role": "aggregated", "url": "http://h:1"}])
    good = H.spec.parse(tomllib.loads(H.spec.dump(d)))
    assert good["servers"][0]["role"] == "standalone" and good["nodes"] == [
        {"name": "local", "host": "local", "exec": [], "python": "python3", "run_dir": d["run"]["dir"]}]
    assert H.spec.parse(tomllib.loads(H.spec.dump(good))) == good  # dump reads back to the same spec
    bad = dict(d, load={**d["load"], "args": ["--artifact-dir=/x", "--concurrency", "8", "--model", "m"],
                        "warmup": ["--benchmark-duration", "9"]},
               teardown={"weight_cache": "shutdown"}, record={**d["record"], "bogus": 1})
    with pytest.raises(H.spec.SpecError) as e:
        H.spec.parse(tomllib.loads(H.spec.dump(bad)))
    text = str(e.value)
    assert "[load] args: --artifact-dir=/x, --concurrency: set by the harness per point" in text
    assert "[load] warmup: --benchmark-duration" in text and "[record] unknown key 'bogus'" in text
    assert "weight_cache = 'shutdown': one of report (report only" in text
    with pytest.raises(H.spec.SpecError, match="needs authority"):
        H.spec.parse({**tomllib.loads(H.spec.dump(d)), "gate": {"confirm": "given"}})
    with pytest.raises(ValueError, match="--output-artifact-dir"):
        H.load.aiperf_argv({**good["load"], "args": ["--output-artifact-dir", "x"]}, 4, "/o")
    argv = H.load.aiperf_argv(good["load"], 4, "/r/points/C4/aiperf")
    assert argv[argv.index("--concurrency") + 1] == "4"
    assert argv[-2:] == ["--output-artifact-dir", "/r/points/C4/aiperf"]
    assert argv[argv.index("--slice-duration") + 1] == "1.0" and argv[2] == "profile"
    s = H.spec.resolve(good, "20260101T000000Z")
    assert s["run"]["dir"].endswith("sysprof-20260101T000000Z") and s["nodes"][0]["run_dir"] == s["run"]["dir"]


def test_plan_counts_gpus_once_per_server_and_the_gate_exits_3(H, env, capsys):
    m = "atom.entrypoints.openai_server"
    d = hf.fast("launch", env["runs"], env["t"], servers=[
        {"name": "a", "role": "prefill", "url": "http://h:1", "launch": ["python3", "-m", m, "-tp", "4", "-pp", "2",
                                                                         "-dp", "2"]},
        {"name": "b", "role": "decode", "url": "http://h:2", "launch": ["python3", "-m", m, "-tp", "8", "-dp", "8",
                                                                        "--enable-dp-attention"]},
        {"name": "c", "role": "decode", "part": [
            {"node": "local", "launch": ["python3", "-m", m, "-tp", "8", "-pp", "2"], "url": "http://h:3"},
            {"node": "local", "launch": ["python3", "-m", m, "-tp", "8", "-pp", "2", "--headless"]}]}],
        gate={"confirm": "ask"}, load={"url": "http://h:1"})
    spec = H.spec.parse(tomllib.loads(H.spec.dump(d)))
    rows = {r["server"]: r["gpus"] for r in H.plan.gpu_rows(spec)}
    assert rows == {"a": 16, "b": 8, "c": 16}
    path = hf.write(env["tmp"] / "spec.toml", d)
    assert H.cli.main(["plan", str(path), "--no-probe"]) == 3
    out = capsys.readouterr().out
    assert "GPUs: 40 in all" in out and "gate: not confirmed" in out and "AIPerf on node local" in out
    assert H.cli.main(["run", str(path)]) == 3 and not env["runs"].exists()  # nothing created before the gate
    d["gate"] = {"confirm": "given", "authority": "the task said so"}
    assert H.cli.main(["plan", hf.write(path, d).as_posix(), "--no-probe"]) == 0
    capsys.readouterr()
    assert H.cli.main(["plan", path.as_posix()]) == 0  # the disk probe: launch mode has no spans growth to read yet
    out = capsys.readouterr().out
    assert "spans growth not measured; " in out and "this run's need not measured (launch: no spans before" in out
    assert "needs about 0.0 GiB" not in out


def test_stop_rules_in_order_with_either_throughput_source(H):
    sw = {"max_error_rate": 0.10, "on_errors": "stop", "tpot_p90_limit_ms": 50.0, "min_gain": 0.03, "flat_points": 2}

    def pj(point, **kw):
        return {"point": point, "status": "ok", "completed": 90, "errors": 0, "tpot_p90_ms": 10.0, "tok_s": 100.0,
                "aiperf_total_tok_s": 90.0, **kw}

    st = {"source": "tok_s"}
    assert H.rules.judge(pj("C1", status="failed: AIPerf exit 1"), sw, st)["rule"] == "failed"
    v = H.rules.judge(pj("C1", errors=11), sw, {"source": "tok_s"})
    assert (v["stop"], v["rule"], v["reason"]) == (True, "errors", "C1: errors 10.9% > 10%")
    v = H.rules.judge(pj("C1", errors=11), {**sw, "on_errors": "continue"}, {"source": "tok_s"})
    assert not v["stop"] and "on_errors = continue" in v["notes"][0]
    assert H.rules.judge(pj("C1", tpot_p90_ms=51.0), sw, {"source": "tok_s"})["rule"] == "tpot"
    v = H.rules.judge(pj("C1", tpot_p90_ms=None, tok_s_source="not measured: x"), sw, {"source": "tok_s"})
    assert not v["stop"] and "TPOT rule not judged" in v["notes"][0]
    for src in ("tok_s", "aiperf_total_tok_s"):
        st = {"source": src}
        seq = [H.rules.judge(pj(f"C{i}", **{src: x}), sw, st) for i, x in enumerate((100.0, 102.0, 200.0, 205.0,
                                                                                     201.0))]
        assert [v["stop"] for v in seq] == [False, False, False, False, True], src
        assert seq[-1]["rule"] == "flat" and "best C2" in seq[-1]["reason"]
    v = H.rules.judge(pj("C1", tok_s=None), sw, {"source": "tok_s"})
    assert not v["stop"] and "flat rule not judged" in v["notes"][0]
    md = H.rules.render_md({"run": "r", "throughput_source": "tok_s", "rows": [H.rules.row(pj("C1", tok_s=None))],
                            "stop": {"rule": "errors", "reason": "x"}})
    assert "| C1 |" in md and "not measured" in md and "Stop: errors: x" in md


def test_watchdog_reads_phase_lines_the_abort_line_and_a_silent_log(H):
    w = H.load.Watch(0.0, idle_s=20.0, abort_grace_s=5.0, timeout_s=1000.0)
    w.feed(1.0, "2026-01-01 00:00:01.000 - PhaseRunner - NOTICE - Phase warmup (warmup) started | x\n", True)
    assert w.started is None
    w.feed(2.0, "2026-01-01 00:00:02.000 - PhaseRunner - NOTICE - Phase profiling (profiling) started | x\n", True)
    assert w.started == 2.0 and w.verdict(10.0) is None
    w.feed(3.0, "00:00:03.000 ERROR Run aborted: too many failed requests\n", True)
    assert w.verdict(7.0) is None and w.verdict(8.0).startswith("aborted (")
    w2 = H.load.Watch(0.0, idle_s=20.0, abort_grace_s=5.0, timeout_s=1000.0)
    w2.feed(5.0, "", True)
    assert w2.verdict(24.0) is None and w2.verdict(25.0) == "log idle 20 s (watchdog 20 s)"
    w2.feed(30.0, "2026-01-01 00:00:30.000 - PhaseRunner - NOTICE - Phase profiling (profiling) complete | "
                  "completed=1,200, cancelled=3, errors=0 | elapsed=1.0s\n", True)
    assert w2.completed == {"phase": "profiling", "kind": "profiling", "completed": 1200, "cancelled": 3, "errors": 0}
    assert H.load.Watch(0.0, 1e9, 1e9, 100.0).verdict(100.0) == "timeout 100 s"


def test_the_loop_stops_on_gate_check_budget_and_a_server_down(H, env, monkeypatch):
    def driver(name, **kw):
        d = hf.fast("attach", env["runs"] / name, env["t"], servers=[{"name": "s", "role": "standalone",
                                                                      "url": "http://127.0.0.1:9"}], **kw)
        spec = H.spec.resolve(H.spec.parse(tomllib.loads(H.spec.dump(d))), "20260101T000000Z")
        dr = H.driver.Driver(spec, Path(spec["run"]["dir"]))
        dr.create("given", "test")
        ran = []
        monkeypatch.setattr(dr, "run_point", lambda c: ran.append(c) or {"point": f"C{c}", "status": "ok",
                                                                         "completed": 9, "errors": 0, "conc": c,
                                                                         "aiperf_total_tok_s": 1.0 * c})
        monkeypatch.setattr(dr, "health", lambda: None)
        return dr, ran

    dr, ran = driver("gate", gate={"check": [hf.PY, "-c", "import sys; sys.exit(7)"]})
    dr.sweep_points()
    assert ran == [] and dr.sweep["stop"] == {"rule": "gate.check", "reason": "gate.check exit 7 before C2",
                                              "before": "C2", "after": None}
    dr, ran = driver("budget", gate={"max_hours": 0.01})
    dr.sweep_points()
    assert ran == [] and dr.sweep["stop"]["rule"] == "budget" and "C2 needs" in dr.sweep["stop"]["reason"]

    def down():
        raise H.driver.Stop("server down: s (health: connection refused)")

    dr, ran = driver("down")
    monkeypatch.setattr(dr, "health", down)
    dr.sweep_points()
    assert ran == [] and dr.sweep["stop"]["rule"] == "server down"
    dr, ran = driver("ok", sweep={"concurrency": [1, 2, 4]})
    dr.sweep_points()
    assert ran == [1, 2, 4] and dr.sweep["stop"]["rule"] is None and dr.sweep["best"]["point"] == "C4"
    assert "| C4 | 4 | ok |" in (dr.root / "sweep.md").read_text()


def test_a_refused_acquire_starts_nothing_and_releases_nothing(H, env, capsys, tmp_path):
    marks = tmp_path / "released"
    d = hf.fast("attach", env["runs"], env["t"], servers=[{"name": "s", "role": "standalone",
                                                           "url": "http://127.0.0.1:9"}],
                gate={"acquire": [hf.PY, "-c", "raise SystemExit(5)"],
                      "release": [hf.PY, "-c", f"open({str(marks)!r}, 'w')"]})
    assert H.cli.main(["run", str(hf.write(tmp_path / "a.toml", d))]) == 1
    run = run_dir(env["runs"])
    m = rj(run / "run.json")
    assert (m["status"], m["gate"]["acquire"]["rc"], m["observers"], m["intrusions"]) == ("stopped", 5, [], [])
    assert m["teardown"]["skipped"].startswith("nothing started") and not (run / "runtime").exists()
    assert m["gate"]["release"]["why"] == "gate.acquire failed: nothing to release" and not marks.exists()
    assert rj(run / "sweep.json")["stop"] == {"rule": "stopped", "reason": "gate.acquire exit 5: nothing started",
                                              "before": None, "after": None}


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


def test_attach_run_through_ssh_then_analyze(H, env, capsys, tp_bin):
    t, tree, runs = env["t"], env["tree"], env["runs"]
    hook = hook_env(H, capsys, env["tmp"] / "spans", "N0")
    assert hook["ATOM_SYSPROF_SPANS"] == "1" and hook["ATOM_SYSPROF_SPANS_DIR"] == str(env["tmp"] / "spans" / "N0")
    p0, p1 = hf.free_port(), hf.free_port()
    log0, log1 = env["tmp"] / "s0.log", env["tmp"] / "s1.log"
    s0 = hf.start_server(tree, p0, log0, env=hook)
    s1 = hf.start_server(tree, p1, log1)
    try:
        d = hf.fast("attach", runs, t, hosts=[{"name": "A", "exec": hf.ssh(t, skew_ns=3_000_000)}],
                    nodes=[{"name": "N0", "host": "A"}],
                    servers=[{"name": "srv0", "role": "standalone", "url": f"http://127.0.0.1:{p0}"},
                             {"name": "srv1", "role": "standalone", "url": f"http://127.0.0.1:{p1}",
                              "log_exec": ["cat", str(log1)]}],
                    load={"url": f"http://127.0.0.1:{p0}"})
        spec = hf.write(env["tmp"] / "attach.toml", d)
        assert H.cli.main(["check", str(spec)]) == 0
        out = capsys.readouterr().out
        assert "[ok] srv0 hook: armed" in out and "hook not armed on srv1" in out and "[ok] srv0 Python" in out
        assert "[ok] host A Python" in out and "[ok] srv0 log: fd 1 -> " + str(log0) in out
        assert H.cli.main(["plan", str(spec), "--growth-s", "0.5"]) == 0  # confirm = given: no gate exit
        out = capsys.readouterr().out
        assert "GPUs: 2 in all" in out and "running process argv" in out and "disk N0 at " + hook[
            "ATOM_SYSPROF_SPANS_DIR"] in out and "gate: confirmed by the task" in out
        init = env["tmp"] / "init.toml"
        assert H.cli.main(["init", "--discover", "local", "-o", str(init)]) == 0
        drafted = {x["url"]: x for x in tomllib.loads(init.read_text())["server"]}
        assert drafted[f"http://127.0.0.1:{p0}"]["log"] == str(log0)
        assert drafted[f"http://127.0.0.1:{p1}"]["role"] == "standalone"
        assert H.cli.main(["run", str(spec)]) == 0, capsys.readouterr().out
        run = run_dir(runs)
        m = rj(run / "run.json")
        assert (m["schema"], m["mode"], m["status"], m["throughput_source"]) == ("atom.sysprof.run/1", "attach", "done",
                                                                                 "tok_s")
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
        sw = rj(run / "sweep.json")
        assert [(r["point"], r["status"]) for r in sw["rows"]] == [("C2", "ok"), ("C4", "ok")]
        assert sw["stop"]["rule"] is None and sw["throughput_source"] == "tok_s"
        pj = rj(run / "points/C4/sysprof-point.json")
        assert (pj["conc"], pj["errors"], pj["gpus"], pj["status"]) == (4, 0, 2, "ok") and pj["tok_s"] > 0
        assert pj["aiperf_rc"] == 0 and pj["aiperf_argv"][pj["aiperf_argv"].index("--concurrency") + 1] == "4"
        sl = pj["log_slices"]
        assert sl["srv0"]["kind"] == "fd1" and sl["srv0"]["bytes"] > 0 and sl["srv1"]["kind"] == "log_exec"
        assert "Scheduled prefill batch" in (run / "points/C4/logs/srv0.log").read_text()
        assert pj["events"] is not None and pj["events_status"] == "present"
        tel = run / "telemetry"
        assert (tel / "scrape.jsonl.gz").exists() and set(rj(tel / "targets.json")) == {"srv0", "srv1"}
        assert (tel / "sched-A.csv").exists() and (tel / "sampler-A.json").exists()
        assert rj(run / "sysprof/N0/collector.json")["status"] == "stopped"
        assert {i["kind"] for i in m["intrusions"]} >= {"collection", "load"}
        assert (run / "spec.toml").exists() and (run / "sweep.md").exists()
        assert H.cli.main(["status", str(run)]) == 0 and "done (attach)" in capsys.readouterr().out
        # analysis: no memory cap here; --uncapped refused while an ATOM server runs on this host
        path = os.environ.get("PATH", "")
        os.environ["PATH"] = "/nonexistent"
        try:
            assert H.cli.main(["analyze", str(run), "--point", "C2"]) == 2
            assert "no systemd user scope for the memory cap" in capsys.readouterr().out
            assert H.cli.main(["analyze", str(run), "--point", "C2", "--uncapped"]) == 2
            assert "--uncapped refused: an ATOM server runs on this host" in capsys.readouterr().out
        finally:
            os.environ["PATH"] = path
    finally:
        hf.stop(s0)
        hf.stop(s1)
    os.environ["PATH"] = f"{t['bin']}:{path}"  # a systemd-run stand-in: the capped path
    try:
        assert H.cli.main(["analyze", str(run), "--point", "C2"]) == 0, capsys.readouterr().out
    finally:
        os.environ["PATH"] = path
    art = run / "artifacts" / "C2"
    an = rj(art / "analysis.json")
    assert (an["status"], an["cap"]) == ("ok", "systemd-run --user --scope MemoryMax=8G")
    assert "--scope" in (Path(t["bin"]) / "systemd-run.calls").read_text()
    assert H.cli.main(["analyze", str(run), "--point", "C4", "--uncapped"]) == 0, capsys.readouterr().out
    an = rj(run / "artifacts" / "C4" / "analysis.json")
    assert an["status"] == "ok" and an["cap"].startswith("uncapped")
    (unc,) = [i for i in rj(run / "run.json")["intrusions"] if i["kind"] == "uncapped analysis"]
    assert unc["end_us"] >= an["ended"] * 1e6 - 1000  # the intrusion spans the whole analysis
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
    assert "spans_status" in vj["storeload"]  # profile analyze gave the trace as its own --spans
    assert any(n.startswith("engine tracepoints (") and "ROCm/ATOM#4348 (open)" in n for n in vj["notes"])
    assert {k: x["name"] for k, x in vj["launch"].items()} == {"S0-A/srv0": "srv0", "S0-A/srv1": "srv1"}
    assert "S0-A/srv0" in {d["node"] for d in vj["decode"]} <= {"S0-A/srv0", "S0-A/srv1"}
    d0 = next(d for d in vj["decode"] if d["node"] == "S0-A/srv0")
    assert d0["busy_pct"] is None and d0["busy_why"].startswith("not measured: S0-A runs several servers")
    assert str(crit[("S8", "nodes")]["value"]).endswith("/1 with gpuclk")  # one node, not one per server key
    assert not [x for x in ("kit", "re-import", "camp" + "aign") if x in card.lower() or x in verdict.lower()]
    assert (art / "run.pftrace.gz").stat().st_size > 0 and (art / "verdict.json").exists()
    findings = (run / "findings.md").read_text()
    assert '"layer": "sysprof"' in findings and "artifacts/C2/run.pftrace.gz" in findings
    assert accept(run) == (0, "")  # the block the harness writes passes tools/accept.py sysprof


def test_launch_run_stops_on_errors_tears_down_and_holds_the_release(H, env, capsys, tmp_path):
    t, tree, runs = env["t"], env["tree"], env["runs"]
    from test_agent import fake_gpus

    sysfs = fake_gpus(tmp_path / "gpus")  # a host whose GPU 15:00.0 is still held after the teardown
    port = hf.free_port()
    marks = tmp_path / "gate"
    gate = [hf.PY, "-c", f"import sys; open({str(marks)!r} + '-' + sys.argv[1], 'w').write(' '.join(sys.argv[2:]))"]
    d = hf.fast("launch", runs, t, hosts=[{"name": "A", "exec": [], "sysfs": str(sysfs)}],
                nodes=[{"name": "N0", "host": "A", "exec": hf.docker(t)}],
                servers=[{"name": "srv", "role": "standalone", "url": f"http://127.0.0.1:{port}", "cwd": str(tree),
                          "env": {"FAKE_ATOM_DETACH": "1", "HF_TOKEN": "secret-value"}, "ready_poll_s": 0.3,
                          "launch": [hf.PY, "-m", "atom.entrypoints.openai_server", "--server-port", str(port), "-tp",
                                     "2"]}],
                gate={"acquire": [*gate, "acquire"], "release": [*gate, "release"], "on_held_vram": "hold"},
                load={"env": {"FAKE_AIPERF_ERRORS": json.dumps({"4": 0.5})}}, sweep={"concurrency": [2, 4, 8]})
    spec = hf.write(tmp_path / "launch.toml", d)
    rc = H.cli.main(["run", str(spec)])
    out = capsys.readouterr().out
    assert rc == 0, out
    run = run_dir(runs)
    m = rj(run / "run.json")
    assert m["status"] == "stopped" and m["ready"]["srv"]["reason"] == "completion" and m["smoke"]["ready"]
    sw = rj(run / "sweep.json")
    assert [r["point"] for r in sw["rows"]] == ["C2", "C4"] and sw["stop"]["rule"] == "errors"
    assert sw["stop"]["reason"].startswith("C4: errors ") and not (run / "points/C8").exists()
    (lr,) = m["launched"]
    assert lr["hook"] and not hf_alive(lr["pid"])
    (stop,) = m["teardown"]["stops"]
    assert stop["ok"] and stop["sigterm"]
    (det,) = m["teardown"]["detached"]
    try:
        assert hf_alive(det["pid"]) and any("reported, not killed" in x for x in m["notes"])
    finally:
        os.kill(det["pid"], signal.SIGKILL)
    assert m["teardown"]["vram_after"]["A"]["held"] == ["0000:15:00.0"]
    assert m["gate"]["release"]["held"] and "on_held_vram = hold" in m["gate"]["release"]["why"]
    assert Path(f"{marks}-acquire").exists() and not Path(f"{marks}-release").exists()
    assert m["gate"]["acquire"]["rc"] == 0
    assert '"layer": "sysprof"' in (run / "findings.md").read_text()  # written with analyze = off too
    assert accept(run) == (0, "")  # each point says why it was not analysed
    assert "not run: no analysis yet (profile analyze " in (run / "findings.md").read_text()
    snap = rj(run / "launch" / "srv.json")
    assert snap["env"]["ATOM_SYSPROF_RUN"] == run.name and snap["env"]["ATOM_SYSPROF_SPANS"] == "1"
    assert snap["env"]["ATOM_SYSPROF_SPANS_DIR"] == f"{run}/sysprof/N0/spans" and snap["launched"]
    assert "secret-value" not in (run / "spec.toml").read_text() and "<redacted>" in (run / "spec.toml").read_text()
    pj = rj(run / "points/C4/sysprof-point.json")
    assert pj["errors"] > 0 and pj["gpus"] == 2 and "Scheduled prefill" in (run / "points/C4/logs/srv.log").read_text()


def hf_alive(pid) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] not in ("Z", "X")
    except OSError:
        return False


def test_launch_ready_fails_on_a_fatal_line_and_tears_down(H, env, capsys, tmp_path):
    t, tree, runs = env["t"], env["tree"], env["runs"]
    from test_agent import fake_gpus

    port = hf.free_port()
    d = hf.fast("launch", runs, t, hosts=[{"name": "A", "exec": [], "sysfs": str(fake_gpus(tmp_path / "gpus"))}],
                nodes=[{"name": "N0", "host": "A"}], servers=[{
        "name": "srv", "role": "standalone", "node": "N0", "url": f"http://127.0.0.1:{port}", "cwd": str(tree),
        "ready_poll_s": 0.3, "gpus": ["05:00.0"], "env": {"FAKE_ATOM_FATAL": "1"},
        "launch": [hf.PY, "-m", "atom.entrypoints.openai_server", "--server-port", str(port)]}])
    assert H.cli.main(["run", str(hf.write(tmp_path / "s.toml", d))]) == 1
    m = rj(run_dir(runs) / "run.json")
    assert (m["status"], m["ready"]["srv"]["reason"]) == ("stopped", "fatal log line")
    assert any("not ready: fatal log line" in n for n in m["notes"])
    assert not hf_alive(m["launched"][0]["pid"]) and m["teardown"]["stops"][0]["ok"]
    assert rj(run_dir(runs) / "sweep.json")["stop"]["rule"] == "stopped"
    # never ready, so no node GPU set: the spec's GPU is checked, not the host's busy 15:00.0 another job holds
    assert m["teardown"]["vram_after"]["A"]["held"] == [] and not m["gate"].get("held_vram")


def test_launcher_with_an_exit_trap_is_stopped_and_its_servers_swept(H, env, capsys, tmp_path):
    t, tree, runs = env["t"], env["tree"], env["runs"]
    port = hf.free_port()
    trap = tmp_path / "trap-ran"
    script = tmp_path / "launcher.sh"
    script.write_text(f"""#!/bin/bash
cd {tree}
setsid {hf.PY} -m atom.entrypoints.openai_server --server-port {port} > {tmp_path}/srv.log 2>&1 &
child=$!
trap 'echo ran > {trap}; kill $child' EXIT
wait
""")
    d = hf.fast("launch", runs, t, launchers=[{"name": "launch0", "launch": ["bash", str(script)],
                                               "ready_timeout_s": 60.0}],
                servers=[{"name": "srv", "role": "standalone", "url": f"http://127.0.0.1:{port}", "ready_poll_s": 0.3,
                          "log": f"{tmp_path}/srv.log"}],
                sweep={"concurrency": [2]})
    assert H.cli.main(["run", str(hf.write(tmp_path / "l.toml", d))]) == 0, capsys.readouterr().out
    m = rj(run_dir(runs) / "run.json")
    pid = m["pids"]["srv"]
    stops = {s["name"]: s for s in m["teardown"]["stops"]}
    assert stops["launch0"]["sigterm"] and not hf_alive(pid)
    print(f"bash EXIT trap on SIGTERM during wait: {'ran' if trap.exists() else 'did not run'}; "
          f"the server swept by pid: {'srv' in stops}")
    assert trap.exists() or stops["srv"]["ok"]
    assert rj(run_dir(runs) / "sweep.json")["rows"][0]["status"] == "ok"


def test_observe_without_a_shared_fs_installs_and_packs(H, env, capsys, tmp_path):
    t, tree, runs = env["t"], env["tree"], env["runs"]
    port = hf.free_port()
    slog = tmp_path / "srv.log"
    srv = hf.start_server(tree, port, slog)
    far = tmp_path / "far" / "run"
    try:
        d = hf.fast("observe", runs, t, run={"shared_fs": False},
                    hosts=[{"name": "A", "exec": hf.ssh(t), "run_dir": str(far)}], nodes=[{"name": "N0", "host": "A"}],
                    servers=[{"name": "srv", "role": "standalone", "url": f"http://127.0.0.1:{port}",
                              "log": str(slog)}])
        d.pop("sweep")
        spec = hf.write(tmp_path / "o.toml", d)
        e = dict(os.environ, FAKE_AIPERF_DELAY="5")
        aiperf = subprocess.Popen([*t["aiperf"], "profile", "--url", f"http://127.0.0.1:{port}", "--concurrency", "4",
                                   "--benchmark-duration", "2", "--output-artifact-dir", f"{far}/points/C4/aiperf"],
                                  env=e, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        rc = H.cli.main(["observe", str(spec), "--point", "C4", "--wait-s", "120"])
        out = capsys.readouterr().out
        aiperf.wait(timeout=60)
    finally:
        hf.stop(srv)
    assert rc == 0, out
    run = run_dir(runs)
    m = rj(run / "run.json")
    assert m["status"] == "done" and any(i["kind"] == "install" for i in m["intrusions"])
    assert (far / "runtime" / "atom_sysprof_agent.py").exists() and (far / "runtime" / "sitecustomize.py").exists()
    pj = rj(run / "points/C4/sysprof-point.json")
    assert (pj["status"], pj["conc"], pj["conc_source"].startswith("profile_export_aiperf.json")) == ("ok", 4, True)
    assert (run / "points/C4/aiperf/profile_export.jsonl").exists()  # packed back from the far side
    assert (run / "sysprof/N0/collector.json").exists() and (run / "telemetry/sched-A.csv").exists()
    assert "Scheduled prefill" in (run / "points/C4/logs/srv.log").read_text()
    from hostview.runsrc import SkillRun

    cov = SkillRun(run).coverage("C4")
    assert cov["hook srv"] == "not measured: srv not launched with the sysprof hook env"
    assert cov["log srv"] == "present" and cov["stacks N0"] == "not measured: no stack samples (austin not configured)"


def test_pack_reads_both_pipes_so_a_one_page_pipe_cannot_stall_it(tmp_path):
    from hostview.harness import transport

    far = tmp_path / "far"
    (far / "runtime").mkdir(parents=True)
    (far / "runtime" / transport.AGENT).write_bytes((transport.RUNTIME / transport.AGENT).read_bytes())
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
        t0 = time.time()
        out = w.pack(["points"], tmp_path / case, timeout=20.0)
        assert (out["ok"], out["files"]) == (True, 1) and time.time() - t0 < 15, case
        assert (tmp_path / case / "points/C4/f.bin").read_bytes() == (far / "points/C4/f.bin").read_bytes()


def test_a_hung_aiperf_fails_its_point_by_the_watchdog(H, env, capsys, tmp_path):
    t, tree, runs = env["t"], env["tree"], env["runs"]
    port = hf.free_port()
    srv = hf.start_server(tree, port, tmp_path / "srv.log")
    try:
        d = hf.fast("attach", runs, t, servers=[{"name": "srv", "role": "standalone",
                                                 "url": f"http://127.0.0.1:{port}"}],
                    load={"watchdog_s": 3.0, "env": {"FAKE_AIPERF_HANG": json.dumps({"2": 1})}})
        assert H.cli.main(["run", str(hf.write(tmp_path / "h.toml", d))]) == 0
    finally:
        hf.stop(srv)
    sw = rj(run_dir(runs) / "sweep.json")
    (row,) = sw["rows"]
    assert row["status"].startswith("failed: AIPerf watchdog: log idle") and sw["stop"]["rule"] == "failed"
    pj = rj(run_dir(runs) / "points/C2/sysprof-point.json")
    assert pj["aiperf_rc"] is None and pj["status"] == row["status"]


def test_a_killed_driver_is_resumed(H, env, capsys, tmp_path):
    t, tree, runs = env["t"], env["tree"], env["runs"]
    port = hf.free_port()
    srv = hf.start_server(tree, port, tmp_path / "srv.log")
    try:
        d = hf.fast("attach", runs, t, servers=[{"name": "srv", "role": "standalone",
                                                 "url": f"http://127.0.0.1:{port}"}],
                    load={"duration_s": 4.0}, sweep={"concurrency": [2, 4]})
        spec = hf.write(tmp_path / "r.toml", d)
        e = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(SRC), os.environ.get("PYTHONPATH")])))
        p = subprocess.Popen([sys.executable, "-m", "hostview", "profile", "run", str(spec)], env=e,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        end = time.time() + 120
        while time.time() < end:
            st = rj(r / "state.json") if runs.exists() and (r := next(runs.glob("sysprof-*"), None)) and (
                r / "state.json").exists() else {}
            if st.get("point") == "C4" and st.get("aiperf_started"):
                break
            assert p.poll() is None, "the driver ended before C4"
            time.sleep(0.2)
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
        run = run_dir(runs)
        assert H.cli.main(["status", str(run)]) == 0 and "not running" in capsys.readouterr().out
        assert H.cli.main(["resume", str(run)]) == 0, capsys.readouterr().out
    finally:
        hf.stop(srv)
    sw = rj(run / "sweep.json")
    assert [(r["point"], r["status"]) for r in sw["rows"]] == [("C2", "ok"), ("C4", "ok")]
    assert (run / "points/C4.aborted-1").is_dir() and rj(run / "run.json")["status"] == "done"
    assert any("moved to points/C4.aborted-1" in n for n in rj(run / "run.json")["notes"])
    assert H.cli.main(["resume", str(run)]) == 0 and "nothing to resume" in capsys.readouterr().out


def test_check_refuses_a_role_mismatch_and_busy_gpus(H, env, capsys, tmp_path):
    t, tree, runs = env["t"], env["tree"], env["runs"]
    from test_agent import fake_gpus

    port = hf.free_port()
    srv = hf.start_server(tree, port, tmp_path / "srv.log",
                          kv=json.dumps({"kv_connector": "mooncake", "kv_role": "kv_consumer"}))
    try:
        d = hf.fast("attach", runs, t, servers=[{"name": "p", "role": "prefill", "url": f"http://127.0.0.1:{port}"}])
        assert H.cli.main(["check", str(hf.write(tmp_path / "c.toml", d))]) == 1
        assert "[REFUSED] p role: spec prefill, argv decode: refused" in capsys.readouterr().out
    finally:
        hf.stop(srv)
    sysfs = fake_gpus(tmp_path / "g")
    free = hf.free_port()
    d = hf.fast("launch", runs, t, hosts=[{"name": "A", "exec": [], "sysfs": str(sysfs)}],
                servers=[{"name": "s", "role": "standalone", "url": f"http://127.0.0.1:{free}", "gpus": ["05:00.0"],
                          "launch": [hf.PY, "-m", "atom.entrypoints.openai_server", "-tp", "1"]}])
    assert H.cli.main(["check", str(hf.write(tmp_path / "l.toml", d))]) == 0
    out = capsys.readouterr().out
    assert "[ok] GPUs idle A: idle: 0000:05:00.0" in out and "[ok] s port" in out
    d["servers"][0]["gpus"] = []  # every GPU of the host: 15:00.0 is busy
    assert H.cli.main(["check", str(hf.write(tmp_path / "l.toml", d))]) == 1
    assert "[REFUSED] GPUs idle A: not idle: 0000:15:00.0 (busy 87%" in capsys.readouterr().out


def test_detach_then_down_tears_the_run_down(H, env, tmp_path):
    t, tree, runs = env["t"], env["tree"], env["runs"]
    port = hf.free_port()
    srv = hf.start_server(tree, port, tmp_path / "srv.log")
    try:
        d = hf.fast("attach", runs, t, servers=[{"name": "srv", "role": "standalone",
                                                 "url": f"http://127.0.0.1:{port}"}],
                    load={"duration_s": 120.0}, sweep={"concurrency": [2]})
        rc, out = profile("run", hf.write(tmp_path / "d.toml", d), "--detach")
        assert rc == 0 and "detached: pid" in out, out
        run = run_dir(runs)
        end = time.time() + 120
        while not (run / "state.json").exists() or not rj(run / "state.json").get("aiperf_started"):
            assert time.time() < end, (run / "driver.log").read_text() if (run / "driver.log").exists() else "no log"
            time.sleep(0.2)
        rc, out = profile("status", run)
        assert rc == 0 and "running (attach); phase point C2" in out and "alive" in out, out
        rc, out = profile("down", run)
        assert rc == 0 and "SIGTERM to the driver" in out, out
    finally:
        hf.stop(srv)
    m = rj(run / "run.json")
    assert m["status"] == "terminated" and m["teardown"]["aiperf"] == [{"name": "aiperf-C2", "ok": True}]
    rec = rj(run / "agent" / "launch-aiperf-C2.json")
    assert not hf_alive(rec["pid"]) and rj(run / "state.json")["phase"] == "done"
    assert all(v["stopped"] for o in m["teardown"]["observers"].values() for k, v in o.items() if k != "sampler")

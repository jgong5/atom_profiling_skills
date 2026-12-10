# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The harness's safety paths: a teardown that keeps going past an unreachable place and a second Ctrl-C, the stop
order, a router or service that holds no VRAM, a stop by pid that signals only this run's processes, a launch whose
answer is lost, the sweep's stop record on a driver error or SIGTERM, a resume that honours a stop rule or finishes
a teardown, the run.json cause SkillRun reads for an absent interactivity.py, and the stdlib-only profile commands."""

import http.server
import json
import os
import signal
import subprocess
import sys
import threading
import tomllib
from pathlib import Path

import pytest

import harness_fixture as hf
from test_agent import AGENT, PY, Toy, agent, alive, call, fake_gpus, wait_for

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "skills" / "l1-serving"


@pytest.fixture
def H():
    import types

    from hostview.harness import analyze, cli, driver, load, rules, spec, transport

    return types.SimpleNamespace(analyze=analyze, cli=cli, driver=driver, load=load, rules=rules, spec=spec,
                                 transport=transport)


@pytest.fixture
def env(tmp_path):
    return {"t": hf.tools(tmp_path / "tools"), "tree": hf.atom_tree(tmp_path / "atomtree"), "runs": tmp_path / "runs",
            "tmp": tmp_path}


def rj(p: Path) -> dict:
    return json.loads(p.read_text())


class Place:
    """A stand-in for transport.Where: records each agent command; ``down`` answers none (an unreachable host)."""

    def __init__(self, label, calls, down=False, answers=None):
        self.label, self.calls, self.down, self.answers = label, calls, down, answers or {}
        self.prefix, self.run_dir = [], "/far"

    def _refuse(self, what):
        from hostview.harness.transport import AgentError

        raise AgentError(f"{self.label}: agent {what}: exit 255, no answer: no route to host")

    def call(self, cmd, opts=None, *, timeout=600.0, check=True):
        self.calls.append((self.label, cmd, dict(opts or {})))
        if self.down:
            self._refuse(cmd)
        a = self.answers.get(cmd, {"ok": True})
        return a(opts or {}) if callable(a) else a

    def clock(self):
        if self.down:
            self._refuse("stamp-loop")
        return {"host": self.label, "offset_us": 0.0, "uncertainty_us": 0.0, "method": "local"}

    def pack(self, subtrees, dest):
        self.calls.append((self.label, "pack", {"subtrees": subtrees}))
        if self.down:
            self._refuse("pack")
        return {"ok": True}


def driver(H, env, mode="launch", **kw):
    d = hf.fast(mode, env["runs"], env["t"], **kw)
    spec = H.spec.resolve(H.spec.parse(tomllib.loads(H.spec.dump(d))), "20260101T000000Z")
    dr = H.driver.Driver(spec, Path(spec["run"]["dir"]))
    dr.create("given", "test")
    return dr


def two_hosts(H, env, calls, **kw):
    """A launch run over hosts A (reachable) and B (not): prefill on N0@A, decode on N1@B."""
    m = "atom.entrypoints.openai_server"
    dr = driver(H, env, hosts=[{"name": "A", "exec": []}, {"name": "B", "exec": []}],
                nodes=[{"name": "N0", "host": "A"}, {"name": "N1", "host": "B"}],
                servers=[{"name": "p", "role": "prefill", "node": "N0", "url": "http://127.0.0.1:1",
                          "launch": [PY, "-m", m]},
                         {"name": "d", "role": "decode", "node": "N1", "url": "http://127.0.0.1:2",
                          "launch": [PY, "-m", m]}],
                load={"url": "http://127.0.0.1:1", "node": "N0"}, **kw)
    dr.hosts = {"A": Place("A", calls), "B": Place("B", calls, down=True)}
    dr.nodes = {"N0": Place("N0", calls), "N1": Place("N1", calls, down=True)}
    dr.m["runtime_ready"] = True
    dr.m["launched"] = [{"name": "p", "node": "N0", "pid": 11}, {"name": "d", "node": "N1", "pid": 12}]
    dr.started_collect = {"N1": True, "N0": True}
    return dr


# -- teardown ------------------------------------------------------------------------------------------------------
def test_teardown_goes_past_an_unreachable_host(H, env):
    calls = []
    marks = env["tmp"] / "released"
    release = [hf.PY, "-c", f"import sys; open({str(marks)!r}, 'w').write(sys.argv[1])"]
    dr = two_hosts(H, env, calls, gate={"release": release})
    dr.teardown("sweep ended")
    td = dr.m["teardown"]
    done = {(w, c, o.get("name")) for w, c, o in calls}
    assert ("N0", "stop-run", "p") in done  # the prefill is stopped though the decode's host did not answer
    assert {("N0", "collect-stop", None), ("A", "observers-stop", None), ("A", "vram", None)} <= done
    assert {s["name"]: s["ok"] for s in td["stops"]} == {"d": False, "p": True}
    assert "no route to host" in next(s for s in td["stops"] if s["name"] == "d")["error"]
    assert td["vram_after"]["B"]["status"].startswith("not measured: VRAM after the teardown (B: agent vram")
    assert any(e.startswith("collectors: N1:") for e in td["errors"]) and "ended" in td
    assert "not measured: VRAM after the teardown" in marks.read_text()  # the release note names the unknown host


def test_a_second_ctrl_c_does_not_cut_the_teardown(H, env, monkeypatch):
    calls = []
    dr = two_hosts(H, env, calls)
    dr.nodes["N1"].down = dr.hosts["B"].down = False

    def interrupt():
        raise KeyboardInterrupt

    def second_ctrl_c():
        os.kill(os.getpid(), signal.SIGINT)
        calls.append(("test", "after SIGINT", {}))

    monkeypatch.setattr(dr, "setup", interrupt)
    monkeypatch.setattr(dr, "_td_collectors", second_ctrl_c)
    before = signal.getsignal(signal.SIGINT)
    try:
        assert dr.run() == 130
    except KeyboardInterrupt:
        pytest.fail("a SIGINT during the teardown cut it short")
    names = [o.get("name") for w, c, o in calls if c == "stop-run"]
    assert ("test", "after SIGINT", {}) in calls and names == ["d", "p"]
    assert signal.getsignal(signal.SIGINT) is before


def test_services_stop_last_after_a_launcher_and_its_servers(H, env):
    calls = []
    dr = driver(H, env, launchers=[{"name": "launch0", "launch": ["bash", "start.sh"]}],
                services=[{"name": "store", "launch": [PY, "-c", "pass"]}],
                servers=[{"name": "srv", "role": "standalone", "url": "http://127.0.0.1:1"}])
    dr.nodes = {"local": Place("local", calls)}
    dr.hosts = {"local": Place("local", calls)}
    dr.m["runtime_ready"] = True
    dr.m["launched"] = [{"name": "store", "node": "local"}, {"name": "launch0", "node": "local"}]
    dr.m["pids"] = {"srv": 4321}
    dr._td_launched()
    order = [o.get("name") or f"pid {o.get('pid')}" for w, c, o in calls if c == "stop-run"]
    assert order == ["launch0", "pid 4321", "store"]


def test_a_launch_whose_answer_is_lost_is_still_stopped(H, env, monkeypatch, tmp_path):
    port = hf.free_port()
    d = hf.fast("launch", env["runs"], env["t"], servers=[{
        "name": "srv", "role": "standalone", "url": f"http://127.0.0.1:{port}", "cwd": str(env["tree"]),
        "ready_poll_s": 0.3, "launch": [hf.PY, "-m", "atom.entrypoints.openai_server", "--server-port", str(port)]}])
    real = H.transport.Where.call

    def lossy(self, cmd, opts=None, **kw):
        r = real(self, cmd, opts, **kw)
        if cmd == "launch" and (opts or {}).get("name") == "srv":  # started, but the answer never came back
            raise H.transport.AgentError(f"{self.label}: agent launch: exit 255, no answer: connection reset")
        return r

    monkeypatch.setattr(H.transport.Where, "call", lossy)
    assert H.cli.main(["run", str(hf.write(tmp_path / "s.toml", d))]) == 1
    (run,) = sorted(env["runs"].glob("sysprof-*"))
    rec = rj(run / "agent" / "launch-srv.json")
    try:
        m = rj(run / "run.json")
        assert "launched" not in m and not alive(rec["pid"])  # not in run.json, found by the agent's record
        (stop,) = m["teardown"]["stops"]
        assert (stop["name"], stop["ok"], stop["found"]) == ("srv", True, "agent record")
        assert rj(run / "sweep.json")["stop"]["rule"] == "driver error"
    finally:
        if alive(rec["pid"]):
            os.killpg(rec["pgid"], signal.SIGKILL)


# -- the agent: ready, stop by pid, the launch record -------------------------------------------------------------
def test_a_router_or_service_is_ready_without_holding_vram(tmp_path, monkeypatch, capsys):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Toy)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    monkeypatch.setattr(agent, "HOST_PID_NS", os.stat("/proc/self/ns/pid").st_ino)  # read KFD pids here
    g = ["--sys", str(fake_gpus(tmp_path)), "--proc", "/proc"]

    def ready(*extra):
        agent.main([*g, "ready", "--url", url, "--pid", str(os.getpid()), "--mode", "health", "--timeout", "3",
                    "--poll", "0.2", *extra])
        return json.loads(capsys.readouterr().out.splitlines()[-1])

    try:
        r = ready()
        assert (r["ready"], r["reason"]) == (False, "VRAM not in use")  # a server: its processes hold none
        r = ready("--no-vram-check")
        assert (r["ready"], r["reason"], r["vram"]["checked"]) == (True, "health", False)
    finally:
        srv.shutdown()
        srv.server_close()


def test_the_driver_skips_the_vram_check_for_the_router_and_services(H, env):
    calls = []
    answers = {"launch": lambda o: {"ok": True, "pid": 7, "pgid": 7, "log": "/l"},
               "ready": {"ready": True, "reason": "health", "after_s": 0.1}, "discover": {}}
    dr = driver(H, env, router={"url": "http://127.0.0.1:3", "launch": ["router"]},
                services=[{"name": "store", "url": "http://127.0.0.1:4", "launch": ["store"]}],
                servers=[{"name": "srv", "role": "standalone", "url": "http://127.0.0.1:1", "launch": ["srv"]}],
                load={"url": "http://127.0.0.1:3"})
    dr.nodes = {"local": Place("local", calls, answers=answers)}
    dr.launch_all()
    ready = {o.get("name"): o for w, c, o in calls if c == "ready" and o.get("name")}
    assert ready["store"]["no_vram_check"] and ready["router"]["no_vram_check"]
    assert "no_vram_check" not in ready["srv"]


def test_stop_by_pid_signals_only_a_process_with_the_run_marker(tmp_path):
    run = tmp_path / "run"
    code = "import time; time.sleep(600)"
    other = subprocess.Popen([PY, "-c", code], start_new_session=True)
    ours = subprocess.Popen([PY, "-c", code], start_new_session=True, env=dict(os.environ, ATOM_SYSPROF_RUN="r1"))
    try:
        wait_for(lambda: b"ATOM_SYSPROF_RUN=r1" in Path(f"/proc/{ours.pid}/environ").read_bytes(), what="exec")
        out = call("stop-run", "--pid", other.pid, "--run-id", "r1", "--timeout", "1", run=run)
        assert not out["ok"] and "carries no ATOM_SYSPROF_RUN=r1" in out["error"] and alive(other.pid)
        out = call("stop-run", "--pid", ours.pid, "--run-id", "r1", "--timeout", "5", run=run)
        assert out["ok"] and out["sigterm"]
        ours.wait(timeout=10)
    finally:
        for p in (other, ours):
            if p.poll() is None:
                p.kill()
            p.wait()


def test_a_launch_is_on_record_before_its_settle_ends(tmp_path):
    run = tmp_path / "run"
    p = subprocess.Popen([PY, "-I", str(AGENT), "--run", str(run), "launch", "--name", "s", "--run-id", "r2",
                          "--no-hook", "--settle", "60", "--", PY, "-c", "import time; time.sleep(600)"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rec = run / "agent" / "launch-s.json"
    pid = None
    try:
        wait_for(rec.exists, timeout=20, what="the launch record")
        p.kill()  # the driver's channel drops while the agent still settles
        p.wait()
        pid = rj(rec)["pid"]
        assert alive(pid) and [(x["name"], x["alive"]) for x in call("status", run=run)["processes"]] == [("s", True)]
        assert call("stop-run", "--name", "s", run=run)["ok"] and not alive(pid)
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
        if pid and alive(pid):
            os.kill(pid, signal.SIGKILL)


def test_the_aiperf_wrapper_gives_an_exit_code_when_aiperf_cannot_start(H, tmp_path):
    rc = tmp_path / "aiperf.rc"
    r = subprocess.run([PY, "-I", "-c", H.load.RC_WRAPPER, str(rc), str(tmp_path / "no-aiperf"), "profile"],
                       capture_output=True, text=True, check=False)
    assert r.returncode == 127 and rc.read_text() == "127" and "no-aiperf" in r.stderr


# -- the sweep's record ---------------------------------------------------------------------------------------------
def sweep_driver(H, env, monkeypatch, points):
    dr = driver(H, env, mode="attach", servers=[{"name": "s", "role": "standalone", "url": "http://127.0.0.1:9"}],
                sweep={"concurrency": [2, 4, 8]})
    ran = []

    def run_point(c):
        ran.append(c)
        r = points[c]
        if isinstance(r, BaseException):
            ran.append((dr.root / "sweep.md").read_text() if (dr.root / "sweep.md").exists() else "")
            raise r
        return {"point": f"C{c}", "conc": c, **r}

    monkeypatch.setattr(dr, "setup", lambda: None)
    monkeypatch.setattr(dr, "teardown", lambda note: None)
    monkeypatch.setattr(dr, "health", lambda: None)
    monkeypatch.setattr(dr, "run_point", run_point)
    return dr, ran


def test_a_driver_error_or_sigterm_mid_sweep_is_the_sweeps_stop(H, env, monkeypatch):
    ok = {"status": "ok", "completed": 9, "errors": 0, "aiperf_total_tok_s": 5.0}
    dr, ran = sweep_driver(H, env, monkeypatch, {2: ok, 4: RuntimeError("lost the load node")})
    assert dr.run() == 1
    assert "Stop: none yet (the sweep has not ended)" in ran[2]  # sweep.md while the sweep ran
    sw = rj(dr.root / "sweep.json")
    assert (sw["stop"]["rule"], sw["stop"]["reason"]) == ("driver error", "RuntimeError: lost the load node")
    assert "every point ran" not in (dr.root / "sweep.md").read_text()
    env["runs"] = env["tmp"] / "runs2"
    dr, ran = sweep_driver(H, env, monkeypatch, {2: H.driver.Terminated()})
    assert dr.run() == 143 and rj(dr.root / "sweep.json")["stop"]["rule"] == "terminated"


def test_an_unreachable_server_node_is_a_server_down_stop(H, env, monkeypatch):
    dr = driver(H, env, mode="attach", servers=[{"name": "s", "role": "standalone", "url": "http://127.0.0.1:9"}])
    dr.nodes = {"local": Place("local", [], down=True)}
    ran = []
    monkeypatch.setattr(dr, "run_point", lambda c: ran.append(c))
    dr.sweep_points()
    assert ran == [] and dr.sweep["stop"]["rule"] == "server down" and "no route to host" in dr.sweep["stop"]["reason"]


def test_resume_honours_a_stop_rule_of_a_point_already_run(H, env, monkeypatch):
    dr, ran = sweep_driver(H, env, monkeypatch, {})
    pj = {"point": "C2", "conc": 2, "status": "ok", "completed": 5, "errors": 5, "aiperf_total_tok_s": 5.0}
    (dr.root / "points" / "C2").mkdir(parents=True)
    (dr.root / "points" / "C2" / "sysprof-point.json").write_text(json.dumps(pj))
    dr.sweep["rows"] = [H.rules.row(pj)]  # the dead driver judged C2 but never wrote the stop
    dr.sweep_points()
    assert ran == [] and (dr.sweep["stop"]["rule"], dr.sweep["stop"]["after"]) == ("errors", "C2")


def test_resume_finishes_a_teardown_the_dead_driver_left(H, env, tmp_path, capsys):
    marks = tmp_path / "released"
    d = hf.fast("attach", env["runs"], env["t"], servers=[{"name": "s", "role": "standalone",
                                                           "url": "http://127.0.0.1:9"}],
                gate={"release": [hf.PY, "-c", f"open({str(marks)!r}, 'w')"]})
    spec = hf.write(tmp_path / "r.toml", d)
    dr = H.cli._new_run(H.spec.load(spec), str(spec), "given", "test")
    dr.m.update(status="stopped", teardown={"started": "2026-01-01T00:00:00Z"})  # killed inside its teardown
    dr.save()
    assert H.cli.main(["resume", str(dr.root)]) == 0
    assert "finishing the teardown" in capsys.readouterr().out
    m = rj(dr.root / "run.json")
    assert m["status"] == "stopped" and m["teardown"].get("ended") and marks.exists()


# -- the run directory SkillRun reads --------------------------------------------------------------------------------
def test_an_absent_interactivity_names_its_cause_in_run_json(H, env):
    from hostview.runsrc import SkillRun

    answers = {"discover": {"servers": [{"pid": 10, "port": 1}], "pid_ns": "container"},
               "snapshot": {"pid": 10, "argv": ["python3"], "environ": {}, "log": {"kind": "pipe"}},
               "atom-root": {"root": None, "why": "the server's interpreter finds no `atom` package",
                             "python": "3.12.3", "python_ok": True}}
    dr = driver(H, env, mode="attach", servers=[{"name": "srv", "role": "standalone", "url": "http://127.0.0.1:1"},
                                                {"name": "gone", "role": "standalone", "url": "http://127.0.0.1:2"}],
                load={"url": "http://127.0.0.1:1"})
    dr.nodes = {"local": Place("local", [], answers=answers)}
    dr.snapshots()
    why = rj(dr.root / "run.json")["atom"]["interactivity"]["why"]
    assert "srv: atom-root: the server's interpreter finds no `atom` package" in why
    assert "gone: no process on port 2" in why
    text = SkillRun(dr.root).coverage()["interactivity"]
    assert "finds no `atom` package" in text and "non-checkout install" not in text


def test_analyze_bg_looks_for_servers_by_the_runs_title_prefix(H, env, monkeypatch):
    dr = driver(H, env, mode="attach", servers=[{"name": "s", "role": "standalone", "url": "http://127.0.0.1:9"}],
                record={"title_prefix": "SITE"})
    seen = []
    monkeypatch.setattr(H.analyze, "atom_server_here", lambda prefix="ATOM": seen.append(prefix) or "a server runs")
    dr.analyze_bg("C2")
    assert seen == ["SITE"] and dr.m["analyze_pending"] == ["C2"]


def test_the_profile_commands_but_analyze_import_the_stdlib_only(env, tmp_path):
    d = hf.fast("launch", env["runs"], env["t"], gate={"confirm": "ask"}, servers=[
        {"name": "s", "role": "standalone", "url": "http://127.0.0.1:1", "launch": [PY, "-m", "x", "-tp", "2"]}])
    spec = hf.write(tmp_path / "p.toml", d)
    code = ("import sys; sys.modules['perfetto'] = None; before = set(sys.modules)\n"
            "from hostview.harness import cli, driver, load, plan, rules, spec, transport\n"
            "from hostview import pointsum, runsrc\n"
            f"rc = cli.main(['plan', {str(spec)!r}, '--no-probe'])\n"
            "assert not [m for m, v in sys.modules.items() if v and m.startswith(('perfetto', 'hostview.trace'))]\n"
            f"ours = {{'hostview', 'aiperf_log', *{sorted(p.stem for p in (SRC / 'runtime').glob('*.py'))!r}}}\n"
            "extra = sorted({m.split('.')[0] for m in set(sys.modules) - before} - set(sys.stdlib_module_names) - ours)\n"
            "assert not extra, f'not stdlib: {extra}'\n"
            "sys.exit(rc)\n")
    e = dict(os.environ, PYTHONPATH=str(SRC))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=e, timeout=120, check=False)
    assert r.returncode == 3, r.stdout + r.stderr


# -- a far side that connects but never answers ------------------------------------------------------------------------
def test_a_silent_exec_prefix_cannot_hang_the_clock_or_the_pack(H, tmp_path):
    hung = [PY, "-c", "import time; time.sleep(60)"]  # takes the agent argv, reads nothing, prints nothing
    w = H.transport.Where("H", hung, "python3", str(tmp_path / "run"))
    out = {}

    def clock():
        try:
            w.clock(timeout=2.0)
        except H.transport.AgentError as e:
            out["clock"] = str(e)

    def pack():
        try:
            w.pack(["points"], tmp_path / "dest", timeout=2.0)
        except H.transport.AgentError as e:
            out["pack"] = str(e)

    threads = [threading.Thread(target=f, daemon=True) for f in (clock, pack)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert "stamp loop" in out.get("clock", "") and "no answer in 2 s" in out["clock"]
    assert "no answer in 2 s" in out.get("pack", "")


def test_resume_does_not_go_on_from_a_deployment_never_ready(H, env):
    status = {"processes": [{"what": "launch", "name": "srv", "alive": True}]}
    dr = driver(H, env, servers=[{"name": "srv", "role": "standalone", "url": "http://127.0.0.1:1",
                                  "launch": ["srv"]}])
    dr.nodes = {"local": Place("local", [], answers={"status": status})}
    dr.m["launched"] = [{"name": "srv", "node": "local", "pid": 5}]  # the dead driver launched it, then died
    with pytest.raises(H.driver.Stop, match="never ready"):
        dr.check_launched()
    dr.m["smoke"] = {"ready": True}
    dr.check_launched()

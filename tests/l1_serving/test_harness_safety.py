# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The recorder's safety paths: a teardown that keeps going past an unreachable place and a second Ctrl-C, the
run.json cause SkillRun reads for an absent interactivity.py, the stdlib-only recording commands, and a far side that
never answers."""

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

PY = sys.executable

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "skills" / "l1-serving"


@pytest.fixture
def H():
    import types

    from hostview import record
    from hostview.harness import spec, transport

    return types.SimpleNamespace(driver=record, spec=spec, transport=transport)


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


def driver(H, env, **kw):
    d = hf.fast(env["t"], **kw)
    spec = H.spec.resolve(H.spec.parse(tomllib.loads(H.spec.dump(d))), env["runs"] / "r")
    dr = H.driver.Driver(spec, env["runs"] / "r" / "host")
    dr.create("given", "test")
    return dr


def two_hosts(H, env, calls, **kw):
    """A run over hosts A (reachable) and B (not): prefill on N0@A, decode on N1@B."""
    dr = driver(H, env, hosts=[{"name": "A", "exec": []}, {"name": "B", "exec": []}],
                nodes=[{"name": "N0", "host": "A"}, {"name": "N1", "host": "B"}],
                servers=[{"name": "p", "role": "prefill", "node": "N0", "url": "http://127.0.0.1:1"},
                         {"name": "d", "role": "decode", "node": "N1", "url": "http://127.0.0.1:2"}],
                load={"url": "http://127.0.0.1:1", "node": "N0"}, **kw)
    dr.hosts = {"A": Place("A", calls), "B": Place("B", calls, down=True)}
    dr.nodes = {"N0": Place("N0", calls), "N1": Place("N1", calls, down=True)}
    dr.m["runtime_ready"] = True
    dr.started_collect = {"N1": True, "N0": True}
    return dr


# -- teardown ------------------------------------------------------------------------------------------------------
def test_teardown_goes_past_an_unreachable_host(H, env):
    calls = []
    dr = two_hosts(H, env, calls)
    dr.teardown()
    td = dr.m["teardown"]
    done = {(w, c) for w, c, o in calls}
    # A's collector, observers and clock are stopped and read though B did not answer
    assert {("N0", "collect-stop"), ("A", "observers-stop"), ("B", "observers-stop")} <= done
    assert td["observers"]["B@B"].startswith("not stopped: B: agent observers-stop") and "A@A" in td["observers"]
    assert dr.m["hosts"][0]["clock"]["end"]["host"] == "A" and "stamp-loop" in dr.m["hosts"][1]["clock"]["end"]["error"]
    assert any(e.startswith("collectors: N1:") for e in td["errors"]) and "ended" in td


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
        assert dr.record(None, 1.0) == 130
    except KeyboardInterrupt:
        pytest.fail("a SIGINT during the teardown cut it short")
    after = calls[calls.index(("test", "after SIGINT", {})) + 1:]
    assert [w for w, c, o in after if c == "observers-stop"] == ["A", "B", "N0"]  # the steps after the SIGINT ran
    assert dr.m["status"] == "terminated" and dr.m["teardown"]["ended"]
    assert signal.getsignal(signal.SIGINT) is before


# -- the pre-check --------------------------------------------------------------------------------------------------
def test_the_pre_check_notes_a_py311_server_austin_a_log_and_a_gone_server_and_goes_on(H, env, capsys):
    from hostview.harness.transport import AgentError

    def no_log(o):
        raise AgentError(f"{o['path']}: no such file")

    answers = {"disk": {"writable": True, "free_gib": 100.0},
               "discover": {"servers": [{"pid": 10, "port": 1}], "pid_ns": "container"},
               "atom-root": {"root": "/opt/atom", "python": "3.11.9", "python_ok": False},
               "log-offset": no_log, "caps": {"ptrace_ok": False, "why": "no CAP_SYS_PTRACE", "austin": {"ok": False}},
               "host-facts": {"python": "3.12.3", "gpus": []}}
    dr = driver(H, env, record={"austin": "/opt/austin"}, load={"url": "http://127.0.0.1:1"},
                servers=[{"name": "srv", "role": "standalone", "url": "http://127.0.0.1:1", "log": "/far/srv.log"},
                         {"name": "gone", "role": "standalone", "url": "http://127.0.0.1:2"}])
    dr.hosts = {h: Place(h, [], answers=answers) for h in dr.hosts}
    dr.nodes = {n: Place(n, [], answers=answers) for n in dr.nodes}
    dr.growth_s = 0.0
    dr.precheck()  # no Stop: none of these rows makes the run impossible
    out = capsys.readouterr().out
    for row in ("srv Python: Python 3.11.9 < 3.12", "srv log: /far/srv.log", "austin on local", "gone process"):
        assert f"pre-check [note] {row}" in out, row
    assert "REFUSED" not in out


@pytest.mark.parametrize(("armed", "spans_only"), [(True, True), (False, True), (False, False)])
def test_the_pre_check_checks_austin_unless_the_agent_starts_none_on_the_node(H, env, capsys, armed, spans_only):
    calls = []
    answers = {"disk": {"writable": True, "free_gib": 100.0}, "host-facts": {"python": "3.12.3", "gpus": []},
               "discover": {"servers": [{"pid": 10, "port": 1, "hook": {"armed": armed}}], "pid_ns": "container"},
               "caps": {"ptrace_ok": True, "why": "same uid", "austin": {"ok": True, "version": "austin 4.1.0"},
                        "austin_spans_only": spans_only}}
    dr = driver(H, env, record={"austin": "/opt/austin"}, load={"url": "http://127.0.0.1:1"},
                servers=[{"name": "srv", "role": "standalone", "url": "http://127.0.0.1:1"}])
    dr.hosts = {h: Place(h, calls, answers=answers) for h in dr.hosts}
    dr.nodes = {n: Place(n, calls, answers=answers) for n in dr.nodes}
    dr.growth_s = 0.0
    dr.precheck()
    row = [x.split("pre-check ", 1)[1] for x in capsys.readouterr().out.splitlines() if "] austin on " in x]
    assert ([o for _, c, o in calls if c == "caps"], row) == ([{"austin": "/opt/austin", "pid": 10}], (
        ["[note] austin on local: off: no armed server on the node, austin runs in span mode only"]
        if spans_only and not armed else ["[ok] austin on local: austin 4.1.0; ptrace same uid"]))


@pytest.mark.parametrize("status", ["on", "off: it runs in span mode only"])
def test_the_collection_intrusion_names_austin_only_where_the_agent_started_it(H, env, status):
    austin = {"status": status, **({} if status == "on" else {"text": f"not measured: no stack samples ({status})"})}
    dr = driver(H, env, record={"austin": "/opt/austin"}, load={"url": "http://127.0.0.1:1"},
                servers=[{"name": "srv", "role": "standalone", "url": "http://127.0.0.1:1"}])
    dr.nodes = {n: Place(n, [], answers={"collect-start": {"pid": 1, "austin": austin}}) for n in dr.nodes}
    dr.collectors(1.0)
    assert [x for x in dr.collection().split("; ") if "austin" in x] == (
        ["collectors on local over the profiling phase with austin on local"] if status == "on" else [])


# -- remote discovery: the pre-check finds what init could not --------------------------------------------------------
def _server(pid, port, kv):
    return {"pid": pid, "port": port, "kv": {"role": kv}, "hook": {"armed": True},
            "parallel": {"gpus": 1, "tp": 1, "pp": 1, "dp": 1}, "log": {"kind": "pipe"}}


READS = {"disk": {"writable": True, "free_gib": 100.0}, "host-facts": {"python": "3.12.3", "gpus": []},
         "atom-root": {"root": "/opt/atom", "python": "3.12.3", "python_ok": True}}


def test_remote_discovery_fills_a_node_without_rows_and_notes_the_rest(H, env, capsys, tmp_path):
    from hostview import cli

    calls = []
    dr = driver(H, env, hosts=[{"name": "A", "exec": []}, {"name": "B", "exec": ["ssh", "B"]}],
                nodes=[{"name": "N0", "host": "A"}, {"name": "N1", "host": "B"}],
                servers=[{"name": "srv", "role": "standalone", "node": "N0", "url": "http://127.0.0.1:1"}],
                load={"url": "http://127.0.0.1:1", "node": "N0"})
    p = H.driver.render(H.driver.plan(dr.spec))  # what the consent names
    assert "collector on node N1 once the pre-check finds a server there" in p
    assert "1 targets every 1 s; also each server and router the pre-check finds on node N1" in p
    n0 = {"servers": [_server(10, 1, "aggregated"), _server(11, 2, "decode")],
          "routers": [{"pid": 12, "port": 3, "prometheus_port": 4}]}
    n1 = {"servers": [_server(20, 8001, "prefill"), _server(21, 8002, "decode")],
          "routers": [{"pid": 22, "port": 30000, "prometheus_port": 29000}]}
    dr.hosts = {h: Place(h, calls, answers=READS) for h in dr.hosts}
    dr.nodes = {"N0": Place("N0", calls, answers={**READS, "discover": n0}),
                "N1": Place("N1", calls, answers={**READS, "discover": n1})}
    dr.growth_s = 0.0
    dr.precheck()
    out = capsys.readouterr().out
    # N0 has a row: its unnamed decode server and router are said with their drafted rows, never recorded
    assert ('pre-check [note] decode0 not recorded: found on node N0, whose [[server]] rows do not name it: to record '
            'it add the [[server]] row {"name": "decode0", "role": "decode", "node": "N0", "url": "http://127.0.0.1:2"}'
            in out)
    assert 'pre-check [note] router on N0 not recorded' in out and '"url": "http://127.0.0.1:3"' in out
    # N1 has none: its two servers and its router join the spec copy and run.json, each noted; a server is checked
    # like a written row
    m = rj(dr.root / "run.json")
    want = {("prefill", "prefill", "http://B:8001"), ("decode1", "decode", "http://B:8002")}
    toml = tomllib.loads((dr.root / "spec.toml").read_text())
    assert {(x["name"], x["role"], x["url"]) for x in toml["server"] if x["node"] == "N1"} == want
    assert {(x["name"], x["role"], x["url"]) for x in m["servers"]} == want | {("srv", "standalone",
                                                                                "http://127.0.0.1:1")}
    assert toml["router"]["url"] == m["router"]["url"] == "http://B:30000"
    assert m["router"]["metrics"] == "http://B:29000/metrics"
    for name, url in (("prefill", "http://B:8001"), ("decode1", "http://B:8002"), ("router", "http://B:30000")):
        assert any(f"{name} found on node N1" in x and url in x for x in m["notes"]), name
    assert not any("N0" in x for x in m["notes"] if "found on node N1" in x)  # N0 saw other pids
    for name in ("prefill", "decode1"):
        assert f"pre-check [ok] {name} hook: armed" in out and f"pre-check [ok] {name} GPUs: 1" in out
    assert {n["name"]: n["tag"] for n in m["nodes"]} == {"N0": "S0", "N1": "P"}
    assert {t.split(",")[0] for t in dr.targets()} >= {"prefill=http://B:8001/metrics",
                                                       "decode1=http://B:8002/metrics",
                                                       "router=http://B:29000/metrics"}
    dr.collectors(1.0)
    assert ("N1", "collect-start") in {(w, c) for w, c, o in calls}
    # init drafts nothing for B and runs nothing there: the pre-check fills its rows
    reached = tmp_path / "reached"
    assert cli.main(["init", "--discover", f"B=sh -c 'touch {reached}'", "-o", str(tmp_path / "i.toml")]) == 0
    err = capsys.readouterr().err
    assert not reached.exists() and "pre-check finds its servers and router and fills their rows" in err
    assert "by hand" not in err


@pytest.mark.parametrize("case", ["dropped", "shadowed"])
def test_the_pre_check_refuses_a_hook_env_without_the_hook(H, env, tmp_path, capsys, case):
    """A server launched with ATOM_SYSPROF_SPANS=1 whose PYTHONPATH was set after the hook's line (the runtime dir
    dropped): the agent's hook state refuses the run before any observer, in the exact words 'hostview env --check'
    prints. Another sitecustomize dir before the runtime dir, which may run the runtime's, and a server without the
    hook env stay notes."""
    import importlib.util

    sp = importlib.util.spec_from_file_location("sysprof_rt_agent_precheck", SRC / "runtime" / "atom_sysprof_agent.py")
    agent = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(agent)
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text("")
    pythonpath = {"dropped": "/opt/atom", "shadowed": f"{site}:{agent.RUNTIME}"}[case]
    why = {"dropped": "ATOM_SYSPROF_SPANS=1 but no PYTHONPATH entry is a sysprof runtime dir (sitecustomize.py beside "
                      "atom_sysprof_spans.py): the hook never loads; PYTHONPATH='/opt/atom'",
           "shadowed": f"ATOM_SYSPROF_SPANS=1 but {site} holds a sitecustomize before the sysprof runtime dir "
                       f"{agent.RUNTIME} on PYTHONPATH: Python imports only the first sitecustomize, so the hook loads "
                       "only if that one runs the next (as the runtime's own does)"}[case]
    hooked = {**_server(10, 1, "aggregated"),
              "hook": agent.hook_state({"ATOM_SYSPROF_SPANS": "1", "PYTHONPATH": pythonpath}, None, [])}
    plain = {**_server(11, 2, "aggregated"), "hook": agent.hook_state({"PYTHONPATH": "/opt/atom"}, None, [])}
    calls = []
    dr = driver(H, env, servers=[{"name": "srv", "role": "standalone", "url": "http://127.0.0.1:1"},
                                 {"name": "other", "role": "standalone", "url": "http://127.0.0.1:2"}],
                load={"url": "http://127.0.0.1:1"})
    dr.hosts = {h: Place(h, calls, answers=READS) for h in dr.hosts}
    dr.nodes = {n: Place(n, calls, answers={**READS, "discover": {"servers": [hooked, plain], "routers": []}})
                for n in dr.nodes}
    dr.growth_s = 0.0
    if case == "shadowed":
        dr.precheck()  # no Stop: not told
        out = capsys.readouterr().out
        assert (f"pre-check [note] srv hook: hook may not load on srv (relaunch with the runtime dir first, or "
                f"continue) [{why}]") in out and "REFUSED" not in out
        return
    with pytest.raises(H.driver.Stop) as e:
        dr.precheck()
    assert str(e.value) == ("pre-check refused: srv hook: refused: srv has the hook env but not the hook: " + why
                            + "; relaunch it with 'hostview env''s PYTHONPATH applied after every other change to "
                              "PYTHONPATH")
    assert not [c for _w, c, _o in calls if c in ("observers-start", "collect-start")]


def test_remote_discovery_leaves_out_a_process_another_node_names(H, env):
    seen = {"hostname": "A", "pid_ns_inode": 7, "servers": [_server(10, 1, "aggregated")], "routers": []}
    dr = driver(H, env, hosts=[{"name": "A", "exec": []}], nodes=[{"name": "N0"}, {"name": "N1"}],
                servers=[{"name": "srv", "role": "standalone", "node": "N0", "url": "http://127.0.0.1:1"}],
                load={"url": "http://127.0.0.1:1", "node": "N0"})
    dr.hosts = {"A": Place("A", [], answers=READS)}
    dr.nodes = {n: Place(n, [], answers={**READS, "discover": seen}) for n in ("N0", "N1")}
    dr.growth_s = 0.0
    dr.precheck()  # N1 has no row but sees srv's own process: not a second server
    assert [x["name"] for x in rj(dr.root / "run.json")["servers"]] == ["srv"]


def _shared_ns(H, env, servers, procs, routers=()):
    """N0@A and N1@B, both behind an exec prefix, read one pid namespace (the simulated hosts)."""
    seen = {"hostname": "h", "pid_ns_inode": 7, "servers": procs, "routers": list(routers)}
    dr = driver(H, env, hosts=[{"name": "A", "exec": ["ssh", "A"]}, {"name": "B", "exec": ["ssh", "B"]}],
                nodes=[{"name": "N0", "host": "A"}, {"name": "N1", "host": "B"}], servers=servers,
                load={"url": "http://A:8001", "node": "N0"})
    dr.hosts = {h: Place(h, [], answers=READS) for h in dr.hosts}
    dr.nodes = {n: Place(n, [], answers={**READS, "discover": seen}) for n in ("N0", "N1")}
    dr.growth_s = 0.0
    dr.precheck()
    return rj(dr.root / "run.json")


def test_remote_discovery_fills_a_process_two_bare_nodes_share_once(H, env):
    m = _shared_ns(H, env, [], [_server(20, 8001, "prefill"), _server(21, 8002, "decode")])
    # /proc cannot tell which node runs it: the first node without a row takes it, and its note names the other
    assert [(x["name"], x["node"], x["url"]) for x in m["servers"]] == [("prefill", "N0", "http://A:8001"),
                                                                         ("decode0", "N0", "http://A:8002")]
    assert {n["name"]: n["tag"] for n in m["nodes"]} == {"N0": "P", "N1": "N1"}
    for name in ("prefill", "decode0"):
        assert any(f"{name} found on node N0" in x and "node N1 of the same pid namespace" in x
                   for x in m["notes"]), name


def test_remote_discovery_fills_a_shared_router_once(H, env):
    m = _shared_ns(H, env, [], [], [{"pid": 22, "port": 30000, "prometheus_port": 29000}])
    assert m["router"]["node"] == "N0"
    assert any("router found on node N0" in x and "node N1 of the same pid namespace" in x for x in m["notes"])


def test_remote_discovery_fills_a_shared_process_on_the_bare_node(H, env, capsys):
    m = _shared_ns(H, env, [{"name": "srv", "role": "prefill", "node": "N0", "url": "http://A:8001"}],
                   [_server(20, 8001, "prefill"), _server(21, 8002, "decode")])
    # N0's rows do not name the decode server; N1, which has none, records it rather than N0 noting it
    assert [(x["name"], x["node"], x["url"]) for x in m["servers"]] == [("srv", "N0", "http://A:8001"),
                                                                         ("decode0", "N1", "http://B:8002")]
    assert "not recorded" not in capsys.readouterr().out
    assert any("decode0 found on node N1" in x and "node N0 of the same pid namespace" in x for x in m["notes"])


# -- the run directory SkillRun reads --------------------------------------------------------------------------------
def test_an_absent_interactivity_names_its_cause_in_run_json(H, env):
    from hostview.runsrc import SkillRun

    answers = {"discover": {"servers": [{"pid": 10, "port": 1}], "pid_ns": "container"},
               "snapshot": {"pid": 10, "argv": ["python3"], "environ": {}, "log": {"kind": "pipe"}},
               "atom-root": {"root": None, "why": "the server's interpreter finds no `atom` package",
                             "python": "3.12.3", "python_ok": True}}
    dr = driver(H, env, servers=[{"name": "srv", "role": "standalone", "url": "http://127.0.0.1:1"},
                                 {"name": "gone", "role": "standalone", "url": "http://127.0.0.1:2"}],
                load={"url": "http://127.0.0.1:1"})
    dr.nodes = {"local": Place("local", [], answers=answers)}
    dr.snapshots()
    why = rj(dr.root / "run.json")["atom"]["interactivity"]["why"]
    assert "srv: atom-root: the server's interpreter finds no `atom` package" in why
    assert "gone: no process on port 2" in why
    text = SkillRun(dr.root).coverage()["interactivity"]
    assert "finds no `atom` package" in text and "non-checkout install" not in text


def test_the_recording_commands_import_the_stdlib_only(env, tmp_path):
    d = hf.fast(env["t"], gate={"confirm": "ask"}, servers=[
        {"name": "s", "role": "standalone", "url": "http://127.0.0.1:1"}])
    spec = hf.write(tmp_path / "p.toml", d)
    code = ("import sys; sys.modules['perfetto'] = None; before = set(sys.modules)\n"
            "from hostview import cli, record\n"
            "from hostview.harness import spec, transport\n"
            "from hostview import pointsum, runsrc\n"
            f"rc = cli.main(['plan', {str(spec)!r}])\n"
            "assert not [m for m, v in sys.modules.items() if v and m.startswith(('perfetto', 'hostview.trace'))]\n"
            f"ours = {{'hostview', 'aiperf_log', 'atomprof', 'l1_timeline', "
            f"*{sorted(p.stem for p in (SRC / 'runtime').glob('*.py'))!r}}}\n"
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

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""L1's host view end to end on this host, through the commands L1's steps name: a fake ATOM server and the user's
fake AIPerf, `hostview init`, `record` in the background, `l1_report.py`, `hostview analyze`, `l1_timeline.py`, the
findings block, `accept.py l1`, and on the default run the overview and `accept.py overview`. The default run has no
Prometheus on PATH and no ATOM_SYSPROF_ name in its server's environment; the span-mode run starts its server with
`hostview env`'s environment. Each server, its children and the recording carry this test's process-title prefix; the
host and its node read a fake sysfs and a procfs holding only the server's tree, so nothing else on the host is
recorded."""

import json
import os
import shlex
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import harness_fixture as hf
from atomprof import atom_root, read_findings

ROOT = Path(__file__).resolve().parents[2]
SKILL = ROOT / "skills" / "l1-serving"
PREFIX = f"LiveChain{os.getpid()}"  # ATOM_PROCESS_NAME_PREFIX of the fake servers and the recording
PHASE_S = 10.0  # the profiling phase: two report points of the 1 s scrape inside it
SKEW_US = 2000  # the ssh stand-in's clock skew

# The /metrics series ATOM main exports that L1's panels read, each request adding the observations below:
# (family, labels, seconds or rows per observation, observations, bucket bounds). TTFT 50 ms of which the prefill
# forward is 30 ms and the queue 5 ms, ITL 10 ms of which the forward step is 8 ms: the forward dominates.
OBSERVED = (("atom:time_to_first_token_seconds", 'streaming="true"', 0.05, 1, (0.025, 0.1)),
            ("atom:inter_token_latency_seconds", "", 0.01, 8, (0.005, 0.02)),
            ("atom:request_queue_time_seconds", "", 0.005, 1, (0.0025, 0.01)),
            ("atom:prefill_request_gpu_forward_seconds", "", 0.03, 1, (0.025, 0.05)),
            ("atom:gpu_forward_seconds", "", 0.008, 9, (0.005, 0.01)),
            ("atom:decode_batch_size", 'dp_rank="0"', 4.0, 8, (2.0, 8.0)))

SERVER = r'''
import argparse, http.server, json, os, subprocess, sys, threading, time

ap = argparse.ArgumentParser()
ap.add_argument("--server-port", type=int, required=True)
ap.add_argument("--model", default="fake-model")
a, _ = ap.parse_known_args()
OBSERVED = %r
ENGINE = "from atom.model_engine.engine_core import EngineCore\nEngineCore().busy_loop()\n"
prefix = os.environ.get("ATOM_PROCESS_NAME_PREFIX") or "ATOM"
engine = subprocess.Popen([f"{prefix}::EngineCore", "-c", ENGINE], executable=sys.executable)
served = [0]
lock = threading.Lock()


def log(msg):
    print(f"[atom {time.strftime('%%H:%%M:%%S')}] {msg}", flush=True)


def metrics(n):
    out = []
    for fam, labels, v, k, bounds in OBSERVED:
        c, sep, own = n * k, "," if labels else "", "{" + labels + "}" if labels else ""
        out += [f'{fam}_bucket{{{labels}{sep}le="{b}"}} {c if v <= b else 0}' for b in bounds]
        out += [f'{fam}_bucket{{{labels}{sep}le="+Inf"}} {c}', f"{fam}_sum{own} {c * v}", f"{fam}_count{own} {c}"]
    out += [f'atom:scheduler_requests{{state="{s}"}} {x}' for s, x in (("running", 1), ("waiting", 0),
                                                                       ("waiting_kv", 0))]
    out += [f'atom:scheduler_kv_cache_blocks{{state="{s}"}} {x}' for s, x in (("used", 30), ("evictable", 20),
                                                                              ("vacant", 50), ("total", 100))]
    out += [f"atom:prefix_cache_cached_tokens_total {10 * n}", f"atom:prefix_cache_offload_tokens_total 0",
            f"atom:prefix_cache_full_tokens_total {100 * n}", f"atom:prompt_tokens_total {100 * n}",
            f"atom:generation_tokens_total {8 * n}"]
    return "\n".join(out) + "\n"


class H(http.server.BaseHTTPRequestHandler):
    def reply(self, code, body):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self.reply(200, b"ok")
        if self.path == "/v1/models":
            return self.reply(200, json.dumps({"data": [{"id": a.model}]}).encode())
        if self.path == "/metrics":
            with lock:
                n = served[0]
            return self.reply(200, metrics(n).encode())
        self.reply(404, b"")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path not in ("/v1/completions", "/v1/chat/completions") or body.get("model") != a.model:
            return self.reply(400, b"bad request")
        with lock:
            served[0] += 1
            k = served[0]
        log(f"Scheduled prefill batch: 1 reqs, 100 new tokens (done: [{k}], new: [{k}])")
        self.reply(200, json.dumps({"choices": [{"text": " Paris", "message": {"content": " Paris"}}],
                                    "usage": {"prompt_tokens": 100, "completion_tokens": 8}}).encode())

    def log_message(self, *args):
        pass


srv = http.server.ThreadingHTTPServer(("127.0.0.1", a.server_port), H)
log("server ready")
srv.serve_forever()
''' % (OBSERVED,)

# The engine loop the hook's `engine` row triggers on, with three of its span targets.
ENGINE_CORE = '''
import os, time


class EngineCore:
    def busy_loop(self):
        ppid = os.getppid()
        while os.getppid() == ppid:
            self.pull_and_process_input_queue()
            self._process_engine_step_inner()
            self._wait_for_input()

    def pull_and_process_input_queue(self):
        return None

    def _process_engine_step_inner(self):  # 5 ms of CPU a step, about 9 clock ticks a second at 18 steps
        end = time.process_time() + 0.005
        while time.process_time() < end:
            pass

    def _wait_for_input(self):
        time.sleep(0.05)
'''

# atom.utils: the ATOM checkout's tracepoint module when a PYTHONPATH entry has one, else this tree's stand-in.
UTILS = '''
import os, sys

__path__[:0] = [d for p in sys.path if p and os.path.isfile(os.path.join(d := os.path.join(p, "atom", "utils"),
                                                                         "tracepoints.py")) and d not in __path__]
'''
# The interface atom.utils.tracepoints gives the hook: ON, NAMES, arm(sink), disarm(), note(kind, a, b).
TRACEPOINTS = '''
ON = False
NAMES = {}
_sink = None


def note(kind, a=0, b=0):
    if ON:
        _sink(kind, a, b)


def arm(sink):
    global _sink, ON
    _sink, ON = sink, True


def disarm():
    global _sink, ON
    ON, _sink = False, None
'''


def fake_tree(root: Path) -> Path:
    """harness_fixture's fake ATOM tree, its server serving OBSERVED and its engine the hook's trigger."""
    tree = hf.atom_tree(root)
    (tree / "atom/entrypoints/openai_server.py").write_text(SERVER)
    (tree / "atom/model_engine/__init__.py").write_text("")
    (tree / "atom/model_engine/engine_core.py").write_text(ENGINE_CORE)
    (tree / "atom/utils").mkdir()
    (tree / "atom/utils/__init__.py").write_text(UTILS)
    (tree / "atom/utils/tracepoints.py").write_text(TRACEPOINTS)
    return tree


def run(argv, env, **kw) -> subprocess.CompletedProcess:
    r = subprocess.run([sys.executable, *map(str, argv)], env=env, capture_output=True, text=True, timeout=600,
                       check=False, **kw)
    assert r.returncode == 0, (argv, r.stdout[-3000:], r.stderr[-3000:])
    return r


def hook_env(env: dict, spans_root: Path) -> dict:
    """`hostview env`'s exports, PYTHONPATH extending the server's own (the ATOM checkout)."""
    out = {}
    for line in run(["-m", "hostview", "env", "--node", "N0", "--spans-root", spans_root], env).stdout.splitlines():
        if line.startswith("export "):
            for kv in shlex.split(line[7:].split("   #")[0]):
                k, _, v = kv.partition("=")
                out[k] = v.replace("${PYTHONPATH:+:$PYTHONPATH}", f":{atom_root()}")
    return out


def chain(tmp: Path, spans: bool, austin: Path | None = None) -> tuple[Path, dict, dict]:
    """One L1 run with the host view, austin when given: (run dir, the server's recorded environment, the commands'
    environment)."""
    path = os.pathsep.join(d for d in os.environ["PATH"].split(os.pathsep)
                           if not os.access(os.path.join(d, "prometheus"), os.X_OK))
    env = {k: v for k, v in os.environ.items() if k != "ATOMESH_PROMETHEUS_BIN"}
    env.update(PATH=path, PYTHONPATH=os.pathsep.join(filter(None, [str(SKILL), os.environ.get("PYTHONPATH")])))
    assert shutil.which("prometheus", path=path) is None
    t = hf.tools(tmp / "tools")
    port, slog, rd = hf.free_port(), tmp / "server.log", tmp / "run"
    server_env = {"ATOM_PROCESS_NAME_PREFIX": PREFIX, **(hook_env(env, tmp / "spans") if spans else {})}
    with pytest.MonkeyPatch.context() as mp:  # the user's server: no ATOM_SYSPROF_ name but the hook's own
        for k in [k for k in os.environ if k.startswith("ATOM_SYSPROF_")]:
            mp.delenv(k)
        srv = hf.start_server(fake_tree(tmp / "atomtree"), port, slog, env=server_env)
    rec = None
    try:
        fake = hf.roots(tmp / "host", srv)
        spec = tmp / "spec.toml"
        assert "[ok] analysis: trace_processor" in run(["-m", "hostview", "init", "--observe", "-o", spec],
                                                         env).stdout
        draft = tomllib.loads(spec.read_text())  # the user's edits: the host, its node and server, a short scrape
        hf.write(spec, {"gate": draft["gate"], "load": {**draft["load"], "aiperf": t["aiperf"], "poll_s": 0.3},
                        "record": {"scrape_interval_s": 1.0, "tail_s": 0.5, "gpuclk": False, "title_prefix": PREFIX,
                                   "austin": str(austin or "")},
                        "hosts": [{"name": "A", "exec": hf.ssh(t, skew_ns=SKEW_US * 1000), **fake}],
                        "nodes": [{"name": "N0", "host": "A", **fake}],
                        "servers": [{"name": "srv", "role": "standalone", "url": f"http://127.0.0.1:{port}"}],
                        "services": [], "router": None})
        adir = rd / "inputs" / "aiperf"
        rec = subprocess.Popen([sys.executable, "-m", "hostview", "record", rd, "--spec", spec, "--aiperf-dir", adir,
                                "--confirm", "--wait-s", "180", "--growth-s", "0.5"], env=env,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        state = rd / "host" / "state.json"
        hf.wait_for(lambda: state.exists() and "aiperf_started" in json.loads(state.read_text()), "AIPerf awaited", rec)
        run([*t["aiperf"][1:], "profile", "--url", f"http://127.0.0.1:{port}", "--concurrency", "4",
             "--benchmark-duration", PHASE_S, "--output-artifact-dir", adir], env)
        assert rec.wait(timeout=300) == 0, (rd / "host" / "record.log").read_text()[-3000:]
        assert not (rd / "artifacts").exists()  # the recorder exits once packed: L1 analyses after its report
    finally:
        hf.stop(srv)
        if rec is not None and rec.poll() is None:
            os.killpg(rec.pid, 9)
            rec.wait()
    recorded_env = json.loads((rd / "host" / "launch" / "srv.json").read_text())["env"]
    run([SKILL / "l1_report.py", rd], env)
    analyzed = run(["-m", "hostview", "analyze", rd], env).stdout
    assert analyzed.startswith("ok"), analyzed
    host = json.loads((rd / "artifacts" / "host" / "host.json").read_text())
    off = {c["host"]: (c["start_us"] + c["end_us"]) / 2 for c in host["clocks"]}["A"]
    run([SKILL / "l1_timeline.py", "--aiperf", adir / "profile_export.jsonl", "--report",
         rd / "inputs" / "report-data.json", "--out", rd / "artifacts", "--aiperf-offset-us", off,
         "--aiperf-log", adir / "logs" / "aiperf.log", "--anomalies"], env)
    out = json.loads((rd / "artifacts" / "l1_breakdown.json").read_text())
    manifest = json.loads((rd / "host" / "run.json").read_text())
    block = {"layer": "l1", "inputs": ["inputs/aiperf", "inputs/report-data.json"],
             "clock_offsets": [{"host": c["host"], "offset_us": (c["start_us"] + c["end_us"]) / 2,
                                "uncertainty_us": c["uncertainty_us"], "method": c["method"]} for c in host["clocks"]],
             "intrusions": manifest["intrusions"], **out}
    (rd / "findings.md").write_text(f"# L1\n\n```json\n{json.dumps(block, indent=1)}\n```\n")
    assert run([ROOT / "tools" / "accept.py", "l1", rd], env).stdout == ""
    return rd, recorded_env, env


def leftovers(tmp: Path) -> list[str]:
    """Processes still titled with this test's prefix, or running from its directory (the observers)."""
    r = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, check=True)
    return [x for x in r.stdout.splitlines() if f"{PREFIX}::" in x or str(tmp) in x]


def test_the_default_host_view_on_a_live_chain(tp_bin, tmp_path):
    rd, recorded_env, env = chain(tmp_path, spans=False)
    b = read_findings(rd)
    assert (b["host"]["spans"], b["timeline"]) == (False, "artifacts/l1_timeline.pftrace.gz")
    assert not [k for k in recorded_env if k.startswith("ATOM_SYSPROF_")]
    assert (b["host"]["tp_state"], b["host"]["records_lost"]) == (None, None)
    ov = tmp_path / "ov"
    run([ROOT / "skills" / "overview" / "overview.py", "--lang", "en", "--out", ov, rd], env)
    assert run([ROOT / "tools" / "accept.py", "overview", ov], env).stdout == ""
    assert 'data-host="spans">off<' in (ov / "overview.html").read_text()
    assert leftovers(tmp_path) == []


def test_span_mode_on_a_live_chain(tp_bin, tmp_path):
    rd, recorded_env, _ = chain(tmp_path, spans=True)
    b = read_findings(rd)
    assert recorded_env["ATOM_SYSPROF_SPANS"] == "1"
    assert b["host"]["spans"] is True and b["host"]["roles"]
    assert b["host"]["tp_state"].startswith("armed (") and b["host"]["tp_state"].endswith("/tracepoints.py)")
    assert b["host"]["records_lost"] == 0
    assert leftovers(tmp_path) == []


def test_a_default_live_chain_samples_the_server_processes_cpu_by_title_without_austin(tp_bin, tmp_path):
    rd, _, _ = chain(tmp_path, spans=False, austin=hf.fake_austin(tmp_path / "austin"))
    nd = rd / "host" / "nodes" / "N0"
    procs = [json.loads(x) for x in (nd / "procs.jsonl").read_text().splitlines()]
    assert [(p["role"], p["role_from"], p["title"].split()[0], "drain" in p, p["mojo"]) for p in procs] == [
        ("engine", "title", f"{PREFIX}::EngineCore", False, None)]
    assert [len((nd / procs[0][k]).read_text().splitlines()) > 2 for k in ("threads_csv", "proc_csv")] == [True, True]
    assert list(nd.glob("samples/*.mojo")) == [] and not (nd / "spans").exists()
    (c,) = [i for i in json.loads((rd / "host" / "run.json").read_text())["intrusions"] if i["kind"] == "collection"]
    assert "austin" not in c["what"]
    assert "pre-check [note] austin on N0: off: no armed server on the node" in (rd / "host" / "record.log").read_text()
    card = (rd / "artifacts" / "host" / "card.md").read_text().splitlines()
    cpu = card[card.index("## processes (CPU)") + 4:]  # its table rows, after the header and rule
    assert sorted(x.split(" | ")[0] for x in cpu[:cpu.index("")]) == ["| S0-A · API server", "| S0-A · EngineCore"]
    assert [x for x in card if x.startswith("| stacks (N0) |")] == [
        "| stacks (N0) | M-AUS | not measured: no stack samples (austin off: it runs in span mode only) |"]
    assert leftovers(tmp_path) == []

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Fakes for the harness tests (generic, synthetic): an ATOM tree whose ``atom.entrypoints.openai_server`` is a tiny
HTTP server (/health, /v1/models, /v1/completions, /v1/chat/completions, /metrics; ``[atom HH:MM:SS]`` log lines;
children titled ATOM::), an AIPerf that writes a valid artifact dir over a few seconds, ssh / docker exec stand-ins
that shift the stamp loop by a known skew, and a systemd-run stand-in."""

import json
import os
import socket
import sys
import time
from pathlib import Path

import host_fixture

PY = sys.executable
SHA = "0123456789abcdef0123456789abcdef01234567"

SERVER = r'''
import argparse, http.server, json, os, subprocess, sys, threading, time

ap = argparse.ArgumentParser()
ap.add_argument("--server-port", type=int, default=8000)
ap.add_argument("--model", default="fake-model")
ap.add_argument("-tp", "--tensor-parallel-size", type=int, default=1)
ap.add_argument("--kv-transfer-config")
a, _ = ap.parse_known_args()


def log(msg):
    print(f"[atom {time.strftime('%H:%M:%S')}] {msg}", flush=True)


log(f"fake ATOM server starting on {a.server_port}")
if os.environ.get("FAKE_ATOM_FATAL"):
    time.sleep(0.5)
    print("Traceback (most recent call last):", flush=True)
    time.sleep(600)
WAIT = "import os, time\nppid = os.getppid()\nwhile os.getppid() == ppid: time.sleep(0.2)\n"
kids = [subprocess.Popen(["ATOM::EngineCore", "-c", WAIT], executable=sys.executable)]
kids += [subprocess.Popen([f"ATOM::TP{i}", "-c", WAIT], executable=sys.executable)
         for i in range(a.tensor_parallel_size)]
if os.environ.get("FAKE_ATOM_DETACH"):  # a detached child that keeps the run marker (a weight-cache-like daemon)
    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"], start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
C = {"n": 0, "prompt": 0, "gen": 0, "steps": 0, "rows": 0}
lock = threading.Lock()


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
                c = dict(C)
            text = ("# TYPE atom:requests_finished_total counter\n"
                    f"atom:requests_finished_total {c['n']}\natom:prompt_tokens_total {c['prompt']}\n"
                    f"atom:generation_tokens_total {c['gen']}\natom:requests_running 0\natom:requests_waiting 0\n"
                    "atom:kv_cache_usage_ratio 0.1\n"
                    f'atom:decode_batch_size_sum{{dp_rank="0"}} {c["rows"]}\n'
                    f'atom:decode_batch_size_count{{dp_rank="0"}} {c["steps"]}\n')
            return self.reply(200, text.encode())
        self.reply(404, b"")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path not in ("/v1/completions", "/v1/chat/completions") or body.get("model") != a.model:
            return self.reply(400, b"bad request")
        n = int(body.get("max_tokens") or 8)
        with lock:
            C["n"] += 1
            C["prompt"] += 100
            C["gen"] += n
            C["steps"] += n
            C["rows"] += n
            k = C["n"]
        log(f"Scheduled prefill batch: 1 reqs, 100 new tokens (done: [{k}], new: [{k}])")
        if k == 3:
            log(f"KV receive failed for request r{k}; aborting it")
        self.reply(200, json.dumps({"choices": [{"text": " Paris", "message": {"content": " Paris"}}],
                                    "usage": {"prompt_tokens": 100, "completion_tokens": n}}).encode())

    def log_message(self, *args):
        pass


time.sleep(float(os.environ.get("FAKE_ATOM_START_S", "0.3")))
srv = http.server.ThreadingHTTPServer(("127.0.0.1", a.server_port), H)
log("server ready")
srv.serve_forever()
'''

AIPERF = r'''
import argparse, datetime, json, os, sys, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("cmd")
ap.add_argument("--url", required=True)
ap.add_argument("--concurrency", type=int, required=True)
ap.add_argument("--benchmark-duration", type=float, required=True)
ap.add_argument("--slice-duration", type=float)
ap.add_argument("--output-artifact-dir", required=True)
ap.add_argument("--warmup-request-count", type=int, default=2)
ap.add_argument("--model", default="fake-model")
a, _ = ap.parse_known_args()
C = a.concurrency
knob = lambda k: json.loads(os.environ.get(k) or "{}").get(str(C))
out = a.output_artifact_dir
os.makedirs(f"{out}/logs", exist_ok=True)
logf = open(f"{out}/logs/aiperf.log", "a")
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def log(msg, level="NOTICE", logger="PhaseRunner"):
    t = time.time()
    stamp = datetime.datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S") + f".{int(t * 1000) % 1000:03d}"
    logf.write(f"{stamp} - {logger} - {level} - {msg}\n")
    logf.flush()
    print(f"{stamp[11:]} {level} {msg}", flush=True)


time.sleep(float(os.environ.get("FAKE_AIPERF_DELAY", "0")))
log("Starting AIPerf System", "INFO", "aiperf.cli_runner")
isl = knob("FAKE_AIPERF_ISL") or 100 * C
err_frac = knob("FAKE_AIPERF_ERRORS") or 0.0
recs = []


def request(phase, i):
    t0 = time.time_ns()
    body = json.dumps({"model": a.model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}).encode()
    req = urllib.request.Request(a.url + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with opener.open(req, timeout=10) as r:
        r.read()
    t1 = time.time_ns()
    md = {"x_request_id": f"{phase}-{i}", "x_correlation_id": f"s{i % 3}", "conversation_id": f"c{i % 3}",
          "turn_index": i // 3, "benchmark_phase": phase, "credit_issued_ns": t0 - 1000, "request_start_ns": t0,
          "request_end_ns": t1, "was_cancelled": False, "agent_depth": 0}
    ms = (t1 - t0) / 1e6
    mt = {"input_sequence_length": {"value": isl}, "output_sequence_length": {"value": 8},
          "time_to_first_token": {"value": ms / 2}, "inter_token_latency": {"value": ms / 16},
          "request_latency": {"value": ms}}
    rec = {"metadata": md, "metrics": mt}
    if phase == "profiling" and err_frac and (i % 100) < err_frac * 100:
        for k in ("time_to_first_token", "inter_token_latency", "output_sequence_length"):
            mt.pop(k)
        rec["error"] = {"type": "RequestError", "message": "upstream 503"}
    recs.append(rec)
    return t0, t1


w0 = time.time_ns()
log(f"Phase warmup (warmup) started | target: {a.warmup_request_count} requests")
for i in range(a.warmup_request_count):
    request("warmup", i)
w1 = time.time_ns()
log(f"Phase warmup (warmup) complete | completed={a.warmup_request_count:,}, cancelled=0, errors=0")
p0 = time.time_ns()
log("Phase profiling (profiling) started | target: duration")
if knob("FAKE_AIPERF_HANG"):
    time.sleep(3600)
if knob("FAKE_AIPERF_ABORT"):
    log("Run aborted: too many failed requests", "ERROR", "aiperf.controller")
    time.sleep(3600)
end, i = time.time() + a.benchmark_duration, 0
while time.time() < end:
    request("profiling", i)
    i += 1
    time.sleep(0.05)
p1 = time.time_ns()
prof = [r for r in recs if r["metadata"]["benchmark_phase"] == "profiling"]
errs = sum(1 for r in prof if "error" in r)
log(f"Phase profiling (profiling) complete | completed={len(prof) - errs:,}, cancelled=0, errors={errs:,} "
    f"| elapsed={(p1 - p0) / 1e9:.2f}s")
with open(f"{out}/profile_export.jsonl", "w") as f:
    f.write("".join(json.dumps(r) + "\n" for r in recs))
tok = sum(isl + 8 for r in prof if "error" not in r)
phases = [{"name": "warmup", "kind": "warmup", "concurrency": C}, {"name": "profiling", "kind": "profiling",
                                                                   "concurrency": C}]
json.dump({"aiperf_version": "0.12.0", "input_config": {"phases": phases},
           "total_token_throughput": {"avg": tok / ((p1 - p0) / 1e9)}}, open(f"{out}/profile_export_aiperf.json", "w"))
json.dump({"summary": {"phase_time_ranges": {"warmup": {"start_ns": w0, "end_ns": w1},
                                             "profiling": {"start_ns": p0, "end_ns": p1}}}},
          open(f"{out}/server_metrics_export.json", "w"))
log("Exporting results", "INFO", "aiperf.exporter")
'''

# ssh joins its words into one remote shell line; docker exec runs its argv. A skew (ns) shifts each stamp.
PREFIX = r'''
import os, subprocess, sys
skew, kind, args = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
if kind == "ssh":
    while args[0].startswith("-"):
        args = args[2:] if args[0] in ("-o", "-l", "-p") else args[1:]
    argv = ["sh", "-c", " ".join(args[1:])]
else:
    args = args[1:]
    while args[0].startswith("-"):
        args = args[1:]
    argv = args[1:]
if not skew or "stamp-loop" not in " ".join(argv):
    os.execvp(argv[0], argv)
loop = subprocess.Popen(argv, stdout=subprocess.PIPE)
for line in loop.stdout:
    sys.stdout.write(f"{int(line) + skew}\n")
    sys.stdout.flush()
'''

SYSTEMD_RUN = r'''#!/bin/sh
# systemd-run --user --scope ... -- CMD: runs CMD (records the options)
echo "$@" >> "$(dirname "$0")/systemd-run.calls"
while [ $# -gt 0 ] && [ "$1" != "--" ]; do shift; done
shift
exec "$@"
'''


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def atom_tree(root: Path) -> Path:
    """A fake ATOM checkout: atom/entrypoints/openai_server.py (the server), arg_utils.py, interactivity.py, .git."""
    (root / "atom/entrypoints").mkdir(parents=True)
    (root / "atom/model_engine").mkdir(parents=True)
    (root / "atom/__init__.py").write_text("")
    (root / "atom/entrypoints/__init__.py").write_text("")
    (root / "atom/entrypoints/openai_server.py").write_text(SERVER)
    (root / "atom/model_engine/arg_utils.py").write_text(
        "class EngineArgs:\n    max_num_seqs: int = 256\n\n\ndef add(parser):\n"
        "    parser.add_argument('--max-num-batched-tokens', type=int, default=8192)\n")
    (root / ".github/scripts/atomesh").mkdir(parents=True)
    (root / ".github/scripts/atomesh/interactivity.py").write_text(host_fixture.INTERACTIVITY)
    (root / ".git").mkdir()
    (root / ".git/HEAD").write_text("ref: refs/heads/main\n")
    (root / ".git/packed-refs").write_text(f"{SHA} refs/heads/main\n")
    return root


def tools(root: Path) -> dict:
    """aiperf.py, prefix.py and a bin/ with systemd-run, under root."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "aiperf.py").write_text(AIPERF)
    (root / "prefix.py").write_text(PREFIX)
    (root / "bin").mkdir(exist_ok=True)
    (root / "bin/systemd-run").write_text(SYSTEMD_RUN)
    (root / "bin/systemd-run").chmod(0o755)
    return {"aiperf": [PY, str(root / "aiperf.py")], "prefix": str(root / "prefix.py"), "bin": str(root / "bin")}


def ssh(t: dict, skew_ns: int = 0, host: str = "host-a") -> list[str]:
    return [PY, t["prefix"], str(skew_ns), "ssh", "-o", "BatchMode=yes", host]


def docker(t: dict, ctr: str = "ctr-a") -> list[str]:
    return [PY, t["prefix"], "0", "docker", "exec", "-i", ctr]


def start_server(tree: Path, port: int, log: Path, env: dict | None = None, tp: int = 1, kv: str | None = None):
    """A fake server the user started (attach / observe), stdout to ``log``."""
    import subprocess

    argv = [PY, "-m", "atom.entrypoints.openai_server", "--server-port", str(port), "--model", "fake-model", "-tp",
            str(tp)] + (["--kv-transfer-config", kv] if kv else [])
    e = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    e.update(env or {})
    with open(log, "ab") as f:
        p = subprocess.Popen(argv, cwd=tree, env=e, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    wait_http(f"http://127.0.0.1:{port}/health")
    return p


def wait_http(url: str, timeout: float = 30.0) -> None:
    import urllib.request

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    end = time.time() + timeout
    while time.time() < end:
        try:
            with opener.open(url, timeout=2) as r:
                if r.status == 200:
                    return
        except OSError:
            time.sleep(0.1)
    raise TimeoutError(url)


def stop(p) -> None:
    import signal

    if p.poll() is None:
        os.killpg(p.pid, signal.SIGKILL)
    p.wait(timeout=30)


def write(path: Path, d: dict) -> Path:
    """A spec dict (partial tables) as TOML."""
    from hostview.harness import spec

    path.write_text(spec.dump(d))
    return path


def fast(mode: str, run_dir: Path, t: dict, **kw) -> dict:
    """A spec skeleton with short windows: the tables the tests fill."""
    d = {"run": {"dir": str(run_dir / "sysprof-{utc}"), "mode": mode, "analyze": "off"},
         "gate": {"confirm": "given", "authority": "the harness test"},
         "record": {"scrape_interval_s": 1.0, "tail_s": 0.5, "gpuclk": False},
         "load": {"aiperf": t["aiperf"], "args": ["--model", "fake-model"], "warmup": ["--warmup-request-count", "2"],
                  "duration_s": 2.0, "slack_s": 120.0, "poll_s": 0.3, "watchdog_s": 60.0, "abort_grace_s": 1.0},
         "sweep": {"concurrency": [2, 4]}, "hosts": [], "nodes": [], "servers": [], "services": [], "launchers": [],
         "router": None}
    for k, v in kw.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            d[k].update(v)
        else:
            d[k] = v
    return d


def records(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]

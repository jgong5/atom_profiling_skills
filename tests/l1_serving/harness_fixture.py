# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Fakes for the harness tests (generic, synthetic): an ATOM tree whose ``atom.entrypoints.openai_server`` is a tiny
HTTP server (/health, /v1/models, /v1/completions, /v1/chat/completions, /metrics; ``[atom HH:MM:SS]`` log lines;
children titled ATOM::), an AIPerf that writes a valid artifact dir over a few seconds, an ssh stand-in that shifts
the stamp loop by a known skew, a sysfs tree with two GPUs, a procfs holding only the test's own processes, so
no test reads this host's, and an austin that writes MOJO samples without attaching."""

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
WAIT = "import os, time\nppid = os.getppid()\nwhile os.getppid() == ppid: time.sleep(0.2)\n"
kids = [subprocess.Popen(["ATOM::EngineCore", "-c", WAIT], executable=sys.executable)]
kids += [subprocess.Popen([f"ATOM::TP{i}", "-c", WAIT], executable=sys.executable)
         for i in range(a.tensor_parallel_size)]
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
ap.add_argument("--wait-for-scrapes")
ap.add_argument("--scrape-target", default="srv0")
a, _ = ap.parse_known_args()
C = a.concurrency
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


log("Starting AIPerf System", "INFO", "aiperf.cli_runner")
isl = 100 * C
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
    recs.append({"metadata": md, "metrics": mt})
    return t0, t1


w0 = time.time_ns()
log(f"Phase warmup (warmup) started | target: {a.warmup_request_count} requests")
for i in range(a.warmup_request_count):
    request("warmup", i)
w1 = time.time_ns()
log(f"Phase warmup (warmup) complete | completed={a.warmup_request_count:,}, cancelled=0, errors=0")
p0 = time.time_ns()
log("Phase profiling (profiling) started | target: duration")
end, i = time.time() + a.benchmark_duration, 0


def scrapes_ready():
    if not a.wait_for_scrapes:
        return True
    try:
        with open(a.wait_for_scrapes) as f:
            lines = f.readlines()
    except FileNotFoundError:
        return False
    values = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:  # the scraper may still be writing its last row
            continue
        value = (row.get("m") or {}).get('atom:decode_batch_size_count{dp_rank="0"}')
        if row.get("target") == a.scrape_target and row.get("t", 0) > p0 / 1e9 and value is not None:
            if not values or value > values[-1]:
                values.append(value)
    # Three counter samples yield two rates and a complete rate interval inside
    # the profiling window, even when SCHED_IDLE delays the metrics process.
    return len(values) >= 3


while time.time() < end or not scrapes_ready():
    if time.time_ns() - p0 > max(a.benchmark_duration + 30, 30) * 1e9:
        raise RuntimeError("timed out waiting for three increasing in-window metric scrapes")
    request("profiling", i)
    i += 1
    time.sleep(0.05)
p1 = time.time_ns()
prof = [r for r in recs if r["metadata"]["benchmark_phase"] == "profiling"]
log(f"Phase profiling (profiling) complete | completed={len(prof):,}, cancelled=0, errors=0 "
    f"| elapsed={(p1 - p0) / 1e9:.2f}s")
with open(f"{out}/profile_export.jsonl", "w") as f:
    f.write("".join(json.dumps(r) + "\n" for r in recs))
tok = len(prof) * (isl + 8)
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

# austin -V's line, or a MOJO stream: the -p process's MainThread in busy_loop every -i until SIGINT or the process ends
AUSTIN = r'''#!%s
import os, signal, sys, time

STACK, FRAME, FRAME_REF, METRIC_TIME, STRING, METADATA = %r
if "-V" in sys.argv:
    print("austin 4.1.0 (fake)")
    sys.exit(0)
pid, iv = int(sys.argv[sys.argv.index("-p") + 1]), int(sys.argv[sys.argv.index("-i") + 1].removesuffix("us"))
stop = []
signal.signal(signal.SIGINT, lambda *_: stop.append(1))


def vi(n):
    out = [n & 0x3F | (0x80 if n >> 6 else 0)]
    n >>= 6
    while n:
        out.append(n & 0x7F | (0x80 if n >> 7 else 0))
        n >>= 7
    return bytes(out)


defs = bytes([STRING]) + vi(2) + b"engine_core.py\0" + bytes([STRING]) + vi(3) + b"busy_loop\0"
defs += bytes([FRAME]) + vi(1) + vi(2) + vi(3) + vi(1) + vi(0) * 3
out, k = sys.stdout.buffer, 0
out.write(b"MOJ" + vi(3))
while not stop:
    try:
        os.kill(pid, 0)
    except OSError:
        break
    out.write(bytes([STACK]) + vi(pid) + vi(0) + b"MainThread\0" + (defs if k == 0 else b"") + bytes([FRAME_REF])
              + vi(1) + bytes([METRIC_TIME]) + vi(iv))
    out.flush()
    k += 1
    time.sleep(iv / 1e6)
out.write(bytes([METADATA]) + b"duration\0" + str(k * iv).encode() + b"\0")
'''


def fake_austin(path: Path) -> Path:
    """An executable austin stand-in (AUSTIN) at path."""
    from hostview.sampling import mojo as mj

    path.write_text(AUSTIN % (PY, (mj.STACK, mj.FRAME, mj.FRAME_REF, mj.METRIC_TIME, mj.STRING, mj.METADATA)))
    path.chmod(0o755)
    return path


def wait_for(cond, what: str, proc=None, deadline_s: float = 120.0) -> None:
    """Until cond() holds, while proc (when given) runs; an assertion after deadline_s."""
    end = time.monotonic() + deadline_s
    while not cond():
        assert proc is None or proc.poll() is None, f"{what}: the process waited on exited ({proc.returncode})"
        assert time.monotonic() < end, f"{what}: not within {deadline_s:g} s"
        time.sleep(0.1)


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
    """aiperf.py and prefix.py under root."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "aiperf.py").write_text(AIPERF)
    (root / "prefix.py").write_text(PREFIX)
    return {"aiperf": [PY, str(root / "aiperf.py")], "prefix": str(root / "prefix.py")}


def ssh(t: dict, skew_ns: int = 0, host: str = "host-a") -> list[str]:
    return [PY, t["prefix"], str(skew_ns), "ssh", "-o", "BatchMode=yes", host]


def start_server(tree: Path, port: int, log: Path, env: dict | None = None, tp: int = 1, kv: str | None = None):
    """A fake server the user started, stdout to ``log``."""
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


def fast(t: dict, **kw) -> dict:
    """A spec skeleton with short windows: the tables the tests fill."""
    d = {"run": {"analyze": "off"},
         "gate": {"confirm": "given", "authority": "the harness test"},
         "record": {"scrape_interval_s": 1.0, "tail_s": 0.5, "gpuclk": False},
         "load": {"aiperf": t["aiperf"], "duration_s": 2.0, "poll_s": 0.3}, "hosts": [], "nodes": [], "servers": [],
         "services": [], "router": None}
    for k, v in kw.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            d[k].update(v)
        else:
            d[k] = v
    return d


def fake_gpus(root: Path) -> Path:
    """A sysfs tree with two GPUs (drm and KFD topology): 05:00.0 idle, 15:00.0 busy."""
    sysfs = root / "sys"
    for i, (pci, busy, vram, uid, loc, gid) in enumerate([("0000:05:00.0", 0, 300, 0x1111, 0x0500, "1001"),
                                                          ("0000:15:00.0", 87, 51200, 0x2222, 0x1500, "1002")]):
        dev = sysfs / "devices" / pci
        dev.mkdir(parents=True)
        (dev / "gpu_busy_percent").write_text(f"{busy}\n")
        (dev / "mem_info_vram_used").write_text(f"{vram << 20}\n")
        (sysfs / "class/drm" / f"card{i}").mkdir(parents=True)
        os.symlink(dev, sysfs / "class/drm" / f"card{i}" / "device")
        node = sysfs / "class/kfd/kfd/topology/nodes" / str(i + 1)
        node.mkdir(parents=True)
        (node / "gpu_id").write_text(f"{gid}\n")
        (node / "properties").write_text(f"cpu_cores_count 0\ndomain 0\nlocation_id {loc}\nunique_id {uid}\n")
    return sysfs


def proc_view(root: Path, *procs) -> Path:
    """A procfs holding only the trees of the given processes (links to their /proc entries) and self, so an agent or
    a sampler reading it sees no other process of this host."""
    root.mkdir(parents=True)
    os.symlink("/proc/self", root / "self")
    todo = [p.pid for p in procs]
    while todo:
        pid = todo.pop()
        os.symlink(f"/proc/{pid}", root / str(pid))
        todo += map(int, Path(f"/proc/{pid}/task/{pid}/children").read_text().split())
    return root


def roots(root: Path, *procs) -> dict:
    """A host's or node's spec keys: a procfs of the given processes' trees and the two-GPU sysfs."""
    return {"procfs": str(proc_view(root / "proc", *procs)), "sysfs": str(fake_gpus(root))}

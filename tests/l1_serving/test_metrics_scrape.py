# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""runtime/atom_sysprof_metrics.py against a local /metrics server: keep-list, per-target stamps, error
records, a counter reset recorded as served, the default-off mooncake kind, gzip at stop."""

import gzip
import http.server
import importlib.util
import json
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

RUNTIME = Path(__file__).resolve().parents[2] / "skills" / "l1-serving" / "runtime"
spec = importlib.util.spec_from_file_location("sysprof_rt_metrics", RUNTIME / "atom_sysprof_metrics.py")
metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)

SERVER_TEXT = """\
# HELP atom:requests_running Running requests.
# TYPE atom:requests_running gauge
atom:requests_running{engine="0"} 3
# TYPE atom:prompt_tokens_total counter
atom:prompt_tokens_total{engine="0"} PROMPT
# TYPE atom:request_queue_time_seconds histogram
atom:request_queue_time_seconds_bucket{le="0.1"} 4
atom:request_queue_time_seconds_bucket{le="+Inf"} 5
atom:request_queue_time_seconds_sum 0.7
atom:request_queue_time_seconds_count 5
# TYPE atom:time_to_first_token_seconds histogram
atom:time_to_first_token_seconds_bucket{le="1.0"} 5
atom:time_to_first_token_seconds_sum 2.5
atom:time_to_first_token_seconds_count 5
atom:prompt_tokens_created 1.7e9
atom:itl_summary{quantile="0.9"} 0.02
atom:itl_summary_sum 1.0
atom:kv_cache_usage_ratio NaN
atom:pd_kv_transfer_seconds_count{outcome="ok"} 7 1700000000000
atom:pd_kv_transfer_seconds_bucket{outcome="ok",le="0.5"} 6
process_cpu_seconds_total 12.5
python_gc_objects_collected_total{generation="0"} 100
"""
ROUTER_TEXT = """\
mesh_router_requests_total{route="/v1/chat/completions"} 42
mesh_router_ttft_seconds_bucket{le="1"} 3
mesh_router_ttft_seconds_sum 1.5
mesh_router_ttft_seconds_count 3
atom:unrelated_on_router 1
"""
MASTER_TEXT = "master_allocated_bytes 1e9\nmaster_put_start_recovery_duration_us_bucket{le=\"10\"} 1\nother 1\n"


def prompt_tokens(n: int) -> int:
    return 5 if n == 3 else 1000 * n  # the third fetch sees a counter reset (a restarted server)


def test_keep_list_per_kind():
    got = metrics.parse(SERVER_TEXT.replace("PROMPT", "1000"), "atom")
    assert got == {
        'atom:requests_running{engine="0"}': 3.0,
        'atom:prompt_tokens_total{engine="0"}': 1000.0,
        'atom:request_queue_time_seconds_bucket{le="0.1"}': 4.0,  # one of the three bucket families
        'atom:request_queue_time_seconds_bucket{le="+Inf"}': 5.0,
        "atom:request_queue_time_seconds_sum": 0.7,
        "atom:request_queue_time_seconds_count": 5.0,
        "atom:time_to_first_token_seconds_sum": 2.5,  # its buckets are not kept
        "atom:time_to_first_token_seconds_count": 5.0,
        "atom:itl_summary_sum": 1.0,  # a summary's quantiles are not kept
        'atom:pd_kv_transfer_seconds_count{outcome="ok"}': 7.0,  # a sample timestamp is tolerated
        'atom:pd_kv_transfer_seconds_bucket{outcome="ok",le="0.5"}': 6.0,
    }
    assert metrics.parse(ROUTER_TEXT, "router") == {
        'mesh_router_requests_total{route="/v1/chat/completions"}': 42.0,
        "mesh_router_ttft_seconds_sum": 1.5,
        "mesh_router_ttft_seconds_count": 3.0,
        "atom:unrelated_on_router": 1.0,
    }
    assert metrics.parse(MASTER_TEXT, "mooncake") == {"master_allocated_bytes": 1e9}


def test_targets_formats_and_refusals(tmp_path):
    f = tmp_path / "t.json"
    f.write_text(json.dumps({"prefill": {"url": "http://10.0.0.1:8000", "node": "P", "host": "A", "role": "prefill"},
                             "router": {"url": "http://10.0.0.1:29000/metrics", "kind": "router"}}))
    t = metrics.load_targets(f, ["decode0=http://10.0.0.2:8000/,node=D0,role=decode"])
    assert t["prefill"] == {"url": "http://10.0.0.1:8000/metrics", "kind": "atom", "node": "P", "host": "A",
                            "role": "prefill"}
    assert t["router"]["url"] == "http://10.0.0.1:29000/metrics" and t["router"]["kind"] == "router"
    assert (t["decode0"]["url"], t["decode0"]["node"], t["decode0"]["host"]) == ("http://10.0.0.2:8000/metrics",
                                                                                 "D0", None)
    f.write_text(json.dumps([{"name": "store0", "url": "http://10.0.0.1:9003/metrics", "kind": "mooncake"}]))
    assert metrics.load_targets(f, [])["store0"]["kind"] == "mooncake"
    for bad in (["x=http://h:1,kind=prometheus"], ["x=ftp://h/metrics"], ["x y=http://h:1"],
                ["x=http://h:1", "x=http://h:2"], ["x="]):
        with pytest.raises((ValueError, TypeError)):
            metrics.load_targets(None, bad)


@pytest.fixture
def server():
    hits: dict[str, int] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            n = hits[self.path] = hits.get(self.path, 0) + 1
            if self.path == "/broken":
                self.send_error(500)
                return
            pages = {"/metrics": SERVER_TEXT.replace("PROMPT", str(prompt_tokens(n))),
                     "/router": ROUTER_TEXT, "/master": MASTER_TEXT}
            body = pages[self.path].encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    closed = s.getsockname()[1]
    s.close()  # nothing listens there: a target that is down
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    yield {"prefill": {"url": base, "node": "P", "host": "A", "role": "prefill"},
           "router": {"url": base + "/router", "kind": "router", "node": "P"},
           "broken": {"url": base + "/broken", "node": "D0"},
           "down": {"url": f"http://127.0.0.1:{closed}/metrics", "node": "D1"},
           "store0": {"url": base + "/master", "kind": "mooncake", "node": "P"}}, hits
    srv.shutdown()


def scraper(tmp_path, targets, *extra, stop_after=None, term_after=None):
    tel = tmp_path / "telemetry"
    tel.mkdir(exist_ok=True)
    (tel / "targets.json").write_text(json.dumps(targets))
    rt = shutil.copytree(RUNTIME, tmp_path / "runtime", ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)
    argv = [sys.executable, "-I", str(rt / "atom_sysprof_metrics.py"), "--out", str(tel / "scrape.jsonl"),
            "--stop-file", str(tmp_path / "STOP"), "--targets", str(tel / "targets.json"), "--interval", "0.3",
            "--timeout", "2", *extra]
    t0 = time.time()
    p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if stop_after is not None:
        time.sleep(stop_after)
        (tmp_path / "STOP").touch()
    if term_after is not None:
        time.sleep(term_after)
        p.send_signal(signal.SIGTERM)
    _, err = p.communicate(timeout=60)
    return p.returncode, err, tel, (t0, time.time())


def read_records(tel: Path) -> list[dict]:
    with gzip.open(tel / "scrape.jsonl.gz", "rt") as f:
        return [json.loads(line) for line in f]


def test_scrape_records_errors_and_gzip(tmp_path, server):
    targets, hits = server
    rc, err, tel, (t0, t1) = scraper(tmp_path, targets, stop_after=1.6)
    assert rc == 0, err
    assert "stop (stop-file)" in err and "gzipped to scrape.jsonl.gz" in err
    assert not (tel / "scrape.jsonl").exists()
    recs = read_records(tel)
    by = {}
    for r in recs:
        by.setdefault(r["target"], []).append(r)
    assert set(by) == {"prefill", "router", "broken", "down"}  # mooncake is off by default
    assert "/master" not in hits
    rounds = len(by["prefill"])
    assert rounds >= 3 and all(len(v) == rounds for v in by.values())
    for k in range(rounds):  # one round: the targets in order, each stamped with its own fetch
        ts = [by[n][k]["t"] for n in ("prefill", "router", "broken", "down")]
        assert ts == sorted(ts) and t0 <= ts[0] and ts[-1] <= t1
    p = by["prefill"]
    assert [r["m"]['atom:prompt_tokens_total{engine="0"}'] for r in p] == [prompt_tokens(n + 1) for n in range(rounds)]
    assert all(r["node"] == "P" and r["t_fetch_ms"] >= 0 and "process_cpu_seconds_total" not in r["m"] for r in p)
    assert by["router"][0]["m"]["mesh_router_ttft_seconds_count"] == 3.0
    assert all(set(r) == {"t", "target", "error"} for r in by["down"] + by["broken"])
    assert "HTTPError" in by["broken"][0]["error"] and "500" in by["broken"][0]["error"]
    assert by["down"][0]["error"].startswith(("URLError", "ConnectionRefusedError"))
    listed = json.loads((tel / "targets.json").read_text())
    assert listed["prefill"] == {"url": targets["prefill"]["url"] + "/metrics", "kind": "atom", "node": "P",
                                 "host": "A", "role": "prefill", "keep": metrics.KEEP_VERSION, "scraped": True}
    assert listed["store0"]["scraped"] is False and "--mooncake" in listed["store0"]["note"]


def test_sigterm_then_restart_with_mooncake_appends_a_member(tmp_path, server):
    targets, _hits = server
    rc, err, tel, _ = scraper(tmp_path, targets, term_after=1.0)
    assert rc == 0 and "stop (signal SIGTERM)" in err, err
    first = read_records(tel)
    rc, err, tel, _ = scraper(tmp_path, targets, "--mooncake", "--duration", "0.8")
    assert rc == 0 and "stop (duration)" in err, err
    recs = read_records(tel)  # both gzip members
    assert recs[: len(first)] == first and len(recs) > len(first)
    store = [r for r in recs if r["target"] == "store0"]
    assert store and all(r["m"] == {"master_allocated_bytes": 1e9} for r in store)
    assert all(r["target"] != "store0" for r in first)


def test_no_gzip_keeps_jsonl(tmp_path, server):
    targets, _hits = server
    rc, err, tel, _ = scraper(tmp_path, {"prefill": targets["prefill"]}, "--no-gzip", "--duration", "0.7")
    assert rc == 0, err
    assert not (tel / "scrape.jsonl.gz").exists()
    lines = (tel / "scrape.jsonl").read_text().splitlines()
    assert lines and all(json.loads(x)["target"] == "prefill" for x in lines)


def test_refusals(tmp_path):
    rc, err, tel, _ = scraper(tmp_path, {"store0": {"url": "http://127.0.0.1:1/metrics", "kind": "mooncake"}},
                              "--duration", "0.5")
    assert rc == 2 and "no target to scrape" in err
    assert json.loads((tel / "targets.json").read_text())["store0"]["scraped"] is False
    rc, err, _tel, _ = scraper(tmp_path, {"x": {"url": "http://127.0.0.1:1", "kind": "prometheus"}})
    assert rc == 2 and "kind 'prometheus'" in err
    rc, err, _tel, _ = scraper(tmp_path, {}, "--duration", "0.5")
    assert rc == 2 and "give --targets or --target" in err

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A synthetic perf-kit run directory with generic names, for the kit importer's golden tests.

One producer (PP2 x TP1) on ``node-a1`` with the router, a Store master and the client; one decode (TP2) on
``node-b2``. The point's window crosses UTC midnight, so every log and window reader steps the date. The producer
is named by the kit's CPU-layout probe, the decode by a sysprof ``procs.jsonl``. Every value is made up.
"""

import datetime as dt
import json
from pathlib import Path

UTC = dt.timezone.utc
RUN = "demo-1p1d-20260105233000"
POINT = "C8"
START = dt.datetime(2026, 1, 5, 23, 30, tzinfo=UTC).timestamp()
W0 = dt.datetime(2026, 1, 5, 23, 58, 30, tzinfo=UTC).timestamp()
W1 = W0 + 180.0
TA, TB = W0 - 90.0, W1 + 60.0  # what the samplers cover
CLIENT_START = W0 - 75.0
HOST_P, HOST_D = "node-a1", "node-b2"
S = 1_000_000_000

# host pid, ppid, comm, cmdline, start ticks, cgroup, container pid, probe role, probe key
P_PROCS = [
    (3000, 2999, "python3", "python3 -m atom.entrypoints.openai_server --model /models/demo -tp 1 -pp 2", 1000,
     "/docker/p", 1, "api", ""),
    (3010, 3000, "ATOM::EngineCor", "ATOM::EngineCore_PP0", 1100, "/docker/p", 20, "head", "0"),
    (3011, 3000, "ATOM::EngineCor", "ATOM::EngineCore_PP1", 1101, "/docker/p", 21, "engine", "1"),
    (3020, 3010, "ATOM::TP0", "ATOM::TP0", 1200, "/docker/p", 30, "tp", "0"),
    (3021, 3011, "ATOM::TP0", "ATOM::TP0", 1201, "/docker/p", 31, "tp", "0"),
    (3030, 3020, "ATOM::pd-send-p", "ATOM::pd-send-pp0", 1300, "/docker/p", 40, "pdsend", "0"),
    (3040, 1, "atomesh", "atomesh --port 28000 --prometheus-port 29000", 900, "", None, "", ""),
    (3050, 1, "mooncake_master", "mooncake_master --rpc_port=50051", 800, "", None, "", ""),
    (3060, 1, "aiperf", "aiperf profile --concurrency 8", 1500, "", None, "", ""),
    (3070, 1, "bash", "bash", 700, "", None, "", ""),
]
# host pid, ppid, comm, cmdline, start ticks, cgroup, container pid, collector role, rank
D_PROCS = [
    (4000, 3999, "python3", "python3 -m atom.entrypoints.openai_server --model /models/demo -tp 2", 2000,
     "/docker/d", 1, "api", None),
    (4010, 4000, "ATOM::EngineCor", "ATOM::EngineCore", 2100, "/docker/d", 5, "engine_core", None),
    (4020, 4010, "ATOM::TP0", "ATOM::TP0", 2200, "/docker/d", 6, "runner", 0),
    (4021, 4010, "ATOM::TP1", "ATOM::TP1", 2201, "/docker/d", 7, "runner", 1),
    (4030, 1, "python3", "python3 /opt/tools/monitor.py", 1800, "", None, "", None),
]
P_GPUS = (("0000:05:00.0", "1111"), ("0000:15:00.0", "2222"))
D_GPUS = (("0000:05:00.0", "3333"), ("0000:15:00.0", "4444"))
VM_KEYS = ("compact_stall", "compact_fail", "pgmigrate_success", "pgmigrate_fail", "allocstall_normal",
           "allocstall_movable", "pgmajfault", "thp_fault_fallback")
N_WARM, N_PROF = 6, 34
ERR_503, ERR_NO_ANSWER = 20, 25  # profiling records that fail


def _hms(t: float) -> str:
    return dt.datetime.fromtimestamp(t, UTC).strftime("%H:%M:%S")


def _stamp(t: float, fmt: str) -> str:
    d = dt.datetime.fromtimestamp(t, UTC)
    return d.strftime(fmt) + f".{int(round((t % 1) * 1000)) % 1000:03d}"


def _seconds(a: float, b: float, step: float = 1.0):
    t = a
    while t <= b + 1e-9:
        yield t
        t += step


def _csv(path: Path, header: str, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + "\n" + "".join(",".join(str(x) for x in r) + "\n" for r in rows))


def _records() -> list[dict]:
    """AIPerf records: warm-up then profiling, two session lines with a sub-agent each, two errors."""
    out = []
    for i in range(N_WARM + N_PROF):
        prof = i >= N_WARM
        j = i - N_WARM
        t0 = W0 + 0.2 + 5 * j if prof else W0 - 60 + 9 * i
        dur = 3.0 + (i % 5)
        if prof and j == N_PROF - 1:
            dur = W1 + 0.4 - t0
        sess = "a" if i % 2 else "b"
        turn = i // 4
        md = {"x_request_id": f"req-{i:04d}", "x_correlation_id": f"sess-{sess}-{i // 8}",
              "conversation_id": f"conv-{sess}", "turn_index": turn, "benchmark_phase": "profiling" if prof else "warmup",
              "credit_issued_ns": round((t0 - 0.002 - 0.001 * (i % 3)) * S), "request_start_ns": round(t0 * S),
              "request_ack_ns": round((t0 + 0.05) * S), "request_end_ns": round((t0 + dur) * S), "was_cancelled": False,
              "agent_depth": 1 if i % 7 == 3 else 0}
        if i % 7 == 3:
            md["parent_correlation_id"] = f"sess-{sess}-{max(i // 8 - 1, 0)}"
        isl, osl = 1000 + 50 * i, 100 + i
        mt = {"input_sequence_length": {"value": isl, "unit": "tokens"},
              "output_sequence_length": {"value": osl, "unit": "tokens"},
              "usage_prompt_cache_read_tokens": {"value": 512 if turn else 0, "unit": "tokens"},
              "time_to_first_token": {"value": 300.0 + 10 * i, "unit": "ms"},
              "inter_token_latency": {"value": 20.0 + i % 4, "unit": "ms"},
              "request_latency": {"value": dur * 1000, "unit": "ms"}}
        rec = {"metadata": md, "metrics": mt}
        if prof and j in (ERR_503, ERR_NO_ANSWER):
            for k in ("time_to_first_token", "inter_token_latency", "output_sequence_length"):
                mt.pop(k)
            mt["error_isl"] = {"value": isl, "unit": "tokens"}
            if j == ERR_NO_ANSWER:
                md["request_end_ns"] = md["request_start_ns"]
                mt["request_latency"] = {"value": 0.0, "unit": "ms"}
            rec["error"] = {"code": 503 if j == ERR_503 else None, "type": "RequestError",
                            "message": "upstream 503" if j == ERR_503 else "no answer"}
        out.append(rec)
    return out


AIPERF_EVENTS = [  # (epoch, level, logger, message, source)
    (CLIENT_START + 1.0, "INFO", "aiperf.cli_runner", "Starting AIPerf System", "_single_run.py:64"),
    (W0 - 60.0, "NOTICE", "PhaseRunner", "Phase warmup (warmup) started | target: 6 requests", "runner.py:593"),
    (W0 - 59.5, "INFO", "records_manager", "Credit phase start: warmup", "records_manager.py:998"),
    (W0 - 58.0, "WARNING", "event_loop_monitor",
     "Event loop for worker_0 is taking too long to run. Overhead: 312.40ms", "event_loop_monitor.py:90"),
    (W0 - 3.0, "NOTICE", "PhaseRunner", "Phase warmup (warmup) complete | completed=6, cancelled=0, errors=0 | "
     "elapsed=57.00s", "runner.py:610"),
    (W0 - 0.5, "NOTICE", "PhaseRunner", "Phase profiling (profiling) started | target: 34 requests", "runner.py:593"),
    (W0 - 0.45, "INFO", "records_manager", "Credit phase start: profiling", "records_manager.py:998"),
    (W0 + 40.0, "WARNING", "event_loop_monitor",
     "Event loop for records_manager is taking too long to run. Overhead: 1,250.75ms", "event_loop_monitor.py:90"),
    (W0 + 100.3, "ERROR", "worker_1", "Request req-0026 failed: upstream 503", "worker.py:412"),
    (W0 + 120.0, "WARNING", "worker_2", "Request req-0031 abandoned after 4.0s", "worker.py:530"),
    (W0 + 150.0, "INFO", "PhaseRunner", "Phase profiling progress | returned=30/34 | sent=34 | in_flight=4 | errors=1",
     "runner.py:640"),
    (W1 + 0.5, "NOTICE", "PhaseRunner", "Phase profiling (profiling) sending complete | sent=34, completed=32, "
     "in_flight=2", "runner.py:620"),
    (W1 + 1.0, "NOTICE", "PhaseRunner", "Phase profiling (profiling) complete | completed=32, cancelled=3, errors=2 | "
     "elapsed=181.50s", "runner.py:610"),
]


RANGES = {"profiling": (W0 - 0.502, W1 + 0.997), "warmup": (W0 - 60.003, W0 - 3.004)}  # epoch s


def aiperf_logs(events=AIPERF_EVENTS, gmtoff: int = 0) -> tuple[str, str]:
    """(console capture, logs/aiperf.log) of ``events`` in AIPerf's two formats, the clock ``gmtoff`` s east of UTC."""
    con = "".join(f"{_stamp(t + gmtoff, '%H:%M:%S')} {lv:<8} {msg} ({src})\n" for t, lv, _, msg, src in events)
    dated = "".join(f"{_stamp(t + gmtoff, '%Y-%m-%d %H:%M:%S')} - {lg} - {lv} - {msg}\n" for t, lv, lg, msg, _ in events)
    return con, dated


def write_aiperf_dir(d: Path, records: list[dict] | None = None, events=AIPERF_EVENTS, summary: bool = True,
                     gmtoff: int = 0, ranges: dict | None = RANGES) -> Path:
    """An AIPerf artifact dir: records (a torn last line), logs/aiperf.log and a console capture (clock ``gmtoff``)
    and, with ``summary``, profile_export_aiperf.json and server_metrics_export.json (``ranges``: epoch s)."""
    (d / "logs").mkdir(parents=True, exist_ok=True)
    recs = _records() if records is None else records
    (d / "profile_export.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs) + '{"metadata": {"request_st')
    con, dated = aiperf_logs(events, gmtoff)
    (d / "aiperf.log").write_text(con)
    (d / "logs" / "aiperf.log").write_text(dated)
    if summary:
        phases = [{"name": "warmup", "kind": "warmup", "type": "request_count", "concurrency": 8},
                  {"name": "profiling", "kind": "profiling", "type": "concurrency", "concurrency": 8, "duration": 180.0}]
        (d / "profile_export_aiperf.json").write_text(json.dumps(
            {"aiperf_version": "0.12.0", "input_config": {"phases": phases},
             "run_info": {"cli_command": "aiperf profile --url 'http://127.0.0.1:28000' --concurrency 8"},
             "total_token_throughput": {"unit": "tokens/sec", "avg": 812.5}}, indent=1))
        ranges_ns = {k: {"start_ns": round(a * S), "end_ns": round(b * S)} for k, (a, b) in (ranges or {}).items()}
        (d / "server_metrics_export.json").write_text(json.dumps(
            {"schema_version": "1.1", "aiperf_version": "0.12.0",
             "summary": {"endpoints_configured": ["http://127.0.0.1:28000/metrics"], "phase_time_ranges": ranges_ns},
             "metrics_phase": "profiling", "metrics": {}}, indent=2))
    return d


def _router_log(recs: list[dict]) -> str:
    lines = []

    def add(t: float, level: str, text: str, ansi: bool = False) -> None:
        s = _stamp(t, "%Y-%m-%d %H:%M:%S") + "123"
        lines.append((t, (f"\x1b[2m{s}\x1b[0m" if ansi else s) + f"  {level} {text}\n"))

    for i, r in enumerate(recs):
        md = r["metadata"]
        rid, a, b = md["x_request_id"], md["request_start_ns"] / S, md["request_end_ns"] / S
        add(a + 0.001, "INFO", f'atomesh::server: POST /v1/chat/completions started processing request request_id="{rid}"')
        if i == N_WARM + ERR_503:
            add(b, "ERROR", f'atomesh::server: request failed with status_code=503 request_id="{rid}" latency=2500000')
        elif i == N_WARM + ERR_NO_ANSWER:
            add(a + 4.0, "ERROR", f'atomesh::server: request failed with status_code=504 request_id="{rid}" latency=4000000')
        else:
            if i == N_WARM + 12:
                add(a + 0.5, "WARN", f'atomesh::router::pd: ATOM P/D failed request_id="{rid}" prefill="http://10.0.0.1:8000" '
                                     'error=status: Unavailable, details: GoAway(b"too_many_pings", NO_ERROR)', ansi=True)
            if i == N_WARM + 16:
                add(a + 0.6, "WARN", f'atomesh::router::pd: ATOM P/D failed request_id="{rid}" Decode server error '
                                     'decode="http://10.0.0.2:8000" error=Status { message: "connection closed" }')
            add(b, "INFO", f'atomesh::server: POST /v1/chat/completions finished processing request request_id="{rid}" '
                           f'status_code=200 latency={round((b - a) * 1e6)}')
    add(W0 + 30.0, "INFO", "atomesh::server: GET /metrics finished processing request status_code=200")
    add(W0 + 61.0, "WARN", 'atomesh::router: ATOM Session failed grpc://10.0.0.2:9000 message: "stream reset"')
    add(W0 + 75.0, "WARN", "atomesh::health: worker health check failed for http://10.0.0.2:8000: timeout")
    add(W0 + 90.0, "WARN", "atomesh::router: slow upstream http://10.0.0.1:8000")
    return "".join(x for _, x in sorted(lines, key=lambda y: y[0]))


def _scrape(k: int) -> dict[str, dict[str, float]]:
    """Each target's samples at scrape k (counters grow with k)."""
    pre: dict[str, float] = {}
    for st in ("0", "1"):
        f = 1 + 0.1 * int(st)
        for part, frac in (("gpu_forward", 0.6), ("prepare", 0.1), ("launch", 0.05), ("send", 0.02),
                           ("recv_wait", 0.1), ("loop_util", 0.7), ("loop_idle", 0.2)):
            pre[f'atom:pp_stage_seconds_total{{stage="{st}",part="{part}"}}'] = round(frac * 10 * k * f, 3)
        pre[f'atom:pp_stage_steps_total{{stage="{st}"}}'] = 50 * k
        for ph, sec in (("queue", 0.002), ("write", 0.01), ("notify", 0.001), ("lookup", 0.0005), ("total", 0.014)):
            n = 20 * k
            lab = f'phase="{ph}",pp_rank="{st}"'
            pre[f"atom:pd_send_phase_seconds_sum{{{lab}}}"] = round(sec * n * f, 4)
            pre[f"atom:pd_send_phase_seconds_count{{{lab}}}"] = n
            for le, share in (("0.005", 0.3), ("0.01", 0.6), ("0.05", 0.95), ("+Inf", 1.0)):
                pre[f'atom:pd_send_phase_seconds_bucket{{{lab},le="{le}"}}'] = round(share * n)
    pre.update({"atom:requests_running": 4 + k % 3, "atom:requests_waiting": k % 2, "atom:requests_parked_kv_load": 0,
                "atom:requests_partial_prefill": 1, "atom:requests_deferred_free": 2 + k % 4,
                "atom:kv_cache_usage_ratio": round(0.5 + 0.01 * (k % 10), 3), "atom:requests_finished_total": 3 * k,
                "atom:prompt_tokens_total": 20000 * k, 'atom:prefill_admission_stops_total{reason="kv"}': 2 * k,
                'atom:prefill_admission_stops_total{reason="budget"}': k,
                'atom:requests_deferred_free_seconds_total{leg="send"}': 1.5 * k,
                'atom:requests_deferred_free_seconds_total{leg="store"}': 0.0,
                "atom:prefill_batch_tokens_sum": 16000 * k, "atom:prefill_batch_tokens_count": 2 * k,
                "atom:prefill_context_tokens_sum": 30000 * k, "atom:prefix_cache_cached_tokens_total": 8000 * k,
                "atom:prefix_cache_offload_tokens_total": 1000 * k, "atom:kv_cache_blocks_deferred_free": 100 + k,
                "atom:kv_cache_blocks_total": 10000})
    dec: dict[str, float] = {
        'atom:forward_steps_total{model="target",phase="decode"}': 80 * k,
        'atom:decode_batch_size_sum{dp_rank="0"}': 600 * k + (k % 3), 'atom:decode_batch_size_count{dp_rank="0"}': 80 * k,
        'atom:gpu_forward_seconds_sum{tp_rank="0",pp_rank="0"}': round(6.0 * k, 3),
        'atom:gpu_forward_seconds_count{tp_rank="0",pp_rank="0"}': 80 * k,
        'atom:gpu_forward_seconds_sum{tp_rank="1",pp_rank="0"}': round(6.2 * k, 3),
        'atom:gpu_forward_seconds_count{tp_rank="1",pp_rank="0"}': 80 * k,
        "atom:pd_kv_transfer_seconds_sum": round(0.3 * k, 3), "atom:pd_kv_transfer_seconds_count": 3 * k,
        'atom:decode_context_tokens_sum{dp_rank="0"}': 1_000_000 * k,
        'atom:scheduler_requests{state="running"}': 7, 'atom:scheduler_requests{state="waiting"}': k % 2,
        'atom:scheduler_requests{state="waiting_kv"}': 0, "atom:kv_cache_usage_ratio": 0.4,
        "atom:prompt_tokens_total": 20000 * k, "atom:prefix_cache_cached_tokens_total": 18000 * k,
        "atom:requests_finished_total": 3 * k}
    for le, share in (("0.05", 0.2), ("0.1", 0.7), ("0.5", 0.99), ("+Inf", 1.0)):
        dec[f'atom:pd_kv_transfer_seconds_bucket{{le="{le}"}}'] = round(share * 3 * k)
    for m, n in ((pre, 3), (dec, 3)):
        m["atom:request_queue_time_seconds_sum"] = round(0.05 * n * k, 3)
        m["atom:request_queue_time_seconds_count"] = n * k
        for le, share in (("0.01", 0.5), ("0.1", 0.9), ("+Inf", 1.0)):
            m[f'atom:request_queue_time_seconds_bucket{{le="{le}"}}'] = round(share * n * k)
    for m, procs in ((pre, ("EngineCore_PP0", "EngineCore_PP1/TP0", "Worker_unknown")), (dec, ("EngineCore",))):
        for p in procs:
            for g, s in (("0", 0.001), ("2", 0.01)):
                m[f'atom:gc_pause_seconds_sum{{process="{p}",generation="{g}"}}'] = round(s * k, 4)
                m[f'atom:gc_pause_seconds_count{{process="{p}",generation="{g}"}}'] = 4 * k
    rou = {'mesh_admission_queued_requests{ingress="http"}': k % 2, "mesh_router_requests_total": 3 * k,
           "mesh_router_request_errors_total": k // 10}
    for b, s in (("ttft_seconds", 1.2), ("tpot_seconds", 0.06), ("request_duration_seconds", 9.0)):
        rou[f"mesh_router_{b}_sum"], rou[f"mesh_router_{b}_count"] = round(s * k, 3), 3 * k
    for br, n in (("hit", 2), ("miss", 1)):
        lab = f'pool="prefill",branch="{br}"'
        rou[f"mesh_route_branch_total{{{lab}}}"] = n * k
        rou[f"mesh_route_selected_worker_active_requests_sum{{{lab}}}"] = 4 * n * k
        rou[f"mesh_route_selected_worker_active_requests_count{{{lab}}}"] = n * k
    rou.update({'mesh_route_prefix_match_ratio_sum{pool="prefill"}': 1.5 * k,
                'mesh_route_prefix_match_ratio_count{pool="prefill"}': 3 * k,
                'mesh_route_cache_tokens_total{pool="prefill",kind="hit"}': 9000 * k})
    sto = {"master_allocated_bytes": 2**30 * (100 + k), "master_evicted_size_bytes": 2**20 * k}
    return {"prefill": pre, "decode0": dec, "router": rou, "store0": sto}


def _engine_log_p() -> str:
    out = [f"[atom {_hms(TA - 5)}] PP IPC sender ready on stage 0\n",
           f"[atom {_hms(TA - 4)}] kv_store worker rank=0 world=2: started, load_workers=4\n",
           f"[atom {_hms(TA - 4)}] kv_store worker rank=1 world=2: started, load_workers=4\n"]
    for j, t in enumerate(_seconds(TA + 3, TB, 10.0)):
        gates = f"kv {1.2 + 0.1 * (j % 4):.2f}s" + (f", budget {0.3 * (j % 3):.2f}s" if j % 5 else "")
        out.append(f"[atom {_hms(t)}] Engine 000: Running: {4 + j % 3} reqs, Waiting: {j % 2} reqs. Gates closed: {gates}\n")
    for j, t in enumerate(_seconds(TA + 1, TB, 2.0)):
        tok = 16384 if j % 3 else 9000
        out.append(f"[atom {_hms(t)}] Scheduled prefill batch: 3 reqs, {tok} new tokens (done: [1, 2], new: [3])\n")
    for j, t in enumerate(_seconds(W0 + 2, W1 - 2, 5.0)):
        for rank in (0, 1):
            out.append(f"[atom {_hms(t)}] [OFFLOAD-LOAD-PROF] rank={rank} req=req-{j:04d} status=ok windows={1 + j % 3} "
                       f"in_place_windows={j % 2} get_ms={1.5 + 0.1 * j:.2f} unpack_ms=0.40 total_ms={2.1 + 0.1 * j:.2f}\n")
    return "".join(sorted(out, key=lambda x: (x[6:14] < "12:00:00", x[6:14])))


def build(root: Path) -> Path:
    """Write the run under ``root``; returns the run dir (the point is POINT)."""
    run = root / RUN
    pt = run / "points" / POINT
    pt.mkdir(parents=True)
    (run / "sweep.json").write_text(json.dumps({"topo": "1p1d", "hosts": [HOST_P, HOST_D], "n_decode": 1,
                                                "point_conc": {POINT: 8}, "env": {"ATOM_DEMO_FLAG": "1"}}, indent=1))
    infx = {"tok_s_gpu": 1234, "tpot_p90_ms": 21.5, "ttft_p50_s": 0.45, "ttft_p90_s": 1.2, "req_s": 0.19,
            "completed": 32, "errors": 2}
    (pt / "point.json").write_text(json.dumps({"point": POINT, "run": str(run), "topo": "1p1d", "conc": 8, "infx": infx,
                                               "window_utc": [_hms(W0), _hms(W1)], "events": {"Traceback": 0}}, indent=1))
    (pt / "client.txt").write_text(f"pacing=demo conc=8 duration=180 url=http://127.0.0.1:28000 "
                                   f"start={dt.datetime.fromtimestamp(CLIENT_START, UTC):%Y-%m-%dT%H:%M:%S}Z\nclient=aiperf\n")
    recs = _records()
    write_aiperf_dir(pt, recs)
    (run / "router").mkdir()
    (run / "router" / "router.log").write_text(_router_log(recs))
    for name, text in (("p", _engine_log_p()), ("d0", "".join(
            f"[atom {_hms(t)}] [Cache Pool ] used 1200 (30%), free 2800 (70%), retained-cache {400 + j}, "
            f"evicted this interval 12 (total {300 + 12 * j})\n" for j, t in enumerate(_seconds(TA + 7, TB, 15.0))))):
        (run / name).mkdir()
        (run / name / "server.log").write_text(text)
    (run / "p" / "env.txt").write_text("ROLE=prefill host=node-a1\nATOM_PP_MAX_INFLIGHT=0\n"
                                       "ARGS --model /models/demo -tp 1 -pp 2 --max-num-batched-tokens 16384\n")
    (run / "d0" / "env.txt").write_text("ROLE=decode0 host=node-b2\nATOM_PD_SEND_PROCESS=0\n"
                                        "ARGS --model /models/demo -tp 2 --max-num-seqs 64 --cudagraph-capture-sizes [1,2,4,8]\n")
    (run / "store_check_actual.json").write_text(json.dumps(
        {"owners": {"planned": 512, "have": 500, "usable": 480, "limiting_pool": 1,
                    "pools": {"0": {"have": 250, "planned": 256}, "1": {"have": 240, "planned": 256}}}}))
    (run / "store-start.log").write_text("[numa-budget] NUMA node 0: pins 10 GiB, keeps 20 GiB in reserve, of 1000 GiB; "
                                         "800 GiB free, 50 GiB page cache\n")
    _telemetry(run)
    _probe(pt)
    _collector(run / "sysprof" / HOST_D)
    sc = run / "telemetry" / "scrape.jsonl"
    with sc.open("w") as f:
        for k, t in enumerate(_seconds(TA, TB, 10.0)):
            for j, (target, m) in enumerate(_scrape(k).items()):
                f.write(json.dumps({"t": round(t + 0.1 * j, 3), "target": target, "m": m}) + "\n")
        f.write('{"t": 1, "target": "prefill", "m": {"atom:requ')
    return run


def _telemetry(run: Path) -> None:
    tel = run / "telemetry"
    for host, procs, gpus in ((HOST_P, P_PROCS, P_GPUS), (HOST_D, D_PROCS, D_GPUS)):
        _csv(tel / f"procinfo-{host}.csv", "epoch,pid,ppid,uid,start_ticks,comm,cgroup,cmdline",
             [(f"{TA:.3f}", p[0], p[1], 0, p[4], p[2], p[5], p[3]) for p in procs])
        rows = []
        for i, t in enumerate(_seconds(TA, TB)):
            for p in procs:
                if p[0] == 3070 and W0 + 20 <= t < W0 + 40:
                    continue  # below the sampler's floor: absent
                cpu = (p[0] % 7 + i % 5) * 9.5
                rows.append((f"{t:.3f}", p[0], p[2], f"{cpu:.1f}", f"{(i % 4) * 1.5:.2f}", f"{(i % 6) * 0.7:.2f}",
                             3 + p[0] % 5, i % 64, "1.5"))
        _csv(tel / f"sched-{host}.csv", "epoch,pid,comm,cpu_pct,runq_ms,runq_max_ms,threads,last_cpu,rss_gib", rows)
        _csv(tel / f"gpu-{host}.csv", "epoch,gpu,busy_pct,vram_used_mib",
             [(f"{t:.3f}", g, 90 if (i // 3) % 2 else 40 + gi * 5, 50000) for i, t in enumerate(_seconds(TA, TB))
              for gi, (g, _) in enumerate(gpus)])
        _csv(tel / f"mem-{host}.csv", "epoch,node,memfree_gib" + (",filepages_gib,anonhuge_gib,free_2m_gib" if host == HOST_P else ""),
             [(f"{t:.3f}", f"node{n}", f"{800 - 0.1 * i - n:.2f}") + ((f"{40 + n}", "0", f"{300 - 0.05 * i:.2f}") if host == HOST_P else ())
              for i, t in enumerate(_seconds(TA, TB)) for n in (0, 1)])
    _csv(tel / f"nic-{HOST_P}.csv", "epoch,nic,tx_bytes,rx_bytes,tx_retx_bytes,rx_cnp_pkts,rx_ecn_pkts",
         [(f"{t:.3f}", nic, int(i * 2.5e9 * (1 + n)), int(i * 1.0e9), 0, 0, 0) for i, t in enumerate(_seconds(TA, TB))
          for n, nic in enumerate(("rdma0", "rdma1"))])
    vm = []
    for i, t in enumerate(_seconds(TA, TB)):
        vals = [i * 2, i // 3, i * 100, i // 10, i // 5, 0, (i * 7 if i < 200 else i * 7 - 1500), i // 20]
        vm.append((f"{t:.3f}", *vals))
    _csv(tel / f"vm-{HOST_P}.csv", "epoch," + ",".join(VM_KEYS), vm)
    _csv(tel / f"gpuclk-{HOST_P}.csv", "epoch,gpu,sclk_mhz,mclk_mhz,power_w,power_cap_w,temp_junction_c,temp_mem_c",
         [(f"{t:.3f}", g, "" if i == 30 and gi == 0 else 2100 - 100 * ((i // 20) % 3) - gi * 50, 1300,
           f"{600 + 10 * (i % 7):.1f}", 1000, 70 + (i // 30), 60) for i, t in enumerate(_seconds(TA, TB))
          for gi, (g, _) in enumerate(P_GPUS)])
    _csv(tel / f"gpumap-{HOST_P}.csv", "gpu,card,kfd_node,kfd_gpu_id",
         [(g, f"card{i}", 2 + i, gid) for i, (g, gid) in enumerate(P_GPUS)])
    _csv(tel / f"kfdvram-{HOST_P}.csv", "epoch,pid,gpu_id,vram_mib",
         [(f"{t:.3f}", pid, gid, mib) for t in _seconds(TA, TB, 30.0)
          for pid, gid, mib in ((3020, "1111", 20000), (3021, "2222", 20000), (3030, "1111", 300))])
    kfd = []
    for t in _seconds(W0 - 30, W0 + 150):
        d = t - W0
        if not 120 <= d < 130:
            kfd.append((f"{t:.3f}", 3020, "1111", f"{100 + 700 * min(max(d - 20, 0), 80):.1f}"))
        kfd.append((f"{t:.3f}", 3021, "2222", f"{(5 * (d + 30) if d < 60 else 2 * (d - 60)):.1f}"))
        kfd.append((f"{t:.3f}", 3999, "1111", f"{0.5 * (d + 30):.1f}"))
    _csv(tel / f"kfd-{HOST_P}.csv", "epoch,pid,gpu_id,evicted_ms", kfd)


def _probe(pt: Path) -> None:
    """The kit's CPU-layout probe of the producer's processes: one 30 s probe ending at W0 + 90."""
    d = pt / "cpu"
    d.mkdir()
    name = "threads-60s-a1.csv"
    (d / "layout.jsonl").write_text(json.dumps({"event": "start", "t": W0 - 10}) + "\n"
                                    + json.dumps({"event": "probe", "t": W0 + 90, "out": f"/runs/x/{name}"}) + "\n{\"ev")
    rows = []
    for _hp, _pp, comm, _c, ticks, _cg, nsp, role, key in P_PROCS:
        if nsp is None:
            continue
        for k, (tid, pct) in enumerate(((nsp, 85.0 if role == "head" else 30.0), (nsp + 100, 12.0), (nsp + 200, 2.0))):
            rows.append((nsp, tid, role, key, ticks if tid == nsp else "", comm if k == 0 else f"{comm[:10]}-w{k}",
                         pct, pct * 0.8, pct * 0.2, 1.5 * k, "R" if k == 0 else "S", k, "0-63"))
    _csv(d / name, "pid,tid,role,key,start_ticks,comm,cpu_pct,utime_pct,stime_pct,runq_ms_per_s,state,last_cpu,affinity",
         rows)


def _collector(nd: Path) -> None:
    """A sysprof collector dir of the decode: procs.jsonl (a torn last line) and collector.json."""
    nd.mkdir(parents=True)
    lines = []
    for _hp, _pp, _comm, _c, ticks, _cg, nsp, role, rank in D_PROCS:
        if nsp is None:
            continue
        r = {"pid": nsp, "ppid": 1 if role != "api" else 0, "role": role, "title": {"api": "", "engine_core": "ATOM::EngineCore"}
             .get(role, f"ATOM::TP{rank}"), "host": HOST_D, "first_seen": TA, "start_ticks": ticks}
        if rank is not None:
            r["rank"] = rank
        lines.append(json.dumps(r) + "\n")
    (nd / "procs.jsonl").write_text("".join(lines) + '{"pid": 9')
    (nd / "collector.json").write_text(json.dumps({"clk_tck": 100, "status": "stopped", "host": HOST_D}))

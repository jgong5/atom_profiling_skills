# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A synthetic host view recording, ``<run_dir>/host`` (run.json contract, SkillRun), with generic names, for the
importer's tests.

Three nodes: a PP2 producer ``P`` and a TP2 decode ``D0`` on ``host-a`` (two pid namespaces on one host), a TP2
decode ``D1`` on ``host-b``. host-a's clock is 0.1 s behind the reference, host-b's 0.25 s ahead at the start and
0.252 s at the end (the export applies the mean, 0.251 s). The producer and the AIPerf host log in UTC+8 and the
point's window crosses local midnight. Engine metrics are the ones ATOM main exports (no ROCm/ATOM#4369 family),
the scrape is gzipped in two members, decode0 is down in one round, decode1 has no device timer. decode0's stdout
is a pipe (no log), decode1 runs without the hook env. host-b has no node sampler; D1's collector writes its process
CPU on host-b's clock. KFD rows are on change with '#tick' coverage lines. Opt-in: decode0's --max-num-seqs and
generated tokens; a Mooncake Store on host-a (a master scraped as ``store``, owners planning 8 GiB of which the pool
mounts 2 GiB). Every value is made up.
"""

import datetime as dt
import gzip
import json
from pathlib import Path

UTC = dt.timezone.utc
RUN = "sysprof-20260105T153000Z"
POINT = "C8"
START = dt.datetime(2026, 1, 5, 15, 30, tzinfo=UTC).timestamp()
W0 = dt.datetime(2026, 1, 5, 15, 58, 30, tzinfo=UTC).timestamp()  # 23:58:30 in UTC+8
W1 = W0 + 180.0  # the window is [W0 + 0.2, W1 + 0.4] on the reference clock (the records)
TA, TB = W0 - 90.0, W1 + 60.0
OFF_A, OFF_B = -0.1, (0.25, 0.252)  # host clocks minus the reference, s
OFF_B_MEAN = sum(OFF_B) / 2
GMT = 8 * 3600  # the producer's and the AIPerf host's zone
HOST_A, HOST_B = "host-a", "host-b"
S = 1_000_000_000
N_WARM, N_PROF, ERRS = 4, 30, (10, 20)  # profiling records 10 and 20 fail
GPUS_P = (("0000:05:00.0", "1111"), ("0000:15:00.0", "2222"))
GPUS_D0 = (("0000:85:00.0", "3333"), ("0000:95:00.0", "4444"))
# host pid, ppid, comm, cmdline, start ticks, cgroup, container pid, collector role, stage / rank
PROCS_P = [
    (5000, 1, "python3", "python3 -m atom.entrypoints.openai_server --model /models/demo -tp 1 -pp 2", 1000,
     "/docker/p", 1, "api", None),
    (5010, 5000, "ATOM::EngineCor", "ATOM::EngineCore_PP0", 1100, "/docker/p", 20, "pp_head_engine", 0),
    (5011, 5000, "ATOM::EngineCor", "ATOM::EngineCore_PP1", 1101, "/docker/p", 21, "pp_stage_engine", 1),
    (5020, 5010, "ATOM::TP0", "ATOM::TP0", 1200, "/docker/p", 30, "model_worker", 0),
    (5021, 5011, "ATOM::TP0", "ATOM::TP0", 1201, "/docker/p", 31, "model_worker", 0),
    (5030, 5020, "ATOM::pd-send-p", "ATOM::pd-send-pp0", 1300, "/docker/p", 40, "kv_sender", 0),
]
PROCS_D0 = [
    (6000, 1, "python3", "python3 -m atom.entrypoints.openai_server --model /models/demo -tp 2", 2000,
     "/docker/d0", 1, "api", None),
    (6010, 6000, "ATOM::EngineCor", "ATOM::EngineCore", 2100, "/docker/d0", 5, "engine", None),
    (6020, 6010, "ATOM::TP0", "ATOM::TP0", 2200, "/docker/d0", 6, "model_worker", 0),
    (6021, 6010, "ATOM::TP1", "ATOM::TP1", 2201, "/docker/d0", 7, "model_worker", 1),
]
PROCS_HOST = [  # outside the containers: the router, the client, another tenant
    (5040, 1, "atomesh", "atomesh --port 28000 --prometheus-port 29000", 900, "", None, "", None),
    (5060, 1, "aiperf", "aiperf profile --concurrency 8", 1500, "", None, "", None),
    (5070, 1, "bash", "bash", 700, "", None, "", None),
]
GIB = 1 << 30
STORE = "store"  # the Mooncake master's scrape target
STORE_MASTER = (5080, 1, "mooncake_master", "/usr/local/bin/mooncake_master --rpc_port=50051 --metrics_port=9003",
                800, "", None, "", None)
STORE_OWNERS = (  # 4 GiB with a space in the size, and Mooncake's default 4 GB
    "/usr/local/bin/mooncake_client --global_segment_size=4 GB --master_server_address=10.0.0.1:50051 --port=50052",
    "mooncake_client -master_server_address 10.0.0.1:50051 -port 50053")
STORE_MOUNTED = 2 * GIB  # from W0 - 60 s; 0 before the owners mount
INTERACTIVITY = '''"""A stand-in with the interactivity module's interface (test data)."""
import json
import math


def percentile_linear(values, percentile):
    v = sorted(values)
    r = (len(v) - 1) * percentile / 100.0
    lo, hi = math.floor(r), math.ceil(r)
    return float(v[lo] + (v[hi] - v[lo]) * (r - lo))


def _ok(path):
    for line in open(path):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if not d.get("error") and (d.get("metadata") or {}).get("benchmark_phase") in (None, "profiling"):
            yield d


def agentic_throughput(path):
    recs = list(_ok(path))
    if not recs:
        raise ValueError("no profiling request span")
    tok = sum(d["metrics"]["input_sequence_length"]["value"] + d["metrics"]["output_sequence_length"]["value"]
              for d in recs)
    a = min(d["metadata"]["request_start_ns"] for d in recs)
    b = max(d["metadata"]["request_end_ns"] for d in recs)
    return {"total_tput_tps": tok / ((b - a) / 1e9), "duration_s": (b - a) / 1e9}


def agentic_interactivity(path, percentile=90.0):
    itl = [d["metrics"]["inter_token_latency"]["value"] / 1000 for d in _ok(path)]
    if not itl:
        raise ValueError("no valid profiling records")
    return {"itl_latency_s": percentile_linear(itl, percentile)}
'''


def _hms(t: float) -> str:
    return dt.datetime.fromtimestamp(t, UTC).strftime("%H:%M:%S")


def _stamp(t: float, fmt: str) -> str:
    return dt.datetime.fromtimestamp(t, UTC).strftime(fmt) + f".{int(round((t % 1) * 1000)) % 1000:03d}"


def _seconds(a: float, b: float, step: float = 1.0):
    t = a
    while t <= b + 1e-9:
        yield t
        t += step


def _csv(path: Path, header: str, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + "\n" + "".join(",".join(str(x) for x in r) + "\n" for r in rows))


def _json(path: Path, d) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d, indent=1))


def records() -> list[dict]:
    """AIPerf records on host-a's clock: warm-up, then profiling 6 s apart; two failures."""
    out = []
    for i in range(N_WARM + N_PROF):
        prof, j = i >= N_WARM, i - N_WARM
        t0 = W0 + 0.2 + 6 * j if prof else W0 - 60 + 10 * i
        dur = W1 + 0.4 - t0 if prof and j == N_PROF - 1 else 3.0 + i % 5
        t0 += OFF_A
        md = {"x_request_id": f"req-{i:04d}", "x_correlation_id": f"sess-{i % 2}-{i // 6}", "conversation_id":
              f"conv-{i % 2}", "turn_index": i // 6, "benchmark_phase": "profiling" if prof else "warmup",
              "credit_issued_ns": round((t0 - 0.002) * S), "request_start_ns": round(t0 * S),
              "request_end_ns": round((t0 + dur) * S), "was_cancelled": False, "agent_depth": 0}
        mt = {"input_sequence_length": {"value": 1000 + 10 * i}, "output_sequence_length": {"value": 100 + i},
              "time_to_first_token": {"value": 200.0 + 25 * i}, "inter_token_latency": {"value": 20.0 + i % 7},
              "request_latency": {"value": dur * 1000}}
        rec = {"metadata": md, "metrics": mt}
        if prof and j in ERRS:
            for k in ("time_to_first_token", "inter_token_latency", "output_sequence_length"):
                mt.pop(k)
            rec["error"] = {"type": "RequestError", "message": "upstream 503"}
        out.append(rec)
    return out


AIPERF = [  # (reference epoch, level, logger, message)
    (W0 - 75.0, "INFO", "aiperf.cli_runner", "Starting AIPerf System"),
    (W0 - 60.0, "NOTICE", "PhaseRunner", "Phase warmup (warmup) started | target: 4 requests"),
    (W0 - 3.0, "NOTICE", "PhaseRunner", "Phase warmup (warmup) complete | completed=4, cancelled=0, errors=0"),
    (W0 - 0.5, "NOTICE", "PhaseRunner", "Phase profiling (profiling) started | target: 30 requests"),
    (W0 + 30.0, "WARNING", "event_loop_monitor",
     "Event loop for worker_0 is taking too long to run. Overhead: 1,312.40ms"),
    (W1 + 1.0, "NOTICE", "PhaseRunner",
     "Phase profiling (profiling) complete | completed=28, cancelled=2, errors=2 | elapsed=181.50s"),
]


RANGES = {"warmup": (W0 - 60.0, W0 - 3.0), "profiling": (W0 - 0.5, W1 + 1.0)}  # phase_time_ranges, reference epoch


def write_aiperf(d: Path, recs: list[dict] | None = None, events=AIPERF, gmtoff: int = GMT,
                 ranges: dict | None = RANGES, summary: bool = True, console: bool = False) -> Path:
    """An AIPerf artifact dir on host-a's clock: ``recs`` (default records()), logs/aiperf.log of ``events`` in the
    zone ``gmtoff`` s east of UTC and, with ``console``, the console capture aiperf.log beside it; with ``summary``,
    profile_export_aiperf.json and server_metrics_export.json (``ranges``, reference epoch s; None: none)."""
    (d / "logs").mkdir(parents=True, exist_ok=True)
    recs = records() if recs is None else recs
    (d / "profile_export.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    loc = [(t + OFF_A + gmtoff, lv, lg, msg) for t, lv, lg, msg in events]
    (d / "logs" / "aiperf.log").write_text("".join(f"{_stamp(t, '%Y-%m-%d %H:%M:%S')} - {lg} - {lv} - {msg}\n"
                                                   for t, lv, lg, msg in loc))
    if console:
        (d / "aiperf.log").write_text("".join(f"{_stamp(t, '%H:%M:%S')} {lv:<8} {msg} (runner.py:1)\n"
                                              for t, lv, _lg, msg in loc))
    if summary:
        phases = [{"name": "warmup", "kind": "warmup", "concurrency": 8},
                  {"name": "profiling", "kind": "profiling", "concurrency": 8}]
        _json(d / "profile_export_aiperf.json", {"aiperf_version": "0.12.0", "input_config": {"phases": phases},
                                                "total_token_throughput": {"avg": 640.5}})
        _json(d / "server_metrics_export.json", {"summary": {"phase_time_ranges": {
            k: {"start_ns": round((a + OFF_A) * S), "end_ns": round((b + OFF_A) * S)}
            for k, (a, b) in (ranges or {}).items()}}})
    return d


def _engine_log(lines: list[tuple[float, str]], off: float, gmt: int) -> str:
    """'[atom HH:MM:SS] msg' lines of (reference epoch, message); a message starting with '\\n' is unstamped."""
    out = []
    for t, msg in sorted(lines, key=lambda x: x[0]):
        out.append(msg[1:] + "\n" if msg.startswith("\n") else f"[atom {_hms(t + off + gmt)}] {msg}\n")
    return "".join(out)


PREFILL_LOG = [
    (TA - 30, "\nTraceback (most recent call last):"),  # before the first stamp
    (TA - 29, "PP IPC sender ready on stage 0"),
    (W0 - 30, "[PRODUCER] transfer FAILED for req r1 (transfer_id=1); notifying consumer so the request does not "
              "hang."),
    (W0 - 29.9, "\nTraceback (most recent call last):"),
    (W0 + 50, "KV receive failed for request r9; aborting it"),
    (W0 + 60, "[PRODUCER] transfer failed for req r10 (transfer_id=7); not sending write-done"),
    (W0 + 60.1, "[PRODUCER] block transfer failed for req r10"),
    (W0 + 61, "[PRODUCER] kv transfer failed for req r11"),
    (W0 + 62, "KV receive failed for request r12, which is not waiting for it; nothing to abort"),
    (W1 + 30, "Engine 000: Running: 0 reqs"),
    (W1 + 30.1, "\nTraceback (most recent call last):"),
] + [(W0 - 60 + 60 * k, f"[OFFLOAD-LOOKUP-STATS] lookups={100 * (k + 1)} uneven_lookups={3 * k} "
                       f"stranded_objects={(10, 10, 25, 95, 100)[k]}") for k in range(5)] + [
    (t, f"Scheduled prefill batch: 2 reqs, {16384 if k % 2 else 4000} new tokens (done: [1], new: [2])")
    for k, t in enumerate(_seconds(TA, TB, 7.0))]
GATES_LOG = [(t, f"Engine 000: Running: {4 + j % 3} reqs, Waiting: {j % 2} reqs. Gates closed: "
                 f"kv {1.2 + 0.1 * (j % 4):.2f}s" + (f", budget {0.3 * (j % 3):.2f}s" if j % 5 else ""))
             for j, t in enumerate(_seconds(TA + 3, TB, 10.0))]
DECODE1_LOG = [
    (W0 + 90, "[CONSUMER] req r20 failed; its pages stay held 60s before the failure is reported"),
    (W0 + 150, "[CONSUMER] Producer reported transfer failure for req r20"),
    (W1 + 40, "Mooncake Store offload: the Store at x holds the taint marker y"),
] + [(t, f"[Cache Pool ] used 900 (30%), free 2100 (70%), retained-cache {300 + k}, evicted this interval 9 "
         f"(total {100 + 9 * k})") for k, t in enumerate(_seconds(TA, TB, 15.0))]


def _router_log() -> str:
    out = []
    for r in records():
        md = r["metadata"]
        a, b = md["request_start_ns"] / S - OFF_A, md["request_end_ns"] / S - OFF_A
        rid = md["x_request_id"]
        out.append((a, f'{_stamp(a + OFF_A, "%Y-%m-%d %H:%M:%S")}123  INFO atomesh::server: POST /v1/chat/completions '
                       f'started processing request request_id="{rid}"\n'))
        code = 503 if r.get("error") else 200
        out.append((b, f'{_stamp(b + OFF_A, "%Y-%m-%d %H:%M:%S")}123  INFO atomesh::server: POST /v1/chat/completions '
                       f'finished processing request request_id="{rid}" status_code={code} latency=1000\n'))
    return "".join(x for _, x in sorted(out))


def _scrape(k: int, t: float) -> dict[str, dict]:
    """Each target's series at round k (ATOM main's names only)."""
    pre = {"atom:requests_running": 4, "atom:requests_waiting": k % 2, "atom:kv_cache_usage_ratio": 0.5,
           "atom:requests_finished_total": 3 * k, "atom:prompt_tokens_total": 9000 * k,
           "atom:prefill_batch_tokens_sum": 8000 * k, "atom:prefill_batch_tokens_count": 2 * k,
           "atom:requests_deferred_free": 1, 'atom:gpu_forward_seconds_sum{tp_rank="0",pp_rank="0"}': 5.0 * k,
           'atom:gpu_forward_seconds_count{tp_rank="0",pp_rank="0"}': 40 * k,
           "atom:request_queue_time_seconds_sum": 0.1 * k, "atom:request_queue_time_seconds_count": 3 * k}
    dec = {'atom:decode_batch_size_sum{dp_rank="0"}': 600 * k, 'atom:decode_batch_size_count{dp_rank="0"}': 80 * k,
           'atom:scheduler_requests{state="running"}': 6, "atom:kv_cache_usage_ratio": 0.4,
           "atom:prompt_tokens_total": 9000 * k, "atom:requests_finished_total": 3 * k,
           "atom:pd_kv_transfer_seconds_sum": 0.2 * k, "atom:pd_kv_transfer_seconds_count": 3 * k}
    dec0 = dict(dec, **{'atom:gpu_forward_seconds_sum{tp_rank="0",pp_rank="0"}': 6.0 * k,
                        'atom:gpu_forward_seconds_count{tp_rank="0",pp_rank="0"}': 80 * k})
    rou = {"mesh_router_requests_total": 3 * k, "mesh_router_request_errors_total": 0}
    return {"prefill": pre, "decode0": dec0, "decode1": dec, "router": rou}


def pr_families(k: int) -> dict[str, dict]:
    """Series beyond _scrape's at round k, by target: ROCm/ATOM#4369's families (the producer's pp-stage parts
    without the upstream wait, and its steps, pd-send phases, admission stops without gate seconds, deferred-free
    legs, GC pauses; the decodes' own step counter), a second decode TP rank's forwards, the decodes' waiting gauges
    and prefix-cache hits."""
    pre: dict[str, float] = {}
    for st in ("0", "1"):
        f = 1 + 0.1 * int(st)
        for part, frac in (("gpu_forward", 0.6), ("prepare", 0.1), ("launch", 0.05), ("send", 0.02),
                           ("recv_wait", 0.1), ("loop_util", 0.7), ("loop_idle", 0.2)):
            pre[f'atom:pp_stage_seconds_total{{pp_rank="{st}",part="{part}"}}'] = round(frac * 10 * k * f, 3)
        pre[f'atom:pp_stage_steps_total{{pp_rank="{st}"}}'] = 50 * k
        for ph, sec in (("queue", 0.002), ("write", 0.01), ("notify", 0.001), ("lookup", 0.0005), ("total", 0.014)):
            lab, n = f'phase="{ph}",pp_rank="{st}"', 20 * k
            pre[f"atom:pd_send_phase_seconds_sum{{{lab}}}"] = round(sec * n * f, 4)
            pre[f"atom:pd_send_phase_seconds_count{{{lab}}}"] = n
            for le, share in (("0.005", 0.3), ("0.01", 0.6), ("0.05", 0.95), ("+Inf", 1.0)):
                pre[f'atom:pd_send_phase_seconds_bucket{{{lab},le="{le}"}}'] = round(share * n)
    pre.update({'atom:prefill_admission_stops_total{reason="kv"}': 2 * k,
                'atom:prefill_admission_stops_total{reason="budget"}': k,
                'atom:requests_deferred_free_seconds_total{leg="send"}': 1.5 * k,
                'atom:requests_deferred_free_seconds_total{leg="store"}': 0.0})
    dec = {'atom:forward_steps_total{model="target",phase="decode"}': 80 * k,
           'atom:gpu_forward_seconds_sum{tp_rank="1",pp_rank="0"}': round(6.2 * k, 3),
           'atom:gpu_forward_seconds_count{tp_rank="1",pp_rank="0"}': 80 * k,
           'atom:scheduler_requests{state="waiting"}': k % 2, 'atom:scheduler_requests{state="waiting_kv"}': 0,
           "atom:prefix_cache_cached_tokens_total": 8100 * k}
    for m, procs in ((pre, ("EngineCore_PP0", "EngineCore_PP1/TP0")), (dec, ("EngineCore",))):
        for p in procs:
            for g, s in (("0", 0.001), ("2", 0.01)):
                m[f'atom:gc_pause_seconds_sum{{process="{p}",generation="{g}"}}'] = round(s * k, 4)
                m[f'atom:gc_pause_seconds_count{{process="{p}",generation="{g}"}}'] = 4 * k
    return {"prefill": pre, "decode0": dec, "decode1": dec}


def _store_scrape(k: int, t: float) -> dict[str, float]:
    """The Mooncake master at round k: 20 keys added and 30 evicted a round, 2 mount failures once mounted."""
    up = t >= W0 - 60
    return {"master_total_capacity_bytes": STORE_MOUNTED if up else 0, "master_key_count": 1000 + 20 * k,
            "master_evicted_key_count": 30 * k, "master_mount_segment_failures_total": 2 if up else 0}


def _write_scrape(tel: Path, down: dict[str, set[int]], pr: bool = False, gen: float = 0.0,
                  store: bool = False) -> None:
    rows = []
    for k, t in enumerate(_seconds(TA, TB, 10.0)):
        extra = pr_families(k) if pr else {}
        if gen:
            extra.setdefault("decode0", {})["atom:generation_tokens_total"] = gen * 10 * k
        targets = _scrape(k, t) | ({STORE: _store_scrape(k, t)} if store else {})
        for j, (name, m) in enumerate(targets.items()):
            m = {**m, **extra.get(name, {})}
            ts = round(t + 0.05 * j + OFF_A, 3)  # the scraper runs on host-a
            rows.append({"t": ts, "target": name, "error": "timed out"} if k in down.get(name, ()) else
                        {"t": ts, "target": name, "m": m, "t_fetch_ms": 12.0, "node": name})
    half = len(rows) // 2
    with open(tel / "scrape.jsonl.gz", "wb") as f:  # two gzip members: a resumed scraper appends one
        for part in (rows[:half], rows[half:]):
            f.write(gzip.compress("".join(json.dumps(r) + "\n" for r in part).encode()))
    store_tg = {STORE: {"url": "http://127.0.0.1:9003/metrics", "node": "P", "host": HOST_A, "role": "mooncake",
                        "kind": "mooncake", "keep": "atom.sysprof.keep/2", "scraped": True}} if store else {}
    _json(tel / "targets.json", {
        "prefill": {"url": "http://10.0.0.1:8000/metrics", "node": "P", "host": HOST_A, "role": "prefill",
                    "kind": "atom", "keep": "atom.sysprof.keep/1", "scraped": True},
        "decode0": {"url": "http://10.0.0.2:8000/metrics", "node": "D0", "host": HOST_A, "role": "decode",
                    "kind": "atom", "keep": "atom.sysprof.keep/1", "scraped": True},
        "decode1": {"url": "http://10.0.0.3:8000/metrics", "node": "D1", "host": HOST_B, "role": "decode",
                    "kind": "atom", "keep": "atom.sysprof.keep/1", "scraped": True},
        "router": {"url": "http://10.0.0.1:29000/metrics", "node": "P", "host": HOST_A, "role": "router",
                   "kind": "router", "keep": "atom.sysprof.keep/1", "scraped": True}} | store_tg)


def _telemetry(tel: Path, idle: list[tuple] = ()) -> None:
    """host-a's node sampler; ``idle``: watched processes with a procinfo row and no sched row."""
    procs = PROCS_P + PROCS_D0 + PROCS_HOST
    a = OFF_A
    _csv(tel / f"procinfo-{HOST_A}.csv", "epoch,pid,ppid,uid,start_ticks,comm,cgroup,cmdline",
         [(f"{TA + a:.3f}", p[0], p[1], 0, p[4], p[2], p[5], p[3]) for p in procs + list(idle)])
    _csv(tel / f"sched-{HOST_A}.csv", "epoch,pid,comm,cpu_pct,runq_ms,runq_max_ms,threads,last_cpu,rss_gib",
         [(f"{t + a:.3f}", p[0], p[2], f"{(p[0] % 7 + i % 5) * 9.5:.1f}", "1.50", "0.70", 4, i % 64, "1.5")
          for i, t in enumerate(_seconds(TA, TB)) for p in procs])
    gpus = GPUS_P + GPUS_D0
    _csv(tel / f"gpu-{HOST_A}.csv", "epoch,gpu,busy_pct,vram_used_mib",
         [(f"{t + a:.3f}", g, 90 if (i // 3) % 2 else 40 + 5 * k, 50000) for i, t in enumerate(_seconds(TA, TB))
          for k, (g, _) in enumerate(gpus)])
    _csv(tel / f"gpumap-{HOST_A}.csv", "gpu,card,kfd_node,kfd_gpu_id",
         [(g, f"card{i}", 2 + i, gid) for i, (g, gid) in enumerate(gpus)])
    _csv(tel / f"gpuclk-{HOST_A}.csv", "epoch,gpu,sclk_mhz,mclk_mhz,power_w,power_cap_w,temp_junction_c,temp_mem_c",
         [(f"{t + a:.3f}", g, 2000 - 50 * k, 1300, 600, 1000, 70, 60) for t in _seconds(TA, TB)
          for k, (g, _) in enumerate(gpus)])
    _csv(tel / f"kfdvram-{HOST_A}.csv", "epoch,pid,gpu_id,vram_mib",
         [(f"{TA + a:.3f}", pid, gid, 20000) for pid, gid in ((5020, "1111"), (5021, "2222"), (6020, "3333"),
                                                               (6021, "4444"))])
    _csv(tel / f"nic-{HOST_A}.csv", "epoch,nic,tx_bytes,rx_bytes,tx_retx_bytes,rx_cnp_pkts,rx_ecn_pkts",
         [(f"{t + a:.3f}", nic, int(i * 1e9 * (1 + n)), int(i * 5e8), 0, 0, 0) for i, t in enumerate(_seconds(TA, TB))
          for n, nic in enumerate(("rdma0", "rdma1"))])
    _csv(tel / f"mem-{HOST_A}.csv", "epoch,node,memfree_gib,filepages_gib,anonhuge_gib,free_2m_gib",
         [(f"{t + a:.3f}", f"node{n}", f"{700 - 0.1 * i:.2f}", 40, 0, f"{300 - 0.05 * i:.2f}")
          for i, t in enumerate(_seconds(TA, TB)) for n in (0, 1)])
    _csv(tel / f"vm-{HOST_A}.csv", "epoch,compact_stall,pgmajfault,pswpin,pswpout",
         [(f"{t + a:.3f}", i, 2 * i, 0, i // 10) for i, t in enumerate(_seconds(TA, TB))])
    # KFD on change: a row when first seen (a zero too), the previous read beside a change, ticks every 30 s
    rows: list[tuple[float, str]] = []
    pids = (5020, 5021, 6020, 6021, 5999)
    for pid, gid in ((5020, "1111"), (5021, "2222"), (6020, "3333"), (6021, "4444"), (5999, "1111")):
        rows.append((TA, f"{pid},{gid},{100.0 if pid == 5020 else 0.0}"))
    rows += [(W0 + 69, "5020,1111,100.0"), (W0 + 70, "5020,1111,800.0")]  # 0.7 s after 160 s flat
    rows.append((W0 + 100, "5021,2222,600.0"))  # its previous read missing: the ticks cover the gap
    rows += [(TB, f"{pid},{gid},{v}") for pid, gid, v in ((5020, "1111", 800.0), (5021, "2222", 600.0),
                                                            (6020, "3333", 0.0), (6021, "4444", 0.0),
                                                            (5999, "1111", 0.0))]
    ticks = [(t, "#tick " + f"{t + a:.3f} " + " ".join(map(str, pids))) for t in _seconds(TA, TB, 30.0)]
    body = sorted([(t, f"{t + a:.3f},{r}") for t, r in rows] + ticks, key=lambda x: x[0])
    (tel / f"kfd-{HOST_A}.csv").write_text("epoch,pid,gpu_id,evicted_ms\n" + "".join(x + "\n" for _, x in body))


def _collector(nd: Path, procs: list[tuple], host_off: float = 0.0, proc_csv: bool = False) -> None:
    """A collector dir: procs.jsonl (container pids, start ticks), collector.json, optionally proc/<pid>.csv."""
    nd.mkdir(parents=True)
    lines = []
    for _hp, _pp, _comm, _c, ticks, _cg, nsp, role, key in procs:
        if nsp is None:
            continue
        r = {"pid": nsp, "ppid": 1, "role": role, "title": "" if role == "api" else _c.split()[0], "host": nd.name,
             "first_seen": TA, "start_ticks": ticks, "drain": f"spans/spans-{nsp}.bin"}
        if role in ("pp_head_engine", "pp_stage_engine", "kv_sender") and key is not None:
            r["stage"] = key
        elif role == "model_worker":
            r["rank"] = key
        if proc_csv:
            r["proc_csv"] = f"proc/{nsp}.csv"
        lines.append(json.dumps(r) + "\n")
        if proc_csv:
            _csv(nd / "proc" / f"{nsp}.csv", "# clk_tck=100\nepoch,ticks,threads,rss_kb",
                 [(f"{t + host_off:.3f}", 100 * i, 12, 1_000_000) for i, t in enumerate(_seconds(TA, TB))])
    (nd / "procs.jsonl").write_text("".join(lines))
    _json(nd / "collector.json", {"clk_tck": 100, "status": "stopped", "sched": {"policy": "SCHED_IDLE"}})


def build(root: Path, interactivity: bool = True, down: dict[str, set[int]] | None = None, pr: bool = False,
          decode0: tuple[int, float] | None = None, store: tuple[str, ...] | None = None) -> Path:
    """Write the run dir under ``root``; returns its recording, ``<run_dir>/host`` (its phase labelled POINT).
    ``down``: target -> scrape rounds it was down in (default: decode0 in round 3). ``pr``: the scrape adds
    pr_families and the producer log its 10 s 'Gates closed' summaries. ``decode0``: (its --max-num-seqs, the tok/s
    its atom:generation_tokens_total counts). ``store``: the Store owners' command lines (STORE_OWNERS), with the
    master's procinfo row and scrape target."""
    run = root / RUN / "host"
    _json(run / "run.json", {
        "schema": "atom.sysprof.run/1", "run": RUN, "mode": "attach", "created_utc": "2026-01-05T15:30:00Z",
        "skill_sha": "0000000", "atom": {"interactivity": {"root": "/opt/atom"}}, "aiperf": {"version": "0.12.0"},
        "hosts": [
            {"name": HOST_A, "exec": [], "clock": {
                "start": {"offset_us": OFF_A * 1e6, "uncertainty_us": 30.0, "method": "exec"},
                "end": {"offset_us": OFF_A * 1e6, "uncertainty_us": 30.0, "method": "exec"}}},
            {"name": HOST_B, "exec": ["ssh", HOST_B], "clock": {
                "start": {"offset_us": OFF_B[0] * 1e6, "uncertainty_us": 40.0, "method": "exec"},
                "end": {"offset_us": OFF_B[1] * 1e6, "uncertainty_us": 40.0, "method": "exec"}}}],
        "nodes": [  # out of order: the source sorts P, D<i>
            {"name": "D1", "host": HOST_B, "tag": "D1", "gpus": [], "gpu_source": "unidentified"},
            {"name": "P", "host": HOST_A, "tag": "P", "gpus": [], "gpu_source": "unidentified"},
            {"name": "D0", "host": HOST_A, "tag": "D0", "gpus": [g for g, _ in GPUS_D0], "gpu_source": "spec"}],
        "servers": [
            {"name": "prefill", "role": "prefill", "node": "P", "url": "http://10.0.0.1:8000",
             "snapshot": "launch/prefill.json", "log": {"kind": "path", "path": "/logs/prefill.log"}},
            {"name": "decode0", "role": "decode", "node": "D0", "url": "http://10.0.0.2:8000",
             "snapshot": "launch/decode0.json", "log": {"kind": "pipe"}},
            {"name": "decode1", "role": "decode", "node": "D1", "url": "http://10.0.0.3:8000",
             "snapshot": "launch/decode1.json", "log": {"kind": "fd1", "path": "/logs/decode1.log"}}],
        "router": {"name": "router", "node": "P", "url": "http://10.0.0.1:28000", "snapshot": "launch/router.json",
                   "log": {"kind": "path", "path": "/logs/router.log"}},
        "services": [], "load": {"node": "P", "host": HOST_A}, "record": {"austin": ""},
        "observers": [{"kind": "scraper", "host": HOST_A, "node": "P"}, {"kind": "node-sampler", "host": HOST_A}],
        "status": "done"})
    pd = '{"kv_connector": "mooncake", "kv_role": "kv_producer"}'
    _json(run / "launch" / "prefill.json", {
        "argv": ["python3", "-m", "atom.entrypoints.openai_server", "--model", "/models/demo", "-tp", "1", "-pp", "2",
                 "--kv-transfer-config", pd],
        "env": {"ATOM_SYSPROF_SPANS": "1", "ATOM_KV_OFFLOAD": "mooncake_store", "TZ": "Etc/GMT-8"},
        "log_clock": {"gmtoff": GMT, "source": "TZ=Etc/GMT-8"}, "title_prefix": "ATOM"})
    _json(run / "launch" / "decode0.json", {
        "argv": ["python3", "-m", "atom.entrypoints.openai_server", "--model", "/models/demo", "-tp", "2",
                 *(["--max-num-seqs", str(decode0[0])] if decode0 else [])],
        "env": {"ATOM_SYSPROF_SPANS": "1"}, "log_clock": {"gmtoff": 0, "source": "/etc/localtime"}})
    _json(run / "launch" / "decode1.json", {
        "argv": ["python3", "-m", "atom.entrypoints.openai_server", "--model=/models/demo",
                 "--tensor-parallel-size=2"], "env": {}, "log_clock": {"gmtoff": 0, "source": "/etc/localtime"}})
    _json(run / "launch" / "router.json", {"argv": ["atomesh", "--port", "28000"], "env": {}})
    if interactivity:
        (run / "inputs" / "atom").mkdir(parents=True)
        (run / "inputs" / "atom" / "interactivity.py").write_text(INTERACTIVITY)
    write_aiperf(run / "aiperf")
    (run / "logs").mkdir(parents=True)
    (run / "logs" / "prefill.log").write_text(_engine_log(PREFILL_LOG + (GATES_LOG if pr else []), OFF_A, GMT))
    (run / "logs" / "decode1.log").write_text(_engine_log(DECODE1_LOG, OFF_B_MEAN, 0))
    (run / "logs" / "router.log").write_text(_router_log())
    tel = run / "telemetry"
    tel.mkdir(parents=True)
    owners = [(5081 + i, 1, "mooncake_client", c, 810 + i, "", None, "", None) for i, c in enumerate(store or ())]
    _telemetry(tel, [STORE_MASTER, *owners] if store is not None else [])
    _write_scrape(tel, {"decode0": {3}} if down is None else down, pr, decode0[1] if decode0 else 0.0, store is not None)
    _collector(run / "nodes" / "P", PROCS_P)
    _collector(run / "nodes" / "D0", PROCS_D0)
    _collector(run / "nodes" / "D1", [(0, 0, "ATOM::EngineCor", "ATOM::EngineCore", 3100, "", 9, "engine",
                                         None)], OFF_B_MEAN, proc_csv=True)
    return run

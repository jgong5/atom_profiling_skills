# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A synthetic P/D trace written the way the importer writes one, for the SQL views, the card and compare.

ATOM main's series only by default (no ROCm/ATOM#4369 family): a producer P-h1 (its scheduler, one PP stage with
the device timer's busy share), a decode D0-h2 (decode steps from the stand-in label), the decode node's GPU and a
non-RDMA NIC, a host-level process on h1 (a GPU and a NIC no node identifies), 30 client requests of which 3 failed,
GC spans on the PP head, coverage instants and launch instants. Options add the PR's families. Every value is made up.
"""

import json
import shlex

S = 1_000_000_000
T0 = 1_800_000_000 * S
WIN_S = 600
ERRORS = (4, 11, 23)  # request indexes that failed
TAGS = {"prefill": "P-h1", "decode0": "D0-h2"}
STAND_IN = ('atom:decode_batch_size_count{dp_rank="0"} (stand-in for atom:forward_steps_total: decode batches '
            "with decode rows, mixed steps included; dp_rank is the flattened dp*pp+pp_rank index)")


def ttft_ms(i: int) -> float:
    return 100.0 + 37.0 * ((i * 7) % 30)  # a spread of TTFTs, not sorted by start


def build(path, *, pp_stage: bool = False, pd_send: bool = False, gate: bool = False, pools: int | None = None,
          launches: dict | None = None, coverage: dict | None = None, run_schema: str = "skill",
          gc_spans: bool = True, store: bool = False, upstream_wait: bool = True, inflight: bool = True,
          interactivity: bool = True, cached: bool = True, prefix_cached: bool = True) -> str:
    """Write the trace; returns its path. pp_stage / pd_send / gate: ROCm/ATOM#4369's families present;
    pools: pd-send sender pools per stage; launches: name -> launch args (argv list, env dict, or None = no
    snapshot); coverage: the atom.coverage entries ('<family> <scope>' -> status). upstream_wait: the pp-stage
    upstream-wait part; inflight: the client's in-flight series; interactivity: the InferenceX tok/s/GPU (else
    AIPerf's own total); cached: the requests' cached tokens (AIPerf records without them when False); prefix_cached:
    the decode's prefix-cached token series."""
    from hostview import coverage as cov
    from hostview.trace.writer import TraceWriter, node_pid

    w = TraceWriter(str(path))
    w.clock_identity(T0 - 60 * S)
    lane = w.track(w.process(node_pid(511, 1), "run", ["role=run"], 0), "run phases")
    w.instant(lane, T0 - 60 * S, "atom.contract", {"contract": "1", "source": "sysprof export-run", "run": "/x/run",
                                                   "point": "C8", "run_schema": run_schema})
    win = {"conc": 8, "topo": "1p1d", "events_kv_receive_failed": 2, "events_status": "measured"}
    win.update({"tok_s_gpu": 1234.5} if interactivity else {"aiperf_total_tok_s": 2000.0})
    w.slice(lane, T0, WIN_S * S, "profiling window", win)
    pid = iter(range(10, 10_000))

    def proc(node: int, name: str, labels=()) -> int:
        return w.process(node_pid(node, next(pid)), name, list(labels), rank=next(pid))

    def series(up: int, track: str, value, unit: str = "") -> None:
        tr = w.counter_track(up, track, unit)
        for k in range(-3, WIN_S // 10 + 4):  # every 10 s, from before the window to after it
            w.counter(tr, T0 + k * 10 * S, value(k) if callable(value) else value)

    sch = proc(0, "P-h1 · scheduler (engine metrics)", ["node=P-h1"])
    for track, v in (("prefill computed tok/s", 8000.0), ("prefill passes/s", 2.0), ("requests finished/s", 3.0),
                     ("prompt tokens/s (incl. cached)", 20000.0), ("prefix hit HBM tok/s", 5000.0),
                     ("requests_waiting", 80.0), ("requests_running", 6.0), ("request queue seconds/s", 1.5),
                     ("requests queued/s", 3.0), ("kv blocks held by finished requests (share)", 0.1),
                     ("requests_deferred_free", 2.0), ("prefill small-pass share (< 16,320 new tok)", 0.5)):
        series(sch, track, v)
    if store:
        series(sch, "prefix hit Store tok/s", 1000.0)
    if gate:
        series(sch, "admission gate closed share gate=kv_blocks", 0.4)
        series(sch, "deferred free held leg=send", 1.5)
    st = proc(0, "P-h1 · PP stage 0 (engine metrics)", ["node=P-h1", "pp_stage=0"])
    series(st, "steps/s", 2.0)
    if pp_stage:
        series(st, "device: compute share", 0.6)
        if upstream_wait:
            series(st, "device: upstream wait share", 0.1)
    else:
        series(st, "device: busy share (compute + upstream wait)", 0.7)
    if pd_send:
        for track, v in (("pd-send queue ms/send", 40.0), ("pd-send write ms/send", 10.0), ("pd-send notify ms/send", 1.0),
                         ("pd-send sends/s", 3.0), ("pd-send queue seconds/s", 0.12), ("pd-send write seconds/s", 4.0),
                         ("pd-send lookup seconds/s", 0.4), ("pd-send notify seconds/s", 0.4)):
            series(st, track, v)
        if pools:
            series(st, "pd-send sender pools (tp_rank x dp_rank series)", float(pools))
    dec = proc(1 << 0, "D0-h2 · decode engine (engine metrics)", ["node=D0-h2", f"decode_steps={STAND_IN}"])
    for track, v in (("decode steps/s", 50.0), ("prompt tokens/s", 20000.0),
                     *([("prefix cached tok/s", 15000.0)] if prefix_cached else []), ("requests finished/s", 3.0), ("requests running", 30.0), ("decode batch rows/s (dp_rank 0)", 1500.0),
                     ("decode batches/s (dp_rank 0)", 50.0), ("decode context tok/s (dp_rank 0)", 3.0e6),
                     ("generated tok/s", 900.0)):
        series(dec, track, v)
    node = proc(1, "D0-h2 · node (h2)", ["node=D0-h2"])
    series(node, "mlx5_0 rx GB/s", 2.0)
    series(node, "mlx5_0 tx GB/s", 0.1)
    series(node, "gpu0 busy % (0000:85:00.0)", 90.0)
    host = proc(2, "h1 · host (P-h1,D1-h1)", ["host=h1"])
    series(host, "gpu0 busy % (0000:05:00.0)", 50.0)
    series(host, "eth9 rx GB/s", 5.0)
    client = proc(3, "client · requests (aiperf, one lane per in-flight slot)", ["role=client"])
    if inflight:
        series(client, "requests in flight", 8.0)
    tr = w.track(client, "slot 000")
    for i in range(30):
        args = {"isl": 1000 + i, "osl": 0 if i in ERRORS else 100, "cached_tokens": 200,
                "ttft_ms": 0.0 if i in ERRORS else ttft_ms(i), "x_request_id": f"r{i}", "conversation": f"c{i % 3}"}
        if not cached:
            del args["cached_tokens"]
        if i in ERRORS:
            args["error"] = 1
        w.slice(tr, T0 + (5 + 19 * i) * S, 8 * S, "request", args)
    if gc_spans:
        hp = node_pid(0, 20_000)
        head = w.process(hp, "P-h1 · EngineCore_PP0 (head)", ["node=P-h1", "role=pp_head_engine", "stage=0"], rank=1)
        th = w.thread(head, hp, hp, "MainThread")
        for k in range(100):
            w.slice(th, T0 + k * 5 * S, 3_000_000 if k % 10 else 30_000_000, "gc.gen2" if k % 10 == 0 else "gc.gen0")
    for name, snap in (launches or {}).items():
        args = {"name": name, "kind": "router" if name == "router" else "server",
                "role": "prefill" if name.startswith("prefill") else "decode" if name.startswith("decode") else "",
                "node": name, "log": "path", "log_path": ""}
        if name in TAGS:  # the importer tags a server's launch with its node (the verdict maps node -> server)
            args["tag"] = TAGS[name]
        if snap is None:
            args["snapshot"] = f"config not read: no launch snapshot for {name}"
        else:
            args.update(snapshot=f"launch/{name}.json", argv=shlex.join(snap[0]), env=json.dumps(snap[1], sort_keys=True))
        w.instant(lane, T0 - 60 * S, "atom.launch", args)
    if coverage:
        cov.write(w, lane, T0 - 60 * S, coverage)
    w.close()
    return str(path)


PR = "(ROCm/ATOM#4369 (open)); this ATOM build does not export it"
MAIN_COVERAGE = {
    "records": "present",
    "scrape prefill": "present",
    "pp-stage prefill": f"not measured: needs atom:pp_stage_seconds_total, atom:pp_stage_steps_total {PR}",
    "pd-send-phase prefill": f"not measured: needs atom:pd_send_phase_seconds {PR}",
    "prefill-admission prefill": f"not measured: needs atom:prefill_admission_stops_total, "
                                 f"atom:prefill_admission_gate_seconds_total {PR}",
    "deferred-free prefill": f"not measured: needs atom:requests_deferred_free_seconds_total {PR}",
    "gc-pause prefill": f"not measured: needs atom:gc_pause_seconds {PR}",
    "gc-pause decode0": f"not measured: needs atom:gc_pause_seconds {PR}",
    "device timer decode0": "not measured: device timer off on decode0 (set ATOM_ENABLE_METRICS_DEVICE_TIMER=1)",
    "store lookups prefill": "not applicable: no Store in the deployment",
}

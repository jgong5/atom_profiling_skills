# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The engine-metric tracks the importer writes from the /metrics scrape: one row each (stdlib only).

A row names the process it sits on (``scope``: a PP stage of the producer, the producer's scheduler, a decode, a GC
process, the router, a Store master), its track name, unit and kind, the series it reads and the coverage family it
belongs to. The kinds: ``rate`` (per second of a counter), ``gauge`` (the value at each scrape) and ``mean`` (the
per-interval ratio of a histogram's ``_sum`` to its ``_count``). A row reads the sum of the series of ``metric`` whose
labels match ``labels`` and the scope's own (a stage's ``pp_rank``, a GC process); ``each`` writes one track per value
of those labels, their values filling the name. ``coverage.ENGINE`` is the view of the rows with a coverage family.
Tracks that combine two series otherwise, and those read from logs, are the importer's code.
"""

from __future__ import annotations

from dataclasses import dataclass, field

ENGINE_CHANGE = "ROCm/ATOM#4369 (open)"
# ATOM main has no forward_steps_total; this counter stands in for it (exact on P/D decode targets)
STEPS_STAND_IN = ('atom:decode_batch_size_count{dp_rank="0"} (stand-in for atom:forward_steps_total: decode batches '
                  "with decode rows, mixed steps included; dp_rank is the flattened dp*pp+pp_rank index)")
# the deployment roles whose /metrics a scope's process reads
SCOPE_ROLES = {"stage": ("prefill",), "scheduler": ("prefill",), "decode": ("decode", "standalone"),
               "gc": ("prefill", "decode", "standalone"), "router": ("router",), "store": ("store",)}


@dataclass(frozen=True)
class EngineTrack:
    scope: str  # a SCOPE_ROLES key
    name: str  # {label} fields: the row's each values, and the scope's (a Store master's {target})
    unit: str
    kind: str  # rate | gauge | mean
    metric: str
    labels: dict[str, str] = field(default_factory=dict)
    scale: float = 1.0
    coverage: str = ""  # the coverage family ('' when none)
    each: tuple[str, ...] = ()
    nonzero: bool = False  # each: only the values whose series moved
    per: str = ""  # divide by the number of this label's values (a share per rank)
    change: str = ENGINE_CHANGE  # the ATOM change that brings the family
    # (series, labels, source) read when the metric is absent; the scope's code writes such a row
    stand_in: tuple[str, dict[str, str], str] | None = None

    @property
    def roles(self) -> tuple[str, ...]:
        return SCOPE_ROLES[self.scope]


T = EngineTrack
_PARTS = (("gpu_forward", "device: compute share"), ("gpu_recv_wait", "device: upstream wait share"),
          *((x, f"host: {x} share") for x in "prepare launch send post".split()),  # launch: kernel launches
          ("recv_wait", "host: recv wait share"), ("kv_status", "host: kv_status share"),
          ("connector", "host: connector share"), ("out_wait", "reporter: out_wait share"),
          ("ack_wait", "reporter: ack_wait share"),
          *((f"loop_{x}", f"loop: {x} share") for x in ("util", "held", "meta", "idle", "connector", "rpc", "kv", "report")))
_TP0 = {"tp_rank": "0", "pp_rank": "0"}
_DP0 = {"dp_rank": "0"}

ENGINE_TRACKS: tuple[EngineTrack, ...] = (
    # a PP stage of the producer (its pp_rank selected)
    *(T("stage", name, "fraction of wall", "rate", "atom:pp_stage_seconds_total", {"part": part}, coverage="pp-stage")
      for part, name in _PARTS),
    T("stage", "steps/s", "1/s", "rate", "atom:pp_stage_steps_total", coverage="pp-stage"),
    # ms/send mixes ok and failed sends; the window quantiles count ok sends only
    *(T("stage", f"pd-send {ph} ms/send", "ms", "mean", "atom:pd_send_phase_seconds", {"phase": ph}, 1000.0,
        "pd-send-phase") for ph in ("queue", "write", "notify", "lookup")),
    T("stage", "pd-send sends/s", "1/s", "rate", "atom:pd_send_phase_seconds_count", {"phase": "total"},
      coverage="pd-send-phase"),
    # Little's L: sends queued / workers busy in that phase
    *(T("stage", f"pd-send {ph} seconds/s", "s/s", "rate", "atom:pd_send_phase_seconds_sum", {"phase": ph},
        coverage="pd-send-phase") for ph in ("queue", "lookup", "write", "notify")),
    # the producer's scheduler
    *(T("scheduler", g, "", "gauge", f"atom:{g}") for g in (
        "requests_running", "requests_waiting", "requests_parked_kv_load", "requests_partial_prefill",
        "requests_deferred_free", "kv_cache_usage_ratio")),
    T("scheduler", "requests finished/s", "1/s", "rate", "atom:requests_finished_total"),
    T("scheduler", "prompt tokens/s (incl. cached)", "tok/s", "rate", "atom:prompt_tokens_total"),
    T("scheduler", "admission stops/s gate={reason} (count per pass, not time)", "1/s", "rate",
      "atom:prefill_admission_stops_total", coverage="prefill-admission", each=("reason",)),
    # time-weighted: seconds each gate was closed while a request waited (gates closed together each count)
    T("scheduler", "admission gate closed share gate={gate}", "fraction of wall", "rate",
      "atom:prefill_admission_gate_seconds_total", coverage="prefill-admission", each=("gate",), nonzero=True,
      per="dp_rank"),
    # finished requests still holding blocks, by the connector leg holding them (request-seconds -> mean held)
    T("scheduler", "deferred free held leg={leg}", "requests", "rate", "atom:requests_deferred_free_seconds_total",
      coverage="deferred-free", each=("leg",), nonzero=True),
    T("scheduler", "prefill computed tok/s", "tok/s", "rate", "atom:prefill_batch_tokens_sum"),
    T("scheduler", "prefill passes/s", "1/s", "rate", "atom:prefill_batch_tokens_count"),
    # attention context per pass (sum of its rows' chunk ends): atom.stagefit's ctx/step
    T("scheduler", "prefill context tok/s", "tok/s", "rate", "atom:prefill_context_tokens_sum"),
    T("scheduler", "prefix hit HBM tok/s", "tok/s", "rate", "atom:prefix_cache_cached_tokens_total"),
    T("scheduler", "prefix hit Store tok/s", "tok/s", "rate", "atom:prefix_cache_offload_tokens_total"),
    T("scheduler", "request queue seconds/s", "s/s", "rate", "atom:request_queue_time_seconds_sum"),
    T("scheduler", "requests queued/s", "1/s", "rate", "atom:request_queue_time_seconds_count"),
    # a decode (an aggregated server's too)
    T("decode", "decode steps/s", "1/s", "rate", "atom:forward_steps_total", {"model": "target", "phase": "decode"},
      coverage="forward-steps", change='not ported to ATOM main; atom:decode_batch_size_count{dp_rank="0"} stands in',
      stand_in=("atom:decode_batch_size_count", _DP0, STEPS_STAND_IN)),
    T("decode", "decode batch (mean, dp_rank 0)", "seqs", "mean", "atom:decode_batch_size", _DP0),
    T("decode", "gpu forward ms/step (tp_rank 0)", "ms", "mean", "atom:gpu_forward_seconds", _TP0, 1000.0),
    T("decode", "P->D kv transfer s (mean)", "s", "mean", "atom:pd_kv_transfer_seconds"),
    # the parts of the means, for ratios of window means (a mean of 10 s ratios is biased); every TP rank's forward
    # parts give the slowest rank's forward per interval (rank skew)
    T("decode", "gpu forward share (tp_rank {tp_rank})", "fraction of wall", "rate", "atom:gpu_forward_seconds_sum",
      {"pp_rank": "0"}, each=("tp_rank",)),
    T("decode", "gpu forwards/s (tp_rank {tp_rank})", "1/s", "rate", "atom:gpu_forward_seconds_count", {"pp_rank": "0"},
      each=("tp_rank",)),
    T("decode", "decode batch rows/s (dp_rank 0)", "rows/s", "rate", "atom:decode_batch_size_sum", _DP0),
    T("decode", "decode batches/s (dp_rank 0)", "1/s", "rate", "atom:decode_batch_size_count", _DP0),
    T("decode", "P->D kv transfers in flight", "transfers", "rate", "atom:pd_kv_transfer_seconds_sum"),
    T("decode", "P->D kv transfers/s", "1/s", "rate", "atom:pd_kv_transfer_seconds_count"),
    T("decode", "decode context tok/s (dp_rank 0)", "tok/s", "rate", "atom:decode_context_tokens_sum", _DP0),
    # compare's engine rows (atom_metrics_engine): generated tokens, MTP acceptance, preemptions
    T("decode", "generated tok/s", "tok/s", "rate", "atom:generation_tokens_total"),
    T("decode", "mtp accepted tokens/s", "tok/s", "rate", "atom:mtp_accepted_tokens_total"),
    T("decode", "mtp decode steps/s", "1/s", "rate", "atom:mtp_decode_steps_total"),
    T("decode", "preemptions/s", "1/s", "rate", "atom:preemptions_total"),
    *(T("decode", f"requests {st}", "", "gauge", "atom:scheduler_requests", {"state": st})
      for st in ("running", "waiting", "waiting_kv")),
    T("decode", "kv_cache_usage_ratio", "", "gauge", "atom:kv_cache_usage_ratio"),
    # decode-side prefix hits (prefix_cache_cached / prompt tokens), finished requests, queue time (includes the wait
    # for P->D KV)
    T("decode", "prompt tokens/s", "tok/s", "rate", "atom:prompt_tokens_total"),
    T("decode", "prefix cached tok/s", "tok/s", "rate", "atom:prefix_cache_cached_tokens_total"),
    T("decode", "requests finished/s", "1/s", "rate", "atom:requests_finished_total"),
    T("decode", "request queue seconds/s", "s/s", "rate", "atom:request_queue_time_seconds_sum"),
    T("decode", "requests queued/s", "1/s", "rate", "atom:request_queue_time_seconds_count"),
    # GC pause seconds per engine process (its process label selected) and generation
    T("gc", "gc pause share", "fraction of wall", "rate", "atom:gc_pause_seconds_sum", coverage="gc-pause"),
    T("gc", "gc pause ms/s gen{generation}", "ms/s", "rate", "atom:gc_pause_seconds_sum", scale=1000.0,
      coverage="gc-pause", each=("generation",)),
    T("gc", "gc collections/s gen{generation}", "1/s", "rate", "atom:gc_pause_seconds_count", coverage="gc-pause",
      each=("generation",)),
    # the router
    T("router", "admission queued", "", "gauge", "mesh_admission_queued_requests"),
    T("router", "requests/s", "1/s", "rate", "mesh_router_requests_total"),
    T("router", "request errors/s", "1/s", "rate", "mesh_router_request_errors_total"),
    T("router", "ttft s (mean)", "s", "mean", "mesh_router_ttft_seconds"),
    T("router", "tpot ms (mean)", "ms", "mean", "mesh_router_tpot_seconds", scale=1000.0),
    T("router", "request duration s (mean)", "s", "mean", "mesh_router_request_duration_seconds"),
    T("router", "route {pool}/{branch} per s", "1/s", "rate", "mesh_route_branch_total", each=("pool", "branch")),
    T("router", "route {pool}/{branch} selected worker active requests (mean)", "requests", "mean",
      "mesh_route_selected_worker_active_requests", each=("pool", "branch")),
    T("router", "route {pool} prefix match ratio sum/s", "1/s", "rate", "mesh_route_prefix_match_ratio_sum",
      each=("pool",)),
    T("router", "route {pool} prefix matches/s", "1/s", "rate", "mesh_route_prefix_match_ratio_count", each=("pool",)),
    T("router", "route {pool} prefix match ratio (mean)", "ratio", "mean", "mesh_route_prefix_match_ratio",
      each=("pool",)),
    T("router", "route {pool} {kind} tokens/s", "tok/s", "rate", "mesh_route_cache_tokens_total", each=("pool", "kind")),
    # a Store master
    T("store", "{target} allocated GiB", "GiB", "gauge", "master_allocated_bytes", scale=1 / 2**30),
    T("store", "{target} evicted GiB/s", "GiB/s", "rate", "master_evicted_size_bytes", scale=1 / 2**30),
    # the objects the Store writes: key count change plus evicted keys (the master counts batches, not objects, put)
    T("store", "{target} keys", "keys", "gauge", "master_key_count"),
    T("store", "{target} evicted keys/s", "1/s", "rate", "master_evicted_key_count"),
)

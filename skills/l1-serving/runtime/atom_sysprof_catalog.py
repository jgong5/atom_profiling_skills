# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM sysprof: each process role, declared once (data and two readers of it, stdlib only).

ROLES holds one row per role: its hook triggers and span catalog, its title patterns, span-name
prefix, collector sample rate, display label and order. The hook, the collector, the spec's rate
default and the exporter's process names all read these rows; `api`, `router` and the Store's
processes are unhooked rows (no trigger), named from their titles alone.

`spans.py` arms one role per process: the role whose trigger runs first. A target is
(module, qualname, label, flags); flags, comma-separated: "cpu" (thread CPU at enter /
exit as well), "gen" (a generator: PY_YIELD / PY_RESUME too), args (below). A qualname
may reach into a function (`f.<locals>.g`, `f.<locals>.<lambda>`, `f.<locals>.Cls.meth`):
the code object is found in the enclosing function's constants. Deployed standalone as
`atom_sysprof_catalog.py` next to `atom_sysprof_spans.py`. A flag "opt" marks a target an
ATOM build may lack: the hook still lists it as missing, the export calls that expected.

Rules for a target: once per pass / step / RPC / request / P->D send at most, never per
block or token; host code only (never inside the compiled model or a captured graph);
a function, not a generator, unless flagged "gen". A "gen" target's first slice is
PY_START to its first PY_YIELD, each later one (decode flag "resumed") PY_RESUME to the
next yield or return: for aiter's MessageQueue.acquire_read / acquire_write
(@contextmanager) the first is the ring wait, the resumed one the flag bookkeeping
after the caller's (un)pickle. Every target resolves on ROCm/ATOM main by AST
(attach/check.py, `python -m hostview.attach.check <atom-root>`; tests/l1_serving runs it);
aiter's against the aiter build in use (same generator, one yield). Targets of other
builds go in ATOM_SYSPROF_SPANS_EXTRA (spans.py), never here.

Cost: one event = one 16-byte record, a span = 2 events (4 with "cpu"); a span costs
about 1.3 us on a VM ("cpu" +2.3 us; bare metal about half). A role's cost per second is
its rate of work x the spans that work takes x that unit cost; the spans per unit,
counted from the code paths:

  role                       spans per unit of work
  pp_stage_engine            ~10 a step (an idle lap ~9)
  model_worker, PP stage     forward thread per step; the relay thread ~7 a step
  model_worker, decode TP    ~25 a step
  engine                     ~22 a step (a decode EngineCore)

The ring waits ("gen", 2 slices = 4 events an RPC) add on top: the runner's
acquire_read per dequeued RPC, the senders' acquire_write per enqueue.

Args: a flag `arg:<name>=<expr>` captures one int64 at PY_START, `ret:<name>=<expr>`
at PY_RETURN, one ARG record each (<= 3 a target); `arg?:` / `ret?:` only with
ATOM_SYSPROF_ARGS=1, and ATOM_SYSPROF_ARGS=0 drops all (the plain callbacks then).
<expr>: a local, local.attr, local[int or str constant], len(x), int(x), nested; at
PY_START only parameters are bound (spans.py refuses any other local, per target in the
header's "args_refused"), at PY_RETURN any local and `_rv` (the return value). An int is
kept (a wider one mod 2**64, signed), a str hashed (spans.h64), a value that cannot be
read (unbound, a missing key) writes nothing. Only on targets that run <= ~200-300/s a
process (per send / request), never a "gen" one; attributes plain data (a property runs
in the callback). Measured on the VM (bare metal ~half): a
span's capture 1.2-2.5 us (a frame read, f_locals or PyFrame_GetVar, 0.15-0.65 us, then
~0.3-0.45 us a value, mostly its ring record), no net allocation; a plain target runs
the same instructions as without args, a cpu one without args in such a role +40-90 ns.
A process that captures args R times a second spends about R x 2.5 us of its GIL a
second on the VM.
"""

from __future__ import annotations

import re

_PPE = "atom.model_engine.pp_engine_core"
_PPT = "atom.distributed.pp_transport"
_IPC = "atom.distributed.pp_ipc"
_SCH = "atom.model_engine.scheduler"
_BM = "atom.model_engine.block_manager"
_AP = "atom.model_engine.async_proc"
_BTC = "atom.model_engine.block_table_codec"
_EC = "atom.model_engine.engine_core"
_EU = "atom.model_engine.engine_utility"
_MR = "atom.model_engine.model_runner"
_KVS = "atom.kv_transfer.offload.kv_store"
_MULTI = "atom.kv_transfer.disaggregation.multi.multi_connector"
_MC = "atom.kv_transfer.disaggregation.mooncake.mooncake_connector"
_SP = "atom.kv_transfer.disaggregation.mooncake.send_process"
_SPC = "_connector_class.<locals>.SendProcessConnector"  # defined inside a function
_MQ = "aiter.dist.shm_broadcast"
_TCS = "torch.cuda.streams"

# PP head (EngineCore_PP0), resolved against ROCm/ATOM main f8b83d0805.
# Per pass ~5.5/s, per loop iteration ~50-350/s, per request ~15/s.
PP_HEAD: tuple[tuple[str, str, str, str], ...] = (
    # -- loop --
    (_PPE, "PPEngineCoreProc._pp_head_step", "head.step", ""),
    (_EU, "EngineUtilityHandler.push_metrics", "loop.metrics", ""),
    (_EC, "EngineCore._wait_for_input", "loop.idle_wait", ""),  # the idle head waits for input here
    (_EC, "EngineCore._advance_idle_kv_transfer", "poll.idle", ""),
    # -- schedule: gates, tier lookups, publish of Store hits, admission, batch --
    (_SCH, "Scheduler.schedule", "schedule", "cpu"),
    (_SCH, "Scheduler._prioritize_ready_remote_kv_requests", "schedule.ready_loads", ""),
    (_BM, "BlockManager.publish_loaded_prefix", "schedule.publish_store_hit", ""),
    (_SCH, "Scheduler._prefetch_waiting_lookups", "schedule.tier_prefetch", ""),
    (_SCH, "Scheduler._early_load_tier_prefixes", "schedule.early_load", ""),
    (_SCH, "Scheduler._probe_hbm_prefix", "admit.hbm_probe", ""),
    (_SCH, "Scheduler._query_connector_prefill_match", "admit.tier_match", ""),
    (_SCH, "Scheduler._allocate_admitted_prefill", "admit.allocate",
     "cpu,arg:seq=seq.id,arg:cached=num_cached_blocks"),  # per admission ~15/s
    (_SCH, "Scheduler._build_prefill_batch", "batch.build",
     "cpu,arg:tokens=total_tokens_num_prefill,arg:reqs=num_seqs_prefill"),  # the pass's size, ~5/s
    (f"{_KVS}.scheduler", "KVStoreOffloadScheduler._build_load_request", "store.load_stamp", "arg:seq=seq.id"),  # load queued
    (_MULTI, "MultiConnectorScheduler.build_connector_meta", "batch.connector_meta", ""),
    ("atom.kv_transfer.offload.mooncake_store.scheduler",
     "MooncakeStoreOffloadScheduler._ensure_lookup_pin", "lease.check", ""),
    ("atom.kv_transfer.offload.mooncake_store.scheduler",
     "MooncakeStoreOffloadScheduler._renew_before_load", "lease.renew_sync", ""),  # the state tier's too
    (_BM, "BlockManager.take_state_maintenance_ops", "batch.state_ops", ""),
    # -- dispatch (下发): connector RPC, metadata fan-out, forward RPC; call_func waits for
    #    the reply inline (wait=1): its off-CPU self time (classes.sql) --
    (_AP, "AsyncIOProcManager.call_func", "dispatch.rpc", "cpu,arg:wait=int(wait_out)"),
    (_BTC, "BlockTableDeltaEncoder.encode_rpc", "dispatch.rpc_encode", ""),
    (_MQ, "MessageQueue.enqueue", "dispatch.rpc_enqueue", ""),
    (_MQ, "MessageQueue.acquire_write", "dispatch.rpc_enqueue.wait", "gen"),  # to its yield: a free ring slot
    (_PPT, "PPStageTransport.send_metadata", "dispatch.send_metadata", "cpu"),
    (_BTC, "BlockTableDeltaEncoder.encode", "dispatch.table_encode", ""),
    (_PPE, "PPEngineCoreProc._dispatch_connector_only_batch", "dispatch.connector_only", ""),
    # -- poll: kv_status, deferred release --
    (_PPE, "PPEngineCoreProc._poll_kv_transfer_progress", "poll", ""),
    (_AP, "AsyncIOProcManager.call_func_with_aggregation", "poll.workers", ""),
    (_PPT, "PPStageTransport.recv_kv_status", "poll.recv_kv_status", ""),
    (_SCH, "Scheduler._update_from_kv_xfer_finished", "poll.apply", ""),
    (_BM, "BlockManager.deallocate", "poll.free", "arg:seq=seq.id,arg:blocks=len(seq.block_table)"),  # ~15/s
    (_SCH, "Scheduler._connector_should_defer_free", "finish.defer", "arg:seq=seq.id,ret:defer=int(_rv)"),  # finish -> hold
    # -- completions and outputs --
    (_PPE, "PPEngineCoreProc._collect_pp_completions", "collect", ""),
    (_PPT, "PPStageTransport.recv_completion", "collect.recv", ""),
    (_SCH, "Scheduler.postprocess", "collect.postprocess", ""),
    (_EC, "yield_gil", "gil.yield", ""),
)

# A downstream PP stage's EngineCore (EngineCore_PP1..7, `_downstream_busy_loop`): it
# only relays. A busy lap is stage.recv (a batch) -> stage.rpc (connector metadata, no
# reply) -> stage.rpc (the forward, waited) [-> stage.kv_status] [-> stage.report on the
# last stage, after its pp_collect_output RPC]; an idle lap is
# stage.recv (timed out) -> stage.kv_status -> stage.rpc (flush_pp_send, waited). Which
# stage.rpc is the forward: the one the stage's runner spends in runner.forward. Per
# step 5.5/s ~10 spans; idle laps <= 1000 / metadata_poll_ms (100 ms without chunked
# transfer, which the send process requires).
PP_STAGE: tuple[tuple[str, str, str, str], ...] = (
    (_PPT, "PPStageTransport.recv_metadata", "stage.recv", "cpu"),  # wall - cpu = upstream wait
    (_BTC, "BlockTableDeltaDecoder.decode", "stage.recv.tables", ""),  # only a batch with requests
    (_AP, "AsyncIOProcManager.call_func", "stage.rpc", ""),
    (_BTC, "BlockTableDeltaEncoder.encode_rpc", "stage.rpc.encode", ""),
    (_MQ, "MessageQueue.enqueue", "stage.rpc.enqueue", ""),  # pickles the batch for the worker
    (_MQ, "MessageQueue.acquire_write", "stage.rpc.enqueue.wait", "gen"),  # to its yield: a free ring slot
    (_PPE, "PPEngineCoreProc._poll_and_send_kv_status", "stage.kv_status", ""),
    (_AP, "AsyncIOProcManager.call_func_with_aggregation", "stage.kv_status.poll", ""),
    (_PPT, "PPStageTransport.send_kv_status", "stage.kv_status.send", ""),
    (_PPT, "PPStageTransport.send_completion", "stage.report", ""),
    (_EU, "EngineUtilityHandler.push_metrics", "loop.metrics", ""),  # 1/s: poll_forward_metrics RPC
    (_EU, "EngineUtilityHandler.process_queue", "loop.utility", ""),
    (_EC, "EngineCore.pull_and_process_input_queue", "loop.input", ""),
)

# The P/D write path's Python-visible steps (MooncakeConnector, in the send child or,
# with ATOM_PD_SEND_PROCESS=0, in the stage's runner). Per send (~120/s a stage): one
# xfer with its ready wait and notify, one staged lifecycle, per staging slot (1-2) a
# credit / slot wait, the gather sync, the descriptor build (staged, not landed) and
# the RDMA call. Not reachable: the native engine
# call alone (pd.rdma = engine call + the chunk slicing) and pybind's list marshalling.
# Args: pd.xfer's write_nonce (random per consumer rank and request, the same at every
# stage: pairs a send with its pd.listen.submit, and one send across the stages),
# transfer_id (the request: a DCP8 decode sends it 8 times a stage) and its dst blocks;
# pd.build's items (regions x slot chunks), plan_pages (the plan's, the same at every call: not
# a per-call `pages` to sum) and descriptors (`_rv[0]`).
PD_WRITE: tuple[tuple[str, str, str, str], ...] = (
    (_MC, "MooncakeConnector._execute_transfer", "pd.xfer",
     ('cpu,arg:nonce=request_data["write_nonce"],arg:transfer=request_data["transfer_id"],'
      'arg:dst_blocks=len(request_data["dst_block_ids"])')),
    (_MC, "MooncakeConnector._get_kv_cache_ready_event", "pd.ready_wait", ""),  # in-process path
    (_MC, "MooncakeConnector._execute_block_slot_transfer", "pd.write.slotted", ""),
    (_MC, "MooncakeConnector._execute_block_transfer", "pd.write.blocks", ""),
    (_MC, "MooncakeConnector._execute_staged_transfer", "pd.staged", ""),
    ("atom.kv_transfer.disaggregation.mooncake.landing", "LandingCredits.acquire", "pd.credit_wait", ""),
    (_MC, "MooncakeConnector._write_staging_slot", "pd.slot", ""),
    (_MC, "SlotPool.acquire", "pd.slot_wait", ""),
    (_TCS, "Stream.synchronize", "cuda.stream_sync", ""),  # the gather's (and index upload's) wait
    ("atom.kv_transfer.disaggregation.transfer_plan", "TransferPlan.direct_descriptors", "pd.build",
     "ret:items=len(items),ret:plan_pages=len(self.destination_pages),ret:desc=len(_rv[0])"),  # ~2 a send
    (_MC, "MooncakeConnector._rdma_write", "pd.rdma", "cpu,arg?:desc=len(src_addrs)"),  # wall - cpu: GIL, NIC
    (_MC, "MooncakeConnector._notify_transfer_result", "pd.notify", ""),
    (_MC, "MooncakeConnector._send_on_socket", "pd.notify.send", ""),  # lock wait + send
)

# The P/D send child (ATOM::pd-send-pp<k>, `child_main`, ATOM_PD_SEND_PROCESS=1): the write
# path above, its own overrides, the listener's per-request steps and the main thread's
# READY / SAVED.
# Queue wait of a send = its pd.listen.submit (listener) to its pd.xfer (a worker),
# matched by write_nonce (args; FIFO order of one executor without them). The request's
# transfer_id on pd.listen.submit and pd.listen.release pairs a write request with its release.
PD_SEND: tuple[tuple[str, str, str, str], ...] = (
    *(t for t in PD_WRITE if t[2] != "pd.ready_wait"),
    (_SP, f"{_SPC}._get_kv_cache_ready_event", "pd.ready_wait", ""),  # ReadyTable.wait for READY
    (_SP, f"{_SPC}._rdma_write", "pd.rdma.check", ""),  # staging range check around pd.rdma
    ("concurrent.futures.thread", "ThreadPoolExecutor.submit", "pd.listen.submit",
     'arg:nonce=args[0]["write_nonce"],arg:transfer=args[0]["transfer_id"]'),  # submit(self._execute_transfer, request_data)
    (_MC, "MooncakeConnector._ack_write_request", "pd.listen.ack", ""),
    (_MC, "MooncakeConnector._record_release", "pd.listen.release", "arg:transfer=transfer_id"),  # a decode rank's release
    ("multiprocessing.connection", "_ConnectionBase.recv", "pd.stage.recv", ""),  # waits for READY
    (_SP, "ReadyTable.mark", "pd.stage.ready", ""),
    (_MC, "MooncakeConnector.cache_saved_prefills", "pd.stage.saved", ""),  # the child keeps the base's
    (_SP, "child_main.<locals>.report", "pd.report", "arg:kind=len(kind)"),  # DONE / UNREAD to the stage, under a lock
    (_PPT, "PPKVStatusPusher.try_send", "pd.report.push", "ret:ok=int(_rv)"),  # a report pushed to the head's kv_status
)

# A ModelRunner worker (ATOM::TP<r>, `AsyncIOProc.busy_loop`): a PP stage's (parent
# EngineCore_PP<k>) or a decode TP rank's. Host side only: the model call runs inside
# runner.run_model, whose time outside runner.recv / runner.send is the launch.
RUNNER: tuple[tuple[str, str, str, str], ...] = (
    # -- the RPC loop: dequeue (the shm ring's reader spins while idle in acquire_read,
    #    then dequeue unpickles the batch: the worker's end of dispatch), decode --
    (_AP, "AsyncIOProc.get_func", "rpc.recv", "cpu"),
    (_MQ, "MessageQueue.dequeue", "rpc.dequeue", ""),  # its own time: the unpickle (host)
    (_MQ, "MessageQueue.acquire_read", "rpc.dequeue.wait", "gen"),  # PY_START to its yield: the read wait
    (_BTC, "BlockTableDeltaDecoder.decode_rpc", "rpc.decode", ""),
    # -- forward (pp_stage.py's parts: prepare, recv_wait, launch, send, post) --
    (_MR, "ModelRunner.forward", "runner.forward", "cpu"),
    (_MR, "ModelRunner._advance_forward_vars", "runner.vars_rotate", ""),
    (_MR, "ModelRunner._gate_staging_reuse", "runner.staging_gate", ""),
    (_MR, "ModelRunner.prepare_model", "runner.prepare", "cpu"),
    (_MR, "ModelRunner.prepare_sample", "runner.prepare.sample", ""),
    (_MR, "ModelRunner.prepare_inputs", "runner.prepare.inputs", ""),
    (_MR, "tokenIDProcessor.prepare_input_ids", "runner.prepare.input_ids", ""),
    (_MR, "tokenIDProcessor.recv_async_output", "runner.prev_tokens_wait", ""),
    (_MR, "ModelRunner.run_model", "runner.run_model", ""),
    (_IPC, "PPIpcReceiver.recv", "runner.recv", ""),  # upstream hidden states (HIP IPC ring)
    (_IPC, "PPIpcReceiver.finish_aux", "runner.recv.aux", ""),
    (_IPC, "PPIpcSender.send", "runner.send", ""),  # into the next stage's ring
    (_IPC, "_recv_obj", "pp.gloo_recv", ""),  # in recv: upstream's slot; in send: the ack
    (_IPC, "_send_obj", "pp.gloo_send", ""),
    ("atom.distributed.pp_comm", "recv_intermediate_tensors", "runner.recv", ""),  # NCCL path
    ("atom.distributed.pp_comm", "async_send_intermediate_tensors", "runner.send", ""),
    ("atom.distributed.pp_comm", "commit_pp_send_work", "runner.send.commit", ""),
    (_MR, "ModelRunner.run_lm_head", "runner.lm_head", ""),
    (_MR, "ModelRunner.postprocess", "runner.post", "cpu"),
    (_MR, "ModelRunner._defer_pp_last_output", "runner.post.defer", ""),
    (_MR, "ModelRunner.propose_draft_token_ids", "runner.propose", ""),
    (_MR, "ModelRunner._kv_after_forward", "runner.kv_after_forward", ""),
    (_MR, "ModelRunner._record_kv_cache_ready", "runner.kv_ready", ""),
    # -- the other RPCs --
    (_MR, "ModelRunner.process_kvconnector_output", "runner.connector", ""),
    (_MR, "ModelRunner._process_kvconnector_output_relocating", "runner.connector", ""),
    (_MULTI, "MultiConnector.start_load_kv", "kv.start_load", ""),
    (f"{_KVS}.worker", "KVStoreOffloadConnector._do_load_req", "store.load", "cpu,arg:req=req.req_id"),  # a load thread's load
    (f"{_KVS}.worker", "KVStoreOffloadConnector._report_load_terminal", "store.load_done", "arg:req=req.req_id,arg:ok=int(ok)"),
    (_MR, "ModelRunner.async_proc_aggregation", "runner.kv_poll", ""),
    (_MULTI, "MultiConnector.get_finished", "kv.get_finished", ""),
    (_MR, "ModelRunner.flush_pp_send", "runner.flush_send", ""),
    (_MR, "ModelRunner.poll_forward_metrics", "runner.metrics", ""),
    # -- the last stage's output RPC; event waits: its sampled ids' copy, the relay's READY,
    #    a Store load's fence --
    (_MR, "ModelRunner.pp_collect_output", "runner.pp_collect", ""),
    (_TCS, "Event.synchronize", "cuda.event_sync", ""),
    # -- P/D: the stage's end of the send child (relay thread, the forward's poll) --
    (_SP, "StageLink.ready", "pd.relay.queue", ""),
    (_SP, "StageLink.poll_done", "pd.poll_done", ""),
    ("multiprocessing.connection", "_ConnectionBase.send", "pipe.send", ""),
    # -- P/D in the runner itself (ATOM_PD_SEND_PROCESS=0, the default) --
    *PD_WRITE,
)

# A non-PP EngineCore (decode; `EngineCore.busy_loop`, DP's too). Per step ~20 spans.
# While a decode EC has requests but none past PrefillDone it spins (its step returns
# without a forward): ~5 spans a lap (ec.step, schedule, loop.utility, loop.input,
# gil.yield), up to ~1e5 spans/s and a few MB/s of drain during ramps and at low load,
# inside the 1 << 20 ring a second; the loop split shows those laps as host time.
# gil.yield stays: its wall time is the GIL hand-off wait (review m8). The forward wait is
# dispatch.rpc's off-CPU self time (call_func waits for the reply inline).
ENGINE_CORE: tuple[tuple[str, str, str, str], ...] = (
    (_EC, "EngineCore._process_engine_step_inner", "ec.step", ""),
    (_EC, "DecodeEngineCore._process_engine_step_inner", "ec.step", ""),
    (_SCH, "Scheduler.schedule", "schedule", "cpu"),
    (_SCH, "Scheduler._prioritize_ready_remote_kv_requests", "schedule.ready_loads", ""),
    (_SCH, "Scheduler.compute_detailed_aggregates", "ec.aggregates", ""),
    (_MULTI, "MultiConnectorScheduler.build_connector_meta", "batch.connector_meta", ""),
    (_AP, "AsyncIOProcManager.call_func", "dispatch.rpc", "cpu,arg:wait=int(wait_out)"),
    (_BTC, "BlockTableDeltaEncoder.encode_rpc", "dispatch.rpc_encode", ""),
    (_MQ, "MessageQueue.enqueue", "dispatch.rpc_enqueue", ""),
    (_MQ, "MessageQueue.acquire_write", "dispatch.rpc_enqueue.wait", "gen"),  # to its yield: a free ring slot
    (_EC, "EngineCore._poll_kv_transfer_progress", "poll", ""),
    (_AP, "AsyncIOProcManager.call_func_with_aggregation", "poll.workers", ""),
    (_SCH, "Scheduler._update_from_kv_xfer_finished", "poll.apply", ""),
    (_EC, "EngineCore._advance_idle_kv_transfer", "poll.idle", ""),
    (_EC, "EngineCore._postprocess", "collect", ""),
    (_SCH, "Scheduler.postprocess", "collect.postprocess", "cpu"),
    (_BM, "BlockManager.deallocate", "poll.free", "arg:seq=seq.id,arg:blocks=len(seq.block_table)"),
    (_SCH, "Scheduler._connector_should_defer_free", "finish.defer", "arg:seq=seq.id,ret:defer=int(_rv)"),
    (_EC, "EngineCore._release_request_resources", "ec.release", ""),
    (_EU, "EngineUtilityHandler.push_metrics", "loop.metrics", ""),
    (_EU, "EngineUtilityHandler.process_queue", "loop.utility", ""),
    (_EC, "EngineCore.pull_and_process_input_queue", "loop.input", ""),
    (_EC, "DecodeEngineCore.pull_and_process_input_queue", "loop.input", ""),
    (_EC, "EngineCore._wait_for_input", "loop.idle_wait", ""),
    (_EC, "EngineCore._wait_for_kv_progress", "loop.kv_wait", ""),
    (_EC, "yield_gil", "gil.yield", ""),
)

# role -> its row, in title-match order (the PP head's title before a PP stage's; a worker's span
# prefix before a sender's, whose pd.* spans a worker records too):
#   triggers  the first one a process runs arms the role; () = unhooked
#   spans     the catalog above; records: ring records (a power of two; the drainer empties the ring
#             once a second)
#   titles    (pattern on the process title or command line, the field its group is): the collector
#             and the exporter name a process by the first row whose pattern matches
#   stage     the stage a process of the role has by definition (the PP head's 0)
#   prefix    the span-name prefix only this role records: names a process without a role record
#   rate      the collector's austin rate, Hz (0 = none)
#   label     display formats, the first whose fields are all known ({stage} {rank} {port} {pid})
#   order     sibling order inside a node (+ stage, + 10 x stage + rank for a ranked process)
_TITLE_TP = r"(?:^|::)(?:DP\d+)?TP(\d+)(?!\d)"
ROLES: dict[str, dict] = {
    "pp_head_engine": {"triggers": ((_PPE, "PPEngineCoreProc._head_busy_loop"),), "spans": PP_HEAD,
                       "records": 1 << 22, "titles": ((r"EngineCore_PP(0)(?!\d)", "stage"),), "stage": 0,
                       "prefix": "head.", "rate": 100, "label": ("EngineCore_PP{stage} (head)",), "order": 10},
    "pp_stage_engine": {"triggers": ((_PPE, "PPEngineCoreProc._downstream_busy_loop"),), "spans": PP_STAGE,
                        "records": 1 << 18, "titles": ((r"EngineCore_PP(\d+)", "stage"),), "prefix": "stage.",
                        "rate": 20, "label": ("EngineCore_PP{stage}", "EngineCore_PP?"), "order": 10},
    "model_worker": {"triggers": ((_AP, "AsyncIOProc.busy_loop"),), "spans": RUNNER, "records": 1 << 20,
                     "titles": ((_TITLE_TP, "rank"),), "prefix": "runner.", "rate": 20,
                     "label": ("TP{rank} (stage {stage})", "TP{rank}", "TP?"), "order": 40},
    "kv_sender": {"triggers": ((_SP, "child_main"),), "spans": PD_SEND, "records": 1 << 21,
                  "titles": ((r"pd-send-pp(\d+)", "stage"),), "prefix": "pd.", "rate": 5,
                  "label": ("pd-send pp{stage}", "pd-send"), "order": 140},
    "engine": {"triggers": ((_EC, "EngineCore.busy_loop"), (_EC, "DPEngineCoreProc.busy_loop")),
               "spans": ENGINE_CORE, "records": 1 << 20, "titles": ((r"(?:^|::)EngineCore(?:_DP\d+)?(?!\w)", None),),
               "prefix": "ec.", "rate": 50, "label": ("EngineCore",), "order": 10},
    "api": {"triggers": (), "spans": (), "titles": ((r"openai_server", None),), "label": ("API server",), "order": 5},
    "router": {"triggers": (), "spans": (), "titles": ((r"(?:^|/)atomesh(?:\s|$)", None),),
               "label": ("router (atomesh)",), "order": 150},
    "store_master": {"triggers": (), "spans": (), "titles": ((r"(?:^|/)mooncake_master(?:\s.*?--rpc_port=(\d+)|\s|$)", "port"),),
                     "label": ("Store master :{port}", "Store master :{pid}"), "order": 160},
    "store_client": {"triggers": (), "spans": (), "titles": ((r"(?:^|/)mooncake_client(?:\s.*?--port=(\d+)|\s|$)", "port"),),
                     "label": ("Store client :{port}", "Store client :{pid}"), "order": 170},
}


def match_title(title: str) -> dict:
    """The first row whose title pattern matches ``title``: {"role": ..., and its group's field as an int}; {}."""
    for role, r in ROLES.items():
        for pat, what in r.get("titles", ()):
            m = re.search(pat, title or "")
            if m:
                out: dict = {"role": role}
                if what and m.group(1) is not None:
                    out[what] = int(m.group(1))
                return out
    return {}


def default_rates() -> str:
    """The hooked roles' collector rates, ``role=hz,...`` (the collector's and the spec's default)."""
    return ",".join(f"{role}={r['rate']}" for role, r in ROLES.items() if r["triggers"])


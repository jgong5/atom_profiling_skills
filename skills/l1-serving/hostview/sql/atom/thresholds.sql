-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.thresholds: every cut-off the card's findings and the verdict judge against, one row per measure. A
-- verdict criterion's rows are named by its target name in criteria.py (CRITERIA), its other parts
-- '<target>.<part>'; the verdict's role rules and the card's own rules have names of their own. The card reads a
-- row through atom_th(name); verdict.py and decode_index.py load the table once (query.thresholds: the SELECT
-- below, run by sqlite3, so it stays plain SQLite).

CREATE PERFETTO TABLE atom_threshold(name STRING, value DOUBLE, unit STRING, rule STRING) AS
SELECT column1 AS name, column2 AS value, column3 AS unit, column4 AS rule FROM (VALUES
  -- validity
  ('kfd_evicted_share', 0.01, 'share of the window', 'a GPU process''s queues evicted by the KFD above it: the point is invalid'),
  ('kfd_evicted_share.sampled', 0.9, 'share of the window', 'a node''s kfd sampler read its GPU processes at least this long: the node counts as recorded'),
  ('busy_vs_device_compute', 0.9, 'x the device compute share', 'GPU active below it: the GPU idles inside the forward, its device time is not compute'),
  ('store_usable_share', 0.95, 'x planned', 'usable Store (planned x the smallest pool''s fill ratio) at least this'),
  ('store_stranded_objects', 0.25, 'x the objects the Store writes a minute', 'stranded objects in the peak minute at most this'),
  -- producer
  ('stage_f', 0.95, 'share of wall', 'the binding stage''s device compute at least this'),
  ('stage_imbalance', 0.03, 'share of wall', 'the binding stage''s F above the stages'' mean by at most this'),
  ('partial_step_fixed', 0.01, 'share of wall', 'the passes beyond full steps x their fixed cost at most this'),
  ('step_floor', 0.02, 'share of wall', 'the per-step floor on the fed time (without full-feed intervals: the named losses together) at most this'),
  ('step_floor.each', 0.01, 'share of wall', 'without full-feed intervals: each named loss at most this'),
  ('host_paced_own', 0.8, 'share of the window', 'a stage''s own host work at least this and at least its device compute: its host paces the pipeline'),
  ('host_paced_own.launch_gaps', 0.01, 'share of the forward', 'in-forward launch gaps at most this'),
  ('device_paced', 0.8, 'share of the window', 'a stage''s device compute at least this: its device paces the pipeline'),
  ('side_work', 0.02, 'share of wall', 'busy - F - R of each stage at most this'),
  ('per_token_vs_reference', 1.03, 'x the reference fit', 'the binding stages'' per-token time at most this'),
  ('per_token_vs_reference.sclk', 0.95, 'x the median stage''s', 'a stage''s running sclk at least this'),
  ('per_token_vs_reference.cap_share', 0.2, 'share of the window', 'a stage at its power cap at most this'),
  ('avoidable_compute', 0.02, 'share of computed tokens', 'draft window rebuild + big prefix losses at most this'),
  ('gc_share', 0.005, 'share of a process''s wall', 'GC of each producer process at most this'),
  ('head_share', 1.5, 'points of the stage-0 GPU''s wall', 'the PP head holding the stage-0 GPU idle below this'),
  ('head_gil_off_cpu', 0.10, 'share of the head main thread''s samples', 'the head main thread busy but off CPU below this ...'),
  ('head_gil_off_cpu.excess', 0.3, 'share above the base rate', '... or another head thread on CPU less than this above the base rate'),
  ('head_blocks', 0.25, 'share of the head main thread''s wall', 'block accounting (allocate, publish, free) below this'),
  -- decode
  ('decode_gpu_active', 99.5, '%', 'each decode GPU active at least this'),
  ('collective_waits', 0.02, 'share of the forward', 'waits inside collectives at most this (kernel level, never judged)'),
  ('padding_share', 0.01, 'share of wall', 'CUDA-graph padding at most this'),
  ('decode_host_gap', 0.005, 'share of wall', 'the host part of the gap between forwards at most this'),
  ('decode_host_gap.spans', 0.01, 'share of the step', 'with decode spans: the TP workers'' wait for the next step at most this'),
  ('parked_share', 0.02, 'share of resident seats', 'parked P->D loads at most this'),
  ('decode_slow_index', 1.03, 'x the peers'' or the reference''s step time', 'a decode''s step time at matched N at most this'),
  ('held_ok', 0.73, 'share of the prompt', 'the decode''s prefix held at least this (calibrated on one workload, not derived)'),
  ('held_ok.n_full', 0.9, 'x seats', 'a full decode''s batch N'),
  -- system
  ('account_unexplained', 0.01, 'share of the limiting GPU''s wall', 'unexplained, and E-only / n.a. buckets, each at most this'),
  ('degraded_minutes', 0.10, 'share of the window', 'degraded hand-off minutes at most this'),
  ('degraded_minutes.hit', 0.5, 'share of the prefix', 'a degraded minute: the decode holds under this ...'),
  ('degraded_minutes.queue_x', 3.0, 'x the stage-0 write', '... while the worst pd-send queue exceeds this'),
  ('pd_send', 0.7, 'share of the pool', 'pd-send pool utilization at most this'),
  ('pd_send.queue_over_write', 1, 'x the write', 'a P->D send''s queue at most this, each over the statistic it reads (engine means, listener-span means, tracepoint p50s)'),
  ('pd_send.transfer_p99_s', 1.0, 's', 'the P->D transfer p99 at most this'),
  ('pd_send.paired', 20, 'sends', 'paired sends a stage needs in the tracepoints before its queue and write are read'),
  ('gate_loss', 0.01, 'share of wall', 'the gates'' loss below the full-feed F at most this'),
  ('store_load_seat_loss', 0.01, 'share of wall', 'the Store-load seats'' loss below the full-feed F at most this'),
  ('handoff_kv_loss', 0.01, 'share of wall', 'the hand-off''s part of the kv gate at most this'),
  ('ttft_closure', 0.05, 'share of the client mean', 'the TTFT segments close to the client mean within this'),
  ('errors_per_request', 1e-4, 'per request', 'failed requests at most this'),
  ('spare_share', 0.15, 'share of the full rate or the seats', 'the side that does not limit spares at most this'),
  -- the limiting role and the ceiling
  ('seats_full', 0.6, 'share of seats', 'a decode tier below this (no D6 failure against its peers) cannot bind'),
  ('producer_spare_full', 0.10, 'share of the full rate', 'the producer is full within this ...'),
  ('producer_queue_full', 0.5, 'x the client TTFT', '... or when its queue is over this ...'),
  ('producer_backlog', 0.5, 'share of the window', '... or when at least 50 requests wait more than this'),
  ('loop_queue_share', 0.10, 'share of R + Z', 'the closed loop reads demand / latency bound (not admission) only with the producer queue at most this'),
  ('handoff_held', 0.25, 'share of the KV pool', 'the hand-off limits: finished requests hold over this while the kv gate is closed ...'),
  ('handoff_gate_time', 0.25, 'share of the window', '... with kv_blocks the dominant gate at least this long'),
  ('decode_parked', 0.05, 'share of resident seats', 'or the hand-off limits: parked P->D loads over this'),
  ('ceiling_full_feed_s', 60.0, 's', 'full-feed seconds the run''s own ceiling needs'),
  ('fit_r2', 0.8, 'R2', 'the pass-time fit predicts a stage''s time from this R2'),
  -- the card's own rules
  ('stage_send_outlier', 3, 'x the next highest stage', 'a stage''s host send share above this'),
  ('head_saturated', 0.2, 'share of the window', 'the head loop at >= 0.95 core longer than this'),
  ('pdsend_runq_ms', 100, 'ms/s', 'pd-send processes'' run-queue wait above this'),
  ('gate_closed_share', 0.2, 'share of the window', 'an admission gate closed longer than this'),
  ('router_failed_attempts', 10, 'attempts a second', 'failed upstream attempts in a second at least this'),
  ('client_send_delay_ms', 1000, 'ms', 'a request sent at least this after its credit'),
  ('head_main_gc', 0.005, 'share of sampled time', 'the head main thread in GC above this'),
  ('stage_host_bound', 0.8, 'share of the window', 'a runner''s host work at least this ...'),
  ('stage_host_bound.waits', 0.1, 'share of the window', '... and its waits below this'),
  ('head_dispatch', 0.15, 'share of the window', 'depth-1 dispatch* spans, without the reply wait, above this'),
  ('relay_host', 0.3, 'share of the window', 'a downstream EngineCore''s host work above this'),
  ('loop_gc_share', 0.03, 'share of a loop thread''s window', 'a loop thread in GC above this'),
  ('loop_outside_spans', 0.2, 'share of the window', 'a loop outside top-level spans above this'),
  ('stage_busy_vs_median', 0.9, 'x the median stage''s', 'a stage GPU busy below this lowers its sampled clock too'),
  ('pdsend_step_share', 0.4, 'share of the send', 'one sub-step''s self time above this'),
  ('pdsend_untimed', 0.1, 'share of the send', 'send time outside every sub-step above this'),
  ('pdsend_stall_queued', 10, 'sends', 'a stall event that left at least this many sends queued >= 100 ms'),
  ('pd_build_cpu', 0.6, 'share of pd.build', 'pd.build''s on-CPU share bound below this'),
  ('pdsend_runq_share', 0.1, 'share of the send wall', 'the senders'' thread run-queue wait above this'),
  ('landing_stall_events', 3, 'events', 'stall events with cause landing at least this'),
  ('ttft_segment_share', 0.5, 'share of the mean e2e', 'one TTFT segment''s mean at least this ...'),
  ('ttft_segment_share.chains', 20, 'chains', '... over at least this many complete chains'),
  ('route_miss_share', 0.2, 'share of landed requests', 'a decode missing warm prefixes above this ...'),
  ('route_miss_share.requests', 20, 'requests', '... over at least this many landed requests'),
  ('storeload_stream_wait', 0.5, 'share of busy', 'Store load threads'' fence + slot wait above this ...'),
  ('storeload_stream_wait.busy', 0.7, 'x the threads', '... with more of them busy than this'),
  ('hold_gauge_phase', 3, 'x random instants', 'metrics pushes near a collect above this ...'),
  ('hold_gauge_phase.pushes', 20, 'pushes', '... over at least this many pushes')
);

-- A row's value; NULL for a name without one.
CREATE PERFETTO FUNCTION atom_th(name STRING) RETURNS DOUBLE AS
SELECT value FROM atom_threshold WHERE name = $name;

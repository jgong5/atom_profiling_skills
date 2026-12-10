-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.classes: the class rules of span self time (atom.stages' loop split over the
-- detail window, atom.ledger's over the full window). No other module: it reads no slices.

-- Span name (and parent name) -> class, first match by prio. Names are the
-- attach catalogs' labels (runtime/atom_sysprof_catalog.py). A rule with
-- unless_span applies only to traces without a span of that name (an older
-- catalog that did not split the wait out). rpc.dequeue's own time (the
-- unpickle of the batch: the worker's end of dispatch) is host. ATOM main's
-- call_func waits for its reply inline: dispatch.rpc's off-CPU self time is that wait (rule 22).
CREATE PERFETTO TABLE atom_span_class(
  prio LONG, pattern STRING, parent STRING, class STRING, why STRING, unless_span STRING
) AS
SELECT column1 AS prio, column2 AS pattern, column3 AS parent, column4 AS class, column5 AS why,
  column6 AS unless_span FROM (VALUES
  (1, 'gc.*', NULL, 'gc', 'a GC collection on this thread', NULL),
  (2, '*idle*', NULL, 'idle', 'the loop waits for work', NULL),
  (3, 'rpc.recv', NULL, 'idle', 'a runner waits for its next RPC (the shm reader spins)', NULL),
  (4, 'rpc.dequeue.wait', NULL, 'idle', 'the shm ring''s read wait (acquire_read up to its yield)', NULL),
  (5, 'stage.recv', NULL, 'upstream_wait', 'a stage EngineCore waits for the head''s batch metadata', NULL),
  (6, 'runner.recv', NULL, 'host', 'IPC event open and copy launches; the wait is its pp.gloo_recv (rule 7)', NULL),
  (7, 'pp.gloo_recv', 'runner.recv*', 'upstream_wait', 'the upstream stage''s ring slot', NULL),
  (8, 'pp.gloo_recv', 'runner.send*', 'downstream_wait', 'the next stage''s ack of a sent slot', NULL),
  (9, 'loop.kv_wait', NULL, 'upstream_wait', 'a decode EngineCore waits for KV from prefill', NULL),
  (10, '*reply_wait*', NULL, 'compute_wait', 'the reply of the runner''s RPC (its forward)', NULL),
  (11, 'ec.forward_wait', NULL, 'compute_wait', 'a decode EngineCore waits for its forward', NULL),
  (12, 'stage.rpc', NULL, 'compute_wait', 'a stage EngineCore''s RPC; self = the wait for the runner', NULL),
  (13, 'stage.kv_status.poll', NULL, 'compute_wait', 'the runners'' KV status aggregation', NULL),
  (14, 'poll.workers', NULL, 'compute_wait', 'the runners'' KV status aggregation', NULL),
  (15, 'cuda.*_sync', NULL, 'compute_wait', 'the host waits for the device (event / stream sync)', NULL),
  (16, 'runner.prev_tokens_wait', NULL, 'compute_wait', 'the previous step''s sampled ids', NULL),
  (17, 'runner.report_queue', NULL, 'compute_wait', 'the reporter''s queue is full: it waits for the device', NULL),
  (18, 'lease.renew_sync', NULL, 'other_wait', 'a synchronous Store lease renewal', NULL),
  (19, 'runner.kv_lock', NULL, 'other_wait', 'the load fan-out lock (self = the lock wait)', NULL),
  (20, 'rpc.dequeue', NULL, 'idle', 'older catalog: the read wait and the unpickle are one span', 'rpc.dequeue.wait'),
  (21, 'runner.staging_gate', NULL, 'compute_wait', 'the stage waits for its own GPU (forward S-2) before reusing a staging slot', NULL),
  (22, 'dispatch.rpc', NULL, 'compute_wait', 'the runner''s reply, waited inside call_func (off-CPU self time; on-CPU is host)', 'dispatch.reply_wait'),
  (30, 'head.step', NULL, 'step', 'the head''s pass', NULL),
  (31, 'ec.step', NULL, 'step', 'a decode EngineCore''s step', NULL),
  (32, 'runner.forward', NULL, 'step', 'a runner''s forward RPC', NULL),
  (33, '*.step', NULL, 'step', 'a loop iteration', NULL),
  (99, '*', NULL, 'host', 'host work (CPU, or a wait no span separates)', NULL)
);

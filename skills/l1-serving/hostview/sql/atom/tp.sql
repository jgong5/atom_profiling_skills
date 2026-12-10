-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.tp: the engine's tracepoint notes (atom.utils.tracepoints, ROCm/ATOM#4348 (open), or an older tree's
-- atom.sysprof.tp patch; export/tpnotes.py writes them as instants of category 'tp' on the thread that noted
-- them, args a, b, tp (the kind), instance (the noting process life), seq_key). a / b by kind:
-- req.arrive (seq.id, key(request id)), req.admit (seq.id, tokens to compute on P; on D the tokens it must
-- receive), pp.batch (batch seq, rows), pp.stage_recv (batch seq, stage), pp.stage_done (batch seq),
-- rpc.enq / rpc.deq (forward seq, key(method)), pd.submit / pd.exec (xfer key, ctp << 32 | dst blocks),
-- pd.done (xfer key, ctp << 32 | ok), d.landed (seq.id, hit_tokens << 32 | prompt_tokens), d.first (seq.id;
-- on the P head the prefill's token), pd.handoff (seq.id, xfer key), d.recv (xfer key, seq.id: only for a
-- request with a transfer id, again on a re-admission after preemption), pd.notify (sends still queued).
-- ctp is the consumer TP rank whose write request the send serves: each of D's TP ranks sends its own; an
-- older note (b < 2^32) reads ctp 0. seq_key qualifies a seq.id by the process life that noted it (seq.id
-- restarts at every launch); the xfer key is key(producer IP, producer base handshake port, transfer_id) on
-- #4348 (an older patch: key(producer IP, transfer_id)), transfer_id being P's seq.id: it repeats when P
-- relaunches inside one trace, so matches across processes take the nearest note in time. Times on different
-- nodes carry their clocks' error. Tables: atom_tp_note, atom_pd_send_exact, atom_req_chain, atom_pp_pass,
-- atom_route_miss. Empty on a trace without notes.

INCLUDE PERFETTO MODULE atom.procs;

-- Every note, with the process, node, role, PP stage and thread that noted it.
-- instance tells apart two lives of one reused pid (one trace process).
CREATE PERFETTO TABLE atom_tp_note(
  id LONG, ts LONG, upid LONG, instance LONG, process STRING, node STRING, role STRING, stage LONG,
  utid LONG, thread STRING, kind STRING, tp LONG, a LONG, b LONG, seq_key LONG
) AS
SELECT s.id, s.ts, t.upid, coalesce(EXTRACT_ARG(s.arg_set_id, 'debug.instance'), t.upid) AS instance,
  p.process, p.node, coalesce(p.role, '') AS role, p.stage,
  tt.utid, t.name AS thread, s.name AS kind,
  EXTRACT_ARG(s.arg_set_id, 'debug.tp') AS tp,
  EXTRACT_ARG(s.arg_set_id, 'debug.a') AS a,
  EXTRACT_ARG(s.arg_set_id, 'debug.b') AS b,
  EXTRACT_ARG(s.arg_set_id, 'debug.seq_key') AS seq_key
FROM slice s
JOIN thread_track tt ON s.track_id = tt.id
JOIN thread t USING (utid)
LEFT JOIN atom_process p ON p.upid = t.upid
WHERE s.category = 'tp' AND s.dur = 0;

-- One row per P->D send (a pd.exec; id = its note): its transfer key, the consumer TP rank it serves (ctp), the
-- stage process life that sent it, its submit (the k-th of (key, ctp) in that life pairs with the k-th exec: one
-- FIFO executor) and done (the next done of (key, ctp) on the exec's thread). A pairing whose counts differ is
-- not made (NULL): a lost note would shift every later pair. exec_to_done = ready_wait (the pd.ready_wait spans
-- on the exec's thread inside it: the pd-send child waiting for its stage's READY; in-process sends wait for the
-- KV on a CUDA event inside the write, so ~0 there) + write (build, staging, RDMA, completion).
CREATE PERFETTO TABLE atom_pd_send_exact(
  id LONG, xfer_key LONG, ctp LONG, upid LONG, instance LONG, process STRING, node STRING, stage LONG,
  send_idx LONG, sends LONG, utid LONG, thread STRING, submit_ts LONG, exec_ts LONG, done_ts LONG,
  queue_ms DOUBLE, exec_to_done_ms DOUBLE, ready_wait_ms DOUBLE, write_ms DOUBLE, blocks LONG, ok LONG
) AS
WITH sn AS (
  SELECT id, ts, upid, instance, process, node, stage, utid, thread, kind, a AS xfer_key, b >> 32 AS ctp,
    b & 4294967295 AS v
  FROM atom_tp_note WHERE kind IN ('pd.submit', 'pd.exec', 'pd.done')
),
sub AS (
  SELECT instance, xfer_key, ctp, ts,
    row_number() OVER (PARTITION BY instance, xfer_key, ctp ORDER BY ts, id) AS k,
    count() OVER (PARTITION BY instance, xfer_key, ctp) AS cnt
  FROM sn WHERE kind = 'pd.submit'
),
ex AS (
  SELECT id, upid, instance, process, node, stage, utid, thread, xfer_key, ctp, ts, v AS blocks,
    row_number() OVER (PARTITION BY instance, xfer_key, ctp ORDER BY ts, id) AS k,
    count() OVER (PARTITION BY instance, xfer_key, ctp) AS cnt,
    row_number() OVER (PARTITION BY utid, instance, xfer_key, ctp ORDER BY ts, id) AS kt,
    count() OVER (PARTITION BY utid, instance, xfer_key, ctp) AS cnt_t
  FROM sn WHERE kind = 'pd.exec'
),
dn AS (
  SELECT utid, instance, xfer_key, ctp, ts, v AS ok,
    row_number() OVER (PARTITION BY utid, instance, xfer_key, ctp ORDER BY ts, id) AS kt,
    count() OVER (PARTITION BY utid, instance, xfer_key, ctp) AS cnt_t
  FROM sn WHERE kind = 'pd.done'
),
x AS (
  SELECT ex.id, ex.xfer_key, ex.ctp, ex.upid, ex.instance, ex.process, ex.node, ex.stage, ex.k AS send_idx,
    ex.cnt AS sends, ex.utid, ex.thread, sub.ts AS submit_ts, ex.ts AS exec_ts, dn.ts AS done_ts,
    ex.blocks, dn.ok
  FROM ex
  LEFT JOIN sub ON sub.instance = ex.instance AND sub.xfer_key = ex.xfer_key AND sub.ctp = ex.ctp AND sub.k = ex.k
    AND sub.cnt = ex.cnt
  LEFT JOIN dn ON dn.utid = ex.utid AND dn.instance = ex.instance AND dn.xfer_key = ex.xfer_key AND dn.ctp = ex.ctp
    AND dn.kt = ex.kt AND dn.cnt_t = ex.cnt_t
),
rw AS (
  SELECT x.id, sum(min(s.ts + s.dur, x.done_ts) - max(s.ts, x.exec_ts)) AS ready_wait
  FROM x
  JOIN thread_track tt ON tt.utid = x.utid
  JOIN slice s ON s.track_id = tt.id AND s.name = 'pd.ready_wait' AND s.dur > 0
    AND s.ts < x.done_ts AND s.ts + s.dur > x.exec_ts
  GROUP BY x.id
)
SELECT x.id, x.xfer_key, x.ctp, x.upid, x.instance, x.process, x.node, x.stage, x.send_idx, x.sends, x.utid, x.thread,
  x.submit_ts, x.exec_ts, x.done_ts,
  (x.exec_ts - x.submit_ts) / 1e6 AS queue_ms,
  (x.done_ts - x.exec_ts) / 1e6 AS exec_to_done_ms,
  iif(x.done_ts IS NULL, NULL, coalesce(rw.ready_wait, 0) / 1e6) AS ready_wait_ms,
  (x.done_ts - x.exec_ts - coalesce(rw.ready_wait, 0)) / 1e6 AS write_ms,
  x.blocks, x.ok
FROM x LEFT JOIN rw USING (id)
ORDER BY x.exec_ts;

-- One row per P/D request that reached a decode (the late-KV flow: a chunked or early
-- handoff notes no pd.handoff). Aggregate complete = 1 rows; missing names what a row lacks.
--   d_recv: the D request's first d.recv (rows without its handoff or a send are dropped);
--     d_readmits: later ones (preemption: first_decode_ms then holds the re-admission and
--     any local recompute).
--   P side: the P head's pd.handoff of the key nearest the recv (<= recv + 1 s, clock
--     error); its arrive, admit (the last before its first token) and first token.
--   sends: each send of the key goes to the latest recv of the key <= its exec + 1 s (a
--     relaunched P repeats keys); the critical send is the successful one done last.
--     send_procs = sending processes (stages, x P TP ranks without pd-send); blocks_sent
--     = dst blocks over every send (stages x D ranks); complete needs every send paired.
--   segments telescope to e2e_ms (P's Scheduler.extend -> D's first token, not the
--     client TTFT: API ingress, router hops and D's response path are outside):
--     producer_queue, prefill, pd_wait (P's clock: handoff, router, D admission
--     (d_queue_ms, D's clock), the ask reaching the critical stage), send_queue,
--     send_ready_wait (waiting for the stage's READY), send_write, notify_landing (last
--     done -> D's EngineCore takes the KV: notifier queue, network, D worker, one D poll,
--     D's seat / budget wait; no note splits it; it alone carries the P-D clock error),
--     first_decode.
--   hit_share: the decode's own prefix hit at landing (the trailing block never counts);
--     p_hit_share: P's (prompt - the tokens P computed; a lower bound under offload).
CREATE PERFETTO TABLE atom_req_chain(
  xfer_key LONG, p_seq_key LONG, d_seq_key LONG, p_node STRING, d_node STRING, d_process STRING,
  p_arrive LONG, p_admit LONG, p_first LONG, handoff LONG, d_arrive LONG, d_recv LONG,
  first_submit LONG, crit_submit LONG, crit_exec LONG, last_done LONG, crit_stage LONG,
  d_landed LONG, d_first LONG, send_procs LONG, sends LONG, sends_paired LONG, blocks_sent LONG,
  d_readmits LONG, p_computed_tokens LONG, p_hit_tokens LONG, p_hit_share DOUBLE,
  hit_tokens LONG, prompt_tokens LONG, hit_share DOUBLE,
  producer_queue_ms DOUBLE, prefill_ms DOUBLE, pd_wait_ms DOUBLE, send_queue_ms DOUBLE,
  send_ready_wait_ms DOUBLE, send_write_ms DOUBLE, notify_landing_ms DOUBLE, first_decode_ms DOUBLE,
  e2e_ms DOUBLE, d_queue_ms DOUBLE, complete LONG, missing STRING
) AS
WITH rc0 AS (
  SELECT id, ts, a, seq_key, node, process,
    row_number() OVER (PARTITION BY seq_key ORDER BY ts, id) AS rn, count() OVER (PARTITION BY seq_key) AS cnt
  FROM atom_tp_note WHERE kind = 'd.recv'
),
rc AS (
  SELECT id, ts AS d_recv, a AS xfer_key, seq_key AS d_seq_key, node AS d_node, process AS d_process,
    cnt - 1 AS d_readmits
  FROM rc0 WHERE rn = 1
),
ho AS (
  SELECT rc.id, h.ts AS handoff, h.seq_key AS p_seq_key, h.node AS p_node,
    row_number() OVER (PARTITION BY rc.id ORDER BY abs(h.ts - rc.d_recv), h.ts) AS rn
  FROM rc JOIN atom_tp_note h ON h.kind = 'pd.handoff' AND h.b = rc.xfer_key AND h.ts <= rc.d_recv + 1000000000
),
ho1 AS (SELECT * FROM ho WHERE rn = 1),
ps AS (
  SELECT n.seq_key, min(iif(n.kind = 'req.arrive', n.ts, NULL)) AS p_arrive,
    min(iif(n.kind = 'd.first', n.ts, NULL)) AS p_first
  FROM atom_tp_note n WHERE n.seq_key IN (SELECT p_seq_key FROM ho1) GROUP BY n.seq_key
),
pa AS (
  SELECT seq_key, p_admit, p_computed_tokens FROM (
    SELECT ps.seq_key, n.ts AS p_admit, n.b AS p_computed_tokens,
      row_number() OVER (PARTITION BY ps.seq_key ORDER BY n.ts DESC, n.id DESC) AS rn
    FROM ps JOIN atom_tp_note n ON n.seq_key = ps.seq_key AND n.kind = 'req.admit'
    WHERE ps.p_first IS NULL OR n.ts <= ps.p_first
  ) WHERE rn = 1
),
ds AS (
  SELECT n.seq_key, min(iif(n.kind = 'req.arrive', n.ts, NULL)) AS d_arrive,
    min(iif(n.kind = 'd.landed', n.ts, NULL)) AS d_landed, min(iif(n.kind = 'd.first', n.ts, NULL)) AS d_first
  FROM atom_tp_note n WHERE n.seq_key IN (SELECT d_seq_key FROM rc) GROUP BY n.seq_key
),
dl AS (
  SELECT seq_key, b FROM (
    SELECT seq_key, b, row_number() OVER (PARTITION BY seq_key ORDER BY ts, id) AS rn
    FROM atom_tp_note WHERE kind = 'd.landed' AND seq_key IN (SELECT d_seq_key FROM rc)
  ) WHERE rn = 1
),
sm AS (
  SELECT x.*, rc.id AS rid, row_number() OVER (PARTITION BY x.id ORDER BY rc.d_recv DESC, rc.id DESC) AS rn
  FROM atom_pd_send_exact x JOIN rc ON rc.xfer_key = x.xfer_key AND rc.d_recv <= x.exec_ts + 1000000000
),
sd AS (SELECT * FROM sm WHERE rn = 1),
sk AS (
  SELECT rid AS id, count(*) AS sends, count(DISTINCT instance) AS send_procs, sum(blocks) AS blocks_sent,
    iif(count(submit_ts) = count(*) AND count(done_ts) = count(*), 1, 0) AS sends_paired
  FROM sd GROUP BY rid
),
cr AS (
  SELECT rid AS id, submit_ts AS crit_submit, exec_ts AS crit_exec, done_ts AS last_done, stage AS crit_stage,
    ready_wait_ms AS crit_ready_wait_ms,
    row_number() OVER (PARTITION BY rid ORDER BY iif(ok = 1, 1, 0) DESC, done_ts DESC, id) AS rn
  FROM sd WHERE done_ts IS NOT NULL
),
fm AS (
  SELECT n.ts, rc.id AS rid, row_number() OVER (PARTITION BY n.id ORDER BY rc.d_recv DESC, rc.id DESC) AS rn
  FROM atom_tp_note n JOIN rc ON n.kind = 'pd.submit' AND n.a = rc.xfer_key AND rc.d_recv <= n.ts + 1000000000
),
fs AS (SELECT rid AS id, min(ts) AS first_submit FROM fm WHERE rn = 1 GROUP BY rid),
j AS (
  SELECT rc.xfer_key, ho1.p_seq_key, rc.d_seq_key, ho1.p_node, rc.d_node, rc.d_process,
    ps.p_arrive, pa.p_admit, ps.p_first, ho1.handoff, ds.d_arrive, rc.d_recv,
    fs.first_submit, cr.crit_submit, cr.crit_exec, cr.last_done, cr.crit_stage,
    ds.d_landed, ds.d_first, sk.send_procs, sk.sends, sk.sends_paired, sk.blocks_sent,
    rc.d_readmits, pa.p_computed_tokens, cr.crit_ready_wait_ms,
    dl.b >> 32 AS hit_tokens, dl.b & 4294967295 AS prompt_tokens
  FROM rc
  LEFT JOIN ho1 ON ho1.id = rc.id
  LEFT JOIN ps ON ps.seq_key = ho1.p_seq_key
  LEFT JOIN pa ON pa.seq_key = ho1.p_seq_key
  LEFT JOIN ds ON ds.seq_key = rc.d_seq_key
  LEFT JOIN dl ON dl.seq_key = rc.d_seq_key
  LEFT JOIN sk ON sk.id = rc.id
  LEFT JOIN cr ON cr.id = rc.id AND cr.rn = 1
  LEFT JOIN fs ON fs.id = rc.id
  WHERE ho1.id IS NOT NULL OR sk.id IS NOT NULL
),
k AS (
  SELECT j.*,
    (p_arrive IS NOT NULL AND p_admit IS NOT NULL AND p_first IS NOT NULL AND crit_submit IS NOT NULL
      AND crit_exec IS NOT NULL AND last_done IS NOT NULL AND d_landed IS NOT NULL AND d_first IS NOT NULL
      AND coalesce(sends_paired, 0) = 1) AS ok_all
  FROM j
)
SELECT xfer_key, p_seq_key, d_seq_key, p_node, d_node, d_process,
  p_arrive, p_admit, p_first, handoff, d_arrive, d_recv,
  first_submit, crit_submit, crit_exec, last_done, crit_stage,
  d_landed, d_first, send_procs, sends, sends_paired, blocks_sent,
  d_readmits, p_computed_tokens,
  prompt_tokens - p_computed_tokens AS p_hit_tokens,
  iif(prompt_tokens > 0, 1.0 * (prompt_tokens - p_computed_tokens) / prompt_tokens, NULL) AS p_hit_share,
  hit_tokens, prompt_tokens,
  iif(prompt_tokens > 0, 1.0 * hit_tokens / prompt_tokens, NULL) AS hit_share,
  (p_admit - p_arrive) / 1e6 AS producer_queue_ms,
  (p_first - p_admit) / 1e6 AS prefill_ms,
  (crit_submit - p_first) / 1e6 AS pd_wait_ms,
  (crit_exec - crit_submit) / 1e6 AS send_queue_ms,
  crit_ready_wait_ms AS send_ready_wait_ms,
  (last_done - crit_exec) / 1e6 - crit_ready_wait_ms AS send_write_ms,
  (d_landed - last_done) / 1e6 AS notify_landing_ms,
  (d_first - d_landed) / 1e6 AS first_decode_ms,
  (d_first - p_arrive) / 1e6 AS e2e_ms,
  (d_recv - d_arrive) / 1e6 AS d_queue_ms,
  ok_all AS complete,
  iif(ok_all, NULL, trim(
    iif(handoff IS NULL, 'handoff ',
      iif(p_arrive IS NULL, 'p_arrive ', '') || iif(p_admit IS NULL, 'p_admit ', '')
      || iif(p_first IS NULL, 'p_first ', ''))
    || iif(sends IS NULL, 'sends ', iif(crit_exec IS NULL, 'last_done ', iif(sends_paired = 0, 'unpaired_sends ', '')))
    || iif(d_landed IS NULL, 'd_landed ', '') || iif(d_first IS NULL, 'd_first', ''))) AS missing
FROM k
ORDER BY d_recv;

-- One row per PP pass and downstream stage (the head, stage 0, notes no forward done).
--   head_ts: the last pp.batch of the batch seq on the stage's node <= recv + 1 ms. #4348 notes
--     it after pickling, before the first send, so no recv precedes it and transit is never
--     negative; the 1 ms covers an older patch's note after the send (harmless on #4348).
--     PP runs on one node: a stage on another node gets none.
--   The k-th recv of a batch seq in a stage life pairs with its k-th done.
--   transit = recv - head send; fwd = done - recv (the
--     forward RPC: upstream wait + compute + launch); upstream_recv = the stage's runners'
--     runner.recv inside it (the slowest runner; NULL when they record none), so fwd -
--     upstream_recv is the stage's own part; meta_wait = recv - its previous done (waiting
--     for the head's next metadata: head dispatch, not the PP bubble); pass = the batch's
--     last stage done - head send.
CREATE PERFETTO TABLE atom_pp_pass(
  node STRING, batch_seq LONG, rows LONG, head_ts LONG, stage LONG, upid LONG, instance LONG, process STRING,
  recv_ts LONG, done_ts LONG, transit_ms DOUBLE, fwd_ms DOUBLE, upstream_recv_ms DOUBLE, meta_wait_ms DOUBLE,
  pass_ms DOUBLE
) AS
WITH rc AS (
  SELECT id, node, upid, instance, process, coalesce(stage, b) AS stage, a AS batch_seq, ts AS recv_ts,
    row_number() OVER (PARTITION BY instance, a ORDER BY ts, id) AS k
  FROM atom_tp_note WHERE kind = 'pp.stage_recv' AND a > 0
),
dn AS (
  SELECT instance, a AS batch_seq, ts, row_number() OVER (PARTITION BY instance, a ORDER BY ts, id) AS k
  FROM atom_tp_note WHERE kind = 'pp.stage_done' AND a > 0
),
hb AS (
  SELECT rc.id, h.ts AS head_ts, h.b AS rows, row_number() OVER (PARTITION BY rc.id ORDER BY h.ts DESC) AS rn
  FROM rc JOIN atom_tp_note h ON h.kind = 'pp.batch' AND h.node = rc.node AND h.a = rc.batch_seq
    AND h.ts <= rc.recv_ts + 1000000
),
x AS (
  SELECT rc.id, rc.node, rc.batch_seq, hb.rows, hb.head_ts, rc.stage, rc.upid, rc.instance, rc.process, rc.recv_ts,
    dn.ts AS done_ts, lag(dn.ts) OVER (PARTITION BY rc.instance ORDER BY rc.recv_ts) AS prev_done
  FROM rc
  LEFT JOIN dn ON dn.instance = rc.instance AND dn.batch_seq = rc.batch_seq AND dn.k = rc.k
  LEFT JOIN hb ON hb.id = rc.id AND hb.rn = 1
),
rr AS (
  SELECT p.node, p.stage, t.upid, s.ts, s.dur
  FROM slice s
  JOIN thread_track tt ON s.track_id = tt.id
  JOIN thread t USING (utid)
  JOIN atom_process p ON p.upid = t.upid
  WHERE s.name = 'runner.recv' AND p.role = 'runner' AND s.dur > 0
),
rr_any AS (SELECT DISTINCT node, stage FROM rr),
uw AS (
  SELECT id, max(w) AS upstream_recv FROM (
    SELECT x.id, rr.upid, sum(min(rr.ts + rr.dur, x.done_ts) - max(rr.ts, x.recv_ts)) AS w
    FROM x JOIN rr ON rr.node = x.node AND rr.stage = x.stage AND rr.ts < x.done_ts AND rr.ts + rr.dur > x.recv_ts
    GROUP BY x.id, rr.upid
  ) GROUP BY id
)
SELECT x.node, x.batch_seq, x.rows, x.head_ts, x.stage, x.upid, x.instance, x.process, x.recv_ts, x.done_ts,
  (x.recv_ts - x.head_ts) / 1e6 AS transit_ms, (x.done_ts - x.recv_ts) / 1e6 AS fwd_ms,
  iif(ra.node IS NULL OR x.done_ts IS NULL, NULL, coalesce(uw.upstream_recv, 0) / 1e6) AS upstream_recv_ms,
  (x.recv_ts - x.prev_done) / 1e6 AS meta_wait_ms,
  (max(x.done_ts) OVER (PARTITION BY x.node, x.batch_seq, x.head_ts) - x.head_ts) / 1e6 AS pass_ms
FROM x
LEFT JOIN uw USING (id)
LEFT JOIN rr_any ra ON ra.node = x.node AND ra.stage = x.stage
ORDER BY x.node, x.recv_ts, x.stage;

-- Per decode node and minute of the profiling window (bin 0 = its first minute): the
-- requests that landed (a D request's first d.landed), their mean own prefix hit share
-- (hit / prompt tokens at landing), low_hit = those below half (cold or routed to a
-- node that missed: the hit alone cannot tell), and against P's hit of the same
-- request (atom_req_chain.p_hit_share, with_p of them): missed = P hit at least half
-- and the decode at least 0.25 less (the prefix was warm, this decode did not hold it).
CREATE PERFETTO TABLE atom_route_miss(
  node STRING, bin LONG, t_s DOUBLE, requests LONG, hit_share_mean DOUBLE, low_hit LONG, low_hit_share DOUBLE,
  with_p LONG, p_hit_share_mean DOUBLE, missed LONG, missed_share DOUBLE, prompt_ktok DOUBLE, hit_ktok DOUBLE
) AS
WITH l0 AS (
  SELECT node, seq_key, ts, b >> 32 AS hit, b & 4294967295 AS prompt,
    row_number() OVER (PARTITION BY seq_key ORDER BY ts, id) AS rn
  FROM atom_tp_note WHERE kind = 'd.landed'
),
l AS (
  SELECT l0.node, (l0.ts - w.ts) / 60000000000 AS bin, l0.hit, l0.prompt,
    iif(l0.prompt > 0, 1.0 * l0.hit / l0.prompt, NULL) AS share, c.p_hit_share
  FROM l0 JOIN atom_window w ON l0.ts >= w.ts AND l0.ts < w.ts_end
  LEFT JOIN atom_req_chain c ON c.d_seq_key = l0.seq_key
  WHERE l0.rn = 1
)
SELECT node, bin, bin * 60.0 AS t_s, count(*) AS requests,
  avg(share) AS hit_share_mean,
  sum(iif(prompt > 0 AND 2 * hit < prompt, 1, 0)) AS low_hit,
  1.0 * sum(iif(prompt > 0 AND 2 * hit < prompt, 1, 0)) / count(*) AS low_hit_share,
  count(p_hit_share) AS with_p,
  avg(p_hit_share) AS p_hit_share_mean,
  sum(iif(p_hit_share >= 0.5 AND share < p_hit_share - 0.25, 1, 0)) AS missed,
  1.0 * sum(iif(p_hit_share >= 0.5 AND share < p_hit_share - 0.25, 1, 0)) / count(*) AS missed_share,
  sum(prompt) / 1e3 AS prompt_ktok, sum(hit) / 1e3 AS hit_ktok
FROM l
GROUP BY node, bin
ORDER BY node, bin;

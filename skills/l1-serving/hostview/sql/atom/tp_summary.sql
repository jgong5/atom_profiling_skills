-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.tp_summary: atom.tp over the window for the card and the verdict (nearest-rank percentiles; a chain
-- or client request by arrival and first token, a send by its exec, a PP row by its recv). Empty without notes,
-- but for atom_ttft_split, which then takes Little's law over the queue counters.

INCLUDE PERFETTO MODULE atom.tp;
INCLUDE PERFETTO MODULE atom.requests;

-- whole = P's arrive and D's first token in the window; one lacking either (cut at the notes' edge, lost, no
-- pd.handoff) is placed by its earliest note / D's recv and only counted (whole = 0).
CREATE PERFETTO TABLE _atom_tps_chain(
  whole LONG, complete LONG, readmitted LONG, missing STRING, producer_queue_ms DOUBLE, prefill_ms DOUBLE,
  pd_wait_ms DOUBLE, send_queue_ms DOUBLE, send_ready_wait_ms DOUBLE, send_write_ms DOUBLE, notify_landing_ms DOUBLE,
  first_decode_ms DOUBLE, e2e_ms DOUBLE, d_queue_ms DOUBLE
) AS
WITH b AS (
  SELECT c.*, coalesce(c.p_arrive, min(coalesce(c.p_admit, c.d_recv), coalesce(c.p_first, c.d_recv),
      coalesce(c.handoff, c.d_recv), coalesce(c.d_arrive, c.d_recv), coalesce(c.first_submit, c.d_recv), c.d_recv)) AS lo,
    coalesce(c.d_first, c.d_recv) AS hi
  FROM atom_req_chain c
)
SELECT b.p_arrive IS NOT NULL AND b.d_first IS NOT NULL AS whole, b.complete, b.d_readmits > 0 AS readmitted, b.missing,
  b.producer_queue_ms, b.prefill_ms, b.pd_wait_ms, b.send_queue_ms, b.send_ready_wait_ms, b.send_write_ms,
  b.notify_landing_ms, b.first_decode_ms, b.e2e_ms, b.d_queue_ms
FROM b, atom_window w
WHERE b.lo >= w.ts AND b.hi < w.ts_end;

-- One value per row: what (chain / client / pd_send / pp / pp_pass), node, stage, metric.
CREATE PERFETTO TABLE _atom_tps_long(what STRING, node STRING, stage LONG, ord LONG, metric STRING, v DOUBLE) AS
WITH ok AS (SELECT * FROM _atom_tps_chain WHERE complete = 1 AND readmitted = 0),
sx AS (
  SELECT x.* FROM atom_pd_send_exact x, atom_window w WHERE x.exec_ts >= w.ts AND x.exec_ts < w.ts_end
),
px AS (
  SELECT x.* FROM atom_pp_pass x, atom_window w WHERE x.recv_ts >= w.ts AND x.recv_ts < w.ts_end
)
SELECT 'chain' AS what, '' AS node, NULL AS stage, 1 AS ord, 'producer queue' AS metric, producer_queue_ms AS v FROM ok
UNION ALL SELECT 'chain', '', NULL, 2, 'prefill', prefill_ms FROM ok
UNION ALL SELECT 'chain', '', NULL, 3, 'pd wait', pd_wait_ms FROM ok
UNION ALL SELECT 'chain', '', NULL, 4, 'send queue', send_queue_ms FROM ok
UNION ALL SELECT 'chain', '', NULL, 5, 'send ready wait', send_ready_wait_ms FROM ok
UNION ALL SELECT 'chain', '', NULL, 6, 'send write', send_write_ms FROM ok
UNION ALL SELECT 'chain', '', NULL, 7, 'notify landing', notify_landing_ms FROM ok
UNION ALL SELECT 'chain', '', NULL, 8, 'first decode', first_decode_ms FROM ok
UNION ALL SELECT 'chain', '', NULL, 9, 'e2e', e2e_ms FROM ok
UNION ALL SELECT 'chain', '', NULL, 10, 'decode queue', d_queue_ms FROM ok
UNION ALL
SELECT 'client', '', NULL, 1, 'ttft', r.ttft_ms FROM atom_request_ok r, atom_window w
WHERE r.ttft_ms > 0 AND r.ts >= w.ts AND r.ts + CAST(r.ttft_ms * 1e6 AS INT) < w.ts_end
  AND EXISTS (SELECT 1 FROM ok)
UNION ALL SELECT 'pd_send', node, stage, 1, 'queue', queue_ms FROM sx
UNION ALL SELECT 'pd_send', node, stage, 2, 'write', write_ms FROM sx WHERE ok = 1
UNION ALL SELECT 'pd_send', node, stage, 3, 'ready wait', ready_wait_ms FROM sx WHERE ok = 1
UNION ALL SELECT 'pp', node, stage, 1, 'forward', fwd_ms FROM px
UNION ALL SELECT 'pp', node, stage, 2, 'meta wait', meta_wait_ms FROM px
UNION ALL SELECT 'pp', node, stage, 3, 'transit', transit_ms FROM px
UNION ALL SELECT 'pp', node, stage, 4, 'upstream recv', upstream_recv_ms FROM px
UNION ALL
SELECT 'pp_pass', node, NULL, 1, 'pass', pass_ms FROM (SELECT DISTINCT node, batch_seq, head_ts, pass_ms FROM px);

CREATE PERFETTO TABLE _atom_tps_q(
  what STRING, node STRING, stage LONG, ord LONG, metric STRING, n LONG, p50 DOUBLE, p90 DOUBLE, mean DOUBLE
) AS
WITH r AS (
  SELECT what, node, stage, ord, metric, v,
    row_number() OVER (PARTITION BY what, node, stage, metric ORDER BY v) AS rn,
    count() OVER (PARTITION BY what, node, stage, metric) AS n
  FROM _atom_tps_long WHERE v IS NOT NULL
)
SELECT what, node, stage, ord, metric, max(n) AS n,
  max(iif(rn = max(CAST(ceil(0.5 * n) AS INT), 1), v, NULL)) AS p50,
  max(iif(rn = max(CAST(ceil(0.9 * n) AS INT), 1), v, NULL)) AS p90,
  avg(v) AS mean
FROM r GROUP BY what, node, stage, ord, metric;

-- Whole chains in the window and their complete share; readmitted = complete ones re-admitted on D (out of
-- the split: sends and landing mix two admissions); unplaced = whole = 0; top missing parts of each.
CREATE PERFETTO TABLE atom_tp_chain_cover(
  chains LONG, complete LONG, complete_share DOUBLE, readmitted LONG, unplaced LONG, missing STRING,
  unplaced_missing STRING
) AS
SELECT sum(whole) AS chains, sum(complete) AS complete, 1.0 * sum(complete) / nullif(sum(whole), 0) AS complete_share,
  sum(complete AND readmitted) AS readmitted, sum(NOT whole) AS unplaced,
  (SELECT group_concat(printf('%s (%d)', missing, n), ' · ') FROM (
     SELECT missing, count(*) AS n FROM _atom_tps_chain WHERE whole = 1 AND complete = 0
     GROUP BY missing ORDER BY n DESC, missing LIMIT 3)) AS missing,
  (SELECT group_concat(printf('%s (%d)', missing, n), ' · ') FROM (
     SELECT missing, count(*) AS n FROM _atom_tps_chain WHERE whole = 0
     GROUP BY missing ORDER BY n DESC, missing LIMIT 3)) AS unplaced_missing
FROM _atom_tps_chain HAVING count(*) > 0;

-- Per segment of the complete, not re-admitted chains (seg_ord 9 = e2e, P arrive -> D first token; 10 =
-- decode queue, inside pd wait on D's clock): p50 / p90 / mean ms, mean / mean e2e.
CREATE PERFETTO TABLE atom_tp_chain_split(
  seg_ord LONG, segment STRING, chains LONG, p50_ms DOUBLE, p90_ms DOUBLE, mean_ms DOUBLE, share_of_e2e DOUBLE
) AS
SELECT ord AS seg_ord, metric AS segment, n AS chains, p50 AS p50_ms, p90 AS p90_ms, mean AS mean_ms,
  mean / (SELECT mean FROM _atom_tps_q WHERE what = 'chain' AND metric = 'e2e') AS share_of_e2e
FROM _atom_tps_q WHERE what = 'chain' ORDER BY ord;

-- Client TTFT of the requests sent and answered (first token) in the window (only beside chains).
CREATE PERFETTO TABLE atom_tp_client_ttft(requests LONG, p50_s DOUBLE, p90_s DOUBLE, mean_s DOUBLE) AS
SELECT n AS requests, p50 / 1e3 AS p50_s, p90 / 1e3 AS p90_s, mean / 1e3 AS mean_s FROM _atom_tps_q WHERE what = 'client';

-- The phase's TTFT split, one row (the verdict's S6, the hand-off summary and the closed loop read it). Client: the
-- phase's requests, the successful ones that ended in the window with a TTFT: their count and mean TTFT.
-- source 'tracepoints' when the window holds a complete request chain: atom_tp_chain_split's means, which add up to
-- P arrive -> D first token: producer queue, producer running = prefill, the decode queue = pd wait + notify
-- landing (the wait around the transfer), the P->D transfer = send queue + ready wait + write, the first decode.
-- Else 'little': Little's law over the window means of the queue counters, summed over the servers of a role:
-- producer queue (request_queue_time, which counts a request parked on a Store load), producer running (running /
-- finished per s), the decode queue (from arrival to first schedule) less the P->D transfer (pd_kv_transfer; NULL
-- without it, when it stays inside the decode queue); no first decode. The Store-load park inside the producer
-- queue is Little's in both (parked / finished per s, an estimate). A segment whose counters are absent is NULL.
CREATE PERFETTO TABLE atom_ttft_split(
  source STRING, requests LONG, client_mean_s DOUBLE, producer_queue_s DOUBLE, producer_running_s DOUBLE,
  decode_queue_s DOUBLE, pd_transfer_s DOUBLE, first_decode_s DOUBLE, store_park_s DOUBLE
) AS
WITH m AS (
  SELECT iif(role = 'scheduler (engine metrics)', 'p ', 'd ') || track AS k, sum(mean) AS v FROM atom_proc_counter_mean
  WHERE role IN ('scheduler (engine metrics)', 'decode engine (engine metrics)') GROUP BY role, track
),
v AS (
  SELECT max(iif(k = 'p request queue seconds/s', v, NULL)) AS pq_l, max(iif(k = 'p requests queued/s', v, NULL)) AS pq_n,
    max(iif(k = 'p requests_running', v, NULL)) AS run, max(iif(k = 'p requests finished/s', v, NULL)) AS fin,
    max(iif(k = 'p requests_parked_kv_load', v, NULL)) AS parked,
    max(iif(k = 'd request queue seconds/s', v, NULL)) AS dq_l, max(iif(k = 'd requests queued/s', v, NULL)) AS dq_n,
    max(iif(k = 'd P->D kv transfers in flight', v, NULL)) AS x_l, max(iif(k = 'd P->D kv transfers/s', v, NULL)) AS x_n
  FROM m
),
c AS (
  SELECT count(*) AS n, avg(r.ttft_ms) / 1e3 AS ttft FROM atom_request_ok r, atom_window w
  WHERE r.ttft_ms > 0 AND r.ts + r.dur >= w.ts AND r.ts + r.dur < w.ts_end
),
ch AS (
  SELECT count(*) > 0 AS on_chain, max(iif(segment = 'producer queue', mean_ms, NULL)) / 1e3 AS pq,
    max(iif(segment = 'prefill', mean_ms, NULL)) / 1e3 AS pr,
    (max(iif(segment = 'pd wait', mean_ms, NULL)) + max(iif(segment = 'notify landing', mean_ms, NULL))) / 1e3 AS dq,
    (max(iif(segment = 'send queue', mean_ms, NULL)) + max(iif(segment = 'send ready wait', mean_ms, NULL))
      + max(iif(segment = 'send write', mean_ms, NULL))) / 1e3 AS x,
    max(iif(segment = 'first decode', mean_ms, NULL)) / 1e3 AS fd
  FROM atom_tp_chain_split
)
SELECT iif(ch.on_chain, 'tracepoints', 'little') AS source, c.n AS requests, c.ttft AS client_mean_s,
  iif(ch.on_chain, ch.pq, v.pq_l / nullif(v.pq_n, 0)) AS producer_queue_s,
  iif(ch.on_chain, ch.pr, v.run / nullif(v.fin, 0)) AS producer_running_s,
  iif(ch.on_chain, ch.dq, v.dq_l / nullif(v.dq_n, 0) - coalesce(v.x_l / nullif(v.x_n, 0), 0)) AS decode_queue_s,
  iif(ch.on_chain, ch.x, v.x_l / nullif(v.x_n, 0)) AS pd_transfer_s, iif(ch.on_chain, ch.fd, NULL) AS first_decode_s,
  v.parked / nullif(v.fin, 0) AS store_park_s
FROM v, c, ch;

-- Per decode node over the window (atom_route_miss): landed requests, token hit share,
-- hit < 0.5 (low_hit), and missed = warm on P (P hit >= 0.5) but >= 0.25 less here.
CREATE PERFETTO TABLE atom_tp_route_node(
  node STRING, requests LONG, hit_share_tok DOUBLE, low_hit LONG, low_hit_share DOUBLE, with_p LONG, missed LONG,
  missed_share DOUBLE
) AS
SELECT node, sum(requests) AS requests, sum(hit_ktok) / nullif(sum(prompt_ktok), 0) AS hit_share_tok,
  sum(low_hit) AS low_hit, 1.0 * sum(low_hit) / sum(requests) AS low_hit_share, sum(with_p) AS with_p,
  sum(missed) AS missed, 1.0 * sum(missed) / sum(requests) AS missed_share
FROM atom_route_miss GROUP BY node ORDER BY node;

-- Per pd-send stage, sends in the window (a send: one consumer TP rank's write request, atom_pd_send_exact): exact
-- queue (pd.submit -> pd.exec); write (exec -> done minus the ready wait) and ready wait of the ok ones; paired =
-- queue and write known; failed = pd.done ok = 0.
CREATE PERFETTO TABLE atom_tp_pd_send_stage(
  node STRING, stage LONG, sends LONG, paired LONG, failed LONG, blocks_mean DOUBLE, queue_p50_ms DOUBLE,
  queue_p90_ms DOUBLE, queue_mean_ms DOUBLE, write_p50_ms DOUBLE, write_p90_ms DOUBLE, write_mean_ms DOUBLE,
  ready_wait_mean_ms DOUBLE
) AS
WITH s AS (
  SELECT x.node, x.stage, count(*) AS sends, sum(x.queue_ms IS NOT NULL AND x.write_ms IS NOT NULL) AS paired,
    coalesce(sum(x.ok = 0), 0) AS failed, avg(x.blocks) AS blocks_mean
  FROM atom_pd_send_exact x, atom_window w WHERE x.exec_ts >= w.ts AND x.exec_ts < w.ts_end GROUP BY x.node, x.stage
),
q AS (
  SELECT node, stage,
    max(iif(metric = 'queue', p50, NULL)) AS qp50, max(iif(metric = 'queue', p90, NULL)) AS qp90,
    max(iif(metric = 'queue', mean, NULL)) AS qmean, max(iif(metric = 'write', p50, NULL)) AS wp50,
    max(iif(metric = 'write', p90, NULL)) AS wp90, max(iif(metric = 'write', mean, NULL)) AS wmean,
    max(iif(metric = 'ready wait', mean, NULL)) AS rmean
  FROM _atom_tps_q WHERE what = 'pd_send' GROUP BY node, stage
)
SELECT s.node, s.stage, s.sends, s.paired, s.failed, s.blocks_mean, q.qp50 AS queue_p50_ms, q.qp90 AS queue_p90_ms,
  q.qmean AS queue_mean_ms, q.wp50 AS write_p50_ms, q.wp90 AS write_p90_ms, q.wmean AS write_mean_ms,
  q.rmean AS ready_wait_mean_ms
FROM s LEFT JOIN q ON q.node = s.node AND q.stage IS s.stage
ORDER BY s.node, s.stage;

-- Per downstream PP stage: forward (recv -> done), meta wait (previous done -> recv),
-- transit (head send -> recv), the forward's upstream recv; per node the pass.
CREATE PERFETTO TABLE atom_tp_pp_stage(
  node STRING, stage LONG, passes LONG, fwd_p50_ms DOUBLE, fwd_p90_ms DOUBLE, meta_wait_p50_ms DOUBLE,
  meta_wait_p90_ms DOUBLE, transit_p50_ms DOUBLE, upstream_recv_mean_ms DOUBLE
) AS
SELECT node, stage, max(n) AS passes,
  max(iif(metric = 'forward', p50, NULL)) AS fwd_p50_ms, max(iif(metric = 'forward', p90, NULL)) AS fwd_p90_ms,
  max(iif(metric = 'meta wait', p50, NULL)) AS meta_wait_p50_ms, max(iif(metric = 'meta wait', p90, NULL)) AS meta_wait_p90_ms,
  max(iif(metric = 'transit', p50, NULL)) AS transit_p50_ms, max(iif(metric = 'upstream recv', mean, NULL)) AS upstream_recv_mean_ms
FROM _atom_tps_q WHERE what = 'pp' GROUP BY node, stage ORDER BY node, stage;

CREATE PERFETTO TABLE atom_tp_pp_node(node STRING, passes LONG, pass_p50_ms DOUBLE, pass_p90_ms DOUBLE) AS
SELECT node, n AS passes, p50 AS pass_p50_ms, p90 AS pass_p90_ms FROM _atom_tps_q WHERE what = 'pp_pass' ORDER BY node;

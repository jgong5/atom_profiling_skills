-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.requests: client-side request records (slices named 'request'). A failed
-- request carries the arg error = 1: TTFT, latency and the rates read the
-- successful ones only (the InferenceX rule), the failures are counted apart.

INCLUDE PERFETTO MODULE atom.base;

CREATE PERFETTO TABLE atom_request(
  id LONG, ts LONG, dur LONG, ttft_ms DOUBLE, isl LONG, osl LONG, cached_tokens LONG,
  x_request_id STRING, conversation STRING, error LONG
) AS
SELECT id, ts, dur,
  EXTRACT_ARG(arg_set_id, 'debug.ttft_ms') AS ttft_ms,
  EXTRACT_ARG(arg_set_id, 'debug.isl') AS isl,
  EXTRACT_ARG(arg_set_id, 'debug.osl') AS osl,
  EXTRACT_ARG(arg_set_id, 'debug.cached_tokens') AS cached_tokens,
  EXTRACT_ARG(arg_set_id, 'debug.x_request_id') AS x_request_id,
  EXTRACT_ARG(arg_set_id, 'debug.conversation') AS conversation,
  coalesce(EXTRACT_ARG(arg_set_id, 'debug.error'), 0) AS error
FROM slice WHERE name = 'request';

-- The successful requests (the ones TTFT, latency and the client rates read).
CREATE PERFETTO VIEW atom_request_ok AS
SELECT * FROM atom_request WHERE error = 0;

-- Linear-interpolation percentile of the successful requests' TTFT in seconds
-- (rank (n - 1) x p between its neighbours: InferenceX's percentile_linear).
CREATE PERFETTO FUNCTION atom_ttft_pct(p DOUBLE) RETURNS DOUBLE AS
WITH v AS (
  SELECT ttft_ms / 1000.0 AS x, row_number() OVER (ORDER BY ttft_ms) - 1 AS i, count(*) OVER () AS n
  FROM atom_request_ok WHERE ttft_ms IS NOT NULL
),
r AS (SELECT (max(n) - 1) * $p AS k FROM v)
SELECT max(iif(v.i = CAST(r.k AS INT), v.x, NULL))
  + (r.k - CAST(r.k AS INT)) * (coalesce(max(iif(v.i = CAST(r.k AS INT) + 1, v.x, NULL)), max(iif(v.i = CAST(r.k AS INT), v.x, NULL)))
     - max(iif(v.i = CAST(r.k AS INT), v.x, NULL)))
FROM v, r;

-- requests: the successful ones, over their span (first start .. last end);
-- errors: the failed ones in the trace's profiling records.
CREATE PERFETTO TABLE atom_request_summary(
  requests LONG, errors LONG, span_s DOUBLE, req_per_s DOUBLE, ttft_p50_s DOUBLE, ttft_p90_s DOUBLE,
  isl_mean DOUBLE, osl_mean DOUBLE
) AS
SELECT count(*) AS requests,
  (SELECT count(*) FROM atom_request WHERE error != 0) AS errors,
  (max(ts + dur) - min(ts)) / 1e9 AS span_s,
  count(*) / ((max(ts + dur) - min(ts)) / 1e9) AS req_per_s,
  atom_ttft_pct(0.5) AS ttft_p50_s,
  atom_ttft_pct(0.9) AS ttft_p90_s,
  avg(isl) AS isl_mean, avg(osl) AS osl_mean
FROM atom_request_ok;

-- The phase's TTFT split, one row (the verdict's S6, the hand-off summary and the closed loop read it): Little's
-- law over the window means of the queue counters, summed over the servers of a role: producer queue
-- (request_queue_time, which counts a request parked on a Store load), producer running = prefill (running /
-- finished per s), the decode queue (from arrival to first schedule) less the P->D transfer, the P->D transfer
-- (pd_kv_transfer; NULL without it, when it stays inside the decode queue) and the Store-load park (parked /
-- finished per s, an estimate). A segment whose counters are absent is NULL. Client: the phase's requests, the
-- successful ones that ended in the window, with a TTFT: their count and mean TTFT.
CREATE PERFETTO TABLE atom_ttft_split(
  requests LONG, client_mean_s DOUBLE, producer_queue_s DOUBLE, producer_running_s DOUBLE, decode_queue_s DOUBLE,
  pd_transfer_s DOUBLE, store_park_s DOUBLE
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
)
SELECT c.n AS requests, c.ttft AS client_mean_s, v.pq_l / nullif(v.pq_n, 0) AS producer_queue_s,
  coalesce(v.run, 0) / nullif(v.fin, 0) AS producer_running_s,
  v.dq_l / nullif(v.dq_n, 0) - coalesce(v.x_l / nullif(v.x_n, 0), 0) AS decode_queue_s,
  v.x_l / nullif(v.x_n, 0) AS pd_transfer_s, nullif(v.parked, 0) / nullif(v.fin, 0) AS store_park_s
FROM v, c;

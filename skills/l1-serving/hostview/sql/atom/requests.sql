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

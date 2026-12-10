-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.decode_bins: decode step time by batch N, per decode node, over the
-- verdict's 10 s intervals (atom_v_decode_iv). An interval's N is its mean
-- (rows / batches) and it goes whole to that N's bin. Bins: [0,64), [64,96), [96,112), then 8 wide
-- (atom_decode_bins); 8 wide everywhere for the node speed index
-- (atom_decode_cells, see decode_index.py). wall = dt / steps; fwd = TP rank 0's
-- GPU forward per step; fwd_max = the slowest TP rank's (rank skew); gap =
-- wall - fwd. CUDA-graph padding needs each server's graph sizes (its launch
-- facts): verdict.py's D3 prices it, not this module.

INCLUDE PERFETTO MODULE atom.verdict;

-- Per decode node and interval: steps, N, wall / forward ms per step, the
-- slowest rank's forward (when the trace has every rank), context tokens per
-- row, KV usage at the interval end, and its bins.
CREATE PERFETTO TABLE atom_decode_iv_n(
  node STRING, ts LONG, dt DOUBLE, steps DOUBLE, rows DOUBLE, batches DOUBLE, n DOUBLE, wall_ms DOUBLE,
  fwd_ms DOUBLE, fwd_max_ms DOUBLE, ctx_tok DOUBLE, kv_usage DOUBLE,
  bin_lo LONG, bin_hi LONG, cell_lo LONG
) AS
WITH r AS (
  SELECT node, ts, track, value FROM _atom_v_raw WHERE role = 'decode engine (engine metrics)'
),
rk AS (
  SELECT node, ts, max(fwd_ms) AS fwd_max_ms FROM (
    SELECT node, ts, 1000.0 * max(iif(track GLOB 'gpu forward share*', value, NULL))
      / max(iif(track GLOB 'gpu forwards/s*', value, NULL)) AS fwd_ms
    FROM r WHERE track GLOB 'gpu forward share (tp_rank *)' OR track GLOB 'gpu forwards/s (tp_rank *)'
    GROUP BY node, ts, substr(track, instr(track, '(tp_rank'))
  ) GROUP BY node, ts HAVING count(*) > 1  -- rank 0 alone (older imports) says nothing about skew
),
x AS (SELECT node, ts, value AS ctx_rate FROM r WHERE track = 'decode context tok/s (dp_rank 0)'),
kv AS (SELECT node, ts AS ts_next, value AS kv_usage FROM r WHERE track = 'kv_cache_usage_ratio'),
i AS (
  SELECT d.node, d.ts, d.dt, d.steps_per_s * d.dt AS steps, d.rows_per_s * d.dt AS rows,
    d.batches_per_s * d.dt AS batches, iif(d.batches_per_s > 0, d.rows_per_s / d.batches_per_s, NULL) AS n,
    1000.0 / d.steps_per_s AS wall_ms,
    iif(d.fwds_per_s > 0, 1000.0 * d.fwd_share / d.fwds_per_s, NULL) AS fwd_ms,
    rk.fwd_max_ms, iif(d.rows_per_s > 0, x.ctx_rate / d.rows_per_s, NULL) AS ctx_tok, kv.kv_usage
  FROM atom_v_decode_iv d
  LEFT JOIN rk USING (node, ts)
  LEFT JOIN x USING (node, ts)
  LEFT JOIN kv USING (node, ts_next)
  WHERE d.steps_per_s > 0
)
SELECT i.*,
  CASE WHEN n < 64 THEN 0 WHEN n < 96 THEN 64 WHEN n < 112 THEN 96 ELSE 8 * CAST(n / 8 AS INT) END AS bin_lo,
  CASE WHEN n < 64 THEN 64 WHEN n < 96 THEN 96 WHEN n < 112 THEN 112 ELSE 8 * CAST(n / 8 AS INT) + 8 END AS bin_hi,
  8 * CAST(n / 8 AS INT) AS cell_lo
FROM i ORDER BY node, ts;

-- The run's decode slope, ms per row: least squares of TP rank 0's forward (beta) and of the wall per step
-- (wall_beta) on N over every decode's intervals with N >= min_n and N >= start_share x the node's mean N
-- (step-weighted); intervals = the points of each fit, r_batch_step = their correlation of N and ms. The capacity
-- ledger's upper-batch fit reads it from its start share at any N, the range its decode bound extrapolates from,
-- and the wall's on a build without the device timer (no forward).
CREATE PERFETTO FUNCTION atom_decode_slope_from(start_share DOUBLE, min_n DOUBLE)
RETURNS TABLE(
  beta_ms_per_row DOUBLE, intervals LONG, r_batch_step DOUBLE, wall_beta_ms_per_row DOUBLE, wall_intervals LONG,
  wall_r_batch_step DOUBLE
) AS
WITH m AS (SELECT node, sum(n * steps) / sum(steps) AS n0 FROM atom_decode_iv_n WHERE n IS NOT NULL GROUP BY node),
q AS (
  SELECT 'fwd' AS y, i.n, i.fwd_ms AS ms FROM atom_decode_iv_n i JOIN m USING (node)
  WHERE i.n >= $min_n AND i.n >= $start_share * m.n0 AND i.fwd_ms IS NOT NULL
  UNION ALL
  SELECT 'wall', i.n, i.wall_ms FROM atom_decode_iv_n i JOIN m USING (node)
  WHERE i.n >= $min_n AND i.n >= $start_share * m.n0
),
p AS (SELECT y, n, ms, avg(n) OVER (PARTITION BY y) AS mx, avg(ms) OVER (PARTITION BY y) AS my FROM q),
f AS (
  SELECT y, iif(count(*) > 2 AND sum((n - mx) * (n - mx)) > 0, sum((n - mx) * (ms - my)) / sum((n - mx) * (n - mx)), NULL)
    AS beta, count(*) AS k,
    iif(count(*) > 2, sum((n - mx) * (ms - my)) / nullif(sqrt(sum((n - mx) * (n - mx)) * sum((ms - my) * (ms - my))), 0), NULL)
    AS r
  FROM p GROUP BY y
)
SELECT (SELECT beta FROM f WHERE y = 'fwd') AS beta_ms_per_row, coalesce((SELECT k FROM f WHERE y = 'fwd'), 0) AS intervals,
  (SELECT r FROM f WHERE y = 'fwd') AS r_batch_step, (SELECT beta FROM f WHERE y = 'wall') AS wall_beta_ms_per_row,
  coalesce((SELECT k FROM f WHERE y = 'wall'), 0) AS wall_intervals, (SELECT r FROM f WHERE y = 'wall') AS wall_r_batch_step;

-- The run's forward-vs-N slope (verdict.py's beta): atom_decode_slope_from over every decode's intervals with N >= 64.
CREATE PERFETTO TABLE atom_decode_slope(
  beta_ms_per_row DOUBLE, intervals LONG, r_batch_step DOUBLE, wall_beta_ms_per_row DOUBLE, wall_intervals LONG,
  wall_r_batch_step DOUBLE
) AS
SELECT * FROM atom_decode_slope_from(0, 64);

-- Per decode node and N bin (node 'all': every decode pooled). time_share = the bin's share of the node's window
-- time; n = rows / batches.
CREATE PERFETTO TABLE atom_decode_bins(
  node STRING, bin_lo LONG, bin_hi LONG, intervals LONG, dt_s DOUBLE, time_share DOUBLE, steps DOUBLE,
  fwd_steps DOUBLE, n DOUBLE, wall_ms DOUBLE, fwd_ms DOUBLE, gap_ms DOUBLE, us_per_seq_step DOUBLE,
  fwd_max_ms DOUBLE, rank_skew_ms DOUBLE, ctx_k DOUBLE, kv_usage DOUBLE
) AS
WITH a AS (
  SELECT * FROM atom_decode_iv_n WHERE n IS NOT NULL
  UNION ALL
  SELECT 'all' AS node, ts, dt, steps, rows, batches, n, wall_ms, fwd_ms, fwd_max_ms, ctx_tok, kv_usage,
    bin_lo, bin_hi, cell_lo
  FROM atom_decode_iv_n WHERE n IS NOT NULL
),
g AS (
  SELECT node, bin_lo, bin_hi, count(*) AS intervals, sum(dt) AS dt_s, sum(steps) AS steps,
    sum(iif(fwd_ms IS NOT NULL, steps, 0)) AS fwd_steps, sum(rows) / sum(batches) AS n,
    1000.0 * sum(dt) / sum(steps) AS wall_ms,
    sum(fwd_ms * steps) / sum(iif(fwd_ms IS NOT NULL, steps, NULL)) AS fwd_ms,
    sum(fwd_max_ms * steps) / sum(iif(fwd_max_ms IS NOT NULL, steps, NULL)) AS fwd_max_ms,
    sum(ctx_tok * rows) / sum(iif(ctx_tok IS NOT NULL, rows, NULL)) / 1e3 AS ctx_k,
    sum(kv_usage * dt) / sum(iif(kv_usage IS NOT NULL, dt, NULL)) AS kv_usage
  FROM a GROUP BY node, bin_lo
)
SELECT node, bin_lo, bin_hi, intervals, dt_s, dt_s / sum(dt_s) OVER (PARTITION BY node) AS time_share, steps,
  fwd_steps, n, wall_ms, fwd_ms, wall_ms - fwd_ms AS gap_ms, 1000.0 * wall_ms / n AS us_per_seq_step,
  fwd_max_ms, fwd_max_ms - fwd_ms AS rank_skew_ms,
  ctx_k, kv_usage
FROM g ORDER BY node = 'all', node, bin_lo;

-- Per decode node and 8-wide N cell: what the node speed index matches against
-- a pooled reference (decode_index.py).
CREATE PERFETTO TABLE atom_decode_cells(
  node STRING, cell_lo LONG, intervals LONG, steps DOUBLE, n DOUBLE, wall_ms DOUBLE, fwd_ms DOUBLE, ctx_k DOUBLE
) AS
SELECT node, cell_lo, count(*) AS intervals, sum(steps) AS steps, sum(rows) / sum(batches) AS n,
  1000.0 * sum(dt) / sum(steps) AS wall_ms,
  sum(fwd_ms * steps) / sum(iif(fwd_ms IS NOT NULL, steps, NULL)) AS fwd_ms,
  sum(ctx_tok * rows) / sum(iif(ctx_tok IS NOT NULL, rows, NULL)) / 1e3 AS ctx_k
FROM atom_decode_iv_n WHERE n IS NOT NULL GROUP BY node, cell_lo ORDER BY node, cell_lo;

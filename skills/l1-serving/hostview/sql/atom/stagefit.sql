-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.stagefit: the producer's per PP stage GPU time against the load each
-- step carried, so a run's per-token cost compares across runs and nodes
-- (stagefit.py fits t_step = a + b*tok + c*ctx on reference runs and takes
-- each run's measured / predicted ratio). Intervals are 30 s:
-- from the window's first scrape, each ends at the first
-- scrape >= 30 s after its start; the trailing part is dropped. Per interval:
-- tok/step = new tokens / passes (head), ctx/step = context tokens / passes
-- (the 'prefill context tok/s' track; NULL in traces imported without it),
-- ms/step = F x dt / steps of the stage (device compute share x wall / its
-- steps), us/tok = that GPU time / new tokens. ok: > 5 passes and every stage
-- stepped (the fit's and ratio's filter).

INCLUDE PERFETTO MODULE atom.verdict;
INCLUDE PERFETTO MODULE atom.gpu;

CREATE PERFETTO TABLE _atom_sf_ctx(ts LONG, value DOUBLE) AS
SELECT c.ts, c.value
FROM counter c
JOIN process_counter_track t ON c.track_id = t.id
JOIN process p USING (upid)
WHERE p.name GLOB '* · scheduler (engine metrics)' AND t.name = 'prefill context tok/s';

-- Interval bounds over stage 0's scrapes (all stages share the scrape stamps).
CREATE PERFETTO TABLE _atom_sf_bounds(k LONG, ts LONG, ts_end LONG) AS
WITH RECURSIVE b(k, t) AS (
  SELECT 0, (SELECT min(ts) FROM atom_v_stage_iv WHERE stage = 0)
  UNION ALL
  SELECT k + 1, (SELECT min(ts_next) FROM atom_v_stage_iv WHERE stage = 0 AND ts_next >= b.t + 30000000000)
  FROM b WHERE b.t IS NOT NULL
)
SELECT b1.k, b1.t AS ts, b2.t AS ts_end
FROM b b1 JOIN b b2 ON b2.k = b1.k + 1
WHERE b2.t IS NOT NULL;

-- Per 30 s interval: the producer's load composition.
CREATE PERFETTO TABLE atom_sf_iv(
  k LONG, ts LONG, ts_end LONG, dt DOUBLE, passes DOUBLE, tok DOUBLE, ctx DOUBLE, tok_step DOUBLE,
  ctx_step DOUBLE, ok BOOL
) AS
WITH f AS (
  SELECT b.k, b.ts, b.ts_end,
    sum(fi.passes_per_s * fi.dt) AS passes,
    sum(fi.tok_per_s * fi.dt) AS tok,
    sum(c.value * fi.dt) AS ctx,
    count(c.value) = count(*) AS ctx_whole
  FROM _atom_sf_bounds b
  JOIN atom_v_feed_iv fi ON fi.ts >= b.ts AND fi.ts_next <= b.ts_end
  LEFT JOIN _atom_sf_ctx c ON c.ts = fi.ts
  GROUP BY b.k
),
s AS (
  SELECT b.k, count(DISTINCT si.stage) AS stepped
  FROM _atom_sf_bounds b
  JOIN atom_v_stage_iv si ON si.ts >= b.ts AND si.ts_next <= b.ts_end
  WHERE si.steps_per_s > 0
  GROUP BY b.k
)
SELECT f.k, f.ts, f.ts_end, (f.ts_end - f.ts) / 1e9 AS dt, f.passes, f.tok, iif(f.ctx_whole, f.ctx, NULL) AS ctx,
  f.tok / f.passes AS tok_step, iif(f.ctx_whole, f.ctx / f.passes, NULL) AS ctx_step,
  f.passes > 5 AND coalesce(s.stepped, 0) = (SELECT count(DISTINCT stage) FROM atom_v_stage_iv) AS ok
FROM f LEFT JOIN s USING (k)
ORDER BY f.k;

-- Per 30 s interval and PP stage.
CREATE PERFETTO TABLE atom_sf_stage_iv(
  k LONG, stage LONG, ts LONG, dt DOUBLE, ok BOOL, tok_step DOUBLE, ctx_step DOUBLE, f DOUBLE, steps DOUBLE,
  gpu_s DOUBLE, ms_step DOUBLE, us_tok DOUBLE
) AS
WITH g AS (
  SELECT b.k, si.stage, sum(si.f * si.dt) AS gpu_s, sum(si.steps_per_s * si.dt) AS steps
  FROM _atom_sf_bounds b
  JOIN atom_v_stage_iv si ON si.ts >= b.ts AND si.ts_next <= b.ts_end
  GROUP BY b.k, si.stage
)
SELECT g.k, g.stage, i.ts, i.dt, i.ok, i.tok_step, i.ctx_step, g.gpu_s / i.dt AS f, g.steps, g.gpu_s,
  iif(g.steps > 0, 1e3 * g.gpu_s / g.steps, NULL) AS ms_step,
  iif(i.tok > 0, 1e6 * g.gpu_s / i.tok, NULL) AS us_tok
FROM g JOIN atom_sf_iv i USING (k)
ORDER BY g.stage, g.k;

-- Per PP stage over the ok intervals: load per step, GPU ms/step, us/token, and
-- the stage's running sclk (its slowest GPU; NULL without the gpuclk sampler).
CREATE PERFETTO TABLE atom_sf_stage(
  stage LONG, n LONG, tok_step DOUBLE, ctx_step DOUBLE, f DOUBLE, ms_step DOUBLE, us_tok DOUBLE,
  sclk_active DOUBLE, gpus STRING
) AS
WITH a AS (
  SELECT s.stage, count(*) AS n, sum(i.tok) / sum(i.passes) AS tok_step,
    sum(i.ctx) / sum(iif(i.ctx IS NULL, NULL, i.passes)) AS ctx_step, sum(s.gpu_s) / sum(i.dt) AS f,
    1e3 * sum(s.gpu_s) / sum(s.steps) AS ms_step, 1e6 * sum(s.gpu_s) / sum(i.tok) AS us_tok
  FROM atom_sf_stage_iv s JOIN atom_sf_iv i USING (k)
  WHERE i.ok
  GROUP BY s.stage
)
SELECT a.*, g.sclk_active, g.gpus
FROM a LEFT JOIN atom_stage_gpu_vs_median g USING (stage)
ORDER BY a.stage;

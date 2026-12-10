-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.gpu: GPU clocks, power and temperature (the node sampler's gpuclk, 1 Hz):
-- is a slower stage or run its node's clock, or the kernel path? Tracks: on
-- '<node> · node (<host>)' 'gpu<i> <metric> (<pci>)', and on
-- '<node> · PP stage <k> GPU (<pci>)' (the GPU the stage's runner holds)
-- 'gpu <metric>'; metric = 'sclk MHz', 'power W', 'power cap W', 'junction C',
-- 'busy %'. Every number is time-weighted over the window. A GPU idles at
-- deep-sleep clocks (~95 MHz on MI355X), so a less busy GPU has a lower mean
-- sclk without any down-clock: sclk_active is the mean over the seconds at
-- >= max(half the GPU's p90 sclk, 500 MHz) (running; NULL when it never
-- ran), active_share their share of the window. A trace from a host without
-- the gpuclk sampler has only the busy tracks: no sclk (the card says clocks were
-- not recorded).

INCLUDE PERFETTO MODULE atom.base;

-- Every GPU counter track: its process, node, PP stage (NULL on the node), GPU and metric.
CREATE PERFETTO TABLE _atom_gpu_track(track_id LONG, process STRING, node STRING, stage LONG, gpu STRING, metric STRING) AS
WITH t AS (
  SELECT DISTINCT track_id, track, process, node, role, role GLOB 'PP stage * GPU (*)' AS on_stage
  FROM atom_proc_counter_iv
  WHERE (role GLOB 'PP stage * GPU (*)' AND track GLOB 'gpu *') OR (role GLOB 'node (*)' AND track GLOB 'gpu[0-9]* (*)')
)
SELECT track_id, process, node,
  iif(on_stage, CAST(substr(role, 10, instr(substr(role, 10), ' ') - 1) AS INT), NULL) AS stage,
  iif(on_stage, rtrim(substr(role, instr(role, '(') + 1), ')'), rtrim(substr(track, instr(track, '(') + 1), ')')) AS gpu,
  iif(on_stage, substr(track, 5), substr(track, instr(track, ' ') + 1, instr(track, ' (') - instr(track, ' ') - 1)) AS metric
FROM t;

CREATE PERFETTO TABLE _atom_gpu_iv(track_id LONG, metric STRING, value DOUBLE, dur LONG) AS
SELECT i.track_id, t.metric, i.value, i.dur
FROM atom_proc_counter_iv i JOIN _atom_gpu_track t USING (track_id)
WHERE i.dur > 0 AND i.value IS NOT NULL;

-- Per track: mean, p10, p90 (time-weighted) and the seconds the window has of it.
CREATE PERFETTO TABLE _atom_gpu_stat(track_id LONG, mean DOUBLE, p10 DOUBLE, p90 DOUBLE, covered_s DOUBLE) AS
WITH c AS (
  SELECT track_id, value, dur,
    sum(dur) OVER (PARTITION BY track_id ORDER BY value ROWS UNBOUNDED PRECEDING) AS cum,
    sum(dur) OVER (PARTITION BY track_id) AS tot
  FROM _atom_gpu_iv
)
SELECT track_id, sum(value * dur) / sum(dur) AS mean,
  min(iif(cum >= 0.1 * tot, value, NULL)) AS p10,
  min(iif(cum >= 0.9 * tot, value, NULL)) AS p90,
  sum(dur) / 1e9 AS covered_s
FROM c GROUP BY track_id;

-- sclk while running: the seconds at >= 0.5 x the GPU's own p90 sclk and >= 500 MHz
-- (deep sleep is below both; a power-capped clock is not). The floor keeps a GPU that
-- ran < 10% of the window (p90 = its idle clock) from reading idle as running.
CREATE PERFETTO TABLE _atom_gpu_active(track_id LONG, active_mean DOUBLE, active_p10 DOUBLE, active_share DOUBLE) AS
WITH a AS (
  SELECT i.track_id, i.value, i.dur, s.covered_s
  FROM _atom_gpu_iv i JOIN _atom_gpu_stat s USING (track_id)
  WHERE i.metric = 'sclk MHz' AND i.value >= max(0.5 * s.p90, 500)
),
c AS (
  SELECT *, sum(dur) OVER (PARTITION BY track_id ORDER BY value ROWS UNBOUNDED PRECEDING) AS cum,
    sum(dur) OVER (PARTITION BY track_id) AS tot
  FROM a
)
SELECT track_id, sum(value * dur) / sum(dur) AS active_mean,
  min(iif(cum >= 0.1 * tot, value, NULL)) AS active_p10,
  sum(dur) / 1e9 / max(covered_s) AS active_share
FROM c GROUP BY track_id;

-- One row per GPU of a process (node or stage). cap_share: the share of the
-- window its power was within 3% of its cap (>= 0.97 x the mean cap); NULL without a cap reading.
CREATE PERFETTO TABLE _atom_gpu(
  process STRING, node STRING, stage LONG, gpu STRING, sclk_mean DOUBLE, sclk_p10 DOUBLE, sclk_active DOUBLE,
  sclk_active_p10 DOUBLE, active_share DOUBLE, power_mean DOUBLE, power_cap DOUBLE, cap_share DOUBLE,
  junction_mean DOUBLE, busy_mean DOUBLE, covered_s DOUBLE
) AS
WITH g AS (
  SELECT t.process, t.node, t.stage, t.gpu,
    max(iif(t.metric = 'sclk MHz', s.mean, NULL)) AS sclk_mean,
    max(iif(t.metric = 'sclk MHz', s.p10, NULL)) AS sclk_p10,
    max(iif(t.metric = 'sclk MHz', a.active_mean, NULL)) AS sclk_active,
    max(iif(t.metric = 'sclk MHz', a.active_p10, NULL)) AS sclk_active_p10,
    max(iif(t.metric = 'sclk MHz', a.active_share, NULL)) AS active_share,
    max(iif(t.metric = 'power W', s.mean, NULL)) AS power_mean,
    max(iif(t.metric = 'power cap W', s.mean, NULL)) AS power_cap,
    max(iif(t.metric = 'junction C', s.mean, NULL)) AS junction_mean,
    max(iif(t.metric = 'busy %', s.mean, NULL)) AS busy_mean,
    max(iif(t.metric = 'sclk MHz', s.covered_s, NULL)) AS covered_s,
    max(iif(t.metric = 'power W', t.track_id, NULL)) AS power_track
  FROM _atom_gpu_track t JOIN _atom_gpu_stat s USING (track_id) LEFT JOIN _atom_gpu_active a USING (track_id)
  GROUP BY t.process, t.gpu
)
SELECT process, node, stage, gpu, sclk_mean, sclk_p10, sclk_active, sclk_active_p10, active_share,
  power_mean, power_cap,
  iif(g.power_cap IS NULL, NULL, (SELECT sum(iif(i.value >= 0.97 * g.power_cap, i.dur, 0)) * 1.0 / sum(i.dur)
   FROM _atom_gpu_iv i WHERE i.track_id = g.power_track)) AS cap_share,
  junction_mean, busy_mean, covered_s
FROM g;

-- Per node GPU (every node, decode included). Rows with only busy_mean: a host without the gpuclk sampler.
CREATE PERFETTO TABLE atom_node_gpu(
  node STRING, gpu STRING, sclk_mean DOUBLE, sclk_p10 DOUBLE, sclk_active DOUBLE, sclk_active_p10 DOUBLE,
  active_share DOUBLE, power_mean DOUBLE, power_cap DOUBLE, cap_share DOUBLE, junction_mean DOUBLE, busy_mean DOUBLE,
  covered_s DOUBLE
) AS
SELECT node, gpu, sclk_mean, sclk_p10, sclk_active, sclk_active_p10, active_share, power_mean, power_cap, cap_share,
  junction_mean, busy_mean, covered_s
FROM _atom_gpu WHERE stage IS NULL ORDER BY node, gpu;

-- Per PP stage and GPU: the GPU the stage's runner holds (kfdvram -> gpumap).
CREATE PERFETTO TABLE atom_stage_gpu(
  stage LONG, node STRING, gpu STRING, sclk_mean DOUBLE, sclk_p10 DOUBLE, sclk_active DOUBLE, sclk_active_p10 DOUBLE,
  active_share DOUBLE, power_mean DOUBLE, power_cap DOUBLE, cap_share DOUBLE, junction_mean DOUBLE, busy_mean DOUBLE,
  covered_s DOUBLE
) AS
SELECT stage, node, gpu, sclk_mean, sclk_p10, sclk_active, sclk_active_p10, active_share, power_mean, power_cap,
  cap_share, junction_mean, busy_mean, covered_s
FROM _atom_gpu WHERE stage IS NOT NULL AND sclk_mean IS NOT NULL ORDER BY stage, gpu;

-- Per PP stage (its slowest GPU when it has several) against the median
-- stage: sclk_vs_median = its running clock / the median stage's,
-- busy_vs_median likewise (a less busy stage idles more between steps).
CREATE PERFETTO TABLE atom_stage_gpu_vs_median(
  stage LONG, gpus STRING, sclk_active DOUBLE, sclk_mean DOUBLE, power_mean DOUBLE, power_cap DOUBLE, cap_share DOUBLE,
  junction_mean DOUBLE, busy_mean DOUBLE, median_sclk_active DOUBLE, sclk_vs_median DOUBLE, median_busy DOUBLE,
  busy_vs_median DOUBLE
) AS
WITH s AS (
  SELECT stage, group_concat(gpu, ' ') AS gpus, min(sclk_active) AS sclk_active, min(sclk_mean) AS sclk_mean,
    max(power_mean) AS power_mean, max(power_cap) AS power_cap, max(cap_share) AS cap_share,
    max(junction_mean) AS junction_mean, min(busy_mean) AS busy_mean
  FROM atom_stage_gpu GROUP BY stage
),
o AS (
  SELECT sclk_active, row_number() OVER (ORDER BY sclk_active) AS r, count(*) OVER () AS n
  FROM s WHERE sclk_active IS NOT NULL
),
ob AS (
  SELECT busy_mean, row_number() OVER (ORDER BY busy_mean) AS r, count(*) OVER () AS n
  FROM s WHERE busy_mean IS NOT NULL
),
m AS (
  SELECT (SELECT avg(sclk_active) FROM o WHERE r IN ((n + 1) / 2, (n + 2) / 2)) AS sclk,
    (SELECT avg(busy_mean) FROM ob WHERE r IN ((n + 1) / 2, (n + 2) / 2)) AS busy
)
SELECT s.stage, s.gpus, s.sclk_active, s.sclk_mean, s.power_mean, s.power_cap, s.cap_share, s.junction_mean, s.busy_mean,
  m.sclk AS median_sclk_active, s.sclk_active / m.sclk AS sclk_vs_median, m.busy AS median_busy,
  s.busy_mean / m.busy AS busy_vs_median
FROM s, m ORDER BY s.stage;

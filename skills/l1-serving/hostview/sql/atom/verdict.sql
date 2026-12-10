-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.verdict: the 10 s scrape intervals the verdict page (`python -m
-- hostview verdict`) classifies, one row per interval, into the producer /
-- decode ledgers. An interval is [this scrape, next scrape) with both ends
-- inside the profiling window; a rate track holds the interval's mean at its
-- start stamp, and a gauge at an interval's end is its sample at the next scrape. Producer: per PP stage F (device compute
-- share), R (device upstream wait share), steps/s; feed (the scheduler's own
-- scrape stamps, so it stands without PP stage metrics): computed tok/s,
-- passes/s, requests waiting at the end, the share of small passes (the producer's
-- log; the importer cuts them from the token budget), and the gate summary starting nearest the
-- interval's start (within 6 s, the earlier on a tie) with its closed seconds per gate: an 'Engine 000' log line,
-- else the interval's delta of atom:prefill_admission_gate_seconds_total (the
-- importer's closed-share track x the interval). An interval with neither is
-- 'gate unmeasured', never 'gate none'. Decode: per node steps/s, forward share
-- and forwards/s (TP rank 0), rows / batches per s, running / waiting /
-- waiting_kv at the end.

INCLUDE PERFETTO MODULE atom.base;

CREATE PERFETTO TABLE _atom_v_raw(
  process STRING, node STRING, role STRING, track STRING, ts LONG, ts_next LONG, value DOUBLE
) AS
SELECT p.name AS process,
  substr(p.name, 1, instr(p.name, ' · ') - 1) AS node,
  substr(p.name, instr(p.name, ' · ') + 3) AS role,
  t.name AS track, c.ts, LEAD(c.ts) OVER (PARTITION BY c.track_id ORDER BY c.ts) AS ts_next, c.value
FROM counter c
JOIN process_counter_track t ON c.track_id = t.id
JOIN process p USING (upid)
WHERE p.name GLOB '* · *(engine metrics)';

-- Producer per stage and interval: only intervals with a compute share (a stage the device timer alone names,
-- busy without its split, is in atom_v_stage_busy_iv).
CREATE PERFETTO TABLE atom_v_stage_iv(stage LONG, ts LONG, ts_next LONG, dt DOUBLE, f DOUBLE, r DOUBLE, steps_per_s DOUBLE) AS
WITH s AS (
  SELECT CAST(substr(role, 10, instr(role, ' (') - 10) AS INT) AS stage, r.*
  FROM _atom_v_raw r, atom_window w
  WHERE r.role GLOB 'PP stage * (engine metrics)'
    AND r.track IN ('device: compute share', 'device: upstream wait share', 'steps/s')
    AND r.ts >= w.ts AND r.ts_next <= w.ts_end
)
SELECT stage, ts, min(ts_next) AS ts_next, (min(ts_next) - ts) / 1e9 AS dt,
  max(iif(track = 'device: compute share', value, NULL)) AS f,
  max(iif(track = 'device: upstream wait share', value, NULL)) AS r,
  max(iif(track = 'steps/s', value, NULL)) AS steps_per_s
FROM s GROUP BY stage, ts HAVING f IS NOT NULL ORDER BY stage, ts;

-- The pp-stage interim (no atom:pp_stage_* series): the device timer's busy share per stage and interval, compute
-- + upstream wait, an UPPER BOUND of F (r is not measured); readers flag 'F includes upstream wait'.
CREATE PERFETTO TABLE atom_v_stage_busy_iv(
  stage LONG, ts LONG, ts_next LONG, dt DOUBLE, busy_upper DOUBLE, steps_per_s DOUBLE
) AS
WITH s AS (
  SELECT CAST(substr(role, 10, instr(role, ' (') - 10) AS INT) AS stage, r.*
  FROM _atom_v_raw r, atom_window w
  WHERE r.role GLOB 'PP stage * (engine metrics)'
    AND r.track IN ('device: busy share (compute + upstream wait)', 'steps/s')
    AND r.ts >= w.ts AND r.ts_next <= w.ts_end
)
SELECT stage, ts, min(ts_next) AS ts_next, (min(ts_next) - ts) / 1e9 AS dt,
  max(iif(track = 'device: busy share (compute + upstream wait)', value, NULL)) AS busy_upper,
  max(iif(track = 'steps/s', value, NULL)) AS steps_per_s
FROM s GROUP BY stage, ts HAVING busy_upper IS NOT NULL ORDER BY stage, ts;

-- Gate summaries: closed seconds per gate. 'Engine 000' log lines (0 where a gate is absent); without any,
-- each scrape interval's delta of the gate-seconds metric (closed share x the interval), stamped at its start.
CREATE PERFETTO TABLE atom_v_gate_summary(ts LONG, gate STRING, secs DOUBLE) AS
WITH lg AS (
  SELECT ts, substr(track, length('gate closed s per summary gate=') + 1) AS gate, value AS secs
  FROM _atom_v_raw WHERE track GLOB 'gate closed s per summary gate=*'
)
SELECT ts, gate, secs FROM lg
UNION ALL
SELECT ts, substr(track, length('admission gate closed share gate=') + 1), value * (ts_next - ts) / 1e9
FROM _atom_v_raw
WHERE role = 'scheduler (engine metrics)' AND track GLOB 'admission gate closed share gate=*' AND ts_next IS NOT NULL
  AND NOT EXISTS (SELECT 1 FROM lg);

-- The producer's feed per interval (the scheduler's own scrape intervals inside the window), the nearest summary,
-- context tok/s, the KV gauges (mean of the interval's two ends: the samples at ts and ts_next) and the kv_blocks
-- gate's closed share.
CREATE PERFETTO TABLE atom_v_feed_iv(
  ts LONG, ts_next LONG, dt DOUBLE, tok_per_s DOUBLE, passes_per_s DOUBLE, waiting_end DOUBLE, small DOUBLE, summary_ts LONG,
  ctx_per_s DOUBLE, kv_held DOUBLE, kv_used DOUBLE, deferred_free DOUBLE, parked_load DOUBLE, kv_closed DOUBLE,
  finished_per_s DOUBLE
) AS
WITH sch AS (SELECT * FROM _atom_v_raw WHERE role = 'scheduler (engine metrics)'),
iv AS (
  SELECT s.ts, min(s.ts_next) AS ts_next, (min(s.ts_next) - s.ts) / 1e9 AS dt
  FROM sch s, atom_window w
  WHERE s.track IN ('prefill computed tok/s', 'prefill passes/s', 'requests finished/s')
    AND s.ts >= w.ts AND s.ts_next <= w.ts_end
  GROUP BY s.ts
),
st AS (SELECT DISTINCT ts FROM atom_v_gate_summary),
near AS (
  SELECT iv.ts, st.ts AS sts,
    row_number() OVER (PARTITION BY iv.ts ORDER BY abs(st.ts - iv.ts), st.ts) AS k
  FROM iv JOIN st ON abs(st.ts - iv.ts) <= 6000000000
)
SELECT iv.ts, iv.ts_next, iv.dt,
  (SELECT value FROM sch WHERE sch.track = 'prefill computed tok/s' AND sch.ts = iv.ts) AS tok_per_s,
  (SELECT value FROM sch WHERE sch.track = 'prefill passes/s' AND sch.ts = iv.ts) AS passes_per_s,
  (SELECT value FROM sch WHERE sch.track = 'requests_waiting' AND sch.ts <= iv.ts_next ORDER BY sch.ts DESC LIMIT 1) AS waiting_end,
  (SELECT value FROM sch WHERE sch.track GLOB 'prefill small-pass share*' AND sch.ts = iv.ts) AS small,
  (SELECT sts FROM near WHERE near.ts = iv.ts AND near.k = 1) AS summary_ts,
  (SELECT value FROM sch WHERE sch.track = 'prefill context tok/s' AND sch.ts = iv.ts) AS ctx_per_s,
  (SELECT avg(value) FROM sch WHERE sch.track = 'kv blocks held by finished requests (share)'
     AND sch.ts IN (iv.ts, iv.ts_next)) AS kv_held,
  (SELECT avg(value) FROM sch WHERE sch.track = 'kv_cache_usage_ratio' AND sch.ts IN (iv.ts, iv.ts_next)) AS kv_used,
  (SELECT avg(value) FROM sch WHERE sch.track = 'requests_deferred_free' AND sch.ts IN (iv.ts, iv.ts_next)) AS deferred_free,
  (SELECT avg(value) FROM sch WHERE sch.track = 'requests_parked_kv_load' AND sch.ts IN (iv.ts, iv.ts_next)) AS parked_load,
  (SELECT value FROM sch WHERE sch.track = 'admission gate closed share gate=kv_blocks' AND sch.ts = iv.ts) AS kv_closed,
  (SELECT value FROM sch WHERE sch.track = 'requests finished/s' AND sch.ts = iv.ts) AS finished_per_s
FROM iv ORDER BY iv.ts;

-- Gates the ledger ranks (pp_inflight is the pipeline being full, not a starving gate);
-- ord breaks ties as the ledger's tuple order does.
CREATE PERFETTO TABLE atom_v_gate_rank(gate STRING, ord LONG) AS
SELECT 'token_budget' AS gate, 1 AS ord UNION ALL SELECT 'tier_lookup', 2 UNION ALL SELECT 'state_slots', 3
UNION ALL SELECT 'kv_blocks', 4 UNION ALL SELECT 'load_parked_cap', 5 UNION ALL SELECT 'max_num_seqs', 6;

-- Per interval: the summary's closed seconds of each ranked gate and of pp_inflight,
-- the dominant ranked gate ('none' when none was closed, 'unmeasured' when no summary is near),
-- and the two segmentations: ledger (demand / unjoined / floor / gate <g>)
-- and feed (ramp / full / partial / starved; skipped without a summary).
CREATE PERFETTO TABLE atom_v_feed_seg(
  ts LONG, dt DOUBLE, tok_per_s DOUBLE, passes_per_s DOUBLE, waiting_end DOUBLE, small DOUBLE,
  dominant STRING, dominant_s DOUBLE, pp_inflight_s DOUBLE, seg_ledger STRING, seg_readout STRING,
  ctx_per_s DOUBLE, kv_held DOUBLE, kv_used DOUBLE, deferred_free DOUBLE, parked_load DOUBLE, kv_closed DOUBLE,
  finished_per_s DOUBLE
) AS
WITH g AS (
  SELECT f.ts, s.gate, s.secs, r.ord
  FROM atom_v_feed_iv f JOIN atom_v_gate_summary s ON s.ts = f.summary_ts
  LEFT JOIN atom_v_gate_rank r USING (gate)
),
d AS (
  SELECT ts, gate, secs, row_number() OVER (PARTITION BY ts ORDER BY secs DESC, ord) AS k
  FROM g WHERE ord IS NOT NULL
),
x AS (
  SELECT f.*,
    (SELECT iif(secs > 0, gate, 'none') FROM d WHERE d.ts = f.ts AND d.k = 1) AS dom,
    (SELECT secs FROM d WHERE d.ts = f.ts AND d.k = 1) AS dom_s,
    (SELECT secs FROM g WHERE g.ts = f.ts AND g.gate = 'pp_inflight') AS ppi
  FROM atom_v_feed_iv f
)
SELECT ts, dt, tok_per_s, passes_per_s, waiting_end, small,
  coalesce(dom, iif(summary_ts IS NULL, 'unmeasured', 'none')) AS dominant, dom_s AS dominant_s, ppi AS pp_inflight_s,
  CASE WHEN waiting_end < 50 THEN 'demand'
       WHEN small IS NULL THEN 'unjoined'
       WHEN small < 0.05 THEN 'floor'
       ELSE 'gate ' || coalesce(dom, iif(summary_ts IS NULL, 'unmeasured', 'none')) END AS seg_ledger,
  CASE WHEN summary_ts IS NULL THEN NULL
       WHEN waiting_end < 50 THEN 'ramp'
       WHEN small IS NULL THEN NULL
       WHEN small < 0.05 THEN 'full'
       WHEN small < 0.30 THEN 'partial'
       ELSE 'starved' END AS seg_readout,
  ctx_per_s, kv_held, kv_used, deferred_free, parked_load, kv_closed, finished_per_s
FROM x ORDER BY ts;

-- Decode per server and interval: node = its node tag, or '<node>/<server>' on a node that runs several servers.
CREATE PERFETTO TABLE atom_v_decode_iv(
  node STRING, ts LONG, dt DOUBLE, steps_per_s DOUBLE, fwd_share DOUBLE, fwds_per_s DOUBLE, rows_per_s DOUBLE,
  batches_per_s DOUBLE, running DOUBLE, waiting DOUBLE, waiting_kv DOUBLE, ts_next LONG
) AS
WITH r AS (
  SELECT x.* FROM _atom_v_raw x, atom_window w
  WHERE x.role = 'decode engine (engine metrics)' AND x.ts >= w.ts AND x.ts_next <= w.ts_end
),
i AS (
  SELECT node, ts, max(iif(track = 'decode steps/s', ts_next, NULL)) AS ts_next,
    max(iif(track = 'decode steps/s', value, NULL)) AS steps_per_s,
    max(iif(track = 'gpu forward share (tp_rank 0)', value, NULL)) AS fwd_share,
    max(iif(track = 'gpu forwards/s (tp_rank 0)', value, NULL)) AS fwds_per_s,
    max(iif(track = 'decode batch rows/s (dp_rank 0)', value, NULL)) AS rows_per_s,
    max(iif(track = 'decode batches/s (dp_rank 0)', value, NULL)) AS batches_per_s
  FROM r GROUP BY node, ts HAVING steps_per_s IS NOT NULL
),
g AS (  -- the gauges at the interval's end: their samples at the next scrape
  SELECT node, ts, max(iif(track = 'requests running', value, NULL)) AS running,
    max(iif(track = 'requests waiting', value, NULL)) AS waiting,
    max(iif(track = 'requests waiting_kv', value, NULL)) AS waiting_kv
  FROM _atom_v_raw WHERE role = 'decode engine (engine metrics)'
    AND track IN ('requests running', 'requests waiting', 'requests waiting_kv')
  GROUP BY node, ts
)
SELECT i.node, i.ts, (i.ts_next - i.ts) / 1e9 AS dt, i.steps_per_s, i.fwd_share, i.fwds_per_s, i.rows_per_s,
  i.batches_per_s, g.running, g.waiting, g.waiting_kv, i.ts_next
FROM i LEFT JOIN g ON g.node = i.node AND g.ts = i.ts_next ORDER BY i.node, i.ts;

-- GPU busy % per node GPU (1 Hz), time-weighted over the window: each node's own GPUs (on a
-- host with several nodes, the importer splits them per node; GPUs no node identifies stay on
-- the host's process and are left out here, M-GPU). gpu_index is the GPU's rank in PCI order
-- within its node; on the producer it is taken as the PP stage (gpuclk's KFD mapping supersedes it).
CREATE PERFETTO TABLE atom_v_gpu_busy(node STRING, gpu_index LONG, gpu STRING, busy_pct DOUBLE) AS
SELECT node,
  CAST(substr(track, 4, instr(track, ' busy') - 4) AS INT) AS gpu_index,
  substr(track, instr(track, '(') + 1, length(track) - instr(track, '(') - 1) AS gpu,
  mean AS busy_pct
FROM atom_proc_counter_mean
WHERE track GLOB 'gpu* busy % (*)' AND role GLOB 'node (*'
  AND (node GLOB 'P-*' OR node GLOB 'D[0-9]*-*' OR node GLOB 'S[0-9]*-*')
ORDER BY node, gpu_index;

-- Off-decode time of each turn: consecutive
-- requests of one session instance (aiperf x_correlation_id, as atom.sessions pairs them;
-- the conversation when the slices carry no instance) by start time (warm-up included as
-- the earlier one), the later one a profiling request inside the window: gap = its start -
-- the earlier end, off = gap + its TTFT, the time a decode must keep the KV for it to land.
CREATE PERFETTO TABLE atom_v_turn_gap(ts LONG, gap_s DOUBLE, off_s DOUBLE) AS
WITH a AS (
  SELECT s.ts, s.dur, s.name,
    coalesce(nullif(EXTRACT_ARG(s.arg_set_id, 'debug.x_correlation_id'), ''),
             EXTRACT_ARG(s.arg_set_id, 'debug.conversation')) AS conv,
    EXTRACT_ARG(s.arg_set_id, 'debug.ttft_ms') AS ttft_ms
  FROM slice s WHERE s.name IN ('request', 'request (warm-up)')
),
l AS (SELECT a.*, LAG(ts + dur) OVER (PARTITION BY conv ORDER BY ts) AS p_end FROM a)
SELECT l.ts, (l.ts - l.p_end) / 1e9 AS gap_s, (l.ts - l.p_end) / 1e9 + l.ttft_ms / 1000.0 AS off_s
FROM l, atom_window w
WHERE l.name = 'request' AND l.p_end IS NOT NULL AND l.ttft_ms IS NOT NULL AND l.conv IS NOT NULL
  AND l.ts >= w.ts AND l.ts + l.dur <= w.ts_end;

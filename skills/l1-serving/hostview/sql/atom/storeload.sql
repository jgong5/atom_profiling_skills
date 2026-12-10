-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.storeload: the Store load path of a PP producer, at the boundary "load
-- queued (the head's dispatch stamp) -> data ready (the load reported on its stage)".
-- (a) per request: from the importer's 'store load summary' instant (storeload.py
--     over the producer's [OFFLOAD-LOAD-PROF] log lines): L = max over ranks of the
--     wait for a load thread + the load thread's time, and the critical rank's split.
-- (b) the Store load threads ('offload-load*' threads of a stage runner), from stack
--     samples: busy share, both threads busy, and the busy split: fence (a staged
--     unpack waits for the forward stream), slot wait (a queued unpack's event or a
--     free slot), get, host work and its off-CPU part (GIL, run queue, driver lock).
-- (c) host fences on those threads (cuda.event_sync spans): a staged unpack's fence,
--     and a slot wait that synchronizes on an event (samples tell them apart).
-- (d) the head's side (spans): admission -> stamp, stamp -> publish, publish -> each
--     stage's load start (split into sent ahead / at the stage's batch when the overlay
--     names the thread that starts loads ahead: atom_overlay_pattern 'ahead thread').
-- atom_storeload_status says, per part, measured or not and why. Percentiles are
-- nearest-rank (row min(n, floor(p n) + 1)). Every part reads the profiling window
-- except (a), which covers the window the importer gave storeload.py.

INCLUDE PERFETTO MODULE atom.spans;
INCLUDE PERFETTO MODULE atom.cpuprof;
INCLUDE PERFETTO MODULE atom_overlay.patterns;

CREATE PERFETTO FUNCTION _atom_sl_window_s() RETURNS DOUBLE AS
SELECT dur / 1e9 FROM atom_window;

-- Load threads per runner process: the Store worker's load executor ('offload-load*').
CREATE PERFETTO TABLE atom_storeload_threads(upid LONG, process STRING, stage LONG, threads LONG) AS
SELECT t.upid, p.process, p.stage, count(*) AS threads
FROM thread t JOIN atom_process p USING (upid)
WHERE p.role = 'model_worker' AND t.name GLOB 'offload-load*'
GROUP BY t.upid;

-- (c) host fences: cuda.event_sync spans on the load threads.
CREATE PERFETTO TABLE atom_storeload_fence(
  upid LONG, process STRING, stage LONG, threads LONG, n LONG, per_s DOUBLE, mean_ms DOUBLE, p50_ms DOUBLE,
  p90_ms DOUBLE, max_ms DOUBLE, threads_busy DOUBLE
) AS
WITH f AS (
  SELECT s.upid, s.dur, row_number() OVER (PARTITION BY s.upid ORDER BY s.dur) AS rn,
    count(*) OVER (PARTITION BY s.upid) AS n
  FROM atom_span s WHERE s.role = 'model_worker' AND s.thread GLOB 'offload-load*' AND s.name = 'cuda.event_sync'
)
SELECT f.upid, t.process, t.stage, t.threads, f.n, f.n / _atom_sl_window_s() AS per_s,
  avg(f.dur) / 1e6 AS mean_ms,
  max(iif(f.rn = min(f.n, CAST(0.5 * f.n AS INT) + 1), f.dur, NULL)) / 1e6 AS p50_ms,
  max(iif(f.rn = min(f.n, CAST(0.9 * f.n AS INT) + 1), f.dur, NULL)) / 1e6 AS p90_ms,
  max(f.dur) / 1e6 AS max_ms,
  sum(f.dur) / 1e9 / _atom_sl_window_s() AS threads_busy
FROM f JOIN atom_storeload_threads t USING (upid)
GROUP BY f.upid ORDER BY t.stage;

-- (b) samples on the load threads, each leaf callsite's class (first match wins).
CREATE PERFETTO TABLE _atom_sl_sample(
  id LONG, ts LONG, utid LONG, upid LONG, stage LONG, callsite_id LONG, weight LONG, offcpu LONG
) AS
SELECT id, ts, utid, upid, stage, callsite_id, weight, leaf = '<off-CPU>' AS offcpu
FROM atom_sample WHERE role = 'model_worker' AND thread GLOB 'offload-load*';

CREATE PERFETTO TABLE _atom_sl_leaf_class(leaf LONG, class STRING, ord LONG) AS
WITH f AS (
  SELECT l.leaf,
    count(fn.function) AS nf,
    max(fn.function = '<stack not readable>') AS unreadable,
    max(fn.function GLOB '*fence_submitted_work') AS fence,
    max(fn.function GLOB '*batched_to_gpu*') AS staged,
    max(fn.function GLOB '*SlotPool.acquire*' OR fn.function = 'Event.synchronize' OR fn.function = 'Event.query'
        OR EXISTS (SELECT 1 FROM atom_overlay_pattern o
                   WHERE o.module = 'storeload' AND o.kind = 'slot wait' AND fn.function GLOB o.pattern)) AS slot,
    max(fn.function GLOB '*._get_chunks') AS get,
    max(fn.function GLOB '*._load_refusal') AS refusal,
    max(fn.function GLOB '*upload_numpy') AS upload,
    max(fn.function GLOB '*._copy_in_place') AS inplace,
    max(fn.function GLOB '*._report_load_terminal' OR fn.function GLOB 'Logger.*') AS report,
    max(fn.function GLOB '*._do_load_req') AS inload
  FROM (SELECT DISTINCT callsite_id AS leaf FROM _atom_sl_sample) l
  LEFT JOIN _atom_sample_leaf_fn fn ON fn.leaf = l.leaf
  GROUP BY l.leaf
)
SELECT leaf,
  CASE WHEN unreadable OR nf = 0 THEN 'not readable'
    WHEN fence THEN 'fence' WHEN staged THEN 'staged host' WHEN slot THEN 'slot wait'
    WHEN get THEN 'get' WHEN refusal THEN 'refusal check' WHEN upload THEN 'in-place id upload'
    WHEN inplace THEN 'in-place host' WHEN report THEN 'report / log' WHEN inload THEN 'other in a load'
    ELSE 'idle' END AS class,
  CASE WHEN unreadable OR nf = 0 THEN 12 WHEN fence THEN 1 WHEN staged THEN 2 WHEN slot THEN 3 WHEN get THEN 4
    WHEN refusal THEN 5 WHEN upload THEN 6 WHEN inplace THEN 7 WHEN report THEN 8 WHEN inload THEN 9
    ELSE 11 END AS ord
FROM f;

-- Per class: the load threads' sampled wall, its share of thread time and of busy
-- time (not idle, readable), and its off-CPU part. stage NULL = every stage.
CREATE PERFETTO TABLE atom_storeload_thread_class(
  stage LONG, class STRING, ord LONG, wall_s DOUBLE, share_of_threads DOUBLE, share_of_busy DOUBLE,
  offcpu_share DOUBLE
) AS
WITH c AS (
  SELECT s.stage, lc.class, lc.ord, sum(s.weight) AS w, sum(iif(s.offcpu, s.weight, 0)) AS off
  FROM _atom_sl_sample s JOIN _atom_sl_leaf_class lc ON lc.leaf = s.callsite_id GROUP BY s.stage, lc.class
  UNION ALL
  SELECT NULL, lc.class, lc.ord, sum(s.weight), sum(iif(s.offcpu, s.weight, 0))
  FROM _atom_sl_sample s JOIN _atom_sl_leaf_class lc ON lc.leaf = s.callsite_id GROUP BY lc.class
),
t AS (SELECT stage, sum(w) AS tot, sum(iif(class IN ('idle', 'not readable'), 0, w)) AS busy FROM c GROUP BY stage)
SELECT c.stage, c.class, c.ord, c.w / 1e9 AS wall_s, c.w * 1.0 / t.tot AS share_of_threads,
  iif(c.class IN ('idle', 'not readable'), NULL, c.w * 1.0 / nullif(t.busy, 0)) AS share_of_busy,
  c.off * 1.0 / nullif(c.w, 0) AS offcpu_share
FROM c JOIN t ON t.stage IS c.stage
ORDER BY c.stage, c.ord;

-- Per stage (NULL = all): busy threads (of its load threads), the busy split in the
-- reference groups, and host work's off-CPU time (GIL, run queue or a driver lock).
CREATE PERFETTO TABLE atom_storeload_busy(
  stage LONG, threads LONG, busy_threads DOUBLE, fence DOUBLE, slot_wait DOUBLE, forward_stream_waits DOUBLE,
  get DOUBLE, host DOUBLE, host_offcpu DOUBLE, other DOUBLE
) AS
WITH c AS (SELECT * FROM atom_storeload_thread_class),
th AS (SELECT stage, sum(threads) AS threads FROM atom_storeload_threads GROUP BY stage
       UNION ALL SELECT NULL, sum(threads) FROM atom_storeload_threads)
SELECT th.stage, th.threads,
  (SELECT sum(share_of_threads) FROM c WHERE c.stage IS th.stage AND share_of_busy IS NOT NULL) * th.threads
    / iif(th.stage IS NULL, (SELECT count(DISTINCT stage) FROM atom_storeload_threads), 1) AS busy_threads,
  (SELECT sum(share_of_busy) FROM c WHERE c.stage IS th.stage AND class = 'fence') AS fence,
  (SELECT sum(share_of_busy) FROM c WHERE c.stage IS th.stage AND class = 'slot wait') AS slot_wait,
  (SELECT sum(share_of_busy) FROM c WHERE c.stage IS th.stage AND class IN ('fence', 'slot wait')) AS forward_stream_waits,
  (SELECT sum(share_of_busy) FROM c WHERE c.stage IS th.stage AND class = 'get') AS get,
  (SELECT sum(share_of_busy) FROM c WHERE c.stage IS th.stage
     AND class IN ('staged host', 'in-place host', 'report / log', 'other in a load')) AS host,
  (SELECT sum(share_of_busy * offcpu_share) FROM c WHERE c.stage IS th.stage
     AND class IN ('staged host', 'in-place host', 'report / log', 'other in a load')) AS host_offcpu,
  (SELECT sum(share_of_busy) FROM c WHERE c.stage IS th.stage
     AND class IN ('refusal check', 'in-place id upload')) AS other
FROM th WHERE th.threads > 0
ORDER BY th.stage;

-- Sample instants of a stage (its load threads sampled together): all busy / some / none.
CREATE PERFETTO TABLE atom_storeload_saturation(
  stage LONG, instants LONG, all_busy DOUBLE, some_busy DOUBLE, none_busy DOUBLE
) AS
WITH i AS (
  SELECT s.upid, s.stage, s.ts, count(*) AS n, sum(lc.class NOT IN ('idle', 'not readable')) AS busy
  FROM _atom_sl_sample s JOIN _atom_sl_leaf_class lc ON lc.leaf = s.callsite_id GROUP BY s.upid, s.ts
)
SELECT i.stage, count(*) AS instants, avg(i.busy = i.n) AS all_busy, avg(i.busy > 0 AND i.busy < i.n) AS some_busy,
  avg(i.busy = 0) AS none_busy
FROM i JOIN atom_storeload_threads t USING (upid) WHERE i.n = t.threads
GROUP BY i.upid ORDER BY i.stage;

-- (d) the head's side of a load (its MainThread spans).
CREATE PERFETTO TABLE _atom_sl_head(name STRING, ts LONG, te LONG) AS
SELECT name, ts, ts + dur AS te FROM atom_span
WHERE role = 'pp_head_engine' AND thread = 'MainThread'
  AND name IN ('admit.allocate', 'batch.connector_meta', 'dispatch.load_fanout');

CREATE PERFETTO TABLE _atom_sl_lag(part STRING, stage LONG, ms DOUBLE) AS
WITH meta AS (SELECT te FROM _atom_sl_head WHERE name = 'batch.connector_meta'),
pub AS (SELECT ts, te FROM _atom_sl_head WHERE name = 'dispatch.load_fanout'),
ahead AS (SELECT pattern FROM atom_overlay_pattern WHERE module = 'storeload' AND kind = 'ahead thread'),
starts AS (
  SELECT stage, ts, 'publish -> start' || CASE
      WHEN EXISTS (SELECT 1 FROM ahead WHERE thread GLOB ahead.pattern) THEN ' (sent ahead)'
      WHEN EXISTS (SELECT 1 FROM ahead) THEN ' (at the batch)' ELSE '' END AS part
  FROM atom_span WHERE role = 'model_worker' AND name = 'kv.start_load' AND stage IS NOT NULL
)
SELECT 'admission -> stamp' AS part, NULL AS stage,
  ((SELECT min(m.te) FROM meta m WHERE m.te >= a.te) - a.te) / 1e6 AS ms
FROM _atom_sl_head a WHERE a.name = 'admit.allocate'
UNION ALL
SELECT 'stamp -> publish', NULL, (p.ts - (SELECT max(m.te) FROM meta m WHERE m.te <= p.ts)) / 1e6 FROM pub p
UNION ALL
SELECT s.part, s.stage, (s.ts - (SELECT max(p.te) FROM pub p WHERE p.te <= s.ts)) / 1e6 FROM starts s;

-- Per part (and stage): count, per second, mean / p50 / p90 ms; a start's lag is to the
-- latest publish before it (sent ahead / at the batch only with the overlay's thread pattern).
CREATE PERFETTO TABLE atom_storeload_dispatch(
  part STRING, stage LONG, n LONG, per_s DOUBLE, mean_ms DOUBLE, p50_ms DOUBLE, p90_ms DOUBLE
) AS
WITH r AS (
  SELECT part, stage, ms, row_number() OVER (PARTITION BY part, stage ORDER BY ms) AS rn,
    count(*) OVER (PARTITION BY part, stage) AS n
  FROM _atom_sl_lag WHERE ms IS NOT NULL
)
SELECT part, stage, n, n / _atom_sl_window_s() AS per_s, avg(ms) AS mean_ms,
  max(iif(rn = min(n, CAST(0.5 * n AS INT) + 1), ms, NULL)) AS p50_ms,
  max(iif(rn = min(n, CAST(0.9 * n AS INT) + 1), ms, NULL)) AS p90_ms
FROM r GROUP BY part, stage
UNION ALL
SELECT 'head publishes', NULL, count(*), count(*) / _atom_sl_window_s(), NULL, NULL, NULL
FROM _atom_sl_head WHERE name = 'dispatch.load_fanout'
ORDER BY part, stage;

-- (a) the importer's 'store load summary' instant (storeload.summary_args), one row an arg.
CREATE PERFETTO TABLE atom_storeload_log(key STRING, value DOUBLE, text STRING) AS
SELECT substr(a.key, 7) AS key, coalesce(a.real_value, a.int_value) AS value, a.string_value AS text
FROM slice s JOIN args a USING (arg_set_id)
WHERE s.name = 'store load summary' AND a.key GLOB 'debug.*';

-- Per part: measured or not, and why; an overlay part (a site's names, atom_overlay_pattern) only where its base
-- part has data (sampled load threads; load starts).
CREATE PERFETTO TABLE atom_storeload_status(part STRING, status STRING, reason STRING) AS
WITH lg AS (SELECT max(iif(key = 'status', text, NULL)) AS st, max(iif(key = 'reason', text, NULL)) AS why,
              max(iif(key = 'request_status', text, NULL)) AS rst, max(iif(key = 'request_reason', text, NULL)) AS rwhy
            FROM atom_storeload_log)
SELECT 'per request (server.log)' AS part,
  CASE WHEN lg.st IS NULL THEN 'not measured' WHEN lg.st != 'measured' THEN lg.st ELSE coalesce(lg.rst, 'measured') END AS status,
  CASE WHEN lg.st IS NULL THEN 'no ''store load summary'' instant: the importer did not run storeload.py on the '
         || 'producer''s server.log (run python -m hostview.storeload RUN --point P)'
    WHEN lg.st != 'measured' THEN lg.why ELSE lg.rwhy END AS reason
FROM lg
UNION ALL
SELECT 'load threads (samples)',
  iif((SELECT count(*) FROM _atom_sl_sample) > 0, 'measured', 'not measured'),
  CASE WHEN (SELECT count(*) FROM atom_storeload_threads) = 0 THEN 'no Store load thread (offload-load*) in a runner process'
    WHEN (SELECT count(*) FROM _atom_sl_sample) = 0 THEN 'no stack samples of the load threads in the window (no austin, or not sampled)'
  END
UNION ALL
SELECT 'fences (spans)',
  iif((SELECT count(*) FROM atom_storeload_fence) > 0, 'measured', 'not measured'),
  CASE WHEN (SELECT count(*) FROM atom_storeload_threads) = 0 THEN 'no Store load thread (offload-load*) in a runner process'
    WHEN (SELECT count(*) FROM atom_span WHERE role = 'model_worker') = 0 THEN 'no model_worker spans in the window'
    WHEN (SELECT count(*) FROM atom_storeload_fence) = 0 THEN 'no cuda.event_sync on the load threads (none staged, or a tree without host fences)'
  END
UNION ALL
SELECT 'head dispatch (spans)',
  iif((SELECT count(*) FROM _atom_sl_head WHERE name = 'dispatch.load_fanout') > 0, 'measured', 'not measured'),
  CASE WHEN (SELECT count(*) FROM atom_span WHERE role = 'pp_head_engine') = 0 THEN 'no PP head spans in the window'
    WHEN (SELECT count(*) FROM _atom_sl_head WHERE name = 'dispatch.load_fanout') = 0
      THEN 'no dispatch.load_fanout on the head: no Store loads published, or no such span on this build (ATOM main '
        || 'sends loads with the batch metadata; a site adds its fan-out through ATOM_SYSPROF_SPANS_EXTRA)'
  END
UNION ALL
SELECT 'slot wait: a site''s wait helper (overlay)',
  iif(EXISTS (SELECT 1 FROM atom_overlay_pattern WHERE module = 'storeload' AND kind = 'slot wait'), 'measured', 'not measured'),
  iif(EXISTS (SELECT 1 FROM atom_overlay_pattern WHERE module = 'storeload' AND kind = 'slot wait'), NULL,
      'no overlay on this engine build: slot wait counts ATOM main''s waits only (SlotPool.acquire, Event.synchronize, '
      || 'Event.query); a site''s own wait helper needs an atom_overlay_pattern (storeload, slot wait) row')
WHERE EXISTS (SELECT 1 FROM _atom_sl_sample)
UNION ALL
SELECT 'loads sent ahead (overlay)',
  iif(EXISTS (SELECT 1 FROM atom_overlay_pattern WHERE module = 'storeload' AND kind = 'ahead thread'), 'measured', 'not measured'),
  iif(EXISTS (SELECT 1 FROM atom_overlay_pattern WHERE module = 'storeload' AND kind = 'ahead thread'), NULL,
      'no overlay on this engine build: no atom_overlay_pattern (storeload, ahead thread) names the thread that sends '
      || 'loads ahead (ATOM main sends them with the batch metadata), so publish -> start is not split')
WHERE EXISTS (SELECT 1 FROM atom_span WHERE role = 'model_worker' AND name = 'kv.start_load' AND stage IS NOT NULL);

-- The headline numbers in one table (card / verdict rows): item, value, unit, note.
CREATE PERFETTO TABLE atom_storeload_summary(ord LONG, item STRING, value DOUBLE, unit STRING, note STRING) AS
WITH lg AS (SELECT key, value FROM atom_storeload_log), b AS (SELECT * FROM atom_storeload_busy WHERE stage IS NULL)
SELECT 1 AS ord, 'load queued -> ready per request (mean)' AS item, (SELECT value FROM lg WHERE key = 'L_mean_ms') AS value,
  'ms' AS unit, 'max over ranks of (wait for a load thread + the load); server.log, the importer''s window' AS note
UNION ALL SELECT 2, 'of it: waiting for a load thread (critical rank)', (SELECT value FROM lg WHERE key = 'critical_W_ms'), 'ms',
  'dispatch stamp -> first get, minus slot waits'
UNION ALL SELECT 3, 'of it: slot wait + get + unpack (critical rank)',
  (SELECT sum(value) FROM lg WHERE key IN ('critical_slot_wait_ms', 'critical_get_ms', 'critical_unpack_ms', 'critical_other_ms')), 'ms', NULL
UNION ALL SELECT 4, 'staged unpack (one-window load, mean)', (SELECT value FROM lg WHERE key = 'one_window_staged_unpack_mean_ms'), 'ms',
  'a window whose slots are not one run: staging copy + fence'
UNION ALL SELECT 5, 'in-place unpack (one-window load, mean)', (SELECT value FROM lg WHERE key = 'one_window_in_place_unpack_mean_ms'), 'ms', NULL
UNION ALL SELECT 6, 'staged share of windows', (SELECT value FROM lg WHERE key = 'staged_window_share'), 'share', NULL
UNION ALL SELECT 10, 'load threads busy (all stages, mean a stage)', (SELECT busy_threads FROM b), 'threads', 'stack samples'
UNION ALL SELECT 11, 'busy: fence on the forward stream', (SELECT fence FROM b), 'share of busy', 'staged unpack''s fence'
UNION ALL SELECT 12, 'busy: slot wait', (SELECT slot_wait FROM b), 'share of busy', 'a queued unpack''s event or a free slot'
  || iif(EXISTS (SELECT 1 FROM atom_overlay_pattern WHERE module = 'storeload' AND kind = 'slot wait'), '',
         '; ATOM main''s waits only (no overlay on this engine build)')
UNION ALL SELECT 13, 'busy: get', (SELECT get FROM b), 'share of busy', NULL
UNION ALL SELECT 14, 'busy: host work off-CPU', (SELECT host_offcpu FROM b), 'share of busy', 'GIL, run queue or a driver lock'
UNION ALL SELECT 15, 'busy (server.log): staged unpack', (SELECT value FROM lg WHERE key = 'busy_split_unpack_staged'), 'share of busy',
  'unpack time of loads with a staged window'
UNION ALL SELECT 16, 'busy (server.log): slot wait', (SELECT value FROM lg WHERE key = 'busy_split_slot_wait'), 'share of busy', NULL
UNION ALL SELECT 17, 'busy (server.log): get', (SELECT value FROM lg WHERE key = 'busy_split_get'), 'share of busy', NULL
UNION ALL SELECT 20, 'admission -> stamp (mean)', (SELECT mean_ms FROM atom_storeload_dispatch WHERE part = 'admission -> stamp'), 'ms', 'head spans'
UNION ALL SELECT 21, 'stamp -> publish (mean)', (SELECT mean_ms FROM atom_storeload_dispatch WHERE part = 'stamp -> publish'), 'ms', 'head spans'
UNION ALL SELECT 22, 'loads sent ahead / head publishes',
  (SELECT avg(n) FROM atom_storeload_dispatch WHERE part = 'publish -> start (sent ahead)')
    / nullif((SELECT n FROM atom_storeload_dispatch WHERE part = 'head publishes'), 0), 'ratio',
  'starts sent ahead per later stage / publishes (the overlay names the thread); the rest start at the stage''s batch';

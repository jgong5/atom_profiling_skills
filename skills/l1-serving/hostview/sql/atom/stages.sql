-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.stages: engine loops from spans -- the PP head, each downstream stage's
-- EngineCore, each stage's runner (its TP worker), a decode EngineCore -- and
-- where their wall time goes. Every span's self time goes to one class
-- (atom_span_class, first matching rule): upstream_wait (waiting for the
-- previous stage), downstream_wait (waiting for the next stage's ack),
-- compute_wait (the host waits for its runner or the device), other_wait
-- (blocked on something else a span names: a Store RPC, a lock), idle
-- (polling for work), gc, step (a loop iteration's own self time: host work
-- no child span covers) or host (everything else: CPU work and the waits no
-- span separates, e.g. a send's wait for a free slot). A wait span that records
-- thread CPU keeps only its off-CPU time as the wait; its CPU time is host.
-- Device time is not in the spans: on the HIP IPC path a stage's host never
-- waits for its own GPU, so host spans cannot say which stage paces the
-- pipeline. The engine counters carry device compute (atom_stage_fr); atom_pp_pacing
-- judges pacing only with them. Every view is empty on a trace without these roles.

INCLUDE PERFETTO MODULE atom.classes;
INCLUDE PERFETTO MODULE atom.cpuprof;
INCLUDE PERFETTO MODULE atom.gpu;
INCLUDE PERFETTO MODULE atom.thresholds;
INCLUDE PERFETTO MODULE atom.verdict;

-- Per PP stage over its own measured scrape intervals in the window (atom_v_stage_iv): F (device compute share),
-- R (upstream wait share, over the intervals that carry it; NULL when none does), X = 1 - F - R, GPU seconds,
-- steps and GPU ms per step. A stage whose engine names only the device timer's busy share (the pp-stage
-- interim, atom_v_stage_busy_iv) has f NULL and busy_upper, an upper bound of F; else busy_upper = F + R.
-- The card, the verdict, the capacity ledger and compare read stage F and R here only.
CREATE PERFETTO TABLE atom_stage_fr(
  stage LONG, window_s DOUBLE, f DOUBLE, r DOUBLE, x DOUBLE, busy_upper DOUBLE, gpu_s DOUBLE, steps DOUBLE,
  steps_per_s DOUBLE, ms_step DOUBLE
) AS
WITH s AS (
  SELECT stage, sum(dt) AS T, sum(f * dt) AS g, sum(r * dt) / sum(iif(r IS NULL, NULL, dt)) AS r,
    sum(steps_per_s * dt) AS n, NULL AS bu
  FROM atom_v_stage_iv GROUP BY stage
  UNION ALL
  SELECT stage, sum(dt), NULL, NULL, sum(steps_per_s * dt), sum(busy_upper * dt) / sum(dt)
  FROM atom_v_stage_busy_iv WHERE stage NOT IN (SELECT stage FROM atom_v_stage_iv) GROUP BY stage
)
SELECT stage, T AS window_s, g / T AS f, r, 1 - g / T - r AS x, coalesce(g / T + r, bu) AS busy_upper, g AS gpu_s,
  n AS steps, n / T AS steps_per_s, iif(n > 0, 1e3 * g / n, NULL) AS ms_step
FROM s ORDER BY stage;

-- Each loop process's loop thread: its MainThread (where every role's loop
-- runs), else the thread with the most top-level span time.
CREATE PERFETTO TABLE atom_loop_thread(
  upid LONG, process STRING, node STRING, role STRING, stage LONG, rank LONG, utid LONG, thread STRING, top_s DOUBLE
) AS
SELECT upid, process, node, role, stage, rank, utid, thread, top_s FROM (
  SELECT s.upid, s.process, s.node, s.role, s.stage, p.rank, s.utid, s.thread, sum(s.dur) / 1e9 AS top_s,
    row_number() OVER (PARTITION BY s.upid ORDER BY s.thread = 'MainThread' DESC, sum(s.dur) DESC) AS rn
  FROM atom_span s JOIN atom_process p USING (upid)
  WHERE s.depth = 0 AND s.role IN ('pp_head_engine', 'pp_stage_engine', 'model_worker', 'engine')
  GROUP BY s.utid
) WHERE rn = 1;

-- Each (span name, parent name) of the window with its class.
CREATE PERFETTO TABLE _atom_name_class(name STRING, parent STRING, class STRING) AS
WITH np AS (SELECT DISTINCT name, coalesce(parent, '') AS parent FROM atom_span),
k AS (
  SELECT * FROM atom_span_class
  WHERE unless_span IS NULL OR NOT EXISTS (SELECT 1 FROM slice WHERE name = unless_span)
)
SELECT name, parent,
  (SELECT k.class FROM k
   WHERE np.name GLOB k.pattern AND (k.parent IS NULL OR np.parent GLOB k.parent)
   ORDER BY k.prio LIMIT 1) AS class
FROM np;

-- Every span of a loop thread with its class; class_ns is the self time the
-- class gets (a wait span's off-CPU part when it records CPU), host_ns the rest.
-- A wait or idle generator span's resumed segment (rpc.dequeue.wait's read-flag
-- bookkeeping after the caller's unpickle) is host.
CREATE PERFETTO TABLE atom_loop_span(
  id LONG, upid LONG, utid LONG, name STRING, depth LONG, dur LONG, self_dur LONG, class STRING,
  class_ns LONG, host_ns LONG
) AS
WITH c AS (
  SELECT s.id, s.upid, s.utid, s.name, s.depth, s.dur, s.self_dur, s.offcpu_ms, nc.class,
    CASE WHEN s.flags = 'resumed' AND (nc.class GLOB '*_wait' OR nc.class = 'idle') THEN 0
         WHEN nc.class GLOB '*_wait' AND s.offcpu_ms IS NOT NULL
           THEN min(s.self_dur, max(0, CAST(s.offcpu_ms * 1e6 AS INT)))
         ELSE s.self_dur END AS class_ns
  FROM atom_span s
  JOIN atom_loop_thread USING (utid)
  JOIN _atom_name_class nc ON nc.name = s.name AND nc.parent = coalesce(s.parent, '')
)
SELECT id, upid, utid, name, depth, dur, self_dur, class, class_ns, self_dur - class_ns AS host_ns FROM c;

-- Per loop thread: the window split by class (shares of the window; they sum
-- to 1 with outside_spans), and its steps when the loop has a step span.
CREATE PERFETTO TABLE atom_loop_split(
  upid LONG, process STRING, node STRING, role STRING, stage LONG, rank LONG, utid LONG, thread STRING,
  steps LONG, step_mean_ms DOUBLE, step_max_ms DOUBLE,
  upstream_wait DOUBLE, downstream_wait DOUBLE, compute_wait DOUBLE, other_wait DOUBLE, host DOUBLE,
  step_untracked DOUBLE, idle DOUBLE, gc DOUBLE, outside_spans DOUBLE
) AS
WITH win AS (SELECT dur * 1.0 AS d FROM atom_window),
c AS (
  SELECT utid,
    sum(iif(class = 'upstream_wait', class_ns, 0)) AS upstream_wait,
    sum(iif(class = 'downstream_wait', class_ns, 0)) AS downstream_wait,
    sum(iif(class = 'compute_wait', class_ns, 0)) AS compute_wait,
    sum(iif(class = 'other_wait', class_ns, 0)) AS other_wait,
    sum(iif(class = 'host', class_ns, 0) + host_ns) AS host,
    sum(iif(class = 'step', class_ns, 0)) AS step_untracked,
    sum(iif(class = 'idle', class_ns, 0)) AS idle,
    sum(iif(class = 'gc', class_ns, 0)) AS gc,
    sum(iif(depth = 0, dur, 0)) AS top,
    sum(iif(depth = 0 AND class = 'step', 1, 0)) AS steps,
    avg(iif(depth = 0 AND class = 'step', dur, NULL)) AS step_mean,
    max(iif(depth = 0 AND class = 'step', dur, NULL)) AS step_max
  FROM atom_loop_span GROUP BY utid
)
SELECT lt.upid, lt.process, lt.node, lt.role, lt.stage, lt.rank, lt.utid, lt.thread,
  c.steps, c.step_mean / 1e6 AS step_mean_ms, c.step_max / 1e6 AS step_max_ms,
  c.upstream_wait / win.d AS upstream_wait, c.downstream_wait / win.d AS downstream_wait,
  c.compute_wait / win.d AS compute_wait, c.other_wait / win.d AS other_wait, c.host / win.d AS host,
  c.step_untracked / win.d AS step_untracked,
  c.idle / win.d AS idle, c.gc / win.d AS gc, 1 - c.top / win.d AS outside_spans
FROM atom_loop_thread lt JOIN c USING (utid), win
ORDER BY lt.node, lt.stage, lt.role, lt.rank;

-- Per loop thread and span name: calls and the share of the window its self
-- time puts in its class (the parts a split is made of).
CREATE PERFETTO TABLE atom_loop_parts(
  upid LONG, process STRING, role STRING, stage LONG, utid LONG, thread STRING, name STRING, class STRING,
  calls LONG, class_share DOUBLE, host_share DOUBLE, mean_ms DOUBLE, rn LONG
) AS
WITH p AS (
  SELECT lt.upid, lt.process, lt.role, lt.stage, s.utid, lt.thread, s.name, s.class, count(*) AS calls,
    sum(s.class_ns) * 1.0 / (SELECT dur FROM atom_window) AS class_share,
    sum(s.host_ns) * 1.0 / (SELECT dur FROM atom_window) AS host_share,
    avg(s.dur) / 1e6 AS mean_ms
  FROM atom_loop_span s JOIN atom_loop_thread lt USING (utid)
  GROUP BY s.utid, s.name
)
SELECT *, row_number() OVER (PARTITION BY utid ORDER BY class_share + host_share DESC) AS rn
FROM p ORDER BY process, rn;

-- Per process: GC pauses (sysprof's gc.gen<N> slices on any of its threads) as a
-- share of the window. Under the GIL a collection stops every thread of the process.
CREATE PERFETTO TABLE atom_proc_gc_span(
  upid LONG, process STRING, role STRING, stage LONG, gc DOUBLE, gen0_s DOUBLE, gen1_s DOUBLE, gen2_s DOUBLE,
  collections LONG, threads LONG, gen0_n LONG, gen1_n LONG, gen2_n LONG
) AS
WITH g AS (
  SELECT t.upid, t.utid, sl.name, min(sl.ts + sl.dur, w.ts_end) - max(sl.ts, w.ts) AS d
  FROM slice sl JOIN thread_track tt ON sl.track_id = tt.id JOIN thread t USING (utid), atom_window w
  WHERE sl.name GLOB 'gc.gen*' AND sl.ts < w.ts_end AND sl.ts + sl.dur > w.ts
)
SELECT g.upid, p.process, p.role, p.stage, sum(g.d) * 1.0 / (SELECT dur FROM atom_window) AS gc,
  sum(iif(g.name = 'gc.gen0', g.d, 0)) / 1e9 AS gen0_s, sum(iif(g.name = 'gc.gen1', g.d, 0)) / 1e9 AS gen1_s,
  sum(iif(g.name = 'gc.gen2', g.d, 0)) / 1e9 AS gen2_s, count(*) AS collections, count(DISTINCT g.utid) AS threads,
  sum(g.name = 'gc.gen0') AS gen0_n, sum(g.name = 'gc.gen1') AS gen1_n, sum(g.name = 'gc.gen2') AS gen2_n
FROM g LEFT JOIN atom_process p USING (upid)
GROUP BY g.upid ORDER BY gc DESC;

-- PP stages: the loops of the head, the downstream EngineCores and the stage runners.
CREATE PERFETTO VIEW atom_pp_stage_split AS
SELECT * FROM atom_loop_split WHERE role IN ('pp_head_engine', 'pp_stage_engine', 'model_worker') AND stage IS NOT NULL;

-- The pacing judgement's input: per stage, host own work (spans) and device
-- compute (engine metrics), each a share of the window; demand = the larger.
CREATE PERFETTO TABLE _atom_pp_demand(stage LONG, own_share DOUBLE, device_compute DOUBLE, demand DOUBLE) AS
WITH st AS (SELECT stage FROM atom_pp_stage_split UNION SELECT stage FROM atom_stage_fr WHERE f IS NOT NULL),
own AS (
  SELECT stage, host + other_wait + gc + step_untracked AS own_share FROM (
    SELECT *, row_number() OVER (PARTITION BY stage ORDER BY role = 'model_worker' DESC, rank, role) AS rn
    FROM atom_pp_stage_split) WHERE rn = 1
)
SELECT st.stage, own.own_share, d.f AS device_compute,
  max(coalesce(own.own_share, 0), coalesce(d.f, 0)) AS demand
FROM st LEFT JOIN own USING (stage) LEFT JOIN atom_stage_fr d USING (stage);

-- Per PP stage, how active its GPU was (atom.gpu: rocm-smi busy %, else the gpuclk
-- running share; the most active GPU of the stage): the check on device compute, which
-- counts a forward's whole device time, a GPU waiting inside it too.
CREATE PERFETTO TABLE _atom_pp_gpu_active(stage LONG, gpu_active DOUBLE) AS
SELECT stage, max(coalesce(busy_mean / 100.0, active_share)) AS gpu_active
FROM _atom_gpu WHERE stage IS NOT NULL GROUP BY stage;

-- The stage with the busiest resource (host own work or device compute) and
-- which resource it is, only when every stage has both (else no row: the host
-- alone cannot judge pacing). pacer: 'host' (own host work >= host_paced_own of
-- the window and >= its device compute), 'device' (device compute >= device_paced),
-- but 'device time not compute (GPU idle inside the forward)' when that stage's GPU
-- was active < busy_vs_device_compute x its device compute (atom.thresholds; e.g. a KFD eviction storm: the forward
-- waits, the GPU idles); else 'neither' (no stage resource is that busy: the feed,
-- i.e. the head or the admission gates, limits the pipeline).
CREATE PERFETTO TABLE _atom_pp_pace(stage LONG, pacer STRING, gpu_active DOUBLE) AS
SELECT d.stage,
  CASE WHEN d.own_share >= atom_th('host_paced_own') AND d.own_share >= d.device_compute THEN 'host'
       WHEN d.device_compute >= atom_th('device_paced')
         AND g.gpu_active < atom_th('busy_vs_device_compute') * d.device_compute
         THEN 'device time not compute (GPU idle inside the forward)'
       WHEN d.device_compute >= atom_th('device_paced') THEN 'device' ELSE 'neither' END AS pacer,
  g.gpu_active
FROM _atom_pp_demand d LEFT JOIN _atom_pp_gpu_active g USING (stage)
WHERE (SELECT count(*) FROM _atom_pp_demand) > 1
  AND (SELECT count(*) FROM _atom_pp_demand WHERE own_share IS NULL OR device_compute IS NULL) = 0
ORDER BY d.demand DESC LIMIT 1;

-- Per PP stage: its own host work (host + compute wait + other waits + GC +
-- untracked step time: not waiting upstream or downstream, not idle), from
-- the stage's runner (the lowest rank), else its EngineCore loop, beside the
-- stage's device compute (engine metrics, NULL without them). most_host marks
-- the stage with the largest own share; paces (1 / 0) marks the stage whose
-- host or device paces the pipeline (atom_pp_pacing), NULL where it cannot be
-- judged: host spans cannot see device time. A send's
-- wait for a free slot counts as host work where no span separates it.
CREATE PERFETTO TABLE atom_pp_stage_rank(
  stage LONG, source STRING, process STRING, steps LONG, step_mean_ms DOUBLE, own_share DOUBLE,
  own_ms_per_step DOUBLE, upstream_wait DOUBLE, downstream_wait DOUBLE,
  device_compute DOUBLE, device_ms_per_step DOUBLE, most_host LONG, paces LONG
) AS
WITH pick AS (
  SELECT *, row_number() OVER (PARTITION BY stage ORDER BY role = 'model_worker' DESC, rank, role) AS rn
  FROM atom_pp_stage_split
),
s AS (
  SELECT stage, role AS source, process, steps, step_mean_ms,
    host + other_wait + gc + step_untracked AS own_share, upstream_wait, downstream_wait
  FROM pick WHERE rn = 1
)
SELECT s.stage, s.source, s.process, s.steps, s.step_mean_ms, s.own_share,
  s.own_share * (SELECT dur FROM atom_window) / 1e6 / nullif(s.steps, 0) AS own_ms_per_step,
  s.upstream_wait, s.downstream_wait,
  d.f AS device_compute, d.ms_step AS device_ms_per_step,
  s.own_share = (SELECT max(own_share) FROM s) AND (SELECT count(*) FROM s) > 1 AS most_host,
  iif(EXISTS (SELECT 1 FROM _atom_pp_pace),
      coalesce((SELECT p.stage FROM _atom_pp_pace p WHERE p.pacer IN ('host', 'device')) = s.stage, 0), NULL) AS paces
FROM s LEFT JOIN atom_stage_fr d USING (stage)
ORDER BY s.stage;

-- Which resource paces the PP pipeline (one row; none on a trace without
-- spans of every stage or without the engine's device counters): the stage
-- with the busiest resource and its pacer (see _atom_pp_pace). next_* is the
-- runner-up stage by demand, most_host_* the stage with the most host work;
-- gpu_active the stage GPU's activity (NULL without GPU tracks).
CREATE PERFETTO TABLE atom_pp_pacing(
  stage LONG, pacer STRING, demand DOUBLE, own_share DOUBLE, device_compute DOUBLE,
  next_stage LONG, next_demand DOUBLE, most_host_stage LONG, most_host_share DOUBLE, gpu_active DOUBLE
) AS
SELECT d.stage, p.pacer, d.demand, d.own_share, d.device_compute,
  (SELECT o.stage FROM _atom_pp_demand o WHERE o.stage != d.stage ORDER BY o.demand DESC LIMIT 1) AS next_stage,
  (SELECT max(o.demand) FROM _atom_pp_demand o WHERE o.stage != d.stage) AS next_demand,
  (SELECT o.stage FROM _atom_pp_demand o ORDER BY o.own_share DESC LIMIT 1) AS most_host_stage,
  (SELECT max(o.own_share) FROM _atom_pp_demand o) AS most_host_share, p.gpu_active
FROM _atom_pp_demand d JOIN _atom_pp_pace p USING (stage);

-- Per PP stage process: the loop thread's hottest on-CPU functions (rn 1 = hottest).
CREATE PERFETTO TABLE atom_pp_stage_hot(
  stage LONG, role STRING, process STRING, thread STRING, function STRING, self_s DOUBLE, share_of_running DOUBLE, rn LONG
) AS
WITH f AS (
  SELECT h.stage, h.role, h.process, h.thread, h.utid, h.function, sum(h.self_s) AS self_s
  FROM atom_hot_functions h JOIN atom_loop_thread lt USING (utid)
  WHERE h.role IN ('pp_head_engine', 'pp_stage_engine', 'model_worker') AND h.stage IS NOT NULL AND h.self_s > 0
    AND h.function NOT IN ('<off-CPU>', '<GC>', '<stack not readable>')
  GROUP BY h.utid, h.function
)
SELECT stage, role, process, thread, function, self_s,
  self_s / sum(self_s) OVER (PARTITION BY utid) AS share_of_running,
  row_number() OVER (PARTITION BY utid ORDER BY self_s DESC) AS rn
FROM f ORDER BY stage, role, rn;

-- Per PP stage process: where the loop thread waits (off-CPU samples).
CREATE PERFETTO TABLE atom_pp_stage_waits(
  stage LONG, role STRING, process STRING, thread STRING, waiting_in STRING, share_of_thread DOUBLE,
  top_span STRING, rn LONG
) AS
SELECT w.stage, w.role, w.process, w.thread, w.waiting_in, w.share_of_thread, w.top_span,
  row_number() OVER (PARTITION BY w.utid ORDER BY w.share_of_thread DESC) AS rn
FROM atom_wait_summary w JOIN atom_loop_thread lt USING (utid)
WHERE w.role IN ('pp_head_engine', 'pp_stage_engine', 'model_worker') AND w.stage IS NOT NULL
ORDER BY w.stage, w.role, rn;

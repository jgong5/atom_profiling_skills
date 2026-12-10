-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.ledger: full-window ledgers from export-run's per-second span sums
-- (export/aggregate.py, written with --aggregate, on by default with --cut).
-- Every drain file is summed over the whole exported range, per second and per
-- (thread, parent span, span): counter tracks 'agg self · <path>' (wall ns minus
-- direct children, GC included as a child), 'agg total · <path>' (wall ns; only
-- for spans that have children, else equal to self), 'agg n · <path>' (spans
-- started), 'agg cpu · <path>' (thread CPU ns, spans that record it); <path> =
-- '<parent> > <span>' or '<span>' at top level, ' (resumed)' appended for a
-- generator span's later segments. A thread pool (threads named alike up to their
-- last number) is one thread 'pool[<threads>] <GLOB of the names>'. Per process,
-- 'agg gc' = ns in GC on any thread. Values hold until the next sample.
-- Windows: 'full window' = the point's window in whole seconds (the ledgers'
-- denominator); 'detail window' = each cut that kept slices (the first is the
-- profiling window of every other module). atom_agg_vs_detail compares the sums
-- with the slices on each detail window: equal to the ns, call for call.

-- Only the class rules (atom.classes), the process table and the tracks (atom.ledger_base): not the detail views.
INCLUDE PERFETTO MODULE atom.classes;
INCLUDE PERFETTO MODULE atom.procs;
INCLUDE PERFETTO MODULE atom.ledger_base;

-- Each nonzero sample of an aggregate track (thread or 'agg gc'): value per bin
-- over [ts, ts_end), a whole number of bins.
CREATE PERFETTO TABLE _atom_agg_iv(track_id LONG, ts LONG, ts_end LONG, value LONG) AS
SELECT * FROM _atom_agg_iv_of!((
  SELECT track_id FROM atom_agg_track
  UNION ALL SELECT id AS track_id FROM process_counter_track WHERE name = 'agg gc'
));

-- Per track, its sum over each window [ts, ts_end) given (whole bins: exact ints).
CREATE PERFETTO FUNCTION _atom_agg_sum(w_ts LONG, w_end LONG)
RETURNS TABLE(track_id LONG, v LONG) AS
SELECT a.track_id, sum(a.value * ((min(a.ts_end, $w_end) - max(a.ts, $w_ts)) / (SELECT bin_ns FROM atom_full_window))) AS v
FROM _atom_agg_iv a
WHERE a.ts < $w_end AND a.ts_end > $w_ts
GROUP BY a.track_id;

-- Per (thread, path) over a window: wall (total, else self), self, calls, cpu.
CREATE PERFETTO FUNCTION _atom_agg_paths(w_ts LONG, w_end LONG)
RETURNS TABLE(upid LONG, utid LONG, thread STRING, members LONG, parent STRING, name STRING, resumed LONG,
  wall LONG, self LONG, calls LONG, cpu LONG, has_cpu LONG) AS
SELECT t.upid, t.utid, t.thread, t.members, t.parent, t.name, t.resumed,
  iif(max(t.metric = 'total'), sum(iif(t.metric = 'total', s.v, 0)), sum(iif(t.metric = 'self', s.v, 0))) AS wall,
  sum(iif(t.metric = 'self', s.v, 0)) AS self,
  sum(iif(t.metric = 'n', s.v, 0)) AS calls,
  sum(iif(t.metric = 'cpu', s.v, 0)) AS cpu,
  max(t.metric = 'cpu') AS has_cpu
FROM _atom_agg_sum($w_ts, $w_end) s JOIN atom_agg_track t USING (track_id)
GROUP BY t.utid, t.path;

-- Per (process, thread, span) over the full window, the columns of atom_span_ledger:
-- calls = spans started in it; shares of the full window; mean_ms = wall per call;
-- offcpu share from the spans that record CPU. members > 1: a thread pool's sum.
CREATE PERFETTO TABLE atom_full_ledger(
  upid LONG, process STRING, node STRING, role STRING, stage LONG, utid LONG, thread STRING, members LONG,
  name STRING, calls LONG, wall_s DOUBLE, self_s DOUBLE, wall_share DOUBLE, self_share DOUBLE, mean_ms DOUBLE,
  offcpu_share_of_wall DOUBLE
) AS
WITH w AS (SELECT * FROM atom_full_window),
k AS (SELECT * FROM _atom_agg_paths((SELECT ts FROM w), (SELECT ts_end FROM w)))
SELECT k.upid, p.process, p.node, p.role, p.stage, k.utid, k.thread, max(k.members) AS members, k.name,
  sum(k.calls) AS calls, sum(k.wall) / 1e9 AS wall_s, sum(k.self) / 1e9 AS self_s,
  sum(k.wall) * 1.0 / (SELECT dur FROM w) AS wall_share,
  sum(k.self) * 1.0 / (SELECT dur FROM w) AS self_share,
  sum(k.wall) / 1e6 / nullif(sum(k.calls), 0) AS mean_ms,
  1 - sum(iif(k.has_cpu, k.cpu, 0)) * 1.0 / nullif(sum(iif(k.has_cpu, k.wall, 0)), 0) AS offcpu_share_of_wall
FROM k LEFT JOIN atom_process p USING (upid)
GROUP BY k.utid, k.name
ORDER BY p.process, k.thread, self_share DESC;

-- Per minute and track: its sum (a sample crossing a minute edge split at the edges).
CREATE PERFETTO TABLE _atom_agg_minute(minute LONG, track_id LONG, v LONG) AS
SELECT * FROM _atom_agg_minute_of!(_atom_agg_iv);

-- Per minute and (process, thread, span): calls, wall and self seconds, shares of the minute.
CREATE PERFETTO TABLE atom_full_ledger_minute(
  minute LONG, upid LONG, process STRING, role STRING, stage LONG, utid LONG, thread STRING, name STRING,
  calls LONG, wall_s DOUBLE, self_s DOUBLE, wall_share DOUBLE, self_share DOUBLE
) AS
WITH k AS (
  SELECT s.minute, t.upid, t.utid, t.thread, t.path, t.name,
    iif(max(t.metric = 'total'), sum(iif(t.metric = 'total', s.v, 0)), sum(iif(t.metric = 'self', s.v, 0))) AS wall,
    sum(iif(t.metric = 'self', s.v, 0)) AS self,
    sum(iif(t.metric = 'n', s.v, 0)) AS calls
  FROM _atom_agg_minute s JOIN atom_agg_track t USING (track_id)
  GROUP BY s.minute, t.utid, t.path
)
SELECT k.minute, k.upid, p.process, p.role, p.stage, k.utid, k.thread, k.name,
  sum(k.calls) AS calls, sum(k.wall) / 1e9 AS wall_s, sum(k.self) / 1e9 AS self_s,
  sum(k.wall) * 1.0 / m.dur AS wall_share, sum(k.self) * 1.0 / m.dur AS self_share
FROM k JOIN atom_full_minute m USING (minute) LEFT JOIN atom_process p USING (upid)
GROUP BY k.minute, k.utid, k.name
ORDER BY k.minute, p.process, k.thread, self_share DESC;

-- GC per process ('agg gc': any thread), over the full window and per minute.
CREATE PERFETTO TABLE atom_full_gc(upid LONG, process STRING, role STRING, gc_s DOUBLE, gc_share DOUBLE) AS
SELECT t.upid, p.process, p.role, s.v / 1e9 AS gc_s, s.v * 1.0 / (SELECT dur FROM atom_full_window) AS gc_share
FROM _atom_agg_sum((SELECT ts FROM atom_full_window), (SELECT ts_end FROM atom_full_window)) s
JOIN process_counter_track t ON t.id = s.track_id LEFT JOIN atom_process p USING (upid)
ORDER BY gc_share DESC;

CREATE PERFETTO TABLE atom_full_gc_minute(minute LONG, upid LONG, process STRING, gc_s DOUBLE, gc_share DOUBLE) AS
SELECT s.minute, t.upid, p.process, s.v / 1e9 AS gc_s, s.v * 1.0 / m.dur AS gc_share
FROM _atom_agg_minute s JOIN process_counter_track t ON t.id = s.track_id
JOIN atom_full_minute m USING (minute) LEFT JOIN atom_process p USING (upid)
ORDER BY s.minute, gc_share DESC;

-- -- loop split over the full window (atom.stages' classes) ------------------------------

-- Each (span, parent) of the aggregates with its class (atom_span_class, first match).
CREATE PERFETTO TABLE _atom_full_name_class(name STRING, parent STRING, class STRING) AS
WITH np AS (SELECT DISTINCT name, parent FROM atom_agg_track),
k AS (
  SELECT * FROM atom_span_class
  WHERE unless_span IS NULL OR NOT EXISTS (SELECT 1 FROM atom_agg_track WHERE name = unless_span)
)
SELECT name, parent,
  (SELECT k.class FROM k
   WHERE np.name GLOB k.pattern AND (k.parent IS NULL OR np.parent GLOB k.parent)
   ORDER BY k.prio LIMIT 1) AS class
FROM np;

-- Each loop process's loop thread over the full window: its MainThread, else the
-- thread with the most top-level span time.
CREATE PERFETTO TABLE atom_full_loop_thread(
  upid LONG, process STRING, node STRING, role STRING, stage LONG, rank LONG, utid LONG, thread STRING
) AS
SELECT upid, process, node, role, stage, rank, utid, thread FROM (
  SELECT t.upid, p.process, p.node, p.role, p.stage, p.rank, t.utid, t.thread,
    row_number() OVER (PARTITION BY t.upid ORDER BY t.thread = 'MainThread' DESC, sum(s.v) DESC) AS rn
  FROM atom_agg_track t
  JOIN _atom_agg_sum((SELECT ts FROM atom_full_window), (SELECT ts_end FROM atom_full_window)) s USING (track_id)
  JOIN atom_process p USING (upid)
  WHERE t.metric = 'self' AND t.parent = '' AND p.role IN ('pp_head_engine', 'pp_stage_engine', 'model_worker', 'engine')
  GROUP BY t.utid
) WHERE rn = 1;

-- The loop split of per-(group, loop thread, path) sums: k has columns grp, dur (the
-- group's length, ns), utid, parent, name, resumed, wall, self, calls, cpu, has_cpu.
-- As atom_loop_split splits its window, except that a wait span recording CPU keeps
-- min(self, wall - cpu) of its path's sums as the wait (atom_loop_split: per span; equal
-- when every span's off-CPU time is within its self time). A wait or idle span's
-- resumed segment is host. Shares of the group's length; with outside_spans they sum to 1.
CREATE PERFETTO MACRO _atom_split_of(k TableOrSubquery) RETURNS TableOrSubquery AS
(
  SELECT s.grp, lt.upid, lt.process, lt.node, lt.role, lt.stage, lt.rank, s.utid, lt.thread,
    s.steps, s.step_wall / 1e6 / nullif(s.steps, 0) AS step_mean_ms,
    s.upstream_wait * 1.0 / s.dur AS upstream_wait, s.downstream_wait * 1.0 / s.dur AS downstream_wait,
    s.compute_wait * 1.0 / s.dur AS compute_wait, s.other_wait * 1.0 / s.dur AS other_wait,
    s.host * 1.0 / s.dur AS host, s.step_untracked * 1.0 / s.dur AS step_untracked,
    s.idle * 1.0 / s.dur AS idle, s.gc * 1.0 / s.dur AS gc, 1 - s.top * 1.0 / s.dur AS outside_spans
  FROM (
    SELECT grp, utid, max(dur) AS dur,
      sum(iif(class = 'upstream_wait', class_ns, 0)) AS upstream_wait,
      sum(iif(class = 'downstream_wait', class_ns, 0)) AS downstream_wait,
      sum(iif(class = 'compute_wait', class_ns, 0)) AS compute_wait,
      sum(iif(class = 'other_wait', class_ns, 0)) AS other_wait,
      sum(iif(class = 'host', class_ns, 0) + self - class_ns) AS host,
      sum(iif(class = 'step', class_ns, 0)) AS step_untracked,
      sum(iif(class = 'idle', class_ns, 0)) AS idle,
      sum(iif(class = 'gc', class_ns, 0)) AS gc,
      sum(iif(parent = '', wall, 0)) AS top,
      sum(iif(parent = '' AND class = 'step', calls, 0)) AS steps,
      sum(iif(parent = '' AND class = 'step', wall, 0)) AS step_wall
    FROM (
      SELECT k.*, nc.class,
        CASE WHEN k.resumed AND (nc.class GLOB '*_wait' OR nc.class = 'idle') THEN 0
             WHEN nc.class GLOB '*_wait' AND k.has_cpu THEN min(k.self, max(0, k.wall - k.cpu))
             ELSE k.self END AS class_ns
      FROM $k k JOIN _atom_full_name_class nc ON nc.name = k.name AND nc.parent = k.parent
    )
    GROUP BY grp, utid
  ) s JOIN atom_full_loop_thread lt USING (utid)
);

-- Per loop thread: the full window split by class (atom_loop_split's columns, shares of
-- the full window): where each loop's time goes over the whole point.
CREATE PERFETTO TABLE atom_full_loop_split(
  upid LONG, process STRING, node STRING, role STRING, stage LONG, rank LONG, utid LONG, thread STRING,
  steps LONG, step_mean_ms DOUBLE,
  upstream_wait DOUBLE, downstream_wait DOUBLE, compute_wait DOUBLE, other_wait DOUBLE, host DOUBLE,
  step_untracked DOUBLE, idle DOUBLE, gc DOUBLE, outside_spans DOUBLE
) AS
SELECT upid, process, node, role, stage, rank, utid, thread, steps, step_mean_ms, upstream_wait, downstream_wait,
  compute_wait, other_wait, host, step_untracked, idle, gc, outside_spans
FROM _atom_split_of!((
  SELECT 0 AS grp, (SELECT dur FROM atom_full_window) AS dur, k.*
  FROM _atom_agg_paths((SELECT ts FROM atom_full_window), (SELECT ts_end FROM atom_full_window)) k
  WHERE k.utid IN (SELECT utid FROM atom_full_loop_thread)
))
ORDER BY node, stage, role, rank;

-- The same per minute of the full window (minute 0 at its start; the last may be short).
CREATE PERFETTO TABLE atom_full_loop_split_minute(
  minute LONG, upid LONG, process STRING, role STRING, stage LONG, rank LONG, utid LONG, thread STRING,
  steps LONG, step_mean_ms DOUBLE,
  upstream_wait DOUBLE, downstream_wait DOUBLE, compute_wait DOUBLE, other_wait DOUBLE, host DOUBLE,
  step_untracked DOUBLE, idle DOUBLE, gc DOUBLE, outside_spans DOUBLE
) AS
SELECT grp AS minute, upid, process, role, stage, rank, utid, thread, steps, step_mean_ms, upstream_wait,
  downstream_wait, compute_wait, other_wait, host, step_untracked, idle, gc, outside_spans
FROM _atom_split_of!((
  SELECT s.minute AS grp, m.dur, t.utid, t.parent, t.name, t.resumed,
    iif(max(t.metric = 'total'), sum(iif(t.metric = 'total', s.v, 0)), sum(iif(t.metric = 'self', s.v, 0))) AS wall,
    sum(iif(t.metric = 'self', s.v, 0)) AS self,
    sum(iif(t.metric = 'n', s.v, 0)) AS calls,
    sum(iif(t.metric = 'cpu', s.v, 0)) AS cpu, max(t.metric = 'cpu') AS has_cpu
  FROM _atom_agg_minute s JOIN atom_agg_track t USING (track_id) JOIN atom_full_minute m USING (minute)
  WHERE t.utid IN (SELECT utid FROM atom_full_loop_thread)
  GROUP BY s.minute, t.utid, t.path
))
ORDER BY stage, role, rank, minute;

-- -- the check: aggregates == slices on every detail window ------------------------------
-- Views: computed only when queried (the slices side reads every slice of the windows).

-- The slices of each detail window, as atom_span takes them (clipped to the window,
-- self = clipped wall minus the direct children's), per thread and span name.
CREATE PERFETTO VIEW _atom_detail_ledger(
  win LONG, upid LONG, utid LONG, name STRING, calls LONG, starts LONG, wall LONG, self LONG
) AS
WITH s AS (
  SELECT dw.id AS win, sl.id, min(sl.ts + sl.dur, dw.ts_end) - max(sl.ts, dw.ts) AS dur,
    sl.ts >= dw.ts AS started, sl.name, sl.parent_id, tt.utid
  FROM slice sl
  JOIN thread_track tt ON sl.track_id = tt.id, atom_detail_window dw
  WHERE sl.dur >= 0 AND sl.ts < dw.ts_end AND sl.ts + sl.dur >= dw.ts AND (sl.dur > 0 OR sl.ts >= dw.ts)
    AND sl.category IS NOT 'tp'  -- tracepoint notes (atom.tp) are not spans
),
kids AS (SELECT win, parent_id AS id, sum(dur) AS kid FROM s WHERE parent_id IS NOT NULL GROUP BY win, parent_id)
SELECT s.win, t.upid, s.utid, s.name, count(*) AS calls, sum(s.started) AS starts, sum(s.dur) AS wall,
  sum(s.dur - coalesce(k.kid, 0)) AS self
FROM s LEFT JOIN kids k USING (win, id) JOIN thread t USING (utid)
GROUP BY s.win, s.utid, s.name;

-- Per detail window, process, thread (a pool's members summed into the pool) and
-- span: the aggregates' sums beside the slices' (wall, self ns; calls started in
-- the window). Only processes with aggregates; a row missing on one side is 0. kind:
-- 'equal'; 'open across' (no slice at all, the aggregates only spans begun before the
-- window: a span open across the whole decoded region with no record of its process
-- in it, e.g. an idle wait of minutes, which the detail export cannot see and the
-- aggregates carry); 'clock edge' (calls equal, |d| <= 1 us: a drain file still being
-- written, whose clock map moved between the two reads); else 'differ'.
CREATE PERFETTO VIEW atom_agg_vs_detail(
  win LONG, upid LONG, process STRING, utid LONG, thread STRING, name STRING,
  agg_wall LONG, span_wall LONG, agg_self LONG, span_self LONG, agg_calls LONG, span_starts LONG,
  d_wall LONG, d_self LONG, d_calls LONG, kind STRING
) AS
WITH a AS (
  SELECT dw.id AS win, k.upid, k.utid, k.name, sum(k.wall) AS wall, sum(k.self) AS self, sum(k.calls) AS calls
  FROM atom_detail_window dw, _atom_agg_paths(dw.ts, dw.ts_end) k
  GROUP BY dw.id, k.utid, k.name
),
d AS (
  SELECT l.win, l.upid,
    coalesce((SELECT p.utid FROM atom_agg_pool p JOIN thread t ON t.utid = l.utid
              WHERE p.upid = l.upid AND t.name GLOB p.glob), l.utid) AS utid,
    l.name, sum(l.wall) AS wall, sum(l.self) AS self, sum(l.starts) AS starts
  FROM _atom_detail_ledger l
  WHERE l.upid IN (SELECT DISTINCT upid FROM atom_agg_track)
  GROUP BY 1, 2, 3, 4
),
keys AS (SELECT win, upid, utid, name FROM a UNION SELECT win, upid, utid, name FROM d)
SELECT keys.win, keys.upid, p.process, keys.utid, t.name AS thread, keys.name,
  coalesce(a.wall, 0) AS agg_wall, coalesce(d.wall, 0) AS span_wall,
  coalesce(a.self, 0) AS agg_self, coalesce(d.self, 0) AS span_self,
  coalesce(a.calls, 0) AS agg_calls, coalesce(d.starts, 0) AS span_starts,
  coalesce(a.wall, 0) - coalesce(d.wall, 0) AS d_wall,
  coalesce(a.self, 0) - coalesce(d.self, 0) AS d_self,
  coalesce(a.calls, 0) - coalesce(d.starts, 0) AS d_calls,
  CASE WHEN coalesce(a.wall, 0) = coalesce(d.wall, 0) AND coalesce(a.self, 0) = coalesce(d.self, 0)
         AND coalesce(a.calls, 0) = coalesce(d.starts, 0) THEN 'equal'
       WHEN coalesce(d.wall, 0) = 0 AND coalesce(d.starts, 0) = 0 AND coalesce(a.calls, 0) = 0 THEN 'open across'
       WHEN coalesce(a.calls, 0) = coalesce(d.starts, 0) AND abs(coalesce(a.wall, 0) - coalesce(d.wall, 0)) <= 1000
         AND abs(coalesce(a.self, 0) - coalesce(d.self, 0)) <= 1000 THEN 'clock edge'
       ELSE 'differ' END AS kind
FROM keys
LEFT JOIN a USING (win, upid, utid, name)
LEFT JOIN d USING (win, upid, utid, name)
LEFT JOIN thread t ON t.utid = keys.utid
LEFT JOIN atom_process p ON p.upid = keys.upid
ORDER BY keys.win, p.process, t.name, keys.name;

-- One row per detail window: its (process, thread, span) rows by kind (rows_differ
-- must be 0), and the largest differences of the 'differ' and 'clock edge' rows.
CREATE PERFETTO VIEW atom_agg_check(
  win LONG, ts LONG, dur LONG, rows LONG, rows_equal LONG, rows_open_across LONG, open_across_s DOUBLE,
  rows_clock_edge LONG, rows_differ LONG, wall_s DOUBLE, max_abs_d_wall LONG, max_abs_d_self LONG,
  max_abs_d_calls LONG
) AS
SELECT dw.id AS win, dw.ts, dw.dur, count(v.name) AS rows,
  sum(v.kind = 'equal') AS rows_equal,
  sum(v.kind = 'open across') AS rows_open_across,
  sum(iif(v.kind = 'open across', v.agg_wall, 0)) / 1e9 AS open_across_s,
  sum(v.kind = 'clock edge') AS rows_clock_edge,
  sum(v.kind = 'differ') AS rows_differ,
  sum(v.span_wall) / 1e9 AS wall_s,
  max(iif(v.kind IN ('differ', 'clock edge'), abs(v.d_wall), 0)) AS max_abs_d_wall,
  max(iif(v.kind IN ('differ', 'clock edge'), abs(v.d_self), 0)) AS max_abs_d_self,
  max(iif(v.kind = 'differ', abs(v.d_calls), 0)) AS max_abs_d_calls
FROM atom_detail_window dw LEFT JOIN atom_agg_vs_detail v ON v.win = dw.id
GROUP BY dw.id ORDER BY dw.id;

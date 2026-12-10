-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.cpuprof: stack samples (stack_sample packets) inside the profiling
-- window, per process and thread, joined to the span they fell into on the
-- same thread. A sample's weight is the wall time it stands for; its leaf frame
-- is "<GC>" when it fell in a GC collection of that thread, "<off-CPU>" when
-- the thread was not running (waiting on a lock, the GIL, I/O or sleeping) and
-- "<stack not readable>" when the sampler read no Python frame.

INCLUDE PERFETTO MODULE atom.spans;
INCLUDE PERFETTO MODULE intervals.intersect;

CREATE PERFETTO TABLE atom_sample(
  id LONG, ts LONG, dur LONG, utid LONG, thread STRING, upid LONG, process STRING, role STRING, stage LONG,
  callsite_id LONG, weight LONG, leaf STRING
) AS
WITH wt AS (
  SELECT c.stack_sample_id, c.value
  FROM stack_sample_counter c
  JOIN stack_sample_counter_track ct ON ct.id = c.track_id AND ct.is_timebase
)
SELECT ss.id, ss.ts, 0 AS dur, tc.utid, t.name AS thread, t.upid, p.process, coalesce(p.role, '') AS role, p.stage,
  ss.callsite_id, CAST(coalesce(wt.value, 0) AS INT) AS weight, f.name AS leaf
FROM stack_sample ss
JOIN stack_sample_task_context tc ON tc.id = ss.task_context_id
JOIN thread t ON t.utid = tc.utid
LEFT JOIN atom_process p ON p.upid = t.upid
JOIN stack_profile_callsite cs ON cs.id = ss.callsite_id
JOIN stack_profile_frame f ON f.id = cs.frame_id
LEFT JOIN wt ON wt.stack_sample_id = ss.id, atom_window w
WHERE ss.ts >= w.ts AND ss.ts < w.ts_end;

-- The deepest span containing each sample on its thread; its phase is the
-- depth-1 ancestor of that span (the loop phase: schedule, dispatch.*, poll,
-- a runner step's part), else the top-level span itself.
CREATE PERFETTO TABLE atom_sample_span(sample_id LONG, span_id LONG, span STRING, phase STRING) AS
WITH spans AS (SELECT id, ts, dur, utid FROM atom_span WHERE dur > 0),
hit AS (
  SELECT ii.id_0 AS sample_id, ii.id_1 AS span_id, sl.depth, sl.name
  FROM _interval_intersect!((atom_sample, spans), (utid)) ii
  JOIN slice sl ON sl.id = ii.id_1
),
ranked AS (
  SELECT sample_id, span_id, name, row_number() OVER (PARTITION BY sample_id ORDER BY depth DESC) AS rn,
    max(iif(depth = 1, name, NULL)) OVER (PARTITION BY sample_id) AS phase1
  FROM hit
)
SELECT sample_id, span_id, name AS span, coalesce(phase1, name) AS phase FROM ranked WHERE rn = 1;

-- Every (leaf callsite of a window sample, function on its stack) pair, is_self for the leaf.
CREATE PERFETTO TABLE _atom_sample_leaf_fn(leaf LONG, function STRING, is_self LONG) AS
WITH leaves AS (SELECT DISTINCT callsite_id AS leaf FROM atom_sample),
anc(leaf, cs) AS (
  SELECT leaf, leaf FROM leaves
  UNION ALL
  SELECT anc.leaf, c.parent_id FROM anc JOIN stack_profile_callsite c ON c.id = anc.cs WHERE c.parent_id IS NOT NULL
)
SELECT anc.leaf, f.name AS function, max(anc.cs = anc.leaf) AS is_self
FROM anc JOIN stack_profile_callsite c ON c.id = anc.cs JOIN stack_profile_frame f ON f.id = c.frame_id
GROUP BY anc.leaf, f.name;

CREATE PERFETTO INDEX _atom_sample_leaf_fn_leaf ON _atom_sample_leaf_fn(leaf);

-- Every (sample, function on its stack) pair, with is_self for the leaf.
CREATE PERFETTO TABLE atom_sample_fn(sample_id LONG, function STRING, is_self LONG) AS
SELECT s.id AS sample_id, lf.function, lf.is_self FROM atom_sample s JOIN _atom_sample_leaf_fn lf ON lf.leaf = s.callsite_id;

-- Top functions per (process, thread, phase): self and total wall seconds, and
-- the share of that phase's sampled time.
CREATE PERFETTO TABLE atom_hot_functions(
  upid LONG, process STRING, role STRING, stage LONG, utid LONG, thread STRING, phase STRING, function STRING,
  self_s DOUBLE, total_s DOUBLE, self_share DOUBLE, total_share DOUBLE
) AS
WITH base AS MATERIALIZED (  -- per (thread, phase, leaf callsite): integer weights, so sums are exact
  SELECT s.upid, s.process, s.role, s.stage, s.utid, s.thread, coalesce(sp.phase, '(no span)') AS phase, s.callsite_id,
    sum(s.weight) AS weight
  FROM atom_sample s LEFT JOIN atom_sample_span sp ON sp.sample_id = s.id
  GROUP BY s.utid, phase, s.callsite_id
),
tot AS (SELECT utid, phase, sum(weight) AS w FROM base GROUP BY utid, phase)
SELECT b.upid, b.process, b.role, b.stage, b.utid, b.thread, b.phase, fn.function,
  sum(iif(fn.is_self, b.weight, 0)) / 1e9 AS self_s,
  sum(b.weight) / 1e9 AS total_s,
  sum(iif(fn.is_self, b.weight, 0)) * 1.0 / t.w AS self_share,
  sum(b.weight) * 1.0 / t.w AS total_share
FROM base b JOIN _atom_sample_leaf_fn fn ON fn.leaf = b.callsite_id JOIN tot t USING (utid, phase)
GROUP BY b.utid, b.phase, fn.function;

-- Where a thread waits: off-CPU samples by the function they wait in (the frame
-- under the "<off-CPU>" leaf) and the span and phase they fall in.
CREATE PERFETTO TABLE atom_wait_sites(
  upid LONG, process STRING, role STRING, stage LONG, utid LONG, thread STRING,
  waiting_in STRING, span STRING, phase STRING, wait_s DOUBLE, share_of_thread DOUBLE
) AS
WITH w AS (
  SELECT s.upid, s.process, s.role, s.stage, s.utid, s.thread, f.name AS waiting_in,
    coalesce(sp.span, '(no span)') AS span, coalesce(sp.phase, '(no span)') AS phase, s.weight
  FROM atom_sample s
  JOIN stack_profile_callsite c ON c.id = s.callsite_id
  JOIN stack_profile_callsite p ON p.id = c.parent_id
  JOIN stack_profile_frame f ON f.id = p.frame_id
  LEFT JOIN atom_sample_span sp ON sp.sample_id = s.id
  WHERE s.leaf = '<off-CPU>'
),
tot AS (SELECT utid, sum(weight) AS t FROM atom_sample GROUP BY utid)
SELECT w.upid, w.process, w.role, w.stage, w.utid, w.thread, waiting_in, span, phase,
  sum(weight) / 1e9 AS wait_s, sum(weight) * 1.0 / tot.t AS share_of_thread
FROM w JOIN tot USING (utid) GROUP BY w.utid, waiting_in, span, phase ORDER BY wait_s DESC;

-- Per (process, thread) and wait site: total share and the span it mostly waits in.
CREATE PERFETTO TABLE atom_wait_summary(
  upid LONG, process STRING, role STRING, stage LONG, utid LONG, thread STRING,
  waiting_in STRING, share_of_thread DOUBLE, top_span STRING, top_span_share DOUBLE
) AS
WITH r AS (
  SELECT *, row_number() OVER (PARTITION BY utid, waiting_in ORDER BY wait_s DESC) AS rn,
    sum(share_of_thread) OVER (PARTITION BY utid, waiting_in) AS total_share
  FROM atom_wait_sites
)
SELECT upid, process, role, stage, utid, thread, waiting_in, total_share AS share_of_thread,
  span AS top_span, share_of_thread AS top_span_share
FROM r WHERE rn = 1 ORDER BY share_of_thread DESC;

-- Per (process, thread): sampled time by leaf class (running Python, GC, off-CPU, unreadable).
CREATE PERFETTO TABLE atom_thread_states(
  upid LONG, process STRING, role STRING, stage LONG, utid LONG, thread STRING,
  sampled_s DOUBLE, running_share DOUBLE, gc_share DOUBLE, offcpu_share DOUBLE, unreadable_share DOUBLE
) AS
SELECT upid, process, role, stage, utid, thread, sum(weight) / 1e9 AS sampled_s,
  sum(iif(leaf NOT IN ('<GC>', '<off-CPU>', '<stack not readable>'), weight, 0)) * 1.0 / sum(weight) AS running_share,
  sum(iif(leaf = '<GC>', weight, 0)) * 1.0 / sum(weight) AS gc_share,
  sum(iif(leaf = '<off-CPU>', weight, 0)) * 1.0 / sum(weight) AS offcpu_share,
  sum(iif(leaf = '<stack not readable>', weight, 0)) * 1.0 / sum(weight) AS unreadable_share
FROM atom_sample GROUP BY utid ORDER BY sampled_s DESC;

-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.spans: phase spans on thread tracks (the head loop's schedule, dispatch,
-- poll, collect; a stage's recv / rpc / kv_status; a runner's step parts; a
-- pd-send write's sub-steps ...) clipped to the profiling window (clipped = 1
-- for a span that crosses its edge), with the process, node, role and PP stage
-- they ran in. Self time = the clipped duration minus its direct children's
-- (GC slices count as children, so GC is not charged to the span it
-- interrupted). cpu_ms / offcpu_ms exist only for spans that record thread
-- CPU (of the whole span): offcpu = waiting for the GIL, blocked or in the run queue.
-- flags (the attach decoder's): 'unwound' (closed at its parent's exit: an
-- exception), 'resumed' (a generator span's segment after its first yield),
-- 'clipped' (cut at the exporter's decoded range), else NULL.

INCLUDE PERFETTO MODULE atom.procs;

CREATE PERFETTO TABLE atom_span(
  id LONG, ts LONG, dur LONG, name STRING, depth LONG, parent_id LONG, parent STRING, root_id LONG, root STRING,
  utid LONG, thread STRING, tid LONG, upid LONG, process STRING, node STRING, role STRING, stage LONG,
  self_dur LONG, cpu_ms DOUBLE, offcpu_ms DOUBLE, clipped LONG, flags STRING
) AS
-- root_id: the top-level span a span runs under, the track's last depth-0 span begun at or
-- before it (slice ids follow begin order; a span's ancestors overlap the window too)
WITH s AS MATERIALIZED (
  SELECT sl.id, max(sl.ts, w.ts) AS ts, min(sl.ts + sl.dur, w.ts_end) - max(sl.ts, w.ts) AS dur,
    sl.ts < w.ts OR sl.ts + sl.dur > w.ts_end AS clipped,
    sl.name, sl.depth, sl.parent_id, tt.utid, t.name AS thread, t.tid, t.upid, sl.arg_set_id,
    max(iif(sl.depth = 0, sl.id, NULL)) OVER (PARTITION BY sl.track_id ORDER BY sl.id ROWS UNBOUNDED PRECEDING) AS root_id
  FROM slice sl
  JOIN thread_track tt ON sl.track_id = tt.id
  JOIN thread t USING (utid), atom_window w
  WHERE sl.dur >= 0 AND sl.ts < w.ts_end AND sl.ts + sl.dur >= w.ts AND (sl.dur > 0 OR sl.ts >= w.ts)
    AND sl.category IS NOT 'tp'  -- tracepoint notes (atom.tp) are not spans
),
kids AS (SELECT parent_id AS id, sum(dur) AS kid_dur FROM s WHERE parent_id IS NOT NULL GROUP BY parent_id)
SELECT s.id, s.ts, s.dur, s.name, s.depth, s.parent_id, ps.name AS parent,
  s.root_id, rs.name AS root,
  s.utid, s.thread, s.tid, s.upid,
  p.process, p.node, coalesce(p.role, '') AS role, p.stage,
  s.dur - coalesce(k.kid_dur, 0) AS self_dur,
  EXTRACT_ARG(s.arg_set_id, 'debug.cpu_ms') AS cpu_ms,
  EXTRACT_ARG(s.arg_set_id, 'debug.offcpu_ms') AS offcpu_ms,
  s.clipped,
  EXTRACT_ARG(s.arg_set_id, 'debug.flags') AS flags
FROM s
LEFT JOIN kids k USING (id)
LEFT JOIN slice ps ON ps.id = s.parent_id
LEFT JOIN slice rs ON rs.id = s.root_id
LEFT JOIN atom_process p ON p.upid = s.upid;

-- Per (process, thread, span name): calls, wall and self time as a share of the window.
CREATE PERFETTO TABLE atom_span_ledger(
  upid LONG, process STRING, node STRING, role STRING, stage LONG, utid LONG, thread STRING, name STRING,
  calls LONG, wall_share DOUBLE, self_share DOUBLE, mean_ms DOUBLE, max_ms DOUBLE, offcpu_share_of_wall DOUBLE
) AS
SELECT upid, process, node, role, stage, utid, thread, name, count(*) AS calls,
  sum(dur) * 1.0 / (SELECT dur FROM atom_window) AS wall_share,
  sum(self_dur) * 1.0 / (SELECT dur FROM atom_window) AS self_share,
  avg(dur) / 1e6 AS mean_ms,
  max(dur) / 1e6 AS max_ms,
  sum(offcpu_ms) * 1e6 / nullif(sum(CASE WHEN offcpu_ms IS NOT NULL THEN dur END), 0) AS offcpu_share_of_wall
FROM atom_span
GROUP BY utid, name
ORDER BY process, thread, self_share DESC;

-- Per (process, thread): the share of the window inside a top-level span, and not.
CREATE PERFETTO TABLE atom_span_coverage(
  upid LONG, process STRING, node STRING, role STRING, stage LONG, utid LONG, thread STRING,
  in_spans_share DOUBLE, untracked_share DOUBLE
) AS
SELECT upid, process, node, role, stage, utid, thread,
  sum(dur) * 1.0 / (SELECT dur FROM atom_window) AS in_spans_share,
  1 - sum(dur) * 1.0 / (SELECT dur FROM atom_window) AS untracked_share
FROM atom_span WHERE depth = 0 GROUP BY utid;

-- Per process: the hook's catalog targets it could not arm (the exporter's 'sysprof.span targets'
-- instant from each drain header). absent = not found in a module the process imported: the catalog
-- does not match this ATOM build (that time stays in the parent span's self time); optional = the
-- same for a target flagged "opt"; unused = in a module the process never imported (a path this
-- deployment does not run); unclassified = an older hook's entry; refused = found, not armable.
CREATE PERFETTO TABLE atom_span_targets(
  process STRING, role STRING, targets LONG, absent LONG, absent_names STRING, optional LONG,
  optional_names STRING, unused LONG, unused_names STRING, unclassified LONG, unclassified_names STRING,
  refused LONG, refused_names STRING
) AS
SELECT EXTRACT_ARG(arg_set_id, 'debug.process') AS process, EXTRACT_ARG(arg_set_id, 'debug.role') AS role,
  EXTRACT_ARG(arg_set_id, 'debug.targets') AS targets,
  EXTRACT_ARG(arg_set_id, 'debug.absent') AS absent, EXTRACT_ARG(arg_set_id, 'debug.absent_names') AS absent_names,
  EXTRACT_ARG(arg_set_id, 'debug.optional') AS optional, EXTRACT_ARG(arg_set_id, 'debug.optional_names') AS optional_names,
  EXTRACT_ARG(arg_set_id, 'debug.unused') AS unused, EXTRACT_ARG(arg_set_id, 'debug.unused_names') AS unused_names,
  EXTRACT_ARG(arg_set_id, 'debug.unclassified') AS unclassified,
  EXTRACT_ARG(arg_set_id, 'debug.unclassified_names') AS unclassified_names,
  EXTRACT_ARG(arg_set_id, 'debug.refused') AS refused, EXTRACT_ARG(arg_set_id, 'debug.refused_names') AS refused_names
FROM slice WHERE name = 'sysprof.span targets';

-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.base: names and windows every other module builds on.
-- Process names are "<node> · <role>" (node = "<role tag>-<host>": "P-<host>", "D0-<host>", ...). A server's own
-- processes (its decode engine metrics) on a node that runs several servers are "<node>/<server> · <role>".

-- The profiling window: the one slice named 'profiling window'.
CREATE PERFETTO TABLE atom_window(ts LONG, dur LONG, ts_end LONG) AS
SELECT ts, dur, ts + dur AS ts_end FROM slice WHERE name = 'profiling window' LIMIT 1;

-- Process-scoped counters, time-weighted: each sample holds until the next one
-- on its track (the importer writes a 0 where a process drops below the
-- sampler's floor, so gaps hold 0). Intervals are clipped to the window.
CREATE PERFETTO TABLE atom_proc_counter_iv(
  track_id LONG, track STRING, process STRING, node STRING, role STRING,
  ts LONG, dur LONG, value DOUBLE
) AS
WITH iv AS (
  SELECT c.track_id, t.name AS track, p.name AS process, c.ts, c.value,
    LEAD(c.ts) OVER (PARTITION BY c.track_id ORDER BY c.ts) AS ts_next
  FROM counter c
  JOIN process_counter_track t ON c.track_id = t.id
  JOIN process p USING (upid)
)
SELECT track_id, track, process,
  CASE WHEN instr(process, ' · ') > 0 THEN substr(process, 1, instr(process, ' · ') - 1) ELSE '' END AS node,
  CASE WHEN instr(process, ' · ') > 0 THEN substr(process, instr(process, ' · ') + 3) ELSE process END AS role,
  max(iv.ts, w.ts) AS ts,
  min(coalesce(iv.ts_next, w.ts_end), w.ts_end) - max(iv.ts, w.ts) AS dur,
  value
FROM iv, atom_window w
WHERE iv.ts < w.ts_end AND coalesce(iv.ts_next, w.ts_end) > w.ts;

-- Time-weighted mean of every process counter over the window.
CREATE PERFETTO TABLE atom_proc_counter_mean(
  process STRING, node STRING, role STRING, track STRING, mean DOUBLE, covered_s DOUBLE
) AS
SELECT process, node, role, track,
  sum(value * dur) / sum(dur) AS mean,
  sum(dur) / 1e9 AS covered_s
FROM atom_proc_counter_iv
WHERE dur > 0
GROUP BY process, track;

-- What the exporter could not read whole (a drain file, MOJO or CSV cut by a
-- SIGKILLed teardown or a full disk, or a process whose export failed): one
-- row per problem; the trace holds what was readable.
CREATE PERFETTO TABLE atom_export_problem(process STRING, file STRING, problem STRING, path STRING) AS
SELECT EXTRACT_ARG(arg_set_id, 'debug.process') AS process,
  EXTRACT_ARG(arg_set_id, 'debug.file') AS file,
  EXTRACT_ARG(arg_set_id, 'debug.problem') AS problem,
  EXTRACT_ARG(arg_set_id, 'debug.path') AS path
FROM slice WHERE name = 'sysprof.export problem';

-- What the trace measured and what it could not (the importer's 'atom.coverage' instants, coverage.py): one row
-- per input family and scope, its exact status text ('present' or the vocabulary's 'not measured: ...' /
-- 'not applicable: ...') and key (M-PR, M-SCR, ...; '' when present). A trace without them has no rows.
CREATE PERFETTO TABLE atom_coverage(family STRING, scope STRING, status STRING, key STRING, measured LONG) AS
SELECT EXTRACT_ARG(arg_set_id, 'debug.family') AS family,
  coalesce(EXTRACT_ARG(arg_set_id, 'debug.scope'), '') AS scope,
  EXTRACT_ARG(arg_set_id, 'debug.status') AS status,
  coalesce(EXTRACT_ARG(arg_set_id, 'debug.key'), '') AS key,
  coalesce(EXTRACT_ARG(arg_set_id, 'debug.measured'), 0) AS measured
FROM slice WHERE name = 'atom.coverage';

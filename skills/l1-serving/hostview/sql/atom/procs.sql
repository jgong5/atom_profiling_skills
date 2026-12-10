-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.procs: who each process is, the one reader of the exporter's process
-- labels. Names are "<node> · <label>"; the exporter writes process labels
-- "key=value" (args chrome.process_label[i]): node, role (a row of the
-- catalog's ROLES, runtime/atom_sysprof_catalog.py), title, pid (the
-- collector's pid: the server container's; the host_pid label has the host's
-- when the importer's table joined one), stage, rank. A process with no role
-- label (a node's counters, a group lane) has role ''.

INCLUDE PERFETTO MODULE atom.base;

CREATE PERFETTO TABLE atom_process(
  upid LONG, pid LONG, process STRING, node STRING, label STRING, role STRING,
  stage LONG, rank LONG, real_pid LONG, title STRING
) AS
WITH kv AS (
  SELECT p.upid,
    max(CASE WHEN a.display_value GLOB 'role=*' THEN substr(a.display_value, 6) END) AS role,
    max(CASE WHEN a.display_value GLOB 'stage=*' THEN CAST(substr(a.display_value, 7) AS INT) END) AS stage,
    max(CASE WHEN a.display_value GLOB 'rank=*' THEN CAST(substr(a.display_value, 6) AS INT) END) AS rank,
    max(CASE WHEN a.display_value GLOB 'pid=*' THEN CAST(substr(a.display_value, 5) AS INT) END) AS real_pid,
    max(CASE WHEN a.display_value GLOB 'title=*' THEN substr(a.display_value, 7) END) AS title
  FROM process p JOIN args a ON a.arg_set_id = p.arg_set_id
  WHERE a.key GLOB 'chrome.process_label*'
  GROUP BY p.upid
)
SELECT p.upid, p.pid, p.name AS process,
  CASE WHEN instr(p.name, ' · ') > 0 THEN substr(p.name, 1, instr(p.name, ' · ') - 1) ELSE '' END AS node,
  CASE WHEN instr(p.name, ' · ') > 0 THEN substr(p.name, instr(p.name, ' · ') + 3) ELSE p.name END AS label,
  coalesce(kv.role, '') AS role,
  kv.stage,
  kv.rank, coalesce(kv.real_pid, p.pid) AS real_pid, kv.title
FROM process p LEFT JOIN kv USING (upid)
WHERE p.name IS NOT NULL;

-- Per thread of every process (thread-scoped 'cpu cores' counters, /proc ticks):
-- time-weighted mean cores over the window, and the share of the window the
-- thread ran at >= 0.95 of a core (a saturated loop thread). tid is the trace
-- tid; real_tid drops the exporter's node namespace (the low 22 bits).
CREATE PERFETTO TABLE atom_thread_cpu_proc(
  upid LONG, process STRING, node STRING, role STRING, stage LONG,
  utid LONG, thread STRING, tid LONG, real_tid LONG, cores_mean DOUBLE, sat_share DOUBLE
) AS
WITH iv AS (
  SELECT tr.utid, c.ts, c.value, LEAD(c.ts) OVER (PARTITION BY c.track_id ORDER BY c.ts) AS ts_next
  FROM counter c JOIN thread_counter_track tr ON c.track_id = tr.id AND tr.name = 'cpu cores'
),
cl AS (
  SELECT utid, value, min(coalesce(ts_next, w.ts_end), w.ts_end) - max(iv.ts, w.ts) AS dur
  FROM iv, atom_window w
  WHERE iv.ts < w.ts_end AND coalesce(iv.ts_next, w.ts_end) > w.ts
)
SELECT t.upid, p.process, p.node, p.role, p.stage, t.utid, t.name AS thread, t.tid, t.tid & 4194303 AS real_tid,
  sum(cl.value * cl.dur) * 1.0 / (SELECT dur FROM atom_window) AS cores_mean,
  sum(iif(cl.value >= 0.95, cl.dur, 0)) * 1.0 / (SELECT dur FROM atom_window) AS sat_share
FROM cl JOIN thread t USING (utid) LEFT JOIN atom_process p USING (upid)
WHERE cl.dur > 0
GROUP BY t.utid
ORDER BY cores_mean DESC;

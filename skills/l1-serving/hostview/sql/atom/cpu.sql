-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.cpu: CPU and run-queue per process and per node (1 Hz /proc samples).

INCLUDE PERFETTO MODULE atom.base;

-- Per process: time-weighted mean cores, share of the window at >= 0.95 of a
-- core (a single-threaded loop that is saturated), mean run-queue wait.
CREATE PERFETTO TABLE atom_proc_cpu(
  process STRING, node STRING, role STRING,
  cores_mean DOUBLE, sat_share DOUBLE, runq_ms_per_s DOUBLE, threads_max LONG
) AS
SELECT c.process, c.node, c.role,
  sum(c.value * c.dur) / sum(c.dur) AS cores_mean,
  sum(CASE WHEN c.value >= 0.95 THEN c.dur ELSE 0 END) * 1.0 / sum(c.dur) AS sat_share,
  (SELECT sum(r.value * r.dur) / sum(r.dur) FROM atom_proc_counter_iv r
     WHERE r.process = c.process AND r.track = 'run-queue wait ms/s' AND r.dur > 0) AS runq_ms_per_s,
  (SELECT CAST(max(t.value) AS INT) FROM atom_proc_counter_iv t
     WHERE t.process = c.process AND t.track = 'threads') AS threads_max
FROM atom_proc_counter_iv c
WHERE c.track = 'cpu cores' AND c.dur > 0
GROUP BY c.process;

-- Per node: mean busy cores summed over every sampled process.
CREATE PERFETTO TABLE atom_node_cpu(node STRING, cores_mean DOUBLE) AS
SELECT node, sum(cores_mean) AS cores_mean FROM atom_proc_cpu GROUP BY node;

-- Per thread (thread-scoped 'cpu cores' counters): time-weighted mean cores in the window.
CREATE PERFETTO VIEW atom_thread_cpu(thread STRING, tid LONG, cores_mean DOUBLE) AS
WITH iv AS (
  SELECT c.track_id, t.name AS thread, t.tid, c.ts, c.value,
    LEAD(c.ts) OVER (PARTITION BY c.track_id ORDER BY c.ts) AS ts_next
  FROM counter c
  JOIN thread_counter_track tr ON c.track_id = tr.id AND tr.name = 'cpu cores'
  JOIN thread t USING (utid)
),
cl AS (
  SELECT thread, tid, value,
    min(coalesce(ts_next, w.ts_end), w.ts_end) - max(iv.ts, w.ts) AS dur
  FROM iv, atom_window w
  WHERE iv.ts < w.ts_end AND coalesce(iv.ts_next, w.ts_end) > w.ts
)
SELECT thread, tid, sum(value * dur) / sum(dur) AS cores_mean FROM cl WHERE dur > 0
GROUP BY thread, tid ORDER BY cores_mean DESC;

-- The kit's CPU-layout probe's hot threads (>= 5% of a core in a 30 s probe):
-- one row per thread and probe, from the process-scoped probe tracks named
-- 'thread <comm> (<tid>)' (one slice per probe).
CREATE PERFETTO TABLE atom_probe_thread(
  process STRING, thread STRING, at_s DOUBLE, cpu_pct DOUBLE, utime_pct DOUBLE, stime_pct DOUBLE,
  runq_ms_per_s DOUBLE, state STRING, affinity STRING
) AS
SELECT p.name AS process, substr(t.name, 8) AS thread,
  (s.ts - (SELECT ts FROM atom_window)) / 1e9 AS at_s,
  EXTRACT_ARG(s.arg_set_id, 'debug.cpu_pct') AS cpu_pct,
  EXTRACT_ARG(s.arg_set_id, 'debug.utime_pct') AS utime_pct,
  EXTRACT_ARG(s.arg_set_id, 'debug.stime_pct') AS stime_pct,
  EXTRACT_ARG(s.arg_set_id, 'debug.runq_ms_per_s') AS runq_ms_per_s,
  EXTRACT_ARG(s.arg_set_id, 'debug.state') AS state,
  EXTRACT_ARG(s.arg_set_id, 'debug.affinity') AS affinity
FROM slice s JOIN process_track t ON s.track_id = t.id JOIN process p USING (upid)
WHERE t.name GLOB 'thread *' AND t.name NOT GLOB 'thread probe*'
ORDER BY cpu_pct DESC;

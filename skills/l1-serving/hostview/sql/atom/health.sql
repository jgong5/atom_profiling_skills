-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.health: did the point's GPUs run? Per GPU process its KFD-evicted time ('kfd evicted share*',
-- 'kfd sampled', 'kfd evictions'), per node the sampler's spans ('kfd sampler') and the kernel memory
-- series ('<node> · node memory (kernel)'), from the run importer.

INCLUDE PERFETTO MODULE atom.base;
INCLUDE PERFETTO MODULE atom.thresholds;

-- Per node: kfd (GPU process evictions) imported, the window seconds its sampler read any GPU
-- process ('kfd sampler' spans), and memory (kernel series) imported. A server key <node>/<server> is its node's.
CREATE PERFETTO TABLE atom_health_recorded(node STRING, kfd BOOL, kfd_sampled_s DOUBLE, window_s DOUBLE, memory BOOL) AS
WITH n AS (
  SELECT DISTINCT iif(instr(k, '/') > 0, substr(k, 1, instr(k, '/') - 1), k) AS node
  FROM (SELECT substr(name, 1, instr(name, ' · ') - 1) AS k FROM process WHERE name GLOB '[PDNS]*-* · *')
),
sp AS (
  SELECT substr(p.name, 1, instr(p.name, ' · ') - 1) AS node,
    sum(max(0, min(s.ts + s.dur, w.ts_end) - max(s.ts, w.ts))) / 1e9 AS sampled_s
  FROM slice s JOIN process_track t ON s.track_id = t.id JOIN process p USING (upid), atom_window w
  WHERE s.name = 'kfd sampler' GROUP BY 1
)
SELECT n.node,
  EXISTS (SELECT 1 FROM process p WHERE p.name = n.node || ' · kfd') AS kfd,
  coalesce(sp.sampled_s, 0.0) AS kfd_sampled_s, (SELECT dur / 1e9 FROM atom_window) AS window_s,
  EXISTS (SELECT 1 FROM process p WHERE p.name = n.node || ' · node memory (kernel)') AS memory
FROM n LEFT JOIN sp USING (node) ORDER BY n.node;

-- The window's minutes (minute 0 starts at the window; the last may be short).
CREATE PERFETTO TABLE atom_health_minute(minute LONG, ts LONG, ts_end LONG, utc STRING) AS
WITH RECURSIVE m(minute) AS (
  SELECT 0
  UNION ALL
  SELECT minute + 1 FROM m, atom_window w WHERE w.ts + (minute + 1) * 60000000000 < w.ts_end
)
SELECT m.minute, w.ts + m.minute * 60000000000 AS ts,
  min(w.ts + (m.minute + 1) * 60000000000, w.ts_end) AS ts_end,
  strftime('%H:%M:%S', (w.ts + m.minute * 60000000000) / 1000000000, 'unixepoch') AS utc
FROM m, atom_window w;

-- Every GPU process's eviction track: its node, shown name and host pid.
CREATE PERFETTO TABLE _atom_health_ev_track(track_id LONG, node STRING, process STRING, pid LONG) AS
WITH t AS (
  SELECT t.id AS track_id, t.name AS track, p.name AS pname, p.arg_set_id
  FROM process_counter_track t JOIN process p USING (upid)
  WHERE t.name = 'kfd evicted share' OR t.name GLOB 'kfd evicted share · *'
)
SELECT track_id, substr(pname, 1, instr(pname, ' · ') - 1) AS node,
  iif(track = 'kfd evicted share', pname,
      substr(pname, 1, instr(pname, ' · ') + 2) || substr(substr(track, 21), instr(substr(track, 21), ' ') + 1)) AS process,
  iif(track = 'kfd evicted share',
      (SELECT CAST(substr(a.display_value, 10) AS INT) FROM args a
       WHERE a.arg_set_id = t.arg_set_id AND a.display_value GLOB 'host_pid=*'),
      CAST(substr(substr(track, 21), 1, instr(substr(track, 21), ' ') - 1) AS INT)) AS pid
FROM t;

-- Eviction-share and node memory intervals, clipped to the window.
CREATE PERFETTO TABLE _atom_health_iv(track_id LONG, kind STRING, node STRING, series STRING, ts LONG, dur LONG, value DOUBLE) AS
SELECT i.track_id, 'kfd' AS kind, i.node, 'kfd evicted share' AS series, i.ts, i.dur, i.value
FROM atom_proc_counter_iv i JOIN _atom_health_ev_track USING (track_id) WHERE i.dur > 0
UNION ALL
SELECT track_id, 'memory', node, track, ts, dur, value
FROM atom_proc_counter_iv WHERE role = 'node memory (kernel)' AND dur > 0;

-- Per track and window minute: time-weighted mean and max. An interval inside one minute
-- goes straight to it; the few that cross a minute edge are split at the edges.
CREATE PERFETTO TABLE _atom_health_minute_iv(track_id LONG, minute LONG, mean DOUBLE, max DOUBLE) AS
WITH r AS (
  SELECT i.track_id, i.ts, i.ts + i.dur AS te, i.value,
    (i.ts - w.ts) / 60000000000 AS m0, (i.ts + i.dur - 1 - w.ts) / 60000000000 AS m1
  FROM _atom_health_iv i, atom_window w
),
x AS (
  SELECT track_id, m0 AS minute, value, te - ts AS d FROM r WHERE m0 = m1
  UNION ALL
  SELECT r.track_id, m.minute, r.value, min(r.te, m.ts_end) - max(r.ts, m.ts) AS d
  FROM r JOIN atom_health_minute m ON m.minute BETWEEN r.m0 AND r.m1 WHERE r.m0 < r.m1
)
SELECT track_id, minute, sum(value * d) / sum(d) AS mean, max(value) AS max
FROM x WHERE d > 0 GROUP BY track_id, minute;

-- Per GPU process: seconds evicted in the window, their share of the window and of the time
-- sampled ('kfd sampled' spans), the peak minute, the first window minute above the
-- kfd_evicted_share row, and the
-- onset of its eviction run (before the window too). An eviction is credited when it ends.
CREATE PERFETTO TABLE atom_health_eviction(
  node STRING, process STRING, pid LONG, evicted_s DOUBLE, window_s DOUBLE, share DOUBLE, sampled_s DOUBLE,
  sampled_share DOUBLE, peak_minute_share DOUBLE, first_minute LONG, first_minute_utc STRING,
  onset_epoch DOUBLE, onset_utc STRING, onset_before_window BOOL
) AS
WITH e AS (
  SELECT track_id, sum(value * dur) / 1e9 AS evicted_s FROM _atom_health_iv WHERE kind = 'kfd' GROUP BY track_id
),
mm AS (
  SELECT track_id, max(mean) AS peak, min(iif(mean > atom_th('kfd_evicted_share'), minute, NULL)) AS first_minute
  FROM _atom_health_minute_iv GROUP BY track_id
),
ps AS (
  SELECT substr(p.name, 1, instr(p.name, ' · ') - 1) AS node, EXTRACT_ARG(s.arg_set_id, 'debug.pid') AS ev_pid,
    s.name AS kind, s.ts, s.dur, s.arg_set_id
  FROM slice s JOIN process_track t ON s.track_id = t.id JOIN process p USING (upid)
  WHERE s.name IN ('kfd sampled', 'kfd evictions')
),
sm AS (
  SELECT ps.node, ps.ev_pid, sum(max(0, min(ps.ts + ps.dur, w.ts_end) - max(ps.ts, w.ts))) / 1e9 AS sampled_s
  FROM ps, atom_window w WHERE ps.kind = 'kfd sampled' GROUP BY ps.node, ps.ev_pid
),
st AS (
  SELECT ps.node, ps.ev_pid, min(EXTRACT_ARG(ps.arg_set_id, 'debug.onset_epoch')) AS onset
  FROM ps, atom_window w WHERE ps.kind = 'kfd evictions' AND ps.ts < w.ts_end AND ps.ts + ps.dur > w.ts
  GROUP BY ps.node, ps.ev_pid
)
SELECT k.node, k.process, k.pid, coalesce(e.evicted_s, 0.0) AS evicted_s, w.dur / 1e9 AS window_s,
  coalesce(e.evicted_s, 0.0) / (w.dur / 1e9) AS share, coalesce(sm.sampled_s, 0.0) AS sampled_s,
  coalesce(e.evicted_s, 0.0) / nullif(sm.sampled_s, 0) AS sampled_share,
  mm.peak AS peak_minute_share, mm.first_minute,
  (SELECT utc FROM atom_health_minute h WHERE h.minute = mm.first_minute) AS first_minute_utc,
  st.onset AS onset_epoch, strftime('%H:%M', CAST(st.onset AS INT), 'unixepoch') AS onset_utc,
  (st.onset + 60) * 1e9 <= w.ts AS onset_before_window
FROM _atom_health_ev_track k JOIN atom_window w
LEFT JOIN e USING (track_id) LEFT JOIN mm USING (track_id)
LEFT JOIN sm ON sm.node = k.node AND sm.ev_pid = k.pid
LEFT JOIN st ON st.node = k.node AND st.ev_pid = k.pid
ORDER BY share DESC, k.node, k.process;

-- Per GPU process with any eviction in the window: its share per window minute.
CREATE PERFETTO TABLE atom_health_eviction_minute(node STRING, process STRING, pid LONG, minute LONG, utc STRING, share DOUBLE) AS
SELECT k.node, k.process, k.pid, m.minute, h.utc, m.mean AS share
FROM _atom_health_minute_iv m JOIN _atom_health_ev_track k USING (track_id) JOIN atom_health_minute h USING (minute)
WHERE k.track_id IN (SELECT track_id FROM _atom_health_iv WHERE kind = 'kfd' AND value > 0)
ORDER BY k.node, k.process, m.minute;

-- Per node and memory series: window mean, min, max and the highest minute mean.
CREATE PERFETTO TABLE atom_health_node(node STRING, series STRING, mean DOUBLE, min DOUBLE, max DOUBLE, peak_minute DOUBLE, covered_s DOUBLE) AS
SELECT i.node, i.series, sum(i.value * i.dur) / sum(i.dur) AS mean, min(i.value) AS min, max(i.value) AS max,
  (SELECT max(m.mean) FROM _atom_health_minute_iv m WHERE m.track_id = i.track_id) AS peak_minute,
  sum(i.dur) / 1e9 AS covered_s
FROM _atom_health_iv i WHERE i.kind = 'memory' GROUP BY i.track_id ORDER BY i.node, i.series;

-- Per node, memory series and window minute: mean and max.
CREATE PERFETTO TABLE atom_health_node_minute(node STRING, series STRING, minute LONG, utc STRING, mean DOUBLE, max DOUBLE) AS
SELECT t.node, t.series, m.minute, h.utc, m.mean, m.max
FROM _atom_health_minute_iv m
JOIN (SELECT DISTINCT track_id, node, series FROM _atom_health_iv WHERE kind = 'memory') t USING (track_id)
JOIN atom_health_minute h USING (minute)
ORDER BY t.node, t.series, m.minute;

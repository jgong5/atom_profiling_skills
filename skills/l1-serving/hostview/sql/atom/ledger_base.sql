-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.ledger_base: export-run's aggregate tracks (see atom.ledger), their windows and minutes, and the sums as
-- macros over a set of tracks: atom.ledger runs them on every track, atom.headreplay on one thread's.

CREATE PERFETTO TABLE atom_full_window(ts LONG, dur LONG, ts_end LONG, bin_ns LONG) AS
SELECT ts, dur, ts + dur AS ts_end,
  coalesce(EXTRACT_ARG(arg_set_id, 'debug.bin_ns'), 1000000000) AS bin_ns
FROM slice WHERE name = 'full window' LIMIT 1;

CREATE PERFETTO TABLE atom_detail_window(id LONG, ts LONG, dur LONG, ts_end LONG) AS
SELECT row_number() OVER (ORDER BY ts) AS id, ts, dur, ts + dur AS ts_end
FROM slice WHERE name = 'detail window';

-- One row per thread-scoped aggregate track, its name parsed.
CREATE PERFETTO TABLE atom_agg_track(
  track_id LONG, upid LONG, utid LONG, thread STRING, pool LONG, members LONG,
  metric STRING, path STRING, parent STRING, name STRING, resumed LONG
) AS
WITH t AS (
  SELECT ct.id AS track_id, ct.utid, th.upid, th.name AS thread,
    substr(ct.name, 5, instr(ct.name, ' · ') - 5) AS metric,
    substr(ct.name, instr(ct.name, ' · ') + 3) AS path
  FROM thread_counter_track ct JOIN thread th USING (utid)
  WHERE ct.name GLOB 'agg * · *'
),
p AS (
  SELECT *, path GLOB '* (resumed)' AS resumed,
    iif(path GLOB '* (resumed)', substr(path, 1, length(path) - 10), path) AS bare
  FROM t
)
SELECT track_id, upid, utid, thread,
  thread GLOB 'pool[[]*] *' AS pool,
  iif(thread GLOB 'pool[[]*] *', CAST(substr(thread, 6, instr(thread, ']') - 6) AS INT), 1) AS members,
  metric, path,
  iif(instr(bare, ' > ') > 0, substr(bare, 1, instr(bare, ' > ') - 1), '') AS parent,
  iif(instr(bare, ' > ') > 0, substr(bare, instr(bare, ' > ') + 3), bare) AS name,
  resumed
FROM p;

-- Thread pools: the member threads' names match glob.
CREATE PERFETTO TABLE atom_agg_pool(upid LONG, utid LONG, thread STRING, glob STRING, members LONG) AS
SELECT DISTINCT upid, utid, thread, substr(thread, instr(thread, '] ') + 2) AS glob, members
FROM atom_agg_track WHERE pool;

-- The full window's minutes (minute 0 starts at the full window; the last may be short).
CREATE PERFETTO TABLE atom_full_minute(minute LONG, ts LONG, ts_end LONG, dur LONG) AS
WITH RECURSIVE m(minute) AS (
  SELECT 0
  UNION ALL
  SELECT minute + 1 FROM m, atom_full_window w WHERE w.ts + (minute + 1) * 60000000000 < w.ts_end
)
SELECT m.minute, w.ts + m.minute * 60000000000 AS ts,
  min(w.ts + (m.minute + 1) * 60000000000, w.ts_end) AS ts_end,
  min(w.ts + (m.minute + 1) * 60000000000, w.ts_end) - (w.ts + m.minute * 60000000000) AS dur
FROM m, atom_full_window w;

-- Each nonzero sample of the given tracks (a table of track_id): value per bin over [ts, ts_end), a whole
-- number of bins.
CREATE PERFETTO MACRO _atom_agg_iv_of(tracks TableOrSubquery) RETURNS TableOrSubquery AS
(
  SELECT track_id, ts, coalesce(ts_next, ts) AS ts_end, value FROM (
    SELECT c.track_id, c.ts, LEAD(c.ts) OVER (PARTITION BY c.track_id ORDER BY c.ts) AS ts_next,
      CAST(c.value AS INT) AS value
    FROM counter c
    WHERE c.track_id IN (SELECT track_id FROM $tracks)
  ) WHERE value != 0
);

-- Per minute of the full window and track: the sum of the samples in iv (_atom_agg_iv_of's columns). A
-- sample inside one minute goes straight to it; the few that cross a minute edge are split at the edges.
CREATE PERFETTO MACRO _atom_agg_minute_of(iv TableOrSubquery) RETURNS TableOrSubquery AS
(
  SELECT minute, track_id, sum(v) AS v FROM (
    SELECT m0 AS minute, track_id, value * ((ts_end - ts) / bin_ns) AS v FROM (
      SELECT a.track_id, max(a.ts, w.ts) AS ts, min(a.ts_end, w.ts_end) AS ts_end, a.value, w.bin_ns,
        (max(a.ts, w.ts) - w.ts) / 60000000000 AS m0, (min(a.ts_end, w.ts_end) - 1 - w.ts) / 60000000000 AS m1
      FROM $iv a, atom_full_window w
      WHERE a.ts < w.ts_end AND a.ts_end > w.ts
    ) WHERE m0 = m1
    UNION ALL
    SELECT m.minute, r.track_id, r.value * ((min(r.ts_end, m.ts_end) - max(r.ts, m.ts)) / r.bin_ns) AS v FROM (
      SELECT a.track_id, max(a.ts, w.ts) AS ts, min(a.ts_end, w.ts_end) AS ts_end, a.value, w.bin_ns,
        (max(a.ts, w.ts) - w.ts) / 60000000000 AS m0, (min(a.ts_end, w.ts_end) - 1 - w.ts) / 60000000000 AS m1
      FROM $iv a, atom_full_window w
      WHERE a.ts < w.ts_end AND a.ts_end > w.ts
    ) r JOIN atom_full_minute m ON m.minute BETWEEN r.m0 AND r.m1
    WHERE r.m0 != r.m1
  )
  GROUP BY minute, track_id
);

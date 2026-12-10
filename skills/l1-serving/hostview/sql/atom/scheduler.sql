-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.scheduler: producer queues, admission gates and deferred frees
-- (engine metrics). Admission stops are counted per scheduling pass: a gate
-- that is closed briefly but polled often ranks high there. Rank gates by
-- closed TIME (atom_admission_gates.closed_share), which kits that keep the
-- gate seconds in their scrape whitelist provide (older runs do not).

INCLUDE PERFETTO MODULE atom.base;

CREATE PERFETTO TABLE atom_producer_queues(track STRING, mean DOUBLE) AS
SELECT track, mean FROM atom_proc_counter_mean
WHERE role = 'scheduler (engine metrics)' AND track NOT GLOB 'admission *' AND track NOT GLOB 'deferred free held *'
ORDER BY track;

CREATE PERFETTO TABLE atom_admission_stops(gate STRING, stops_per_s DOUBLE, share_of_stops DOUBLE) AS
WITH g AS (
  SELECT substr(track, length('admission stops/s gate=') + 1,
                instr(track, ' (') - length('admission stops/s gate=') - 1) AS gate, mean
  FROM atom_proc_counter_mean
  WHERE role = 'scheduler (engine metrics)' AND track GLOB 'admission stops/s gate=*'
)
SELECT gate, mean AS stops_per_s, mean / (SELECT sum(mean) FROM g) AS share_of_stops
FROM g ORDER BY mean DESC;

-- Admission gates: closed time (time-weighted; gates closed together each
-- count, so shares can sum past 1) beside stops counted per scheduling pass.
-- Ranked by closed_share when present (NULL on older runs), else by stops.
CREATE PERFETTO TABLE atom_admission_gates(
  gate STRING, closed_share DOUBLE, stops_per_s DOUBLE, share_of_stops DOUBLE
) AS
WITH c AS (
  SELECT substr(track, length('admission gate closed share gate=') + 1) AS gate, mean AS closed_share
  FROM atom_proc_counter_mean
  WHERE role = 'scheduler (engine metrics)' AND track GLOB 'admission gate closed share gate=*'
),
s AS (SELECT gate, stops_per_s, share_of_stops FROM atom_admission_stops),
g AS (SELECT gate FROM c UNION SELECT gate FROM s)
SELECT g.gate, c.closed_share, s.stops_per_s, s.share_of_stops
FROM g LEFT JOIN c USING (gate) LEFT JOIN s USING (gate)
ORDER BY coalesce(c.closed_share, -1) DESC, s.stops_per_s DESC;

-- Finished requests still holding blocks, mean held by the connector leg
-- holding them (send = P/D send, save = offload, send_save = both).
CREATE PERFETTO TABLE atom_deferred_free_legs(leg STRING, mean_held DOUBLE, share DOUBLE) AS
WITH l AS (
  SELECT substr(track, length('deferred free held leg=') + 1) AS leg, mean
  FROM atom_proc_counter_mean
  WHERE role = 'scheduler (engine metrics)' AND track GLOB 'deferred free held leg=*'
)
SELECT leg, mean AS mean_held, mean / (SELECT sum(mean) FROM l) AS share FROM l ORDER BY mean DESC;

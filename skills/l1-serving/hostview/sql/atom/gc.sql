-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.gc: GC pauses per engine process, from two sources kept apart (source):
-- 'engine metrics' = the engine's own atom:gc_pause_seconds in the scrape (on the
-- OS process when the importer matched it, else on "<engine label> (GC metrics)"),
-- whole window; 'spans' = sysprof's gc.gen<N> slices of an armed process
-- (atom_proc_gc_span), the profiling window only (a detail cut when the export has
-- one) and armed roles only, pd-send included. The two are never summed: the
-- engine metric arrives with ROCm/ATOM#4369, the spans with the hook.

INCLUDE PERFETTO MODULE atom.base;
INCLUDE PERFETTO MODULE atom.stages;

CREATE PERFETTO TABLE atom_gc_pause(
  process STRING, node STRING, role STRING, share DOUBLE,
  gen0_ms_per_s DOUBLE, gen1_ms_per_s DOUBLE, gen2_ms_per_s DOUBLE,
  gen0_per_s DOUBLE, gen1_per_s DOUBLE, gen2_per_s DOUBLE, source STRING
) AS
SELECT process, node, role,
  max(iif(track = 'gc pause share', mean, NULL)) AS share,
  max(iif(track = 'gc pause ms/s gen0', mean, NULL)) AS gen0_ms_per_s,
  max(iif(track = 'gc pause ms/s gen1', mean, NULL)) AS gen1_ms_per_s,
  max(iif(track = 'gc pause ms/s gen2', mean, NULL)) AS gen2_ms_per_s,
  max(iif(track = 'gc collections/s gen0', mean, NULL)) AS gen0_per_s,
  max(iif(track = 'gc collections/s gen1', mean, NULL)) AS gen1_per_s,
  max(iif(track = 'gc collections/s gen2', mean, NULL)) AS gen2_per_s,
  'engine metrics' AS source
FROM atom_proc_counter_mean WHERE track GLOB 'gc *'
GROUP BY process
UNION ALL
SELECT g.process, p.node, p.label AS role, g.gc AS share,
  1e3 * g.gen0_s / w.s AS gen0_ms_per_s, 1e3 * g.gen1_s / w.s AS gen1_ms_per_s, 1e3 * g.gen2_s / w.s AS gen2_ms_per_s,
  g.gen0_n / w.s AS gen0_per_s, g.gen1_n / w.s AS gen1_per_s, g.gen2_n / w.s AS gen2_per_s,
  'spans' AS source
FROM atom_proc_gc_span g JOIN atom_process p USING (upid), (SELECT dur / 1e9 AS s FROM atom_window) w
WHERE g.process IS NOT NULL
ORDER BY share DESC;

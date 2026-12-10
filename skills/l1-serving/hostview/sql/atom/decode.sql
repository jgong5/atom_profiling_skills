-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.decode: decode engines (engine metrics, ~10 s samples), by ratios of
-- window means: forward_ms = GPU forward share / forwards per s (TP rank 0),
-- batch = rows per s / batches per s, pd_transfer_s = transfers in flight /
-- transfers per s (Little). The mean of 10 s ratios is biased high (one run:
-- forward above wall); traces from kits without the rate tracks fall back to it.
-- wall ms/step = 1000 / steps per s. forward is the target forward only: with
-- speculative decoding the draft and verify GPU time is in the gap, so the gap
-- is an upper bound on host time, not host time. steps_source names a stand-in
-- for atom:forward_steps_total when the importer used one (its process label
-- decode_steps=...): decode batches on dp_rank 0; NULL for the engine counter.

INCLUDE PERFETTO MODULE atom.base;

CREATE PERFETTO TABLE atom_decode(
  node STRING, steps_per_s DOUBLE, wall_ms DOUBLE, forward_ms DOUBLE, gap_ms_upper DOUBLE,
  batch DOUBLE, running DOUBLE, kv_usage DOUBLE, pd_transfer_s DOUBLE, pd_transfers_per_s DOUBLE,
  pd_transfers_in_flight DOUBLE, means STRING, steps_source STRING
) AS
WITH m AS (SELECT node, track, mean FROM atom_proc_counter_mean WHERE role = 'decode engine (engine metrics)'),
v AS (
  SELECT node,
    max(iif(track = 'decode steps/s', mean, NULL)) AS steps_per_s,
    1000.0 * max(iif(track = 'gpu forward share (tp_rank 0)', mean, NULL))
      / max(iif(track = 'gpu forwards/s (tp_rank 0)', mean, NULL)) AS fwd_ratio,
    max(iif(track = 'gpu forward ms/step (tp_rank 0)', mean, NULL)) AS fwd_old,
    max(iif(track = 'decode batch rows/s (dp_rank 0)', mean, NULL))
      / max(iif(track = 'decode batches/s (dp_rank 0)', mean, NULL)) AS batch_ratio,
    max(iif(track = 'decode batch (mean, dp_rank 0)', mean, NULL)) AS batch_old,
    max(iif(track = 'requests running', mean, NULL)) AS running,
    max(iif(track = 'kv_cache_usage_ratio', mean, NULL)) AS kv_usage,
    max(iif(track = 'P->D kv transfers in flight', mean, NULL)) AS in_flight,
    max(iif(track = 'P->D kv transfers/s', mean, NULL)) AS per_s,
    max(iif(track = 'P->D kv transfer s (mean)', mean, NULL)) AS xfer_old
  FROM m GROUP BY node
)
SELECT node, steps_per_s, 1000.0 / steps_per_s AS wall_ms,
  coalesce(fwd_ratio, fwd_old) AS forward_ms,
  1000.0 / steps_per_s - coalesce(fwd_ratio, fwd_old) AS gap_ms_upper,
  coalesce(batch_ratio, batch_old) AS batch, running, kv_usage,
  coalesce(in_flight / per_s, xfer_old) AS pd_transfer_s, per_s AS pd_transfers_per_s,
  in_flight AS pd_transfers_in_flight,
  CASE WHEN fwd_ratio IS NOT NULL THEN 'ratio of means' WHEN fwd_old IS NOT NULL THEN 'mean of 10 s ratios (older import)'
       ELSE 'forward not measured (no atom:gpu_forward_seconds: device timer off)' END AS means,
  (SELECT substr(a.display_value, length('decode_steps=') + 1)
   FROM process p JOIN args a ON a.arg_set_id = p.arg_set_id
   WHERE p.name = v.node || ' · decode engine (engine metrics)' AND a.key GLOB 'chrome.process_label*'
     AND a.display_value GLOB 'decode_steps=*' LIMIT 1) AS steps_source
FROM v ORDER BY node;

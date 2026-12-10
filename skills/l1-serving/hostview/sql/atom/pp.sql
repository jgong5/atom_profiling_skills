-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.pp: PP stage parts and pd-send phases (engine metrics, ~10 s samples).
-- Device parts (compute, upstream wait) and host parts overlap in time: the
-- host prepares the next batch while the device runs, so they are separate
-- ledgers. "busy" = compute + upstream wait, which is NOT compute. Without the
-- pp-stage family (atom:pp_stage_*, ROCm/ATOM#4369) a stage may
-- carry only the device timer's busy share (busy_upper: an upper bound of compute,
-- compute / upstream_wait / idle NULL). pd-send ms/send mixes ok and failed sends.

INCLUDE PERFETTO MODULE atom.base;

CREATE PERFETTO TABLE atom_pp_stage(
  stage LONG, compute DOUBLE, upstream_wait DOUBLE, idle DOUBLE, busy DOUBLE,
  host_prepare DOUBLE, host_launch DOUBLE, host_send DOUBLE, host_recv_wait DOUBLE,
  pd_queue_ms DOUBLE, pd_write_ms DOUBLE, pd_notify_ms DOUBLE, pd_sends_per_s DOUBLE, busy_upper DOUBLE,
  steps_per_s DOUBLE
) AS
WITH m AS (
  SELECT CAST(substr(role, length('PP stage ') + 1, instr(substr(role, length('PP stage ') + 1), ' ') - 1) AS INT) AS stage,
    track, mean
  FROM atom_proc_counter_mean WHERE role GLOB 'PP stage * (engine metrics)'
)
SELECT stage,
  max(CASE WHEN track = 'device: compute share' THEN mean END) AS compute,
  max(CASE WHEN track = 'device: upstream wait share' THEN mean END) AS upstream_wait,
  1 - max(CASE WHEN track = 'device: compute share' THEN mean END)
    - max(CASE WHEN track = 'device: upstream wait share' THEN mean END) AS idle,
  max(CASE WHEN track = 'device: compute share' THEN mean END)
    + max(CASE WHEN track = 'device: upstream wait share' THEN mean END) AS busy,
  max(CASE WHEN track = 'host: prepare share' THEN mean END) AS host_prepare,
  max(CASE WHEN track = 'host: launch share' THEN mean END) AS host_launch,
  max(CASE WHEN track = 'host: send share' THEN mean END) AS host_send,
  max(CASE WHEN track = 'host: recv wait share' THEN mean END) AS host_recv_wait,
  max(CASE WHEN track = 'pd-send queue ms/send' THEN mean END) AS pd_queue_ms,
  max(CASE WHEN track = 'pd-send write ms/send' THEN mean END) AS pd_write_ms,
  max(CASE WHEN track = 'pd-send notify ms/send' THEN mean END) AS pd_notify_ms,
  max(CASE WHEN track = 'pd-send sends/s' THEN mean END) AS pd_sends_per_s,
  coalesce(max(CASE WHEN track = 'device: compute share' THEN mean END)
             + max(CASE WHEN track = 'device: upstream wait share' THEN mean END),
           max(CASE WHEN track = 'device: busy share (compute + upstream wait)' THEN mean END)) AS busy_upper,
  max(CASE WHEN track = 'steps/s' THEN mean END) AS steps_per_s
FROM m GROUP BY stage ORDER BY stage;

-- Per PP stage: steps, GPU time per step (ratio of means: compute share /
-- steps, the kit's point.md number; the per-interval track's mean is biased),
-- and a downstream stage EngineCore loop's split of its wall time (loop_*
-- parts sum to 1; NULL on stage 0, whose loop is the head). post: after the
-- send (the last stage: drafting, sampling, outputs; on NCCL it holds the device
-- wait). reporter_out_wait is a part of loop report + held, never added to the
-- loop sum; an absent part (ack_wait on ATOM main) is NULL, not 0.
CREATE PERFETTO TABLE atom_pp_stage_loop(
  stage LONG, steps_per_s DOUBLE, gpu_ms_per_step DOUBLE,
  loop_rpc DOUBLE, loop_idle DOUBLE, loop_meta DOUBLE, loop_kv DOUBLE, loop_report DOUBLE,
  loop_util DOUBLE, loop_held DOUBLE, loop_connector DOUBLE, loop_sum DOUBLE,
  host_post DOUBLE, reporter_out_wait DOUBLE, reporter_ack_wait DOUBLE
) AS
WITH m AS (
  SELECT CAST(substr(role, length('PP stage ') + 1, instr(substr(role, length('PP stage ') + 1), ' ') - 1) AS INT) AS stage,
    track, mean
  FROM atom_proc_counter_mean WHERE role GLOB 'PP stage * (engine metrics)'
)
SELECT stage,
  max(iif(track = 'steps/s', mean, NULL)) AS steps_per_s,
  1000 * max(iif(track = 'device: compute share', mean, NULL)) / max(iif(track = 'steps/s', mean, NULL)) AS gpu_ms_per_step,
  max(iif(track = 'loop: rpc share', mean, NULL)) AS loop_rpc,
  max(iif(track = 'loop: idle share', mean, NULL)) AS loop_idle,
  max(iif(track = 'loop: meta share', mean, NULL)) AS loop_meta,
  max(iif(track = 'loop: kv share', mean, NULL)) AS loop_kv,
  max(iif(track = 'loop: report share', mean, NULL)) AS loop_report,
  max(iif(track = 'loop: util share', mean, NULL)) AS loop_util,
  max(iif(track = 'loop: held share', mean, NULL)) AS loop_held,
  max(iif(track = 'loop: connector share', mean, NULL)) AS loop_connector,
  sum(iif(track GLOB 'loop: *', mean, NULL)) AS loop_sum,
  max(iif(track = 'host: post share', mean, NULL)) AS host_post,
  max(iif(track = 'reporter: out_wait share', mean, NULL)) AS reporter_out_wait,
  max(iif(track = 'reporter: ack_wait share', mean, NULL)) AS reporter_ack_wait
FROM m GROUP BY stage ORDER BY stage;

-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.agentx: the AgentX P/D hand-off loop (PP producer -> pd-send -> decode,
-- multi-turn agent sessions) as aligned series, a session view and a collapse
-- detector. Sources: the kit's engine counters (10 s scrape; a rate is written
-- at the end of the interval it describes and held forward, so scrape series
-- lag the client ones by up to 10 s), node NIC counters (1 s), decode
-- '[Cache Pool]' log lines (~15 s) and the aiperf request slices.
-- Series: atom_agentx_minute (60 s bins), atom_agentx_10s (10 s bins),
-- atom_agentx_series(bin_s) for any width; per decode node / PP stage:
-- atom_agentx_decode_minute, atom_agentx_pdsend_minute. Window numbers:
-- atom_agentx_summary, per PP stage atom_agentx_pdsend_stage. Sessions: atom_agentx_turn, atom_agentx_gap_buckets,
-- atom_agentx_session; slow decode nodes: atom_agentx_decode_node_gap.
-- Detector: atom_agentx_rule, atom_agentx_collapse_minute,
-- atom_agentx_collapse, atom_agentx_chain; degraded minutes: atom_agentx_degraded_minute.

INCLUDE PERFETTO MODULE atom.base;
INCLUDE PERFETTO MODULE atom.requests;
INCLUDE PERFETTO MODULE atom.stages;
INCLUDE PERFETTO MODULE atom.thresholds;
INCLUDE PERFETTO MODULE atom.tp_summary;

-- pd-send workers per sender pool: the tree's DEFAULT_SHARDED_STAGING_WORKERS
-- (kv_transfer/disaggregation/types.py) when num_worker_threads is not set. A
-- stage has one pool per (tp_rank, dp_rank) pd-send series when the engine labels
-- them (the importer's 'pd-send sender pools' track), else one: utilization is
-- over workers x pools.
CREATE PERFETTO FUNCTION atom_agentx_pd_send_workers() RETURNS LONG AS SELECT 16;

-- Every counter the hand-off series read, long form: metric key, part (stage,
-- node, gate, leg, NIC), clipped to the window (atom_proc_counter_iv).
CREATE PERFETTO TABLE _atom_ax_iv(track_id LONG, metric STRING, part STRING, ts LONG, dur LONG, value DOUBLE) AS
WITH k AS (
  SELECT i.track_id, i.ts, i.dur, i.value,
    CASE
      WHEN i.process GLOB 'client · requests*' AND i.track = 'requests in flight' THEN 'inflight'
      WHEN i.role = 'scheduler (engine metrics)' THEN CASE i.track
        WHEN 'prefill computed tok/s' THEN 'p_computed'
        WHEN 'prompt tokens/s (incl. cached)' THEN 'p_prompt'
        WHEN 'prefix hit HBM tok/s' THEN 'p_hbm'
        WHEN 'prefix hit Store tok/s' THEN 'p_store'
        WHEN 'requests finished/s' THEN 'p_finished'
        WHEN 'requests_waiting' THEN 'p_waiting'
        WHEN 'requests_running' THEN 'p_running'
        WHEN 'requests_deferred_free' THEN 'p_deferred_free'
        WHEN 'kv blocks held by finished requests (share)' THEN 'p_kv_held_share'
        WHEN 'request queue seconds/s' THEN 'p_queue_l'
        WHEN 'requests queued/s' THEN 'p_queued'
        ELSE CASE WHEN i.track GLOB 'admission gate closed share gate=*' THEN 'gate'
                  WHEN i.track GLOB 'deferred free held leg=*' THEN 'p_held' END END
      WHEN i.role GLOB 'PP stage * (engine metrics)' THEN CASE i.track
        WHEN 'device: compute share' THEN 'stage_compute'
        WHEN 'device: upstream wait share' THEN 'stage_upstream'
        WHEN 'pd-send queue seconds/s' THEN 'pd_queue_l'
        WHEN 'pd-send lookup seconds/s' THEN 'pd_busy_l'
        WHEN 'pd-send write seconds/s' THEN 'pd_write_l'
        WHEN 'pd-send notify seconds/s' THEN 'pd_busy_l'
        WHEN 'pd-send sends/s' THEN 'pd_sends'
        WHEN 'pd-send sender pools (tp_rank x dp_rank series)' THEN 'pd_pools' END
      WHEN i.role = 'decode engine (engine metrics)' THEN CASE i.track
        WHEN 'prompt tokens/s' THEN 'd_prompt'
        WHEN 'prefix cached tok/s' THEN 'd_cached'
        WHEN 'requests finished/s' THEN 'd_finished'
        WHEN 'requests running' THEN 'd_running'
        WHEN 'requests waiting_kv' THEN 'd_waiting_kv'
        WHEN 'decode steps/s' THEN 'd_steps'
        WHEN 'decode batch rows/s (dp_rank 0)' THEN 'd_rows'
        WHEN 'decode batches/s (dp_rank 0)' THEN 'd_batches'
        WHEN 'P->D kv transfers in flight' THEN 'd_xfer_l'
        WHEN 'P->D kv transfers/s' THEN 'd_xfers'
        WHEN 'request queue seconds/s' THEN 'd_queue_l'
        WHEN 'requests queued/s' THEN 'd_queued'
        WHEN 'prefix cache retained blocks' THEN 'd_retained'
        WHEN 'prefix cache evicted blocks/s' THEN 'd_evicted' END
      -- every NIC device of a decoding node, a decode or an aggregated server's (a host shared by several nodes
      -- keeps its NICs on the host's process)
      WHEN i.role GLOB 'node (*' AND (i.node GLOB 'D[0-9]*-*' OR i.node GLOB 'S[0-9]*-*') AND i.track GLOB '* rx GB/s'
        THEN 'd_rx'
      WHEN i.role GLOB 'node (*' AND (i.node GLOB 'D[0-9]*-*' OR i.node GLOB 'S[0-9]*-*') AND i.track GLOB '* tx GB/s'
        THEN 'd_tx'
      WHEN i.role GLOB 'node (*' AND i.node GLOB 'P-*' AND i.track GLOB '* tx GB/s' THEN 'p_tx'
      WHEN i.role = 'router (metrics)' AND i.track GLOB 'route decode/* per s' THEN 'r_decode'
      WHEN i.role = 'router (metrics)' AND i.track = 'route decode prefix match ratio sum/s' THEN 'r_match_sum'
      WHEN i.role = 'router (metrics)' AND i.track = 'route decode prefix matches/s' THEN 'r_match_n'
    END AS metric,
    CASE
      WHEN i.track GLOB 'admission gate closed share gate=*' THEN substr(i.track, length('admission gate closed share gate=') + 1)
      WHEN i.track GLOB 'deferred free held leg=*' THEN substr(i.track, length('deferred free held leg=') + 1)
      WHEN i.role GLOB 'PP stage * (engine metrics)' THEN substr(i.role, 10, instr(i.role, ' (engine') - 10)
      WHEN i.role GLOB 'router (metrics)' THEN substr(i.track, length('route decode/') + 1, length(i.track) - length('route decode/') - length(' per s'))
      ELSE i.node
    END AS part
  FROM atom_proc_counter_iv i WHERE i.dur > 0
)
SELECT track_id, metric, part, ts, dur, value FROM k WHERE metric IS NOT NULL;

-- Time-weighted mean of each metric part per bin (tracks of one part summed:
-- a node's NICs, a stage's lookup + notify). An interval crossing bins is cut
-- at the bin edges (recursive: one row per bin it touches).
CREATE PERFETTO FUNCTION _atom_ax_binned(bin_s LONG)
RETURNS TABLE(bin LONG, metric STRING, part STRING, value DOUBLE) AS
WITH RECURSIVE w AS (SELECT ts AS wts, $bin_s * 1000000000 AS bn FROM atom_window),
pairs(track_id, metric, part, ts, te, value, b1, bin) AS (
  SELECT i.track_id, i.metric, i.part, i.ts, i.ts + i.dur, i.value,
    (i.ts + i.dur - 1 - w.wts) / w.bn, (i.ts - w.wts) / w.bn
  FROM _atom_ax_iv i, w
  UNION ALL
  SELECT track_id, metric, part, ts, te, value, b1, bin + 1 FROM pairs WHERE bin < b1
),
ov AS (
  SELECT p.track_id, p.metric, p.part, p.bin, p.value,
    min(p.te, w.wts + (p.bin + 1) * w.bn) - max(p.ts, w.wts + p.bin * w.bn) AS o
  FROM pairs p, w
),
per_track AS (
  SELECT bin, metric, part, sum(value * o) / sum(o) AS v FROM ov WHERE o > 0 GROUP BY bin, track_id
)
SELECT bin, metric, part, sum(v) AS value FROM per_track GROUP BY bin, metric, part;

CREATE PERFETTO TABLE _atom_ax_bin60 AS SELECT * FROM _atom_ax_binned(60);

-- The aligned series, one row per bin of bin_s seconds from the window start.
-- Client (aiperf records): inflight = requests in service (mean), started /
-- finished per s, TTFT p50 / p90 and mean latency of the requests that started
-- in the bin, client_cached_share = usage cached tokens / ISL (producer HBM +
-- Store hits, as the API reports them). Producer: computed tok/s, prompt share
-- hit in HBM / loaded from Store, queue s (mean wait before prefill),
-- deferred-free requests (by leg when the kit scrapes legs), KV blocks held by
-- finished requests (share of the pool), starved = 1 - the busiest stage's
-- device compute share (the pacing stage not computing), stage0_idle = 1 -
-- stage 0 compute. pd-send: stage 0 and the worst stage's queue ms / write ms
-- per send (ratio of means) and pool utilization = (lookup + write + notify)
-- seconds/s / workers. Decode: prefix hit = prefix-cached / prompt tokens over
-- the decodes, P->D GB per request = the decodes' NIC rx / finished requests
-- (APPROXIMATION: rx also carries Store puts into segments the decodes host;
-- the NIC counters cannot separate them; pd_new_ktok_per_req, the prompt
-- tokens the decodes did not hold per finished request, is the token-side
-- measure), running / waiting for KV (summed), batch, step ms of the fastest /
-- slowest decode, KV transfer s, queue s, prefix-cache LRU retention s =
-- retained / evicted blocks per s (log). Router: share of decode routes that
-- relocated. Gates: share of the bin the kv_blocks / pp_inflight gate was closed.
CREATE PERFETTO FUNCTION atom_agentx_series(bin_s LONG)
RETURNS TABLE(
  bin LONG, t_s DOUBLE,
  inflight DOUBLE, started_per_s DOUBLE, finished_per_s DOUBLE, ttft_p50_s DOUBLE, ttft_p90_s DOUBLE,
  latency_mean_s DOUBLE, client_cached_share DOUBLE,
  p_computed_tok_s DOUBLE, p_hbm_share DOUBLE, p_store_share DOUBLE, p_waiting DOUBLE, p_queue_s DOUBLE,
  p_deferred_free DOUBLE, p_held_send DOUBLE, p_kv_held_share DOUBLE, p_starved DOUBLE, p_stage0_idle DOUBLE,
  pd0_queue_ms DOUBLE, pd0_write_ms DOUBLE, pd0_util DOUBLE, pd_queue_ms_max DOUBLE, pd_util_max DOUBLE,
  d_hit DOUBLE, pd_gb_per_req DOUBLE, pd_new_ktok_per_req DOUBLE, d_finished_per_s DOUBLE,
  d_running DOUBLE, d_waiting_kv DOUBLE, d_batch DOUBLE, d_step_ms_min DOUBLE, d_step_ms_max DOUBLE,
  d_xfer_s DOUBLE, d_queue_s DOUBLE, d_retention_s DOUBLE,
  r_relocate_share DOUBLE, gate_kv_blocks DOUBLE, gate_pp_inflight DOUBLE
) AS
WITH RECURSIVE w AS (SELECT ts AS wts, ts_end AS wte, $bin_s * 1000000000 AS bn FROM atom_window),
bins(n) AS (SELECT 0 UNION ALL SELECT n + 1 FROM bins, w WHERE (n + 1) * w.bn < w.wte - w.wts),
-- one row per bin and part (stage, node, gate, leg, branch), one column per metric
bp AS (
  SELECT bin, part,
    sum(iif(metric = 'inflight', value, NULL)) AS inflight,
    sum(iif(metric = 'p_computed', value, NULL)) AS p_computed,
    sum(iif(metric = 'p_prompt', value, NULL)) AS p_prompt,
    sum(iif(metric = 'p_hbm', value, NULL)) AS p_hbm,
    sum(iif(metric = 'p_store', value, NULL)) AS p_store,
    sum(iif(metric = 'p_waiting', value, NULL)) AS p_waiting,
    sum(iif(metric = 'p_queue_l', value, NULL)) AS p_queue_l,
    sum(iif(metric = 'p_queued', value, NULL)) AS p_queued,
    sum(iif(metric = 'p_deferred_free', value, NULL)) AS p_deferred_free,
    sum(iif(metric = 'p_kv_held_share', value, NULL)) AS p_kv_held_share,
    sum(iif(metric = 'p_held', value, NULL)) AS p_held,
    sum(iif(metric = 'gate', value, NULL)) AS gate,
    sum(iif(metric = 'stage_compute', value, NULL)) AS compute,
    sum(iif(metric = 'pd_queue_l', value, NULL)) AS queue_l,
    sum(iif(metric = 'pd_write_l', value, NULL)) AS write_l,
    sum(iif(metric = 'pd_busy_l', value, NULL)) AS busy_l,
    sum(iif(metric = 'pd_sends', value, NULL)) AS sends,
    sum(iif(metric = 'pd_pools', value, NULL)) AS pools,
    sum(iif(metric = 'd_prompt', value, NULL)) AS d_prompt,
    sum(iif(metric = 'd_cached', value, NULL)) AS d_cached,
    sum(iif(metric = 'd_finished', value, NULL)) AS d_finished,
    sum(iif(metric = 'd_running', value, NULL)) AS d_running,
    sum(iif(metric = 'd_waiting_kv', value, NULL)) AS d_waiting_kv,
    sum(iif(metric = 'd_steps', value, NULL)) AS d_steps,
    sum(iif(metric = 'd_rows', value, NULL)) AS d_rows,
    sum(iif(metric = 'd_batches', value, NULL)) AS d_batches,
    sum(iif(metric = 'd_xfer_l', value, NULL)) AS d_xfer_l,
    sum(iif(metric = 'd_xfers', value, NULL)) AS d_xfers,
    sum(iif(metric = 'd_queue_l', value, NULL)) AS d_queue_l,
    sum(iif(metric = 'd_queued', value, NULL)) AS d_queued,
    sum(iif(metric = 'd_retained', value, NULL)) AS d_retained,
    sum(iif(metric = 'd_evicted', value, NULL)) AS d_evicted,
    sum(iif(metric = 'd_rx', value, NULL)) AS d_rx,
    sum(iif(metric = 'r_decode', value, NULL)) AS r_decode
  FROM _atom_ax_binned($bin_s) GROUP BY bin, part
),
agg AS (
  SELECT bin,
    sum(inflight) AS inflight, sum(p_computed) AS p_computed, sum(p_prompt) AS p_prompt, sum(p_hbm) AS p_hbm,
    sum(p_store) AS p_store, sum(p_waiting) AS p_waiting, sum(p_queue_l) AS p_queue_l, sum(p_queued) AS p_queued,
    sum(p_deferred_free) AS p_deferred_free, sum(p_kv_held_share) AS p_kv_held_share,
    sum(iif(part = 'send', p_held, NULL)) AS held_send, count(p_held) AS legs,
    max(iif(part = 'kv_blocks', gate, NULL)) AS gate_kv, max(iif(part = 'pp_inflight', gate, NULL)) AS gate_pp,
    1 - max(compute) AS starved, 1 - max(iif(part = '0', compute, NULL)) AS stage0_idle,
    max(iif(part = '0' AND sends > 0, 1000 * queue_l / sends, NULL)) AS q0,
    max(iif(part = '0' AND sends > 0, 1000 * write_l / sends, NULL)) AS w0,
    max(iif(part = '0', (busy_l + write_l) / (atom_agentx_pd_send_workers() * coalesce(pools, 1)), NULL)) AS u0,
    max(iif(sends > 0, 1000 * queue_l / sends, NULL)) AS qmax,
    max((busy_l + write_l) / (atom_agentx_pd_send_workers() * coalesce(pools, 1))) AS umax,
    sum(d_prompt) AS d_prompt, sum(d_cached) AS d_cached, sum(d_finished) AS d_finished, sum(d_running) AS d_running,
    sum(d_waiting_kv) AS d_waiting_kv, min(1000.0 / d_steps) AS step_min, max(1000.0 / d_steps) AS step_max,
    sum(d_rows) AS d_rows, sum(d_batches) AS d_batches, sum(d_xfer_l) AS d_xfer_l, sum(d_xfers) AS d_xfers,
    sum(d_queue_l) AS d_queue_l, sum(d_queued) AS d_queued, sum(d_retained) AS d_retained, sum(d_evicted) AS d_evicted,
    sum(d_rx) AS d_rx, sum(r_decode) AS r_decode, sum(iif(part = 'relocate', r_decode, NULL)) AS relocate
  FROM bp GROUP BY bin
),
r AS (
  SELECT (a.ts - w.wts) / w.bn AS bin, a.ttft_ms, a.dur, a.cached_tokens, a.isl
  FROM atom_request_ok a, w WHERE a.ts >= w.wts AND a.ts < w.wte AND a.ttft_ms > 0
),
rr AS (SELECT r.*, row_number() OVER (PARTITION BY bin ORDER BY ttft_ms) AS rn, count(*) OVER (PARTITION BY bin) AS n FROM r),
rs AS (
  SELECT bin, count(*) AS started, avg(dur) / 1e9 AS lat, 1.0 * sum(cached_tokens) / sum(isl) AS cached,
    max(iif(rn = max(1, CAST(ceil(0.5 * n) AS INT)), ttft_ms, NULL)) / 1000.0 AS p50,
    max(iif(rn = max(1, CAST(ceil(0.9 * n) AS INT)), ttft_ms, NULL)) / 1000.0 AS p90
  FROM rr GROUP BY bin
),
fin AS (
  SELECT (a.ts + a.dur - w.wts) / w.bn AS bin, count(*) AS n
  FROM atom_request_ok a, w WHERE a.ts + a.dur >= w.wts AND a.ts + a.dur < w.wte GROUP BY 1
)
SELECT bins.n AS bin, bins.n * $bin_s * 1.0 AS t_s,
  g.inflight AS inflight, 1.0 * rs.started / $bin_s AS started_per_s, 1.0 * fin.n / $bin_s AS finished_per_s,
  rs.p50 AS ttft_p50_s, rs.p90 AS ttft_p90_s, rs.lat AS latency_mean_s, rs.cached AS client_cached_share,
  g.p_computed AS p_computed_tok_s, g.p_hbm / g.p_prompt AS p_hbm_share, g.p_store / g.p_prompt AS p_store_share,
  g.p_waiting AS p_waiting, g.p_queue_l / g.p_queued AS p_queue_s,
  g.p_deferred_free AS p_deferred_free, iif(g.legs > 0, g.held_send, NULL) AS p_held_send, g.p_kv_held_share AS p_kv_held_share,
  g.starved AS p_starved, g.stage0_idle AS p_stage0_idle,
  g.q0 AS pd0_queue_ms, g.w0 AS pd0_write_ms, g.u0 AS pd0_util, g.qmax AS pd_queue_ms_max, g.umax AS pd_util_max,
  g.d_cached / g.d_prompt AS d_hit,
  iif(EXISTS (SELECT 1 FROM process WHERE name GLOB 'P-* · *'), g.d_rx / g.d_finished, NULL) AS pd_gb_per_req,
  (g.d_prompt - g.d_cached) / g.d_finished / 1000.0 AS pd_new_ktok_per_req, g.d_finished AS d_finished_per_s,
  g.d_running AS d_running, g.d_waiting_kv AS d_waiting_kv, g.d_rows / g.d_batches AS d_batch,
  g.step_min AS d_step_ms_min, g.step_max AS d_step_ms_max,
  g.d_xfer_l / g.d_xfers AS d_xfer_s, g.d_queue_l / g.d_queued AS d_queue_s, g.d_retained / g.d_evicted AS d_retention_s,
  g.relocate / g.r_decode AS r_relocate_share, g.gate_kv AS gate_kv_blocks, g.gate_pp AS gate_pp_inflight
FROM bins
LEFT JOIN agg g ON g.bin = bins.n
LEFT JOIN rs ON rs.bin = bins.n
LEFT JOIN fin ON fin.bin = bins.n
ORDER BY bins.n;

CREATE PERFETTO TABLE atom_agentx_minute AS SELECT * FROM atom_agentx_series(60);
CREATE PERFETTO TABLE atom_agentx_10s AS SELECT * FROM atom_agentx_series(10);

-- Per decode node and minute: hit, rx, running, step, retention (a slow decode
-- node shows here as a step_ms gap at equal running).
CREATE PERFETTO TABLE atom_agentx_decode_minute(
  bin LONG, node STRING, d_hit DOUBLE, rx_gbs DOUBLE, finished_per_s DOUBLE, running DOUBLE, waiting_kv DOUBLE,
  batch DOUBLE, step_ms DOUBLE, xfer_s DOUBLE, retention_s DOUBLE
) AS
WITH b AS (SELECT * FROM _atom_ax_bin60 WHERE metric GLOB 'd_*')
SELECT bin, part AS node,
  max(iif(metric = 'd_cached', value, NULL)) / max(iif(metric = 'd_prompt', value, NULL)) AS d_hit,
  max(iif(metric = 'd_rx', value, NULL)) AS rx_gbs,
  max(iif(metric = 'd_finished', value, NULL)) AS finished_per_s,
  max(iif(metric = 'd_running', value, NULL)) AS running,
  max(iif(metric = 'd_waiting_kv', value, NULL)) AS waiting_kv,
  max(iif(metric = 'd_rows', value, NULL)) / max(iif(metric = 'd_batches', value, NULL)) AS batch,
  1000.0 / max(iif(metric = 'd_steps', value, NULL)) AS step_ms,
  max(iif(metric = 'd_xfer_l', value, NULL)) / max(iif(metric = 'd_xfers', value, NULL)) AS xfer_s,
  max(iif(metric = 'd_retained', value, NULL)) / max(iif(metric = 'd_evicted', value, NULL)) AS retention_s
FROM b GROUP BY bin, part ORDER BY bin, part;

-- Per decode node and minute: the router's believed prefix match (the decode pool's, the router
-- has no per-worker series) against the prefix the node held (cached / prompt tokens), its LRU
-- retention, and the tokens the router believed cached but the node did not hold, (believed -
-- held) x prompt tokens; new = prompt tokens it did not hold (what P->D had to bring); rx = its
-- NIC receive (incl. Store puts). Per-request misses are not in the scrape (no per-worker labels).
-- atom_agentx_route_gap(bin_s) for any bin width (10 s: the 10 s scrape and ~15 s log resolve it).
CREATE PERFETTO FUNCTION atom_agentx_route_gap(bin_s LONG)
RETURNS TABLE(
  bin LONG, t_s DOUBLE, node STRING, router_match DOUBLE, d_hit DOUBLE, gap DOUBLE, retention_s DOUBLE,
  prompt_ktok_s DOUBLE, believed_missing_ktok_s DOUBLE, new_ktok_s DOUBLE, rx_gbs DOUBLE, finished_per_s DOUBLE
) AS
WITH b AS (
  SELECT * FROM _atom_ax_binned($bin_s)
  WHERE metric IN ('r_match_sum', 'r_match_n', 'd_prompt', 'd_cached', 'd_retained', 'd_evicted', 'd_rx', 'd_finished')
),
r AS (
  SELECT bin, max(iif(metric = 'r_match_sum', value, NULL)) / max(iif(metric = 'r_match_n', value, NULL)) AS m
  FROM b WHERE metric IN ('r_match_sum', 'r_match_n') GROUP BY bin
),
d AS (
  SELECT bin, part AS node,
    max(iif(metric = 'd_prompt', value, NULL)) AS prompt, max(iif(metric = 'd_cached', value, NULL)) AS cached,
    max(iif(metric = 'd_retained', value, NULL)) / max(iif(metric = 'd_evicted', value, NULL)) AS retention_s,
    max(iif(metric = 'd_rx', value, NULL)) AS rx, max(iif(metric = 'd_finished', value, NULL)) AS fin
  FROM b WHERE metric GLOB 'd_*' GROUP BY bin, part
)
SELECT d.bin, d.bin * $bin_s AS t_s, d.node, r.m AS router_match, d.cached / d.prompt AS d_hit, r.m - d.cached / d.prompt AS gap,
  d.retention_s, d.prompt / 1e3 AS prompt_ktok_s, max(0, r.m - d.cached / d.prompt) * d.prompt / 1e3 AS believed_missing_ktok_s,
  (d.prompt - d.cached) / 1e3 AS new_ktok_s, d.rx AS rx_gbs, d.fin AS finished_per_s
FROM d LEFT JOIN r USING (bin) ORDER BY d.bin, d.node;

CREATE PERFETTO TABLE atom_agentx_route_gap_minute AS SELECT * FROM atom_agentx_route_gap(60);

-- Per PP stage and minute: pd-send sends/s, queue / write ms per send, pool utilization.
CREATE PERFETTO TABLE atom_agentx_pdsend_minute(
  bin LONG, stage LONG, sends_per_s DOUBLE, queue_ms DOUBLE, write_ms DOUBLE, util DOUBLE, device_compute DOUBLE
) AS
WITH b AS (SELECT * FROM _atom_ax_bin60
           WHERE metric IN ('pd_queue_l', 'pd_write_l', 'pd_busy_l', 'pd_sends', 'pd_pools', 'stage_compute'))
SELECT bin, CAST(part AS INT) AS stage,
  max(iif(metric = 'pd_sends', value, NULL)) AS sends_per_s,
  1000 * max(iif(metric = 'pd_queue_l', value, NULL)) / max(iif(metric = 'pd_sends', value, NULL)) AS queue_ms,
  1000 * max(iif(metric = 'pd_write_l', value, NULL)) / max(iif(metric = 'pd_sends', value, NULL)) AS write_ms,
  (max(iif(metric = 'pd_busy_l', value, NULL)) + max(iif(metric = 'pd_write_l', value, NULL)))
    / (atom_agentx_pd_send_workers() * coalesce(max(iif(metric = 'pd_pools', value, NULL)), 1)) AS util,
  max(iif(metric = 'stage_compute', value, NULL)) AS device_compute
FROM b GROUP BY bin, part ORDER BY bin, stage;

-- Per PP stage, window means (ratios of means): pd-send sends/s, queue / write
-- ms per send, pool utilization; the verdict compares queue with write per stage.
CREATE PERFETTO TABLE atom_agentx_pdsend_stage(
  stage LONG, sends_per_s DOUBLE, queue_ms DOUBLE, write_ms DOUBLE, util DOUBLE
) AS
WITH pm AS (
  SELECT metric, part, sum(value * dur) / sum(dur) AS v FROM _atom_ax_iv
  WHERE metric IN ('pd_queue_l', 'pd_write_l', 'pd_busy_l', 'pd_sends', 'pd_pools') GROUP BY track_id
),
mp AS (SELECT metric, part, sum(v) AS v FROM pm GROUP BY metric, part)
SELECT CAST(part AS INT) AS stage,
  max(iif(metric = 'pd_sends', v, NULL)) AS sends_per_s,
  1000 * max(iif(metric = 'pd_queue_l', v, NULL)) / max(iif(metric = 'pd_sends', v, NULL)) AS queue_ms,
  1000 * max(iif(metric = 'pd_write_l', v, NULL)) / max(iif(metric = 'pd_sends', v, NULL)) AS write_ms,
  (max(iif(metric = 'pd_busy_l', v, NULL)) + max(iif(metric = 'pd_write_l', v, NULL)))
    / (atom_agentx_pd_send_workers() * coalesce(max(iif(metric = 'pd_pools', v, NULL)), 1)) AS util
FROM mp GROUP BY part ORDER BY stage;

-- Window means (ratios of means), one row: the numbers of the card's
-- 'AgentX handoff' section. inflight = the client's time-weighted mean;
-- inflight_little = finished/s x mean latency. pd_gb_per_req = the decodes' NIC
-- rx over the window / requests finished in it (see above; NULL without a producer).
CREATE PERFETTO TABLE atom_agentx_summary(
  window_s DOUBLE, tok_s_gpu DOUBLE, requests LONG, finished_per_s DOUBLE, inflight DOUBLE, inflight_little DOUBLE,
  latency_mean_s DOUBLE, ttft_mean_s DOUBLE, d_hit DOUBLE, pd_gb_per_req DOUBLE, pd_new_ktok_per_req DOUBLE,
  d_tx_gbs DOUBLE, d_rx_gbs DOUBLE, p_tx_gbs DOUBLE,
  pd0_util DOUBLE, pd0_queue_ms DOUBLE, pd0_write_ms DOUBLE, pd_util_max DOUBLE, pd_queue_ms_max DOUBLE, pd_queue_stage LONG,
  p_kv_held_share DOUBLE, p_deferred_free DOUBLE, p_held_send DOUBLE, gate_kv_blocks DOUBLE, gate_pp_inflight DOUBLE,
  p_computed_tok_s DOUBLE, p_hbm_share DOUBLE, p_store_share DOUBLE, p_queue_s DOUBLE, p_starved DOUBLE,
  d_running DOUBLE, d_waiting_kv DOUBLE, d_xfer_s DOUBLE, d_retention_s DOUBLE, d_retention_min_s DOUBLE,
  r_relocate_share DOUBLE
) AS
WITH w AS (SELECT ts AS wts, ts_end AS wte, dur / 1e9 AS ws FROM atom_window),
pm AS (SELECT metric, part, sum(value * dur) / sum(dur) AS v FROM _atom_ax_iv GROUP BY track_id),
-- per track means, then parts summed (NICs, lookup + notify)
mp AS (SELECT metric, part, sum(v) AS v FROM pm GROUP BY metric, part),
m AS (SELECT metric, sum(v) AS v FROM mp GROUP BY metric),
st AS (
  SELECT CAST(part AS INT) AS stage,
    1000 * max(iif(metric = 'pd_queue_l', v, NULL)) / max(iif(metric = 'pd_sends', v, NULL)) AS q,
    1000 * max(iif(metric = 'pd_write_l', v, NULL)) / max(iif(metric = 'pd_sends', v, NULL)) AS wr,
    (max(iif(metric = 'pd_busy_l', v, NULL)) + max(iif(metric = 'pd_write_l', v, NULL)))
      / (atom_agentx_pd_send_workers() * coalesce(max(iif(metric = 'pd_pools', v, NULL)), 1)) AS u
  FROM mp WHERE metric IN ('pd_queue_l', 'pd_write_l', 'pd_busy_l', 'pd_sends', 'pd_pools') GROUP BY part
),
dn AS (
  SELECT part, max(iif(metric = 'd_retained', v, NULL)) / max(iif(metric = 'd_evicted', v, NULL)) AS ret
  FROM mp WHERE metric IN ('d_retained', 'd_evicted') GROUP BY part
),
req AS (
  SELECT count(*) AS n, avg(a.dur) / 1e9 AS lat
  FROM atom_request_ok a, w WHERE a.ts + a.dur >= w.wts AND a.ts + a.dur < w.wte
),
g AS (SELECT part, v FROM mp WHERE metric = 'gate'),
mv(k, v) AS (SELECT metric, v FROM m)
SELECT w.ws AS window_s,
  (SELECT EXTRACT_ARG(arg_set_id, 'debug.tok_s_gpu') FROM slice WHERE name = 'profiling window' LIMIT 1) AS tok_s_gpu,
  req.n AS requests, req.n / w.ws AS finished_per_s, (SELECT v FROM mv WHERE k = 'inflight') AS inflight,
  req.n / w.ws * req.lat AS inflight_little, req.lat AS latency_mean_s,
  (SELECT client_mean_s FROM atom_ttft_split) AS ttft_mean_s,
  (SELECT v FROM mv WHERE k = 'd_cached') / (SELECT v FROM mv WHERE k = 'd_prompt') AS d_hit,
  iif(EXISTS (SELECT 1 FROM process WHERE name GLOB 'P-* · *'), (SELECT v FROM mv WHERE k = 'd_rx') * w.ws / req.n, NULL)
    AS pd_gb_per_req,
  ((SELECT v FROM mv WHERE k = 'd_prompt') - (SELECT v FROM mv WHERE k = 'd_cached')) / (SELECT v FROM mv WHERE k = 'd_finished') / 1000.0 AS pd_new_ktok_per_req,
  (SELECT v FROM mv WHERE k = 'd_tx') AS d_tx_gbs, (SELECT v FROM mv WHERE k = 'd_rx') AS d_rx_gbs, (SELECT v FROM mv WHERE k = 'p_tx') AS p_tx_gbs,
  (SELECT u FROM st WHERE stage = 0) AS pd0_util, (SELECT q FROM st WHERE stage = 0) AS pd0_queue_ms,
  (SELECT wr FROM st WHERE stage = 0) AS pd0_write_ms,
  (SELECT max(u) FROM st) AS pd_util_max, (SELECT max(q) FROM st) AS pd_queue_ms_max,
  (SELECT stage FROM st ORDER BY q DESC LIMIT 1) AS pd_queue_stage,
  (SELECT v FROM mv WHERE k = 'p_kv_held_share') AS p_kv_held_share, (SELECT v FROM mv WHERE k = 'p_deferred_free') AS p_deferred_free,
  (SELECT v FROM mp WHERE metric = 'p_held' AND part = 'send') AS p_held_send,
  (SELECT v FROM g WHERE part = 'kv_blocks') AS gate_kv_blocks, (SELECT v FROM g WHERE part = 'pp_inflight') AS gate_pp_inflight,
  (SELECT v FROM mv WHERE k = 'p_computed') AS p_computed_tok_s,
  (SELECT v FROM mv WHERE k = 'p_hbm') / (SELECT v FROM mv WHERE k = 'p_prompt') AS p_hbm_share,
  (SELECT v FROM mv WHERE k = 'p_store') / (SELECT v FROM mv WHERE k = 'p_prompt') AS p_store_share,
  (SELECT producer_queue_s FROM atom_ttft_split) AS p_queue_s,
  1 - (SELECT max(f) FROM atom_stage_fr) AS p_starved,
  (SELECT v FROM mv WHERE k = 'd_running') AS d_running, (SELECT v FROM mv WHERE k = 'd_waiting_kv') AS d_waiting_kv,
  (SELECT pd_transfer_s FROM atom_ttft_split) AS d_xfer_s,
  (SELECT v FROM mv WHERE k = 'd_retained') / (SELECT v FROM mv WHERE k = 'd_evicted') AS d_retention_s,
  (SELECT min(ret) FROM dn) AS d_retention_min_s,
  (SELECT v FROM mp WHERE metric = 'r_decode' AND part = 'relocate') / (SELECT v FROM mv WHERE k = 'r_decode') AS r_relocate_share
FROM w, req;

-- Sessions (aiperf records). One row per profiling request that started in the
-- window and has a TTFT; prev_* is the previous turn of its session instance
-- (aiperf x_correlation_id, as atom.sessions pairs them; its conversation when the
-- slices carry no instance), warm-up included, when that turn is turn - 1 and ended
-- before this one started (sub-agent turns that overlap their parent are not follow-ups).
-- think_s = start(k) - end(k-1): the agent's think time + client gap.
-- decode_gap_s = think_s + TTFT(k): how long a decode must keep turn k-1's KV
-- for turn k to land on it. prefix_tokens = min(ISL(k), ISL(k-1) + OSL(k-1)):
-- the tokens turn k could reuse from turn k-1.
CREATE PERFETTO TABLE atom_agentx_turn(
  id LONG, conversation STRING, turn LONG, ts LONG, dur LONG, ttft_s DOUBLE, isl LONG, osl LONG, cached_tokens LONG,
  follow_up BOOL, think_s DOUBLE, decode_gap_s DOUBLE, prefix_tokens LONG
) AS
WITH a AS (
  SELECT s.id, s.ts, s.dur, s.name,
    EXTRACT_ARG(s.arg_set_id, 'debug.conversation') AS conversation,
    nullif(EXTRACT_ARG(s.arg_set_id, 'debug.x_correlation_id'), '') AS instance,
    EXTRACT_ARG(s.arg_set_id, 'debug.turn') AS turn,
    EXTRACT_ARG(s.arg_set_id, 'debug.ttft_ms') AS ttft_ms,
    EXTRACT_ARG(s.arg_set_id, 'debug.isl') AS isl,
    EXTRACT_ARG(s.arg_set_id, 'debug.osl') AS osl,
    EXTRACT_ARG(s.arg_set_id, 'debug.cached_tokens') AS cached_tokens
  FROM slice s WHERE s.name IN ('request', 'request (warm-up)')
),
l AS (
  SELECT a.*,
    LAG(turn) OVER c AS p_turn, LAG(ts + dur) OVER c AS p_end, LAG(isl) OVER c AS p_isl, LAG(osl) OVER c AS p_osl
  FROM a WINDOW c AS (PARTITION BY coalesce(instance, conversation) ORDER BY turn, ts)
),
f AS (
  SELECT l.*, (l.p_turn = l.turn - 1 AND l.p_end <= l.ts) AS fu FROM l, atom_window w
  WHERE l.name = 'request' AND l.ts >= w.ts AND l.ts < w.ts_end AND l.ttft_ms > 0
)
SELECT id, conversation, turn, ts, dur, ttft_ms / 1000.0 AS ttft_s, isl, osl, cached_tokens,
  coalesce(fu, 0) AS follow_up,
  iif(fu, (ts - p_end) / 1e9, NULL) AS think_s,
  iif(fu, (ts - p_end) / 1e9 + ttft_ms / 1000.0, NULL) AS decode_gap_s,
  iif(fu, min(isl, p_isl + p_osl), 0) AS prefix_tokens
FROM f;

-- The decodes' prefix-cache LRU retention over the window (log), else NULL.
CREATE PERFETTO FUNCTION _atom_ax_retention() RETURNS DOUBLE AS
SELECT d_retention_s FROM atom_agentx_summary;

-- Follow-up turns by think gap (end of turn k-1 -> start of turn k): their
-- share, the cached share of their prompt as the API reports it (producer HBM +
-- Store), TTFT, and how many of them a decode would still hold at the window's
-- LRU retention (decode_gap_s <= retention).
CREATE PERFETTO TABLE atom_agentx_gap_buckets(
  bucket STRING, lo_s DOUBLE, hi_s DOUBLE, turns LONG, share DOUBLE, prompt_share DOUBLE, client_cached_share DOUBLE,
  ttft_p50_s DOUBLE, ttft_mean_s DOUBLE, decode_gap_p50_s DOUBLE, within_retention DOUBLE
) AS
WITH k(lo, hi) AS (
  SELECT 0, 2 UNION ALL SELECT 2, 5 UNION ALL SELECT 5, 10 UNION ALL SELECT 10, 20 UNION ALL SELECT 20, 30
  UNION ALL SELECT 30, 60 UNION ALL SELECT 60, 120 UNION ALL SELECT 120, 300 UNION ALL SELECT 300, 1e9
),
t AS (SELECT k.lo, k.hi, x.* FROM atom_agentx_turn x JOIN k ON x.think_s >= k.lo AND x.think_s < k.hi WHERE x.follow_up),
rk AS (
  SELECT lo, ttft_s, decode_gap_s, row_number() OVER (PARTITION BY lo ORDER BY ttft_s) AS rt,
    row_number() OVER (PARTITION BY lo ORDER BY decode_gap_s) AS rg, count(*) OVER (PARTITION BY lo) AS n
  FROM t
)
SELECT printf('%g-%s s', t.lo, iif(t.hi >= 1e9, 'inf', printf('%g', t.hi))) AS bucket, t.lo AS lo_s, t.hi AS hi_s,
  count(*) AS turns,
  1.0 * count(*) / (SELECT count(*) FROM atom_agentx_turn WHERE follow_up) AS share,
  1.0 * sum(t.isl) / (SELECT sum(isl) FROM atom_agentx_turn) AS prompt_share,
  1.0 * sum(t.cached_tokens) / sum(t.isl) AS client_cached_share,
  (SELECT ttft_s FROM rk WHERE rk.lo = t.lo AND rk.rt = max(1, CAST(ceil(0.5 * rk.n) AS INT))) AS ttft_p50_s,
  avg(t.ttft_s) AS ttft_mean_s,
  (SELECT decode_gap_s FROM rk WHERE rk.lo = t.lo AND rk.rg = max(1, CAST(ceil(0.5 * rk.n) AS INT))) AS decode_gap_p50_s,
  1.0 * sum(t.decode_gap_s <= _atom_ax_retention()) / count(*) AS within_retention
FROM t GROUP BY t.lo ORDER BY t.lo;

-- One row: the session picture against the decode LRU. gaps_over_retention =
-- share of follow-up turns whose decode gap exceeds the log's retention (their
-- prefix is gone when they land). hold_share_at_retention = follow-up prefix
-- tokens whose decode gap <= the retention, over all prompt tokens: the decode
-- hit those prefixes alone give under pure LRU, a LOWER bound of the measured
-- d_hit (sub-agent turns that share a parent's prefix, shared system prompts
-- and older turns' KV also hit; routing relocations lose some). Without
-- '[Cache Pool]' lines retention_s is NULL: read the gap CDF
-- (atom_agentx_gap_buckets) against the decode's retention from elsewhere. A
-- one-run fit of the retention from per-minute hits is not identifiable (tried
-- on the reference runs: flat error, ceilings > 1), so none is given.
CREATE PERFETTO TABLE atom_agentx_session(
  requests LONG, follow_ups LONG, conversations LONG, think_p50_s DOUBLE, think_p90_s DOUBLE,
  decode_gap_p50_s DOUBLE, decode_gap_p90_s DOUBLE, retention_s DOUBLE, gaps_over_retention DOUBLE,
  hold_share_at_retention DOUBLE, d_hit DOUBLE
) AS
WITH f AS (SELECT * FROM atom_agentx_turn WHERE follow_up),
n AS (SELECT count(*) AS n FROM f),
rk AS (
  SELECT think_s, decode_gap_s, row_number() OVER (ORDER BY think_s) AS rt, row_number() OVER (ORDER BY decode_gap_s) AS rg FROM f
),
q AS (SELECT n.n,
  max(iif(rk.rt = max(1, CAST(ceil(0.5 * n.n) AS INT)), rk.think_s, NULL)) AS t50,
  max(iif(rk.rt = max(1, CAST(ceil(0.9 * n.n) AS INT)), rk.think_s, NULL)) AS t90,
  max(iif(rk.rg = max(1, CAST(ceil(0.5 * n.n) AS INT)), rk.decode_gap_s, NULL)) AS g50,
  max(iif(rk.rg = max(1, CAST(ceil(0.9 * n.n) AS INT)), rk.decode_gap_s, NULL)) AS g90
  FROM rk, n),
h AS (SELECT d_hit, d_retention_s AS ret FROM atom_agentx_summary)
SELECT (SELECT count(*) FROM atom_agentx_turn) AS requests, q.n AS follow_ups,
  (SELECT count(DISTINCT conversation) FROM atom_agentx_turn) AS conversations,
  q.t50 AS think_p50_s, q.t90 AS think_p90_s, q.g50 AS decode_gap_p50_s, q.g90 AS decode_gap_p90_s, h.ret AS retention_s,
  (SELECT 1.0 * sum(decode_gap_s > h.ret) / count(*) FROM f) AS gaps_over_retention,
  (SELECT 1.0 * sum(iif(decode_gap_s <= h.ret, prefix_tokens, 0)) FROM f) / (SELECT sum(isl) FROM atom_agentx_turn) AS hold_share_at_retention,
  h.d_hit AS d_hit
FROM q, h;

-- Decode step time at equal batch, per node (10 s bins in batch bands of 16
-- rows): a slow node shows as a step gap to the fastest node in the same band.
-- gap_ms = this node's step - the fastest node's in that band; only bands where
-- both have >= 3 bins count. Speculative decode: a step is one verify round.
CREATE PERFETTO TABLE atom_agentx_decode_bands(node STRING, band_lo LONG, bins LONG, batch DOUBLE, step_ms DOUBLE, gap_ms DOUBLE) AS
WITH b AS (
  SELECT bin, part AS node,
    max(iif(metric = 'd_rows', value, NULL)) / max(iif(metric = 'd_batches', value, NULL)) AS batch,
    1000.0 / max(iif(metric = 'd_steps', value, NULL)) AS step_ms
  FROM _atom_ax_binned(10) WHERE metric IN ('d_rows', 'd_batches', 'd_steps') GROUP BY bin, part
),
nb AS (
  SELECT node, CAST(batch / 16 AS INT) * 16 AS band_lo, count(*) AS bins, avg(batch) AS batch, avg(step_ms) AS step_ms
  FROM b WHERE batch > 0 AND step_ms > 0 GROUP BY node, band_lo HAVING count(*) >= 3
),
fast AS (SELECT band_lo, min(step_ms) AS best, count(*) AS nodes FROM nb GROUP BY band_lo)
SELECT nb.node, nb.band_lo, nb.bins, nb.batch, nb.step_ms, iif(fast.nodes > 1, nb.step_ms - fast.best, NULL) AS gap_ms
FROM nb JOIN fast USING (band_lo) ORDER BY nb.band_lo, nb.node;

-- Per node: the bin-weighted mean step gap to the fastest node over the shared bands.
CREATE PERFETTO TABLE atom_agentx_decode_node_gap(node STRING, bands LONG, bins LONG, gap_ms DOUBLE, band_from LONG, band_to LONG) AS
SELECT node, count(*) AS bands, sum(bins) AS bins, sum(gap_ms * bins) / sum(bins) AS gap_ms, min(band_lo) AS band_from,
  max(band_lo) + 16 AS band_to
FROM atom_agentx_decode_bands WHERE gap_ms IS NOT NULL GROUP BY node ORDER BY gap_ms DESC;

-- Collapse detector. The hand-off collapse is a loop: decode prefix hits fall
-- (turn gaps outlive the decode LRU), each request moves more KV P->D, the
-- producer's pd-send pools fill and queue, finished requests hold producer KV
-- longer (kv_blocks closes), TTFT grows, requests pile up in service and the
-- decode-side gaps (think + TTFT) grow further. A minute is 'wrong way' when
-- all three legs hold (thresholds in atom_agentx_rule):
--   in-flight >= 0.85 x the concurrency (lanes pile up in service instead of
--     thinking; a closed-loop client cannot keep raising in-flight past its
--     lanes, so this is the 'keeps rising' leg);
--   decode prefix hit < 0.3 (the decode no longer holds the sessions' prefixes);
--   the worst stage's pd-send queue >= max(1 s, 5 x stage 0's write) (the
--     pool queues instead of writing).
-- The collapse starts at the first minute that opens a run of >= 3
-- consecutive wrong-way minutes. A transient (a synchronized turn burst fires
-- all three for a minute and recovers within ~100 s) does not. A leg whose input
-- is absent is NULL, never 'not fired': a minute is wrong way only from three
-- measured legs, and the verdict (atom_agentx_collapse_status) is 'no collapse'
-- only when every leg was measured, else 'not judged' naming the missing legs.
CREATE PERFETTO TABLE atom_agentx_rule(
  inflight_of_conc DOUBLE, hit_floor DOUBLE, queue_ms DOUBLE, queue_x_write DOUBLE, run_min LONG, conc DOUBLE
) AS
SELECT 0.85 AS inflight_of_conc, 0.3 AS hit_floor, 1000.0 AS queue_ms, 5.0 AS queue_x_write, 3 AS run_min,
  coalesce((SELECT EXTRACT_ARG(arg_set_id, 'debug.conc') FROM slice WHERE name = 'profiling window' LIMIT 1),
           (SELECT max(inflight) FROM atom_agentx_minute)) AS conc;

CREATE PERFETTO TABLE atom_agentx_collapse_minute(
  bin LONG, inflight DOUBLE, d_hit DOUBLE, pd_queue_ms_max DOUBLE, pd0_write_ms DOUBLE,
  inflight_up BOOL, hit_down BOOL, queue_up BOOL, wrong_way BOOL, run_len LONG
) AS
WITH f AS (
  SELECT m.bin, m.inflight, m.d_hit, m.pd_queue_ms_max, m.pd0_write_ms,
    m.inflight >= r.inflight_of_conc * r.conc AS iu,
    m.d_hit < r.hit_floor AS hd,
    m.pd_queue_ms_max >= max(r.queue_ms, r.queue_x_write * coalesce(m.pd0_write_ms, 0)) AS qu
  FROM atom_agentx_minute m, atom_agentx_rule r
),
-- ww: 1 = three measured legs hold, 0 = a measured leg does not, NULL = not judged (a leg absent)
g AS (SELECT f.*, iu AND hd AND qu AS ww, sum(NOT coalesce(iu AND hd AND qu, 0)) OVER (ORDER BY bin) AS grp FROM f)
SELECT bin, inflight, d_hit, pd_queue_ms_max, pd0_write_ms, iu AS inflight_up, hd AS hit_down, qu AS queue_up, ww AS wrong_way,
  iif(coalesce(ww, 0), count(*) OVER (PARTITION BY grp, coalesce(ww, 0)), 0) AS run_len
FROM g ORDER BY bin;

-- The verdict: the first minute that opens a wrong-way run of >= run_min
-- minutes (no row = no collapse), its length, all wrong-way minutes, and
-- whether the run lasts to the window's last full minute (never recovered).
CREATE PERFETTO TABLE atom_agentx_collapse(
  start_minute LONG, run_minutes LONG, minutes_in_collapse LONG, window_minutes LONG, to_window_end BOOL
) AS
SELECT c.bin AS start_minute, c.run_len AS run_minutes,
  (SELECT count(*) FROM atom_agentx_collapse_minute WHERE wrong_way) AS minutes_in_collapse,
  (SELECT count(*) FROM atom_agentx_minute) AS window_minutes,
  c.bin + c.run_len >= (SELECT max(bin) FROM atom_agentx_minute) - 1 AS to_window_end
FROM atom_agentx_collapse_minute c, atom_agentx_rule r
WHERE c.wrong_way AND c.run_len >= r.run_min
  AND NOT EXISTS (SELECT 1 FROM atom_agentx_collapse_minute p WHERE p.bin = c.bin - 1 AND p.wrong_way)
ORDER BY c.bin LIMIT 1;

-- Degraded hand-off minutes (the verdict's S3): the decode holds under degraded_minutes.hit of the prefix while the
-- worst stage's pd-send queue exceeds degraded_minutes.queue_x x stage 0's write (atom.thresholds); NULL (not
-- measured) in a minute without both the prefix hit and the queue.
CREATE PERFETTO TABLE atom_agentx_degraded_minute(bin LONG, degraded BOOL) AS
SELECT bin, iif(d_hit IS NULL OR pd_queue_ms_max IS NULL, NULL,
  d_hit < atom_th('degraded_minutes.hit')
  AND coalesce(pd_queue_ms_max > atom_th('degraded_minutes.queue_x') * nullif(pd0_write_ms, 0), 0)) AS degraded
FROM atom_agentx_collapse_minute ORDER BY bin;

-- Per leg: the minutes it was measured in and, when never, its own input's coverage status (records; the decode
-- servers' scrapes, never another target's; pd-send-phase, ROCm/ATOM#4369 (open)), else what it lacks.
CREATE PERFETTO TABLE atom_agentx_collapse_legs(leg STRING, minutes LONG, measured LONG, status STRING) AS
WITH n AS (SELECT count(*) AS n FROM atom_agentx_collapse_minute),
dec(name) AS (
  SELECT EXTRACT_ARG(arg_set_id, 'debug.name') FROM slice
  WHERE name = 'atom.launch' AND EXTRACT_ARG(arg_set_id, 'debug.kind') = 'server'
    AND EXTRACT_ARG(arg_set_id, 'debug.role') IN ('decode', 'standalone')
),
cov AS (
  SELECT c.family, c.scope, c.status FROM atom_coverage c
  WHERE NOT c.measured AND (c.family != 'scrape' OR c.scope IN (SELECT name FROM dec)
                            OR (NOT EXISTS (SELECT 1 FROM dec) AND c.scope GLOB 'decode[0-9]*'))
),
l(leg, k, fam, fallback) AS (
  SELECT 'in-flight', count(inflight_up), 'records', 'no client request slices (AIPerf records)'
    FROM atom_agentx_collapse_minute
  UNION ALL SELECT 'decode prefix hit', count(hit_down), 'scrape',
    'no decode prompt / prefix-cached token series (atom:prompt_tokens_total, atom:prefix_cache_cached_tokens_total)'
    FROM atom_agentx_collapse_minute
  UNION ALL SELECT 'pd-send queue', count(queue_up), 'pd-send-phase',
    'queue leg needs atom:pd_send_phase_seconds (M-PR: ROCm/ATOM#4369 (open))' FROM atom_agentx_collapse_minute
)
SELECT l.leg, n.n AS minutes, l.k AS measured,
  iif(l.k > 0, 'present', l.leg || ' leg ' || coalesce((SELECT c.status FROM cov c WHERE c.family = l.fam
                                                        ORDER BY c.scope LIMIT 1),
                                                       'not measured: ' || l.fallback)) AS status
FROM l, n;

-- The detector's state: 'collapse' (from measured legs only), 'no collapse' (every leg measured; minutes a leg
-- missed are counted), or 'not judged' (a leg never measured); why says which.
CREATE PERFETTO TABLE atom_agentx_collapse_status(state STRING, why STRING, minutes LONG, minutes_not_judged LONG) AS
SELECT CASE WHEN EXISTS (SELECT 1 FROM atom_agentx_collapse) THEN 'collapse'
            WHEN EXISTS (SELECT 1 FROM atom_agentx_collapse_legs WHERE measured = 0) THEN 'not judged'
            ELSE 'no collapse' END AS state,
  (SELECT group_concat(status, '; ') FROM atom_agentx_collapse_legs WHERE measured = 0) AS why,
  (SELECT count(*) FROM atom_agentx_collapse_minute) AS minutes,
  (SELECT count(*) FROM atom_agentx_collapse_minute WHERE wrong_way IS NULL) AS minutes_not_judged
WHERE (SELECT count(*) FROM atom_agentx_collapse_minute) > 0;

-- The chain: which signal moved first. Anchor = the collapse start, else the
-- first minute where >= 2 of the 3 legs hold (a transient). From one minute
-- before the anchor to three after, per signal the first 10 s bin from which it
-- is past its threshold in >= 4 of the next 6 bins (the burst: one bin);
-- ordered by that bin. Scrape signals lag the client ones by <= 10 s, so a
-- same-bin tie between them is not an order.
CREATE PERFETTO TABLE atom_agentx_chain(
  anchor STRING, anchor_minute LONG, signal STRING, first_s DOUBLE, offset_s DOUBLE, at_first DOUBLE, rule STRING
) AS
WITH a AS (
  SELECT coalesce((SELECT start_minute FROM atom_agentx_collapse),
                  (SELECT min(bin) FROM atom_agentx_collapse_minute
                   WHERE coalesce(inflight_up, 0) + coalesce(hit_down, 0) + coalesce(queue_up, 0) >= 2)) AS m,
    iif(EXISTS (SELECT 1 FROM atom_agentx_collapse), 'collapse', 'transient') AS kind
),
r AS (SELECT * FROM atom_agentx_rule),
sess AS (SELECT decode_gap_p50_s AS g50 FROM atom_agentx_session),
mean AS (SELECT finished_per_s AS x FROM atom_agentx_summary),
t AS (SELECT x.* FROM atom_agentx_10s x, a WHERE a.m IS NOT NULL AND x.bin BETWEEN (a.m - 1) * 6 AND (a.m + 3) * 6 + 5),
s AS (
  SELECT 'client turn burst' AS signal, 1 AS once, bin, started_per_s AS v, (started_per_s >= 3 * mean.x) AS bad,
    'requests started per s >= 3 x the window''s finished per s' AS rule FROM t, mean
  UNION ALL SELECT 'in-flight', 0, bin, inflight, (inflight >= r.inflight_of_conc * r.conc), printf('>= %.2f x C%.0f', r.inflight_of_conc, r.conc) FROM t, r
  UNION ALL SELECT 'TTFT p50 s', 0, bin, ttft_p50_s, (ttft_p50_s >= 10), '>= 10 s' FROM t
  UNION ALL SELECT 'producer waiting', 0, bin, p_waiting, (p_waiting >= 100), '>= 100 requests' FROM t
  UNION ALL SELECT 'decode prefix hit', 0, bin, d_hit, (d_hit < r.hit_floor), printf('< %.1f', r.hit_floor) FROM t, r
  UNION ALL SELECT 'decode LRU retention s', 0, bin, d_retention_s, (d_retention_s < sess.g50),
    printf('< the window''s decode-gap p50 %.1f s', sess.g50) FROM t, sess
  UNION ALL SELECT 'pd-send queue ms (worst stage)', 0, bin, pd_queue_ms_max,
    (pd_queue_ms_max >= max(r.queue_ms, r.queue_x_write * pd0_write_ms)), printf('>= max(%.0f ms, %.0f x write)', r.queue_ms, r.queue_x_write) FROM t, r
  UNION ALL SELECT 'pd-send stage 0 utilization', 0, bin, pd0_util, (pd0_util >= 0.9), '>= 0.9 of its workers' FROM t
  UNION ALL SELECT 'producer KV held by finished', 0, bin, p_kv_held_share, (p_kv_held_share >= 0.3), '>= 0.3 of the blocks' FROM t
  UNION ALL SELECT 'kv_blocks gate closed', 0, bin, gate_kv_blocks, (gate_kv_blocks >= 0.2), '>= 0.2 of the bin' FROM t
  UNION ALL SELECT 'decode waiting for KV', 0, bin, d_waiting_kv, (d_waiting_kv >= 20), '>= 20 requests (summed)' FROM t
),
h AS (
  SELECT s.*, sum(bad) OVER (PARTITION BY signal ORDER BY bin ROWS BETWEEN CURRENT ROW AND 5 FOLLOWING) AS bad6,
    count(*) OVER (PARTITION BY signal ORDER BY bin ROWS BETWEEN CURRENT ROW AND 5 FOLLOWING) AS n6
  FROM s
),
first AS (
  SELECT signal, bin, v, rule, row_number() OVER (PARTITION BY signal ORDER BY bin) AS rn
  FROM h WHERE bad AND (once OR bad6 >= min(4, n6))
)
SELECT a.kind AS anchor, a.m AS anchor_minute, signal, bin * 10.0 AS first_s, bin * 10.0 - a.m * 60.0 AS offset_s, v AS at_first, rule
FROM first, a WHERE rn = 1 ORDER BY bin, signal;

-- The chain's signals that no 10 s bin of the window measured (their input absent): 'not measured', never 'not
-- fired' (the gate signal needs atom:prefill_admission_gate_seconds_total, ROCm/ATOM#4369).
CREATE PERFETTO TABLE atom_agentx_chain_unmeasured(signal STRING) AS
WITH x AS (
  SELECT count(started_per_s) AS burst, count(inflight) AS inflight, count(ttft_p50_s) AS ttft, count(p_waiting) AS waiting,
    count(d_hit) AS hit, count(d_retention_s) AS ret, count(pd_queue_ms_max) AS queue, count(pd0_util) AS util,
    count(p_kv_held_share) AS held, count(gate_kv_blocks) AS gate, count(d_waiting_kv) AS wkv
  FROM atom_agentx_10s
)
SELECT signal FROM (
  SELECT 'client turn burst' AS signal, burst AS n FROM x UNION ALL SELECT 'in-flight', inflight FROM x
  UNION ALL SELECT 'TTFT p50 s', ttft FROM x UNION ALL SELECT 'producer waiting', waiting FROM x
  UNION ALL SELECT 'decode prefix hit', hit FROM x UNION ALL SELECT 'decode LRU retention s', ret FROM x
  UNION ALL SELECT 'pd-send queue ms (worst stage)', queue FROM x UNION ALL SELECT 'pd-send stage 0 utilization', util FROM x
  UNION ALL SELECT 'producer KV held by finished', held FROM x UNION ALL SELECT 'kv_blocks gate closed', gate FROM x
  UNION ALL SELECT 'decode waiting for KV', wkv FROM x
) WHERE n = 0;

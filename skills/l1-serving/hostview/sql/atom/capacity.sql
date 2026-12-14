-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.capacity: how far a P/D point is from being bound by GPU compute alone,
-- from the trace's engine metrics and client records (capacity.py adds the
-- run-dir parts: the per-pass fit, the full-step, structural and pipeline
-- ceilings, the decode-slowing loop bound and the Store shrink cause).
-- A = the producer's computed tok/s if its binding PP stage computed all the
-- time (F = 1) at the window's own pass mix: new tokens / the stage's GPU
-- seconds (F x wall). measured / A = F of that stage, by construction.
-- Closed loop (Little on the client): Z = (C - in service) / finished per s is
-- the time a request is out of service (think + client gap); with the producer
-- queue gone a request cycles in latency - queue + Z, so C sustains at most
-- C / that cycle, and the knee N* = A's req/s x that cycle (decode unchanged;
-- capacity.py also lets the decode slow with its batch). C below N*: the
-- loop's demand caps the producer; above it: the producer caps, a higher C
-- only queues. Its decomposition X = N / (R + Z) (R = TTFT + decode) names
-- the term that sets the cycle (atom_cap_little; the card's closed-loop
-- section and the verdict's readout).

INCLUDE PERFETTO MODULE atom.verdict;
INCLUDE PERFETTO MODULE atom.stages;
INCLUDE PERFETTO MODULE atom.stagefit;
INCLUDE PERFETTO MODULE atom.agentx;
INCLUDE PERFETTO MODULE atom.tp_summary;
INCLUDE PERFETTO MODULE atom.thresholds;

-- Every head scrape per producer node (also the import's pad before and after the window): passes, new
-- and context tokens in [ts, ts_next).
CREATE PERFETTO TABLE atom_cap_head_scrape(
  node STRING, ts LONG, ts_next LONG, dt DOUBLE, passes DOUBLE, tok DOUBLE, ctx DOUBLE, in_window BOOL
) AS
WITH r AS (
  SELECT node, ts, min(ts_next) AS ts_next,
    max(iif(track = 'prefill passes/s', value, NULL)) AS pps,
    max(iif(track = 'prefill computed tok/s', value, NULL)) AS tps,
    max(iif(track = 'prefill context tok/s', value, NULL)) AS cps
  FROM _atom_v_raw
  WHERE role = 'scheduler (engine metrics)'
    AND track IN ('prefill passes/s', 'prefill computed tok/s', 'prefill context tok/s')
  GROUP BY node, ts
)
SELECT r.node, r.ts, r.ts_next, (r.ts_next - r.ts) / 1e9 AS dt, r.pps * (r.ts_next - r.ts) / 1e9 AS passes,
  r.tps * (r.ts_next - r.ts) / 1e9 AS tok, r.cps * (r.ts_next - r.ts) / 1e9 AS ctx,
  r.ts >= w.ts AND r.ts_next <= w.ts_end AS in_window
FROM r, atom_window w
WHERE r.ts_next IS NOT NULL AND r.pps IS NOT NULL AND r.tps IS NOT NULL
ORDER BY r.node, r.ts;

-- Every scrape of each producer node's PP stages: device compute / upstream wait shares and steps in
-- [ts, ts_next) (capacity.py counts the steps from the first scrape to align them FIFO to the per-pass log).
CREATE PERFETTO TABLE atom_cap_stage_scrape(
  node STRING, stage LONG, ts LONG, ts_next LONG, dt DOUBLE, f DOUBLE, r DOUBLE, steps DOUBLE, in_window BOOL
) AS
WITH s AS (
  SELECT node, CAST(substr(role, 10, instr(role, ' (') - 10) AS INT) AS stage, ts, min(ts_next) AS ts_next,
    max(iif(track = 'device: compute share', value, NULL)) AS f,
    max(iif(track = 'device: upstream wait share', value, NULL)) AS r,
    max(iif(track = 'steps/s', value, NULL)) AS sps
  FROM _atom_v_raw
  WHERE role GLOB 'PP stage * (engine metrics)'
    AND track IN ('device: compute share', 'device: upstream wait share', 'steps/s')
  GROUP BY node, role, ts
)
SELECT s.node, s.stage, s.ts, s.ts_next, (s.ts_next - s.ts) / 1e9 AS dt, s.f, s.r, s.sps * (s.ts_next - s.ts) / 1e9 AS steps,
  s.ts >= w.ts AND s.ts_next <= w.ts_end AS in_window
FROM s, atom_window w
WHERE s.ts_next IS NOT NULL AND s.f IS NOT NULL AND s.sps IS NOT NULL
ORDER BY s.node, s.stage, s.ts;

-- Per PP stage over the window: atom_stage_fr's F, R, X = 1 - F - R, GPU s, steps and GPU ms/step, the GPU us per
-- new token (the head's new tokens of the window's feed intervals) and its F = 1 rate at the window's mix. R and X
-- are NULL when no interval carries the upstream-wait part (not measured, never 0).
CREATE PERFETTO TABLE atom_cap_stage(
  stage LONG, window_s DOUBLE, f DOUBLE, r DOUBLE, x DOUBLE, gpu_s DOUBLE, steps DOUBLE, ms_step DOUBLE,
  tok DOUBLE, us_tok DOUBLE, rate_f1 DOUBLE
) AS
WITH h AS (SELECT sum(tok_per_s * dt) AS tok FROM atom_v_feed_iv)
SELECT s.stage, s.window_s, s.f, s.r, s.x, s.gpu_s, s.steps, s.ms_step, h.tok,
  iif(h.tok > 0, 1e6 * s.gpu_s / h.tok, NULL) AS us_tok, iif(s.gpu_s > 0, h.tok / s.gpu_s, NULL) AS rate_f1
FROM atom_stage_fr s, h WHERE s.f IS NOT NULL
ORDER BY s.stage;

-- One row: the binding stage (most GPU time per new token), A, the measured computed tok/s and their ratio.
CREATE PERFETTO TABLE atom_cap_a(
  binding_stage LONG, window_s DOUBLE, measured_tok_s DOUBLE, a_tok_s DOUBLE, measured_over_a DOUBLE, us_tok DOUBLE,
  f DOUBLE, r DOUBLE, x DOUBLE
) AS
SELECT stage AS binding_stage, window_s, tok / window_s AS measured_tok_s, rate_f1 AS a_tok_s,
  tok / window_s / rate_f1 AS measured_over_a, us_tok, f, r, x
FROM atom_cap_stage WHERE rate_f1 IS NOT NULL ORDER BY us_tok DESC LIMIT 1;

-- Per PP stage: GPU ms/step = a + b x tok/step + c x ctx/step over the ok 30 s intervals of
-- atom.stagefit (unweighted least squares, the head's composition of the same interval, no
-- pipeline alignment), its R2, standard errors and the range it was fitted on.
CREATE PERFETTO TABLE atom_cap_fit30(
  stage LONG, n LONG, a_ms DOUBLE, b_us DOUBLE, c_ns DOUBLE, se_a_ms DOUBLE, se_b_us DOUBLE, se_c_ns DOUBLE, r2 DOUBLE,
  tok_min DOUBLE, tok_max DOUBLE, ctx_min DOUBLE, ctx_max DOUBLE, corr_tok_ctx DOUBLE
) AS
WITH d AS (
  SELECT stage, tok_step AS t, ctx_step AS c, ms_step AS y FROM atom_sf_stage_iv
  WHERE ok AND ctx_step IS NOT NULL AND ms_step IS NOT NULL
),
m AS (
  SELECT stage, count(*) AS n, avg(t) AS mt, avg(c) AS mc, avg(y) AS my,
    min(t) AS tmin, max(t) AS tmax, min(c) AS cmin, max(c) AS cmax
  FROM d GROUP BY stage
),
s AS (
  SELECT m.*, sum((d.t - m.mt) * (d.t - m.mt)) AS stt, sum((d.c - m.mc) * (d.c - m.mc)) AS scc,
    sum((d.t - m.mt) * (d.c - m.mc)) AS stc, sum((d.t - m.mt) * (d.y - m.my)) AS sty,
    sum((d.c - m.mc) * (d.y - m.my)) AS scy, sum((d.y - m.my) * (d.y - m.my)) AS syy
  FROM d JOIN m USING (stage) GROUP BY stage
),
k AS (
  SELECT s.*, (sty * scc - scy * stc) / (stt * scc - stc * stc) AS b, (scy * stt - sty * stc) / (stt * scc - stc * stc) AS cc,
    stt * scc - stc * stc AS det
  FROM s WHERE n > 3 AND stt * scc - stc * stc > 0
),
e AS (
  SELECT k.stage, sum((d.y - (k.my - k.b * k.mt - k.cc * k.mc) - k.b * d.t - k.cc * d.c)
    * (d.y - (k.my - k.b * k.mt - k.cc * k.mc) - k.b * d.t - k.cc * d.c)) AS sse
  FROM d JOIN k USING (stage) GROUP BY k.stage
)
SELECT k.stage, k.n, k.my - k.b * k.mt - k.cc * k.mc AS a_ms, 1e3 * k.b AS b_us, 1e6 * k.cc AS c_ns,
  sqrt(e.sse / (k.n - 3) * (1.0 / k.n + (k.mt * k.mt * k.scc + k.mc * k.mc * k.stt - 2 * k.mt * k.mc * k.stc) / k.det)) AS se_a_ms,
  1e3 * sqrt(e.sse / (k.n - 3) * k.scc / k.det) AS se_b_us, 1e6 * sqrt(e.sse / (k.n - 3) * k.stt / k.det) AS se_c_ns,
  1 - e.sse / k.syy AS r2, k.tmin AS tok_min, k.tmax AS tok_max, k.cmin AS ctx_min, k.cmax AS ctx_max,
  k.stc / sqrt(k.stt * k.scc) AS corr_tok_ctx
FROM k JOIN e USING (stage)
ORDER BY k.stage;

-- One row: the closed loop. C = the point's concurrency; client: finished per s, mean in service,
-- latency and TTFT; producer: queue s, running s and Store-load park s (atom_ttft_split); think
-- s per request (follow-up turns' think over all requests); the bound with the producer queue gone
-- (decode unchanged), A's req/s (finished per s x A / measured) and the knee N*; the bound and the knee are
-- NULL when more requests are in service than C (Z < 0: requests overlap, not a closed loop of C).
CREATE PERFETTO TABLE atom_cap_loop(
  conc DOUBLE, finished_per_s DOUBLE, inflight DOUBLE, latency_s DOUBLE, ttft_s DOUBLE, z_s DOUBLE,
  think_per_req_s DOUBLE, follow_ups LONG, requests LONG, producer_queue_s DOUBLE, producer_running_s DOUBLE,
  store_park_s DOUBLE, cycle_s DOUBLE, cycle_no_queue_s DOUBLE, bound_req_s DOUBLE, a_req_s DOUBLE, knee DOUBLE,
  measured_over_bound DOUBLE
) AS
WITH c AS (SELECT CAST(EXTRACT_ARG(arg_set_id, 'debug.conc') AS DOUBLE) AS conc FROM slice WHERE name = 'profiling window' LIMIT 1),
th AS (SELECT count(*) AS n, sum(iif(follow_up, 1, 0)) AS fu, sum(iif(follow_up, think_s, 0)) AS think FROM atom_agentx_turn),
x AS (
  SELECT c.conc, s.finished_per_s, s.inflight, s.latency_mean_s AS lat, s.ttft_mean_s AS ttft,
    (c.conc - s.inflight) / s.finished_per_s AS z, th.think / th.n AS think_req, th.fu, th.n,
    t.producer_queue_s AS pq, t.producer_running_s AS prun, t.store_park_s AS park,
    (SELECT measured_over_a FROM atom_cap_a) AS share
  FROM c, atom_agentx_summary s, atom_ttft_split t, th
  WHERE c.conc > 0 AND s.finished_per_s > 0
)
SELECT conc, finished_per_s, inflight, lat AS latency_s, ttft AS ttft_s, z AS z_s, think_req AS think_per_req_s,
  fu AS follow_ups, n AS requests, pq AS producer_queue_s, prun AS producer_running_s, park AS store_park_s,
  lat + z AS cycle_s, lat - pq + z AS cycle_no_queue_s,
  iif(z >= 0 AND lat - pq + z > 0, conc / (lat - pq + z), NULL) AS bound_req_s, finished_per_s / share AS a_req_s,
  iif(z >= 0 AND lat - pq + z > 0, finished_per_s / share * (lat - pq + z), NULL) AS knee,
  iif(z >= 0 AND lat - pq + z > 0, finished_per_s / (conc / (lat - pq + z)), NULL) AS measured_over_bound
FROM x;

-- One row whatever is absent: the closed loop's Little decomposition X = N / (R + Z) of atom_cap_loop. N = the
-- point's client concurrency, R = TTFT + decode (the client's mean latency; decode = latency - TTFT), Z = (N - in
-- service) / X, a request's time out of service (think and client gaps); each term's share of the cycle R + Z, the
-- term that dominates, and the producer queue's share with atom_cap_loop's bound with that queue gone. An absent input
-- leaves its terms NULL and status names it, never a 0.
CREATE PERFETTO TABLE atom_cap_little(
  conc DOUBLE, req_s DOUBLE, little_req_s DOUBLE, inflight DOUBLE, latency_s DOUBLE, ttft_s DOUBLE, decode_s DOUBLE,
  z_s DOUBLE, think_per_req_s DOUBLE, follow_ups LONG, cycle_s DOUBLE, ttft_share DOUBLE, decode_share DOUBLE,
  z_share DOUBLE, dominant STRING, producer_queue_s DOUBLE, queue_share DOUBLE, bound_req_s DOUBLE, status STRING
) AS
WITH i AS (
  SELECT EXISTS (SELECT 1 FROM atom_window) AS win,
    (SELECT CAST(EXTRACT_ARG(arg_set_id, 'debug.conc') AS DOUBLE) FROM slice WHERE name = 'profiling window' LIMIT 1)
      AS n,
    (SELECT finished_per_s FROM atom_agentx_summary) AS x
),
l AS (
  SELECT i.*, c.*, c.latency_s - c.ttft_s AS dec_s, iif(c.z_s >= 0, c.z_s, NULL) AS z,
    iif(c.z_s >= 0, c.cycle_s, NULL) AS cyc
  FROM i LEFT JOIN atom_cap_loop c ON 1
)
SELECT conc, finished_per_s AS req_s, iif(cyc > 0, conc / cyc, NULL) AS little_req_s, inflight, latency_s, ttft_s,
  iif(dec_s >= 0, dec_s, NULL) AS decode_s, z AS z_s, think_per_req_s, follow_ups, cyc AS cycle_s,
  ttft_s / cyc AS ttft_share, iif(dec_s >= 0, dec_s / cyc, NULL) AS decode_share, z / cyc AS z_share,
  iif(ttft_s IS NULL OR dec_s IS NULL OR dec_s < 0 OR z IS NULL OR coalesce(cyc, 0) <= 0, NULL,
      CASE WHEN z >= max(ttft_s, dec_s) THEN 'Z' WHEN dec_s >= ttft_s THEN 'decode' ELSE 'TTFT' END) AS dominant,
  producer_queue_s, producer_queue_s / cyc AS queue_share, bound_req_s,
  nullif(trim(
    iif(win, '', '; no profiling window in the trace')
    || iif(win AND coalesce(n, 0) <= 0, '; N not measured: the profiling window carries no client concurrency '
         || '(conc)', '')
    || iif(win AND coalesce(x, 0) <= 0, '; X not measured: ' || coalesce(
         (SELECT status FROM atom_coverage WHERE family = 'records' AND NOT measured LIMIT 1),
         'no successful client request finished in the window'), '')
    || iif(conc IS NOT NULL AND ttft_s IS NULL, '; TTFT not measured: no successful request that finished in the '
         || 'window carries a TTFT (R stays unsplit)', '')
    || iif(dec_s < 0, printf('; decode not measured: the mean TTFT %.2f s is over the mean latency %.2f s', ttft_s,
         latency_s), '')
    || iif(conc IS NOT NULL AND inflight IS NULL, '; Z not measured: no client ''requests in flight'' track '
         || '(Z = (N - in service) / X)', '')
    || iif(z_s < 0, printf('; Z not measured: more requests in service (%.0f) than N (%.0f): requests overlap in a '
         || 'conversation, the client is not a closed loop of N', inflight, conc), ''),
  '; '), '') AS status
FROM l;

-- The card's closed-loop section (ord 110-111): X = N / (R + Z), the R + Z split, its leading term and the producer
-- queue's share. No reading: demand / latency bound or admission needs the producer's spare against its full rate,
-- which only the verdict has (A at F = 1 overstates it).
CREATE PERFETTO TABLE atom_cap_little_card(ord LONG, section STRING, item STRING, value STRING, note STRING) AS
SELECT 110 AS ord, 'closed loop X = N / (R + Z)' AS section, 'X = N / (R + Z)' AS item,
  iif(little_req_s IS NULL, 'not measured', printf('%.3f req/s = %.0f / (%.2f + %.2f s)', little_req_s, conc, latency_s,
    z_s)) AS value,
  iif(little_req_s IS NULL, status, printf('measured X %.3f req/s; N the client concurrency, R the client''s mean '
    || 'latency (TTFT %s + decode %s), Z = (N - %.1f in service) / X: out of service (%s)', req_s,
    iif(ttft_s IS NULL, 'not measured', printf('%.2f s', ttft_s)),
    iif(decode_s IS NULL, 'not measured', printf('%.2f s', decode_s)), inflight,
    iif(coalesce(follow_ups, 0) = 0, 'no follow-up turns: think not measured', printf('think %.2f s a request',
      think_per_req_s))) || coalesce('; ' || status, '')) AS note
FROM atom_cap_little
UNION ALL
SELECT 111, 'closed loop X = N / (R + Z)', 'R + Z split',
  iif(dominant IS NULL, 'not measured', printf('%s leads: TTFT %.1f%% · decode %.1f%% · Z %.1f%% of R + Z = %.2f s',
    dominant, 100 * ttft_share, 100 * decode_share, 100 * z_share, cycle_s)),
  iif(dominant IS NULL, coalesce(status, 'not measured'), iif(producer_queue_s IS NULL,
    'producer queue not measured (no atom:request_queue_time_seconds of the prefill server)',
    printf('producer queue %.2f s = %.1f%% of R + Z; with it gone the loop bound is %s', producer_queue_s,
      100 * queue_share, iif(bound_req_s IS NULL, 'not measured', printf('%.3f req/s (%+.1f%%)', bound_req_s,
        100 * (bound_req_s / req_s - 1))))) || '; demand / latency bound or admission: the verdict''s closed-loop line')
FROM atom_cap_little;

-- The card's rows (ord 1800..1819): A and measured / A, the binding stage's 30 s fit, the closed loop.
CREATE PERFETTO TABLE atom_capacity_card(ord LONG, section STRING, item STRING, value STRING, note STRING) AS
SELECT 1800 AS ord, 'capacity' AS section, 'compute-bound rate A' AS item,
  printf('%,d new tok/s (stage %d, %.3f us/new tok); measured %,d = %.1f%% of A', CAST(round(a_tok_s) AS INT),
    binding_stage, us_tok, CAST(round(measured_tok_s) AS INT), 100 * measured_over_a) AS value,
  printf('A = new tokens / the binding stage''s GPU s (F x wall) at the window''s own pass mix; measured / A = its F '
    || '(%s); full-step and pipeline ceilings: capacity.py',
    iif(r IS NULL, 'R upstream wait and X other not measured: no upstream-wait part', printf('R %.3f upstream wait, X %.3f other', r, x)))
    AS note
FROM atom_cap_a
UNION ALL
SELECT 1801, 'capacity', printf('stage %d pass time (30 s fit)', f.stage),
  printf('%.1f ms + %.3f us/new tok + %.1f ns/ctx tok; R2 %.3f', f.a_ms, f.b_us, f.c_ns, f.r2),
  iif(f.r2 < atom_th('fit_r2'), printf('POOR FIT (R2 < %g): the stage''s time does not follow its tokens; ', atom_th('fit_r2')), '')
    || printf('%d intervals; a +- %.1f ms, b +- %.3f us; tok/step %,d..%,d, ctx/step %,d..%,d (valid there); '
    || 'corr(tok, ctx) %.2f', f.n, f.se_a_ms, f.se_b_us, CAST(f.tok_min AS INT), CAST(f.tok_max AS INT),
    CAST(f.ctx_min AS INT), CAST(f.ctx_max AS INT), f.corr_tok_ctx)
FROM atom_cap_fit30 f JOIN atom_cap_a a ON f.stage = a.binding_stage
UNION ALL
SELECT 1810, 'capacity', 'closed loop (Little)',
  printf('C %.0f: %.1f in service, %.3f req/s, out of service Z %.2f s (%s); bound with the producer '
    || 'queue gone %.2f req/s (measured %.1f%% of it)', conc, inflight, finished_per_s, z_s,
    iif(coalesce(follow_ups, 0) = 0, 'no follow-up turns: think not measured', printf('think %.2f s/request', think_per_req_s)),
    bound_req_s, 100 * measured_over_bound),
  printf('cycle %.2f s = latency %.2f + Z %.2f; queue %.2f s (Store-load park %s of it), running %s; decode held at '
    || 'its current step time (capacity.py also lets it slow)', cycle_s, latency_s, z_s, producer_queue_s,
    iif(store_park_s IS NULL, 'not measured (no atom:requests_parked_kv_load)', printf('%.2f s', store_park_s)),
    iif(producer_running_s IS NULL, 'not measured (no atom:requests_running)', printf('%.2f s', producer_running_s)))
FROM atom_cap_loop WHERE bound_req_s IS NOT NULL
UNION ALL
SELECT 1811, 'capacity', 'knee N*',
  printf('%.0f (C %.0f: %s)', knee, conc,
    CASE WHEN conc < 0.95 * knee THEN 'below: the loop''s demand caps the producer, a higher C can still add'
         WHEN conc > 1.05 * knee THEN 'above: the producer caps, a higher C only queues'
         ELSE 'at the knee' END),
  printf('N* = A''s %.2f req/s x the cycle without the producer queue %.2f s', a_req_s, cycle_no_queue_s)
FROM atom_cap_loop WHERE knee IS NOT NULL
UNION ALL
SELECT 1800, 'capacity', 'compute-bound rate A', 'not measured', 'no PP stage engine metrics in the window'
  || coalesce('; ' || (SELECT status FROM atom_coverage WHERE family = 'pp-stage' AND NOT measured LIMIT 1), '')
WHERE NOT EXISTS (SELECT 1 FROM atom_cap_a)
UNION ALL
SELECT 1801, 'capacity', printf('stage %d pass time (30 s fit)', binding_stage), 'not measured',
  'no ok 30 s interval with context tok/s for this stage (atom.stagefit): capacity.py fits the per-pass log'
FROM atom_cap_a WHERE NOT EXISTS (SELECT 1 FROM atom_cap_fit30 f WHERE f.stage = atom_cap_a.binding_stage)
UNION ALL
SELECT 1810, 'capacity', 'closed loop (Little)', 'not measured',
  CASE WHEN NOT EXISTS (SELECT 1 FROM atom_cap_loop) THEN 'no client records or no point concurrency in the trace'
    WHEN (SELECT z_s FROM atom_cap_loop) < 0 THEN (SELECT printf('more requests in service (%.0f) than the point''s C (%.0f): '
      || 'requests overlap in a conversation, the client is not a closed loop of C', inflight, conc) FROM atom_cap_loop)
    WHEN (SELECT producer_queue_s FROM atom_cap_loop) IS NULL THEN 'producer queue time not measured (no '
      || 'atom:request_queue_time_seconds of the prefill server): no cycle without the producer queue'
    ELSE 'no cycle without the producer queue (latency - queue + Z <= 0)' END
WHERE NOT EXISTS (SELECT 1 FROM atom_cap_loop WHERE bound_req_s IS NOT NULL);

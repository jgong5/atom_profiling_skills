-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.metrics: one long-format table per trace (atom_metrics) for run-vs-run
-- comparison (python -m hostview compare A B). One row per (metric, scope):
-- scope is stable across runs (stage k, the node's role tag P / D0 / D1, a
-- process label, a gate), host is the node's host (<host>) apart from it, so a
-- node swap shows as a host change and not as a new row. value is a window
-- mean (or a ratio of window means); kind is share (fraction of wall),
-- rate (1/s), time, level (a mean count), clock, cores, count or flag
-- (1 = true; a flag row that is absent is false). better: +1 higher is better,
-- -1 lower is better, 0 no direction. Counter tracks are emitted generically
-- (metric = the track name, kind / unit / better from atom_metric_rule), so a
-- track a newer importer adds appears without editing this file; tracks on a
-- process role no section reads land in 'other counters'. Every row names its
-- source view. Rows whose value is NULL are dropped. The engine rows compare
-- reads beside these (atom_metrics_engine) keep a NULL value with the series
-- that is absent, so a build that gains a metric reads 'not comparable', not a
-- change.

INCLUDE PERFETTO MODULE atom.cpu;
INCLUDE PERFETTO MODULE atom.pp;
INCLUDE PERFETTO MODULE atom.requests;
INCLUDE PERFETTO MODULE atom.decode;
INCLUDE PERFETTO MODULE atom.scheduler;
INCLUDE PERFETTO MODULE atom.stages;
INCLUDE PERFETTO MODULE atom.pdsend;
INCLUDE PERFETTO MODULE atom.gc;
INCLUDE PERFETTO MODULE atom.router;
INCLUDE PERFETTO MODULE atom.gpu;
INCLUDE PERFETTO MODULE atom.health;
INCLUDE PERFETTO MODULE atom.stagefit;
INCLUDE PERFETTO MODULE atom.decode_bins;

-- "P-<host>" -> "P" (the node's role tag; '' -> 'run'), and -> "<host>" (its host); a server key of a node that runs
-- several servers, "S0-<host>/srv1", -> "S0/srv1" and "<host>".
CREATE PERFETTO FUNCTION atom_node_role(node STRING) RETURNS STRING AS
SELECT CASE WHEN coalesce($node, '') = '' THEN 'run'
            WHEN instr($node, '-') > 0 THEN substr($node, 1, instr($node, '-') - 1)
              || iif(instr($node, '/') > 0, substr($node, instr($node, '/')), '')
            ELSE $node END;

CREATE PERFETTO FUNCTION atom_node_host(node STRING) RETURNS STRING AS
SELECT CASE WHEN instr(coalesce($node, ''), '-') = 0 THEN ''
            WHEN instr($node, '/') > 0 THEN substr($node, instr($node, '-') + 1, instr($node, '/') - instr($node, '-') - 1)
            ELSE substr($node, instr($node, '-') + 1) END;

-- Counter track name -> kind, unit, better (first match by prio).
CREATE PERFETTO TABLE atom_metric_rule(prio LONG, pattern STRING, kind STRING, unit STRING, better LONG) AS
SELECT column1 AS prio, column2 AS pattern, column3 AS kind, column4 AS unit, column5 AS better FROM (VALUES
  (0, 'kfd evicted share*', 'share', 'fraction', -1),  -- before rule 28 '*evicted*' (GiB/s)
  (1, 'admission gate closed share*', 'share', 'fraction', -1),
  (2, 'admission stops/s*', 'rate', '1/s', -1),
  (3, 'deferred free held*', 'level', 'requests', -1),
  (4, 'requests_deferred_free', 'level', 'requests', -1),
  (5, 'requests_parked_kv_load', 'level', 'requests', -1),
  (6, '*waiting*', 'level', 'requests', -1),
  (7, 'admission queued', 'level', 'requests', -1),
  (8, '*error*', 'rate', '1/s', -1),
  (9, '*held by finished*', 'share', 'fraction', -1),
  (10, '*queue seconds/s*', 'level', 'requests', -1),
  (11, 'prefix cache evicted blocks/s', 'rate', 'blocks/s', -1),
  (12, '*tok/s', 'rate', 'tok/s', 0),
  (13, '* prefix match ratio*', 'share', 'ratio', 1),
  (14, '*hit*', 'share', 'ratio', 1),
  (15, 'route * tokens/s', 'rate', 'tok/s', 0),
  (16, 'route * per s', 'rate', '1/s', 0),
  (17, 'route * share', 'share', 'fraction', 0),
  (18, 'route *', 'level', '', 0),
  (19, '*ttft s*', 'time', 's', -1),
  (20, '*tpot ms*', 'time', 'ms', -1),
  (21, '*duration s*', 'time', 's', -1),
  (22, 'device: upstream wait share', 'share', 'fraction', -1),
  (23, '*recv wait share', 'share', 'fraction', -1),
  (24, 'reporter: *wait share', 'share', 'fraction', -1),
  (25, 'pd-send * ms/send', 'time', 'ms', -1),
  (26, 'pd-send sends/s', 'rate', '1/s', 0),
  (27, 'P->D kv transfers in flight', 'level', 'transfers', -1),
  (28, '*evicted*', 'rate', 'GiB/s', -1),
  (29, 'gc pause share', 'share', 'fraction', -1),
  (30, 'gc pause ms/s*', 'time', 'ms/s', -1),
  (31, 'gc collections/s*', 'rate', '1/s', 0),
  (32, 'decode batch rows/s*', 'rate', 'rows/s', 1),
  (33, 'steps/s', 'rate', '1/s', 1),
  (34, 'decode steps/s', 'rate', '1/s', 1),
  (34, 'preemptions/s', 'rate', '1/s', -1),
  (35, 'requests finished/s', 'rate', '1/s', 1),
  (36, 'requests/s', 'rate', '1/s', 1),
  (37, '*tokens/s*', 'rate', 'tok/s', 1),
  (38, '*GiB', 'level', 'GiB', 0),
  (39, 'requests_running', 'level', 'requests', 0),
  (40, 'requests running', 'level', 'requests', 0),
  (41, '*ratio*', 'share', 'ratio', 0),
  (42, '*share*', 'share', 'fraction', 0),
  (43, '*/s*', 'rate', '1/s', 0),
  (99, '*', 'level', '', 0)
);

-- The producer node's host (stage rows carry it).
CREATE PERFETTO TABLE _atom_m_p(host STRING) AS
SELECT coalesce((SELECT atom_node_host(node) FROM atom_process WHERE node GLOB 'P-*' LIMIT 1), '') AS host;

-- Client requests: latency, TPOT (decode time per output token after the first).
CREATE PERFETTO TABLE _atom_m_req(lat_s DOUBLE, tpot_ms DOUBLE) AS
SELECT dur / 1e9 AS lat_s,
  iif(osl > 1 AND ttft_ms IS NOT NULL, (dur / 1e6 - ttft_ms) / (osl - 1), NULL) AS tpot_ms
FROM atom_request_ok;

CREATE PERFETTO FUNCTION _atom_m_lat_pct(p DOUBLE) RETURNS DOUBLE AS
SELECT lat_s FROM _atom_m_req ORDER BY lat_s
LIMIT 1 OFFSET (SELECT max(CAST(ceil($p * count(*)) AS INT) - 1, 0) FROM _atom_m_req);

CREATE PERFETTO FUNCTION _atom_m_tpot_pct(p DOUBLE) RETURNS DOUBLE AS
SELECT tpot_ms FROM _atom_m_req WHERE tpot_ms IS NOT NULL ORDER BY tpot_ms
LIMIT 1 OFFSET (SELECT max(CAST(ceil($p * count(*)) AS INT) - 1, 0) FROM _atom_m_req WHERE tpot_ms IS NOT NULL);

-- Client totals: tokens over the requests' span (cached = the prompt tokens the
-- server reported as cache reads: prefix hits in HBM or the Store). The cached rows are NULL
-- when no record carries cached tokens (not measured, never a 0 share).
CREATE PERFETTO TABLE _atom_m_client(
  requests LONG, span_s DOUBLE, req_per_s DOUBLE, isl_tok_s DOUBLE, uncached_tok_s DOUBLE, out_tok_s DOUBLE,
  cached_share DOUBLE, uncached_per_req DOUBLE
) AS
SELECT count(*) AS requests, s.span_s, count(*) / s.span_s AS req_per_s,
  sum(isl) / s.span_s AS isl_tok_s,
  iif(count(cached_tokens) = 0, NULL, sum(isl - coalesce(cached_tokens, 0)) / s.span_s) AS uncached_tok_s,
  sum(osl) / s.span_s AS out_tok_s,
  iif(count(cached_tokens) = 0, NULL, sum(coalesce(cached_tokens, 0)) * 1.0 / nullif(sum(isl), 0)) AS cached_share,
  iif(count(cached_tokens) = 0, NULL, sum(isl - coalesce(cached_tokens, 0)) * 1.0 / count(*)) AS uncached_per_req
FROM atom_request_ok, (SELECT span_s FROM atom_request_summary) s
WHERE (SELECT requests FROM atom_request_summary) > 0;

-- Every counter-track mean with its section, scope and host; kind / unit / better from atom_metric_rule.
CREATE PERFETTO TABLE _atom_m_counter(section STRING, metric STRING, scope STRING, host STRING, value DOUBLE, source STRING) AS
SELECT
  CASE WHEN role GLOB 'PP stage * (engine metrics)' THEN 'producer PP stage'
       WHEN role = 'scheduler (engine metrics)' THEN 'producer scheduler'
       WHEN role = 'decode engine (engine metrics)' THEN 'decode'
       WHEN role = 'router (metrics)' THEN 'router'
       WHEN role = 'Store masters (metrics)' THEN 'Store'
       ELSE 'other counters' END AS section,
  track AS metric,
  CASE WHEN role GLOB 'PP stage * (engine metrics)'
         THEN 'stage ' || substr(role, length('PP stage ') + 1, instr(substr(role, length('PP stage ') + 1), ' ') - 1)
       WHEN role IN ('scheduler (engine metrics)', 'decode engine (engine metrics)', 'router (metrics)', 'Store masters (metrics)')
         THEN atom_node_role(node)
       ELSE atom_node_role(node) || ' · ' || role END AS scope,
  atom_node_host(node) AS host, mean AS value, 'atom_proc_counter_mean' AS source
FROM atom_proc_counter_mean
WHERE NOT (
  -- read by other sections (OS process CPU, GC, GPU, node, client, atom.ledger) or biased (a mean of 10 s ratios)
  track IN ('cpu cores', 'run-queue wait ms/s', 'threads') OR track GLOB 'gc *' OR track GLOB 'agg *'
  OR role GLOB 'PP stage * GPU (*)' OR role GLOB 'node (*)' OR role GLOB '* (GC metrics)'
  OR role GLOB 'requests (aiperf*'
  -- per-second counts and maxima from the client's start: their own rows below (per phase, incidents)
  OR role = 'router / client health'
  OR (role GLOB 'PP stage * (engine metrics)' AND track = 'gpu forward ms/step')
  OR (role = 'decode engine (engine metrics)'
      AND track IN ('gpu forward ms/step (tp_rank 0)', 'decode batch (mean, dp_rank 0)', 'P->D kv transfer s (mean)',
                    'decode batches/s (dp_rank 0)', 'gpu forwards/s (tp_rank 0)', 'P->D kv transfers in flight'))
  -- each Store master's own tracks: summed below (one signal, not eight)
  OR (role = 'Store masters (metrics)' AND (track GLOB 'store[0-9]* allocated GiB' OR track GLOB 'store[0-9]* evicted GiB/s'))
);

-- Loop threads with a stable scope ("P · TP0 (stage 3)", "D0 · EngineCore").
CREATE PERFETTO TABLE _atom_m_loop(
  scope STRING, host STRING, steps LONG, step_mean_ms DOUBLE, host_share DOUBLE, compute_wait DOUBLE, upstream_wait DOUBLE,
  downstream_wait DOUBLE, other_wait DOUBLE, idle DOUBLE, gc DOUBLE, outside_spans DOUBLE
) AS
SELECT atom_node_role(node) || ' · ' || substr(process, instr(process, ' · ') + 3) AS scope, atom_node_host(node) AS host,
  steps, step_mean_ms, host + step_untracked AS host_share, compute_wait, upstream_wait, downstream_wait, other_wait, idle, gc,
  outside_spans
FROM atom_loop_split;

CREATE PERFETTO TABLE atom_metrics(
  section STRING, metric STRING, scope STRING, host STRING, value DOUBLE, unit STRING, kind STRING, better LONG,
  source STRING
) AS
WITH win AS (SELECT dur / 1e9 AS s FROM atom_window),
cl AS (SELECT * FROM _atom_m_client),
p AS (SELECT host FROM _atom_m_p),
rh AS (SELECT atom_node_host(node) AS host FROM atom_process WHERE label = 'router / client health' LIMIT 1),
rhs AS (SELECT s.*, rh.host FROM atom_router_health_summary s, rh WHERE s.phase IN ('warm-up', 'window')),
rows AS (
-- run: the point's result (profiling window args: AIPerf records by the InferenceX method, else AIPerf's own
-- total_token_throughput, never compared with each other) and the client's requests
SELECT 'run' AS section, 'tok/s/GPU (AIPerf records, InferenceX method)' AS metric, 'run' AS scope, '' AS host,
  EXTRACT_ARG(arg_set_id, 'debug.tok_s_gpu') AS value, 'tok/s' AS unit, 'rate' AS kind, 1 AS better,
  'profiling window args' AS source
FROM slice WHERE name = 'profiling window'
UNION ALL SELECT 'run', 'total tok/s (AIPerf total_token_throughput; interactivity.py absent)', 'run', '',
  EXTRACT_ARG(arg_set_id, 'debug.aiperf_total_tok_s'), 'tok/s', 'rate', 1, 'profiling window args'
FROM slice WHERE name = 'profiling window' AND EXTRACT_ARG(arg_set_id, 'debug.tok_s_gpu') IS NULL
UNION ALL SELECT 'run', 'concurrency', 'run', '', EXTRACT_ARG(arg_set_id, 'debug.conc'), 'sessions', 'level', 0,
  'profiling window args' FROM slice WHERE name = 'profiling window'
UNION ALL SELECT 'run', 'requests', 'run', '', requests, 'requests', 'count', 0, 'atom_request_summary' FROM cl
UNION ALL SELECT 'run', 'errors (client records)', 'run', '', errors, 'requests', 'count', -1, 'atom_request_summary'
  FROM atom_request_summary WHERE requests + errors > 0
-- the point's engine-log events in the window (a skill run's sysprof-point.json events_<name>)
UNION ALL SELECT 'run', 'event ' || substr(a.key, length('debug.events_') + 1), 'run', '', a.int_value, 'count', 'count', -1,
  'profiling window args'
FROM slice s JOIN args a USING (arg_set_id)
WHERE s.name = 'profiling window' AND a.key GLOB 'debug.events_*' AND a.int_value IS NOT NULL
UNION ALL SELECT 'run', 'req/s (client)', 'run', '', req_per_s, '1/s', 'rate', 1, 'atom_request_summary' FROM cl
UNION ALL SELECT 'run', 'output tok/s (client)', 'run', '', out_tok_s, 'tok/s', 'rate', 1, 'atom_request' FROM cl
UNION ALL SELECT 'run', 'prompt tok/s (client)', 'run', '', isl_tok_s, 'tok/s', 'rate', 1, 'atom_request' FROM cl
UNION ALL SELECT 'run', 'prompt cached share (client)', 'run', '', cached_share, 'fraction', 'share', 1, 'atom_request' FROM cl
UNION ALL SELECT 'run', 'uncached prompt tok/s (client, ~ producer computed)', 'run', '', uncached_tok_s, 'tok/s', 'rate', 0,
  'atom_request' FROM cl
UNION ALL SELECT 'run', 'uncached prompt tokens / request', 'run', '', uncached_per_req, 'tokens', 'level', 0, 'atom_request' FROM cl
UNION ALL SELECT 'run', 'ISL mean', 'run', '', isl_mean, 'tokens', 'level', 0, 'atom_request_summary' FROM atom_request_summary WHERE requests > 0
UNION ALL SELECT 'run', 'OSL mean', 'run', '', osl_mean, 'tokens', 'level', 0, 'atom_request_summary' FROM atom_request_summary WHERE requests > 0
UNION ALL SELECT 'run', 'TTFT p50', 'run', '', ttft_p50_s, 's', 'time', -1, 'atom_request_summary' FROM atom_request_summary WHERE requests > 0
UNION ALL SELECT 'run', 'TTFT p90', 'run', '', ttft_p90_s, 's', 'time', -1, 'atom_request_summary' FROM atom_request_summary WHERE requests > 0
UNION ALL SELECT 'run', 'latency mean', 'run', '', avg(lat_s), 's', 'time', -1, 'atom_request' FROM _atom_m_req HAVING count(*) > 0
UNION ALL SELECT 'run', 'latency p90', 'run', '', _atom_m_lat_pct(0.9), 's', 'time', -1, 'atom_request' WHERE EXISTS (SELECT 1 FROM _atom_m_req)
UNION ALL SELECT 'run', 'TPOT mean', 'run', '', avg(tpot_ms), 'ms', 'time', -1, 'atom_request' FROM _atom_m_req HAVING count(tpot_ms) > 0
UNION ALL SELECT 'run', 'TPOT p90', 'run', '', _atom_m_tpot_pct(0.9), 'ms', 'time', -1, 'atom_request'
  WHERE EXISTS (SELECT 1 FROM _atom_m_req WHERE tpot_ms IS NOT NULL)
UNION ALL SELECT 'run', 'requests in flight (client)', 'run', '', mean, 'requests', 'level', 0, 'atom_proc_counter_mean'
  FROM atom_proc_counter_mean WHERE role GLOB 'requests (aiperf*' AND track = 'requests in flight'
UNION ALL SELECT 'run', 'export problems', 'run', '', count(*), 'problems', 'count', -1, 'atom_export_problem' FROM atom_export_problem
-- validity (the verdict's V1): the worst GPU process's KFD queue-eviction share of the window; > 0.01 = not a perf result
UNION ALL SELECT 'run', 'GPU process KFD evicted share (worst process)', 'run', '', max(share), 'fraction', 'share', -1,
  'atom_health_eviction' FROM atom_health_eviction HAVING count(*) > 0

-- every counter track of the engine / router / Store processes (generic; rules give the direction)
UNION ALL
SELECT c.section, c.metric, c.scope, c.host, c.value, r.unit, r.kind, r.better, c.source
FROM _atom_m_counter c JOIN atom_metric_rule r
  ON c.metric GLOB r.pattern AND r.prio = (SELECT min(prio) FROM atom_metric_rule WHERE c.metric GLOB pattern)

-- router / client health in the phases with client traffic (atom.router): incident counts, 0 unless the run had one (e.g. a
-- warm-up GoAway burst), so vs a trace without them only real incidents read one-sided; NULL where a source was not recorded
UNION ALL SELECT 'router / client health', '5xx responses', phase, host, c5xx, 'responses', 'count', -1,
  'atom_router_health_summary' FROM rhs
UNION ALL SELECT 'router / client health', 'failed upstream attempts', phase, host, attempt_failures, 'attempts', 'count', -1,
  'atom_router_health_summary' FROM rhs
UNION ALL SELECT 'router / client health', 'GoAway (failed upstream attempts)', phase, host, goaway, 'attempts', 'count', -1,
  'atom_router_health_summary' FROM rhs
UNION ALL SELECT 'router / client health', 'Session failures', phase, host, session_failures, 'failures', 'count', -1,
  'atom_router_health_summary' FROM rhs
UNION ALL SELECT 'router / client health', 'aiperf ERROR lines', phase, host, aiperf_errors, 'lines', 'count', -1,
  'atom_router_health_summary' FROM rhs
UNION ALL SELECT 'router / client health', 'seconds waiting for a CPU (run-queue router / client >= 100 ms, API server >= 250 ms)',
  phase, host, iif(coalesce(router_runq_max_ms, api_runq_max_ms, client_runq_max_ms) IS NULL, NULL, burst_seconds), 's', 'count', -1,
  'atom_router_health_summary' FROM rhs
UNION ALL SELECT 'router / client health', 'seconds the client event loop ran >= 350 ms late', phase, host,
  iif(loop_late_max_ms IS NULL, NULL, loop_late_seconds), 's', 'count', -1, 'atom_router_health_summary' FROM rhs
UNION ALL SELECT 'router / client health', 'seconds with a client send delay >= 1 s', s.phase, rh.host,
  iif(count(s.send_delay_ms) = 0, NULL, sum(s.flags GLOB '*send delay*')), 's', 'count', -1, 'atom_router_health_second'
FROM atom_router_health_second s, rh WHERE s.phase IN ('warm-up', 'window') GROUP BY s.phase
-- the window's client errors only past S7 (finding 16's rule): within it, two runs read alike
UNION ALL SELECT 'router / client health', 'client errors per request (past S7: > 1e-4 or a 5xx)', phase, host, errors_per_request,
  'errors/request', 'level', -1, 'atom_router_health_summary'
FROM rhs WHERE phase = 'window' AND (c5xx > 0 OR errors_per_request > 1e-4)

-- producer PP stage: GPU time per step (ratio of means), idle, GPU per token, pd-send sends in service
-- (Little: the mean number of sends being served; over the pool's workers it is the pool's utilization)
UNION ALL SELECT 'producer PP stage', 'GPU ms/step', printf('stage %d', stage), p.host, gpu_ms_per_step, 'ms', 'time', -1,
  'atom_pp_stage_loop' FROM atom_pp_stage_loop, p
UNION ALL SELECT 'producer PP stage', 'device idle share', printf('stage %d', stage), p.host, idle, 'fraction', 'share', 0,
  'atom_pp_stage' FROM atom_pp_stage, p
UNION ALL SELECT 'producer PP stage', 'GPU us/token (client uncached tokens)', printf('stage %d', s.stage), p.host,
  s.compute * 1e6 / cl.uncached_tok_s, 'us', 'time', -1, 'atom_pp_stage, atom_request'
FROM atom_pp_stage s, cl, p WHERE cl.uncached_tok_s > 0
UNION ALL SELECT 'producer PP stage', 'pd-send sends in service (Little: sends/s x lookup+write+notify)', printf('stage %d', stage), p.host,
  pd_sends_per_s * (coalesce(pd_write_ms, 0) + coalesce(pd_notify_ms, 0)
    + coalesce((SELECT m.mean FROM atom_proc_counter_mean m WHERE m.role = printf('PP stage %d (engine metrics)', s.stage)
                AND m.track = 'pd-send lookup ms/send'), 0)) / 1000,
  'sends', 'level', -1, 'atom_pp_stage' FROM atom_pp_stage s, p WHERE pd_sends_per_s IS NOT NULL

-- producer (whole pipeline)
UNION ALL SELECT 'producer', 'GPU us/token, busiest stage (client uncached tokens)', 'P', p.host,
  max(s.compute) * 1e6 / cl.uncached_tok_s, 'us', 'time', -1, 'atom_pp_stage, atom_request'
FROM atom_pp_stage s, cl, p WHERE cl.uncached_tok_s > 0 HAVING count(s.compute) > 0
UNION ALL SELECT 'producer', 'GPU us/token, busiest stage (engine computed tokens)', 'P', p.host,
  max(s.compute) * 1e6 / c.mean, 'us', 'time', -1, 'atom_pp_stage, atom_proc_counter_mean'
FROM atom_pp_stage s, p, atom_proc_counter_mean c
WHERE c.role = 'scheduler (engine metrics)' AND c.track = 'prefill computed tok/s' AND c.mean > 0 HAVING count(s.compute) > 0
UNION ALL SELECT 'producer', 'busiest stage compute share', 'P', p.host, max(compute), 'fraction', 'share', 0, 'atom_pp_stage'
FROM atom_pp_stage, p HAVING count(compute) > 0
UNION ALL SELECT 'producer', 'uncached tokens / step (client tokens / stage 0 steps)', 'P', p.host,
  cl.uncached_tok_s / l.steps_per_s, 'tokens', 'level', 0, 'atom_pp_stage_loop, atom_request'
FROM atom_pp_stage_loop l, cl, p WHERE l.stage = 0 AND l.steps_per_s > 0
-- step composition over the ok 30 s intervals (atom.stagefit, the stage fit's inputs; dropped without context tracks)
UNION ALL SELECT 'producer', 'prompt tokens / step (ok 30 s intervals)', 'P', p.host, tok_step, 'tokens', 'level', 0, 'atom_sf_stage'
FROM atom_sf_stage, p WHERE stage = 0
UNION ALL SELECT 'producer', 'context tokens / step (ok 30 s intervals)', 'P', p.host, ctx_step, 'tokens', 'level', 0, 'atom_sf_stage'
FROM atom_sf_stage, p WHERE stage = 0
UNION ALL SELECT 'producer', 'deferred free held, all legs', 'P', p.host, sum(mean_held), 'requests', 'level', -1,
  'atom_deferred_free_legs' FROM atom_deferred_free_legs, p HAVING count(*) > 0
UNION ALL SELECT 'producer', 'finished share of requests holding KV (deferred free / (running + deferred free))', 'P', p.host,
  d.mean / (d.mean + r.mean), 'fraction', 'share', -1, 'atom_producer_queues'
FROM atom_producer_queues d, atom_producer_queues r, p
WHERE d.track = 'requests_deferred_free' AND r.track = 'requests_running' AND d.mean + r.mean > 0

-- prefix caches and queues (tracks the kit importer adds from the engine scrape and the decodes'
-- '[Cache Pool]' log; NULL, so dropped, on traces without them): ratios of window means
UNION ALL SELECT 'producer', 'prefix hit share ' || iif(h.track GLOB '*HBM*', 'HBM', 'Store') || ' (of prompt tokens)', 'P',
  atom_node_host(h.node), h.mean / t.mean, 'fraction', 'share', 1, 'atom_proc_counter_mean'
FROM atom_proc_counter_mean h JOIN atom_proc_counter_mean t USING (process)
WHERE h.role = 'scheduler (engine metrics)' AND h.track IN ('prefix hit HBM tok/s', 'prefix hit Store tok/s')
  AND t.track = 'prompt tokens/s (incl. cached)' AND t.mean > 0
UNION ALL SELECT iif(q.role = 'scheduler (engine metrics)', 'producer', 'decode'), 'request queue s (queue seconds/s / queued/s)',
  atom_node_role(q.node), atom_node_host(q.node), q.mean / n.mean, 's', 'time', -1, 'atom_proc_counter_mean'
FROM atom_proc_counter_mean q JOIN atom_proc_counter_mean n USING (process)
WHERE q.role IN ('scheduler (engine metrics)', 'decode engine (engine metrics)') AND q.track = 'request queue seconds/s'
  AND n.track = 'requests queued/s' AND n.mean > 0
UNION ALL SELECT 'decode', 'prefix hit (cached / prompt tokens)', atom_node_role(c.node), atom_node_host(c.node), c.mean / t.mean,
  'fraction', 'share', 1, 'atom_proc_counter_mean'
FROM atom_proc_counter_mean c JOIN atom_proc_counter_mean t USING (process)
WHERE c.role = 'decode engine (engine metrics)' AND c.track = 'prefix cached tok/s' AND t.track = 'prompt tokens/s' AND t.mean > 0
UNION ALL SELECT 'decode', 'prefix cache LRU retention s (retained blocks / evicted per s)', atom_node_role(r.node), atom_node_host(r.node),
  r.mean / e.mean, 's', 'time', 1, 'atom_proc_counter_mean'
FROM atom_proc_counter_mean r JOIN atom_proc_counter_mean e USING (process)
WHERE r.role = 'decode engine (engine metrics)' AND r.track = 'prefix cache retained blocks'
  AND e.track = 'prefix cache evicted blocks/s' AND e.mean > 0
UNION ALL SELECT 'P->D transfer', 'decode prefix hit, all decodes (cached / prompt tokens)', 'run', '',
  sum(iif(track = 'prefix cached tok/s', mean, 0)) / sum(iif(track = 'prompt tokens/s', mean, 0)), 'fraction', 'share', 1,
  'atom_proc_counter_mean'
FROM atom_proc_counter_mean WHERE role = 'decode engine (engine metrics)'
HAVING count(iif(track = 'prefix cached tok/s', 1, NULL)) > 0 AND sum(iif(track = 'prompt tokens/s', mean, 0)) > 0
UNION ALL SELECT 'P->D transfer', 'prompt Ktokens/request the decodes did not hold', 'run', '',
  (sum(iif(track = 'prompt tokens/s', mean, 0)) - sum(iif(track = 'prefix cached tok/s', mean, 0)))
    / sum(iif(track = 'requests finished/s', mean, 0)) / 1000, 'Ktok', 'level', -1, 'atom_proc_counter_mean'
FROM atom_proc_counter_mean WHERE role = 'decode engine (engine metrics)'
HAVING count(iif(track = 'prefix cached tok/s', 1, NULL)) > 0 AND sum(iif(track = 'requests finished/s', mean, 0)) > 0

-- decode (ratios of window means; atom_decode)
UNION ALL SELECT 'decode', 'wall ms/step', atom_node_role(node), atom_node_host(node), wall_ms, 'ms', 'time', -1, 'atom_decode' FROM atom_decode
UNION ALL SELECT 'decode', 'forward ms/step', atom_node_role(node), atom_node_host(node), forward_ms, 'ms', 'time', -1, 'atom_decode' FROM atom_decode
UNION ALL SELECT 'decode', 'gap ms/step (upper bound on host)', atom_node_role(node), atom_node_host(node), gap_ms_upper, 'ms', 'time', -1,
  'atom_decode' FROM atom_decode
UNION ALL SELECT 'decode', 'batch rows', atom_node_role(node), atom_node_host(node), batch, 'rows', 'level', 0, 'atom_decode' FROM atom_decode
UNION ALL SELECT 'decode', 'wall ms/step per batch row', atom_node_role(node), atom_node_host(node), wall_ms / batch, 'ms', 'time', -1,
  'atom_decode' FROM atom_decode WHERE batch > 0
UNION ALL SELECT 'decode', 'P->D transfer s (in flight / per s)', atom_node_role(node), atom_node_host(node), pd_transfer_s, 's', 'time', -1,
  'atom_decode' FROM atom_decode
UNION ALL SELECT 'decode', 'context Ktokens / row', atom_node_role(node), atom_node_host(node),
  sum(ctx_tok * rows) / sum(iif(ctx_tok IS NOT NULL, rows, NULL)) / 1e3, 'Ktok', 'level', 0, 'atom_decode_iv_n'
FROM atom_decode_iv_n GROUP BY node

-- Store masters: summed over the masters
UNION ALL SELECT 'Store', 'allocated GiB (all masters)', atom_node_role(node), atom_node_host(node), sum(mean), 'GiB', 'level', 0,
  'atom_proc_counter_mean' FROM atom_proc_counter_mean
  WHERE role = 'Store masters (metrics)' AND track GLOB 'store[0-9]* allocated GiB' GROUP BY node
UNION ALL SELECT 'Store', 'evicted GiB/s (all masters)', atom_node_role(node), atom_node_host(node), sum(mean), 'GiB/s', 'rate', -1,
  'atom_proc_counter_mean' FROM atom_proc_counter_mean
  WHERE role = 'Store masters (metrics)' AND track GLOB 'store[0-9]* evicted GiB/s' GROUP BY node

-- P->D bytes: the decode nodes' NIC receive, every NIC device the sampler found (includes Store owner traffic where
-- decodes host Store shards; a host shared by several nodes keeps its NICs on the host's process: not counted)
UNION ALL SELECT 'P->D transfer', 'P->D GB/request (decode NIC rx / client req/s)', 'run', '',
  sum(m.mean) / cl.req_per_s, 'GB', 'level', -1, 'atom_proc_counter_mean, atom_request'
FROM atom_proc_counter_mean m, cl
WHERE m.role GLOB 'node (*' AND m.node GLOB 'D[0-9]*-*' AND m.track GLOB '* rx GB/s' AND cl.req_per_s > 0 HAVING count(*) > 0
UNION ALL SELECT 'P->D transfer', 'decode NIC rx GB/s (all decodes)', 'run', '', sum(mean), 'GB/s', 'rate', 0, 'atom_proc_counter_mean'
FROM atom_proc_counter_mean WHERE role GLOB 'node (*' AND node GLOB 'D[0-9]*-*' AND track GLOB '* rx GB/s' HAVING count(*) > 0

-- node: NICs (every device), memory, CPU
UNION ALL SELECT 'node', 'NIC ' || iif(track GLOB '* rx GB/s', 'rx', 'tx') || ' GB/s (all NICs)', atom_node_role(node), atom_node_host(node),
  sum(mean), 'GB/s', 'rate', 0, 'atom_proc_counter_mean'
FROM atom_proc_counter_mean WHERE role GLOB 'node (*' AND (track GLOB '* rx GB/s' OR track GLOB '* tx GB/s')
GROUP BY node, iif(track GLOB '* rx GB/s', 'rx', 'tx')
UNION ALL SELECT 'node', 'NIC ' || iif(track GLOB '* rx GB/s', 'rx', 'tx') || ' GB/s (busiest NIC)', atom_node_role(node), atom_node_host(node),
  max(mean), 'GB/s', 'rate', 0, 'atom_proc_counter_mean'
FROM atom_proc_counter_mean WHERE role GLOB 'node (*' AND (track GLOB '* rx GB/s' OR track GLOB '* tx GB/s')
GROUP BY node, iif(track GLOB '* rx GB/s', 'rx', 'tx')
UNION ALL SELECT 'node', track, atom_node_role(node), atom_node_host(node), mean, 'GiB', 'level', 0, 'atom_proc_counter_mean'
FROM atom_proc_counter_mean WHERE role GLOB 'node (*' AND track GLOB '*MemFree GiB'
UNION ALL SELECT 'node', 'busy cores (sampled processes)', atom_node_role(node), atom_node_host(node), cores_mean, 'cores', 'cores', 0,
  'atom_node_cpu' FROM atom_node_cpu

-- GPU: per node (every GPU) and per PP stage (the GPU its runner holds); sclk_active = the clock while running
UNION ALL SELECT 'GPU', 'sclk MHz while running (mean over GPUs)', atom_node_role(node), atom_node_host(node), avg(sclk_active), 'MHz', 'clock', 1,
  'atom_node_gpu' FROM atom_node_gpu GROUP BY node HAVING count(sclk_active) > 0
UNION ALL SELECT 'GPU', 'sclk MHz while running (slowest GPU)', atom_node_role(node), atom_node_host(node), min(sclk_active), 'MHz', 'clock', 1,
  'atom_node_gpu' FROM atom_node_gpu GROUP BY node HAVING count(sclk_active) > 0
UNION ALL SELECT 'GPU', 'power W (mean over GPUs)', atom_node_role(node), atom_node_host(node), avg(power_mean), 'W', 'level', 0,
  'atom_node_gpu' FROM atom_node_gpu GROUP BY node HAVING count(power_mean) > 0
UNION ALL SELECT 'GPU', 'at power cap share (worst GPU)', atom_node_role(node), atom_node_host(node), max(cap_share), 'fraction', 'share', -1,
  'atom_node_gpu' FROM atom_node_gpu GROUP BY node HAVING count(cap_share) > 0
UNION ALL SELECT 'GPU', 'junction C (hottest GPU)', atom_node_role(node), atom_node_host(node), max(junction_mean), 'C', 'level', -1,
  'atom_node_gpu' FROM atom_node_gpu GROUP BY node HAVING count(junction_mean) > 0
UNION ALL SELECT 'GPU', 'busy % (mean over GPUs)', atom_node_role(node), atom_node_host(node), avg(busy_mean), '%', 'level', 0,
  'atom_node_gpu' FROM atom_node_gpu GROUP BY node HAVING count(busy_mean) > 0
UNION ALL SELECT 'GPU', 'stage sclk MHz while running', printf('stage %d', stage), atom_node_host(node), min(sclk_active), 'MHz', 'clock', 1,
  'atom_stage_gpu' FROM atom_stage_gpu GROUP BY stage HAVING count(sclk_active) > 0
UNION ALL SELECT 'GPU', 'stage power W', printf('stage %d', stage), atom_node_host(node), max(power_mean), 'W', 'level', 0,
  'atom_stage_gpu' FROM atom_stage_gpu GROUP BY stage HAVING count(power_mean) > 0
UNION ALL SELECT 'GPU', 'stage at power cap share', printf('stage %d', stage), atom_node_host(node), max(cap_share), 'fraction', 'share', -1,
  'atom_stage_gpu' FROM atom_stage_gpu GROUP BY stage HAVING count(cap_share) > 0
UNION ALL SELECT 'GPU', 'stage junction C', printf('stage %d', stage), atom_node_host(node), max(junction_mean), 'C', 'level', -1,
  'atom_stage_gpu' FROM atom_stage_gpu GROUP BY stage HAVING count(junction_mean) > 0
UNION ALL SELECT 'GPU', 'stage busy %', printf('stage %d', stage), atom_node_host(node), min(busy_mean), '%', 'level', 0,
  'atom_stage_gpu' FROM atom_stage_gpu GROUP BY stage HAVING count(busy_mean) > 0

-- GC pauses: the engine's GC metrics and sysprof's gc.gen<N> spans, in sections of their own (never compared)
UNION ALL SELECT 'GC (' || source || ')', 'GC pause share', atom_node_role(node) || ' · ' || role, atom_node_host(node), share, 'fraction', 'share', -1,
  'atom_gc_pause' FROM atom_gc_pause
UNION ALL SELECT 'GC (' || source || ')', 'GC gen0 ms/s', atom_node_role(node) || ' · ' || role, atom_node_host(node), gen0_ms_per_s, 'ms/s', 'time', -1,
  'atom_gc_pause' FROM atom_gc_pause
UNION ALL SELECT 'GC (' || source || ')', 'GC gen2 ms/s', atom_node_role(node) || ' · ' || role, atom_node_host(node), gen2_ms_per_s, 'ms/s', 'time', -1,
  'atom_gc_pause' FROM atom_gc_pause

-- process CPU (1 Hz /proc samples)
UNION ALL SELECT 'process CPU', 'cores', atom_node_role(node) || ' · ' || role, atom_node_host(node), cores_mean, 'cores', 'cores',
  iif(role GLOB 'other processes*', -1, 0), 'atom_proc_cpu' FROM atom_proc_cpu
UNION ALL SELECT 'process CPU', 'share at >= 0.95 core', atom_node_role(node) || ' · ' || role, atom_node_host(node), sat_share, 'fraction', 'share', -1,
  'atom_proc_cpu' FROM atom_proc_cpu
UNION ALL SELECT 'process CPU', 'run-queue wait ms/s', atom_node_role(node) || ' · ' || role, atom_node_host(node), runq_ms_per_s, 'ms/s', 'time', -1,
  'atom_proc_cpu' FROM atom_proc_cpu

-- threads: sysprof's per-thread counters (summed per thread name), else the kit's 30 s probe
UNION ALL SELECT 'threads', 'cores', atom_node_role(t.node) || ' · ' || substr(t.process, instr(t.process, ' · ') + 3) || ' · ' || t.thread,
  atom_node_host(t.node), sum(t.cores_mean), 'cores', 'cores', 0, 'atom_thread_cpu_proc'
FROM atom_thread_cpu_proc t GROUP BY t.upid, t.thread HAVING sum(t.cores_mean) >= 0.05
UNION ALL SELECT 'threads', 'share at >= 0.95 core', atom_node_role(t.node) || ' · ' || substr(t.process, instr(t.process, ' · ') + 3) || ' · ' || t.thread,
  atom_node_host(t.node), max(t.sat_share), 'fraction', 'share', -1, 'atom_thread_cpu_proc'
FROM atom_thread_cpu_proc t GROUP BY t.upid, t.thread HAVING sum(t.cores_mean) >= 0.05
UNION ALL SELECT 'threads (kit probe)', 'cores', scope, host, sum(cpu_pct) / 100.0 / count(DISTINCT at_s), 'cores', 'cores', 0, 'atom_probe_thread'
FROM (SELECT atom_node_role(substr(process, 1, instr(process, ' · ') - 1)) || ' · ' || substr(process, instr(process, ' · ') + 3)
        || ' · ' || iif(instr(thread, ' (') > 0, substr(thread, 1, instr(thread, ' (') - 1), thread) AS scope,
        atom_node_host(substr(process, 1, instr(process, ' · ') - 1)) AS host, cpu_pct, at_s
      FROM atom_probe_thread WHERE instr(process, ' · ') > 0)
GROUP BY scope

-- spans (sysprof traces only): each loop thread's split, PP stage host work and pacing
UNION ALL SELECT 'loops (spans)', 'steps/s', ls.scope, ls.host, steps / win.s, '1/s', 'rate', 1, 'atom_loop_split' FROM _atom_m_loop ls, win
  WHERE steps > 0
UNION ALL SELECT 'loops (spans)', 'step mean ms', scope, host, step_mean_ms, 'ms', 'time', -1, 'atom_loop_split' FROM _atom_m_loop
UNION ALL SELECT 'loops (spans)', 'host share', scope, host, host_share, 'fraction', 'share', 0, 'atom_loop_split' FROM _atom_m_loop
UNION ALL SELECT 'loops (spans)', 'compute wait share', scope, host, compute_wait, 'fraction', 'share', 0, 'atom_loop_split' FROM _atom_m_loop
UNION ALL SELECT 'loops (spans)', 'upstream wait share', scope, host, upstream_wait, 'fraction', 'share', -1, 'atom_loop_split' FROM _atom_m_loop
UNION ALL SELECT 'loops (spans)', 'downstream wait share', scope, host, downstream_wait, 'fraction', 'share', -1, 'atom_loop_split' FROM _atom_m_loop
UNION ALL SELECT 'loops (spans)', 'other wait share', scope, host, other_wait, 'fraction', 'share', -1, 'atom_loop_split' FROM _atom_m_loop
UNION ALL SELECT 'loops (spans)', 'idle share', scope, host, idle, 'fraction', 'share', 0, 'atom_loop_split' FROM _atom_m_loop
UNION ALL SELECT 'loops (spans)', 'GC share', scope, host, gc, 'fraction', 'share', -1, 'atom_loop_split' FROM _atom_m_loop
UNION ALL SELECT 'loops (spans)', 'outside spans share', scope, host, outside_spans, 'fraction', 'share', 0, 'atom_loop_split' FROM _atom_m_loop
UNION ALL SELECT 'PP stage host (spans)', 'own host work share', printf('stage %d', stage), p.host, own_share, 'fraction', 'share', 0,
  'atom_pp_stage_rank' FROM atom_pp_stage_rank, p
UNION ALL SELECT 'PP stage host (spans)', 'own host ms/step', printf('stage %d', stage), p.host, own_ms_per_step, 'ms', 'time', -1,
  'atom_pp_stage_rank' FROM atom_pp_stage_rank, p
UNION ALL SELECT 'PP stage host (spans)', 'most host work (flag)', printf('stage %d', stage), p.host, 1, '', 'flag', 0,
  'atom_pp_stage_rank' FROM atom_pp_stage_rank, p WHERE most_host
UNION ALL SELECT 'PP stage host (spans)', printf('paces the pipeline: %s (flag)', pacer), printf('stage %d', stage), p.host, 1, '', 'flag', 0,
  'atom_pp_pacing' FROM atom_pp_pacing, p
-- the head main thread's spans (self share of the window, mean duration)
UNION ALL SELECT 'head spans', name || ' self share', 'P · head main', atom_node_host(node), self_share, 'fraction', 'share', 0,
  'atom_span_ledger' FROM atom_span_ledger WHERE role = 'pp_head' AND thread = 'MainThread' AND self_share >= 0.002
UNION ALL SELECT 'head spans', name || ' mean ms', 'P · head main', atom_node_host(node), mean_ms, 'ms', 'time', -1,
  'atom_span_ledger' FROM atom_span_ledger WHERE role = 'pp_head' AND thread = 'MainThread' AND self_share >= 0.002
-- pd-send from spans
UNION ALL SELECT 'pd-send (spans)', 'sends/s', atom_node_role(n.node) || ' · ' || n.label, atom_node_host(n.node), sends_per_s, '1/s', 'rate', 0,
  'atom_pd_send_summary' FROM atom_pd_send_summary JOIN atom_process n USING (upid)
UNION ALL SELECT 'pd-send (spans)', 'send mean ms', atom_node_role(n.node) || ' · ' || n.label, atom_node_host(n.node), xfer_mean_ms, 'ms', 'time', -1,
  'atom_pd_send_summary' FROM atom_pd_send_summary JOIN atom_process n USING (upid)
UNION ALL SELECT 'pd-send (spans)', 'send p90 ms', atom_node_role(n.node) || ' · ' || n.label, atom_node_host(n.node), xfer_p90_ms, 'ms', 'time', -1,
  'atom_pd_send_summary' FROM atom_pd_send_summary JOIN atom_process n USING (upid)
UNION ALL SELECT 'pd-send (spans)', 'queue mean ms', atom_node_role(n.node) || ' · ' || n.label, atom_node_host(n.node), queue_mean_ms, 'ms', 'time', -1,
  'atom_pd_send_summary' FROM atom_pd_send_summary JOIN atom_process n USING (upid)
UNION ALL SELECT 'pd-send (spans)', 'queue p90 ms', atom_node_role(n.node) || ' · ' || n.label, atom_node_host(n.node), queue_p90_ms, 'ms', 'time', -1,
  'atom_pd_send_summary' FROM atom_pd_send_summary JOIN atom_process n USING (upid)
UNION ALL SELECT 'pd-send (spans)', 'busy workers (mean)', atom_node_role(n.node) || ' · ' || n.label, atom_node_host(n.node), busy_workers_mean,
  'workers', 'level', 0, 'atom_pd_send_summary' FROM atom_pd_send_summary JOIN atom_process n USING (upid)
UNION ALL SELECT 'pd-send (spans)', step || ' ms/send', atom_node_role(n.node) || ' · ' || n.label, atom_node_host(n.node), ms_per_send, 'ms', 'time', -1,
  'atom_pd_xfer_steps' FROM atom_pd_xfer_steps JOIN atom_process n USING (upid) WHERE rn <= 12
)
SELECT section, metric, scope, coalesce(host, '') AS host, value, unit, kind, better, source FROM rows WHERE value IS NOT NULL;

-- The engine rows compare joins beside atom_metrics: one row per metric and producer (P) / decode (D<i>, S<i>)
-- engine process, from ATOM main's series (and ROCm/ATOM#4369's, M-PR) and the Store load log. value is
-- NULL when the series is absent; absent names it (compare: 'not comparable: <absent> absent on A').
CREATE PERFETTO FUNCTION _atom_me(node STRING, role STRING, track STRING) RETURNS DOUBLE AS
SELECT mean FROM atom_proc_counter_mean WHERE node = $node AND role = $role AND track = $track;

-- A 'window quantiles' instant's arg (importer: p50 / p90 / p99 of a histogram's buckets over the window).
CREATE PERFETTO FUNCTION _atom_me_q(node STRING, role STRING, arg STRING) RETURNS DOUBLE AS
SELECT EXTRACT_ARG(s.arg_set_id, 'debug.' || $arg)
FROM slice s JOIN process_track t ON s.track_id = t.id JOIN process p USING (upid)
WHERE s.name = 'window quantiles' AND p.name = $node || ' · ' || $role LIMIT 1;

CREATE PERFETTO TABLE atom_metrics_engine(
  section STRING, metric STRING, scope STRING, host STRING, value DOUBLE, unit STRING, kind STRING, better LONG,
  source STRING, absent STRING
) AS
WITH sch AS (SELECT DISTINCT node FROM atom_process WHERE label = 'scheduler (engine metrics)' AND node != ''),
dec AS (SELECT DISTINCT node FROM atom_process WHERE label = 'decode engine (engine metrics)' AND node != ''),
st AS (SELECT max(compute) AS fmax, avg(compute) AS fmean, max(pd_queue_ms) AS qmax FROM atom_pp_stage),
sl AS (SELECT EXTRACT_ARG(arg_set_id, 'debug.status') AS status, EXTRACT_ARG(arg_set_id, 'debug.rank_loads') AS loads,
         EXTRACT_ARG(arg_set_id, 'debug.window_s') AS ws, EXTRACT_ARG(arg_set_id, 'debug.L_p90_ms') AS l90
       FROM slice WHERE name = 'store load summary' LIMIT 1),
p AS (
  SELECT node, atom_node_role(node) AS scope, atom_node_host(node) AS host,
    _atom_me(node, 'scheduler (engine metrics)', 'prefill computed tok/s') AS tok,
    _atom_me(node, 'scheduler (engine metrics)', 'prefill passes/s') AS passes,
    _atom_me(node, 'scheduler (engine metrics)', 'prompt tokens/s (incl. cached)') AS prompt,
    _atom_me(node, 'scheduler (engine metrics)', 'prefix hit HBM tok/s') AS hbm,
    _atom_me(node, 'scheduler (engine metrics)', 'prefix hit Store tok/s') AS store,
    _atom_me_q(node, 'scheduler (engine metrics)', 'request_queue_p90_s') AS q90
  FROM sch
),
d AS (
  SELECT node, atom_node_role(node) AS scope, atom_node_host(node) AS host,
    _atom_me(node, 'decode engine (engine metrics)', 'decode context tok/s (dp_rank 0)') AS ctx,
    _atom_me(node, 'decode engine (engine metrics)', 'decode batch rows/s (dp_rank 0)') AS rows,
    _atom_me(node, 'decode engine (engine metrics)', 'generated tok/s') AS gen,
    _atom_me(node, 'decode engine (engine metrics)', 'mtp accepted tokens/s') AS acc,
    _atom_me(node, 'decode engine (engine metrics)', 'mtp decode steps/s') AS mtp_steps,
    _atom_me(node, 'decode engine (engine metrics)', 'preemptions/s') AS pre,
    _atom_me_q(node, 'decode engine (engine metrics)', 'pd_kv_transfer_p90_s') AS x90
  FROM dec
),
gc AS (SELECT node, max(share) AS share FROM atom_gc_pause WHERE source = 'engine metrics' GROUP BY node)
SELECT 'engine' AS section, 'producer computed tok/s' AS metric, scope, host, tok AS value, 'tok/s' AS unit,
  'rate' AS kind, 0 AS better, 'atom:prefill_batch_tokens' AS source, 'atom:prefill_batch_tokens' AS absent FROM p
UNION ALL SELECT 'engine', 'producer prefix hit HBM (of prompt tokens)', scope, host, hbm / nullif(prompt, 0), 'fraction',
  'share', 1, 'atom:prefix_cache_cached_tokens / atom:prompt_tokens', 'atom:prefix_cache_cached_tokens' FROM p
UNION ALL SELECT 'engine', 'producer prefix hit Store (of prompt tokens)', scope, host, store / nullif(prompt, 0), 'fraction',
  'share', 1, 'atom:prefix_cache_offload_tokens / atom:prompt_tokens', 'atom:prefix_cache_offload_tokens' FROM p
UNION ALL SELECT 'engine', 'producer batch tokens (mean a pass)', scope, host, tok / nullif(passes, 0), 'tokens', 'level',
  0, 'atom:prefill_batch_tokens', 'atom:prefill_batch_tokens' FROM p
UNION ALL SELECT 'engine', 'producer queue p90 s', scope, host, q90, 's', 'time', -1,
  'atom:request_queue_time_seconds buckets', 'atom:request_queue_time_seconds buckets' FROM p
UNION ALL SELECT 'engine', 'producer GPU us/token, busiest stage (engine computed tokens)', p.scope, p.host,
  st.fmax * 1e6 / nullif(p.tok, 0), 'us', 'time', -1, 'atom:pp_stage_seconds_total, atom:prefill_batch_tokens',
  'atom:pp_stage_seconds_total' FROM p, st
UNION ALL SELECT 'engine', 'producer pipeline efficiency (mean / busiest stage compute share)', p.scope, p.host,
  st.fmean / nullif(st.fmax, 0), 'fraction', 'share', 1, 'atom:pp_stage_seconds_total', 'atom:pp_stage_seconds_total'
  FROM p, st
UNION ALL SELECT 'engine', 'producer pd-send queue ms/send (worst stage)', p.scope, p.host, st.qmax, 'ms', 'time', -1,
  'atom:pd_send_phase_seconds', 'atom:pd_send_phase_seconds' FROM p, st
UNION ALL SELECT 'engine', 'producer deferred free held, all legs', p.scope, p.host,
  (SELECT sum(mean_held) FROM atom_deferred_free_legs), 'requests', 'level', -1,
  'atom:requests_deferred_free_seconds_total', 'atom:requests_deferred_free_seconds_total' FROM p
UNION ALL SELECT 'engine', 'producer admission gate closed share (most closed gate, pp_inflight excluded)', p.scope, p.host,
  (SELECT max(closed_share) FROM atom_admission_gates WHERE gate != 'pp_inflight'), 'fraction', 'share', -1,
  'atom:prefill_admission_gate_seconds_total', 'atom:prefill_admission_gate_seconds_total' FROM p
UNION ALL SELECT 'engine', 'producer Store rank-loads/s', p.scope, p.host, iif(sl.status = 'measured', sl.loads / sl.ws, NULL),
  '1/s', 'rate', 0, 'store load summary ([OFFLOAD-LOAD-PROF])', '[OFFLOAD-LOAD-PROF] lines (OFFLOAD_PROFILE=1)' FROM p, sl
UNION ALL SELECT 'engine', 'producer Store load queued -> ready p90 ms', p.scope, p.host, sl.l90, 'ms', 'time', -1,
  'store load summary ([OFFLOAD-LOAD-PROF] d2g)', 'the [OFFLOAD-LOAD-PROF] d2g field' FROM p, sl
UNION ALL SELECT 'engine', 'GC pause share (busiest engine process)', x.scope, x.host, gc.share, 'fraction', 'share', -1,
  'atom:gc_pause_seconds', 'atom:gc_pause_seconds'
  FROM (SELECT node, scope, host FROM p UNION ALL SELECT node, scope, host FROM d) x LEFT JOIN gc USING (node)
UNION ALL SELECT 'engine', 'decode context per row (K tokens)', scope, host, ctx / nullif(rows, 0) / 1e3, 'Ktok', 'level', 0,
  'atom:decode_context_tokens / atom:decode_batch_size', 'atom:decode_context_tokens' FROM d
UNION ALL SELECT 'engine', 'decode generated tok/s', scope, host, gen, 'tok/s', 'rate', 1, 'atom:generation_tokens',
  'atom:generation_tokens' FROM d
UNION ALL SELECT 'engine', 'decode acceptance length (tokens a verify step)', scope, host, 1 + acc / nullif(mtp_steps, 0),
  'tokens', 'level', 1, 'atom:mtp_accepted_tokens / atom:mtp_decode_steps', 'atom:mtp_accepted_tokens, atom:mtp_decode_steps'
  FROM d
UNION ALL SELECT 'engine', 'decode preemptions/s', scope, host, pre, '1/s', 'rate', -1, 'atom:preemptions',
  'atom:preemptions' FROM d
UNION ALL SELECT 'engine', 'decode P->D transfer p90 s', scope, host, x90, 's', 'time', -1,
  'atom:pd_kv_transfer_seconds buckets', 'atom:pd_kv_transfer_seconds buckets' FROM d;

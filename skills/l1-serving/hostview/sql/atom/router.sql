-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.router: the P/D router's own metrics (process "router (metrics)"):
-- routing per pool and branch (affinity = cache-aware hit, relocate ...).

INCLUDE PERFETTO MODULE atom.base;

CREATE PERFETTO TABLE atom_router_routes(
  pool STRING, branch STRING, per_s DOUBLE, share DOUBLE, worker_active_requests DOUBLE, prefix_match_ratio DOUBLE
) AS
WITH m AS (SELECT track, mean FROM atom_proc_counter_mean WHERE role = 'router (metrics)'),
b AS (
  SELECT substr(track, 7, instr(substr(track, 7), '/') - 1) AS pool,
    substr(track, 7 + instr(substr(track, 7), '/'), length(track) - 6 - instr(substr(track, 7), '/') - length(' per s')) AS branch,
    mean AS per_s
  FROM m WHERE track GLOB 'route */* per s'
)
SELECT b.pool, b.branch, b.per_s,
  (SELECT mean FROM m WHERE track = printf('route %s/%s share', b.pool, b.branch)) AS share,
  (SELECT mean FROM m WHERE track = printf('route %s/%s selected worker active requests (mean)', b.pool, b.branch)) AS worker_active_requests,
  (SELECT mean FROM m WHERE track = printf('route %s prefix match ratio (mean)', b.pool)) AS prefix_match_ratio
FROM b ORDER BY b.pool, b.per_s DESC;


-- Router / client health : the run importer's '<node> · router / client health' process, per second from
-- the client's start (warm-up included); router.log, aiperf.log, client records, sched csv run-queue max.
CREATE PERFETTO TABLE _atom_rh_counter(ts LONG, metric STRING, value DOUBLE) AS
SELECT c.ts, (SELECT t.name FROM track t WHERE t.id = c.track_id) AS metric, c.value FROM counter c
WHERE c.track_id IN (SELECT t.id FROM process_counter_track t JOIN process p USING (upid)
                     WHERE p.name GLOB '* · router / client health');

CREATE PERFETTO TABLE _atom_rh_phase(phase STRING, ts LONG, ts_end LONG) AS
SELECT s.name AS phase, s.ts, s.ts + s.dur AS ts_end FROM slice s
WHERE s.track_id IN (SELECT t.id FROM process_track t JOIN process p USING (upid)
                     WHERE p.name GLOB '* · router / client health' AND t.name = 'aiperf phases');

-- A second's phase (the second overlaps it): aiperf's warm-up first (a run that dies in it has no window),
-- then the client's start-up (client.txt start to aiperf's first phase: no aiperf request yet), then the window.
CREATE PERFETTO FUNCTION _atom_rh_phase_at(ts LONG) RETURNS STRING AS
SELECT CASE
  WHEN EXISTS (SELECT 1 FROM _atom_rh_phase f WHERE f.phase = 'warmup' AND $ts + 1000000000 > f.ts AND $ts < f.ts_end)
    THEN 'warm-up'
  WHEN EXISTS (SELECT 1 FROM _atom_rh_phase f WHERE f.phase = 'start-up' AND $ts + 1000000000 > f.ts AND $ts < f.ts_end)
    THEN 'client start-up'
  WHEN w.ts IS NULL THEN 'no window'
  WHEN $ts + 1000000000 > w.ts AND $ts < w.ts_end THEN 'window'
  WHEN $ts < w.ts THEN 'before window' ELSE 'after window' END
FROM (SELECT 1) LEFT JOIN atom_window w;

-- Minutes from the window start (negative before it).
CREATE PERFETTO FUNCTION _atom_rh_minute(ts LONG) RETURNS LONG AS
SELECT iif($ts >= w.ts, ($ts - w.ts) / 60000000000, -((w.ts - $ts - 1) / 60000000000) - 1) FROM atom_window w;

-- Flags: run-queue >= 100 / 100 / 250 ms router / client (not in its start-up) / API server, event loop >= 350 ms, send
-- delay >= 1 s.
CREATE PERFETTO FUNCTION _atom_rh_flags(goaway LONG, c5xx LONG, c4xx LONG, fails LONG, session LONG, cerr LONG,
  aerr LONG, rq DOUBLE, aq DOUBLE, cq DOUBLE, late DOUBLE, delay DOUBLE) RETURNS STRING AS
SELECT iif(x = '', '', substr(x, 3)) FROM (SELECT
  iif($goaway > 0, ', GoAway', '') || iif($c5xx > 0, ', 5xx', '') || iif($c4xx > 0, ', 4xx', '')
  || iif($fails > coalesce($goaway, 0), ', attempt failures', '') || iif($session > 0, ', Session failed', '')
  || iif($cerr > 0 OR $aerr > 0, ', client errors', '')
  || iif($rq >= 100, ', router run-queue', '') || iif($aq >= 250, ', API server run-queue', '')
  || iif($cq >= 100, ', client run-queue', '') || iif($late >= 350, ', client event loop late', '')
  || iif($delay >= 1000, ', client send delay', '') AS x);

-- One row per second. NULL = not recorded (no router.log, aiperf.log, records or sched csv).
CREATE PERFETTO TABLE atom_router_health_second(
  ts LONG, utc STRING, phase STRING, minute LONG,
  started LONG, ok LONG, c4xx LONG, c5xx LONG, attempt_failures LONG, goaway LONG, retried LONG, session_failures LONG,
  client_errors LONG, aiperf_errors LONG, loop_late_ms DOUBLE, send_delay_ms DOUBLE,
  router_runq_ms DOUBLE, api_runq_ms DOUBLE, client_runq_ms DOUBLE, flags STRING
) AS
WITH p AS (
  SELECT ts,
    CAST(max(iif(metric = 'requests started/s', value, NULL)) AS INT) AS started,
    CAST(max(iif(metric = 'responses 2xx/s', value, NULL)) AS INT) AS ok,
    CAST(max(iif(metric = 'responses 4xx/s', value, NULL)) AS INT) AS c4xx,
    CAST(max(iif(metric = 'responses 5xx/s', value, NULL)) AS INT) AS c5xx,
    CAST(max(iif(metric = 'attempt failures/s', value, NULL)) AS INT) AS attempt_failures,
    CAST(max(iif(metric = 'GoAway/s', value, NULL)) AS INT) AS goaway,
    CAST(max(iif(metric = 'retried attempts/s', value, NULL)) AS INT) AS retried,
    CAST(max(iif(metric = 'Session failures/s', value, NULL)) AS INT) AS session_failures,
    CAST(max(iif(metric = 'client request errors/s', value, NULL)) AS INT) AS client_errors,
    CAST(max(iif(metric = 'aiperf log errors/s', value, NULL)) AS INT) AS aiperf_errors,
    max(iif(metric = 'aiperf event loop late ms (max)', value, NULL)) AS loop_late_ms,
    max(iif(metric = 'client send delay ms (max)', value, NULL)) AS send_delay_ms,
    max(iif(metric = 'router run-queue max ms', value, NULL)) AS router_runq_ms,
    max(iif(metric = 'API server run-queue max ms', value, NULL)) AS api_runq_ms,
    max(iif(metric = 'client run-queue max ms', value, NULL)) AS client_runq_ms
  FROM _atom_rh_counter GROUP BY ts
)
SELECT ts, strftime('%H:%M:%S', ts / 1000000000, 'unixepoch') AS utc, phase,
  _atom_rh_minute(ts) AS minute, started, ok, c4xx, c5xx, attempt_failures, goaway, retried, session_failures,
  client_errors, aiperf_errors, loop_late_ms, send_delay_ms, router_runq_ms, api_runq_ms, client_runq_ms,
  _atom_rh_flags(goaway, c5xx, c4xx, attempt_failures, session_failures, client_errors, aiperf_errors,
    router_runq_ms, api_runq_ms, iif(phase = 'client start-up', NULL, client_runq_ms), loop_late_ms, send_delay_ms) AS flags
FROM (SELECT p.*, _atom_rh_phase_at(p.ts) AS phase FROM p) ORDER BY ts;

-- Per minute from the window start (negative = before it): sums of counts, maxima of the rest.
CREATE PERFETTO TABLE atom_router_health(
  minute LONG, ts LONG, utc STRING, phase STRING,
  started LONG, ok LONG, c4xx LONG, c5xx LONG, attempt_failures LONG, goaway LONG, retried LONG, session_failures LONG,
  client_errors LONG, aiperf_errors LONG, loop_late_max_ms DOUBLE, send_delay_max_ms DOUBLE,
  router_runq_max_ms DOUBLE, api_runq_max_ms DOUBLE, client_runq_max_ms DOUBLE, flagged_seconds LONG, flags STRING
) AS
WITH m AS (
  SELECT minute, min(ts) AS ts, group_concat(DISTINCT phase) AS phase,
    sum(started) AS started, sum(ok) AS ok, sum(c4xx) AS c4xx, sum(c5xx) AS c5xx,
    sum(attempt_failures) AS attempt_failures, sum(goaway) AS goaway, sum(retried) AS retried,
    sum(session_failures) AS session_failures, sum(client_errors) AS client_errors, sum(aiperf_errors) AS aiperf_errors,
    max(loop_late_ms) AS loop_late_max_ms, max(send_delay_ms) AS send_delay_max_ms,
    max(router_runq_ms) AS router_runq_max_ms, max(api_runq_ms) AS api_runq_max_ms,
    max(client_runq_ms) AS client_runq_max_ms, sum(flags != '') AS flagged_seconds,
    max(iif(phase = 'client start-up', NULL, client_runq_ms)) AS client_runq_flag_ms
  FROM atom_router_health_second GROUP BY minute
)
SELECT minute, ts, strftime('%H:%M:%S', ts / 1000000000, 'unixepoch') AS utc, phase, started, ok, c4xx, c5xx,
  attempt_failures, goaway, retried, session_failures, client_errors, aiperf_errors, loop_late_max_ms, send_delay_max_ms,
  router_runq_max_ms, api_runq_max_ms, client_runq_max_ms, flagged_seconds,
  _atom_rh_flags(goaway, c5xx, c4xx, attempt_failures, session_failures, client_errors, aiperf_errors,
    router_runq_max_ms, api_runq_max_ms, client_runq_flag_ms, loop_late_max_ms, send_delay_max_ms) AS flags
FROM m ORDER BY minute;

-- Events: router.log incidents per second and kind, each client record with an error (router_status), aiperf.log
-- lines per second and template, and the run-queue / send-delay seconds flagged. attempts: failed upstream attempts.
CREATE PERFETTO TABLE atom_router_events(
  ts LONG, utc STRING, phase STRING, minute LONG, source STRING, kind STRING, severity LONG, count LONG, detail STRING,
  request_id STRING, attempts LONG, outcome_2xx LONG, outcome_error LONG, router_status LONG
) AS
WITH e AS (
  SELECT s.ts, iif(s.name GLOB 'router: *', 'router.log', iif(s.name = 'client: request error', 'profile_export', 'aiperf.log')) AS source,
    s.name AS kind, EXTRACT_ARG(s.arg_set_id, 'debug.severity') AS severity, EXTRACT_ARG(s.arg_set_id, 'debug.count') AS count,
    EXTRACT_ARG(s.arg_set_id, 'debug.detail') AS detail,
    coalesce(EXTRACT_ARG(s.arg_set_id, 'debug.x_request_id'), EXTRACT_ARG(s.arg_set_id, 'debug.request_id')) AS request_id,
    nullif(coalesce(EXTRACT_ARG(s.arg_set_id, 'debug.prefill'), 0) + coalesce(EXTRACT_ARG(s.arg_set_id, 'debug.decode'), 0), 0)
      AS attempts,
    EXTRACT_ARG(s.arg_set_id, 'debug.outcome_2xx') AS outcome_2xx, EXTRACT_ARG(s.arg_set_id, 'debug.outcome_error') AS outcome_error,
    iif(s.name = 'client: request error', nullif(CAST(EXTRACT_ARG(s.arg_set_id, 'debug.router_status') AS INT), 0), NULL)
      AS router_status
  FROM slice s
  WHERE s.track_id IN (SELECT t.id FROM process_track t JOIN process p USING (upid) WHERE p.name GLOB '* · router / client health'
                       AND t.name IN ('router events (router.log)', 'client events (aiperf)'))
  UNION ALL
  SELECT ts, 'sched csv', 'run-queue burst', 2, 1,
    printf('largest thread run-queue wait in the second: router %s, API server %s, client %s ms',
      iif(router_runq_ms IS NULL, 'n/a', printf('%.0f', router_runq_ms)), iif(api_runq_ms IS NULL, 'n/a', printf('%.0f', api_runq_ms)),
      iif(client_runq_ms IS NULL, 'n/a', printf('%.0f', client_runq_ms))), NULL, NULL, NULL, NULL, NULL
  FROM atom_router_health_second WHERE flags GLOB '*run-queue*'
  UNION ALL
  SELECT ts, 'profile_export', 'client send delay', 2, 1,
    printf('a request sent %.0f ms after its credit was issued', send_delay_ms), NULL, NULL, NULL, NULL, NULL
  FROM atom_router_health_second WHERE flags GLOB '*send delay*'
)
SELECT ts, strftime('%H:%M:%S', ts / 1000000000, 'unixepoch') AS utc, _atom_rh_phase_at(ts) AS phase,
  _atom_rh_minute(ts) AS minute, source, kind, severity, count, detail, request_id, attempts,
  iif(attempts IS NULL, NULL, outcome_2xx) AS outcome_2xx, iif(attempts IS NULL, NULL, outcome_error) AS outcome_error,
  router_status
FROM e ORDER BY ts, severity DESC, count DESC;

-- Per phase: totals, maxima, flagged seconds and the worst one (most failed attempts + 5xx + client errors, then the
-- largest run-queue wait). errors_per_request: (client errors + 5xx without a client record) / started.
CREATE PERFETTO TABLE atom_router_health_summary(
  phase STRING, seconds LONG, started LONG, ok LONG, c4xx LONG, c5xx LONG, attempt_failures LONG, goaway LONG,
  retried LONG, attempts_outcome_2xx LONG, attempts_outcome_error LONG, session_failures LONG, client_errors LONG,
  aiperf_errors LONG, errors_per_request DOUBLE, loop_late_max_ms DOUBLE, loop_late_seconds LONG, send_delay_max_ms DOUBLE,
  router_runq_max_ms DOUBLE, api_runq_max_ms DOUBLE, client_runq_max_ms DOUBLE, burst_seconds LONG, flagged_seconds LONG,
  worst_utc STRING, worst_flags STRING
) AS
WITH r AS (
  SELECT *, row_number() OVER (PARTITION BY phase ORDER BY coalesce(attempt_failures, 0) + coalesce(c5xx, 0)
    + coalesce(client_errors, 0) DESC, max(coalesce(router_runq_ms, 0), coalesce(api_runq_ms, 0), coalesce(client_runq_ms, 0)) DESC,
    ts) AS rn
  FROM atom_router_health_second WHERE flags != ''
),
ev AS (
  SELECT phase, sum(outcome_2xx) AS then_2xx, sum(outcome_error) AS then_error,
    sum(kind = 'client: request error' AND router_status >= 500) AS recorded_5xx
  FROM atom_router_events GROUP BY phase
)
SELECT s.phase, count(*) AS seconds, sum(started) AS started, sum(ok) AS ok, sum(c4xx) AS c4xx, sum(c5xx) AS c5xx,
  sum(attempt_failures) AS attempt_failures, sum(goaway) AS goaway, sum(retried) AS retried,
  (SELECT then_2xx FROM ev WHERE ev.phase = s.phase) AS attempts_outcome_2xx,
  (SELECT then_error FROM ev WHERE ev.phase = s.phase) AS attempts_outcome_error,
  sum(session_failures) AS session_failures, sum(client_errors) AS client_errors, sum(aiperf_errors) AS aiperf_errors,
  (coalesce(sum(client_errors), 0) + max(coalesce(sum(c5xx), 0) - coalesce((SELECT recorded_5xx FROM ev WHERE ev.phase = s.phase), 0), 0))
    * 1.0 / nullif(sum(started), 0) AS errors_per_request,
  max(loop_late_ms) AS loop_late_max_ms, sum(flags GLOB '*event loop late*') AS loop_late_seconds,
  max(send_delay_ms) AS send_delay_max_ms,
  max(router_runq_ms) AS router_runq_max_ms, max(api_runq_ms) AS api_runq_max_ms, max(client_runq_ms) AS client_runq_max_ms,
  sum(flags GLOB '*run-queue*') AS burst_seconds,
  sum(flags != '') AS flagged_seconds,
  (SELECT utc FROM r WHERE r.phase = s.phase AND rn = 1) AS worst_utc,
  (SELECT flags FROM r WHERE r.phase = s.phase AND rn = 1) AS worst_flags
FROM atom_router_health_second s GROUP BY s.phase
ORDER BY CASE s.phase WHEN 'warm-up' THEN 0 WHEN 'window' THEN 1 WHEN 'client start-up' THEN 2 WHEN 'before window' THEN 3
  ELSE 4 END;

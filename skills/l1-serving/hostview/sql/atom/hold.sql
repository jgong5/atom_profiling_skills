-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.hold: how long a finished request holds its KV on a P/D producer until the
-- P->D hand-off releases it, and where that time goes.
-- (a) per finished request, two definitions from the engine metrics, both kept:
--     'Little on the gauge': requests_deferred_free (the head counts its deferred-free
--     set at each metrics push, at the top of its loop) / requests finished per s;
--     'leg request-seconds': the deferred-free request-seconds by leg (the importer's
--     'deferred free held leg=*' tracks: the same set, sampled inside the scheduler's
--     loop and held between samples) / finished per s, all legs and the P->D send
--     legs (send, send_save). Same set, other sampling instants: a push
--     lands at the first loop top after its interval, mostly right after a pass's
--     collect added its finished requests (atom_hold_gauge_phase), so the gauge reads
--     the set before their frees and Little on it runs high; the legs sample near
--     random phase.
--     Over the profiling window and over the full window when the trace has one.
-- (b) the hand-off's steps from spans (profiling window), per producer node, on the
--     processes that run the sends (a pd-send child, or a runner with
--     ATOM_PD_SEND_PROCESS=0) and hear the decode's releases (pd.listen.release):
--     write request -> release, release -> report (pd.report), and the
--     stable boundary "report emitted -> applied at the head" (poll.apply), read on
--     both paths: through the stage's runner poll (pd.poll_done, then the head's next
--     apply) and pushed to the head (its next kv_status read, then that apply).
--     atom_hold_path says which path the trace took (pd.report.push spans; with stack
--     samples, the pushes seen in the send processes' stacks beside it, per stage:
--     atom_hold_push_stacks); the rest of the hold (P finish ->
--     the decode's write request) is the total less the measured steps.
--     B, write request -> send done per send, on every node that sends: pd.xfer's queue
--     (spans, else the ROCm/ATOM#4348 tracepoints: atom.pdsend) + its wall; without a
--     queue it is not measured.
--     Write request -> release per request: its first write request to its last release,
--     paired by the transfer key both spans carry (catalog args); measured when the fully
--     keyed requests hold >= 90% of the window's write request and release spans (the
--     coverage, printed). Without the key it is not measured: order alone does not pair
--     them. Then the rest (A) is not measured either and A + C is shown instead.
-- atom_hold_status says, per part, measured or not and why. Percentiles nearest-rank.

INCLUDE PERFETTO MODULE atom.spans;
INCLUDE PERFETTO MODULE atom.cpuprof;
INCLUDE PERFETTO MODULE atom.pdsend;
INCLUDE PERFETTO MODULE atom_overlay.patterns;

-- (a) engine metrics: the scheduler's tracks, time-weighted over a window.
CREATE PERFETTO TABLE _atom_hd_win(window STRING, ts LONG, ts_end LONG) AS
SELECT 'profiling window' AS window, ts, ts_end FROM atom_window
UNION ALL
SELECT 'full window', ts, ts + dur FROM slice WHERE name = 'full window';

CREATE PERFETTO TABLE _atom_hd_metric(window STRING, process STRING, track STRING, mean DOUBLE, covered_s DOUBLE) AS
WITH iv AS (
  SELECT p.name AS process, t.name AS track, c.ts, c.value,
    LEAD(c.ts) OVER (PARTITION BY c.track_id ORDER BY c.ts) AS ts_next
  FROM counter c JOIN process_counter_track t ON c.track_id = t.id JOIN process p USING (upid)
  WHERE p.name GLOB '* · scheduler (engine metrics)'
    AND (t.name IN ('requests_deferred_free', 'requests finished/s') OR t.name GLOB 'deferred free held leg=*')
),
cl AS (
  SELECT w.window, iv.process, iv.track, iv.value,
    min(coalesce(iv.ts_next, w.ts_end), w.ts_end) - max(iv.ts, w.ts) AS dur
  FROM iv, _atom_hd_win w WHERE iv.ts < w.ts_end AND coalesce(iv.ts_next, w.ts_end) > w.ts
)
SELECT window, process, track, sum(value * dur) / sum(dur) AS mean, sum(dur) / 1e9 AS covered_s
FROM cl WHERE dur > 0 GROUP BY window, process, track;

CREATE PERFETTO TABLE atom_hold_metrics(
  window STRING, process STRING, definition STRING, hold_ms DOUBLE, held_requests DOUBLE, finished_per_s DOUBLE,
  note STRING
) AS
WITH m AS (
  SELECT window, process,
    max(iif(track = 'requests finished/s', mean, NULL)) AS fin,
    max(iif(track = 'requests_deferred_free', mean, NULL)) AS gauge,
    sum(iif(track GLOB 'deferred free held leg=*', mean, NULL)) AS legs,
    sum(iif(track IN ('deferred free held leg=send', 'deferred free held leg=send_save'), mean, NULL)) AS send
  FROM _atom_hd_metric GROUP BY window, process
)
SELECT window, process, 'Little on the gauge' AS definition, gauge / fin * 1e3 AS hold_ms, gauge AS held_requests,
  fin AS finished_per_s,
  'requests_deferred_free / finished per s: the set counted at each metrics push (top of the head loop)' AS note
FROM m WHERE gauge IS NOT NULL AND fin > 0
UNION ALL
SELECT window, process, 'leg request-seconds, all legs', legs / fin * 1e3, legs, fin,
  'deferred-free request-seconds (every leg) / finished per s: sampled inside the scheduler''s loop'
FROM m WHERE legs IS NOT NULL AND fin > 0
UNION ALL
SELECT window, process, 'leg request-seconds, P->D send legs', send / fin * 1e3, send, fin,
  'the same, legs send + send_save only (requests the decode still reads)'
FROM m WHERE send IS NOT NULL AND fin > 0
UNION ALL
SELECT window, process, 'gauge - all legs', (gauge - legs) / fin * 1e3, gauge - legs, fin,
  'one set, other read instants: see atom_hold_gauge_phase'
FROM m WHERE gauge IS NOT NULL AND legs IS NOT NULL AND fin > 0
ORDER BY window, process, definition;

-- (b) spans of the hand-off, per producer node: the processes that run the sends (any role), those that
-- hear the releases.
CREATE PERFETTO TABLE _atom_hd_sendproc(upid LONG, node STRING, stage LONG, role STRING) AS
SELECT upid, node, stage, max(role) AS role FROM atom_span WHERE role = 'kv_sender' OR name = 'pd.xfer' GROUP BY upid;

CREATE PERFETTO TABLE _atom_hd_relproc(upid LONG, node STRING, stage LONG) AS
SELECT upid, node, stage FROM atom_span
WHERE upid IN (SELECT upid FROM _atom_hd_sendproc) AND name = 'pd.listen.release' GROUP BY upid;

-- Per sending node: its sends in the window, those with a queue and where it came from (B's input).
CREATE PERFETTO TABLE _atom_hd_b(node STRING, sends LONG, queued LONG, source STRING, runner_only LONG) AS
SELECT p.node, count(x.id) AS sends, count(x.queue_ms) AS queued,
  CASE WHEN sum(x.queue_source = 'spans') > 0 AND sum(x.queue_source = 'tracepoints') > 0 THEN 'spans + tracepoints'
    WHEN sum(x.queue_source = 'spans') > 0 THEN 'spans' WHEN sum(x.queue_source = 'tracepoints') > 0 THEN 'tracepoints' END
    AS source,
  min(p.role != 'kv_sender') AS runner_only
FROM _atom_hd_sendproc p LEFT JOIN atom_pd_xfer x USING (upid) GROUP BY p.node;

-- key: the request's transfer key (submit / release args; NULL in traces before it).
-- kv_read: the head's kv_status read, poll.recv_kv_status; a trace without that span reads the
-- enclosing poll instead, as ts = its end (the latest the read can start: a report picked up by it
-- ended before) and te = its start (the earliest the read can end: its next apply starts after), so
-- each lag on that read is off by at most the poll's duration.
CREATE PERFETTO TABLE _atom_hd_ev(node STRING, kind STRING, ts LONG, te LONG, arg LONG, key LONG) AS
SELECT r.node, CASE s.name WHEN 'pd.listen.submit' THEN 'submit' WHEN 'pd.listen.release' THEN 'release'
    WHEN 'pd.report' THEN 'report' ELSE 'push' END AS kind, s.ts, s.ts + s.dur AS te,
  EXTRACT_ARG(sl.arg_set_id, 'debug.kind') AS arg, EXTRACT_ARG(sl.arg_set_id, 'debug.transfer') AS key
FROM atom_span s JOIN _atom_hd_relproc r USING (upid) JOIN slice sl USING (id)
WHERE s.name IN ('pd.listen.submit', 'pd.listen.release', 'pd.report', 'pd.report.push')
UNION ALL
SELECT s.node, 'poll_done', s.ts, s.ts + s.dur, NULL, NULL
FROM atom_span s JOIN (SELECT DISTINCT node, stage FROM _atom_hd_relproc) r ON r.node = s.node AND r.stage = s.stage
WHERE s.role = 'model_worker' AND s.name = 'pd.poll_done'
UNION ALL
SELECT s.node, iif(s.name = 'poll.apply', 'apply', 'kv_read'), s.ts, s.ts + s.dur, NULL, NULL
FROM atom_span s WHERE s.role = 'pp_head_engine' AND s.thread = 'MainThread' AND s.name IN ('poll.apply', 'poll.recv_kv_status')
  AND s.node IN (SELECT node FROM _atom_hd_relproc)
UNION ALL
SELECT s.node, 'kv_read', s.ts + s.dur, s.ts, NULL, NULL
FROM atom_span s WHERE s.role = 'pp_head_engine' AND s.thread = 'MainThread' AND s.name = 'poll'
  AND s.node IN (SELECT node FROM _atom_hd_relproc)
  AND NOT EXISTS (SELECT 1 FROM atom_span WHERE role = 'pp_head_engine' AND name = 'poll.recv_kv_status');

-- Each pickup (a runner poll, a head kv_status read): the head's next apply after it ends.
CREATE PERFETTO TABLE _atom_hd_pickup(node STRING, kind STRING, ts LONG, te LONG, next_apply LONG) AS
WITH x AS (
  SELECT node, kind, ts, te, te AS k, 1 AS o FROM _atom_hd_ev WHERE kind IN ('poll_done', 'kv_read')
  UNION ALL SELECT node, 'apply', ts, te, ts, 0 FROM _atom_hd_ev WHERE kind = 'apply'
),
n AS (
  SELECT *, min(iif(kind = 'apply', k, NULL)) OVER (PARTITION BY node ORDER BY k, o ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING) AS nx
  FROM x
)
SELECT node, kind, ts, te, nx AS next_apply FROM n WHERE kind != 'apply';

CREATE PERFETTO INDEX _atom_hd_pickup_ts ON _atom_hd_pickup(ts);

-- Each report (and release): the next pickup start of either path after its end.
CREATE PERFETTO TABLE _atom_hd_report(node STRING, ts LONG, te LONG, kind_len LONG, pipe_pick LONG, push_pick LONG) AS
WITH x AS (
  SELECT node, 'report' AS kind, ts, te, arg, te AS k, 1 AS o FROM _atom_hd_ev WHERE kind = 'report'
  UNION ALL SELECT node, kind, ts, te, NULL, ts, 0 FROM _atom_hd_ev WHERE kind IN ('poll_done', 'kv_read')
),
n AS (
  SELECT *,
    min(iif(kind = 'poll_done', k, NULL)) OVER (PARTITION BY node ORDER BY k, o ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING) AS pp,
    min(iif(kind = 'kv_read', k, NULL)) OVER (PARTITION BY node ORDER BY k, o ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING) AS kp
  FROM x
)
SELECT node, ts, te, arg AS kind_len, pp AS pipe_pick, kp AS push_pick FROM n WHERE kind = 'report';

-- Write request -> release per request (node, transfer key): its first keyed write request to its
-- last keyed release; a key counts when it has as many keyed releases as keyed write requests.
CREATE PERFETTO TABLE _atom_hd_keyed_req(node STRING, key LONG, spans LONG, ms DOUBLE) AS
WITH k AS (
  SELECT node, key, sum(kind = 'submit') AS ns, sum(kind = 'release') AS nr,
    min(iif(kind = 'submit', ts, NULL)) AS s0, max(iif(kind = 'release', ts, NULL)) AS r1
  FROM _atom_hd_ev WHERE kind IN ('submit', 'release') AND key IS NOT NULL GROUP BY node, key
)
SELECT node, key, ns + nr AS spans, (r1 - s0) / 1e6 AS ms FROM k WHERE ns > 0 AND ns = nr;

-- Per node: write request and release spans, the keyed ones, the fully keyed requests, the spans
-- they hold (coverage = spans used / all), the negative ones.
CREATE PERFETTO TABLE _atom_hd_keyed(node STRING, submits LONG, releases LONG, keyed_submits LONG,
  keyed_releases LONG, requests LONG, spans_used LONG, negative LONG, mean_ms DOUBLE) AS
WITH e AS (
  SELECT node, sum(kind = 'submit') AS submits, sum(kind = 'release') AS releases,
    sum(kind = 'submit' AND key IS NOT NULL) AS keyed_submits, sum(kind = 'release' AND key IS NOT NULL) AS keyed_releases
  FROM _atom_hd_ev WHERE kind IN ('submit', 'release') GROUP BY node
),
q AS (
  SELECT node, count(*) AS requests, sum(spans) AS spans_used, sum(ms < 0) AS negative, avg(ms) AS mean_ms
  FROM _atom_hd_keyed_req GROUP BY node
)
SELECT r.node, coalesce(e.submits, 0) AS submits, coalesce(e.releases, 0) AS releases,
  coalesce(e.keyed_submits, 0) AS keyed_submits, coalesce(e.keyed_releases, 0) AS keyed_releases,
  coalesce(q.requests, 0) AS requests, coalesce(q.spans_used, 0) AS spans_used, coalesce(q.negative, 0) AS negative,
  q.mean_ms
FROM (SELECT DISTINCT node FROM _atom_hd_relproc) r LEFT JOIN e USING (node) LEFT JOIN q USING (node);

-- The step per node: measured (transfer key, coverage >= min_coverage) or not measured, and why.
CREATE PERFETTO TABLE _atom_hd_c(node STRING, status STRING, ms DOUBLE, n LONG, coverage DOUBLE, reason STRING) AS
WITH p AS (SELECT 0.9 AS min_coverage),
k AS (SELECT *, spans_used * 1.0 / nullif(submits + releases, 0) AS cov FROM _atom_hd_keyed),
x AS (
  SELECT k.*, p.min_coverage, requests > 0 AND cov >= p.min_coverage AND negative = 0 AS ok,
    printf('coverage %,d / %,d write request and release spans (%.1f%%) in %,d fully keyed requests', spans_used,
      submits + releases, 100 * coalesce(cov, 0), requests) AS cov_text
  FROM k, p
)
SELECT node, iif(ok, 'measured', 'not measured') AS status, iif(ok, mean_ms, NULL) AS ms, requests AS n, cov AS coverage,
  CASE WHEN submits = 0 THEN 'no write request span in the window'
    WHEN keyed_submits = 0 AND keyed_releases = 0 THEN 'no per-request key in this trace'
    WHEN keyed_submits = 0 THEN printf('the write requests carry no transfer key (%,d of %,d releases do)', keyed_releases,
      releases)
    WHEN keyed_releases = 0 THEN printf('the releases carry no transfer key (%,d of %,d write requests do)', keyed_submits,
      submits)
    WHEN requests = 0 THEN 'no key with as many keyed releases as keyed write requests in the window'
    WHEN cov < min_coverage THEN printf('%s: under %.0f%%, a partly keyed trace', cov_text, 100 * min_coverage)
    WHEN negative > 0 THEN printf('%,d of %,d requests released before their first write request; %s', negative, requests,
      cov_text)
    ELSE printf('per request (transfer key): %,d requests with all their releases in the window; %s', requests, cov_text)
  END AS reason
FROM x;

-- The lags, one row per event pair.
CREATE PERFETTO TABLE _atom_hd_lag(node STRING, part STRING, ms DOUBLE) AS
WITH rel AS (
  SELECT x.node, x.kind, x.k, min(iif(x.kind = 'report', x.k, NULL)) OVER (PARTITION BY x.node ORDER BY x.k, x.o
    ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING) AS nx
  FROM (SELECT node, kind, ts AS k, 0 AS o FROM _atom_hd_ev WHERE kind = 'release'
        UNION ALL SELECT node, kind, te, 1 FROM _atom_hd_ev WHERE kind = 'report') x
)
SELECT node, 'release -> report' AS part, (nx - k) / 1e6 AS ms FROM rel WHERE kind = 'release' AND nx IS NOT NULL
UNION ALL
SELECT r.node, 'report -> runner poll (pipe)', (r.pipe_pick - r.te) / 1e6 FROM _atom_hd_report r WHERE r.pipe_pick IS NOT NULL
UNION ALL
SELECT r.node, 'runner poll -> head apply (pipe)', (p.next_apply - p.te) / 1e6
FROM _atom_hd_report r JOIN _atom_hd_pickup p ON p.node = r.node AND p.kind = 'poll_done' AND p.ts = r.pipe_pick
WHERE p.next_apply IS NOT NULL
UNION ALL
SELECT r.node, 'report -> head apply (pipe)', (p.next_apply - r.te) / 1e6
FROM _atom_hd_report r JOIN _atom_hd_pickup p ON p.node = r.node AND p.kind = 'poll_done' AND p.ts = r.pipe_pick
WHERE p.next_apply IS NOT NULL
UNION ALL
SELECT r.node, 'report -> head kv_status read (push)', (r.push_pick - r.te) / 1e6 FROM _atom_hd_report r WHERE r.push_pick IS NOT NULL
UNION ALL
SELECT r.node, 'kv_status read -> head apply (push)', (p.next_apply - p.te) / 1e6
FROM _atom_hd_report r JOIN _atom_hd_pickup p ON p.node = r.node AND p.kind = 'kv_read' AND p.ts = r.push_pick
WHERE p.next_apply IS NOT NULL
UNION ALL
SELECT r.node, 'report -> head apply (push)', (p.next_apply - r.te) / 1e6
FROM _atom_hd_report r JOIN _atom_hd_pickup p ON p.node = r.node AND p.kind = 'kv_read' AND p.ts = r.push_pick
WHERE p.next_apply IS NOT NULL
UNION ALL
SELECT node, 'every runner poll -> head apply (not a report''s)', (next_apply - te) / 1e6
FROM _atom_hd_pickup WHERE kind = 'poll_done' AND next_apply IS NOT NULL
UNION ALL
SELECT p.node, 'write request -> send done (each send)', x.queue_ms + x.dur / 1e6
FROM atom_pd_xfer x JOIN _atom_hd_sendproc p USING (upid) WHERE x.queue_ms IS NOT NULL
UNION ALL
SELECT q.node, 'write request -> release (per request, transfer key)', q.ms
FROM _atom_hd_keyed_req q JOIN _atom_hd_c c USING (node) WHERE c.status = 'measured';

-- path: the report path a row belongs to; the rows of the path the trace did not take
-- (atom_hold_path) read the same timeline as a what-if (E): the next pickup of the other kind.
CREATE PERFETTO TABLE atom_hold_chain(
  node STRING, part STRING, path STRING, n LONG, mean_ms DOUBLE, p50_ms DOUBLE, p90_ms DOUBLE, p99_ms DOUBLE
) AS
WITH r AS (
  SELECT node, part, ms, row_number() OVER (PARTITION BY node, part ORDER BY ms) AS rn,
    count(*) OVER (PARTITION BY node, part) AS n
  FROM _atom_hd_lag
)
SELECT node, part,
  CASE WHEN part GLOB '*(pipe)' THEN 'pipe' WHEN part GLOB '*(push)' THEN 'push' END AS path,
  n, avg(ms) AS mean_ms,
  max(iif(rn = min(n, CAST(0.5 * n AS INT) + 1), ms, NULL)) AS p50_ms,
  max(iif(rn = min(n, CAST(0.9 * n AS INT) + 1), ms, NULL)) AS p90_ms,
  max(iif(rn = min(n, CAST(0.99 * n AS INT) + 1), ms, NULL)) AS p99_ms
FROM r GROUP BY node, part
ORDER BY node, part;

-- Per send process (node, stage): its stack samples in the window and those inside the
-- report push (PPKVStatusPusher, or a site's 'hold' / 'push frame' overlay pattern).
CREATE PERFETTO TABLE atom_hold_push_stacks(node STRING, stage LONG, samples LONG, push_samples LONG) AS
WITH l AS (
  SELECT leaf, max(function GLOB '*PPKVStatusPusher*' OR EXISTS (SELECT 1 FROM atom_overlay_pattern o
    WHERE o.module = 'hold' AND o.kind = 'push frame' AND function GLOB o.pattern)) AS push
  FROM _atom_sample_leaf_fn GROUP BY leaf
)
SELECT p.node, s.stage, count(*) AS samples, sum(coalesce(l.push, 0)) AS push_samples
FROM atom_sample s JOIN atom_process p USING (upid) LEFT JOIN l ON l.leaf = s.callsite_id
WHERE s.role = 'kv_sender' GROUP BY p.node, s.stage ORDER BY p.node, s.stage;

-- The reports' path to the head: 'push' with pd.report.push spans, 'pipe' with the runner's
-- polls only; the note adds the pushes seen in the send processes' stacks (evidence).
CREATE PERFETTO TABLE atom_hold_path(node STRING, path STRING, note STRING) AS
WITH st AS (
  SELECT node, sum(samples) AS samples, sum(push_samples) AS push, count(*) AS stages,
    sum(push_samples > 0) AS pushing,
    group_concat(iif(push_samples > 0, printf('stage %d (%d samples)', stage, push_samples), NULL), ', ') AS seen
  FROM atom_hold_push_stacks GROUP BY node
),
ev AS (
  SELECT r.node, (SELECT count(*) FROM _atom_hd_ev e WHERE e.node = r.node AND e.kind = 'push') AS push,
    (SELECT count(*) FROM _atom_hd_ev e WHERE e.node = r.node AND e.kind = 'poll_done') AS poll
  FROM (SELECT DISTINCT node FROM _atom_hd_relproc) r
)
SELECT ev.node,
  CASE WHEN ev.push > 0 THEN 'push' WHEN ev.poll > 0 THEN 'pipe' ELSE 'unknown' END AS path,
  CASE WHEN ev.push > 0 THEN 'the send process pushes its reports to the head''s kv_status (pd.report.push spans)'
    WHEN ev.poll > 0 AND st.push > 0 THEN 'per spans: the stage runner polls the reports (pd.poll_done; no pd.report.push spans)'
    WHEN ev.poll > 0
      THEN 'assumed: the stage runner polls the reports (pd.poll_done); a tree that pushes them is told apart only by pd.report.push spans'
    ELSE 'neither pd.poll_done nor pd.report.push spans' END
  || CASE WHEN st.push > 0 AND ev.push = 0 AND ev.poll > 0
      THEN printf('; the stacks show a push on %s, none on the other %d send processes: every stage''s hold steps '
                  || 'read the poll path, a pushing stage''s too', st.seen, st.stages - st.pushing)
    WHEN st.push > 0 THEN printf('; push seen in stacks on %s; not on the other %d send processes', st.seen, st.stages - st.pushing)
    WHEN st.samples > 0 THEN printf('; no push in the stacks of %d send processes (%,d samples)', st.stages, st.samples)
    ELSE '' END AS note
FROM ev LEFT JOIN st USING (node);

-- The hold split per sending node: both totals (the full window when there is one), the measured steps on
-- its path and the rest; ms NULL: not measured (the note says why: sends in the runner hear no release).
CREATE PERFETTO TABLE atom_hold_split(node STRING, ord LONG, part STRING, ms DOUBLE, source STRING, note STRING) AS
WITH pth AS (SELECT node, path FROM atom_hold_path),
win AS (SELECT iif(EXISTS (SELECT 1 FROM _atom_hd_win WHERE window = 'full window'), 'full window', 'profiling window') AS w),
tot AS (
  SELECT definition, avg(hold_ms) AS ms FROM atom_hold_metrics, win WHERE window = win.w
    AND definition IN ('Little on the gauge', 'leg request-seconds, all legs') GROUP BY definition
),
c AS (SELECT node, part, mean_ms FROM atom_hold_chain),
nd AS (SELECT node FROM _atom_hd_b UNION SELECT node FROM pth),
st AS (
  SELECT n.node, cc.status AS c_status, cc.ms AS c_ms, cc.reason AS c_reason,
    (SELECT mean_ms FROM c WHERE c.node = n.node AND c.part = 'release -> report') AS d1,
    (SELECT mean_ms FROM c WHERE c.node = n.node AND c.part = iif(p.path = 'push', 'report -> head kv_status read (push)',
       'report -> runner poll (pipe)')) AS d2,
    (SELECT mean_ms FROM c WHERE c.node = n.node AND c.part = iif(p.path = 'push', 'kv_status read -> head apply (push)',
       'runner poll -> head apply (pipe)')) AS d3,
    (SELECT mean_ms FROM c WHERE c.node = n.node AND c.part = 'write request -> send done (each send)') AS b,
    p.path, b.source AS b_source, b.sends AS b_sends, b.queued AS b_queued,
    iif(b.runner_only, 'sends run in the runner (ATOM_PD_SEND_PROCESS=0): no pd.listen.release span there',
        'no pd.listen.release span: no send process of this node heard a release in the window') AS no_rel
  FROM nd n LEFT JOIN pth p USING (node) LEFT JOIN _atom_hd_c cc USING (node) LEFT JOIN _atom_hd_b b USING (node)
),
a AS (
  SELECT 'gauge' AS k, 30 AS ord, (SELECT ms FROM tot WHERE definition = 'Little on the gauge') AS t
  UNION ALL SELECT 'leg', 31, (SELECT ms FROM tot WHERE definition = 'leg request-seconds, all legs')
)
SELECT NULL AS node, 1 AS ord, 'hold per finished request, Little on the gauge' AS part,
  (SELECT ms FROM tot WHERE definition = 'Little on the gauge') AS ms, (SELECT w FROM win) AS source,
  'requests_deferred_free / finished per s (D)' AS note
UNION ALL
SELECT NULL, 2, 'hold per finished request, leg request-seconds (all legs)',
  (SELECT ms FROM tot WHERE definition = 'leg request-seconds, all legs'), (SELECT w FROM win),
  'deferred-free request-seconds / finished (D); below the gauge: other sampling instants'
UNION ALL
SELECT node, 10, 'C  write request -> release (stage hearing releases)', c_ms, 'spans, profiling window',
  iif(c_status = 'measured', 'first write request -> last release of each request, ' || c_reason
      || '; the sends run inside it (M)', 'not measured (' || coalesce(c_reason, iif(path IS NULL, no_rel, NULL),
      'no write request -> release') || ')')
FROM st
UNION ALL
SELECT node, 11, '   B  write request -> send done (each send, all stages)', b,
  CASE WHEN b IS NOT NULL AND b_source = 'tracepoints' THEN 'spans + ROCm/ATOM#4348 tracepoints (queue), profiling window'
    WHEN b IS NOT NULL AND b_source = 'spans + tracepoints'
      THEN 'spans + ROCm/ATOM#4348 tracepoints (some queues), profiling window'
    ELSE 'spans, profiling window' END,
  iif(b IS NULL, atom_pd_send_unmeasured() || iif(coalesce(b_sends, 0) = 0, ' (no send in the window)',
      printf(' (%d sends, none with a queue wait)', b_sends)),
      'pd.xfer queue + write per send (M); the last of a request''s sends is later'
      || iif(b_queued < b_sends, printf('; %d of %d sends with a queue wait', b_queued, b_sends), '')) FROM st
UNION ALL
SELECT node, 20, 'D1 release -> report', d1, 'spans, profiling window', 'pd.listen.release -> next pd.report end (M)'
FROM st WHERE path IS NOT NULL
UNION ALL
SELECT node, 21, 'D2 report -> picked up (' || path || ')', d2, 'spans, profiling window',
  iif(path = 'push', 'the head''s next kv_status read (M)', 'the stage runner''s next pd.poll_done, between its forwards (M)')
FROM st WHERE path IS NOT NULL
UNION ALL
SELECT node, 22, 'D3 picked up -> applied at the head', d3, 'spans, profiling window',
  'the head''s next poll.apply after the pickup (M)' FROM st WHERE path IS NOT NULL
UNION ALL
SELECT node, 23, 'D  release -> applied at the head', d1 + d2 + d3, 'spans, profiling window',
  iif(path IS NULL, 'not measured (' || no_rel || ')', NULL) FROM st
UNION ALL
SELECT st.node, a.ord, 'A  P finish -> the decode''s write request (rest of the ' || a.k || ' total)',
  iif(st.c_status = 'measured', a.t - st.c_ms - (d1 + d2 + d3), NULL), 'total - C - D',
  CASE WHEN st.c_status = 'measured' THEN iif(a.k = 'gauge',
      'not split: router, decode admission and its write request (D, residual)',
      'the same against the leg request-seconds total (D, residual)')
    ELSE 'not measured: C is not measured, A would absorb it (see A + C)' END
FROM st, a WHERE st.path IS NOT NULL
UNION ALL
SELECT st.node, a.ord + 2, 'A + C  P finish -> the last release (rest of the ' || a.k || ' total)', a.t - (d1 + d2 + d3),
  'total - D', 'C not measured: A and C together (D, residual)'
FROM st, a WHERE st.path IS NOT NULL AND (st.c_status IS NULL OR st.c_status != 'measured')
ORDER BY node, ord;

-- Per part: measured or not, and why.
CREATE PERFETTO TABLE atom_hold_status(part STRING, status STRING, reason STRING) AS
SELECT 'hold per finished request (engine metrics)' AS part,
  iif((SELECT count(*) FROM atom_hold_metrics) > 0, 'measured', 'not measured') AS status,
  CASE WHEN (SELECT count(*) FROM _atom_hd_metric) = 0 THEN 'no scheduler (engine metrics) process with requests_deferred_free / requests finished/s'
    WHEN NOT EXISTS (SELECT 1 FROM _atom_hd_metric WHERE track = 'requests finished/s')
      THEN 'no requests finished/s track (atom:requests_finished_total absent from the scrape)'
    WHEN NOT EXISTS (SELECT 1 FROM _atom_hd_metric WHERE track = 'requests finished/s' AND mean > 0)
      THEN 'no finished requests in the window'
    WHEN (SELECT count(*) FROM atom_hold_metrics) = 0
      THEN 'no requests_deferred_free gauge (atom:requests_deferred_free) and no deferred free held leg=* tracks '
        || '(atom:requests_deferred_free_seconds_total, ROCm/ATOM#4369 (open))'
    WHEN (SELECT count(*) FROM atom_hold_metrics WHERE definition GLOB 'leg*') = 0
      THEN 'only the gauge: no deferred free held leg=* tracks (needs atom:requests_deferred_free_seconds_total, '
        || 'ROCm/ATOM#4369 (open))'
  END AS reason
UNION ALL
SELECT 'hand-off steps (spans)',
  iif((SELECT count(*) FROM _atom_hd_relproc) > 0 AND (SELECT count(*) FROM _atom_hd_ev WHERE kind = 'apply') > 0, 'measured', 'not measured'),
  CASE WHEN (SELECT count(*) FROM _atom_hd_relproc) = 0 THEN
      CASE WHEN (SELECT count(*) FROM _atom_hd_sendproc) = 0 THEN 'no pd-send spans in the window'
        WHEN NOT EXISTS (SELECT 1 FROM _atom_hd_sendproc WHERE role = 'kv_sender')
          THEN 'sends run in the runner (ATOM_PD_SEND_PROCESS=0): no listener or report spans there'
        ELSE 'no pd.listen.release span: no send process heard a release in the window' END
    WHEN (SELECT count(*) FROM _atom_hd_ev WHERE kind = 'apply') = 0 THEN 'no poll.apply on the PP head of that node (no head spans)'
    WHEN (SELECT count(*) FROM atom_hold_path WHERE path = 'unknown') > 0 THEN 'path unknown: neither pd.poll_done nor pd.report.push'
  END
UNION ALL
SELECT 'write request -> release (spans)' || iif((SELECT count(*) FROM _atom_hd_c) > 1, ', ' || node, ''), status,
  reason
FROM _atom_hd_c
UNION ALL
SELECT 'send done per request (spans)', 'not measured',
  'needs a per-request key on pd.xfer and the write requests across stages; B is per send'
UNION ALL
SELECT 'push frames: a site''s own (overlay)', 'not measured',
  'no overlay on this engine build: the push in the send processes'' stacks is ATOM main''s PPKVStatusPusher only; a '
    || 'site''s own push frame needs an atom_overlay_pattern (hold, push frame) row'
WHERE EXISTS (SELECT 1 FROM atom_hold_push_stacks WHERE samples > 0)
  AND NOT EXISTS (SELECT 1 FROM atom_overlay_pattern WHERE module = 'hold' AND kind = 'push frame');

-- When the gauge is read: each metrics push (loop.metrics) since the last collect.postprocess,
-- and the share within 20 ms, beside random instants (from the collect gaps).
CREATE PERFETTO TABLE atom_hold_gauge_phase(
  pushes LONG, push_since_collect_ms DOUBLE, random_since_collect_ms DOUBLE, push_within_20ms DOUBLE,
  random_within_20ms DOUBLE
) AS
WITH c AS (SELECT ts + dur AS te FROM atom_span WHERE role = 'pp_head_engine' AND thread = 'MainThread' AND name = 'collect.postprocess'),
m AS (SELECT ts FROM atom_span WHERE role = 'pp_head_engine' AND thread = 'MainThread' AND name = 'loop.metrics'),
lag AS (SELECT (m.ts - (SELECT max(te) FROM c WHERE te <= m.ts)) / 1e6 AS d FROM m),
g AS (SELECT (te - lag(te) OVER (ORDER BY te)) / 1e6 AS gap FROM c)
SELECT (SELECT count(d) FROM lag) AS pushes, (SELECT avg(d) FROM lag) AS push_since_collect_ms,
  (SELECT sum(gap * gap) / (2.0 * sum(gap)) FROM g) AS random_since_collect_ms,
  (SELECT avg(d < 20) FROM lag WHERE d IS NOT NULL) AS push_within_20ms,
  (SELECT sum(min(gap, 20.0)) / sum(gap) FROM g) AS random_within_20ms
WHERE (SELECT count(*) FROM m) > 0 AND (SELECT count(*) FROM c) > 1;

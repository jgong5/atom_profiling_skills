-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.pdsend: the P/D sends from their spans, on any role: a send subprocess (role
-- pd_send, "pd-send pp<k>", ATOM_PD_SEND_PROCESS=1, attach catalog PD_SEND) or a runner's
-- send workers (role model_worker, ATOM main's default, catalog PD_WRITE). A send is one
-- "pd.xfer" on a worker thread; its sub-steps are the spans under it (pd.ready_wait,
-- pd.staged, pd.slot, pd.slot_wait, pd.credit_wait, cuda.stream_sync, pd.build, pd.rdma,
-- pd.notify ...). Its queue wait (listener submit -> worker start, paired in FIFO order by
-- the exporter) is the xfer's queue_ms arg: a send subprocess only (the runner has no
-- listener span). A send without it takes queue and write from the ROCm/ATOM#4348
-- tracepoints (atom_pd_send_exact: the pd.exec note its worker writes as the send starts);
-- with neither they are NULL and queue_status says why. Views aggregate the senders of a
-- process. Empty on a trace without pd.xfer spans.

INCLUDE PERFETTO MODULE atom.spans;
INCLUDE PERFETTO MODULE atom.tp;
INCLUDE PERFETTO MODULE atom.pp;

-- A send's queue wait or write that neither spans nor tracepoints give.
CREATE PERFETTO FUNCTION atom_pd_send_unmeasured() RETURNS STRING AS
SELECT 'not measured: needs ROCm/ATOM#4348 tracepoints or ROCm/ATOM#4369 pd_send_phase_seconds';

-- Per pd.xfer, the tracepoint send noted inside it: the pd.exec on its thread between its start and end (a
-- worker runs one send at a time); n > 1 = not one send, not used.
CREATE PERFETTO TABLE _atom_pd_xfer_tp(id LONG, n LONG, queue_ms DOUBLE, write_ms DOUBLE) AS
WITH x AS (SELECT id, utid, ts, dur FROM atom_span WHERE name = 'pd.xfer' AND NOT clipped),
u AS (
  SELECT utid, ts AS k, 0 AS o, NULL AS eid FROM x
  UNION ALL SELECT utid, exec_ts, 1, id FROM atom_pd_send_exact
),
m AS (
  SELECT eid, k, utid, max(iif(o = 0, k, NULL)) OVER (PARTITION BY utid ORDER BY k, o ROWS UNBOUNDED PRECEDING) AS xts
  FROM u
)
SELECT x.id, count(*) AS n, min(e.queue_ms) AS queue_ms, min(iif(e.ok = 1, e.write_ms, NULL)) AS write_ms
FROM m JOIN x ON x.utid = m.utid AND x.ts = m.xts JOIN atom_pd_send_exact e ON e.id = m.eid
WHERE m.eid IS NOT NULL AND m.k <= x.ts + x.dur
GROUP BY x.id;

-- The sends: one row per pd.xfer wholly in the window (not cut at its edges); queue from its arg, else the
-- tracepoints (queue_source; NULL: not measured); write_ms: the tracepoints' of an ok send.
CREATE PERFETTO TABLE atom_pd_xfer(
  id LONG, upid LONG, process STRING, stage LONG, utid LONG, ts LONG, dur LONG, cpu_ms DOUBLE, queue_ms DOUBLE,
  role STRING, queue_source STRING, write_ms DOUBLE
) AS
WITH x AS (
  SELECT s.id, s.upid, s.process, s.stage, s.utid, s.ts, s.dur, s.cpu_ms,
    EXTRACT_ARG(sl.arg_set_id, 'debug.queue_ms') AS span_queue_ms, s.role
  FROM atom_span s JOIN slice sl USING (id)
  WHERE s.name = 'pd.xfer' AND NOT s.clipped
)
SELECT x.id, x.upid, x.process, x.stage, x.utid, x.ts, x.dur, x.cpu_ms,
  coalesce(x.span_queue_ms, iif(t.n = 1, t.queue_ms, NULL)) AS queue_ms, x.role,
  CASE WHEN x.span_queue_ms IS NOT NULL THEN 'spans' WHEN t.n = 1 AND t.queue_ms IS NOT NULL THEN 'tracepoints' END
    AS queue_source,
  iif(t.n = 1, t.write_ms, NULL) AS write_ms
FROM x LEFT JOIN _atom_pd_xfer_tp t USING (id);

-- Per sending process and span name (a send subprocess's every span, a runner's under pd.xfer):
-- calls, threads, time and percentiles (a view: the card does not read it).
CREATE PERFETTO VIEW atom_pd_send_ledger(
  upid LONG, process STRING, node STRING, stage LONG, name STRING, depth LONG, calls LONG, threads LONG,
  total_s DOUBLE, mean_ms DOUBLE, p50_ms DOUBLE, p90_ms DOUBLE, max_ms DOUBLE, self_mean_ms DOUBLE,
  offcpu_share_of_wall DOUBLE
) AS
-- a percentile: the row at its rank in the (upid, name) part of one sort by (upid, name, dur)
WITH pos AS MATERIALIZED (
  SELECT row_number() OVER (ORDER BY upid, name, dur) AS pos, dur FROM atom_span WHERE role = 'kv_sender' OR root = 'pd.xfer'
),
g AS MATERIALIZED (
  SELECT upid, process, node, stage, name, min(depth) AS depth, count(*) AS calls, count(DISTINCT utid) AS threads,
    sum(dur) AS total, avg(dur) AS mean, max(dur) AS max_dur, avg(self_dur) AS self_mean,
    sum(offcpu_ms) * 1e6 / nullif(sum(iif(offcpu_ms IS NOT NULL, dur, NULL)), 0) AS offcpu_share
  FROM atom_span WHERE role = 'kv_sender' OR root = 'pd.xfer' GROUP BY upid, name
),
o AS (SELECT upid, name, sum(calls) OVER (ORDER BY upid, name ROWS UNBOUNDED PRECEDING) - calls AS p0 FROM g)
SELECT g.upid, g.process, g.node, g.stage, g.name, g.depth, g.calls, g.threads,
  g.total / 1e9 AS total_s, g.mean / 1e6 AS mean_ms,
  (SELECT dur FROM pos WHERE pos = o.p0 + max(1, CAST(ceil(0.5 * g.calls) AS INT))) / 1e6 AS p50_ms,
  (SELECT dur FROM pos WHERE pos = o.p0 + max(1, CAST(ceil(0.9 * g.calls) AS INT))) / 1e6 AS p90_ms,
  g.max_dur / 1e6 AS max_ms, g.self_mean / 1e6 AS self_mean_ms, g.offcpu_share AS offcpu_share_of_wall
FROM g JOIN o USING (upid, name)
ORDER BY g.stage, g.upid, total_s DESC;

-- The send's sub-step ledger, per pd-send process: every span name under a
-- pd.xfer, plus "pd.xfer (untimed)" (send time no sub-step covers).
-- self_share sums to 1 over a process's rows (self times partition the
-- sends); wall_share counts a step with its children.
CREATE PERFETTO TABLE atom_pd_xfer_steps(
  upid LONG, process STRING, stage LONG, step STRING, depth LONG, calls LONG, per_send LONG,
  ms_per_send DOUBLE, mean_ms DOUBLE, self_share DOUBLE, wall_share DOUBLE, rn LONG
) AS
WITH x AS (SELECT upid, count(*) AS sends, sum(dur) AS d FROM atom_pd_xfer GROUP BY upid),
st AS (
  SELECT s.upid, s.process, s.stage, s.name AS step, min(s.depth) AS depth, count(*) AS calls,
    sum(s.dur) AS dur, sum(s.self_dur) AS self_dur
  FROM atom_span s
  WHERE s.depth > 0 AND s.root_id IN (SELECT id FROM atom_pd_xfer)  -- a semi-join: no nested scan
  GROUP BY s.upid, s.name
  UNION ALL
  SELECT upid, process, stage, 'pd.xfer (untimed)', 0, count(*), sum(s.dur), sum(s.self_dur)
  FROM atom_span s WHERE s.name = 'pd.xfer' AND NOT s.clipped GROUP BY upid
)
SELECT st.upid, st.process, st.stage, st.step, st.depth, st.calls, CAST(round(st.calls * 1.0 / x.sends) AS INT) AS per_send,
  st.self_dur / 1e6 / x.sends AS ms_per_send,
  iif(st.step = 'pd.xfer (untimed)', st.self_dur, st.dur) / 1e6 / st.calls AS mean_ms,
  st.self_dur * 1.0 / x.d AS self_share,
  iif(st.step = 'pd.xfer (untimed)', st.self_dur, st.dur) * 1.0 / x.d AS wall_share,
  row_number() OVER (PARTITION BY st.upid ORDER BY st.self_dur DESC) AS rn
FROM st JOIN x USING (upid)
ORDER BY st.stage, st.upid, rn;

-- Per sending process: sends, their time, queue wait (queue_status: its source, or why it is not measured),
-- tracepoint write and how busy the workers are.
CREATE PERFETTO TABLE atom_pd_send_summary(
  upid LONG, process STRING, stage LONG, sends LONG, sends_per_s DOUBLE, xfer_mean_ms DOUBLE, xfer_p90_ms DOUBLE,
  queue_mean_ms DOUBLE, queue_p90_ms DOUBLE, queued_sends LONG, workers LONG, busy_workers_mean DOUBLE,
  xfer_offcpu_share DOUBLE, role STRING, queue_source STRING, write_mean_ms DOUBLE, write_p90_ms DOUBLE,
  queue_status STRING
) AS
WITH r AS (
  SELECT *, row_number() OVER (PARTITION BY upid ORDER BY dur) AS rd,
    row_number() OVER (PARTITION BY upid ORDER BY queue_ms) AS rq,
    row_number() OVER (PARTITION BY upid ORDER BY write_ms) AS rw,
    count(*) OVER (PARTITION BY upid) AS n,
    count(queue_ms) OVER (PARTITION BY upid) AS nq,
    count(write_ms) OVER (PARTITION BY upid) AS nw
  FROM atom_pd_xfer
),
g AS (
  SELECT upid, process, stage, count(*) AS sends, count(*) * 1e9 / (SELECT dur FROM atom_window) AS sends_per_s,
    avg(dur) / 1e6 AS xfer_mean_ms,
    max(iif(rd = max(1, CAST(ceil(0.9 * n) AS INT)), dur, NULL)) / 1e6 AS xfer_p90_ms,
    avg(queue_ms) AS queue_mean_ms,
    max(iif(queue_ms IS NOT NULL AND rq = (n - nq) + max(1, CAST(ceil(0.9 * nq) AS INT)), queue_ms, NULL)) AS queue_p90_ms,
    count(queue_ms) AS queued_sends,
    count(DISTINCT utid) AS workers,
    sum(dur) * 1.0 / (SELECT dur FROM atom_window) AS busy_workers_mean,
    1 - sum(cpu_ms) * 1e6 / nullif(sum(iif(cpu_ms IS NOT NULL, dur, NULL)), 0) AS xfer_offcpu_share, max(role) AS role,
    sum(queue_source = 'spans') AS by_spans, sum(queue_source = 'tracepoints') AS by_tp,
    avg(write_ms) AS write_mean_ms,
    max(iif(write_ms IS NOT NULL AND rw = (n - nw) + max(1, CAST(ceil(0.9 * nw) AS INT)), write_ms, NULL)) AS write_p90_ms
  FROM r GROUP BY upid
)
SELECT upid, process, stage, sends, sends_per_s, xfer_mean_ms, xfer_p90_ms, queue_mean_ms, queue_p90_ms, queued_sends,
  workers, busy_workers_mean, xfer_offcpu_share, role,
  CASE WHEN by_spans > 0 AND by_tp > 0 THEN 'spans + tracepoints' WHEN by_spans > 0 THEN 'spans'
       WHEN by_tp > 0 THEN 'tracepoints' END AS queue_source,
  write_mean_ms, write_p90_ms,
  CASE WHEN by_spans > 0 AND by_tp > 0
         THEN printf('present (%d sends by their listener submit span, %d by the ROCm/ATOM#4348 tracepoints)', by_spans, by_tp)
       WHEN by_spans > 0 THEN 'present (spans: listener submit -> send worker)'
       WHEN by_tp > 0 THEN 'present (ROCm/ATOM#4348 tracepoints: pd.submit -> pd.exec, atom_pd_send_exact)'
       ELSE atom_pd_send_unmeasured()
         || iif(role = 'model_worker', ' (sends in the runner: no listener span)', ' (no send paired with its listener submit)')
         || iif(EXISTS (SELECT 1 FROM atom_pp_stage p WHERE p.stage IS g.stage AND p.pd_queue_ms IS NOT NULL),
                '; this stage''s ROCm/ATOM#4369 means: the card''s P->D send', '') END AS queue_status
FROM g ORDER BY stage;

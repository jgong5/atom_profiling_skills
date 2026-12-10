-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.pdsend_detail: the pd-send deep dive .
-- (a) pd.build (TransferPlan.direct_descriptors) in absolute ms per send, per
--     minute and per stage, beside the load (sends/s, sends in flight, client
--     requests in flight, pages and producer NIC bytes per request); fits
--     ms = a + b * x for its size (argument captures, when recorded: pd.build items /
--     pages / desc, pd.xfer dst_blocks) and for what runs beside it.
-- (b) where a send's wall goes: on CPU, in the run queue, other off-CPU (GIL wait
--     or blocking) per sending thread; pd.build's own CPU share from the span
--     CPU clocks; austin samples inside pd.build; the paired queue wait.
-- grp = the pd-send process's upid, or -1 for every pd-send together ('(all
-- pd-send)'); minute = (start - window start) / 60 s, NULL = the whole window.
-- Percentiles are nearest-rank. "pd-send" is any sending process (atom.pdsend: a send
-- subprocess, or a runner on ATOM main's default in-runner path): its spans of the write path
-- are a send subprocess's every span and a runner's under pd.xfer. Empty on a trace without
-- pd.xfer spans; columns whose input the trace lacks are NULL (atom_pd_detail_inputs says which).

INCLUDE PERFETTO MODULE atom.pdsend;
INCLUDE PERFETTO MODULE atom.cpuprof;
INCLUDE PERFETTO MODULE atom.requests;
INCLUDE PERFETTO MODULE atom.health;
INCLUDE PERFETTO MODULE atom.thresholds;
INCLUDE PERFETTO MODULE intervals.intersect;

-- The send spans this module reads (the window's, clipped as atom_span).
CREATE PERFETTO TABLE _atom_pd_span(
  id LONG, upid LONG, utid LONG, ts LONG, dur LONG, name STRING, root_id LONG, parent STRING, cpu_ms DOUBLE,
  clipped LONG, depth LONG
) AS
SELECT id, upid, utid, ts, dur, name, root_id, parent, cpu_ms, clipped, depth FROM atom_span
WHERE (role = 'kv_sender' OR root = 'pd.xfer') AND (name IN ('pd.xfer', 'pd.build', 'pd.rdma', 'cuda.stream_sync')
  OR cpu_ms IS NOT NULL OR (name GLOB 'gc.gen*' AND parent = 'pd.build'));

-- Per pd.build call: the process's sends in flight (pd.xfer on any thread) and
-- the other threads in pd.rdma / pd.build, each as a time-weighted mean count
-- over the call (an overlap / the call's wall: not biased by the call's length).
CREATE PERFETTO TABLE _atom_pd_build_ctx(id LONG, root_id LONG, dur LONG, inflight DOUBLE, rdma_others DOUBLE,
  build_others DOUBLE) AS
WITH bld AS (SELECT id, upid, ts, dur, root_id FROM _atom_pd_span WHERE name = 'pd.build' AND dur > 0),
xf AS (SELECT id, upid, ts, dur FROM _atom_pd_span WHERE name = 'pd.xfer' AND dur > 0),
rd AS (SELECT id, upid, ts, dur FROM _atom_pd_span WHERE name = 'pd.rdma' AND dur > 0),
ov_x AS (SELECT id_0 AS id, sum(dur) AS ov FROM _interval_intersect!((bld, xf), (upid)) GROUP BY id_0),
ov_r AS (SELECT id_0 AS id, sum(dur) AS ov FROM _interval_intersect!((bld, rd), (upid)) GROUP BY id_0),
ov_b AS (SELECT id_0 AS id, sum(dur) AS ov FROM _interval_intersect!((bld, bld), (upid)) GROUP BY id_0)
SELECT b.id, b.root_id, b.dur,
  coalesce(x.ov, 0) * 1.0 / b.dur AS inflight,
  coalesce(r.ov, 0) * 1.0 / b.dur AS rdma_others,
  (coalesce(o.ov, b.dur) - b.dur) * 1.0 / b.dur AS build_others
FROM bld b LEFT JOIN ov_x x USING (id) LEFT JOIN ov_r r USING (id) LEFT JOIN ov_b o USING (id);

-- One row per send (pd.xfer wholly in the window, as atom_pd_xfer): its pd.build
-- calls summed (wall, GC inside them; return-value captures items / pages / desc summed
-- when every call has one), its pd.xfer argument captures (transfer: the request's id,
-- dst_blocks: its destination pages), the time-weighted context of its builds
-- (above), its sub-steps that carry their own CPU clock (pd.rdma ...: wall and
-- CPU; only the outermost: pd.rdma nests in pd.rdma_pages when a page table has no
-- binding or is too long), and cuda.stream_sync's wall.
CREATE PERFETTO TABLE atom_pd_send_one(
  id LONG, upid LONG, process STRING, node STRING, stage LONG, utid LONG, thread STRING, ts LONG, dur LONG,
  minute LONG, queue_ms DOUBLE, cpu_ms DOUBLE, build_calls LONG, build_ms DOUBLE, build_gc_ms DOUBLE,
  items LONG, pages LONG, descs LONG, dst_blocks LONG, transfer LONG,
  build_inflight DOUBLE, build_rdma_others DOUBLE, build_build_others DOUBLE,
  clocked_ms DOUBLE, clocked_cpu_ms DOUBLE, sync_ms DOUBLE
) AS
WITH bargs AS (
  SELECT c.root_id AS id, count(*) AS calls, sum(c.dur) AS dur,
    sum(c.inflight * c.dur) / sum(c.dur) AS inflight,
    sum(c.rdma_others * c.dur) / sum(c.dur) AS rdma_others,
    sum(c.build_others * c.dur) / sum(c.dur) AS build_others,
    sum(EXTRACT_ARG(sl.arg_set_id, 'debug.items')) AS items,
    count(EXTRACT_ARG(sl.arg_set_id, 'debug.items')) AS n_items,
    sum(EXTRACT_ARG(sl.arg_set_id, 'debug.pages')) AS pages,
    count(EXTRACT_ARG(sl.arg_set_id, 'debug.pages')) AS n_pages,
    sum(EXTRACT_ARG(sl.arg_set_id, 'debug.desc')) AS descs,
    count(EXTRACT_ARG(sl.arg_set_id, 'debug.desc')) AS n_desc
  FROM _atom_pd_build_ctx c JOIN slice sl USING (id)
  GROUP BY c.root_id
),
clk AS (  -- a clocked sub-step inside another of its send (one thread: an earlier one ends after it)
  SELECT id FROM (
    SELECT id, ts + dur AS e, max(ts + dur) OVER (PARTITION BY root_id ORDER BY ts, depth
      ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS pe
    FROM _atom_pd_span WHERE cpu_ms IS NOT NULL AND name != 'pd.xfer'
  ) WHERE pe >= e
),
sub AS (
  SELECT root_id AS id,
    sum(iif(name GLOB 'gc.gen*', dur, 0)) AS gc,
    sum(iif(cpu_ms IS NOT NULL AND name != 'pd.xfer' AND id NOT IN (SELECT id FROM clk), dur, 0)) AS clocked,
    sum(iif(name != 'pd.xfer' AND id NOT IN (SELECT id FROM clk), cpu_ms, 0)) AS clocked_cpu,
    sum(iif(name = 'cuda.stream_sync', dur, 0)) AS sync
  FROM _atom_pd_span WHERE name != 'pd.xfer' OR cpu_ms IS NOT NULL
  GROUP BY root_id
)
SELECT x.id, x.upid, x.process, p.node, x.stage, x.utid, t.name AS thread, x.ts, x.dur,
  (x.ts - w.ts) / 60000000000 AS minute, x.queue_ms, x.cpu_ms,
  coalesce(b.calls, 0) AS build_calls, b.dur / 1e6 AS build_ms, coalesce(s.gc, 0) / 1e6 AS build_gc_ms,
  iif(b.n_items = b.calls, b.items, NULL) AS items,
  iif(b.n_pages = b.calls, b.pages, NULL) AS pages,
  iif(b.n_desc = b.calls, b.descs, NULL) AS descs,
  EXTRACT_ARG(sl.arg_set_id, 'debug.dst_blocks') AS dst_blocks,
  EXTRACT_ARG(sl.arg_set_id, 'debug.transfer') AS transfer,
  b.inflight AS build_inflight, b.rdma_others AS build_rdma_others, b.build_others AS build_build_others,
  s.clocked / 1e6 AS clocked_ms, iif(s.clocked > 0, s.clocked_cpu, NULL) AS clocked_cpu_ms,
  coalesce(s.sync, 0) / 1e6 AS sync_ms
FROM atom_pd_xfer x
JOIN slice sl USING (id)
JOIN thread t USING (utid)
LEFT JOIN atom_process p USING (upid)
LEFT JOIN bargs b USING (id)
LEFT JOIN sub s USING (id), atom_window w;

-- (a) pd.build per send, per minute and for the whole window (minute NULL), per
-- pd-send process and for all of them (grp -1), beside the load of that minute:
--   sends_per_s        sends started in the minute / its length (the last minute can be short)
--   build_*_ms         a send's pd.build calls summed (sends that ran pd.build)
--   build_share        sum pd.build / sum send wall; build_gc_share GC inside pd.build
--   inflight_mean      the process's sends in flight during pd.build (time-weighted)
--   pages_mean         pd.build pages per send (argument capture); dst_blocks_mean pd.xfer dst_blocks
--   transfers          distinct pd.xfer transfer ids (requests) started in the minute;
--                      sends_per_transfer, dst_blocks_per_transfer (a request's pages over
--                      the grp's sends: every stage and consumer rank for -1)
--   client_inflight    client requests in flight ('client · requests' lanes)
--   requests_per_s     client 'request' records started in the minute
--   nic_tx_gb_per_s    producer node NIC tx ('<node> · node (<host>)' '* tx GB/s', Store
--                      traffic included): a process's node; for -1 every pd-send node
--   nic_mb_per_request NIC tx / client requests; nic_mb_per_send NIC tx / sends on those nodes
CREATE PERFETTO TABLE atom_pd_build_minute(
  grp LONG, process STRING, node STRING, stage LONG, minute LONG, from_s DOUBLE, span_s DOUBLE,
  sends LONG, sends_per_s DOUBLE, build_sends LONG, build_calls_per_send DOUBLE,
  build_p50_ms DOUBLE, build_p90_ms DOUBLE, build_p99_ms DOUBLE, build_mean_ms DOUBLE, build_max_ms DOUBLE,
  build_share DOUBLE, build_gc_share DOUBLE, xfer_p50_ms DOUBLE, xfer_p90_ms DOUBLE,
  queue_p50_ms DOUBLE, queue_p90_ms DOUBLE, queue_mean_ms DOUBLE, inflight_mean DOUBLE,
  pages_mean DOUBLE, dst_blocks_mean DOUBLE, transfers LONG, sends_per_transfer DOUBLE, dst_blocks_per_transfer DOUBLE,
  client_inflight DOUBLE, requests_per_s DOUBLE, nic_tx_gb_per_s DOUBLE, nic_mb_per_request DOUBLE,
  nic_mb_per_send DOUBLE
) AS
WITH d1 AS (
  SELECT upid AS grp, process, node, stage, minute, dur, queue_ms, build_calls, build_ms, build_gc_ms, pages,
    dst_blocks, transfer, build_inflight
  FROM atom_pd_send_one
  UNION ALL
  SELECT -1, '(all pd-send)', NULL, NULL, minute, dur, queue_ms, build_calls, build_ms, build_gc_ms, pages,
    dst_blocks, transfer, build_inflight
  FROM atom_pd_send_one
),
d AS (
  SELECT * FROM d1
  UNION ALL
  SELECT grp, process, node, stage, NULL, dur, queue_ms, build_calls, build_ms, build_gc_ms, pages,
    dst_blocks, transfer, build_inflight
  FROM d1
),
r AS (
  SELECT d.*,
    row_number() OVER (PARTITION BY grp, minute ORDER BY build_ms) AS rb,
    row_number() OVER (PARTITION BY grp, minute ORDER BY dur) AS rx,
    row_number() OVER (PARTITION BY grp, minute ORDER BY queue_ms) AS rq,
    count(*) OVER (PARTITION BY grp, minute) AS n,
    count(build_ms) OVER (PARTITION BY grp, minute) AS nb,
    count(queue_ms) OVER (PARTITION BY grp, minute) AS nq
  FROM d
),
agg AS (
  SELECT grp, max(process) AS process, max(node) AS node, max(stage) AS stage, minute, count(*) AS sends,
    count(build_ms) AS build_sends, avg(iif(build_ms IS NOT NULL, build_calls, NULL)) AS calls_per_send,
    max(iif(build_ms IS NOT NULL AND rb = (n - nb) + max(1, CAST(ceil(0.5 * nb) AS INT)), build_ms, NULL)) AS b50,
    max(iif(build_ms IS NOT NULL AND rb = (n - nb) + max(1, CAST(ceil(0.9 * nb) AS INT)), build_ms, NULL)) AS b90,
    max(iif(build_ms IS NOT NULL AND rb = (n - nb) + max(1, CAST(ceil(0.99 * nb) AS INT)), build_ms, NULL)) AS b99,
    avg(build_ms) AS bmean, max(build_ms) AS bmax,
    sum(build_ms) * 1e6 / sum(dur) AS bshare, sum(build_gc_ms) / nullif(sum(build_ms), 0) AS bgc,
    max(iif(rx = max(1, CAST(ceil(0.5 * n) AS INT)), dur, NULL)) / 1e6 AS x50,
    max(iif(rx = max(1, CAST(ceil(0.9 * n) AS INT)), dur, NULL)) / 1e6 AS x90,
    max(iif(queue_ms IS NOT NULL AND rq = (n - nq) + max(1, CAST(ceil(0.5 * nq) AS INT)), queue_ms, NULL)) AS q50,
    max(iif(queue_ms IS NOT NULL AND rq = (n - nq) + max(1, CAST(ceil(0.9 * nq) AS INT)), queue_ms, NULL)) AS q90,
    avg(queue_ms) AS qmean, sum(build_inflight * build_ms) / sum(iif(build_inflight IS NOT NULL, build_ms, NULL)) AS infl,
    avg(pages) AS pg, avg(dst_blocks) AS dstb, count(DISTINCT transfer) AS tr,
    count(transfer) * 1.0 / nullif(count(DISTINCT transfer), 0) AS spt,
    sum(iif(transfer IS NOT NULL, dst_blocks, NULL)) * 1.0 / nullif(count(DISTINCT transfer), 0) AS bpt
  FROM r GROUP BY grp, minute
),
cl AS (
  SELECT i.ts, i.dur, i.value FROM atom_proc_counter_iv i
  WHERE i.process GLOB 'client · requests*' AND i.track = 'requests in flight' AND i.dur > 0
),
inflight AS (
  SELECT (cl.ts - w.ts) / 60000000000 AS minute, sum(cl.value * cl.dur) / sum(cl.dur) AS v FROM cl, atom_window w GROUP BY 1
  UNION ALL
  SELECT NULL, sum(value * dur) / sum(dur) FROM cl HAVING count(*) > 0
),
req AS (
  SELECT (q.ts - w.ts) / 60000000000 AS minute, count(*) AS n
  FROM atom_request q, atom_window w WHERE q.ts >= w.ts AND q.ts < w.ts_end GROUP BY 1
  UNION ALL
  SELECT NULL, count(*) FROM atom_request q, atom_window w WHERE q.ts >= w.ts AND q.ts < w.ts_end HAVING count(*) > 0
),
nic1 AS (
  SELECT i.node, (i.ts - w.ts) / 60000000000 AS minute, sum(i.value * i.dur) / 1e9 AS gb
  FROM atom_proc_counter_iv i, atom_window w
  WHERE i.role GLOB 'node (*' AND i.track GLOB '* tx GB/s' AND i.dur > 0
    AND i.node IN (SELECT DISTINCT node FROM atom_pd_send_one)
  GROUP BY 1, 2
),
nic2 AS (SELECT node, minute, gb FROM nic1 UNION ALL SELECT node, NULL, sum(gb) FROM nic1 GROUP BY node),
nic AS (SELECT node, minute, gb FROM nic2 UNION ALL SELECT NULL, minute, sum(gb) FROM nic2 GROUP BY minute),
ns1 AS (SELECT node, minute, count(*) AS n FROM atom_pd_send_one GROUP BY node, minute),
ns2 AS (SELECT node, minute, n FROM ns1 UNION ALL SELECT node, NULL, sum(n) FROM ns1 GROUP BY node),
nsends AS (SELECT node, minute, n FROM ns2 UNION ALL SELECT NULL, minute, sum(n) FROM ns2 GROUP BY minute),
span AS (
  SELECT a.grp, a.minute,
    iif(a.minute IS NULL, w.dur, min(w.ts_end, w.ts + (a.minute + 1) * 60000000000) - (w.ts + a.minute * 60000000000)) / 1e9 AS s,
    iif(a.minute IS NULL, 0, a.minute * 60.0) AS from_s
  FROM agg a, atom_window w
)
SELECT a.grp, a.process, a.node, a.stage, a.minute, sp.from_s, sp.s AS span_s,
  a.sends, a.sends / sp.s AS sends_per_s, a.build_sends, a.calls_per_send AS build_calls_per_send,
  a.b50 AS build_p50_ms, a.b90 AS build_p90_ms, a.b99 AS build_p99_ms, a.bmean AS build_mean_ms,
  a.bmax AS build_max_ms, a.bshare AS build_share, a.bgc AS build_gc_share, a.x50 AS xfer_p50_ms,
  a.x90 AS xfer_p90_ms, a.q50 AS queue_p50_ms, a.q90 AS queue_p90_ms, a.qmean AS queue_mean_ms,
  a.infl AS inflight_mean, a.pg AS pages_mean, a.dstb AS dst_blocks_mean, iif(a.tr > 0, a.tr, NULL) AS transfers,
  a.spt AS sends_per_transfer, a.bpt AS dst_blocks_per_transfer,
  fl.v AS client_inflight, rq.n / sp.s AS requests_per_s,
  nc.gb / sp.s AS nic_tx_gb_per_s, nc.gb * 1e3 / rq.n AS nic_mb_per_request, nc.gb * 1e3 / nsd.n AS nic_mb_per_send
FROM agg a
JOIN span sp ON sp.grp = a.grp AND sp.minute IS a.minute
LEFT JOIN inflight fl ON fl.minute IS a.minute
LEFT JOIN req rq ON rq.minute IS a.minute
LEFT JOIN nic nc ON nc.node IS a.node AND nc.minute IS a.minute
LEFT JOIN nsends nsd ON nsd.node IS a.node AND nsd.minute IS a.minute
ORDER BY a.grp = -1 DESC, a.stage, a.grp, a.minute IS NOT NULL, a.minute;

-- (a) ms = a + b * x per send (least squares over the window's sends that ran
-- pd.build), per pd-send process and for all (grp -1). x (argument captures only when recorded):
--   'items'                  pd.build items (regions x slot chunks: the per-item loop's count);
--   'pages', 'desc'          pd.build pages (len(dst)), descriptors out;
--   'dst_blocks'             pd.xfer dst_blocks (the send's pages, when pd.build has no args);
--   'sends in flight'        the process's sends in flight during the build (time-weighted);
--   'others in pd.rdma'      other threads in pd.rdma during the build (time-weighted count);
--   'others in pd.build'     other threads in pd.build during the build.
-- The last three are contention tests: with one GIL a build slows with the
-- Python work that runs beside it (b = ms more per extra thread there).
-- fixed_share = a / mean ms; scaling_share = b * mean x / mean ms.
-- verdict rules (n >= 30, x varies):
--   size x: R^2 >= 0.5 and b >= 0.1 us a page / desc / dst block (1 us an item): 'per-element
--     work at Python speed'; R^2 >= 0.5 below that: 'scales, vectorized (ns per element)';
--     R^2 < 0.2: 'mostly fixed per send'; else 'partly scales'. (A numpy op costs ~1-10 ns an
--     element; one Python loop iteration with small numpy calls ~1-50 us.)
--   beside x: R^2 >= 0.2 and b > 0: 'slower with <x> (contention or the schedule)'; R^2 >= 0.2
--     and b < 0: 'faster with <x> (the schedule, not contention)'; else 'no linear relation
--     with <x> (weak test: ...)'. A correlation, not a cause, and a weak one: sends of one
--     batch start together, so a build's place in the batch moves every x at once, and a
--     time-weighted count is a poor proxy for who holds the GIL (atom_pd_build_wait_holders
--     and atom_pd_build_blockers say who ran instead).
CREATE PERFETTO TABLE atom_pd_build_fit(
  grp LONG, process STRING, stage LONG, x STRING, n LONG, x_mean DOUBLE, x_min DOUBLE, x_max DOUBLE,
  y_mean_ms DOUBLE, a_ms DOUBLE, b_ms DOUBLE, b_us DOUBLE, r2 DOUBLE, fixed_share DOUBLE, scaling_share DOUBLE,
  verdict STRING
) AS
WITH p1 AS (
  SELECT upid AS grp, process, stage, 'items' AS x, items AS xv, build_ms AS y FROM atom_pd_send_one
  WHERE build_ms IS NOT NULL AND items IS NOT NULL
  UNION ALL
  SELECT upid, process, stage, 'pages', pages, build_ms FROM atom_pd_send_one
  WHERE build_ms IS NOT NULL AND pages IS NOT NULL
  UNION ALL
  SELECT upid, process, stage, 'desc', descs, build_ms FROM atom_pd_send_one
  WHERE build_ms IS NOT NULL AND descs IS NOT NULL
  UNION ALL
  SELECT upid, process, stage, 'dst_blocks', dst_blocks, build_ms FROM atom_pd_send_one
  WHERE build_ms IS NOT NULL AND dst_blocks IS NOT NULL
  UNION ALL
  SELECT upid, process, stage, 'sends in flight', build_inflight, build_ms FROM atom_pd_send_one
  WHERE build_ms IS NOT NULL AND build_inflight IS NOT NULL
  UNION ALL
  SELECT upid, process, stage, 'others in pd.rdma', build_rdma_others, build_ms FROM atom_pd_send_one
  WHERE build_ms IS NOT NULL AND build_rdma_others IS NOT NULL
  UNION ALL
  SELECT upid, process, stage, 'others in pd.build', build_build_others, build_ms FROM atom_pd_send_one
  WHERE build_ms IS NOT NULL AND build_build_others IS NOT NULL
),
pts AS (SELECT * FROM p1 UNION ALL SELECT -1, '(all pd-send)', NULL, x, xv, y FROM p1),
m AS (
  SELECT grp, x, max(process) AS process, max(stage) AS stage, count(*) AS n, avg(xv) AS mx, avg(y) AS my,
    min(xv) AS x_min, max(xv) AS x_max
  FROM pts GROUP BY grp, x
),
s AS (
  SELECT p.grp, p.x, sum((p.xv - m.mx) * (p.y - m.my)) AS sxy, sum((p.xv - m.mx) * (p.xv - m.mx)) AS sxx,
    sum((p.y - m.my) * (p.y - m.my)) AS syy
  FROM pts p JOIN m USING (grp, x) GROUP BY p.grp, p.x
),
f AS (
  SELECT m.*, iif(s.sxx > 1e-12 * m.n, s.sxy / s.sxx, NULL) AS b, s.sxy * s.sxy / nullif(s.sxx * s.syy, 0) AS r2
  FROM m JOIN s USING (grp, x)
)
SELECT grp, process, stage, x, n, mx AS x_mean, x_min, x_max, my AS y_mean_ms,
  my - b * mx AS a_ms, b AS b_ms, b * 1e3 AS b_us, r2,
  (my - b * mx) / nullif(my, 0) AS fixed_share, b * mx / nullif(my, 0) AS scaling_share,
  CASE
    WHEN n < 30 THEN 'too few sends'
    WHEN b IS NULL THEN 'x does not vary'
    WHEN x NOT IN ('items', 'pages', 'desc', 'dst_blocks') THEN
      CASE WHEN b > 0 AND r2 >= 0.2 THEN 'slower with ' || x || ' (contention or the schedule)'
           WHEN b < 0 AND r2 >= 0.2 THEN 'faster with ' || x || ' (the schedule, not contention)'
           ELSE 'no linear relation with ' || x || ' (weak test: read atom_pd_build_blockers)' END
    WHEN r2 >= 0.5 AND b * 1e3 >= iif(x = 'items', 1.0, 0.1) THEN 'per-element work at Python speed'
    WHEN r2 >= 0.5 THEN 'scales, vectorized (ns per element)'
    WHEN r2 < 0.2 THEN 'mostly fixed per send'
    ELSE 'partly scales'
  END AS verdict
FROM f
ORDER BY grp = -1 DESC, stage, grp, x;

-- (b) pd.build's own CPU share, from the span CPU clocks alone (no samples, no
-- counters needed). pd.build has no clock of its own; pd.xfer and some of its
-- sub-steps (pd.rdma ...: 'clocked') have. Per send, rest = the send minus its
-- clocked sub-steps, in wall and CPU. Then
--   build_cpu_max = min(1, rest CPU / pd.build wall): pd.build is on CPU at most
--     this share of its wall, even if every other unclocked step never ran;
--   build_cpu_fit, other_cpu_fit: rest CPU = c1 * pd.build wall + c2 * (rest wall -
--     pd.build wall), least squares without intercept over the sends: the on-CPU
--     share of pd.build and of the other unclocked steps; NULL unless fit_r2 (its
--     R^2) >= 0.3 (a build of near-constant length cannot be told from the rest);
--   build_wait_ms = pd.build wall * (1 - its on-CPU share: the fit, else the bound);
--     build_wait_src 'fit', or 'bound' (from build_cpu_max: a lower bound of the wait).
-- The off-CPU part of pd.build (pure Python / numpy: no I/O) is a wait for the
-- GIL or for a CPU (run queue), and a page fault now and then.
-- verdict: build_cpu_max under the pd_build_cpu row -> 'pd.build waits more than it runs'; else
-- 'pd.build may be CPU-bound'.
CREATE PERFETTO TABLE atom_pd_build_cpu(
  grp LONG, process STRING, stage LONG, sends LONG, xfer_ms DOUBLE, xfer_cpu_ms DOUBLE, clocked_ms DOUBLE,
  clocked_cpu_ms DOUBLE, rest_ms DOUBLE, rest_cpu_ms DOUBLE, build_ms DOUBLE, build_cpu_max DOUBLE,
  build_cpu_fit DOUBLE, other_cpu_fit DOUBLE, fit_r2 DOUBLE, build_wait_ms DOUBLE, build_wait_src STRING,
  verdict STRING
) AS
WITH z1 AS (
  SELECT upid AS grp, process, stage, dur / 1e6 AS x, cpu_ms AS c, build_ms AS b,
    coalesce(clocked_ms, 0) AS kw, coalesce(clocked_cpu_ms, 0) AS kc
  FROM atom_pd_send_one WHERE cpu_ms IS NOT NULL AND build_ms IS NOT NULL
),
z AS (
  SELECT grp, process, stage, x, c, b, kw, kc, c - kc AS y, b AS x1, x - kw - b AS x2 FROM z1
  UNION ALL
  SELECT -1, '(all pd-send)', NULL, x, c, b, kw, kc, c - kc, b, x - kw - b FROM z1
),
n AS (
  SELECT grp, max(process) AS process, max(stage) AS stage, count(*) AS sends, avg(x) AS mx, avg(c) AS mc,
    avg(kw) AS mkw, avg(kc) AS mkc, avg(y) AS my, avg(b) AS mb,
    sum(x1 * x1) AS a11, sum(x1 * x2) AS a12, sum(x2 * x2) AS a22, sum(x1 * y) AS b1, sum(x2 * y) AS b2
  FROM z GROUP BY grp
),
f AS (
  SELECT n.*, nullif(a11 * a22 - a12 * a12, 0) AS det FROM n
),
g AS (
  SELECT f.*, (b1 * a22 - b2 * a12) / det AS c1, (a11 * b2 - a12 * b1) / det AS c2 FROM f
),
r AS (
  SELECT g.grp, 1 - sum((z.y - g.c1 * z.x1 - g.c2 * z.x2) * (z.y - g.c1 * z.x1 - g.c2 * z.x2))
    / nullif(sum((z.y - g.my) * (z.y - g.my)), 0) AS r2
  FROM z JOIN g USING (grp) GROUP BY g.grp
)
SELECT g.grp, g.process, g.stage, g.sends, g.mx AS xfer_ms, g.mc AS xfer_cpu_ms, g.mkw AS clocked_ms,
  g.mkc AS clocked_cpu_ms, g.mx - g.mkw AS rest_ms, g.my AS rest_cpu_ms, g.mb AS build_ms,
  min(1.0, g.my / nullif(g.mb, 0)) AS build_cpu_max, iif(r.r2 >= 0.3, g.c1, NULL) AS build_cpu_fit,
  iif(r.r2 >= 0.3, g.c2, NULL) AS other_cpu_fit, r.r2 AS fit_r2,
  g.mb * (1 - max(0.0, min(1.0, iif(r.r2 >= 0.3, g.c1, g.my / g.mb)))) AS build_wait_ms,
  iif(r.r2 >= 0.3, 'fit', 'bound') AS build_wait_src,
  iif(g.my / nullif(g.mb, 0) < atom_th('pd_build_cpu'), 'pd.build waits more than it runs (GIL or run queue)', 'pd.build may be CPU-bound') AS verdict
FROM g JOIN r USING (grp)
ORDER BY g.grp = -1 DESC, g.stage, g.grp;

-- Samples of the pd-send threads inside a send (pd.xfer on their thread), with
-- the pd.build they fell in (NULL outside one) and their deepest span.
CREATE PERFETTO TABLE _atom_pd_sample(
  id LONG, ts LONG, upid LONG, utid LONG, weight LONG, leaf STRING, callsite_id LONG, in_build LONG, span STRING
) AS
WITH smp AS (SELECT id, ts, dur, utid, upid, weight, leaf, callsite_id FROM atom_sample
             WHERE utid IN (SELECT DISTINCT utid FROM atom_pd_xfer)),
xf AS (SELECT id, ts, dur, utid FROM _atom_pd_span WHERE name = 'pd.xfer' AND dur > 0),
bl AS (SELECT id, ts, dur, utid FROM _atom_pd_span WHERE (name = 'pd.build' OR parent = 'pd.build') AND dur > 0),
in_x AS (SELECT DISTINCT id_0 AS id FROM _interval_intersect!((smp, xf), (utid))),
in_b AS (SELECT DISTINCT id_0 AS id FROM _interval_intersect!((smp, bl), (utid))),
-- MATERIALIZED (here and in the tables below): inlined, the CTE is read again for every row it joins
sp AS MATERIALIZED (SELECT sample_id AS id, span FROM atom_sample_span WHERE sample_id IN (SELECT id FROM in_x))
SELECT s.id, s.ts, s.upid, s.utid, s.weight, s.leaf, s.callsite_id, s.id IN (SELECT id FROM in_b) AS in_build, sp.span
FROM smp s JOIN in_x USING (id) LEFT JOIN sp USING (id);

-- The stuck sends (wall >= 50 ms and >= 5x their process's p90) with their event: a send that
-- starts within 100 ms of the previous ones' end joins their event, across every pd-send.
CREATE PERFETTO TABLE _atom_pd_stall_send(id LONG, upid LONG, utid LONG, ts LONG, dur LONG, cpu_ms DOUBLE, event LONG) AS
WITH p90 AS (
  SELECT upid, max(iif(rn = max(1, CAST(ceil(0.9 * n) AS INT)), dur, NULL)) AS p90
  FROM (SELECT upid, dur, row_number() OVER (PARTITION BY upid ORDER BY dur) AS rn,
          count(*) OVER (PARTITION BY upid) AS n FROM atom_pd_send_one)
  GROUP BY upid
),
lng AS (
  SELECT o.id, o.upid, o.utid, o.ts, o.dur, o.cpu_ms FROM atom_pd_send_one o JOIN p90 USING (upid)
  WHERE o.dur >= 50000000 AND o.dur >= 5 * p90.p90
),
e1 AS (
  SELECT lng.*, max(ts + dur) OVER (ORDER BY ts, id ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prev_end
  FROM lng
)
SELECT id, upid, utid, ts, dur, cpu_ms,
  sum(iif(prev_end IS NULL OR ts > prev_end + 100000000, 1, 0)) OVER (ORDER BY ts, id ROWS UNBOUNDED PRECEDING) AS event
FROM e1;

-- Each staging slot (pd.slot) of a send in the window: staged = a pd.build under it (page runs
-- written in place, one descriptor each), else landed (one descriptor to a decode landing slot).
CREATE PERFETTO TABLE _atom_pd_slot(id LONG, root_id LONG, ts LONG, staged LONG, rdma_ms DOUBLE, build_ms DOUBLE) AS
WITH sl AS MATERIALIZED (
  SELECT id, ts, dur, utid, root_id FROM atom_span
  WHERE name = 'pd.slot' AND dur > 0 AND root_id IN (SELECT id FROM atom_pd_send_one)
),
sl2 AS (SELECT id, ts, dur, utid FROM sl),
bl AS (SELECT id, ts, dur, utid FROM atom_span WHERE root = 'pd.xfer' AND name = 'pd.build' AND parent = 'pd.slot' AND dur > 0),
rd AS (SELECT id, ts, dur, utid FROM atom_span WHERE root = 'pd.xfer' AND name = 'pd.rdma' AND dur > 0),
b AS MATERIALIZED (SELECT id_0 AS id, sum(dur) AS d FROM _interval_intersect!((sl2, bl), (utid)) GROUP BY id_0),
r AS MATERIALIZED (SELECT id_0 AS id, sum(dur) AS d FROM _interval_intersect!((sl2, rd), (utid)) GROUP BY id_0)
SELECT sl.id, sl.root_id, sl.ts, b.id IS NOT NULL AS staged, coalesce(r.d, 0) / 1e6 AS rdma_ms,
  coalesce(b.d, 0) / 1e6 AS build_ms
FROM sl LEFT JOIN r USING (id) LEFT JOIN b USING (id);

-- Per send with staging slots: slots, staged slots, pd.rdma ms on each path, pd.build ms, stuck or not.
CREATE PERFETTO TABLE _atom_pd_slot_send(id LONG, slots LONG, staged LONG, rdma_staged_ms DOUBLE, rdma_landed_ms DOUBLE,
  build_ms DOUBLE, stuck LONG) AS
SELECT root_id AS id, count(*) AS slots, sum(staged) AS staged, sum(iif(staged, rdma_ms, 0)) AS rdma_staged_ms,
  sum(iif(staged, 0, rdma_ms)) AS rdma_landed_ms, sum(build_ms) AS build_ms,
  root_id IN (SELECT id FROM _atom_pd_stall_send) AS stuck
FROM _atom_pd_slot GROUP BY root_id;

-- Per stall event what coincides with it: transfer size and path (window_* = the sends not stuck),
-- landing credit waits that ran out, the longest pd-send GC pass, KFD evictions and memory stalls
-- (pd-send and decode nodes), Store.
CREATE PERFETTO TABLE _atom_pd_stall_attr(
  event LONG, big_share DOUBLE, slots_per_send DOUBLE, window_slots_per_send DOUBLE,
  window_big_slots_per_send DOUBLE, staged_share DOUBLE,
  window_staged_share DOUBLE, credit_timeouts LONG, staged_rdma_share DOUBLE, rdma_staged_ms DOUBLE,
  rdma_landed_ms DOUBLE, window_rdma_staged_ms DOUBLE, window_rdma_landed_ms DOUBLE, staged_cost_share DOUBLE,
  landing LONG, gc_ms DOUBLE, gc_process STRING, gc_gen STRING, gc_proc_share DOUBLE, kfd_evicted_s DOUBLE,
  mem_stall_per_s DOUBLE, store_evicted_gib_s DOUBLE, window_store_evicted_gib_s DOUBLE
) AS
WITH st AS MATERIALIZED (SELECT * FROM _atom_pd_stall_send),
ev AS MATERIALIZED (SELECT event, min(ts) AS t0, max(ts + dur) AS t1, count(*) AS sends FROM st GROUP BY event),
ss AS MATERIALIZED (
  SELECT s.id, s.event, s.dur, coalesce(x.slots, 0) AS slots, coalesce(x.staged, 0) AS staged, x.rdma_staged_ms,
    x.rdma_landed_ms, x.build_ms
  FROM st s LEFT JOIN _atom_pd_slot_send x USING (id)
),
sz AS (  -- big = >= 2 staging slots (a request's KV the decode did not hold)
  SELECT event, avg(slots >= 2) AS big_share, avg(slots) AS spp,
    sum(iif(slots >= 2, staged, 0)) * 1.0 / nullif(sum(iif(slots >= 2, slots, 0)), 0) AS staged_share,
    sum(rdma_staged_ms) / nullif(sum(rdma_staged_ms) + sum(rdma_landed_ms), 0) AS rdma_staged_share,
    sum(iif(slots >= 2, rdma_staged_ms, 0)) / nullif(sum(iif(slots >= 2, staged, 0)), 0) AS rs,
    sum(iif(slots >= 2, rdma_landed_ms, 0)) / nullif(sum(iif(slots >= 2, slots - staged, 0)), 0) AS rl,
    sum(rdma_staged_ms) AS rs_sum, sum(staged) AS n_staged, sum(iif(staged > 0, build_ms, 0)) AS build_sum,
    sum(dur) / 1e6 AS wall_ms
  FROM ss GROUP BY event
),
base AS (
  SELECT
    (SELECT avg(coalesce(x.slots, 0)) FROM atom_pd_send_one o LEFT JOIN _atom_pd_slot_send x USING (id)
     WHERE o.id NOT IN (SELECT id FROM st)) AS spp,
    sum(iif(slots >= 2, slots, 0)) * 1.0 / nullif(sum(slots >= 2), 0) AS big_spp,
    sum(iif(slots >= 2, staged, 0)) * 1.0 / nullif(sum(iif(slots >= 2, slots, 0)), 0) AS staged_share,
    sum(iif(slots >= 2, rdma_staged_ms, 0)) / nullif(sum(iif(slots >= 2, staged, 0)), 0) AS rs,
    sum(iif(slots >= 2, rdma_landed_ms, 0)) / nullif(sum(iif(slots >= 2, slots - staged, 0)), 0) AS rl
  FROM _atom_pd_slot_send WHERE NOT stuck
),
cw AS (  -- a wait that runs out stages the rest of its send and ends its waits:
  -- a send's last credit wait with a staged slot after it
  SELECT s.event, count(*) AS n
  FROM (SELECT root_id, max(ts + dur) AS t_end FROM atom_span
        WHERE name = 'pd.credit_wait' AND root_id IN (SELECT id FROM st) GROUP BY root_id) a
  JOIN st s ON s.id = a.root_id
  JOIN (SELECT root_id, max(ts) AS ts FROM _atom_pd_slot WHERE staged GROUP BY root_id) x
    ON x.root_id = a.root_id AND x.ts >= a.t_end
  GROUP BY s.event
),
gc AS (
  SELECT ev.event, g.upid, g.name, g.dur, row_number() OVER (PARTITION BY ev.event ORDER BY g.dur DESC) AS rn
  FROM ev JOIN atom_span g ON g.ts < ev.t1 AND g.ts + g.dur > ev.t0
  WHERE g.upid IN (SELECT DISTINCT upid FROM atom_pd_xfer) AND g.name GLOB 'gc.gen*'
),
gcs AS (
  SELECT gc.event, gc.dur, gc.name, p.label,
    (SELECT count(*) FROM st WHERE st.event = gc.event AND st.upid = gc.upid) AS n
  FROM gc LEFT JOIN atom_process p USING (upid) WHERE gc.rn = 1
),
pd_nodes AS (SELECT DISTINCT node FROM atom_process WHERE upid IN (SELECT upid FROM atom_pd_xfer) OR node GLOB 'D*'),
kfd AS (  -- event +- 5 s on the pd-send and decode nodes (a slow decode holds the landing credits)
  SELECT ev.event, sum(i.value * (min(i.ts + i.dur, ev.t1 + 5000000000) - max(i.ts, ev.t0 - 5000000000))) / 1e9 AS s
  FROM ev JOIN _atom_health_iv i ON i.ts < ev.t1 + 5000000000 AND i.ts + i.dur > ev.t0 - 5000000000
  WHERE i.kind = 'kfd' AND i.value > 0 AND i.node IN (SELECT node FROM pd_nodes)
  GROUP BY ev.event
),
mem AS (
  SELECT ev.event, sum(i.value * (min(i.ts + i.dur, ev.t1 + 5000000000) - max(i.ts, ev.t0 - 5000000000)))
    / (ev.t1 - ev.t0 + 10000000000) AS r
  FROM ev JOIN _atom_health_iv i ON i.ts < ev.t1 + 5000000000 AND i.ts + i.dur > ev.t0 - 5000000000
  WHERE i.kind = 'memory' AND i.series IN ('compact_stall/s', 'allocstall/s') AND i.node IN (SELECT node FROM pd_nodes)
  GROUP BY ev.event
),
sto0 AS (  -- a value is the rate of the interval that starts at its ts
  SELECT c.ts, c.value, LEAD(c.ts) OVER (PARTITION BY c.track_id ORDER BY c.ts) AS t_next
  FROM counter c
  WHERE c.track_id IN (
    SELECT t.id FROM process_counter_track t JOIN atom_process p USING (upid)
    WHERE p.label = 'Store masters (metrics)' AND t.name GLOB '*evicted GiB/s')
),
sto AS (
  SELECT ev.event, sum(s.value * (min(s.t_next, ev.t1 + 5000000000) - max(s.ts, ev.t0 - 5000000000)))
    / (ev.t1 - ev.t0 + 10000000000) AS r
  FROM ev JOIN sto0 s ON s.ts < ev.t1 + 5000000000 AND s.t_next > ev.t0 - 5000000000
  GROUP BY ev.event
),
sto_w AS (
  SELECT sum(s.value * (min(s.t_next, w.ts_end) - max(s.ts, w.ts))) / w.dur AS r
  FROM sto0 s, atom_window w WHERE s.ts < w.ts_end AND s.t_next > w.ts
)
SELECT ev.event, sz.big_share, sz.spp AS slots_per_send, base.spp AS window_slots_per_send,
  base.big_spp AS window_big_slots_per_send, sz.staged_share,
  base.staged_share AS window_staged_share, coalesce(cw.n, 0) AS credit_timeouts, sz.rdma_staged_share AS staged_rdma_share,
  sz.rs AS rdma_staged_ms, sz.rl AS rdma_landed_ms, base.rs AS window_rdma_staged_ms, base.rl AS window_rdma_landed_ms,
  -- what the staged slots cost over landing them: their pd.rdma past the landed rate, plus their pd.build
  max(0.0, sz.rs_sum - sz.n_staged * coalesce(sz.rl, base.rl, 0) + sz.build_sum) / nullif(sz.wall_ms, 0) AS staged_cost_share,
  EXISTS (SELECT 1 FROM atom_span WHERE name = 'pd.credit_wait') AS landing,
  gcs.dur / 1e6 AS gc_ms, gcs.label AS gc_process, gcs.name AS gc_gen, gcs.n * 1.0 / ev.sends AS gc_proc_share,
  iif(EXISTS (SELECT 1 FROM _atom_health_ev_track WHERE node IN (SELECT node FROM pd_nodes)), coalesce(kfd.s, 0.0), NULL)
    AS kfd_evicted_s,
  iif(EXISTS (SELECT 1 FROM _atom_health_iv WHERE kind = 'memory' AND series IN ('compact_stall/s', 'allocstall/s')
                AND node IN (SELECT node FROM pd_nodes)), coalesce(mem.r, 0.0), NULL) AS mem_stall_per_s,
  iif(EXISTS (SELECT 1 FROM sto0), coalesce(sto.r, 0.0), NULL) AS store_evicted_gib_s,
  (SELECT r FROM sto_w) AS window_store_evicted_gib_s
FROM ev LEFT JOIN sz USING (event) LEFT JOIN cw USING (event) LEFT JOIN gcs USING (event) LEFT JOIN kfd USING (event)
LEFT JOIN mem USING (event) LEFT JOIN sto USING (event), base;

-- (b) Send stalls: sends far slower than their process's usual (wall >= 50 ms and
-- >= 5x its p90), grouped into events (a send that starts within 100 ms of the
-- previous ones' end joins their event, across every pd-send). Per event: its
-- time (from_s: seconds after the window start), the processes and threads stuck,
-- of the sender threads those processes have (all stuck = the pool is exhausted
-- and every later send queues), the sub-step holding most of the stuck sends'
-- self time and its share, their on-CPU share (span CPU clock: near 1 = spinning,
-- e.g. a busy-polled RDMA completion; near 0 = blocked), and the queue it left:
-- the longest paired queue wait and the sends queued >= 100 ms that started from
-- the event's start to 5 s after its end (both NULL when none of those sends has a paired
-- queue wait: a runner's sends, or no listener span). scope: 'every pd-send' when all the
-- trace's pd-send processes stall together (a shared cause: every stage sends its
-- layers of the same requests), else 'some pd-sends'. idle_before_s: seconds since the last
-- send of any pd-send ended before the event: from the full-window aggregates when the
-- trace has them (export-run --cut: the last bin before the event's with pd.xfer wall,
-- exact to a bin), else from the slices of the detail window holding the event (NULL:
-- no send before it in the export; between cuts there are no slices). A stall on the
-- first sends after an idle gap is a cold path (a connection,
-- registration or remote page warm-up), not load; nic_tx_gb_per_s
-- and nic_tx_window_gb_per_s: the pd-send nodes' NIC tx during the event and over
-- the window (the kit's '* tx GB/s', each value the rate of the second before it):
-- a link-level stall drops tx, a sender-side one does not.
CREATE PERFETTO TABLE atom_pd_send_stalls(
  event LONG, from_s DOUBLE, dur_ms DOUBLE, scope STRING, processes LONG, pd_sends LONG, sends LONG,
  threads_stuck LONG, sender_threads LONG, max_send_ms DOUBLE, cpu_share DOUBLE, top_step STRING,
  top_step_share DOUBLE, queue_max_ms DOUBLE, queued_100ms LONG, idle_before_s DOUBLE, nic_tx_gb_per_s DOUBLE,
  nic_tx_window_gb_per_s DOUBLE,
  -- what coincides (_atom_pd_stall_attr); cause = the first rule below that holds, also = the
  -- other coincidences
  big_share DOUBLE, slots_per_send DOUBLE, window_slots_per_send DOUBLE, window_big_slots_per_send DOUBLE,
  staged_share DOUBLE, window_staged_share DOUBLE, credit_timeouts LONG, staged_rdma_share DOUBLE,
  rdma_staged_ms DOUBLE, rdma_landed_ms DOUBLE, window_rdma_staged_ms DOUBLE, window_rdma_landed_ms DOUBLE,
  staged_cost_share DOUBLE, landing LONG, gc_ms DOUBLE, gc_process STRING, gc_gen STRING, gc_proc_share DOUBLE,
  kfd_evicted_s DOUBLE, mem_stall_per_s DOUBLE, store_evicted_gib_s DOUBLE, window_store_evicted_gib_s DOUBLE,
  cause_key STRING, cause STRING, also STRING
) AS
WITH lng AS MATERIALIZED (SELECT id, upid, utid, ts, dur, cpu_ms FROM _atom_pd_stall_send),
e2 AS MATERIALIZED (SELECT * FROM _atom_pd_stall_send),
ev AS MATERIALIZED (  -- small; joined with every send below
  SELECT event, min(ts) AS t0, max(ts + dur) AS t1, count(DISTINCT upid) AS processes, count(*) AS sends,
    count(DISTINCT utid) AS threads_stuck, max(dur) AS max_dur,
    sum(cpu_ms) * 1e6 / nullif(sum(iif(cpu_ms IS NOT NULL, dur, NULL)), 0) AS cpu_share, sum(dur) AS wall
  FROM e2 GROUP BY event
),
workers AS (
  SELECT e.event, count(DISTINCT x.utid) AS n
  FROM (SELECT DISTINCT event, upid FROM e2) e JOIN _atom_pd_span x ON x.upid = e.upid AND x.name = 'pd.xfer'
  GROUP BY e.event
),
steps AS (
  SELECT e2.event, a.name, sum(a.self_dur) AS self_dur
  FROM e2 JOIN (SELECT root_id, name, self_dur FROM atom_span
                WHERE root_id IN (SELECT id FROM lng)) a ON a.root_id = e2.id
  GROUP BY e2.event, a.name
),
top AS (
  SELECT event, name, self_dur, row_number() OVER (PARTITION BY event ORDER BY self_dur DESC) AS rn FROM steps
),
q AS (
  SELECT ev.event, max(o.queue_ms) AS qmax,
    iif(count(o.queue_ms) > 0, sum(iif(o.queue_ms >= 100, 1, 0)), NULL) AS q100  -- NULL: no queue wait measured
  FROM ev JOIN atom_pd_send_one o ON o.ts >= ev.t0 AND o.ts <= ev.t1 + 5000000000
  GROUP BY ev.event
),
-- node NIC tx (a value is the rate over the interval that starts at its ts)
nic0 AS (  -- the tracks first: an aggregated export has millions of other counter values
  SELECT c.track_id, c.ts, c.value, LEAD(c.ts) OVER (PARTITION BY c.track_id ORDER BY c.ts) AS t_next
  FROM counter c
  WHERE c.track_id IN (
    SELECT t.id FROM process_counter_track t JOIN atom_process p USING (upid)
    WHERE t.name GLOB '* tx GB/s' AND p.label GLOB 'node (*' AND p.node IN (SELECT DISTINCT node FROM atom_pd_send_one))
),
nic AS (SELECT track_id, ts AS a, t_next AS b, value FROM nic0 WHERE t_next > ts),
nic_ev AS (
  SELECT ev.event, sum(n.value * (min(n.b, ev.t1) - max(n.a, ev.t0))) / (ev.t1 - ev.t0) AS gbs
  FROM ev JOIN nic n ON n.a < ev.t1 AND n.b > ev.t0 GROUP BY ev.event
),
nic_w AS (
  SELECT sum(n.value * (min(n.b, w.ts_end) - max(n.a, w.ts))) / w.dur AS gbs
  FROM nic n, atom_window w WHERE n.a < w.ts_end AND n.b > w.ts
),
-- the idle gap before an event: every pd.xfer slice of the trace, kept only in the
-- detail window that holds the event when the export has detail windows
allx AS MATERIALIZED (
  SELECT sl.ts + sl.dur AS t_end FROM slice sl JOIN thread_track tt ON sl.track_id = tt.id
  JOIN thread th USING (utid) JOIN atom_process p ON p.upid = th.upid
  WHERE sl.name = 'pd.xfer'
),
dw AS MATERIALIZED (SELECT ts FROM slice WHERE name = 'detail window'),
evw AS MATERIALIZED (  -- each event's detail window start (NULL without detail windows)
  SELECT ev.event, ev.t0, (SELECT max(dw.ts) FROM dw WHERE dw.ts <= ev.t0) AS w0, EXISTS (SELECT 1 FROM dw) AS has_dw
  FROM ev
),
idle_sl AS (
  SELECT e.event, (e.t0 - max(a.t_end)) / 1e9 AS s FROM evw e JOIN allx a ON a.t_end <= e.t0
  WHERE NOT e.has_dw OR a.t_end >= e.w0
  GROUP BY e.event
),
-- or the aggregates: the pd-sends' pd.xfer wall per bin ('agg total' / 'agg self'), a
-- value held until the next; the last busy bin before the event's own bin
agb AS (
  SELECT coalesce((SELECT EXTRACT_ARG(arg_set_id, 'debug.bin_ns') FROM slice WHERE name = 'full window' LIMIT 1),
    1000000000) AS bin_ns
),
aggx AS MATERIALIZED (
  SELECT c.ts, LEAD(c.ts) OVER (PARTITION BY c.track_id ORDER BY c.ts) AS ts_next, c.value
  FROM counter c
  WHERE c.track_id IN (
    SELECT t.id FROM thread_counter_track t JOIN thread th USING (utid)
    WHERE th.upid IN (SELECT DISTINCT upid FROM atom_pd_xfer)
      AND (t.name IN ('agg total · pd.xfer', 'agg self · pd.xfer')
        OR t.name GLOB 'agg total · * > pd.xfer' OR t.name GLOB 'agg self · * > pd.xfer'))
),
idle_agg AS (
  SELECT e.event, (e.t0 - max(min(a.ts_next, e.b0))) / 1e9 AS s
  FROM (SELECT ev.event, ev.t0, ev.t0 / agb.bin_ns * agb.bin_ns AS b0 FROM ev, agb) e
  JOIN aggx a ON a.value > 0 AND a.ts < e.b0 AND a.ts_next IS NOT NULL
  GROUP BY e.event
),
idle AS (
  SELECT event, s FROM idle_agg WHERE EXISTS (SELECT 1 FROM aggx)
  UNION ALL
  SELECT event, s FROM idle_sl WHERE NOT EXISTS (SELECT 1 FROM aggx)
),
r0 AS (
  SELECT ev.event, (ev.t0 - w.ts) / 1e9 AS from_s, (ev.t1 - ev.t0) / 1e6 AS dur_ms,
    iif(ev.processes = (SELECT count(DISTINCT upid) FROM atom_pd_send_one) AND ev.processes > 1, 'every pd-send',
        'some pd-sends') AS scope,
    ev.processes, (SELECT count(DISTINCT upid) FROM atom_pd_send_one) AS pd_sends, ev.sends, ev.threads_stuck,
    wk.n AS sender_threads, ev.max_dur / 1e6 AS max_send_ms, ev.cpu_share,
    t.name AS top_step, t.self_dur * 1.0 / ev.wall AS top_step_share, q.qmax AS queue_max_ms, q.q100 AS queued_100ms,
    idle.s AS idle_before_s,
    ne.gbs AS nic_tx_gb_per_s, (SELECT gbs FROM nic_w) AS nic_tx_window_gb_per_s, a.big_share, a.slots_per_send,
    a.window_slots_per_send, a.window_big_slots_per_send, a.staged_share, a.window_staged_share, a.credit_timeouts,
    a.staged_rdma_share,
    a.rdma_staged_ms, a.rdma_landed_ms, a.window_rdma_staged_ms, a.window_rdma_landed_ms, a.staged_cost_share,
    a.landing, a.gc_ms,
    a.gc_process, a.gc_gen, a.gc_proc_share, a.kfd_evicted_s, a.mem_stall_per_s, a.store_evicted_gib_s,
    a.window_store_evicted_gib_s
  FROM ev JOIN workers wk USING (event) LEFT JOIN top t ON t.event = ev.event AND t.rn = 1
  LEFT JOIN q USING (event) LEFT JOIN nic_ev ne USING (event) LEFT JOIN idle USING (event)
  LEFT JOIN _atom_pd_stall_attr a USING (event), atom_window w
),
r1 AS (  -- thresholds: GC >= 100 ms holding half the stuck sends; big = half the stuck sends >= 2 slots
  SELECT r0.*,
    CASE
      WHEN gc_ms >= 100 AND gc_proc_share >= 0.5 THEN 'gc'
      WHEN kfd_evicted_s > 0.05 THEN 'kfd'
      WHEN idle_before_s >= 5 THEN 'cold'
      WHEN big_share >= 0.5 AND landing AND staged_share >= 0.3
        AND staged_share >= 2 * coalesce(window_staged_share, 0) THEN 'landing'
      WHEN big_share >= 0.5 AND NOT landing THEN 'staged'
      WHEN big_share >= 0.5 THEN 'big'
      WHEN nic_tx_gb_per_s < 0.5 * nic_tx_window_gb_per_s THEN 'nic'
      WHEN mem_stall_per_s >= 1 THEN 'memory'
      ELSE 'unexplained'
    END AS cause_key
  FROM r0
)
SELECT r1.*,
  CASE cause_key
    WHEN 'gc' THEN printf('GC pause: %s %s %.0f ms stops every thread of its process', gc_process, gc_gen, gc_ms)
    WHEN 'kfd' THEN printf('GPU queues evicted by KFD on the pd-send or decode nodes (%.1f s)', kfd_evicted_s)
    WHEN 'cold' THEN printf('cold path: the first sends after %.0f s idle', idle_before_s)
    WHEN 'landing' THEN printf('a burst of big transfers ran out of landing credits: %.1f slots a send (window %.1f, '
      || 'its big sends %.1f), %.0f%% of their slots staged (window %.0f%%) at %.1f ms a slot vs %.1f landed; '
      || 'the staged slots cost %.0f%% of the stuck wall', slots_per_send, window_slots_per_send,
      coalesce(window_big_slots_per_send, 0), 100 * staged_share, 100 * coalesce(window_staged_share, 0),
      coalesce(rdma_staged_ms, window_rdma_staged_ms), coalesce(rdma_landed_ms, window_rdma_landed_ms),
      100 * coalesce(staged_cost_share, 0))
    WHEN 'staged' THEN printf('big transfers on the staged path (no landing): %.1f slots a send (window %.1f, '
      || 'its big sends %.1f)', slots_per_send, window_slots_per_send, coalesce(window_big_slots_per_send, 0))
    WHEN 'big' THEN printf('a burst of big transfers: %.1f slots a send (window %.1f, its big sends %.1f)',
      slots_per_send, window_slots_per_send, coalesce(window_big_slots_per_send, 0))
    WHEN 'nic' THEN printf('node NIC tx fell to %.1f GB/s (window %.1f): link or remote side', nic_tx_gb_per_s,
      nic_tx_window_gb_per_s)
    WHEN 'memory' THEN printf('memory stalls on the pd-send and decode nodes: %.1f compaction / reclaim stalls a second',
      mem_stall_per_s)
    ELSE 'unexplained: no size, landing, GC, KFD, memory or NIC signal'
  END AS cause,
  nullif(rtrim(
    coalesce(iif(cause_key != 'gc' AND gc_ms >= 100, printf('GC %s %s %.0f ms (%.0f%% of the stuck sends); ', gc_process,
      gc_gen, gc_ms, 100 * gc_proc_share), NULL), '')
    || coalesce(iif(cause_key != 'kfd' AND kfd_evicted_s > 0.05, printf('KFD evicted %.1f s; ', kfd_evicted_s), NULL), '')
    || coalesce(iif(store_evicted_gib_s >= 0.5 AND store_evicted_gib_s >= 2 * coalesce(window_store_evicted_gib_s, 0),
      printf('Store evicting %.1f GiB/s (window %.1f); ', store_evicted_gib_s, window_store_evicted_gib_s), NULL), '')
    || coalesce(iif(cause_key != 'nic' AND nic_tx_gb_per_s < 0.5 * nic_tx_window_gb_per_s,
      printf('NIC tx %.1f GB/s (window %.1f); ', nic_tx_gb_per_s, nic_tx_window_gb_per_s), NULL), '')
    || coalesce(iif(cause_key != 'memory' AND mem_stall_per_s >= 1,
      printf('memory stalls %.1f/s; ', mem_stall_per_s), NULL), ''), '; '), '') AS also
FROM r1
ORDER BY event;

-- (b) Per sending thread (a thread that ran pd.xfer), and per process for all its
-- senders (thread '(all senders)'): the share of the send wall (pd.xfer, clipped
-- to the window) spent
--   on CPU      cpu_src 'span': the pd.xfer spans' thread CPU clock (cpu_ms; a clipped
--               span's scaled by its kept part); 'thread counter': the thread's
--               'cpu cores' counter over the seconds its sends cover, assuming a
--               sender runs only inside its sends (a pool worker blocks in its
--               queue between sends), capped by the send wall over those seconds
--               (not per second: tick counters carry a tick across seconds);
--   in the run queue  runq_src 'thread counter': the thread's 'run-queue wait ms/s'
--               counter (schedstat), same assumption and cap: an upper bound, since
--               the wait to run after a wake-up falls before the send span (in the
--               paired queue wait); 'process counter (upper bound)': the process's
--               run-queue counter (every thread) over the seconds sends cover, only
--               on the '(all senders)' row;
--   other off-CPU   the rest: GIL wait or blocking (CUDA sync, RDMA engine, socket,
--               locks); sync_share of it is cuda.stream_sync's wall (blocking).
-- other_offcpu_kind says what the rest holds: with no run-queue input it includes the
-- run queue; with the process counter (an upper bound) it is a lower bound.
-- austin samples inside the sends cross-check the split: austin counts a
-- runnable thread as running, so sampled_running ~ cpu + runq and sampled_offcpu
-- ~ other off-CPU; runq_from_samples = max(0, sampled_running - cpu) is the run queue
-- measured from samples (runq_from_samples_se: one binomial standard error of the
-- sampled share; near 0 = the off-CPU time is GIL and blocking, not CPU contention);
-- offcpu_top_site is the frame the most off-CPU samples wait in
-- (and the span it is in). counter_cover: the share of the send wall the
-- counters cover (the collector ran). queue: the paired queue wait (listener
-- submit -> worker start, pd.xfer queue_ms) of the thread's sends wholly in the
-- window, beside their wall.
CREATE PERFETTO TABLE atom_pd_send_thread_split(
  grp LONG, process STRING, stage LONG, utid LONG, thread STRING, sends LONG, send_s DOUBLE, busy_share DOUBLE,
  cpu_share DOUBLE, runq_share DOUBLE, other_offcpu_share DOUBLE, other_offcpu_kind STRING, sync_share DOUBLE,
  cpu_src STRING, runq_src STRING,
  counter_cover DOUBLE, sampled_s DOUBLE, sampled_running_share DOUBLE, sampled_offcpu_share DOUBLE,
  sampled_gc_share DOUBLE, runq_from_samples DOUBLE, runq_from_samples_se DOUBLE,
  offcpu_top_site STRING, offcpu_top_share DOUBLE,
  queue_ms_mean DOUBLE, queue_p90_ms DOUBLE, queue_vs_send DOUBLE
) AS
WITH xs AS (
  SELECT s.id, s.upid, s.utid, s.ts, s.dur, sl.dur AS full_dur, s.cpu_ms
  FROM _atom_pd_span s JOIN slice sl USING (id)
  WHERE s.name = 'pd.xfer' AND s.dur > 0
),
sync AS (SELECT utid, sum(dur) AS d FROM _atom_pd_span WHERE name = 'cuda.stream_sync' GROUP BY utid),
-- thread counters of the senders, as intervals clipped to the window
tc0 AS (
  SELECT c.id, tr.utid, tr.name AS track, c.ts, c.value,
    LEAD(c.ts) OVER (PARTITION BY c.track_id ORDER BY c.ts) AS ts_next
  FROM counter c JOIN thread_counter_track tr ON c.track_id = tr.id
  WHERE c.track_id IN (SELECT id FROM thread_counter_track
                       WHERE name IN ('cpu cores', 'run-queue wait ms/s') AND utid IN (SELECT DISTINCT utid FROM xs))
),
tc AS (
  SELECT tc0.id, tc0.utid, tc0.track, max(tc0.ts, w.ts) AS ts,
    min(coalesce(tc0.ts_next, w.ts_end), w.ts_end) - max(tc0.ts, w.ts) AS dur, tc0.value
  FROM tc0, atom_window w
  WHERE tc0.ts < w.ts_end AND coalesce(tc0.ts_next, w.ts_end) > w.ts
),
cpu_iv AS (SELECT id, utid, ts, dur, value FROM tc WHERE track = 'cpu cores' AND dur > 0),
rq_iv AS (SELECT id, utid, ts, dur, value FROM tc WHERE track = 'run-queue wait ms/s' AND dur > 0),
xs_t AS (SELECT id, utid, ts, dur FROM xs),
cpu_hit AS (SELECT id_0 AS id, sum(dur) AS w FROM _interval_intersect!((cpu_iv, xs_t), (utid)) GROUP BY id_0),
cpu_c AS (
  SELECT c.utid, min(sum(c.value * c.dur), sum(h.w)) AS cpu_ns, sum(h.w) AS cover_ns
  FROM cpu_iv c JOIN cpu_hit h USING (id) GROUP BY c.utid
),
rq_hit AS (SELECT id_0 AS id, sum(dur) AS w FROM _interval_intersect!((rq_iv, xs_t), (utid)) GROUP BY id_0),
rq_c AS (
  SELECT r.utid, min(sum(r.value / 1e3 * r.dur), sum(h.w)) AS rq_ns, sum(h.w) AS cover_ns
  FROM rq_iv r JOIN rq_hit h USING (id) GROUP BY r.utid
),
th AS (
  SELECT x.upid, x.utid, count(*) AS spans, sum(x.dur) AS wall,
    sum(x.cpu_ms * 1e6 * x.dur / x.full_dur) AS span_cpu_ns,
    sum(iif(x.cpu_ms IS NOT NULL, x.dur, 0)) AS span_cpu_wall
  FROM xs x GROUP BY x.utid
),
smp_t AS (
  SELECT utid, sum(weight) AS w, count(*) AS n,
    sum(iif(leaf NOT IN ('<GC>', '<off-CPU>', '<stack not readable>'), weight, 0)) AS w_run,
    sum(iif(leaf = '<off-CPU>', weight, 0)) AS w_off, sum(iif(leaf = '<GC>', weight, 0)) AS w_gc
  FROM _atom_pd_sample GROUP BY utid
),
off AS (
  SELECT s.upid, s.utid, f.name || ' (in ' || coalesce(s.span, '?') || ')' AS site, s.weight
  FROM _atom_pd_sample s
  JOIN stack_profile_callsite c ON c.id = s.callsite_id
  JOIN stack_profile_callsite pc ON pc.id = c.parent_id
  JOIN stack_profile_frame f ON f.id = pc.frame_id
  WHERE s.leaf = '<off-CPU>'
),
site AS (
  SELECT utid, site, sum(weight) AS w, row_number() OVER (PARTITION BY utid ORDER BY sum(weight) DESC) AS rn
  FROM off GROUP BY utid, site
),
site_p AS (
  SELECT upid, site, sum(weight) AS w, row_number() OVER (PARTITION BY upid ORDER BY sum(weight) DESC) AS rn
  FROM off GROUP BY upid, site
),
q AS (
  SELECT utid, avg(queue_ms) AS qmean, sum(queue_ms) * 1e6 / sum(dur) AS q_vs, count(queue_ms) AS nq
  FROM atom_pd_xfer WHERE queue_ms IS NOT NULL GROUP BY utid
),
q90 AS (
  SELECT r.utid, max(iif(r.rn = max(1, CAST(ceil(0.9 * q.nq) AS INT)), r.queue_ms, NULL)) AS p90
  FROM (SELECT utid, queue_ms, row_number() OVER (PARTITION BY utid ORDER BY queue_ms) AS rn
        FROM atom_pd_xfer WHERE queue_ms IS NOT NULL) r
  JOIN q USING (utid) GROUP BY r.utid
),
-- the process run-queue counter (kit sched CSV, every thread) over the seconds sends cover
p_iv AS (
  SELECT row_number() OVER (ORDER BY i.track_id, i.ts) AS id, p.upid, i.ts, i.dur, i.value
  FROM atom_proc_counter_iv i JOIN atom_process p ON p.process = i.process
  WHERE i.track = 'run-queue wait ms/s' AND i.dur > 0 AND p.upid IN (SELECT DISTINCT upid FROM xs)
),
xs_p AS (SELECT id, upid, ts, dur FROM xs),
p_hit AS (SELECT id_0 AS id, sum(dur) AS w FROM _interval_intersect!((p_iv, xs_p), (upid)) GROUP BY id_0),
p_rq AS (
  SELECT v.upid, sum(min(v.value / 1e3 * v.dur, h.w)) AS rq_ns, sum(h.w) AS cover_ns
  FROM p_iv v JOIN p_hit h USING (id) GROUP BY v.upid
),
per_thread AS (
  SELECT th.upid AS grp, th.utid, th.spans, th.wall,
    -- CPU: the span clock when >= 90% of the wall has it, else the counter
    iif(th.span_cpu_wall >= 0.9 * th.wall, th.span_cpu_ns / th.span_cpu_wall,
        cc.cpu_ns * 1.0 / nullif(cc.cover_ns, 0)) AS cpu_share,
    iif(th.span_cpu_wall >= 0.9 * th.wall, 'span', iif(cc.cover_ns > 0, 'thread counter', NULL)) AS cpu_src,
    rc.rq_ns * 1.0 / nullif(rc.cover_ns, 0) AS rq_raw,
    iif(rc.cover_ns > 0, 'thread counter', NULL) AS runq_src,
    coalesce(cc.cover_ns, rc.cover_ns) * 1.0 / th.wall AS cover,
    coalesce(sy.d, 0) AS sync_ns,
    st.w AS sw, st.n AS sn, st.w_run, st.w_off, st.w_gc, si.site, si.w AS site_w, q.qmean, q90.p90, q.q_vs
  FROM th
  LEFT JOIN cpu_c cc USING (utid)
  LEFT JOIN rq_c rc USING (utid)
  LEFT JOIN sync sy USING (utid)
  LEFT JOIN smp_t st USING (utid)
  LEFT JOIN site si ON si.utid = th.utid AND si.rn = 1
  LEFT JOIN q USING (utid)
  LEFT JOIN q90 USING (utid)
),
rows_p AS (
  SELECT t.grp, sum(t.spans) AS spans, sum(t.wall) AS wall,
    sum(t.cpu_share * t.wall) / nullif(sum(iif(t.cpu_share IS NOT NULL, t.wall, 0)), 0) AS cpu_share,
    max(t.cpu_src) AS cpu_src,
    sum(t.rq_raw * t.wall) / nullif(sum(iif(t.rq_raw IS NOT NULL, t.wall, 0)), 0) AS rq_thread,
    max(t.runq_src) AS runq_src,
    sum(t.cover * t.wall) / sum(t.wall) AS cover, sum(t.sync_ns) AS sync_ns,
    sum(t.sw) AS sw, sum(t.sn) AS sn, sum(t.w_run) AS w_run, sum(t.w_off) AS w_off, sum(t.w_gc) AS w_gc
  FROM per_thread t GROUP BY t.grp
),
qp AS (
  SELECT upid AS grp, avg(queue_ms) AS qmean, sum(queue_ms) * 1e6 / sum(dur) AS q_vs
  FROM atom_pd_xfer WHERE queue_ms IS NOT NULL GROUP BY upid
),
allrows AS (
  SELECT t.grp, t.utid, th.name AS thread, t.spans, t.wall, t.cpu_share,
    min(t.rq_raw, 1 - coalesce(t.cpu_share, 0)) AS runq_share, t.cpu_src, t.runq_src, t.cover, t.sync_ns,
    t.sw, t.sn, t.w_run, t.w_off, t.w_gc, t.site, t.site_w, t.qmean, t.p90, t.q_vs
  FROM per_thread t JOIN thread th USING (utid)
  UNION ALL
  SELECT r.grp, NULL, '(all senders)', r.spans, r.wall, r.cpu_share,
    min(coalesce(r.rq_thread, pr.rq_ns * 1.0 / nullif(pr.cover_ns, 0)), 1 - coalesce(r.cpu_share, 0)),
    r.cpu_src, coalesce(r.runq_src, iif(pr.cover_ns > 0, 'process counter (upper bound)', NULL)), r.cover, r.sync_ns,
    r.sw, r.sn, r.w_run, r.w_off, r.w_gc, sp.site, sp.w, qp.qmean, ps.queue_p90_ms, qp.q_vs
  FROM rows_p r
  LEFT JOIN p_rq pr ON pr.upid = r.grp
  LEFT JOIN site_p sp ON sp.upid = r.grp AND sp.rn = 1
  LEFT JOIN qp USING (grp)
  LEFT JOIN atom_pd_send_summary ps ON ps.upid = r.grp
)
SELECT a.grp, p.process, p.stage, a.utid, a.thread, a.spans AS sends, a.wall / 1e9 AS send_s,
  a.wall * 1.0 / (SELECT dur FROM atom_window) AS busy_share,
  a.cpu_share, a.runq_share,
  iif(a.cpu_share IS NULL, NULL, 1 - a.cpu_share - coalesce(a.runq_share, 0)) AS other_offcpu_share,
  CASE WHEN a.cpu_share IS NULL THEN NULL
       WHEN a.runq_src IS NULL THEN 'GIL, blocking and run queue (run queue not recorded)'
       WHEN a.runq_src GLOB 'process*' THEN 'GIL and blocking, lower bound'
       ELSE 'GIL and blocking' END AS other_offcpu_kind,
  a.sync_ns * 1.0 / a.wall AS sync_share,
  a.cpu_src, a.runq_src, a.cover AS counter_cover,
  a.sw / 1e9 AS sampled_s, a.w_run * 1.0 / a.sw AS sampled_running_share, a.w_off * 1.0 / a.sw AS sampled_offcpu_share,
  a.w_gc * 1.0 / a.sw AS sampled_gc_share,
  iif(a.cpu_share IS NULL OR a.sw IS NULL, NULL, max(0.0, a.w_run * 1.0 / a.sw - a.cpu_share)) AS runq_from_samples,
  iif(a.sn > 0, sqrt((a.w_run * 1.0 / a.sw) * (1 - a.w_run * 1.0 / a.sw) / a.sn), NULL) AS runq_from_samples_se,
  a.site AS offcpu_top_site, a.site_w * 1.0 / a.sw AS offcpu_top_share,
  a.qmean AS queue_ms_mean, a.p90 AS queue_p90_ms, a.q_vs AS queue_vs_send
FROM allrows a JOIN atom_process p ON p.upid = a.grp
ORDER BY p.stage, a.grp, a.utid IS NOT NULL, a.wall DESC;

-- (b) austin samples inside pd.build (or a GC pass under it), per pd-send process
-- and for all (grp -1), by function: self / total seconds and shares of the
-- sampled pd.build time. Leaves '<off-CPU>' (GIL wait or blocking inside the
-- build), '<GC>', '<stack not readable>' appear as functions.
--   kind 'loop frame': a comprehension / generator / lambda frame (<genexpr>,
--     <listcomp>, <dictcomp>, <setcomp>, <lambda>): per-element Python by
--     construction (3.12 inlines list/dict/set comprehensions into their
--     function, so an explicit or inlined loop shows only as its function's self
--     time: read lines and the argument fit for those);
--   in_loop_share: the share of the function's samples under a loop frame;
--   loop_share_of_build: the share of all pd.build samples under a loop frame;
--   file: the frame's source (short); lines: the leaf lines with the most self
--     samples ("line share"), only when the exporter writes frame line numbers.
CREATE PERFETTO TABLE atom_pd_build_hot(
  grp LONG, process STRING, stage LONG, function STRING, file STRING, kind STRING,
  self_s DOUBLE, total_s DOUBLE, self_share DOUBLE, total_share DOUBLE, in_loop_share DOUBLE,
  build_sampled_s DOUBLE, build_samples LONG, loop_share_of_build DOUBLE, lines STRING, rn LONG
) AS
WITH bs AS (SELECT id, upid, weight, callsite_id FROM _atom_pd_sample WHERE in_build),
fn AS MATERIALIZED (
  SELECT b.id, b.upid, b.weight, f.function, f.is_self
  FROM bs b JOIN (SELECT * FROM atom_sample_fn WHERE sample_id IN (SELECT id FROM bs)) f ON f.sample_id = b.id
),
loop_s AS (
  SELECT DISTINCT id FROM fn WHERE function IN ('<genexpr>', '<listcomp>', '<dictcomp>', '<setcomp>', '<lambda>')
),
g1 AS (SELECT upid AS grp, id, weight, function, is_self, id IN (SELECT id FROM loop_s) AS in_loop FROM fn),
g AS (SELECT * FROM g1 UNION ALL SELECT -1, id, weight, function, is_self, in_loop FROM g1),
tot1 AS (
  SELECT upid AS grp, sum(weight) AS w, count(*) AS n, sum(iif(id IN (SELECT id FROM loop_s), weight, 0)) AS wl
  FROM bs GROUP BY upid
),
tot AS (SELECT * FROM tot1 UNION ALL SELECT -1, sum(w), sum(n), sum(wl) FROM tot1 HAVING count(*) > 0),
src AS (
  SELECT f.name AS function, max(sy.source_file) AS file
  FROM stack_profile_frame f JOIN stack_profile_symbol sy ON sy.symbol_set_id = f.symbol_set_id
  WHERE f.name IN (SELECT DISTINCT function FROM fn)
  GROUP BY f.name
),
-- leaf lines (stack_profile_symbol.line_number of the leaf frame), when written
ln1 AS (
  SELECT b.upid AS grp, f.name AS function, sy.line_number AS line, sum(b.weight) AS w
  FROM bs b JOIN stack_profile_callsite c ON c.id = b.callsite_id
  JOIN stack_profile_frame f ON f.id = c.frame_id
  JOIN stack_profile_symbol sy ON sy.symbol_set_id = f.symbol_set_id
  WHERE sy.line_number IS NOT NULL GROUP BY 1, 2, 3
),
ln2 AS (SELECT * FROM ln1 UNION ALL SELECT -1, function, line, sum(w) FROM ln1 GROUP BY function, line),
ln AS (
  SELECT grp, function, group_concat(printf('%d %.0f%%', line, 100.0 * w / fw), ' · ') AS lines
  FROM (
    SELECT grp, function, line, w, sum(w) OVER (PARTITION BY grp, function) AS fw,
      row_number() OVER (PARTITION BY grp, function ORDER BY w DESC) AS rn
    FROM ln2
  ) WHERE rn <= 3 GROUP BY grp, function
),
agg AS (
  SELECT grp, function, sum(iif(is_self, weight, 0)) AS self_w, sum(weight) AS total_w,
    sum(iif(in_loop, weight, 0)) * 1.0 / sum(weight) AS in_loop
  FROM g GROUP BY grp, function
)
SELECT a.grp, iif(a.grp = -1, '(all pd-send)', p.process) AS process, p.stage, a.function,
  CASE
    WHEN s.file GLOB '*/site-packages/*' THEN substr(s.file, instr(s.file, '/site-packages/') + 15)
    WHEN s.file GLOB '*/dist-packages/*' THEN substr(s.file, instr(s.file, '/dist-packages/') + 15)
    WHEN s.file GLOB '*/atom/*' THEN substr(s.file, instr(s.file, '/atom/') + 1)
    ELSE s.file
  END AS file,
  CASE
    WHEN a.function IN ('<genexpr>', '<listcomp>', '<dictcomp>', '<setcomp>', '<lambda>') THEN 'loop frame'
    WHEN a.function = '<off-CPU>' THEN 'off-CPU'
    WHEN a.function = '<GC>' THEN 'GC'
    WHEN a.function = '<stack not readable>' THEN 'unreadable'
    WHEN a.function GLOB '_make_callbacks.<locals>.*' THEN 'sysprof hook'
    ELSE 'python'
  END AS kind,
  a.self_w / 1e9 AS self_s, a.total_w / 1e9 AS total_s,
  a.self_w * 1.0 / t.w AS self_share, a.total_w * 1.0 / t.w AS total_share, a.in_loop AS in_loop_share,
  t.w / 1e9 AS build_sampled_s, t.n AS build_samples, t.wl * 1.0 / t.w AS loop_share_of_build,
  ln.lines,
  row_number() OVER (PARTITION BY a.grp ORDER BY a.self_w DESC, a.total_w DESC) AS rn
FROM agg a JOIN tot t USING (grp)
LEFT JOIN atom_process p ON p.upid = a.grp
LEFT JOIN src s ON s.function = a.function
LEFT JOIN ln ON ln.grp = a.grp AND ln.function = a.function
ORDER BY a.grp = -1 DESC, p.stage, a.grp, rn;

-- (b) Who runs while pd.build waits. austin samples every thread of a process in
-- one pass (one timestamp), so for each off-CPU sample inside pd.build (a GIL
-- wait or a block) the same pass's other threads of that process say what ran
-- meanwhile: running_in = their deepest span (or '<thread> (no span)') and leaf
-- function; share = the waiting samples with at least one other thread running
-- there (rows can sum past 1: several run at once). '(no other thread of this process
-- seen running)': in that sweep, the GIL holder blocked with the GIL held (D state), a
-- holder that dropped it between austin's per-thread reads, or a non-GIL block. Not a
-- run-queue wait: austin counts a runnable thread as running, so run-queue time shows
-- as running samples (atom_pd_send_thread_split.runq_from_samples). A GIL holder runs
-- Python; a thread in C code that dropped the GIL (an RDMA post, a CUDA sync) shows
-- running too: read the leaf (atom_pd_build_wait_holders sums it up).
CREATE PERFETTO TABLE atom_pd_build_blockers(
  grp LONG, process STRING, stage LONG, running_in STRING, waits LONG, share DOUBLE, others_mean DOUBLE, rn LONG
) AS
WITH w0 AS (
  SELECT id, upid, utid, ts FROM _atom_pd_sample WHERE in_build AND leaf = '<off-CPU>'
),
oth AS (
  SELECT a.id, a.upid, a.utid, a.ts, a.leaf, a.thread FROM atom_sample a
  WHERE a.leaf != '<off-CPU>' AND a.upid IN (SELECT DISTINCT upid FROM w0)
),
sp AS MATERIALIZED (SELECT sample_id AS id, span FROM atom_sample_span WHERE sample_id IN (SELECT id FROM oth)),
co AS (
  SELECT w0.id AS wid, w0.upid, coalesce(sp.span, o.thread || ' (no span)') || ' · ' || o.leaf AS running_in
  FROM w0 JOIN oth o ON o.upid = w0.upid AND o.ts = w0.ts AND o.utid != w0.utid
  LEFT JOIN sp ON sp.id = o.id
),
c1 AS (
  SELECT upid AS grp, wid, running_in FROM co
  UNION ALL
  SELECT upid, id, '(no other thread of this process seen running)' FROM w0 WHERE id NOT IN (SELECT wid FROM co)
),
c AS (SELECT * FROM c1 UNION ALL SELECT -1, wid, running_in FROM c1),
n1 AS (SELECT upid AS grp, count(*) AS waits FROM w0 GROUP BY upid),
n AS (SELECT * FROM n1 UNION ALL SELECT -1, sum(waits) FROM n1 HAVING count(*) > 0),
k1 AS (SELECT upid AS grp, count(*) AS k FROM co GROUP BY upid),
k AS (SELECT * FROM k1 UNION ALL SELECT -1, sum(k) FROM k1 HAVING count(*) > 0),
g AS (SELECT grp, running_in, count(DISTINCT wid) AS hits FROM c GROUP BY grp, running_in)
SELECT g.grp, iif(g.grp = -1, '(all pd-send)', p.process) AS process, p.stage, g.running_in, n.waits,
  g.hits * 1.0 / n.waits AS share, coalesce(k.k, 0) * 1.0 / n.waits AS others_mean,
  row_number() OVER (PARTITION BY g.grp ORDER BY g.hits DESC) AS rn
FROM g JOIN n USING (grp) LEFT JOIN k USING (grp) LEFT JOIN atom_process p ON p.upid = g.grp
ORDER BY g.grp = -1 DESC, p.stage, g.grp, rn;

-- (b) Who holds the GIL while pd.build waits, one row per pd-send and for all (grp -1).
-- Per off-CPU sample inside pd.build (waits), the same-pass samples of the process's
-- other threads that run (not <off-CPU>, <GC> or unreadable): other_running = the
-- share of the waits with one at least; other_send_python = with one inside a send
-- (pd.xfer) outside pd.rdma* and cuda.* (Python of a send step: it holds the GIL);
-- other_build = with one inside another pd.build; only_rdma = with only threads in
-- pd.rdma* running (C code that may run without the GIL). A wait while another sender
-- runs Python is a GIL wait.
CREATE PERFETTO TABLE atom_pd_build_wait_holders(
  grp LONG, process STRING, stage LONG, waits LONG, other_running DOUBLE, other_send_python DOUBLE,
  other_build DOUBLE, only_rdma DOUBLE
) AS
WITH w0 AS (SELECT id, upid, utid, ts FROM _atom_pd_sample WHERE in_build AND leaf = '<off-CPU>'),
run AS MATERIALIZED (
  SELECT a.upid, a.utid, a.ts FROM atom_sample a
  WHERE a.leaf NOT IN ('<off-CPU>', '<GC>', '<stack not readable>')
    AND a.upid IN (SELECT DISTINCT upid FROM w0)
),
-- the running samples inside a send (their span; pd.rdma* / cuda.* may run without the GIL)
rps AS MATERIALIZED (
  SELECT upid, utid, ts, in_build, coalesce(span GLOB 'pd.rdma*', 0) AS rdma, coalesce(span GLOB 'cuda.*', 0) AS cuda
  FROM _atom_pd_sample
  WHERE leaf NOT IN ('<off-CPU>', '<GC>', '<stack not readable>') AND upid IN (SELECT DISTINCT upid FROM w0)
),
c_run AS (
  SELECT w0.id AS wid, w0.upid, count(*) AS n
  FROM w0 JOIN run o ON o.upid = w0.upid AND o.ts = w0.ts AND o.utid != w0.utid GROUP BY w0.id
),
c_ps AS (
  SELECT w0.id AS wid, max(NOT o.rdma AND NOT o.cuda) AS py, max(o.in_build) AS bld, sum(o.rdma) AS n_rdma
  FROM w0 JOIN rps o ON o.upid = w0.upid AND o.ts = w0.ts AND o.utid != w0.utid GROUP BY w0.id
),
per AS (
  SELECT r.wid, r.upid, coalesce(p.py, 0) AS py, coalesce(p.bld, 0) AS bld, coalesce(p.n_rdma, 0) = r.n AS only_rdma
  FROM c_run r LEFT JOIN c_ps p USING (wid)
),
n1 AS (SELECT upid AS grp, count(*) AS waits FROM w0 GROUP BY upid),
n AS (SELECT * FROM n1 UNION ALL SELECT -1, sum(waits) FROM n1 HAVING count(*) > 0),
p1 AS (SELECT upid AS grp, count(*) AS running, sum(py) AS py, sum(bld) AS bld, sum(only_rdma) AS rd FROM per GROUP BY upid),
p AS (SELECT * FROM p1 UNION ALL SELECT -1, sum(running), sum(py), sum(bld), sum(rd) FROM p1 HAVING count(*) > 0)
SELECT n.grp, iif(n.grp = -1, '(all pd-send)', ap.process) AS process, ap.stage, n.waits,
  coalesce(p.running, 0) * 1.0 / n.waits AS other_running, coalesce(p.py, 0) * 1.0 / n.waits AS other_send_python,
  coalesce(p.bld, 0) * 1.0 / n.waits AS other_build, coalesce(p.rd, 0) * 1.0 / n.waits AS only_rdma
FROM n LEFT JOIN p USING (grp) LEFT JOIN atom_process ap ON ap.upid = n.grp
ORDER BY n.grp = -1 DESC, ap.stage, n.grp;

-- Which inputs the deep dive has on this trace (one row): the card prints
-- "not recorded" for the parts whose input is missing.
CREATE PERFETTO TABLE atom_pd_detail_inputs(
  pd_send_processes LONG, sends LONG, build_sends LONG, sends_with_pages LONG, sends_with_items LONG,
  sends_with_dst_blocks LONG, sends_with_transfer LONG,
  sends_with_cpu LONG, sends_with_clocked_steps LONG, sends_with_queue LONG, sender_threads LONG,
  threads_with_cpu_counter LONG, threads_with_runq_counter LONG, processes_with_runq_counter LONG,
  build_samples LONG, send_samples LONG, client_lanes LONG, nic_tracks LONG
) AS
SELECT
  (SELECT count(DISTINCT upid) FROM atom_pd_send_one) AS pd_send_processes,
  (SELECT count(*) FROM atom_pd_send_one) AS sends,
  (SELECT count(build_ms) FROM atom_pd_send_one) AS build_sends,
  (SELECT count(pages) FROM atom_pd_send_one) AS sends_with_pages,
  (SELECT count(items) FROM atom_pd_send_one) AS sends_with_items,
  (SELECT count(dst_blocks) FROM atom_pd_send_one) AS sends_with_dst_blocks,
  (SELECT count(transfer) FROM atom_pd_send_one) AS sends_with_transfer,
  (SELECT count(cpu_ms) FROM atom_pd_send_one) AS sends_with_cpu,
  (SELECT count(clocked_cpu_ms) FROM atom_pd_send_one) AS sends_with_clocked_steps,
  (SELECT count(queue_ms) FROM atom_pd_send_one) AS sends_with_queue,
  (SELECT count(DISTINCT utid) FROM atom_pd_send_one) AS sender_threads,
  (SELECT count(DISTINCT tr.utid) FROM thread_counter_track tr
   WHERE tr.name = 'cpu cores' AND tr.utid IN (SELECT utid FROM atom_pd_send_one)) AS threads_with_cpu_counter,
  (SELECT count(DISTINCT tr.utid) FROM thread_counter_track tr
   WHERE tr.name = 'run-queue wait ms/s' AND tr.utid IN (SELECT utid FROM atom_pd_send_one)) AS threads_with_runq_counter,
  (SELECT count(DISTINCT i.process) FROM atom_proc_counter_iv i
   WHERE i.track = 'run-queue wait ms/s' AND i.process IN (SELECT process FROM atom_pd_send_one)) AS processes_with_runq_counter,
  (SELECT count(*) FROM _atom_pd_sample WHERE in_build) AS build_samples,
  (SELECT count(*) FROM _atom_pd_sample) AS send_samples,
  (SELECT count(*) FROM process WHERE name GLOB 'client · requests*') AS client_lanes,
  (SELECT count(DISTINCT track_id) FROM atom_proc_counter_iv WHERE role GLOB 'node (*' AND track GLOB '* tx GB/s') AS nic_tracks;

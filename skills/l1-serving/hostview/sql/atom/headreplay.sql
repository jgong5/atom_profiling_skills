-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.headreplay: what the PP head costs the pipeline, from the hook's spans.
--
-- (1) Head share (profiling window). The stage-0 GPU timeline is replayed per forward of
--   the stage-0 runner (lowest rank, its loop thread): forward i launches at L (its
--   runner.run_model start) and ends on the GPU at E = max(L + 1 ms, E of i-1) + G, not
--   before its last launch (runner.send start). G = the engine's stage-0 GPU ms per step
--   of the interval holding L ('gpu forward ms/step'), else the median of consecutive
--   exact anchors with the GPU busy between them (>= 10 pairs). Anchors pin E: on the
--   fence thread (atom_hr_fence_thread), a cuda.event_sync that starts inside a
--   kv.start_load (or <= 3 ms after it) waits on a fence behind every forward that
--   returned before that call: a wait > 1 ms ends at the GPU end of the last such
--   forward (exact), a shorter one starts after it (upper bound). A gap is [E of i-1,
--   L of i + 1 ms]. Gaps > 5 ms are split by who held the next launch: downstream (the
--   runner still inside forward i-1, its send waiting on the next stage), runner host
--   (not waiting for an RPC), or the runner waiting for the head's next RPC
--   (rpc.dequeue.wait), that time by the head main thread's state: idle
--   (loop.idle_wait), reply (dispatch.reply_wait; on ATOM main, which waits inside call_func, the
--   tail of each dispatch.rpc after its last child, at most its off-CPU time), GC, busy. Head share = the busy
--   time, GC included, after the head's last idle / reply span that ended before the
--   runner's wait did (the head had work to dispatch and was busy with it while the
--   stage-0 GPU idled), in points (x 100) of the window's wall; the replay finds less idle
--   than the engine's 1 - F0, and head_share_scaled_pts assumes the missed idle is held like
--   the found one (an upper estimate). A gap whose start (the previous forward's GPU end) an
--   exact anchor pinned is measured (head_share_anchored_pts, M); one that starts at a modelled
--   end or at an upper-bound anchor (capped_gaps5) only bounds it (head_share_pts, all gaps: an
--   upper bound, E). Quality: the replay is judged only with >= 10 gaps at an exact anchor, its
--   median miss at the exact anchors <= 5 ms (the gap threshold) and replayed idle
--   correlating > 0 with the engine's per interval; else
--   quality 'not judged' and quality_why says which failed. Carried to a stage per engine
--   interval as min(c x H, max(0, R - floor)), c = 0.5 and 0.7 (the transfer is not
--   identified: an estimate), R = its upstream wait share, floor = the mean R of steady
--   intervals (>= 300 s into the point) with H < 0.5% (>= 5 of them; else the window's lowest
--   R): atom_head_carry for every stage (a caller reads its own binding stage's row);
--   atom_head_share's bind_* for the highest mean device compute share over this trace's window.
-- (2) GIL overlap (profiling window, stack samples): the head main thread's samples in a
--   busy span (not idle / reply wait) taken off CPU, and the share of them with another
--   thread of the SAME process on CPU within +-5 ms; the same share on its on-CPU busy
--   samples is the base rate. Threads of other processes (a helper process) share no GIL
--   and never count.
-- (3) Block accounting per pass by caller: the head main thread's self time (GC
--   excluded) in admit.allocate (blocks for an admitted prefill), schedule.publish_store_hit
--   (a Store-loaded prefix made reusable) and poll.free (a finished request's blocks
--   released), by caller (the parent span), per pass (batch.build calls): over the full
--   window from export-run's aggregates (the head main thread's tracks only, as atom.ledger
--   sums them), and over the profiling window.
-- atom_head_replay_status: per item, measured or not, and why.

INCLUDE PERFETTO MODULE atom.procs;
INCLUDE PERFETTO MODULE atom.verdict;
INCLUDE PERFETTO MODULE atom.ledger_base;
INCLUDE PERFETTO MODULE intervals.intersect;

-- -- who and when -----------------------------------------------------------------------

-- The head: the pp_head_engine process whose MainThread ran the most head.step in the window.
CREATE PERFETTO TABLE atom_hr_head(upid LONG, utid LONG, process STRING, node STRING, steps LONG) AS
SELECT t.upid, t.utid, p.process, p.node, count(*) AS steps
FROM slice s
JOIN thread_track tt ON s.track_id = tt.id
JOIN thread t USING (utid)
JOIN atom_process p USING (upid), atom_window w
WHERE p.role = 'pp_head_engine' AND t.name = 'MainThread' AND s.name = 'head.step'
  AND s.ts < w.ts_end AND s.ts + s.dur > w.ts
GROUP BY t.utid
ORDER BY steps DESC
LIMIT 1;

-- The stage-0 runner on the head's node: the lowest rank with runner.forward spans.
CREATE PERFETTO TABLE atom_hr_runner(upid LONG, utid LONG, process STRING, rank LONG, forwards LONG) AS
SELECT t.upid, t.utid, p.process, p.rank, count(*) AS forwards
FROM slice s
JOIN thread_track tt ON s.track_id = tt.id
JOIN thread t USING (utid)
JOIN atom_process p USING (upid), atom_window w
WHERE p.role = 'model_worker' AND p.stage = 0 AND p.node = (SELECT node FROM atom_hr_head)
  AND s.name = 'runner.forward' AND s.depth = 0 AND s.ts < w.ts_end AND s.ts + s.dur > w.ts
GROUP BY t.utid
ORDER BY p.rank, forwards DESC
LIMIT 1;

-- The point's start: the full window's when there is one (steady = 300 s after it).
CREATE PERFETTO TABLE _atom_hr_t0(ts LONG) AS
SELECT min(coalesce((SELECT ts FROM atom_full_window), w.ts), w.ts) AS ts FROM atom_window w;

-- -- stage-0 forwards, anchors, G ---------------------------------------------------------

-- The runner process's slices the replay reads, from 10 s before the window (warm-up).
CREATE PERFETTO TABLE _atom_hr_rs(id LONG, ts LONG, dur LONG, te LONG, name STRING, depth LONG, parent_id LONG,
  utid LONG, loop LONG) AS
SELECT s.id, s.ts, s.dur, s.ts + s.dur AS te, s.name, s.depth, s.parent_id, tt.utid,
  tt.utid = (SELECT utid FROM atom_hr_runner) AS loop
FROM slice s
JOIN thread_track tt ON s.track_id = tt.id
JOIN thread t USING (utid), atom_window w
WHERE t.upid = (SELECT upid FROM atom_hr_runner) AND s.dur >= 0
  AND s.ts < w.ts_end AND s.ts + s.dur > w.ts - 10000000000
  AND s.name IN ('runner.forward', 'runner.run_model', 'runner.send', 'kv.start_load', 'cuda.event_sync',
                 'rpc.dequeue.wait')
  AND coalesce(EXTRACT_ARG(s.arg_set_id, 'debug.flags'), '') NOT GLOB '*resumed*';

-- Per forward (k in start order): start / end, launch L, last launch (send start).
CREATE PERFETTO TABLE _atom_hr_fwd0(k LONG, f0 LONG, f1 LONG, l LONG, s0 LONG) AS
WITH f AS (SELECT id, ts, te FROM _atom_hr_rs WHERE loop AND name = 'runner.forward' AND depth = 0),
rm AS (SELECT parent_id, min(ts) AS l FROM _atom_hr_rs WHERE loop AND name = 'runner.run_model' GROUP BY parent_id),
sd AS (SELECT r.parent_id AS fid, max(s.ts) AS s0 FROM _atom_hr_rs s JOIN _atom_hr_rs r ON s.parent_id = r.id
       WHERE s.loop AND s.name = 'runner.send' AND r.name = 'runner.run_model' GROUP BY r.parent_id)
SELECT row_number() OVER (ORDER BY f.ts) AS k, f.ts AS f0, f.te AS f1, coalesce(rm.l, f.ts) AS l, sd.s0
FROM f LEFT JOIN rm ON rm.parent_id = f.id LEFT JOIN sd ON sd.fid = f.id;

CREATE PERFETTO INDEX _atom_hr_fwd0_k ON _atom_hr_fwd0(k);

-- Waits on a CUDA event on the runner's other threads.
CREATE PERFETTO TABLE _atom_hr_sync(utid LONG, ts LONG, te LONG, dur LONG) AS
SELECT utid, ts, te, dur FROM _atom_hr_rs WHERE NOT loop AND name = 'cuda.event_sync';

-- Per thread and kv.start_load: the first wait at or after the call (<= 3 ms past its end), the last
-- forward ended by then; one ordered pass, g = waits before a row (a call shares g with its next wait).
CREATE PERFETTO TABLE _atom_hr_cand(utid LONG, k LONG, ts LONG, te LONG, dur LONG) AS
WITH th AS (SELECT DISTINCT utid FROM _atom_hr_sync),
ev AS (
  SELECT th.utid, f.f1 AS t, 0 AS o, f.k, NULL AS k1, NULL AS ste, NULL AS sdur FROM _atom_hr_fwd0 f, th
  UNION ALL
  SELECT th.utid, c.ts, 1, NULL, c.te, NULL, NULL FROM _atom_hr_rs c, th WHERE c.loop AND c.name = 'kv.start_load'
  UNION ALL
  SELECT utid, ts, 2, NULL, NULL, te, dur FROM _atom_hr_sync
),
r AS (
  SELECT utid, t, o, k1, ste, sdur,
    max(k) OVER (PARTITION BY utid ORDER BY t, o ROWS UNBOUNDED PRECEDING) AS fk,
    coalesce(sum(o = 2) OVER (PARTITION BY utid ORDER BY t, o ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0) AS g
  FROM ev
),
q AS (
  SELECT utid, o, k1, fk,
    max(iif(o = 2, t, NULL)) OVER (PARTITION BY utid, g) AS s_ts,
    max(iif(o = 2, ste, NULL)) OVER (PARTITION BY utid, g) AS s_te,
    max(iif(o = 2, sdur, NULL)) OVER (PARTITION BY utid, g) AS s_dur
  FROM r
)
SELECT utid, fk AS k, s_ts AS ts, s_te AS te, s_dur AS dur FROM q
WHERE o = 1 AND fk IS NOT NULL AND s_ts IS NOT NULL AND s_ts <= k1 + 3000000;

-- The fence thread: most of its waits after a call are long (the fence trails a busy GPU); the one
-- with the most long waits, >= 10 and >= half of them (short ones wait on older events: not fences).
CREATE PERFETTO TABLE atom_hr_fence_thread(utid LONG, thread STRING, after_call LONG, long_waits LONG) AS
SELECT c.utid, t.name AS thread, count(*) AS after_call, sum(c.dur > 1000000) AS long_waits
FROM _atom_hr_cand c JOIN thread t USING (utid)
GROUP BY c.utid
HAVING sum(c.dur > 1000000) >= 10 AND 2 * sum(c.dur > 1000000) >= count(*)
ORDER BY long_waits DESC
LIMIT 1;

-- Anchors (the fence thread's): exact = a long wait's end, else the short wait's start (upper bound).
CREATE PERFETTO TABLE _atom_hr_anchor(k LONG, exact LONG, x LONG, u LONG) AS
SELECT k, max(dur > 1000000) AS exact, max(iif(dur > 1000000, te, NULL)) AS x,
  min(iif(dur > 1000000, NULL, ts)) AS u
FROM _atom_hr_cand WHERE utid = (SELECT utid FROM atom_hr_fence_thread) GROUP BY k;

CREATE PERFETTO INDEX _atom_hr_anchor_k ON _atom_hr_anchor(k);

-- The engine's stage-0 GPU ms per step per interval (start-stamped: [ts, ts_next)).
CREATE PERFETTO TABLE _atom_hr_eng_g(ts LONG, ts_next LONG, g_ms DOUBLE) AS
WITH c AS (
  SELECT c.ts, LEAD(c.ts) OVER (ORDER BY c.ts) AS ts_next, c.value
  FROM counter c
  JOIN process_counter_track t ON c.track_id = t.id
  JOIN process p USING (upid)
  WHERE p.name = (SELECT node FROM atom_hr_head) || ' · PP stage 0 (engine metrics)'
    AND t.name = 'gpu forward ms/step'
)
SELECT ts, ts_next, value AS g_ms FROM c WHERE ts_next IS NOT NULL AND value > 0;

-- G from the anchors alone: consecutive exact anchors with the GPU busy between them.
CREATE PERFETTO TABLE _atom_hr_pair_g(pairs LONG, g_ms DOUBLE) AS
WITH p AS (
  SELECT (a.x - b.x) / 1e6 AS g
  FROM _atom_hr_anchor a JOIN _atom_hr_anchor b ON b.k = a.k - 1
  JOIN _atom_hr_fwd0 f ON f.k = a.k
  WHERE a.exact AND b.exact AND f.l + 1000000 < b.x
),
o AS (SELECT g, row_number() OVER (ORDER BY g) AS rn, count(*) OVER () AS n FROM p)
SELECT (SELECT count(*) FROM p) AS pairs, (SELECT g FROM o WHERE rn = (n + 1) / 2) AS g_ms;

-- Which G the replay uses: 'engine' (per interval), 'anchor pairs' or 'none' (no replay).
CREATE PERFETTO TABLE atom_hr_g_source(source STRING, g_ms_mean DOUBLE, pairs LONG, pair_g_ms DOUBLE) AS
SELECT CASE WHEN (SELECT count(*) FROM _atom_hr_eng_g) > 0 THEN 'engine'
            WHEN (SELECT pairs FROM _atom_hr_pair_g) >= 10 THEN 'anchor pairs' ELSE 'none' END AS source,
  iif((SELECT count(*) FROM _atom_hr_eng_g) > 0, (SELECT avg(g_ms) FROM _atom_hr_eng_g),
      (SELECT g_ms FROM _atom_hr_pair_g)) AS g_ms_mean,
  (SELECT pairs FROM _atom_hr_pair_g) AS pairs, (SELECT g_ms FROM _atom_hr_pair_g) AS pair_g_ms;

-- Per forward: G (ns) and its anchors.
CREATE PERFETTO TABLE _atom_hr_fwd(k LONG, f0 LONG, f1 LONG, l LONG, s0 LONG, g LONG, x LONG, u LONG) AS
WITH eg AS (
  SELECT f.k,
    coalesce((SELECT e.g_ms FROM _atom_hr_eng_g e WHERE f.l >= e.ts AND f.l < e.ts_next),
             (SELECT e.g_ms FROM _atom_hr_eng_g e ORDER BY abs(e.ts - f.l) LIMIT 1)) AS g_ms
  FROM _atom_hr_fwd0 f
)
SELECT f.k, f.f0, f.f1, f.l, f.s0,
  CAST(1e6 * iif((SELECT source FROM atom_hr_g_source) = 'engine', eg.g_ms, (SELECT g_ms FROM _atom_hr_pair_g))
       AS INT) AS g,
  iif(a.exact, a.x, NULL) AS x, iif(a.exact, NULL, a.u) AS u
FROM _atom_hr_fwd0 f JOIN eg USING (k) LEFT JOIN _atom_hr_anchor a USING (k)
WHERE (SELECT source FROM atom_hr_g_source) != 'none'
ORDER BY f.k;

CREATE PERFETTO INDEX _atom_hr_fwd_k ON _atom_hr_fwd(k);

-- The replay: E per forward; src 2 = an exact anchor, 1 = capped by an upper bound, 0 = the
-- model; e_model = E before pinning (at an exact anchor: e_model - e = the replay's error).
CREATE PERFETTO TABLE atom_hr_replay(k LONG, l LONG, f0 LONG, f1 LONG, e LONG, e_model LONG, src LONG) AS
WITH RECURSIVE r(k, e, e_model, src) AS (
  SELECT k, coalesce(x, max(l + 1000000 + g, coalesce(s0, 0))), max(l + 1000000 + g, coalesce(s0, 0)),
    iif(x IS NULL, 0, 2)
  FROM _atom_hr_fwd WHERE k = 1
  UNION ALL
  SELECT f.k,
    CASE WHEN f.x IS NOT NULL THEN f.x
         WHEN f.u IS NOT NULL AND max(max(f.l + 1000000, r.e) + f.g, coalesce(f.s0, 0)) > f.u THEN f.u
         ELSE max(max(f.l + 1000000, r.e) + f.g, coalesce(f.s0, 0)) END,
    max(max(f.l + 1000000, r.e) + f.g, coalesce(f.s0, 0)),
    CASE WHEN f.x IS NOT NULL THEN 2
         WHEN f.u IS NOT NULL AND max(max(f.l + 1000000, r.e) + f.g, coalesce(f.s0, 0)) > f.u THEN 1
         ELSE 0 END
  FROM r JOIN _atom_hr_fwd f ON f.k = r.k + 1
)
SELECT r.k, f.l, f.f0, f.f1, r.e, r.e_model, r.src FROM r JOIN _atom_hr_fwd f USING (k) ORDER BY r.k;

-- Stage-0 GPU gaps before the forwards launched in the window: [E of i-1, L of i + 1 ms].
CREATE PERFETTO TABLE atom_hr_gap(id LONG, ts LONG, dur LONG, ts_end LONG, src_prev LONG, f1_prev LONG) AS
WITH x AS (
  SELECT k, l, LAG(e) OVER (ORDER BY k) AS e_prev, LAG(src) OVER (ORDER BY k) AS src_prev,
    LAG(f1) OVER (ORDER BY k) AS f1_prev
  FROM atom_hr_replay
)
SELECT x.k AS id, x.e_prev AS ts, x.l + 1000000 - x.e_prev AS dur, x.l + 1000000 AS ts_end, x.src_prev, x.f1_prev
FROM x, atom_window w
WHERE x.e_prev IS NOT NULL AND x.l + 1000000 > x.e_prev AND x.l >= w.ts AND x.l < w.ts_end;

-- -- who held each gap ------------------------------------------------------------------------

CREATE PERFETTO TABLE _atom_hr_gap5(id LONG, ts LONG, dur LONG, f1_prev LONG, src_prev LONG) AS
SELECT id, ts, dur, f1_prev, src_prev FROM atom_hr_gap WHERE dur > 5000000;

CREATE PERFETTO INDEX _atom_hr_gap5_id ON _atom_hr_gap5(id);

-- The head main thread's slices from 10 s before the window, each with its loop phase (the
-- depth-1 span over it, or the top-level span itself). Without dispatch.reply_wait spans (ATOM main
-- waits for the reply inside call_func) each dispatch.rpc's tail after its last child, capped at its
-- off-CPU time (offcpu_ms, what class rule 22 reads as the reply) and placed at its end, is a child row
-- 'dispatch.rpc (reply wait)' (id + 2^40): the reply. Without offcpu_ms the whole tail; a call that does
-- not wait reads its off-CPU time (preempted, the GIL) as reply too.
CREATE PERFETTO TABLE _atom_hr_hs(id LONG, ts LONG, dur LONG, name STRING, depth LONG, parent_id LONG, phase STRING) AS
WITH s AS (
  SELECT s.id, s.ts, s.dur, s.name, s.depth, s.parent_id,
    max(iif(s.depth = 1, s.id, NULL)) OVER (PARTITION BY s.track_id ORDER BY s.id ROWS UNBOUNDED PRECEDING) AS d1
  FROM slice s, atom_window w
  WHERE s.track_id IN (SELECT id FROM thread_track WHERE utid = (SELECT utid FROM atom_hr_head))
    AND s.dur >= 0 AND s.ts < w.ts_end AND s.ts + s.dur > w.ts - 10000000000
),
hs AS MATERIALIZED (
  SELECT s.id, s.ts, s.dur, s.name, s.depth, s.parent_id, iif(s.depth = 0, s.name, p.name) AS phase
  FROM s LEFT JOIN slice p ON p.id = s.d1
),
kid_end AS MATERIALIZED (SELECT parent_id AS id, max(ts + dur) AS te FROM hs WHERE parent_id IS NOT NULL GROUP BY parent_id),
tail AS (
  SELECT r.id + 1099511627776 AS id,
    max(coalesce(k.te, r.ts), r.ts + r.dur - coalesce(CAST(EXTRACT_ARG(sl.arg_set_id, 'debug.offcpu_ms') * 1e6 AS INT),
      r.dur)) AS ts,
    r.ts + r.dur AS te, r.depth + 1 AS depth, r.id AS parent_id, r.phase
  FROM hs r JOIN slice sl USING (id) LEFT JOIN kid_end k USING (id)
  WHERE r.name = 'dispatch.rpc' AND NOT EXISTS (SELECT 1 FROM slice WHERE name = 'dispatch.reply_wait')
)
SELECT id, ts, dur, name, depth, parent_id, phase FROM hs
UNION ALL
SELECT id, ts, te - ts, 'dispatch.rpc (reply wait)', depth, parent_id, phase FROM tail WHERE te > ts
ORDER BY id;

CREATE PERFETTO INDEX _atom_hr_hs_id ON _atom_hr_hs(id);

-- Head states: idle (outermost loop.idle_wait), reply (dispatch.reply_wait or its stand-in), GC.
CREATE PERFETTO TABLE _atom_hr_hidle(id LONG, ts LONG, dur LONG) AS
SELECT s.id, s.ts, s.dur FROM _atom_hr_hs s LEFT JOIN _atom_hr_hs p ON p.id = s.parent_id
WHERE s.name = 'loop.idle_wait' AND s.dur > 0 AND coalesce(p.name, '') != 'loop.idle_wait';
CREATE PERFETTO TABLE _atom_hr_hreply(id LONG, ts LONG, dur LONG) AS
SELECT id, ts, dur FROM _atom_hr_hs WHERE name IN ('dispatch.reply_wait', 'dispatch.rpc (reply wait)') AND dur > 0;
CREATE PERFETTO TABLE _atom_hr_hgc(id LONG, ts LONG, dur LONG) AS
SELECT id, ts, dur FROM _atom_hr_hs WHERE name GLOB 'gc.gen*' AND dur > 0;

-- The runner's waits for an RPC, and those that overlap a gap > 5 ms.
CREATE PERFETTO TABLE _atom_hr_rw_all(id LONG, ts LONG, dur LONG) AS
SELECT id, ts, dur FROM _atom_hr_rs WHERE loop AND name = 'rpc.dequeue.wait' AND dur > 0 ORDER BY id;

CREATE PERFETTO INDEX _atom_hr_rw_all_id ON _atom_hr_rw_all(id);

CREATE PERFETTO TABLE _atom_hr_rwait(id LONG, ts LONG, dur LONG) AS
WITH hit AS MATERIALIZED (SELECT DISTINCT id_0 AS id FROM _interval_intersect!((_atom_hr_rw_all, _atom_hr_gap5), ()))
SELECT w.id, w.ts, w.dur FROM hit JOIN _atom_hr_rw_all w ON w.id = hit.id ORDER BY w.id;

-- Each such wait's 'after' part: from the end of the head's last idle / reply span that
-- ended at or before the wait's end (one time-ordered pass).
CREATE PERFETTO TABLE _atom_hr_after(id LONG, ts LONG, dur LONG) AS
WITH ev AS (
  SELECT ts + dur AS t, 0 AS o, NULL AS id, NULL AS ts0 FROM _atom_hr_hidle
  UNION ALL SELECT ts + dur, 0, NULL, NULL FROM _atom_hr_hreply
  UNION ALL SELECT ts + dur, 1, id, ts FROM _atom_hr_rwait
),
m AS (SELECT o, id, ts0, t, max(iif(o = 0, t, NULL)) OVER (ORDER BY t, o ROWS UNBOUNDED PRECEDING) AS tstar FROM ev)
SELECT id, max(ts0, coalesce(tstar, ts0)) AS ts, t - max(ts0, coalesce(tstar, ts0)) AS dur
FROM m WHERE o = 1 AND t > max(ts0, coalesce(tstar, ts0));

-- Gap pieces where the runner waits (P), and where it waits after the head's last idle (A).
CREATE PERFETTO TABLE _atom_hr_p(id LONG, gap LONG, ts LONG, dur LONG) AS
SELECT row_number() OVER (ORDER BY ts) AS id, id_1 AS gap, ts, dur
FROM _interval_intersect!((_atom_hr_rwait, _atom_hr_gap5), ()) WHERE dur > 0;

CREATE PERFETTO INDEX _atom_hr_p_id ON _atom_hr_p(id);

CREATE PERFETTO TABLE _atom_hr_a(id LONG, gap LONG, ts LONG, dur LONG) AS
WITH ii AS (SELECT id_1 AS pid, ts, dur FROM _interval_intersect!((_atom_hr_after, _atom_hr_p), ()) WHERE dur > 0)
SELECT row_number() OVER (ORDER BY ii.ts) AS id, p.gap, ii.ts, ii.dur FROM ii JOIN _atom_hr_p p ON p.id = ii.pid;

CREATE PERFETTO INDEX _atom_hr_a_id ON _atom_hr_a(id);

-- Per gap > 5 ms: the split (ns). head_share includes its GC part head_share_gc.
CREATE PERFETTO TABLE atom_hr_gap_split(id LONG, ts LONG, dur LONG, src_prev LONG, downstream LONG, runner_host LONG,
  waits_head LONG, head_idle LONG, head_reply LONG, head_gc LONG, head_busy LONG, head_share LONG, head_share_gc LONG,
  minute LONG) AS
WITH pw AS (SELECT gap, sum(dur) AS d FROM _atom_hr_p GROUP BY gap),
pi AS (SELECT p.gap, sum(ii.dur) AS d FROM _interval_intersect!((_atom_hr_p, _atom_hr_hidle), ()) ii
       JOIN _atom_hr_p p ON p.id = ii.id_0 GROUP BY p.gap),
pr AS (SELECT p.gap, sum(ii.dur) AS d FROM _interval_intersect!((_atom_hr_p, _atom_hr_hreply), ()) ii
       JOIN _atom_hr_p p ON p.id = ii.id_0 GROUP BY p.gap),
pg AS (SELECT p.gap, sum(ii.dur) AS d FROM _interval_intersect!((_atom_hr_p, _atom_hr_hgc), ()) ii
       JOIN _atom_hr_p p ON p.id = ii.id_0 GROUP BY p.gap),
aw AS (SELECT gap, sum(dur) AS d FROM _atom_hr_a GROUP BY gap),
ai AS (SELECT a.gap, sum(ii.dur) AS d FROM _interval_intersect!((_atom_hr_a, _atom_hr_hidle), ()) ii
       JOIN _atom_hr_a a ON a.id = ii.id_0 GROUP BY a.gap),
ar AS (SELECT a.gap, sum(ii.dur) AS d FROM _interval_intersect!((_atom_hr_a, _atom_hr_hreply), ()) ii
       JOIN _atom_hr_a a ON a.id = ii.id_0 GROUP BY a.gap),
ag AS (SELECT a.gap, sum(ii.dur) AS d FROM _interval_intersect!((_atom_hr_a, _atom_hr_hgc), ()) ii
       JOIN _atom_hr_a a ON a.id = ii.id_0 GROUP BY a.gap)
SELECT g.id, g.ts, g.dur, g.src_prev,
  max(0, min(g.f1_prev, g.ts + g.dur) - g.ts) AS downstream,
  max(0, g.dur - coalesce(pw.d, 0) - max(0, min(g.f1_prev, g.ts + g.dur) - g.ts)) AS runner_host,
  coalesce(pw.d, 0) AS waits_head,
  coalesce(pi.d, 0) AS head_idle, coalesce(pr.d, 0) AS head_reply, coalesce(pg.d, 0) AS head_gc,
  max(0, coalesce(pw.d, 0) - coalesce(pi.d, 0) - coalesce(pr.d, 0) - coalesce(pg.d, 0)) AS head_busy,
  max(0, coalesce(aw.d, 0) - coalesce(ai.d, 0) - coalesce(ar.d, 0)) AS head_share,
  coalesce(ag.d, 0) AS head_share_gc,
  (g.ts + g.dur - (SELECT ts FROM _atom_hr_t0)) / 60000000000 AS minute
FROM _atom_hr_gap5 g
LEFT JOIN pw ON pw.gap = g.id LEFT JOIN pi ON pi.gap = g.id LEFT JOIN pr ON pr.gap = g.id
LEFT JOIN pg ON pg.gap = g.id LEFT JOIN aw ON aw.gap = g.id LEFT JOIN ai ON ai.gap = g.id
LEFT JOIN ar ON ar.gap = g.id LEFT JOIN ag ON ag.gap = g.id
ORDER BY g.id;

-- The head share by the head's innermost span and its loop phase: where the head was while it
-- held the stage-0 GPU idle. A span's self overlap = its overlap minus its children's.
CREATE PERFETTO TABLE atom_head_share_by_span(phase STRING, span STRING, share_s DOUBLE, of_share DOUBLE) AS
WITH hs AS (SELECT id, ts, dur FROM _atom_hr_hs WHERE dur > 0),
ov AS (SELECT id_1 AS sid, sum(dur) AS d FROM _interval_intersect!((_atom_hr_a, hs), ()) GROUP BY id_1),
ovp AS (SELECT ov.sid, ov.d, s.name, s.phase, s.parent_id FROM ov JOIN _atom_hr_hs s ON s.id = ov.sid),
kid AS (SELECT parent_id AS sid, sum(d) AS d FROM ovp WHERE parent_id IS NOT NULL GROUP BY parent_id),
self AS (SELECT o.name, o.phase, o.d - coalesce(k.d, 0) AS d, o.parent_id FROM ovp o LEFT JOIN kid k USING (sid)),
tot AS (SELECT sum(head_share) AS t FROM atom_hr_gap_split),
cov AS (SELECT coalesce(sum(d), 0) AS d FROM self
        WHERE name NOT IN ('loop.idle_wait', 'dispatch.reply_wait', 'dispatch.rpc (reply wait)'))
SELECT phase, span, share_s, of_share FROM (
  SELECT phase, name AS span, sum(d) / 1e9 AS share_s, sum(d) * 1.0 / nullif((SELECT t FROM tot), 0) AS of_share
  FROM self WHERE name NOT IN ('loop.idle_wait', 'dispatch.reply_wait', 'dispatch.rpc (reply wait)') AND d > 0
  GROUP BY phase, name
  UNION ALL
  SELECT '(outside spans)', '(outside spans)', max(0, (SELECT t FROM tot) - (SELECT d FROM cov)) / 1e9,
    max(0, (SELECT t FROM tot) - (SELECT d FROM cov)) * 1.0 / nullif((SELECT t FROM tot), 0)
)
WHERE share_s > 0
ORDER BY share_s DESC;

-- At each gap's start (gaps > 5 ms): the runner's state and the head's innermost span.
CREATE PERFETTO TABLE atom_head_gap_start(runner STRING, head STRING, phase STRING, span STRING, gaps LONG,
  gap_s DOUBLE, of_gaps DOUBLE, head_share_s DOUBLE) AS
WITH pt AS (SELECT id, ts, 1 AS dur FROM _atom_hr_gap5),
hs AS (SELECT id, ts, dur FROM _atom_hr_hs WHERE dur > 0),
inn AS (
  SELECT ii.id_0 AS gap, s.name, s.phase, row_number() OVER (PARTITION BY ii.id_0 ORDER BY s.depth DESC) AS rn
  FROM _interval_intersect!((pt, hs), ()) ii JOIN _atom_hr_hs s ON s.id = ii.id_1
),
rw AS (SELECT DISTINCT id_0 AS gap FROM _interval_intersect!((pt, _atom_hr_rwait), ())),
g AS (
  SELECT x.id, x.dur, x.head_share,
    CASE WHEN x.ts < g5.f1_prev THEN 'downstream' WHEN rw.gap IS NOT NULL THEN 'waits for the head'
         ELSE 'runner host' END AS runner,
    coalesce(inn.name, '(outside spans)') AS span, coalesce(inn.phase, '(outside spans)') AS phase
  FROM atom_hr_gap_split x JOIN _atom_hr_gap5 g5 USING (id)
  LEFT JOIN inn ON inn.gap = x.id AND inn.rn = 1 LEFT JOIN rw ON rw.gap = x.id
)
SELECT runner,
  CASE WHEN span = 'loop.idle_wait' THEN 'idle' WHEN span IN ('dispatch.reply_wait', 'dispatch.rpc (reply wait)') THEN 'reply'
       WHEN span GLOB 'gc.gen*' THEN 'gc' ELSE 'busy' END AS head,
  phase, span, count(*) AS gaps, sum(dur) / 1e9 AS gap_s,
  sum(dur) * 1.0 / (SELECT sum(dur) FROM atom_hr_gap_split) AS of_gaps, sum(head_share) / 1e9 AS head_share_s
FROM g GROUP BY runner, head, phase, span ORDER BY gap_s DESC;

-- -- per engine interval, carried to the binding stage ---------------------------------------

-- The binding stage: the highest mean device compute share over the window's intervals.
CREATE PERFETTO TABLE _atom_hr_bind(stage LONG, f DOUBLE) AS
SELECT stage, sum(f * dt) / sum(dt) AS f FROM atom_v_stage_iv WHERE f IS NOT NULL
GROUP BY stage ORDER BY f DESC LIMIT 1;

-- Per engine interval in the replay: stage-0 idle i0 (1 - F0), replayed idle, head share h (a gap in
-- the interval holding its end), the binding stage's upstream wait r and compute share f.
CREATE PERFETTO TABLE atom_head_share_iv(ts LONG, ts_next LONG, dt DOUBLE, steady LONG, i0 DOUBLE, replay_idle DOUBLE,
  h DOUBLE, bind_stage LONG, r DOUBLE, f DOUBLE) AS
WITH iv AS (
  SELECT s0.ts, s0.ts_next, s0.dt, 1 - s0.f AS i0, b.r, b.f
  FROM atom_v_stage_iv s0 JOIN atom_v_stage_iv b ON b.ts = s0.ts AND b.stage = (SELECT stage FROM _atom_hr_bind)
  WHERE s0.stage = 0
    AND s0.ts >= (SELECT min(ts) FROM atom_hr_gap) AND s0.ts_next <= (SELECT max(ts_end) FROM atom_hr_gap)
),
gi AS (
  SELECT iv.ts, sum(min(g.ts_end, iv.ts_next) - max(g.ts, iv.ts)) AS idle
  FROM iv JOIN atom_hr_gap g ON g.ts < iv.ts_next AND g.ts_end > iv.ts GROUP BY iv.ts
),
hi AS (
  SELECT iv.ts, sum(x.head_share) AS h
  FROM iv JOIN atom_hr_gap_split x ON x.ts + x.dur > iv.ts AND x.ts + x.dur <= iv.ts_next GROUP BY iv.ts
)
SELECT iv.ts, iv.ts_next, iv.dt, iv.ts >= (SELECT ts FROM _atom_hr_t0) + 300000000000 AS steady,
  iv.i0, coalesce(gi.idle, 0) / 1e9 / iv.dt AS replay_idle, coalesce(hi.h, 0) / 1e9 / iv.dt AS h,
  (SELECT stage FROM _atom_hr_bind) AS bind_stage, iv.r, iv.f
FROM iv LEFT JOIN gi USING (ts) LEFT JOIN hi USING (ts)
ORDER BY iv.ts;

-- The carry per stage (every stage: a caller reads its binding stage's row): over the engine
-- intervals in the replay, floor_r (floor_source: how), the carry in points at c 0.5 / 0.7 and uncapped.
CREATE PERFETTO TABLE atom_head_carry(stage LONG, f DOUBLE, r_pts DOUBLE, floor_r DOUBLE, floor_n LONG,
  floor_source STRING, pts_lo DOUBLE, pts_hi DOUBLE, pts_uncapped DOUBLE, intervals LONG) AS
WITH iv AS (
  SELECT h.ts, h.dt, h.steady, h.h, s.stage, s.r, s.f FROM atom_head_share_iv h JOIN atom_v_stage_iv s ON s.ts = h.ts
),
fl AS (SELECT stage, count(*) AS n, avg(r) AS r FROM iv WHERE steady AND h < 0.005 GROUP BY stage),
flo AS (
  SELECT m.stage, iif(coalesce(fl.n, 0) >= 5, fl.r, m.r) AS r, coalesce(fl.n, 0) AS n
  FROM (SELECT stage, min(r) AS r FROM iv GROUP BY stage) m LEFT JOIN fl USING (stage)
)
SELECT iv.stage, sum(iv.f * iv.dt) / sum(iv.dt) AS f, 100.0 * sum(iv.r * iv.dt) / sum(iv.dt) AS r_pts, flo.r AS floor_r,
  flo.n AS floor_n,
  iif(flo.n >= 5, printf('the mean R of %d steady intervals with H < 0.5%%', flo.n),
      printf('the window''s lowest R (%d steady intervals with H < 0.5%%, < 5): an upper estimate', flo.n)) AS floor_source,
  100.0 * sum(min(0.5 * iv.h, max(0, iv.r - flo.r)) * iv.dt) / sum(iv.dt) AS pts_lo,
  100.0 * sum(min(0.7 * iv.h, max(0, iv.r - flo.r)) * iv.dt) / sum(iv.dt) AS pts_hi,
  100.0 * sum(0.5 * iv.h * iv.dt) / sum(iv.dt) AS pts_uncapped, count(*) AS intervals
FROM iv JOIN flo USING (stage) WHERE iv.r IS NOT NULL
GROUP BY iv.stage ORDER BY iv.stage;

-- -- the head share: one row ----------------------------------------------------------------
-- downstream .. head_busy: shares of gaps > 5 ms; *_pts: of the wall; iv_corr: replayed vs engine idle per interval;
-- pin_err_*: replayed - exact anchor; anchored / capped: start at an exact / upper-bound anchor; quality: the gate.
CREATE PERFETTO TABLE atom_head_share(
  window_s DOUBLE, g_source STRING, g_ms DOUBLE, forwards LONG, anchors_exact LONG, anchors_upper LONG,
  pin_err_p50_ms DOUBLE, pin_err_mean_ms DOUBLE, pin_abs_p50_ms DOUBLE, replay_idle DOUBLE, engine_idle DOUBLE,
  iv_n LONG, iv_corr DOUBLE, gaps5 LONG, gaps5_s DOUBLE, anchored_gaps5 LONG, anchored_gaps5_s DOUBLE,
  capped_gaps5 LONG, downstream DOUBLE,
  runner_host DOUBLE, waits_head DOUBLE, head_idle DOUBLE, head_reply DOUBLE, head_gc DOUBLE, head_busy DOUBLE,
  head_share_pts DOUBLE, head_share_anchored_pts DOUBLE, head_share_gc_pts DOUBLE, head_share_scaled_pts DOUBLE,
  quality STRING, quality_why STRING, bind_stage LONG, bind_f DOUBLE,
  floor_r DOUBLE, floor_n LONG, bind_pts_lo DOUBLE, bind_pts_hi DOUBLE, bind_pts_uncapped DOUBLE
) AS
WITH ww AS (SELECT dur / 1e9 AS win FROM atom_window),
x AS (SELECT count(*) AS n, sum(dur) AS d, sum(downstream) AS ds, sum(runner_host) AS rh, sum(waits_head) AS wh,
        sum(head_idle) AS hi, sum(head_reply) AS hr, sum(head_gc) AS hg, sum(head_busy) AS hb,
        sum(head_share) AS hs, sum(head_share_gc) AS hsg, sum(src_prev = 2) AS an, sum(iif(src_prev = 2, dur, 0)) AS ad,
        sum(iif(src_prev = 2, head_share, 0)) AS ahs, sum(src_prev = 1) AS cn FROM atom_hr_gap_split),
er AS (
  SELECT (r.e_model - r.e) / 1e6 AS err, row_number() OVER (ORDER BY r.e_model - r.e) AS rn,
    row_number() OVER (ORDER BY abs(r.e_model - r.e)) AS ra, count(*) OVER () AS n
  FROM atom_hr_replay r WHERE r.src = 2 AND r.k > 1
),
pe AS (
  SELECT (SELECT err FROM er WHERE rn = (n + 1) / 2) AS p50, (SELECT avg(err) FROM er) AS mean,
    (SELECT abs(err) FROM er WHERE ra = (n + 1) / 2) AS abs_p50, (SELECT count(*) FROM er) AS n
),
iv AS (SELECT * FROM atom_head_share_iv),
st AS (SELECT avg(i0) AS mi, avg(replay_idle) AS mr, count(*) AS n FROM iv),
co AS (
  SELECT sum((i0 - st.mi) * (replay_idle - st.mr)) / nullif(sqrt(sum((i0 - st.mi) * (i0 - st.mi))
         * sum((replay_idle - st.mr) * (replay_idle - st.mr))), 0) AS c
  FROM iv, st
),
q AS (
  SELECT rtrim(
    iif(x.an < 10, printf('%d gaps > 5 ms at an exact anchor (< 10); ', x.an), '')
    || CASE WHEN pe.n = 0 THEN 'no exact anchor to check the replay against; '
            WHEN pe.abs_p50 > 5 THEN printf('the replay misses the exact anchors by %.0f ms at the median (> the 5 ms gap '
              || 'threshold; mean %+.0f ms over %d); ', pe.abs_p50, pe.mean, pe.n) ELSE '' END
    || CASE WHEN co.c IS NULL THEN 'replayed vs engine idle per interval not correlated (too few intervals); '
            WHEN co.c <= 0 THEN printf('replayed idle vs the engine''s per interval correlates %.2f (<= 0); ', co.c)
            ELSE '' END, '; ') AS why
  FROM x, pe, co
),
bc AS (SELECT c.* FROM atom_head_carry c WHERE c.stage = (SELECT stage FROM _atom_hr_bind))
SELECT (SELECT win FROM ww) AS window_s,
  (SELECT source FROM atom_hr_g_source) AS g_source, (SELECT g_ms_mean FROM atom_hr_g_source) AS g_ms,
  (SELECT count(*) FROM atom_hr_replay r, atom_window aw WHERE r.l >= aw.ts AND r.l < aw.ts_end) AS forwards,
  (SELECT count(*) FROM _atom_hr_fwd WHERE x IS NOT NULL) AS anchors_exact,
  (SELECT count(*) FROM _atom_hr_fwd WHERE u IS NOT NULL) AS anchors_upper,
  pe.p50 AS pin_err_p50_ms, pe.mean AS pin_err_mean_ms, pe.abs_p50 AS pin_abs_p50_ms,
  (SELECT sum(dur) FROM atom_hr_gap) / 1e9 / (SELECT win FROM ww) AS replay_idle,
  (SELECT sum(i0 * dt) / sum(dt) FROM iv) AS engine_idle, (SELECT n FROM st) AS iv_n, co.c AS iv_corr,
  x.n AS gaps5, x.d / 1e9 AS gaps5_s, x.an AS anchored_gaps5, x.ad / 1e9 AS anchored_gaps5_s, x.cn AS capped_gaps5,
  x.ds * 1.0 / x.d AS downstream, x.rh * 1.0 / x.d AS runner_host, x.wh * 1.0 / x.d AS waits_head,
  x.hi * 1.0 / x.d AS head_idle, x.hr * 1.0 / x.d AS head_reply, x.hg * 1.0 / x.d AS head_gc,
  x.hb * 1.0 / x.d AS head_busy,
  100.0 * x.hs / 1e9 / (SELECT win FROM ww) AS head_share_pts,
  100.0 * x.ahs / 1e9 / (SELECT win FROM ww) AS head_share_anchored_pts,
  100.0 * x.hsg / 1e9 / (SELECT win FROM ww) AS head_share_gc_pts,
  100.0 * x.hs / 1e9 / (SELECT win FROM ww) * (SELECT sum(i0 * dt) / nullif(sum(replay_idle * dt), 0) FROM iv)
    AS head_share_scaled_pts,
  iif(q.why = '', 'ok', 'not judged') AS quality, nullif(q.why, '') AS quality_why,
  (SELECT stage FROM _atom_hr_bind) AS bind_stage, (SELECT f FROM _atom_hr_bind) AS bind_f,
  (SELECT floor_r FROM bc) AS floor_r, (SELECT floor_n FROM bc) AS floor_n,
  (SELECT pts_lo FROM bc) AS bind_pts_lo, (SELECT pts_hi FROM bc) AS bind_pts_hi,
  (SELECT pts_uncapped FROM bc) AS bind_pts_uncapped
FROM x, pe, co, q
WHERE x.n > 0;

-- Per minute of the point: the stage-0 gaps > 5 ms and the head share (points of 60 s).
CREATE PERFETTO TABLE atom_head_share_minute(minute LONG, gaps5 LONG, gaps5_s DOUBLE, head_share_pts DOUBLE) AS
SELECT minute, count(*) AS gaps5, sum(dur) / 1e9 AS gaps5_s, 100.0 * sum(head_share) / 60e9 AS head_share_pts
FROM atom_hr_gap_split GROUP BY minute ORDER BY minute;

-- -- (2) GIL overlap ------------------------------------------------------------------------------

-- The head process's stack samples in the window: off_cpu = the sampler saw the thread not
-- running; on_cpu = it read a running stack (an unreadable stack counts as neither).
CREATE PERFETTO TABLE _atom_hr_smp(id LONG, ts LONG, utid LONG, thread STRING, main LONG, on_cpu LONG, off_cpu LONG,
  gc LONG, weight LONG) AS
WITH wt AS (
  SELECT c.stack_sample_id, c.value FROM stack_sample_counter c
  JOIN stack_sample_counter_track ct ON ct.id = c.track_id AND ct.is_timebase
)
SELECT ss.id, ss.ts, tc.utid, t.name AS thread, tc.utid = (SELECT utid FROM atom_hr_head) AS main,
  f.name NOT IN ('<off-CPU>', '<stack not readable>') AS on_cpu, f.name = '<off-CPU>' AS off_cpu, f.name = '<GC>' AS gc,
  CAST(coalesce(wt.value, 0) AS INT) AS weight
FROM stack_sample ss
JOIN stack_sample_task_context tc ON tc.id = ss.task_context_id
JOIN thread t ON t.utid = tc.utid
JOIN stack_profile_callsite cs ON cs.id = ss.callsite_id
JOIN stack_profile_frame f ON f.id = cs.frame_id
LEFT JOIN wt ON wt.stack_sample_id = ss.id, atom_window w
WHERE t.upid = (SELECT upid FROM atom_hr_head) AND ss.ts >= w.ts AND ss.ts < w.ts_end;

-- Main-thread samples by state: busy (in a span, not idle / reply wait) off-CPU, on-CPU, GC;
-- idle / reply wait; as +-5 ms intervals for the overlap.
CREATE PERFETTO TABLE _atom_hr_smain(id LONG, ts LONG, dur LONG, cls STRING, weight LONG) AS
WITH pt AS (SELECT id, ts, 1 AS dur FROM _atom_hr_smp WHERE main),
hs AS (SELECT id, ts, dur FROM _atom_hr_hs WHERE dur > 0),
inn AS (
  SELECT ii.id_0 AS sid, s.name, row_number() OVER (PARTITION BY ii.id_0 ORDER BY s.depth DESC) AS rn
  FROM _interval_intersect!((pt, hs), ()) ii JOIN _atom_hr_hs s ON s.id = ii.id_1
)
SELECT m.id, m.ts - 5000000 AS ts, 10000000 AS dur,
  CASE WHEN i.name IS NULL THEN '(no span)'
       WHEN i.name = 'loop.idle_wait' THEN iif(m.off_cpu, 'idle wait, off-CPU', 'idle wait, on-CPU')
       WHEN i.name IN ('dispatch.reply_wait', 'dispatch.rpc (reply wait)')
         THEN iif(m.off_cpu, 'reply wait, off-CPU', 'reply wait, on-CPU')
       WHEN m.gc THEN 'busy, GC' WHEN m.off_cpu THEN 'busy, off-CPU' ELSE 'busy, on-CPU' END AS cls,
  m.weight
FROM _atom_hr_smp m LEFT JOIN inn i ON i.sid = m.id AND i.rn = 1
WHERE m.main;

-- The other threads' on-CPU samples (sysprof's own drain thread left out), grouped by name
-- with a trailing number as '*' (a pool).
CREATE PERFETTO TABLE _atom_hr_soth(id LONG, ts LONG, dur LONG, utid LONG, grp STRING) AS
SELECT id, ts, 1 AS dur, utid,
  iif(rtrim(thread, '0123456789') != thread, rtrim(thread, '0123456789') || '*', thread) AS grp
FROM _atom_hr_smp WHERE NOT main AND on_cpu AND thread != 'sysprof-drain';

CREATE PERFETTO INDEX _atom_hr_soth_id ON _atom_hr_soth(id);

-- Per main-thread sample and other group: how many of the group's threads ran within +-5 ms.
CREATE PERFETTO TABLE _atom_hr_sov(mid LONG, grp STRING, threads LONG) AS
SELECT ii.id_0 AS mid, o.grp, count(DISTINCT o.utid) AS threads
FROM _interval_intersect!((_atom_hr_smain, _atom_hr_soth), ()) ii JOIN _atom_hr_soth o ON o.id = ii.id_1
GROUP BY ii.id_0, o.grp;

-- Per main-thread state: sampled seconds, share of the main thread's samples, and the share of
-- that time with another thread of the process on CPU within +-5 ms.
CREATE PERFETTO TABLE atom_head_gil(cls STRING, samples LONG, s DOUBLE, of_main DOUBLE, other_on_cpu DOUBLE) AS
WITH hit AS (SELECT DISTINCT mid FROM _atom_hr_sov),
m AS (SELECT m.cls, m.weight, h.mid IS NOT NULL AS any_on FROM _atom_hr_smain m LEFT JOIN hit h ON h.mid = m.id)
SELECT cls, count(*) AS samples, sum(weight) / 1e9 AS s, sum(weight) * 1.0 / (SELECT sum(weight) FROM m) AS of_main,
  sum(iif(any_on, weight, 0)) * 1.0 / nullif(sum(weight), 0) AS other_on_cpu
FROM m GROUP BY cls ORDER BY s DESC;

-- Per other thread group: share of the main thread's busy off-CPU time with one of it on CPU (summed
-- over its threads: at_busy_off_threads), the same at busy on-CPU (base rate), its own on-CPU share.
CREATE PERFETTO TABLE atom_head_gil_thread(grp STRING, threads LONG, at_busy_off DOUBLE, at_busy_off_threads DOUBLE,
  at_busy_on DOUBLE, on_cpu_share DOUBLE) AS
WITH m AS (SELECT id, cls, weight FROM _atom_hr_smain WHERE cls IN ('busy, off-CPU', 'busy, on-CPU')),
tot AS (SELECT cls, sum(weight) AS w FROM m GROUP BY cls),
hit AS (SELECT o.grp, m.cls, sum(m.weight) AS w, sum(m.weight * o.threads) AS wt
        FROM m JOIN _atom_hr_sov o ON o.mid = m.id GROUP BY o.grp, m.cls),
own AS (
  SELECT iif(rtrim(thread, '0123456789') != thread, rtrim(thread, '0123456789') || '*', thread) AS grp,
    count(DISTINCT utid) AS threads, sum(iif(on_cpu, weight, 0)) AS w
  FROM _atom_hr_smp WHERE NOT main AND thread != 'sysprof-drain' GROUP BY grp
)
SELECT own.grp, own.threads,
  coalesce((SELECT w FROM hit WHERE hit.grp = own.grp AND cls = 'busy, off-CPU'), 0) * 1.0
    / nullif((SELECT w FROM tot WHERE cls = 'busy, off-CPU'), 0) AS at_busy_off,
  coalesce((SELECT wt FROM hit WHERE hit.grp = own.grp AND cls = 'busy, off-CPU'), 0) * 1.0
    / nullif((SELECT w FROM tot WHERE cls = 'busy, off-CPU'), 0) AS at_busy_off_threads,
  coalesce((SELECT w FROM hit WHERE hit.grp = own.grp AND cls = 'busy, on-CPU'), 0) * 1.0
    / nullif((SELECT w FROM tot WHERE cls = 'busy, on-CPU'), 0) AS at_busy_on,
  own.w * 1.0 / (SELECT dur FROM atom_window) AS on_cpu_share
FROM own WHERE own.w > 0
ORDER BY at_busy_off DESC;

-- -- (3) block accounting per pass by caller -----------------------------------------------------

-- The head main thread's aggregate samples, and their sums per minute and path over the full window
-- (atom.ledger's atom_full_ledger_minute for this thread; the minutes tile the full window: their sum is its total).
CREATE PERFETTO TABLE _atom_hr_agg_iv(track_id LONG, ts LONG, ts_end LONG, value LONG) AS
SELECT * FROM _atom_agg_iv_of!((SELECT track_id FROM atom_agg_track
  WHERE upid = (SELECT upid FROM atom_hr_head) AND thread = 'MainThread'));

CREATE PERFETTO TABLE _atom_hr_agg_minute(minute LONG, track_id LONG, v LONG) AS
SELECT * FROM _atom_agg_minute_of!(_atom_hr_agg_iv);

CREATE PERFETTO TABLE _atom_hr_agg_path(minute LONG, parent STRING, name STRING, path STRING, wall LONG, self LONG,
  calls LONG, cpu LONG, has_cpu LONG) AS
SELECT s.minute, t.parent, t.name, t.path,
  iif(max(t.metric = 'total'), sum(iif(t.metric = 'total', s.v, 0)), sum(iif(t.metric = 'self', s.v, 0))) AS wall,
  sum(iif(t.metric = 'self', s.v, 0)) AS self, sum(iif(t.metric = 'n', s.v, 0)) AS calls,
  sum(iif(t.metric = 'cpu', s.v, 0)) AS cpu, max(t.metric = 'cpu') AS has_cpu
FROM _atom_hr_agg_minute s JOIN atom_agg_track t USING (track_id)
GROUP BY s.minute, t.path;

-- The bookkeeping spans and what they do (one name per kind; the parent span is the caller).
CREATE PERFETTO TABLE atom_head_block_kind(span STRING, kind STRING) AS
SELECT 'admit.allocate' AS span, 'allocate' AS kind
UNION ALL SELECT 'schedule.publish_store_hit', 'publish'
UNION ALL SELECT 'poll.free', 'free';

-- Per scope (full window: aggregates; profiling window: slices), kind and caller: self time (GC out)
-- per pass (batch.build calls) and per call, share of wall, off-CPU where recorded; '(all)' rows sum.
CREATE PERFETTO TABLE atom_head_blocks(scope STRING, kind STRING, caller STRING, calls LONG, passes LONG, self_s DOUBLE,
  ms_per_pass DOUBLE, ms_per_call DOUBLE, of_wall DOUBLE, offcpu_share DOUBLE) AS
WITH fw AS (SELECT ts, ts_end, dur FROM atom_full_window),
fa AS (  -- full window: the head main thread's aggregate paths
  SELECT parent, name, sum(calls) AS calls, sum(self) AS self, sum(wall) AS wall, sum(cpu) AS cpu, max(has_cpu) AS has_cpu
  FROM _atom_hr_agg_path GROUP BY path
),
bs AS (
  SELECT s.id, s.name, s.dur, s.parent_id FROM _atom_hr_hs s, atom_window w
  WHERE s.ts >= w.ts AND s.ts < w.ts_end AND s.name IN (SELECT span FROM atom_head_block_kind)
),
bk AS (SELECT c.parent_id AS id, sum(c.dur) AS d FROM _atom_hr_hs c WHERE c.parent_id IN (SELECT id FROM bs)
       GROUP BY c.parent_id),
dw AS (  -- profiling window: slices begun in it, self = wall - children (GC slices included)
  SELECT bs.id, bs.name, coalesce(p.name, '') AS parent, bs.dur, bs.dur - coalesce(bk.d, 0) AS self,
    EXTRACT_ARG(sl.arg_set_id, 'debug.cpu_ms') AS cpu_ms
  FROM bs JOIN slice sl ON sl.id = bs.id LEFT JOIN bk USING (id) LEFT JOIN _atom_hr_hs p ON p.id = bs.parent_id
),
rows AS (
  SELECT 'full window' AS scope, bk.kind, fa.parent AS caller, sum(fa.calls) AS calls, sum(fa.self) AS self,
    sum(iif(fa.has_cpu, fa.wall, 0)) AS cw, sum(iif(fa.has_cpu, fa.cpu, 0)) AS c
  FROM fa JOIN atom_head_block_kind bk ON bk.span = fa.name GROUP BY bk.kind, fa.parent
  UNION ALL
  SELECT 'profiling window', bk.kind, dw.parent, count(*), sum(dw.self),
    sum(iif(dw.cpu_ms IS NOT NULL, dw.dur, 0)), sum(coalesce(dw.cpu_ms, 0) * 1e6)
  FROM dw JOIN atom_head_block_kind bk ON bk.span = dw.name GROUP BY bk.kind, dw.parent
),
allr AS (
  SELECT * FROM rows
  UNION ALL SELECT scope, kind, '(all)', sum(calls), sum(self), sum(cw), sum(c) FROM rows GROUP BY scope, kind
  UNION ALL SELECT scope, '(all)', '(all)', sum(calls), sum(self), sum(cw), sum(c) FROM rows GROUP BY scope
),
pas AS (
  SELECT 'full window' AS scope, sum(calls) AS passes, (SELECT dur FROM fw) AS dur FROM fa WHERE name = 'batch.build'
  UNION ALL
  SELECT 'profiling window', (SELECT count(*) FROM _atom_hr_hs s, atom_window w
                              WHERE s.name = 'batch.build' AND s.ts >= w.ts AND s.ts < w.ts_end),
    (SELECT dur FROM atom_window)
)
SELECT a.scope, a.kind, a.caller, a.calls, p.passes, a.self / 1e9 AS self_s,
  a.self / 1e6 / nullif(p.passes, 0) AS ms_per_pass, a.self / 1e6 / nullif(a.calls, 0) AS ms_per_call,
  a.self * 1.0 / p.dur AS of_wall, iif(a.cw > 0, 1 - a.c * 1.0 / a.cw, NULL) AS offcpu_share
FROM allr a JOIN pas p USING (scope)
WHERE a.calls > 0 OR a.self > 0
ORDER BY a.scope, a.kind = '(all)', a.kind, a.caller = '(all)', a.self DESC;

-- Per minute of the full window (aggregates): passes and each kind's self ms per pass.
CREATE PERFETTO TABLE atom_head_blocks_minute(minute LONG, passes LONG, allocate_ms DOUBLE, publish_ms DOUBLE,
  free_ms DOUBLE, blocks_ms DOUBLE, of_wall DOUBLE) AS
WITH l AS (SELECT minute, name, sum(calls) AS calls, sum(self) / 1e9 AS self_s FROM _atom_hr_agg_path GROUP BY minute, name),
m AS (
  SELECT minute, sum(iif(name = 'batch.build', calls, 0)) AS passes,
    sum(iif(name = 'admit.allocate', self_s, 0)) AS a, sum(iif(name = 'schedule.publish_store_hit', self_s, 0)) AS p,
    sum(iif(name = 'poll.free', self_s, 0)) AS f
  FROM l GROUP BY minute
)
SELECT m.minute, m.passes, 1e3 * m.a / nullif(m.passes, 0) AS allocate_ms,
  1e3 * m.p / nullif(m.passes, 0) AS publish_ms,
  1e3 * m.f / nullif(m.passes, 0) AS free_ms, 1e3 * (m.a + m.p + m.f) / nullif(m.passes, 0) AS blocks_ms,
  (m.a + m.p + m.f) * 1e9 / fm.dur AS of_wall
FROM m JOIN atom_full_minute fm USING (minute)
ORDER BY m.minute;

-- The head main thread per pass over the full window (aggregates): each span's self ms per
-- pass, calls per pass, ms per call; GC as its own rows.
CREATE PERFETTO TABLE atom_head_pass(name STRING, self_ms_per_pass DOUBLE, calls_per_pass DOUBLE, ms_per_call DOUBLE,
  of_wall DOUBLE) AS
WITH l AS (SELECT name, sum(calls) AS calls, sum(self) / 1e9 AS self_s FROM _atom_hr_agg_path GROUP BY name),
p AS (SELECT calls AS n FROM l WHERE name = 'batch.build')
SELECT name, 1e3 * self_s / (SELECT n FROM p) AS self_ms_per_pass, calls * 1.0 / (SELECT n FROM p) AS calls_per_pass,
  1e3 * self_s / nullif(calls, 0) AS ms_per_call, self_s * 1e9 / (SELECT dur FROM atom_full_window) AS of_wall
FROM l WHERE (SELECT n FROM p) > 0
ORDER BY self_s DESC;

-- The head process's 'cpu cores' per second (/proc ticks; on the process of the head's name) over the
-- full window, else the profiling window: share of seconds and of 3 s means at >= 1 core (one GIL).
CREATE PERFETTO TABLE atom_head_cpu(scope STRING, seconds LONG, cores_mean DOUBLE, cores_p99 DOUBLE, cores_max DOUBLE,
  ge_095 DOUBLE, ge_100 DOUBLE, ge_100_3s DOUBLE) AS
WITH w AS (
  SELECT iif((SELECT count(*) FROM atom_full_window) > 0, 'full window', 'profiling window') AS scope,
    coalesce((SELECT ts FROM atom_full_window), (SELECT ts FROM atom_window)) AS ts,
    coalesce((SELECT ts_end FROM atom_full_window), (SELECT ts_end FROM atom_window)) AS ts_end
),
tr AS (
  SELECT t.id FROM process_counter_track t JOIN process p USING (upid) JOIN counter c ON c.track_id = t.id
  WHERE p.name = (SELECT process FROM atom_hr_head) AND t.name = 'cpu cores'
  GROUP BY t.id ORDER BY count(*) DESC LIMIT 1
),
c AS (
  SELECT c.ts, c.value FROM counter c, w
  WHERE c.track_id = (SELECT id FROM tr) AND c.ts >= w.ts AND c.ts < w.ts_end
),
o AS (SELECT value, row_number() OVER (ORDER BY value) AS rn, count(*) OVER () AS n FROM c),
b3 AS (SELECT avg(c.value) AS v FROM c, w GROUP BY (c.ts - w.ts) / 3000000000 HAVING count(*) >= 3)
SELECT (SELECT scope FROM w) AS scope, count(*) AS seconds, avg(value) AS cores_mean,
  (SELECT value FROM o WHERE rn = max(1, CAST(0.99 * n AS INT))) AS cores_p99, max(value) AS cores_max,
  avg(value >= 0.95) AS ge_095, avg(value >= 1.0) AS ge_100, (SELECT avg(v >= 1.0) FROM b3) AS ge_100_3s
FROM c HAVING count(*) > 0;

-- -- status ------------------------------------------------------------------------------------

CREATE PERFETTO TABLE atom_head_replay_status(item STRING, status STRING, detail STRING) AS
SELECT 'head' AS item,
  iif((SELECT count(*) FROM atom_hr_head) > 0, 'measured', 'not measured') AS status,
  coalesce((SELECT process || ': ' || steps || ' head.step in the window' FROM atom_hr_head),
           'no pp_head_engine MainThread spans (head.step) in the profiling window') AS detail
UNION ALL
SELECT 'stage-0 runner', iif((SELECT count(*) FROM atom_hr_runner) > 0, 'measured', 'not measured'),
  coalesce((SELECT process || ': ' || forwards || ' runner.forward' FROM atom_hr_runner),
           'no stage-0 runner.forward spans on the head''s node in the profiling window')
UNION ALL
SELECT 'GPU time per step (G)', iif((SELECT source FROM atom_hr_g_source) = 'none', 'not measured', 'measured'),
  CASE WHEN (SELECT count(*) FROM atom_hr_runner) = 0 THEN 'needs the head and stage-0 runner spans'
  ELSE CASE (SELECT source FROM atom_hr_g_source)
    WHEN 'engine' THEN printf('engine ''gpu forward ms/step'' of stage 0, mean %.1f ms',
                              (SELECT g_ms_mean FROM atom_hr_g_source))
    WHEN 'anchor pairs' THEN printf('median of %d exact anchor pairs: %.1f ms (no engine metrics)',
                                    (SELECT pairs FROM atom_hr_g_source), (SELECT g_ms_mean FROM atom_hr_g_source))
    ELSE printf('no engine ''gpu forward ms/step'' and %d exact anchor pairs (< 10)', coalesce((SELECT pairs FROM atom_hr_g_source), 0))
  END END
UNION ALL
SELECT 'anchors', CASE WHEN (SELECT count(*) FROM atom_hr_runner) = 0 THEN 'not measured'
                       WHEN (SELECT count(*) FROM _atom_hr_anchor) > 0 THEN 'measured' ELSE 'none' END,
  iif((SELECT count(*) FROM atom_hr_runner) = 0, 'no stage-0 runner spans', iif((SELECT count(*) FROM _atom_hr_anchor) > 0,
      printf('%d exact, %d upper bounds of %d forwards (fence thread %s)', (SELECT count(*) FROM _atom_hr_anchor WHERE exact),
             (SELECT count(*) FROM _atom_hr_anchor WHERE NOT exact), (SELECT count(*) FROM _atom_hr_fwd0),
             (SELECT thread FROM atom_hr_fence_thread)),
      'no fence thread (a runner thread whose waits right after kv.start_load are mostly long): the replay runs on G alone'))
UNION ALL
SELECT 'head share', iif((SELECT count(*) FROM atom_head_share) > 0, 'measured', 'not measured'),
  CASE WHEN (SELECT count(*) FROM atom_head_share) > 0
         THEN printf('%.0f s window, %d forwards, %d gaps > 5 ms', (SELECT window_s FROM atom_head_share),
                     (SELECT forwards FROM atom_head_share), (SELECT gaps5 FROM atom_head_share))
       WHEN (SELECT count(*) FROM atom_hr_head) = 0 THEN 'no head spans'
       WHEN (SELECT count(*) FROM atom_hr_runner) = 0 THEN 'no stage-0 runner spans'
       WHEN (SELECT source FROM atom_hr_g_source) = 'none' THEN 'no GPU time per step (G)'
       ELSE 'no stage-0 gap > 5 ms in the replay' END
UNION ALL
SELECT 'binding-stage carry', iif((SELECT count(*) FROM atom_head_share_iv WHERE r IS NOT NULL) > 0, 'measured', 'not measured'),
  CASE WHEN (SELECT count(*) FROM atom_head_share_iv WHERE r IS NOT NULL) > 0
         THEN printf('stage %d, %d engine intervals, floor %s', (SELECT stage FROM _atom_hr_bind),
                     (SELECT count(*) FROM atom_head_share_iv),
                     iif(coalesce((SELECT floor_n FROM atom_head_share), 0) >= 5,
                         printf('from %d low-H intervals', (SELECT floor_n FROM atom_head_share)),
                         'the lowest R (fewer than 5 low-H intervals: an upper estimate)'))
       WHEN (SELECT count(*) FROM atom_head_share) = 0 THEN 'no head share'
       ELSE 'no engine stage intervals (device compute / upstream wait shares) inside the replay' END
UNION ALL
SELECT 'GIL overlap',
  CASE WHEN (SELECT count(*) FROM _atom_hr_smain) = 0 THEN 'not measured'
       WHEN (SELECT count(*) FROM _atom_hr_soth) = 0 THEN 'n/a' ELSE 'measured' END,
  CASE WHEN (SELECT count(*) FROM _atom_hr_smain) = 0 THEN 'no stack samples of the head main thread in the profiling window'
       WHEN (SELECT count(*) FROM _atom_hr_soth) = 0 THEN 'no other thread of the head process ran on CPU: nothing shares its GIL'
       ELSE printf('%d main-thread samples, %d busy off-CPU; other threads of the head process only',
                   (SELECT count(*) FROM _atom_hr_smain), (SELECT count(*) FROM _atom_hr_smain WHERE cls = 'busy, off-CPU')) END
UNION ALL
SELECT 'block accounting (full window)',
  iif((SELECT count(*) FROM atom_head_blocks WHERE scope = 'full window') > 0, 'measured', 'not measured'),
  iif((SELECT count(*) FROM atom_head_blocks WHERE scope = 'full window') > 0,
      printf('%d passes over %.0f s', (SELECT max(passes) FROM atom_head_blocks WHERE scope = 'full window'),
             (SELECT dur / 1e9 FROM atom_full_window)),
      'no span aggregates (an export without --aggregate / a cut): see the profiling window rows')
UNION ALL
SELECT 'block accounting (profiling window)',
  iif((SELECT count(*) FROM atom_head_blocks WHERE scope = 'profiling window') > 0, 'measured', 'not measured'),
  iif((SELECT count(*) FROM atom_head_blocks WHERE scope = 'profiling window') > 0,
      printf('%d passes over %.0f s', (SELECT max(passes) FROM atom_head_blocks WHERE scope = 'profiling window'),
             (SELECT dur / 1e9 FROM atom_window)),
      'no head bookkeeping spans in the profiling window');

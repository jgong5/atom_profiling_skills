-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.sessions: client requests paired into session turns; what each turn's prefill computed beyond its new
-- prompt, and the avoidable part (big prefix losses, draft window rebuilds). Report: sessions.py.

-- The classes' thresholds (tokens): a turn 0 with <= cold_prefix_tok cached found only a shared header (cold);
-- the draft window rebuild band draft_lo..draft_hi (computed); big / mid loss: the previous prompt lost >= them.
CREATE PERFETTO TABLE atom_sess_param(cold_prefix_tok LONG, draft_lo LONG, draft_hi LONG, big_loss_tok LONG,
  mid_loss_tok LONG) AS
SELECT 432 AS cold_prefix_tok, 2070 AS draft_lo, 2134 AS draft_hi, 4096 AS big_loss_tok, 256 AS mid_loss_tok;

-- The point's window: a cut export's 'full window' when there is one, else the profiling window.
CREATE PERFETTO TABLE atom_sess_window(ts LONG, dur LONG, ts_end LONG, source STRING) AS
SELECT ts, dur, ts + dur AS ts_end, name AS source FROM slice WHERE name IN ('full window', 'profiling window')
ORDER BY name = 'full window' DESC, ts LIMIT 1;

-- Every client request, warm-up included, with the fields of its aiperf record.
CREATE PERFETTO TABLE atom_sess_request(
  id LONG, ts LONG, ts_end LONG, profiling BOOL, instance STRING, parent STRING, conversation STRING, turn LONG,
  agent_depth LONG, isl LONG, osl LONG, cached LONG, ttft_s DOUBLE, latency_s DOUBLE
) AS
SELECT id, ts, ts + dur AS ts_end, name = 'request' AS profiling,
  nullif(EXTRACT_ARG(arg_set_id, 'debug.x_correlation_id'), '') AS instance,
  nullif(EXTRACT_ARG(arg_set_id, 'debug.parent_correlation_id'), '') AS parent,
  nullif(EXTRACT_ARG(arg_set_id, 'debug.conversation'), '') AS conversation,
  EXTRACT_ARG(arg_set_id, 'debug.turn') AS turn,
  EXTRACT_ARG(arg_set_id, 'debug.agent_depth') AS agent_depth,
  EXTRACT_ARG(arg_set_id, 'debug.isl') AS isl,
  EXTRACT_ARG(arg_set_id, 'debug.osl') AS osl,
  EXTRACT_ARG(arg_set_id, 'debug.cached_tokens') AS cached,
  EXTRACT_ARG(arg_set_id, 'debug.ttft_ms') / 1000.0 AS ttft_s,
  EXTRACT_ARG(arg_set_id, 'debug.latency_ms') / 1000.0 AS latency_s
FROM slice WHERE name IN ('request', 'request (warm-up)');

-- 'instance': turn k pairs with turn k - 1 of its session instance; 'conversation' (no instance id in the
-- trace): with the conversation's previous start, which mixes replays of one conversation.
CREATE PERFETTO TABLE atom_sess_mode(pairing STRING, has_parent BOOL) AS
SELECT iif(EXISTS (SELECT 1 FROM atom_sess_request WHERE instance IS NOT NULL), 'instance', 'conversation') AS pairing,
  EXISTS (SELECT 1 FROM atom_sess_request WHERE parent IS NOT NULL) AS has_parent;

-- Each window request with its predecessor's fields under the trace's pairing; every request with a prompt,
-- warm-up included, is a candidate predecessor.
CREATE PERFETTO TABLE _atom_sess_pair AS
WITH m AS (SELECT pairing = 'instance' AS inst FROM atom_sess_mode),
r AS (SELECT * FROM atom_sess_request WHERE isl > 0),
l AS (
  SELECT r.*,
    LAG(id) OVER wi AS i_id, LAG(turn) OVER wi AS i_turn, LAG(isl) OVER wi AS i_isl, LAG(ts) OVER wi AS i_ts,
    LAG(ts_end) OVER wi AS i_end, LAG(ttft_s) OVER wi AS i_ttft,
    LAG(id) OVER wc AS c_id, LAG(isl) OVER wc AS c_isl, LAG(ts) OVER wc AS c_ts, LAG(ts_end) OVER wc AS c_end,
    LAG(ttft_s) OVER wc AS c_ttft
  FROM r
  WINDOW wi AS (PARTITION BY instance ORDER BY turn, ts), wc AS (PARTITION BY conversation ORDER BY ts, isl)
),
p AS (
  SELECT l.*, (m.inst AND instance IS NOT NULL AND i_turn = turn - 1) AS use_i,
    (NOT m.inst AND conversation IS NOT NULL) AS use_c, (l.ts - w.ts) / 1e9 AS t_s
  FROM l, m, atom_sess_window w
  WHERE l.profiling AND l.ts >= w.ts AND l.ts <= w.ts_end
)
SELECT id, ts, t_s, instance, conversation, turn, agent_depth, isl, osl, cached, ttft_s, latency_s,
  CASE WHEN use_i THEN i_id WHEN use_c THEN c_id END AS prev_id,
  CASE WHEN use_i THEN i_isl WHEN use_c THEN c_isl END AS prev_isl,
  CASE WHEN use_i THEN i_ts WHEN use_c THEN c_ts END AS prev_ts,
  CASE WHEN use_i THEN i_end WHEN use_c THEN c_end END AS prev_end,
  CASE WHEN use_i THEN i_ttft WHEN use_c THEN c_ttft END AS prev_ttft,
  iif(conversation IS NOT NULL, c_id, NULL) AS conv_prev_id
FROM p;

-- Sub-agent requests of the instance that started between the previous turn's end and this start
-- (running counts per instance: children before this start minus children before the previous end).
CREATE PERFETTO TABLE _atom_sess_kids(id LONG, kids LONG) AS
WITH e AS (
  SELECT parent AS k, ts, 1 AS ord, 1 AS w, NULL AS ref, NULL AS side FROM atom_sess_request WHERE parent IS NOT NULL
  UNION ALL
  SELECT instance, prev_end, 0, 0, id, 0 FROM _atom_sess_pair WHERE prev_id IS NOT NULL AND instance IS NOT NULL
  UNION ALL
  SELECT instance, ts, 0, 0, id, 1 FROM _atom_sess_pair WHERE prev_id IS NOT NULL AND instance IS NOT NULL
),
c AS (SELECT ref, side, sum(w) OVER (PARTITION BY k ORDER BY ts, ord ROWS UNBOUNDED PRECEDING) AS n FROM e)
SELECT ref AS id, max(max(iif(side = 1, n, 0)) - max(iif(side = 0, n, 0)), 0) AS kids
FROM c WHERE ref IS NOT NULL GROUP BY ref;

-- One row per window request (profiling, start inside the window) beside its predecessor. computed =
-- ISL - cached; growth = ISL - previous ISL; lost = previous ISL - cached; over = computed - max(growth, 0).
CREATE PERFETTO TABLE atom_sess_turn(
  id LONG, ts LONG, t_s DOUBLE, instance STRING, conversation STRING, turn LONG, agent_depth LONG, isl LONG,
  osl LONG, cached LONG, computed LONG, ttft_s DOUBLE, latency_s DOUBLE, prev_id LONG, conv_prev_id LONG,
  prev_isl LONG, prev_end LONG, growth LONG, lost LONG, over LONG, gap_s DOUBLE, idle_s DOUBLE, age_s DOUBLE,
  kids LONG, class STRING, avoidable LONG
) AS
WITH t AS (
  SELECT p.*, iif(m.has_parent, k.kids, NULL) AS kids, isl - cached AS computed, isl - prev_isl AS growth,
    prev_isl - cached AS lost,
    -- gap: think + sub-agent time; idle: the previous prefill's KV age at this arrival; age adds this TTFT
    (ts - prev_end) / 1e9 AS gap_s, (ts - prev_ts) / 1e9 - prev_ttft AS idle_s,
    (ts - prev_ts) / 1e9 - prev_ttft + ttft_s AS age_s
  FROM _atom_sess_pair p LEFT JOIN _atom_sess_kids k USING (id), atom_sess_mode m
),
c AS (
  SELECT t.*,
    iif(prev_id IS NULL, NULL, computed - max(growth, 0)) AS over,
    CASE  -- turn0_cold: a first turn with at most a shared header cached
      WHEN prev_id IS NULL THEN iif(turn = 0, iif(cached <= k.cold_prefix_tok, 'turn0_cold', 'turn0_prefix'), 'no_prev')
      WHEN growth < 0 THEN 'shorter'
      -- grew less than the draft window yet computed one window: the speculative draft's window rebuilt
      WHEN growth < k.draft_lo AND computed BETWEEN k.draft_lo AND k.draft_hi THEN 'draft_rebuild'
      WHEN lost >= k.big_loss_tok AND ts >= prev_end THEN 'big_loss'
      WHEN lost >= k.mid_loss_tok THEN 'mid_loss'
      WHEN computed > growth THEN 'block_tail'
      ELSE 'covered'
    END AS class
  FROM t, atom_sess_param k
)
SELECT id, ts, t_s, instance, conversation, turn, agent_depth, isl, osl, cached, computed, ttft_s, latency_s,
  prev_id, conv_prev_id, prev_isl, prev_end, growth, lost, over, gap_s, idle_s, age_s, kids, class,
  CASE class WHEN 'big_loss' THEN lost WHEN 'draft_rebuild' THEN over ELSE 0 END AS avoidable
FROM c ORDER BY ts;

-- Per class: requests, computed, growth, over and big-loss lost tokens, totals and per window request.
CREATE PERFETTO TABLE atom_sess_class(
  class STRING, requests LONG, share DOUBLE, computed LONG, per_req DOUBLE, growth LONG, over LONG,
  over_per_req DOUBLE, lost LONG, lost_per_req DOUBLE
) AS
WITH g AS (
  SELECT class, count(*) AS requests, sum(computed) AS computed, coalesce(sum(max(growth, 0)), 0) AS growth,
    coalesce(sum(over), 0) AS over, sum(iif(class = 'big_loss', lost, 0)) AS lost
  FROM atom_sess_turn GROUP BY class
),
n AS (SELECT sum(requests) * 1.0 AS n FROM g)
SELECT g.class, g.requests, g.requests / n.n AS share, g.computed, g.computed / n.n AS per_req, g.growth, g.over,
  g.over / n.n AS over_per_req, g.lost, g.lost / n.n AS lost_per_req
FROM g, n ORDER BY g.class;

-- The window in one row: pairing coverage (follow-ups are turns > 0), the conversation pairing's agreement
-- with the instance one, turn-0 means, and the avoidable tokens as shares of the computed ones.
CREATE PERFETTO TABLE atom_sess_summary(
  pairing STRING, window STRING, requests LONG, window_s DOUBLE, computed LONG, computed_per_req DOUBLE, isl_mean DOUBLE,
  osl_mean DOUBLE, cached_mean DOUBLE, ttft_mean_s DOUBLE, latency_mean_s DOUBLE, turn0 LONG,
  turn0_isl_mean DOUBLE, turn0_cached_mean DOUBLE, growth_per_req DOUBLE, followups LONG, paired LONG,
  match_rate DOUBLE, instances LONG, conversations LONG, multi_instance_conversations LONG,
  dup_conversation_turns LONG, conversation_agrees DOUBLE, small_growth LONG, at_floor LONG, rebuild_tok LONG,
  big_n LONG, big_tok LONG, avoidable_tok LONG, rebuild_share DOUBLE, big_share DOUBLE, avoidable_share DOUBLE,
  avoidable_per_req DOUBLE, cached_n LONG
) AS
WITH t AS (SELECT * FROM atom_sess_turn),
a AS (
  SELECT count(*) AS n, sum(computed) AS computed, avg(isl) AS isl, avg(osl) AS osl, avg(cached) AS cached,
    avg(ttft_s) AS ttft, avg(latency_s) AS lat,
    sum(prev_id IS NULL AND turn = 0) AS t0, avg(iif(prev_id IS NULL AND turn = 0, isl, NULL)) AS t0_isl,
    avg(iif(prev_id IS NULL AND turn = 0, cached, NULL)) AS t0_cached,
    coalesce(sum(max(growth, 0)), 0) AS growth,
    sum(turn > 0) AS fu, sum(turn > 0 AND prev_id IS NOT NULL) AS paired,
    count(DISTINCT instance) AS inst, count(DISTINCT conversation) AS conv,
    avg(iif(prev_id IS NOT NULL AND turn > 0, conv_prev_id IS prev_id, NULL)) AS agrees,
    sum(growth >= 0 AND growth < (SELECT draft_lo FROM atom_sess_param)) AS small, sum(class = 'draft_rebuild') AS at_floor,
    sum(iif(class = 'draft_rebuild', over, 0)) AS rebuild, sum(class = 'big_loss') AS big_n,
    sum(iif(class = 'big_loss', lost, 0)) AS big_tok, count(cached) AS cached_n
  FROM t
),
ct AS (SELECT conversation, turn, count(*) AS k, count(DISTINCT instance) AS ni FROM t GROUP BY conversation, turn),
cv AS (SELECT conversation, count(DISTINCT instance) AS ni FROM t WHERE conversation IS NOT NULL GROUP BY conversation)
SELECT m.pairing, w.source AS window, a.n AS requests, w.dur / 1e9 AS window_s, a.computed, a.computed * 1.0 / a.n AS computed_per_req,
  a.isl AS isl_mean, a.osl AS osl_mean, a.cached AS cached_mean, a.ttft AS ttft_mean_s, a.lat AS latency_mean_s,
  a.t0 AS turn0, a.t0_isl AS turn0_isl_mean, a.t0_cached AS turn0_cached_mean, a.growth * 1.0 / a.n AS growth_per_req,
  a.fu AS followups, a.paired, a.paired * 1.0 / a.fu AS match_rate,
  iif(m.pairing = 'instance', a.inst, NULL) AS instances, a.conv AS conversations,
  iif(m.pairing = 'instance', (SELECT count(*) FROM cv WHERE ni > 1), NULL) AS multi_instance_conversations,
  (SELECT sum(k - 1) FROM ct WHERE conversation IS NOT NULL AND k > 1) AS dup_conversation_turns,
  iif(m.pairing = 'instance', a.agrees, NULL) AS conversation_agrees,
  a.small AS small_growth, a.at_floor, a.rebuild AS rebuild_tok, a.big_n, a.big_tok, a.rebuild + a.big_tok AS avoidable_tok,
  a.rebuild * 1.0 / a.computed AS rebuild_share, a.big_tok * 1.0 / a.computed AS big_share,
  (a.rebuild + a.big_tok) * 1.0 / a.computed AS avoidable_share, (a.rebuild + a.big_tok) * 1.0 / a.n AS avoidable_per_req,
  a.cached_n
FROM a, atom_sess_mode m, atom_sess_window w WHERE a.n > 0;

-- The verdict's P8 inputs from session pairing, and which pairing; followups and cached_n (window requests whose
-- record carries cached tokens) say when the avoidable shares are not measured (none paired, no cached tokens).
CREATE PERFETTO VIEW atom_sess_avoidable(
  pairing STRING, requests LONG, computed DOUBLE, small_growth LONG, at_floor LONG, rebuild_tok DOUBLE, big_n LONG,
  big_tok DOUBLE, match_rate DOUBLE, followups LONG, cached_n LONG
) AS
SELECT pairing, requests, computed, small_growth, at_floor, rebuild_tok, big_n, big_tok, match_rate, followups, cached_n
FROM atom_sess_summary;

-- Follow-ups (paired, turn > 0) by idle time (Store lookup age at arrival) and by gap (think + sub-agents):
-- big losses, their rate and lost tokens per window request, and the share with sub-agents in the gap.
CREATE PERFETTO TABLE atom_sess_band(
  basis STRING, lo_s DOUBLE, hi_s DOUBLE, followups LONG, big_n LONG, big_rate DOUBLE, lost LONG,
  lost_per_req DOUBLE, kids_share DOUBLE, gap_mean_s DOUBLE, ttft_mean_s DOUBLE
) AS
WITH e(basis, lo) AS (
  SELECT 'idle', column1 FROM (VALUES (0), (60), (120), (300), (450), (600), (750), (900), (1050), (1200), (1500),
    (1800), (2400), (3600))
  UNION ALL
  SELECT 'gap', column1 FROM (VALUES (0), (2), (5), (10), (20), (30), (60), (120), (300), (600), (900), (1200), (1800))
),
b AS (SELECT basis, lo, LEAD(lo) OVER (PARTITION BY basis ORDER BY lo) AS hi FROM e),
f AS (
  SELECT x.basis, (SELECT max(lo) FROM e WHERE e.basis = x.basis AND e.lo <= max(x.v, 0)) AS lo, x.class, x.lost,
    x.kids, x.gap_s, x.ttft_s
  FROM (
    SELECT 'idle' AS basis, idle_s AS v, class, lost, kids, gap_s, ttft_s FROM atom_sess_turn WHERE prev_id IS NOT NULL AND turn > 0
    UNION ALL
    SELECT 'gap', gap_s, class, lost, kids, gap_s, ttft_s FROM atom_sess_turn WHERE prev_id IS NOT NULL AND turn > 0
  ) x
),
g AS (
  SELECT basis, lo, count(*) AS followups, sum(class = 'big_loss') AS big_n,
    sum(iif(class = 'big_loss', lost, 0)) AS lost, avg(kids > 0) AS kids_share, avg(gap_s) AS gap_s, avg(ttft_s) AS ttft_s
  FROM f WHERE lo IS NOT NULL GROUP BY basis, lo
)
SELECT b.basis, b.lo AS lo_s, b.hi AS hi_s, coalesce(g.followups, 0) AS followups, coalesce(g.big_n, 0) AS big_n,
  g.big_n * 1.0 / g.followups AS big_rate, coalesce(g.lost, 0) AS lost,
  coalesce(g.lost, 0) * 1.0 / (SELECT requests FROM atom_sess_summary) AS lost_per_req, g.kids_share,
  g.gap_s AS gap_mean_s, g.ttft_s AS ttft_mean_s
FROM b LEFT JOIN g USING (basis, lo) ORDER BY b.basis DESC, b.lo;

-- Per minute of the window (by start): requests, computed, avoidable (big lost + rebuild), turn-0 cold, TTFT.
CREATE PERFETTO TABLE atom_sess_minute(
  minute LONG, requests LONG, computed LONG, avoidable LONG, big_lost LONG, rebuild LONG, turn0_cold LONG,
  ttft_mean_s DOUBLE
) AS
SELECT CAST(t_s / 60 AS INT) AS minute, count(*) AS requests, sum(computed) AS computed, sum(avoidable) AS avoidable,
  sum(iif(class = 'big_loss', lost, 0)) AS big_lost, sum(iif(class = 'draft_rebuild', over, 0)) AS rebuild,
  sum(iif(class = 'turn0_cold', computed, 0)) AS turn0_cold, avg(ttft_s) AS ttft_mean_s
FROM atom_sess_turn GROUP BY minute ORDER BY minute;

-- Big prefix losses by whose turn: a sub-agent's, a top-level turn that waited on its sub-agents (any in the
-- gap), another top-level turn; kids is NULL without parent ids in the trace.
CREATE PERFETTO TABLE atom_sess_big_kind(kind STRING, big_n LONG, lost LONG, share DOUBLE, gap_ge_300 LONG) AS
WITH b AS (
  SELECT CASE WHEN agent_depth > 0 THEN 'sub-agent turn'
    WHEN kids > 0 THEN 'top-level, waited on sub-agents'
    WHEN kids IS NULL THEN 'top-level (sub-agents not known)'
    ELSE 'top-level, no sub-agent in the gap' END AS kind, lost, gap_s
  FROM atom_sess_turn WHERE class = 'big_loss'
)
SELECT kind, count(*) AS big_n, sum(lost) AS lost, sum(lost) * 1.0 / (SELECT sum(lost) FROM b) AS share,
  sum(gap_s >= 300) AS gap_ge_300
FROM b GROUP BY kind ORDER BY lost DESC;

-- The closed loop over the window: lambda (window requests / window), latency and TTFT means, in flight
-- (Little; time-weighted from every request), time outside service per request at the window's C, think.
CREATE PERFETTO TABLE atom_sess_loop(
  requests LONG, window_s DOUBLE, conc LONG, req_per_s DOUBLE, latency_mean_s DOUBLE, ttft_mean_s DOUBLE,
  inflight_little DOUBLE, inflight_tw DOUBLE, outside_s DOUBLE, think_n LONG, think_mean_s DOUBLE,
  think_p50_s DOUBLE, think_p90_s DOUBLE
) AS
WITH s AS (SELECT * FROM atom_sess_summary),
c AS (SELECT EXTRACT_ARG(arg_set_id, 'debug.conc') AS conc FROM slice WHERE name = 'profiling window' LIMIT 1),
tw AS (
  SELECT sum(max(min(r.ts_end, w.ts_end) - max(r.ts, w.ts), 0)) / 1e9 / (w.dur / 1e9) AS v
  FROM atom_sess_request r, atom_sess_window w WHERE r.ts < w.ts_end AND r.ts_end > w.ts
),
th AS (
  SELECT gap_s, row_number() OVER (ORDER BY gap_s) AS k, count(*) OVER () AS n
  FROM atom_sess_turn WHERE prev_id IS NOT NULL AND turn > 0 AND gap_s >= 0
)
SELECT s.requests, s.window_s, nullif(c.conc, 0) AS conc, s.requests / s.window_s AS req_per_s,
  s.latency_mean_s, s.ttft_mean_s, s.requests / s.window_s * s.latency_mean_s AS inflight_little, tw.v AS inflight_tw,
  nullif(c.conc, 0) / (s.requests / s.window_s) - s.latency_mean_s AS outside_s,
  (SELECT count(*) FROM th) AS think_n, (SELECT avg(gap_s) FROM th) AS think_mean_s,
  (SELECT gap_s FROM th WHERE k = max(CAST(ceil(0.5 * n) AS INT), 1)) AS think_p50_s,
  (SELECT gap_s FROM th WHERE k = max(CAST(ceil(0.9 * n) AS INT), 1)) AS think_p90_s
FROM s LEFT JOIN c ON 1, tw;

-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.card: the bottleneck card, one row per line. The CLI only formats it.
-- Columns: ord (sort key), section, item, value, note. Findings are rule
-- rows (section 'finding'); every cut-off is a row of atom.thresholds (atom_th), read next to its rule.
-- A row whose value is NULL (an aggregate over nothing) is dropped. What the
-- trace could not measure is said, not left out: the 'not measured' section
-- lists the importer's atom.coverage entries, and rows whose input is absent
-- print its status instead of a 0 (printf renders NULL as 0).

INCLUDE PERFETTO MODULE atom.cpu;
INCLUDE PERFETTO MODULE atom.pp;
INCLUDE PERFETTO MODULE atom.requests;
INCLUDE PERFETTO MODULE atom.decode;
INCLUDE PERFETTO MODULE atom.scheduler;
INCLUDE PERFETTO MODULE atom.spans;
INCLUDE PERFETTO MODULE atom.cpuprof;
INCLUDE PERFETTO MODULE atom.stages;
INCLUDE PERFETTO MODULE atom.pdsend;
INCLUDE PERFETTO MODULE atom.pdsend_detail;
INCLUDE PERFETTO MODULE atom.gc;
INCLUDE PERFETTO MODULE atom.router;
INCLUDE PERFETTO MODULE atom.gpu;
INCLUDE PERFETTO MODULE atom.health;
INCLUDE PERFETTO MODULE atom.agentx;
INCLUDE PERFETTO MODULE atom.tp_summary;
INCLUDE PERFETTO MODULE atom.capacity;
INCLUDE PERFETTO MODULE atom.sessions;
INCLUDE PERFETTO MODULE atom.storeload;
INCLUDE PERFETTO MODULE atom.hold;
INCLUDE PERFETTO MODULE atom.headreplay;
INCLUDE PERFETTO MODULE atom.thresholds;

-- The PP head's main thread (role pp_head_engine): the head sections below read it only.
CREATE PERFETTO TABLE _atom_head_main(utid LONG) AS
SELECT t.utid FROM thread t JOIN atom_process p USING (upid)
WHERE p.role = 'pp_head_engine' AND t.name = 'MainThread';

-- A number in its format, or 'n/a' when it is NULL (printf alone renders NULL as 0).
CREATE PERFETTO FUNCTION _atom_card_num(x DOUBLE, fmt STRING) RETURNS STRING AS
SELECT iif($x IS NULL, 'n/a', printf($fmt, $x));

-- A section the deployment has no part for (no prefill server, no Store) reads its coverage's not applicable.
CREATE PERFETTO TABLE _atom_card_na(section STRING, status STRING) AS
SELECT s.section, c.status FROM (SELECT 'capacity' AS section UNION ALL SELECT 'hand-off hold'
                                 UNION ALL SELECT 'PP head (replay)') s
JOIN (SELECT status FROM atom_coverage WHERE family = 'pp-stage' AND status GLOB 'not applicable*' LIMIT 1) c
UNION ALL
SELECT 'Store load', status FROM (
  SELECT status FROM atom_coverage WHERE family = 'store lookups' AND status GLOB 'not applicable*'
    AND NOT EXISTS (SELECT 1 FROM atom_coverage WHERE family = 'store lookups' AND measured) LIMIT 1);

CREATE PERFETTO TABLE atom_card(ord LONG, section STRING, item STRING, value STRING, note STRING) AS
SELECT u.ord, u.section, u.item, iif(na.status IS NULL, u.value, 'not applicable') AS value,
  coalesce(na.status, u.note, '') AS note FROM (
-- export problems: what the trace is missing
SELECT 1 + row_number() OVER (ORDER BY process, file) AS ord, 'export problems' AS section,
  coalesce(process, '?') AS item, problem AS value, file AS note
FROM (SELECT * FROM atom_export_problem ORDER BY process, file LIMIT 8)
UNION ALL
SELECT 9, 'export problems', printf('%d more', count(*) - 8), 'see atom_export_problem', ''
FROM atom_export_problem HAVING count(*) > 8
-- run
UNION ALL
SELECT 100, 'run', 'requests / span',
  printf('%d / %.0f s', requests, span_s) AS value,
  'successful client records, profiling phase' || iif(errors > 0, printf('; %d failed (not in TTFT, req/s or tokens)', errors), '') AS note
FROM atom_request_summary WHERE requests > 0
UNION ALL SELECT 100, 'run', 'requests', 'not measured',
  coalesce((SELECT status FROM atom_coverage WHERE family = 'records' AND NOT measured LIMIT 1),
           'not measured: no AIPerf records in the trace (no request slices)')
WHERE NOT EXISTS (SELECT 1 FROM atom_request_summary WHERE requests > 0)
UNION ALL SELECT 101, 'run', 'req/s', printf('%.3f', req_per_s), 'successful requests' FROM atom_request_summary WHERE requests > 0
UNION ALL SELECT 102, 'run', 'TTFT p50 / p90', printf('%.2f / %.2f s', ttft_p50_s, ttft_p90_s),
  'client side, successful requests, linear percentiles' FROM atom_request_summary WHERE requests > 0
UNION ALL SELECT 103, 'run', 'ISL / OSL mean', printf('%.0f / %.1f', isl_mean, osl_mean), '' FROM atom_request_summary WHERE requests > 0
-- without the InferenceX result (interactivity.py absent, M-IA): AIPerf's own total, as the status promises
UNION ALL SELECT 104, 'run', 'total tok/s (AIPerf)',
  iif(EXTRACT_ARG(arg_set_id, 'debug.aiperf_total_tok_s') IS NULL, 'not measured',
      printf('%,d', CAST(round(EXTRACT_ARG(arg_set_id, 'debug.aiperf_total_tok_s')) AS INT))),
  iif(EXTRACT_ARG(arg_set_id, 'debug.aiperf_total_tok_s') IS NULL,
      'no total_token_throughput in profile_export_aiperf.json',
      'AIPerf total_token_throughput, its own method: not comparable with an InferenceX tok/s/GPU')
    || '; ' || coalesce((SELECT status FROM atom_coverage WHERE family = 'interactivity' AND NOT measured LIMIT 1),
                        'no InferenceX result in the trace')
FROM slice WHERE name = 'profiling window' AND EXTRACT_ARG(arg_set_id, 'debug.tok_s_gpu') IS NULL
-- L1's KV-transfer failures (l1_timeline.failures, the window args' events_kv_transfer); none without a P/D hand-off
UNION ALL SELECT 105, 'run', 'KV-transfer failures', iif(kv IS NULL, 'not measured', printf('%d requests', kv)),
  iif(kv IS NULL, iif(st = 'present', 'not measured: no server log read', st),
      'each request id once over every server log read, in the window' || iif(st = 'present', '', '; ' || st))
FROM (SELECT EXTRACT_ARG(arg_set_id, 'debug.events_kv_transfer') AS kv,
             coalesce(EXTRACT_ARG(arg_set_id, 'debug.events_status'), 'present') AS st
      FROM slice WHERE name = 'profiling window')
WHERE kv IS NOT NULL OR NOT EXISTS (SELECT 1 FROM _atom_card_na WHERE section = 'capacity')
-- the closed loop (atom.capacity): X = N / (R + Z), the term that leads and the producer queue's share (ord 110-111)
UNION ALL
SELECT ord, section, item, value, note FROM atom_cap_little_card
-- producer PP stages
UNION ALL
SELECT 200 + stage, 'producer PP stage', printf('stage %d', stage),
  printf('compute %.3f · upstream wait %s · idle %s', compute,
    iif(upstream_wait IS NULL, 'not measured', printf('%.3f', upstream_wait)),
    iif(idle IS NULL, 'not measured', printf('%.3f', idle)))
    || coalesce((SELECT printf(' · GPU %.1f ms/step at %.2f steps/s', l.gpu_ms_per_step, l.steps_per_s)
                 FROM atom_pp_stage_loop l WHERE l.stage = atom_pp_stage.stage AND l.gpu_ms_per_step IS NOT NULL), ''),
  printf('device busy (compute + upstream wait) %s; prepare (incl. staging-gate wait for its GPU) %s, launch %s, '
    || 'send (incl. downstream wait) %s', iif(busy IS NULL, 'not measured', printf('%.3f', busy)),
    iif(host_prepare IS NULL, 'not measured', printf('%.2f', host_prepare)),
    iif(host_launch IS NULL, 'not measured', printf('%.2f', host_launch)),
    iif(host_send IS NULL, 'not measured', printf('%.2f', host_send)))
    || iif(upstream_wait IS NULL, '; upstream wait: no ''device: upstream wait share'' track (its pp_stage part absent)', '')
FROM atom_pp_stage WHERE compute IS NOT NULL
UNION ALL
SELECT 200 + stage, 'producer PP stage', printf('stage %d', stage),
  printf('device busy %.3f (compute + upstream wait: an upper bound of compute)', busy_upper)
    || iif(steps_per_s IS NULL, '', printf(' at %.2f steps/s', steps_per_s)),
  'compute, upstream wait and the host parts: '
    || coalesce((SELECT status FROM atom_coverage WHERE family = 'pp-stage' AND NOT measured LIMIT 1),
                'not measured: needs atom:pp_stage_seconds_total (ROCm/ATOM#4369 (open))')
    || '; busy from atom:gpu_forward_seconds (device timer)'
FROM atom_pp_stage WHERE compute IS NULL AND busy_upper IS NOT NULL
-- downstream EngineCore loops (engine metrics): where their wall time goes
UNION ALL
SELECT 250 + stage, 'producer PP stage loop (engine metrics)', printf('stage %d EngineCore', stage),
  (SELECT group_concat(printf('%s %.0f%%', part, 100 * v), ' · ') FROM (
     SELECT 'rpc' AS part, loop_rpc AS v UNION ALL SELECT 'idle', loop_idle UNION ALL SELECT 'meta', loop_meta
     UNION ALL SELECT 'kv', loop_kv UNION ALL SELECT 'report', loop_report UNION ALL SELECT 'util', loop_util
     UNION ALL SELECT 'held', loop_held UNION ALL SELECT 'connector', loop_connector
     ORDER BY v DESC LIMIT 4) WHERE v >= 0.005),
  'share of the loop''s wall; rpc = waiting for its own runner'
    || iif(coalesce(host_post, 0) < 0.005, '', printf('; post %.2f', host_post))
    || iif(coalesce(reporter_out_wait, 0) < 0.005, '', printf('; out_wait %.2f (part of report + held)', reporter_out_wait))
    || iif(coalesce(reporter_ack_wait, 0) < 0.005, '', printf('; ack_wait %.2f', reporter_ack_wait))
FROM atom_pp_stage_loop WHERE loop_sum IS NOT NULL
-- PP stage GPU clocks / power (gpuclk sampler): the clock or the kernel path?
UNION ALL
SELECT 269, 'PP stage GPU (clock/power)', 'clocks / power', 'not recorded',
  'no gpuclk telemetry in this trace (no node sampler on the producer''s host): a slower stage cannot be told apart as '
    || 'down-clock or kernel path'
WHERE NOT EXISTS (SELECT 1 FROM _atom_gpu_track WHERE metric = 'sclk MHz') AND EXISTS (SELECT 1 FROM atom_pp_stage)
UNION ALL
SELECT 269, 'PP stage GPU (clock/power)', 'stages', 'not mapped to a GPU',
  'gpuclk recorded, but no kfdvram + gpumap rows tie a stage''s runner to its GPU: see node GPU (clock/power)'
WHERE EXISTS (SELECT 1 FROM _atom_gpu_track WHERE metric = 'sclk MHz') AND NOT EXISTS (SELECT 1 FROM atom_stage_gpu)
  AND EXISTS (SELECT 1 FROM atom_pp_stage)
UNION ALL
SELECT 270 + g.stage, 'PP stage GPU (clock/power)', printf('stage %d', g.stage),
  iif(g.sclk_active IS NULL,
    printf('idle all window (no second at >= 500 MHz) · mean %s MHz · power %s / %s W · junction %s C · busy %s%%',
      _atom_card_num(g.sclk_mean, '%.0f'), _atom_card_num(g.power_mean, '%.0f'), _atom_card_num(g.power_cap, '%.0f'),
      _atom_card_num(g.junction_mean, '%.0f'), _atom_card_num(g.busy_mean, '%.0f')),
    printf('sclk %.0f MHz running (p10 %s; %s%% of the median stage''s) · mean %s MHz · power %s / %s W (within 3%% of the cap %s%% of the time) · junction %s C · busy %s%%',
    g.sclk_active, _atom_card_num(g.sclk_active_p10, '%.0f'), _atom_card_num(100 * g.sclk_active / v.median_sclk_active, '%.0f'),
    _atom_card_num(g.sclk_mean, '%.0f'), _atom_card_num(g.power_mean, '%.0f'), _atom_card_num(g.power_cap, '%.0f'),
    _atom_card_num(100 * g.cap_share, '%.0f'), _atom_card_num(g.junction_mean, '%.0f'), _atom_card_num(g.busy_mean, '%.0f'))),
  printf('GPU %s; running (>= half its p90 sclk, >= 500 MHz) %.0f%% of the window', g.gpu, 100 * g.active_share)
FROM atom_stage_gpu g JOIN atom_stage_gpu_vs_median v USING (stage)
UNION ALL
SELECT 290 + row_number() OVER (ORDER BY node), 'node GPU (clock/power)', node,
  iif(count(sclk_active) = 0,
    printf('%d GPUs idle all window (no second at >= 500 MHz) · sclk mean %.0f MHz · power %s / %s W · busy %s%%',
      count(*), avg(sclk_mean), _atom_card_num(avg(power_mean), '%.0f'), _atom_card_num(avg(power_cap), '%.0f'),
      _atom_card_num(avg(busy_mean), '%.0f')),
    printf('%d GPUs: sclk %.0f MHz running (lowest GPU %.0f, lowest p10 %s) · power %s / %s W (worst GPU within 3%% of the cap %s%% of the time) · junction %s C (hottest %s) · busy %s%%',
    count(*), avg(sclk_active), min(sclk_active), _atom_card_num(min(sclk_active_p10), '%.0f'),
    _atom_card_num(avg(power_mean), '%.0f'), _atom_card_num(avg(power_cap), '%.0f'), _atom_card_num(100 * max(cap_share), '%.0f'),
    _atom_card_num(avg(junction_mean), '%.0f'), _atom_card_num(max(junction_mean), '%.0f'), _atom_card_num(avg(busy_mean), '%.0f'))),
  'means over the node''s GPUs; each GPU: atom_node_gpu'
FROM atom_node_gpu WHERE sclk_mean IS NOT NULL GROUP BY node
-- GPU active (rocm-smi busy %) per node, with or without the gpuclk sampler
UNION ALL
SELECT 280 + row_number() OVER (ORDER BY node), 'node GPU active', node,
  printf('%d GPUs: active %.2f%% mean (lowest GPU %.2f%%)', count(*), avg(mean), min(mean)),
  'a kernel was running (rocm-smi busy %): includes collective waits, padding rows and draft; proves the host did not '
    || 'leave the GPU idle, not that the time was useful compute'
FROM atom_proc_counter_mean WHERE track GLOB 'gpu* busy % (*)' GROUP BY node
-- producer CPU
UNION ALL
SELECT 300, 'producer CPU', 'node busy cores', printf('%.1f', cores_mean), 'all sampled processes on the node'
FROM atom_node_cpu WHERE node GLOB 'P-*'
UNION ALL
SELECT 301, 'producer CPU', role,
  printf('%.2f cores, >= 0.95 core %.1f%% of the time', cores_mean, 100 * sat_share),
  printf('run queue %s ms/s, %d threads', iif(runq_ms_per_s IS NULL, 'n/a', printf('%.1f', runq_ms_per_s)), threads_max)
FROM (SELECT * FROM atom_proc_cpu WHERE node GLOB 'P-*' AND role GLOB 'EngineCore*' AND role NOT GLOB '*·*'
      ORDER BY cores_mean DESC LIMIT 1)
UNION ALL
SELECT 302, 'producer CPU', 'pd-send processes',
  printf('%d x %.2f cores (mean)', count(*), avg(cores_mean)),
  printf('run queue %s ms/s each, %d threads each', iif(avg(runq_ms_per_s) IS NULL, 'n/a', printf('%.0f', avg(runq_ms_per_s))), max(threads_max))
FROM atom_proc_cpu WHERE node GLOB 'P-*' AND (role GLOB '*pd-send' OR role GLOB 'pd-send*') HAVING count(*) > 0
UNION ALL
SELECT 303, 'producer CPU', 'TP workers',
  printf('%d x %.2f cores (mean)', count(*), avg(cores_mean)),
  printf('run queue %s ms/s each', iif(avg(runq_ms_per_s) IS NULL, 'n/a', printf('%.0f', avg(runq_ms_per_s))))
FROM atom_proc_cpu WHERE node GLOB 'P-*' AND (role GLOB '*TP[0-9]' OR role GLOB 'TP[0-9]*') HAVING count(*) > 0
-- every sampled ATOM process: the collector's, by drain file or title, and the node sampler's
UNION ALL
SELECT 310 + row_number() OVER (ORDER BY cores_mean DESC, process), 'processes (CPU)', process,
  printf('%.2f cores, >= 0.95 core %.1f%% of the time', cores_mean, 100 * sat_share),
  printf('run queue %s ms/s, %d threads', iif(runq_ms_per_s IS NULL, 'n/a', printf('%.1f', runq_ms_per_s)), threads_max)
FROM (SELECT * FROM atom_proc_cpu WHERE process IN (SELECT process FROM atom_process WHERE role != '')
      ORDER BY cores_mean DESC, process LIMIT 20)
-- P->D send
UNION ALL
SELECT 400 + stage, 'P->D send', printf('stage %d', stage),
  printf('queue %s · write %s · notify %s',
    iif(pd_queue_ms IS NULL, 'n/a', printf('%.0f ms', pd_queue_ms)), iif(pd_write_ms IS NULL, 'n/a', printf('%.1f ms', pd_write_ms)),
    iif(pd_notify_ms IS NULL, 'n/a', printf('%.1f ms', pd_notify_ms))),
  printf('%.0f sends/s; ms/send of ok and failed sends', pd_sends_per_s)
FROM atom_pp_stage WHERE pd_sends_per_s IS NOT NULL
UNION ALL  -- without the engine's phases: each stage's sends from the tracepoints, else why not
SELECT 400 + coalesce(stage, 0), 'P->D send', printf('%s stage %s', node, coalesce(stage, '?')),
  printf('queue %s · write %s (tracepoints, mean per send)', _atom_card_num(queue_mean_ms, '%.0f ms'),
    _atom_card_num(write_mean_ms, '%.1f ms')),
  printf('%d sends (%d paired, %d failed); queue = pd.submit -> pd.exec, write = exec -> done less the ready wait, of '
    || 'the ok sends (ROCm/ATOM#4348, atom_pd_send_exact); ', sends, paired, failed)
    || coalesce((SELECT status FROM atom_coverage WHERE family = 'pd-send-phase' AND NOT measured LIMIT 1),
                'atom:pd_send_phase_seconds not in the trace')
FROM atom_tp_pd_send_stage
WHERE NOT EXISTS (SELECT 1 FROM atom_pp_stage WHERE pd_sends_per_s IS NOT NULL)
UNION ALL
SELECT 400, 'P->D send', 'queue / write per send', 'not measured',
  atom_pd_send_unmeasured() || '; '
    || coalesce((SELECT status FROM atom_coverage WHERE family = 'pd-send-phase' AND NOT measured LIMIT 1),
                'atom:pd_send_phase_seconds not in the trace')
    || iif(EXISTS (SELECT 1 FROM atom_pd_xfer WHERE queue_source = 'spans'), '; queue from spans: see pd-send (spans)', '')
WHERE (EXISTS (SELECT 1 FROM atom_process WHERE label = 'scheduler (engine metrics)') OR EXISTS (SELECT 1 FROM atom_pd_xfer))
  AND NOT EXISTS (SELECT 1 FROM atom_pp_stage WHERE pd_sends_per_s IS NOT NULL)
  AND NOT EXISTS (SELECT 1 FROM atom_tp_pd_send_stage)
-- admission: by closed time when the kit recorded it, else stops per pass
UNION ALL
SELECT 500 + row_number() OVER (ORDER BY coalesce(closed_share, -1) DESC, stops_per_s DESC),
  iif(closed_share IS NOT NULL, 'admission gates (closed time)', 'admission stops (per pass)'), gate,
  iif(closed_share IS NOT NULL,
      printf('closed %.1f%% of the time · %s', 100 * closed_share,
        iif(stops_per_s IS NULL, 'stops not measured (no atom:prefill_admission_stops_total)',
            printf('%.1f stops/s (%s%% of stops)', stops_per_s, _atom_card_num(100 * share_of_stops, '%.0f')))),
      printf('%.1f /s (%.0f%% of stops)', stops_per_s, 100 * share_of_stops)),
  iif(gate = 'pp_inflight', 'pipeline full (the in-flight PP steps are all taken): the GPUs are fed, NOT a loss',
    iif(closed_share IS NOT NULL, 'ranked by closed time; gates closed together each count',
      'counted per scheduling pass, NOT closed time'))
FROM atom_admission_gates WHERE coalesce(closed_share, 0) > 0 OR coalesce(stops_per_s, 0) > 0
UNION ALL
SELECT 500, 'admission gates (closed time)', 'gates', 'not measured',
  coalesce((SELECT status FROM atom_coverage WHERE family = 'prefill-admission' AND NOT measured LIMIT 1),
           'not measured: needs atom:prefill_admission_gate_seconds_total (ROCm/ATOM#4369 (open))')
WHERE EXISTS (SELECT 1 FROM atom_process WHERE label = 'scheduler (engine metrics)')
  AND NOT EXISTS (SELECT 1 FROM atom_admission_gates WHERE coalesce(closed_share, 0) > 0 OR coalesce(stops_per_s, 0) > 0)
UNION ALL
SELECT 540, 'deferred free (engine metrics)', 'finished requests still holding blocks',
  group_concat(printf('%s %.1f', leg, mean_held), ' · '), 'mean held, by connector leg (send = P/D send, save = offload)'
FROM (SELECT * FROM atom_deferred_free_legs ORDER BY mean_held DESC) HAVING count(*) > 0
UNION ALL
SELECT 540, 'deferred free (engine metrics)', 'finished requests still holding blocks, by leg', 'not measured',
  coalesce((SELECT status FROM atom_coverage WHERE family = 'deferred-free' AND NOT measured LIMIT 1),
           'not measured: needs atom:requests_deferred_free_seconds_total (ROCm/ATOM#4369 (open))')
    || '; the requests_deferred_free gauge alone: see hand-off hold'
WHERE EXISTS (SELECT 1 FROM atom_process WHERE label = 'scheduler (engine metrics)')
  AND NOT EXISTS (SELECT 1 FROM atom_deferred_free_legs)
-- GC pauses: the engine's GC metrics, then sysprof's gc.gen<N> spans (never summed)
UNION ALL
SELECT 560 + row_number() OVER (ORDER BY share DESC), 'GC pauses (engine metrics)', substr(process, instr(process, ' · ') + 3),
  printf('%.2f%% of wall in GC', 100 * share),
  printf('gen0 %.1f ms/s at %.2f/s · gen1 %.1f ms/s · gen2 %.1f ms/s at %.3f/s',
    coalesce(gen0_ms_per_s, 0), coalesce(gen0_per_s, 0), coalesce(gen1_ms_per_s, 0), coalesce(gen2_ms_per_s, 0), coalesce(gen2_per_s, 0))
FROM (SELECT * FROM atom_gc_pause WHERE source = 'engine metrics' AND share IS NOT NULL ORDER BY share DESC LIMIT 8)
UNION ALL
SELECT 560, 'GC pauses (engine metrics)', 'engine processes', 'not measured',
  coalesce((SELECT status FROM atom_coverage WHERE family = 'gc-pause' AND NOT measured LIMIT 1),
           'not measured: needs atom:gc_pause_seconds (ROCm/ATOM#4369 (open))')
    || iif(EXISTS (SELECT 1 FROM atom_gc_pause WHERE source = 'spans'), '; from spans: see GC pauses (spans)', '')
WHERE EXISTS (SELECT 1 FROM atom_process WHERE label IN ('scheduler (engine metrics)', 'decode engine (engine metrics)'))
  AND NOT EXISTS (SELECT 1 FROM atom_gc_pause WHERE source = 'engine metrics')
UNION ALL
SELECT 570 + row_number() OVER (ORDER BY share DESC), 'GC pauses (spans)', substr(process, instr(process, ' · ') + 3),
  printf('%.2f%% of the window in GC', 100 * share),
  printf('gen0 %.1f ms/s at %.2f/s · gen1 %.1f ms/s · gen2 %.1f ms/s at %.3f/s; gc.gen<N> slices of the armed process '
    || '(the profiling window)', gen0_ms_per_s, gen0_per_s, gen1_ms_per_s, gen2_ms_per_s, gen2_per_s)
FROM (SELECT * FROM atom_gc_pause WHERE source = 'spans' AND share > 0 ORDER BY share DESC LIMIT 8)
-- router routing
UNION ALL
SELECT 580 + row_number() OVER (ORDER BY pool, per_s DESC), 'router', printf('%s / %s', pool, branch),
  printf('%.2f routes/s (%.0f%%)', per_s, 100 * coalesce(share, 0)),
  printf('selected worker active %s; %s prefix match %s',
    iif(worker_active_requests IS NULL, 'n/a', printf('%.1f', worker_active_requests)), pool,
    iif(prefix_match_ratio IS NULL, 'n/a', printf('%.2f', prefix_match_ratio)))
FROM (SELECT * FROM atom_router_routes WHERE per_s > 0 ORDER BY pool, per_s DESC LIMIT 19)
-- router / client health (router.log, aiperf.log, client records, sched csv): per phase, then the
-- event kinds of severity >= 2, then the window's client errors one by one
UNION ALL
SELECT 1480 + CASE phase WHEN 'warm-up' THEN 0 WHEN 'window' THEN 1 WHEN 'client start-up' THEN 2 WHEN 'before window' THEN 3
  ELSE 4 END,
  'router / client health', printf('%s (%d s)', phase, seconds),
  iif(started IS NULL, 'router.log not recorded', printf('%d requests · %d 5xx · %d 4xx', started, c5xx, c4xx))
    || iif(client_errors IS NULL, '', printf(' · %d client errors', client_errors))
    || iif(errors_per_request IS NULL, '', printf(' (%.1e per request)', errors_per_request))
    || iif(attempt_failures IS NULL, '', printf(' · %d failed upstream attempts (%d GoAway, %d re-attempted)', attempt_failures, goaway, retried))
    || iif(coalesce(attempt_failures, 0) = 0, '', printf('; their requests answered 2xx %d, 4xx/5xx %d, no answer %d',
         coalesce(attempts_outcome_2xx, 0), coalesce(attempts_outcome_error, 0),
         attempt_failures - coalesce(attempts_outcome_2xx, 0) - coalesce(attempts_outcome_error, 0))),
  printf('Session failures %s; aiperf ERROR lines %s; event loop late max %s; send delay max %s; run-queue max router / API server / client %s / %s / %s ms (%s burst s); %d flagged seconds%s',
    coalesce(session_failures, 'n/a'), coalesce(aiperf_errors, 'n/a'),
    iif(loop_late_max_ms IS NULL, 'n/a', printf('%.0f ms (%d s >= 350 ms)', loop_late_max_ms, loop_late_seconds)),
    iif(send_delay_max_ms IS NULL, 'n/a', printf('%.0f ms', send_delay_max_ms)),
    iif(router_runq_max_ms IS NULL, 'n/a', printf('%.0f', router_runq_max_ms)), iif(api_runq_max_ms IS NULL, 'n/a', printf('%.0f', api_runq_max_ms)),
    iif(client_runq_max_ms IS NULL, 'n/a', printf('%.0f', client_runq_max_ms)),
    iif(coalesce(router_runq_max_ms, api_runq_max_ms, client_runq_max_ms) IS NULL, 'n/a', burst_seconds), flagged_seconds,
    iif(worst_utc IS NULL, '', printf(', worst %s (%s)', worst_utc, worst_flags)))
FROM atom_router_health_summary
WHERE phase IN ('warm-up', 'window') OR flagged_seconds > 0
UNION ALL
SELECT 1484 + row_number() OVER (ORDER BY sev DESC, n DESC), 'router / client health', printf('%s · %s', phase, kind),
  printf('%d in %d s, %s-%s', n, secs, first_utc, last_utc), detail
FROM (
  SELECT phase, iif(kind GLOB 'aiperf: event loop late *', 'aiperf: event loop late', kind) AS kind,
    max(severity) AS sev, sum(count) AS n, count(DISTINCT ts / 1000000000) AS secs, min(utc) AS first_utc, max(utc) AS last_utc,
    (SELECT substr(e2.detail, 1, 300) FROM atom_router_events e2 WHERE e2.phase = e.phase AND e2.kind = e.kind
     ORDER BY e2.count DESC, e2.ts LIMIT 1) AS detail
  FROM atom_router_events e WHERE severity >= 2
  GROUP BY 1, 2 ORDER BY sev DESC, n DESC LIMIT 10)
UNION ALL
SELECT 1494 + row_number() OVER (ORDER BY ts), 'router / client health', printf('window client error %s', utc),
  request_id, substr(detail, 1, 300)
FROM (SELECT * FROM atom_router_events WHERE phase = 'window' AND kind = 'client: request error' ORDER BY ts LIMIT 4)
UNION ALL
SELECT 1499, 'router / client health', printf('%d more window client errors', count(*) - 4), 'atom_router_events', ''
FROM atom_router_events WHERE phase = 'window' AND kind = 'client: request error' HAVING count(*) > 4
-- findings: router / client (spec S7, P2-10)
UNION ALL
SELECT 16, 'finding', 'router / client errors in the window',
  printf('%d 5xx and %d client errors of %d requests (%.1e per request)', coalesce(c5xx, 0), coalesce(client_errors, 0),
    started, errors_per_request),
  printf('rule: (client records with an error + 5xx without a client record) > %g per request started in the window, '
    || 'or any 5xx (S7); the requests: atom_router_events WHERE phase = ''window''', atom_th('errors_per_request'))
FROM atom_router_health_summary WHERE phase = 'window' AND (c5xx > 0 OR errors_per_request > atom_th('errors_per_request'))
UNION ALL
SELECT 17, 'finding', 'router upstream burst',
  printf('%s %s: %d failed upstream attempts (%s), %d re-attempted; their requests answered 2xx %d, 4xx/5xx %d, no answer %d; '
    || '%d 5xx in the second; %d requests started; run-queue max router / API server / client %s / %s / %s ms',
    utc, phase, coalesce(attempt_failures, 0), coalesce(a.kinds, 'none'), coalesce(retried, 0), coalesce(a.then_2xx, 0),
    coalesce(a.then_error, 0), coalesce(a.n, 0) - coalesce(a.then_2xx, 0) - coalesce(a.then_error, 0), coalesce(c5xx, 0),
    coalesce(started, 0), iif(router_runq_ms IS NULL, 'n/a', printf('%.0f', router_runq_ms)),
    iif(api_runq_ms IS NULL, 'n/a', printf('%.0f', api_runq_ms)), iif(client_runq_ms IS NULL, 'n/a', printf('%.0f', client_runq_ms))),
  printf('rule: a second with a GoAway, a 5xx or >= %g failed upstream attempts, any phase (atom_router_health_second); '
    || 'a failed root warm-up request aborts aiperf, a re-attempted one reaches the client as latency',
    atom_th('router_failed_attempts'))
FROM (SELECT * FROM atom_router_health_second
      WHERE goaway > 0 OR c5xx > 0 OR attempt_failures >= atom_th('router_failed_attempts') ORDER BY ts LIMIT 4) b
LEFT JOIN (SELECT ts, group_concat(substr(kind, 9) || ' ' || attempts, ', ') AS kinds, sum(attempts) AS n,
             sum(outcome_2xx) AS then_2xx, sum(outcome_error) AS then_error
           FROM atom_router_events WHERE attempts > 0 GROUP BY ts) a USING (ts)
UNION ALL
SELECT 17, 'finding', 'router upstream burst', printf('%d more burst seconds, up to %d failed attempts', count(*) - 4, max(attempt_failures)),
  'atom_router_health_second'
FROM atom_router_health_second WHERE goaway > 0 OR c5xx > 0 OR attempt_failures >= atom_th('router_failed_attempts')
HAVING count(*) > 4
UNION ALL
SELECT 18, 'finding', 'router / client waited for a CPU',
  printf('%s: %d seconds past the rule; max router %s / API server %s / client %s ms',
    phase, burst_seconds, iif(router_runq_max_ms IS NULL, 'n/a', printf('%.0f', router_runq_max_ms)), iif(api_runq_max_ms IS NULL, 'n/a', printf('%.0f', api_runq_max_ms)),
    iif(client_runq_max_ms IS NULL, 'n/a', printf('%.0f', client_runq_max_ms))),
  'rule: a second whose largest thread run-queue wait is >= 100 ms in the router or aiperf (not in aiperf''s start-up, '
    || 'before its first request), >= 250 ms in the API server (sched csv)'
FROM atom_router_health_summary WHERE burst_seconds > 0
UNION ALL
SELECT 19, 'finding', 'client stalls',
  printf('%s: event loop late up to %s; send delay max %s', phase,
    iif(loop_late_max_ms IS NULL, 'not measured (no aiperf.log event-loop line)',
        printf('%.0f ms (%d s >= 350 ms)', loop_late_max_ms, coalesce(loop_late_seconds, 0))),
    iif(send_delay_max_ms IS NULL, 'not measured (no credit stamp in the client records)', printf('%.0f ms', send_delay_max_ms))),
  printf('rule: aiperf''s event loop >= 350 ms late or a request sent >= %g s after its credit (aiperf.log, client records)',
    atom_th('client_send_delay_ms') / 1000)
FROM atom_router_health_summary WHERE loop_late_seconds > 0 OR send_delay_max_ms >= atom_th('client_send_delay_ms')
-- decode
UNION ALL
SELECT 600 + row_number() OVER (ORDER BY node), 'decode', node,
  printf('%.1f steps/s · wall %.1f ms · forward %s ms · batch %s', steps_per_s, wall_ms,
    iif(forward_ms IS NULL, 'n/a', printf('%.1f', forward_ms)), iif(batch IS NULL, 'n/a', printf('%.1f', batch))),
  printf('gap <= %s ms (incl. draft/verify GPU); kv %s; P->D transfer %s s; %s',
    iif(gap_ms_upper IS NULL, 'n/a', printf('%.1f', gap_ms_upper)), iif(kv_usage IS NULL, 'n/a', printf('%.2f', kv_usage)),
    iif(pd_transfer_s IS NULL, 'n/a', printf('%.2f', pd_transfer_s)), means)
    || iif(steps_source IS NULL, '', '; steps: ' || steps_source)
FROM atom_decode WHERE steps_per_s IS NOT NULL
-- findings (rules); the validity gate first (ord 9: the cli puts it after the export problems)
UNION ALL
SELECT 9, 'finding', 'GPU queues evicted by KFD: point invalid',
  printf('%s · %s: evicted %.1f%% of the window (%.0f s)%s%s', node, substr(process, instr(process, ' · ') + 3),
    100 * share, evicted_s,
    iif(onset_utc IS NULL, '', printf('; eviction run since %s UTC%s', onset_utc,
      iif(onset_before_window, ' (before the window)', ''))),
    iif(first_minute IS NULL, '', printf('; first minute above %g%%: %d (%s)', 100 * atom_th('kfd_evicted_share'), first_minute, first_minute_utc))),
  printf('rule: a GPU process''s queues evicted > %g%% of the window (atom_health_eviction): its forwards wait for the restore, so the device time, clock and busy rows below do not describe the point',
    100 * atom_th('kfd_evicted_share'))
FROM (SELECT * FROM atom_health_eviction WHERE share > atom_th('kfd_evicted_share') ORDER BY share DESC LIMIT 4)
UNION ALL
SELECT 9, 'finding', 'GPU queues evicted by KFD: point invalid',
  printf('%d more GPU processes evicted > %g%% of the window (up to %.1f%%)', count(*) - 4,
    100 * atom_th('kfd_evicted_share'), 100 * min(share_4th)),
  'atom_health_eviction'
FROM (SELECT share, (SELECT share FROM atom_health_eviction ORDER BY share DESC LIMIT 1 OFFSET 4) AS share_4th
      FROM atom_health_eviction WHERE share > atom_th('kfd_evicted_share')) HAVING count(*) > 4
UNION ALL
SELECT 15, 'finding', 'admission gate closed longest (pp_inflight excluded)',
  printf('%s closed %.0f%% of the time; next %s %.0f%%', gate, 100 * closed_share,
    (SELECT o.gate FROM atom_admission_gates o WHERE o.gate NOT IN (g.gate, 'pp_inflight') ORDER BY o.closed_share DESC LIMIT 1),
    100 * (SELECT max(o.closed_share) FROM atom_admission_gates o WHERE o.gate NOT IN (g.gate, 'pp_inflight'))),
  printf('rule: closed > %g%% of the window (closed time, not stops per pass); pp_inflight = pipeline full, not a loss; '
    || 'the loss per gate in tok/s: python -m hostview verdict', 100 * atom_th('gate_closed_share'))
FROM (SELECT * FROM atom_admission_gates WHERE closed_share IS NOT NULL AND gate != 'pp_inflight'
      ORDER BY closed_share DESC LIMIT 1) g
WHERE closed_share > atom_th('gate_closed_share')
UNION ALL
SELECT 10, 'finding', 'busy is not compute',
  printf('busiest stage %d: busy %.3f = compute %.3f + upstream wait %.3f', stage, busy, compute, upstream_wait),
  'rank stages by compute, not busy'
FROM (SELECT * FROM atom_pp_stage WHERE busy IS NOT NULL ORDER BY busy DESC LIMIT 1)
UNION ALL
SELECT 11, 'finding', 'stage send outlier, host work (spans)',
  printf('stage %d host send share %.2f, other stages <= %.2f', s.stage, s.host_send,
         (SELECT max(host_send) FROM atom_pp_stage o WHERE o.stage != s.stage)),
  printf('rule: > %gx the next highest stage', atom_th('stage_send_outlier'))
FROM (SELECT * FROM atom_pp_stage ORDER BY host_send DESC LIMIT 1) s
WHERE s.host_send > atom_th('stage_send_outlier') * (SELECT max(host_send) FROM atom_pp_stage o WHERE o.stage != s.stage)
  -- engine metrics count the wait for the next stage's ring slot as send: only spans can show host work
  AND EXISTS (SELECT 1 FROM atom_pp_stage_split sp WHERE sp.stage = s.stage AND sp.host > sp.downstream_wait)
UNION ALL
SELECT 12, 'finding', 'head loop saturated',
  printf('head main thread at >= 0.95 core %.0f%% of the time (mean %.2f cores)', 100 * sat_share, cores_mean),
  printf('rule: > %g%% of the window; a single-threaded loop cannot go faster', 100 * atom_th('head_saturated'))
FROM (SELECT * FROM atom_thread_cpu_proc WHERE utid IN (SELECT utid FROM _atom_head_main) ORDER BY cores_mean DESC LIMIT 1)
WHERE sat_share > atom_th('head_saturated')
UNION ALL
SELECT 12, 'finding', 'head process near one core (no thread data)',
  printf('%s at >= 0.95 core %.0f%% of the time (mean %.2f cores)', role, 100 * sat_share, cores_mean),
  printf('rule: > %g%% of the window; whole-process CPU, so the loop thread''s own share is unknown',
    100 * atom_th('head_saturated'))
FROM (SELECT * FROM atom_proc_cpu WHERE node GLOB 'P-*' AND (role GLOB 'EngineCore_PP0*' OR role = 'EngineCore')
      ORDER BY cores_mean DESC LIMIT 1)
WHERE sat_share > atom_th('head_saturated') AND NOT EXISTS (SELECT 1 FROM atom_thread_cpu_proc WHERE utid IN (SELECT utid FROM _atom_head_main))
UNION ALL
SELECT 13, 'finding', 'P->D sends queue longer than they write',
  printf('queue %.0f-%.0f ms vs write %.0f-%.0f ms per send', min(pd_queue_ms), max(pd_queue_ms), min(pd_write_ms), max(pd_write_ms)),
  printf('rule: queue > %gx write', atom_th('pd_send.queue_over_write'))
FROM atom_pp_stage HAVING avg(pd_queue_ms) > atom_th('pd_send.queue_over_write') * avg(pd_write_ms)
UNION ALL
SELECT 14, 'finding', 'pd-send threads wait for a CPU',
  printf('run queue %.0f ms/s per process with %d threads', avg(runq_ms_per_s), max(threads_max)),
  printf('rule: > %g ms/s', atom_th('pdsend_runq_ms'))
FROM atom_proc_cpu WHERE node GLOB 'P-*' AND (role GLOB '*pd-send' OR role GLOB 'pd-send*')
HAVING avg(runq_ms_per_s) > atom_th('pdsend_runq_ms')
-- span targets the hook could not arm (atom_span_targets), a row per role: its process with the most
-- absent; a module never imported is a path the deployment did not run (expected)
UNION ALL
SELECT 690 + row_number() OVER (ORDER BY role), 'span targets (hook)', printf('%s (%d process%s)', role, n, iif(n = 1, '', 'es')),
  printf('%d of %d missing: %d absent from this ATOM build, %d in modules never imported',
    absent + optional + unused + unclassified, targets, absent, unused)
    || iif(optional > 0, printf(', %d absent and flagged opt', optional), '')
    || iif(unclassified > 0, printf(', %d with no cause (an older hook)', unclassified), '')
    || iif(refused > 0, printf(' · %d refused', refused), ''),
  CASE WHEN absent > 0 THEN 'not expected: the catalog does not match this ATOM build, their time stays in the parent span: '
         || absent_names
       WHEN unclassified > 0 THEN 'absent from the build or in a module never imported: ' || unclassified_names
       ELSE 'expected on this ATOM build' END
    || iif(refused > 0, '; refused: ' || refused_names, '')
FROM (
  SELECT *, count(*) OVER (PARTITION BY role) AS n,
    row_number() OVER (PARTITION BY role ORDER BY absent + unclassified DESC, refused DESC, unused DESC) AS rn
  FROM atom_span_targets
) WHERE rn = 1
-- head loop: spans on the main thread (phase level)
UNION ALL
SELECT 700, 'head loop (spans, main thread)', 'covered by spans',
  printf('%.1f%% of the window', 100 * in_spans_share), 'the rest is outside the instrumented loop'
FROM atom_span_coverage WHERE utid IN (SELECT utid FROM _atom_head_main)
UNION ALL
SELECT 700 + row_number() OVER (ORDER BY self_share DESC), 'head loop (spans, main thread)', name,
  printf('self %.1f%% of wall (incl. children %.1f%%)', 100 * self_share, 100 * wall_share),
  printf('%d calls, mean %.2f ms, max %.1f ms%s', calls, mean_ms, max_ms,
         iif(offcpu_share_of_wall IS NULL, '', printf('; off-CPU %.0f%% of its wall', 100 * offcpu_share_of_wall)))
FROM (SELECT * FROM atom_span_ledger WHERE utid IN (SELECT utid FROM _atom_head_main) ORDER BY self_share DESC LIMIT 12)
-- dispatch: on-CPU hot functions and where it waits
UNION ALL
SELECT 800, 'dispatch (main thread samples)', 'time split',
  printf('on-CPU %.0f%% · off-CPU %.0f%% · GC %.1f%% · unreadable %.1f%%',
    100 * sum(iif(function NOT IN ('<off-CPU>', '<GC>', '<stack not readable>'), self_s, 0)) / sum(self_s),
    100 * sum(iif(function = '<off-CPU>', self_s, 0)) / sum(self_s),
    100 * sum(iif(function = '<GC>', self_s, 0)) / sum(self_s),
    100 * sum(iif(function = '<stack not readable>', self_s, 0)) / sum(self_s)),
  printf('%.1f s sampled in dispatch* spans', sum(self_s))
FROM atom_hot_functions WHERE utid IN (SELECT utid FROM _atom_head_main) AND phase GLOB 'dispatch*' HAVING sum(self_s) > 0
UNION ALL
SELECT 800 + row_number() OVER (ORDER BY self_s DESC), 'dispatch (main thread samples)', function,
  printf('self %.1f%% of on-CPU dispatch time', 100 * self_s / (SELECT sum(self_s) FROM atom_hot_functions WHERE utid IN (SELECT utid FROM _atom_head_main) AND phase GLOB 'dispatch*' AND function NOT IN ('<off-CPU>', '<GC>', '<stack not readable>'))),
  printf('in %s', phases)
FROM (
  SELECT function, sum(self_s) AS self_s, group_concat(DISTINCT phase) AS phases FROM atom_hot_functions
  WHERE utid IN (SELECT utid FROM _atom_head_main) AND phase GLOB 'dispatch*' AND self_s > 0 AND function NOT IN ('<off-CPU>', '<GC>', '<stack not readable>')
  GROUP BY function ORDER BY self_s DESC LIMIT 8
)
UNION ALL
SELECT 830 + row_number() OVER (ORDER BY wait_s DESC), 'dispatch (main thread samples)', printf('waiting in %s', waiting_in),
  printf('%.2f s', wait_s), printf('in %s', span)
FROM (SELECT * FROM atom_wait_sites WHERE utid IN (SELECT utid FROM _atom_head_main) AND phase GLOB 'dispatch*' ORDER BY wait_s DESC LIMIT 5)
-- main thread: where it waits (all phases)
UNION ALL
SELECT 870 + row_number() OVER (ORDER BY share_of_thread DESC), 'main thread: where it waits (off-CPU samples)', waiting_in,
  printf('%.1f%% of sampled time', 100 * share_of_thread), printf('mostly in %s (%.1f%%)', top_span, 100 * top_span_share)
FROM (SELECT * FROM atom_wait_summary WHERE utid IN (SELECT utid FROM _atom_head_main) ORDER BY share_of_thread DESC LIMIT 8)
-- whole main thread: hot functions
UNION ALL
SELECT 850 + row_number() OVER (ORDER BY s DESC), 'main thread: on-CPU hot functions (all phases)', function,
  printf('self %.1f%% of sampled time', 100 * s / (SELECT sum(weight) / 1e9 FROM atom_sample WHERE utid IN (SELECT utid FROM _atom_head_main))),
  ''
FROM (SELECT function, sum(self_s) AS s FROM atom_hot_functions WHERE utid IN (SELECT utid FROM _atom_head_main) AND self_s > 0 AND function NOT IN ('<off-CPU>', '<GC>', '<stack not readable>') GROUP BY function ORDER BY s DESC LIMIT 10)
-- thread states and CPU
UNION ALL
SELECT 900 + row_number() OVER (ORDER BY 1 - offcpu_share DESC, sampled_s DESC), 'head threads (samples)', thread,
  printf('running %.0f%% · GC %.1f%% · off-CPU %.0f%% · unreadable %.0f%%', 100 * running_share, 100 * gc_share, 100 * offcpu_share, 100 * unreadable_share),
  printf('%.0f s sampled', sampled_s)
FROM (SELECT * FROM atom_thread_states WHERE role = 'pp_head_engine' ORDER BY 1 - offcpu_share DESC, sampled_s DESC LIMIT 8)
UNION ALL
SELECT 950 + row_number() OVER (ORDER BY cores_mean DESC, real_tid), 'head threads (CPU)', thread,
  printf('%.2f cores', cores_mean), printf('tid %d', real_tid)
FROM (SELECT * FROM atom_thread_cpu_proc WHERE role = 'pp_head_engine' AND cores_mean >= 0.01 ORDER BY cores_mean DESC, real_tid LIMIT 10)
-- every other sampled process's main thread, with or without spans
UNION ALL
SELECT 970 + row_number() OVER (ORDER BY running_share DESC, process), 'main threads (samples)', process,
  printf('running %.0f%% · GC %.1f%% · off-CPU %.0f%% · unreadable %.0f%%', 100 * running_share, 100 * gc_share, 100 * offcpu_share, 100 * unreadable_share),
  printf('%.0f s sampled; busiest on CPU: %s', sampled_s, coalesce((SELECT function FROM atom_hot_functions h WHERE h.utid = x.utid AND function NOT IN ('<off-CPU>', '<GC>', '<stack not readable>') GROUP BY function ORDER BY sum(self_s) DESC LIMIT 1), 'none'))
FROM (SELECT * FROM atom_thread_states WHERE thread = 'MainThread' AND role != 'pp_head_engine' ORDER BY running_share DESC, process LIMIT 20) x
-- head findings
UNION ALL
SELECT 20, 'finding', 'where the head main thread goes',
  group_concat(printf('%s %.0f%%', name, 100 * wall_share), ' · '),
  'depth-1 spans under head.step, share of wall'
FROM (SELECT l.name, l.wall_share FROM atom_span_ledger l
      WHERE l.utid IN (SELECT utid FROM _atom_head_main)
        AND l.name IN (SELECT DISTINCT name FROM atom_span WHERE depth = 1 AND utid IN (SELECT utid FROM _atom_head_main))
      ORDER BY l.wall_share DESC LIMIT 6)
HAVING count(*) > 0
UNION ALL
SELECT 21, 'finding', 'dispatch: busiest on-CPU function',
  printf('%s: %.0f%% of on-CPU dispatch time', function, 100 * s / (SELECT sum(self_s) FROM atom_hot_functions WHERE utid IN (SELECT utid FROM _atom_head_main) AND phase GLOB 'dispatch*' AND function NOT IN ('<off-CPU>', '<GC>', '<stack not readable>'))),
  'from stack samples inside dispatch* spans'
FROM (SELECT function, sum(self_s) AS s FROM atom_hot_functions WHERE utid IN (SELECT utid FROM _atom_head_main) AND phase GLOB 'dispatch*' AND function NOT IN ('<off-CPU>', '<GC>', '<stack not readable>') GROUP BY function ORDER BY s DESC LIMIT 1)
UNION ALL
SELECT 23, 'finding', 'main thread: biggest wait',
  printf('waiting in %s: %.1f%% of sampled time, mostly in %s', waiting_in, 100 * share_of_thread, top_span),
  'off-CPU samples by the function they wait in'
FROM (SELECT * FROM atom_wait_summary WHERE utid IN (SELECT utid FROM _atom_head_main) ORDER BY share_of_thread DESC LIMIT 1)
UNION ALL
SELECT 22, 'finding', 'main thread GC',
  printf('%.1f%% of sampled time in GC', 100 * gc_share), 'tagged by gc.callbacks intervals, not by the frame py-spy would show'
FROM atom_thread_states WHERE utid IN (SELECT utid FROM _atom_head_main) AND gc_share > atom_th('head_main_gc')
-- PP stage loops (spans): one row per loop process of a stage
UNION ALL
SELECT 1000 + row_number() OVER (ORDER BY stage, role = 'model_worker', rank), 'PP stage loops (spans, share of the window)',
  printf('stage %d · %s', stage, substr(process, instr(process, ' · ') + 3)),
  printf('upstream wait %.0f%% · downstream wait %.0f%% · compute wait %.0f%% · other waits %.0f%% · host %.0f%% · idle %.0f%% · GC %.1f%% · outside spans %.0f%%',
    100 * upstream_wait, 100 * downstream_wait, 100 * compute_wait, 100 * other_wait, 100 * (host + step_untracked), 100 * idle, 100 * gc, 100 * outside_spans),
  iif(steps > 0, printf('%d steps, mean %.1f ms, max %.0f ms; ', steps, step_mean_ms, step_max_ms), '')
    || coalesce((SELECT 'top: ' || group_concat(printf('%s %.0f%%', name, 100 * (class_share + host_share)), ' · ')
                 FROM (SELECT * FROM atom_loop_parts lp WHERE lp.utid = sp.utid ORDER BY rn LIMIT 4)), '')
FROM atom_pp_stage_split sp
-- decode loops (spans): a decode EngineCore and its runners
UNION ALL
SELECT 1050 + row_number() OVER (ORDER BY node, role = 'model_worker', rank), 'decode loops (spans, share of the window)',
  printf('%s · %s', node, substr(process, instr(process, ' · ') + 3)),
  printf('upstream wait %.0f%% · compute wait %.0f%% · other waits %.0f%% · host %.0f%% · idle %.0f%% · GC %.1f%% · outside spans %.0f%%',
    100 * upstream_wait, 100 * compute_wait, 100 * other_wait, 100 * (host + step_untracked), 100 * idle, 100 * gc, 100 * outside_spans),
  iif(steps > 0, printf('%d steps, mean %.1f ms, max %.0f ms; ', steps, step_mean_ms, step_max_ms), '')
    || coalesce((SELECT 'top: ' || group_concat(printf('%s %.0f%%', name, 100 * (class_share + host_share)), ' · ')
                 FROM (SELECT * FROM atom_loop_parts lp WHERE lp.utid = ls.utid ORDER BY rn LIMIT 4)), '')
FROM atom_loop_split ls WHERE role = 'engine' OR (role = 'model_worker' AND stage IS NULL)
-- PP stage ranking
UNION ALL
SELECT 1100 + stage, 'PP stages: own host work (not waiting)',
  printf('stage %d%s', stage, CASE WHEN paces THEN ' (paces)' WHEN most_host THEN ' (most host work)' ELSE '' END),
  printf('own work %.0f%% of the window%s · upstream wait %.0f%% · downstream wait %.0f%%',
    100 * own_share, iif(own_ms_per_step IS NULL, '', printf(' (%.1f ms per step)', own_ms_per_step)),
    100 * upstream_wait, 100 * downstream_wait)
    || iif(device_compute IS NULL, '', printf(' · device compute %.0f%%%s', 100 * device_compute,
         iif(device_ms_per_step IS NULL, '', printf(' (%.1f ms per step)', device_ms_per_step)))),
  printf('from %s', substr(process, instr(process, ' · ') + 3))
FROM atom_pp_stage_rank
-- PP stage hot functions and waits (samples of each loop thread)
UNION ALL
SELECT 1200 + row_number() OVER (ORDER BY stage, role = 'model_worker', process), 'PP stage loops: on-CPU hot functions (samples)',
  printf('stage %d · %s', stage, substr(process, instr(process, ' · ') + 3)),
  group_concat(printf('%s %.0f%%', function, 100 * share_of_running), ' · '),
  'self time, share of the loop thread''s on-CPU samples'
FROM (SELECT * FROM atom_pp_stage_hot WHERE rn <= 4 ORDER BY stage, process, rn)
GROUP BY stage, process
UNION ALL
SELECT 1300 + row_number() OVER (ORDER BY stage, role = 'model_worker', process), 'PP stage loops: where they wait (samples)',
  printf('stage %d · %s', stage, substr(process, instr(process, ' · ') + 3)),
  group_concat(printf('%s %.0f%% (in %s)', waiting_in, 100 * share_of_thread, top_span), ' · '),
  'off-CPU samples of the loop thread'
FROM (SELECT * FROM atom_pp_stage_waits WHERE rn <= 3 ORDER BY stage, process, rn)
GROUP BY stage, process
-- pd-send: a send subprocess's or (ATOM main's default) a runner's sends
UNION ALL
SELECT 1400 + 10 * (SELECT count(*) FROM atom_pd_send_summary o WHERE o.stage < x.stage OR (o.stage = x.stage AND o.upid < x.upid)),
  'pd-send (spans)', substr(process, instr(process, ' · ') + 3) || iif(role = 'model_worker', ' (sends in the runner)', ''),
  printf('%.1f sends/s · send %.1f ms (p90 %.1f) · queue wait %s%s · %d workers, %.1f busy',
    sends_per_s, xfer_mean_ms, xfer_p90_ms,
    iif(queue_mean_ms IS NULL, queue_status, printf('%.1f ms (p90 %.1f)', queue_mean_ms, queue_p90_ms)
      || iif(queue_source = 'spans', '', printf(' (%s)', queue_source))),
    iif(write_mean_ms IS NULL, '', printf(' · write %.1f ms (p90 %.1f, tracepoints)', write_mean_ms, write_p90_ms)),
    workers, busy_workers_mean),
  printf('send off-CPU %.0f%% of its wall', 100 * xfer_offcpu_share)
    || iif(queue_source = 'spans' OR queue_source IS NULL, '', '; queue ' || queue_status)
FROM atom_pd_send_summary x
UNION ALL
SELECT 1401 + 10 * (SELECT count(*) FROM atom_pd_send_summary o WHERE o.stage < x.stage OR (o.stage = x.stage AND o.upid < x.upid)),
  'pd-send (spans)', printf('%s: send sub-steps', substr(x.process, instr(x.process, ' · ') + 3)),
  group_concat(printf('%s %.0f%%', x.step, 100 * x.self_share), ' · '),
  'self time, share of the send (pd.xfer) wall'
FROM (SELECT * FROM atom_pd_xfer_steps WHERE rn <= 6 ORDER BY stage, upid, rn) x
GROUP BY x.upid
-- PP / pd-send findings (rules)
UNION ALL
SELECT 30, 'finding',
  CASE pacer WHEN 'host' THEN 'PP stage paced by its host (CPU)' WHEN 'device' THEN 'PP stage paced by its device (GPU)'
             WHEN 'neither' THEN 'PP pipeline not paced by a stage resource'
             ELSE 'PP stage device time is not compute (GPU idle inside the forward)' END,
  printf('stage %d: host own work %.0f%% · device compute %.0f%% of the window%s; next stage %d %.0f%%; most host work: stage %d %.0f%%',
    stage, 100 * own_share, 100 * device_compute,
    iif(pacer IN ('host', 'device', 'neither'), '', printf(' but its GPU active %.0f%%', 100 * gpu_active)),
    next_stage, 100 * next_demand, most_host_stage, 100 * most_host_share),
  CASE pacer WHEN 'host' THEN printf('rule: the busiest stage resource is host own work >= %g%% and >= its device compute: the CPU paces the pipeline', 100 * atom_th('host_paced_own'))
             WHEN 'device' THEN printf('rule: the busiest stage resource is device compute >= %g%%: the GPU, not the CPU, paces the pipeline', 100 * atom_th('device_paced'))
             WHEN 'neither' THEN printf('rule: no stage resource >= %g%% (host own work) or %g%% (device compute) of the window: the feed (head, admission gates) limits the pipeline', 100 * atom_th('host_paced_own'), 100 * atom_th('device_paced'))
             ELSE printf('rule: device compute >= %g%% but its GPU active (rocm-smi busy, else gpuclk running) < %g x that: the forward waits inside (evictions, a sync), it does not compute; not a GPU-paced pipeline', 100 * atom_th('device_paced'), atom_th('busy_vs_device_compute')) END
FROM atom_pp_pacing
UNION ALL
SELECT 30, 'finding', 'most host work per PP stage (host-only, cannot judge pacing)',
  printf('stage %d: own work %.0f%% of the window; next %.0f%%', stage, 100 * own_share,
    (SELECT max(own_share) FROM atom_pp_stage_rank o WHERE o.stage != r.stage) * 100),
  'no device compute for every stage in this trace (engine metrics absent): host spans cannot see device time'
FROM atom_pp_stage_rank r WHERE most_host AND NOT EXISTS (SELECT 1 FROM atom_pp_pacing)
UNION ALL
SELECT 31, 'finding', iif(sp.compute IS NULL, 'PP stage host-heavy (host-only, cannot judge pacing)', 'PP stage host-bound'),
  printf('stage %d · %s: host %.0f%%, waits (idle + upstream + downstream) %.0f%%%s', sp.stage, substr(sp.process, instr(sp.process, ' · ') + 3),
    100 * (sp.host + sp.step_untracked), 100 * (sp.idle + sp.upstream_wait + sp.downstream_wait),
    iif(sp.compute IS NULL, '', printf(', device compute %.0f%%', 100 * sp.compute))),
  printf(iif(sp.compute IS NULL, 'rule: host >= %g%% and waits < %g%% of the window; no device compute in this trace',
      'rule: host >= %g%%, waits < %g%% of the window and device compute below the host share: the CPU, not the GPU, paces it'),
    100 * atom_th('stage_host_bound'), 100 * atom_th('stage_host_bound.waits'))
FROM (SELECT x.*, d.compute FROM atom_pp_stage_split x LEFT JOIN atom_pp_stage d USING (stage)) sp
WHERE sp.role = 'model_worker' AND sp.host + sp.step_untracked >= atom_th('stage_host_bound')
  AND sp.idle + sp.upstream_wait + sp.downstream_wait < atom_th('stage_host_bound.waits')
  AND (sp.compute IS NULL OR sp.compute < sp.host + sp.step_untracked)
UNION ALL
SELECT 32, 'finding', 'head: dispatch (下发) share',
  printf('dispatch* spans %.0f%% of the head main thread (%s)', 100 * (sum(wall_share) - w.wait),
    group_concat(printf('%s %.0f%%', name, 100 * wall_share), ' · '))
    || iif(w.wait > 0, printf('; less %.0f%% waiting inside call_func for the runner''s reply', 100 * w.wait), ''),
  printf('rule: depth-1 dispatch* spans > %g%% of the window, without the reply wait (atom_span_class rule 22)',
    100 * atom_th('head_dispatch'))
FROM atom_span_ledger l,
  (SELECT coalesce(sum(class_share), 0) AS wait FROM atom_loop_parts
   WHERE utid IN (SELECT utid FROM _atom_head_main) AND name = 'dispatch.rpc' AND class = 'compute_wait') w
WHERE l.utid IN (SELECT utid FROM _atom_head_main) AND l.name GLOB 'dispatch*'
  AND l.name IN (SELECT DISTINCT name FROM atom_span WHERE depth = 1 AND utid IN (SELECT utid FROM _atom_head_main))
HAVING sum(wall_share) - w.wait > atom_th('head_dispatch')
UNION ALL
SELECT 33, 'finding', 'stage EngineCore relay is busy',
  printf('stage %d · %s: host %.0f%% of the window', stage, substr(process, instr(process, ' · ') + 3), 100 * (host + step_untracked)),
  printf('rule: a downstream EngineCore (it only relays) > %g%% host', 100 * atom_th('relay_host'))
FROM atom_pp_stage_split WHERE role = 'pp_stage_engine' AND host + step_untracked > atom_th('relay_host')
UNION ALL
SELECT 34, 'finding', 'loop GC',
  printf('%s: GC %.1f%% of the window', substr(process, instr(process, ' · ') + 3), 100 * gc),
  printf('rule: a loop thread > %g%% in GC', 100 * atom_th('loop_gc_share'))
FROM atom_loop_split WHERE gc > atom_th('loop_gc_share')
UNION ALL
SELECT 35, 'finding', 'loop outside spans',
  printf('%s: %.0f%% of the window outside top-level spans', substr(process, instr(process, ' · ') + 3), 100 * outside_spans),
  printf('rule: > %g%%: the catalog misses part of this loop, or the process started / stopped in the window',
    100 * atom_th('loop_outside_spans'))
FROM atom_loop_split WHERE outside_spans > atom_th('loop_outside_spans')
UNION ALL
SELECT 36, 'finding', printf('possible down-clock / power cap on stage %d', stage),
  printf('stage %d (GPU %s): sclk %.0f MHz running = %.0f%% of the median stage''s %.0f MHz; power within 3%% of its %s W cap %s%% of the window%s',
    stage, gpus, sclk_active, 100 * sclk_vs_median, median_sclk_active, _atom_card_num(power_cap, '%.0f'),
    _atom_card_num(100 * cap_share, '%.0f'),
    iif(busy_vs_median < atom_th('stage_busy_vs_median'), printf('; busy %.0f%% vs the median stage''s %.0f%%: idle gaps inside a second lower its sampled clock too', busy_mean, median_busy), '')),
  printf('rule: running sclk < %g%% of the median stage''s, or power within 3%% of the cap > %g%% of the window: the node''s clock, not the kernel path, can make this stage slower',
    100 * atom_th('per_token_vs_reference.sclk'), 100 * atom_th('per_token_vs_reference.cap_share'))
FROM atom_stage_gpu_vs_median
WHERE sclk_vs_median < atom_th('per_token_vs_reference.sclk') OR cap_share > atom_th('per_token_vs_reference.cap_share')
UNION ALL
SELECT 40, 'finding', 'pd-send send dominated by one step',
  printf('%s: %s %.0f%% of the send', substr(process, instr(process, ' · ') + 3), step, 100 * self_share),
  printf('rule: one sub-step > %g%% of the send''s wall (self time)', 100 * atom_th('pdsend_step_share'))
FROM atom_pd_xfer_steps WHERE rn = 1 AND self_share > atom_th('pdsend_step_share') AND step != 'pd.xfer (untimed)'
UNION ALL
SELECT 41, 'finding', 'pd-send sends queue longer than they run',
  printf('%s: queue %.1f ms vs send %.1f ms', substr(process, instr(process, ' · ') + 3), queue_mean_ms, xfer_mean_ms),
  printf('rule: mean queue wait > %gx mean send (listener spans; finding 53 judges the tracepoints'' exact queue)',
    atom_th('pd_send.queue_over_write'))
FROM atom_pd_send_summary WHERE queue_source = 'spans' AND queue_mean_ms > atom_th('pd_send.queue_over_write') * xfer_mean_ms
UNION ALL
SELECT 42, 'finding', 'pd-send send time untimed',
  printf('%s: %.0f%% of the send outside every sub-step', substr(process, instr(process, ' · ') + 3), 100 * self_share),
  printf('rule: > %g%%: a step the catalog does not time', 100 * atom_th('pdsend_untimed'))
FROM atom_pd_xfer_steps WHERE step = 'pd.xfer (untimed)' AND self_share > atom_th('pdsend_untimed')
-- pd-send detail (atom.pdsend_detail): pd.build per stage and minute, its fits, where the send
-- wall goes, stalls, samples inside pd.build and who holds the GIL while it waits
UNION ALL
SELECT 1600 + 10 * coalesce(b.stage, 0) AS ord, 'pd-send detail' AS section,
  printf('%s: pd.build', substr(b.process, instr(b.process, ' · ') + 3)) AS item,
  printf('p50 %.2f · p90 %.2f · p99 %.2f ms a send (%.0f calls) · %.0f%% of the send%s%s',
    b.build_p50_ms, b.build_p90_ms, b.build_p99_ms, b.build_calls_per_send, 100 * b.build_share,
    iif(b.pages_mean IS NULL, '', printf(' · %.0f pages', b.pages_mean)),
    coalesce((SELECT printf(' · %.3f ms + %.3f us %s (R^2 %.2f)', f.a_ms, f.b_us,
        CASE f.x WHEN 'items' THEN 'an item' WHEN 'pages' THEN 'a page' WHEN 'desc' THEN 'a descriptor'
          ELSE 'a dst block' END, f.r2)
      FROM atom_pd_build_fit f WHERE f.grp = b.grp AND f.x IN ('items', 'pages', 'desc', 'dst_blocks')
      ORDER BY round(f.r2, 2) DESC, CASE f.x WHEN 'pages' THEN 0 WHEN 'items' THEN 1 WHEN 'desc' THEN 2 ELSE 3 END
      LIMIT 1), '')) AS value,
  coalesce((SELECT printf('on CPU at most %.0f%%%s: %s%.1f ms a send waiting (GIL, run queue or a block)', 100 * c.build_cpu_max,
      iif(c.build_cpu_fit IS NULL, '', printf(' (fit %.0f%%, R^2 %.2f)', 100 * c.build_cpu_fit, c.fit_r2)),
      iif(c.build_wait_src = 'bound', 'at least ', ''), c.build_wait_ms)
    FROM atom_pd_build_cpu c WHERE c.grp = b.grp), 'no span CPU clock: on-CPU share unknown') AS note
FROM atom_pd_build_minute b WHERE b.minute IS NULL AND b.grp != -1
UNION ALL
SELECT 1690, 'pd-send detail', 'pd.build per minute (all pd-send)',
  group_concat(printf('m%d %.2f/%.2f ms @%.0f/s%s%s', minute, build_p50_ms, build_p90_ms, sends_per_s,
    iif(client_inflight IS NULL, '', printf(' · %.0f in flight', client_inflight)),
    iif(nic_mb_per_request IS NULL, '', printf(' · %.0f MB/req', nic_mb_per_request))), ' · '),
  'p50/p90 a send @ sends/s; client requests in flight and producer NIC MB a request when recorded'
FROM (SELECT * FROM atom_pd_build_minute WHERE grp = -1 AND minute IS NOT NULL ORDER BY minute)
HAVING count(*) > 0
UNION ALL
SELECT 1691, 'pd-send detail', 'pd.build vs its size (all)',
  group_concat(printf('%s: %.3f ms + %.3f us each, R^2 %.2f', x, a_ms, b_us, r2), ' · '),
  printf('best: %s (argument captures; per stage in the pd.build rows); rule: R^2 >= 0.5 and >= 0.1 us a page (1 us an item) = per-element work at Python speed',
    (SELECT f.x || ' ' || f.verdict FROM atom_pd_build_fit f WHERE f.grp = -1 AND f.x IN ('items', 'pages', 'desc', 'dst_blocks')
     ORDER BY f.r2 DESC LIMIT 1))
FROM (SELECT * FROM atom_pd_build_fit WHERE grp = -1 AND x IN ('items', 'pages', 'desc', 'dst_blocks') ORDER BY r2 DESC)
HAVING count(*) > 0
UNION ALL
SELECT 1691, 'pd-send detail', 'pd.build vs its size', 'not recorded',
  'no argument captures on pd.build / pd.xfer (ATOM_SYSPROF_ARGS=0 or a drain from an older hook)'
WHERE NOT EXISTS (SELECT 1 FROM atom_pd_build_fit WHERE x IN ('items', 'pages', 'desc', 'dst_blocks'))
  AND EXISTS (SELECT 1 FROM atom_pd_send_one)
UNION ALL
SELECT 1692, 'pd-send detail', 'pd.build vs what runs beside it (all)',
  group_concat(printf('%s: %+.2f ms each, R^2 %.2f', x, b_ms, r2), ' · '),
  'time-weighted counts over each build; a weak test (the batch schedule moves them together; a count is a poor proxy for the GIL holder): R^2 < 0.2 = no linear relation, read the wait-holders row'
FROM atom_pd_build_fit WHERE grp = -1 AND x IN ('sends in flight', 'others in pd.rdma', 'others in pd.build')
HAVING count(*) > 0
UNION ALL
SELECT 1700 + 10 * coalesce(t.stage, 0), 'pd-send detail',
  printf('%s: send wall', substr(t.process, instr(t.process, ' · ') + 3)),
  printf('on CPU %s · run queue %s · other off-CPU %s (cuda sync %.0f%%)',
    iif(t.cpu_share IS NULL, 'n/a', printf('%.0f%%', 100 * t.cpu_share)),
    iif(t.runq_share IS NULL, 'n/a', printf('%s%.0f%%', iif(t.runq_src GLOB 'process*', '<= ', ''), 100 * t.runq_share)),
    iif(t.other_offcpu_share IS NULL, 'n/a', printf('%.0f%%', 100 * t.other_offcpu_share)), 100 * t.sync_share),
  printf('other off-CPU = %s; %d senders, %.2f busy; cpu: %s; run queue: %s%s; %s',
    coalesce(t.other_offcpu_kind, 'n/a'),
    (SELECT count(*) FROM atom_pd_send_thread_split u WHERE u.grp = t.grp AND u.utid IS NOT NULL), t.busy_share,
    coalesce(t.cpu_src, 'not recorded'), coalesce(t.runq_src, 'not recorded'),
    iif(t.sampled_s > 0, printf('; samples: running %.0f%%, off-CPU %.0f%%, run queue from samples %.0f%% (+-%.0f), most in %s',
      100 * t.sampled_running_share, 100 * t.sampled_offcpu_share, 100 * coalesce(t.runq_from_samples, 0),
      100 * coalesce(t.runq_from_samples_se, 0), coalesce(t.offcpu_top_site, '?')), ''),
    CASE WHEN t.queue_vs_send IS NOT NULL THEN printf('queue wait %.2fx the send wall', t.queue_vs_send)
           || coalesce((SELECT iif(o.queue_source = 'spans', '', ' (' || o.queue_source || ')')
                        FROM atom_pd_send_summary o WHERE o.upid = t.grp), '')
         ELSE 'queue wait ' || coalesce((SELECT o.queue_status FROM atom_pd_send_summary o WHERE o.upid = t.grp),
                                        atom_pd_send_unmeasured()) END)
FROM atom_pd_send_thread_split t WHERE t.utid IS NULL
UNION ALL
SELECT 1789, 'pd-send detail', 'stalls by likely cause',
  group_concat(printf('%s %d (%.1f s)', CASE cause_key WHEN 'landing' THEN 'big transfers ran out of landing credits'
    WHEN 'gc' THEN 'GC pause' WHEN 'big' THEN 'big transfers' WHEN 'staged' THEN 'big transfers, staged path'
    WHEN 'kfd' THEN 'KFD eviction' WHEN 'cold' THEN 'cold path' WHEN 'nic' THEN 'NIC tx drop'
    WHEN 'memory' THEN 'node memory stalls' ELSE 'unexplained' END, n, ms / 1e3), ' · '),
  'events of atom_pd_send_stalls by cause_key, the first rule that holds: a GC pass >= 100 ms in the process of half the stuck sends; KFD evictions on the pd-send or decode nodes; >= 5 s idle before (cold path); big transfers (>= 2 staging slots) staged >= 30% and 2x the window with landing on; big transfers with no landing (staged path); big transfers; NIC tx < half the window; memory stalls on the pd-send or decode nodes; seconds = summed event length'
FROM (SELECT cause_key, count(*) AS n, sum(dur_ms) AS ms FROM atom_pd_send_stalls GROUP BY cause_key ORDER BY ms DESC)
HAVING count(*) > 0
UNION ALL  -- ord 1791-1795 = rank (ms x stuck sends, then time), so no two events tie
SELECT 1790 + s.rn, 'pd-send detail', printf('stall at +%.1f s', s.from_s),
  printf('%.0f ms, %s (%d/%d), %d/%d sender threads stuck, %s %.0f%% of their wall, on CPU %s: %s%s%s; cause: %s%s',
    s.dur_ms, s.scope, s.processes, s.pd_sends, s.threads_stuck, s.sender_threads, s.top_step, 100 * s.top_step_share,
    iif(s.cpu_share IS NULL, 'n/a', printf('%.0f%%', 100 * s.cpu_share)),
    iif(s.queue_max_ms IS NULL, 'queue wait not measured (no queue on these sends: needs ROCm/ATOM#4348 tracepoints)',
      printf('queue max %.0f ms, %d sends queued >= 100 ms', s.queue_max_ms, coalesce(s.queued_100ms, 0))),
    iif(s.idle_before_s >= 5, printf('; first sends after %.0f s idle', s.idle_before_s), ''),
    iif(s.nic_tx_gb_per_s IS NULL, '', printf('; node NIC tx %.2f GB/s (window %.2f)', s.nic_tx_gb_per_s, s.nic_tx_window_gb_per_s)),
    s.cause, iif(s.also IS NULL, '', '; also: ' || s.also)),
  printf('the 5 largest by length x stuck sends, largest first; sends >= 50 ms and >= 5x their process p90, grouped by time; big = >= 2 staging slots (%.0f%% of the stuck sends, %.1f slots a send; the window''s big sends %.1f); staged = slots written page run by page run after a landing credit wait ran out (%d sends); on CPU near 100%% = spinning (busy poll), near 0 = blocked; after >= 5 s idle = a cold path',
    100 * coalesce(s.big_share, 0), coalesce(s.slots_per_send, 0), coalesce(s.window_big_slots_per_send, 0),
    coalesce(s.credit_timeouts, 0))
FROM (SELECT *, row_number() OVER (ORDER BY dur_ms * sends DESC, event) AS rn FROM atom_pd_send_stalls ORDER BY rn LIMIT 5) s
UNION ALL
SELECT 1796, 'pd-send detail', 'pd.build hot functions (all, samples)',
  group_concat(printf('%s %.0f%%%s', function, 100 * self_share, iif(kind = 'loop frame', ' (loop frame)', '')), ' · '),
  printf('%d samples in pd.build; %.0f%% under a comprehension / generator frame', max(build_samples), 100 * max(loop_share_of_build))
FROM (SELECT * FROM atom_pd_build_hot WHERE grp = -1 AND self_s > 0 ORDER BY rn LIMIT 5)
HAVING count(*) > 0
UNION ALL
SELECT 1797, 'pd-send detail', 'while pd.build waits, running (all, samples)',
  group_concat(printf('%s %.0f%%', running_in, 100 * share), ' · '),
  printf('%d off-CPU samples in pd.build; same-pass samples of the process''s other threads', max(waits))
FROM (SELECT * FROM atom_pd_build_blockers WHERE grp = -1 ORDER BY rn LIMIT 4)
HAVING count(*) > 0
UNION ALL
SELECT 1798, 'pd-send detail', 'who holds the GIL while pd.build waits (all, samples)',
  printf('another sender runs Python %.0f%% · another pd.build %.0f%% · only pd.rdma %.0f%% · anything %.0f%%',
    100 * other_send_python, 100 * other_build, 100 * only_rdma, 100 * other_running),
  printf('%d off-CPU samples in pd.build; same-pass samples of the process''s other threads (atom_pd_build_wait_holders)', waits)
FROM atom_pd_build_wait_holders WHERE grp = -1 AND waits > 0
-- pd-send detail findings
UNION ALL
SELECT 43, 'finding', 'pd-send stall: sends stuck together',
  printf('+%.1f s: %.0f ms, %s (%d/%d), %d/%d sender threads, in %s (on CPU %s); %s; likely cause: %s%s', s.from_s,
    s.dur_ms, s.scope, s.processes, s.pd_sends, s.threads_stuck, s.sender_threads, s.top_step,
    iif(s.cpu_share IS NULL, 'n/a', printf('%.0f%%', 100 * s.cpu_share)),
    iif(s.queue_max_ms IS NULL, 'queue wait not measured (no queue on these sends: needs ROCm/ATOM#4348 tracepoints)',
      printf('queue max %.0f ms', s.queue_max_ms)), s.cause,
    iif(s.also IS NULL, '', '; also: ' || s.also)),
  printf('rule: a stall event (atom_pd_send_stalls) that left >= %g sends queued >= 100 ms or stuck every sender thread; cause = the first that holds: a GC pass >= 100 ms in the process of half the stuck sends; KFD evictions on the pd-send or decode nodes; >= 5 s idle before (cold path); big transfers (>= 2 staging slots) staged >= 30%% and 2x the window with landing on; big transfers with no landing (staged path); big transfers; NIC tx < half the window; memory stalls on the pd-send or decode nodes', atom_th('pdsend_stall_queued'))
FROM (SELECT * FROM atom_pd_send_stalls WHERE queued_100ms >= atom_th('pdsend_stall_queued') OR threads_stuck >= sender_threads
      ORDER BY dur_ms * sends DESC LIMIT 3) s
UNION ALL
SELECT 47, 'finding', 'pd-send stalls: big transfers outgrow the landing partition',
  printf('%d of %d stall events (%.1f of %.1f s): bursts of big transfers (%.1f slots a send; the window''s big sends %.1f) staged %.0f%% of their slots at %.1f ms a slot vs %.1f landed (window); the staged slots cost %.0f%% of the stuck wall, the rest is the burst itself',
    count(*), (SELECT count(*) FROM atom_pd_send_stalls), sum(dur_ms) / 1e3,
    (SELECT sum(dur_ms) FROM atom_pd_send_stalls) / 1e3, avg(slots_per_send), max(window_big_slots_per_send),
    100 * avg(staged_share), max(window_rdma_staged_ms), max(window_rdma_landed_ms), 100 * avg(staged_cost_share)),
  printf('rule: >= %g events with cause landing. A PP stage gets pool / PP-size landing slots of each decode rank; a credit wait that runs out (LANDING_CREDIT_WAIT_S) sends the rest of that transfer staged, so a burst on every stage at once lengthens itself. The decode credit round trip is not timed: a small partition and slow credit return are not told apart. Levers (engine, not measured): more landing slots per stage, or a credit retry per slot', atom_th('landing_stall_events'))
FROM atom_pd_send_stalls WHERE cause_key = 'landing'
HAVING count(*) >= atom_th('landing_stall_events')
UNION ALL
SELECT 44, 'finding', 'pd.build waits more than it runs',
  printf('%s: pd.build %.2f ms a send, on CPU at most %.0f%%%s: %s%.1f ms waiting%s', iif(c.grp = -1, 'all pd-send',
    substr(c.process, instr(c.process, ' · ') + 3)), c.build_ms, 100 * c.build_cpu_max,
    iif(c.build_cpu_fit IS NULL, '', printf(' (fit %.0f%%)', 100 * c.build_cpu_fit)),
    iif(c.build_wait_src = 'bound', 'at least ', ''), c.build_wait_ms,
    coalesce((SELECT printf('; a GIL wait: %.0f%% of it while another sender of this process runs Python (atom_pd_build_wait_holders)',
      100 * h.other_send_python) FROM atom_pd_build_wait_holders h WHERE h.grp = -1 AND h.waits > 0), '')),
  printf('rule: span CPU clocks bound pd.build''s on-CPU share < %g%% (atom_pd_build_cpu); making it cheaper saves at least its own CPU, and under load also part of the others'' wait',
    100 * atom_th('pd_build_cpu'))
FROM atom_pd_build_cpu c WHERE c.grp = -1 AND c.build_cpu_max < atom_th('pd_build_cpu')
UNION ALL
SELECT 45, 'finding', 'pd.build: per-element Python work',
  printf('%s: %.3f us %s over %.0f a send (R^2 %.2f) = %.0f%% of its %.2f ms', iif(grp = -1, 'all pd-send',
    substr(process, instr(process, ' · ') + 3)), b_us, CASE x WHEN 'items' THEN 'an item' WHEN 'pages' THEN 'a page'
      WHEN 'desc' THEN 'a descriptor' ELSE 'a dst block' END, x_mean, r2, 100 * scaling_share, y_mean_ms),
  'rule: atom_pd_build_fit verdict per-element work at Python speed (R^2 >= 0.5, >= 0.1 us a page, 1 us an item)'
FROM (SELECT * FROM atom_pd_build_fit WHERE x IN ('items', 'pages', 'desc', 'dst_blocks')
      AND verdict = 'per-element work at Python speed' ORDER BY grp = -1 DESC, r2 DESC LIMIT 1)
UNION ALL
SELECT 46, 'finding', 'pd-send senders wait for a CPU',
  printf('%s: run queue %.0f%% of the send wall', substr(process, instr(process, ' · ') + 3), 100 * runq_share),
  printf('rule: the senders'' thread run-queue counters > %g%% of their send wall (atom_pd_send_thread_split)',
    100 * atom_th('pdsend_runq_share'))
FROM atom_pd_send_thread_split WHERE utid IS NULL AND runq_src = 'thread counter' AND runq_share > atom_th('pdsend_runq_share')
-- AgentX handoff (atom.agentx): the P/D hand-off loop over the window (ratios of
-- window means) and the collapse detector (rules in atom_agentx_rule)
UNION ALL
SELECT 50, 'finding', 'AgentX hand-off collapse',
  printf('from minute %d for %d min%s: decode prefix hit %.2f, worst-stage pd-send queue %.1f s, in-flight %.0f (C%.0f)',
    c.start_minute, c.run_minutes, iif(c.to_window_end, ' (never recovered)', ''),
    (SELECT avg(d_hit) FROM atom_agentx_collapse_minute WHERE wrong_way),
    (SELECT avg(pd_queue_ms_max) FROM atom_agentx_collapse_minute WHERE wrong_way) / 1000.0,
    (SELECT avg(inflight) FROM atom_agentx_collapse_minute WHERE wrong_way), r.conc),
  printf('rule: >= %d consecutive minutes with in-flight >= %.2f x C, decode prefix hit < %.1f and the worst pd-send queue >= max(%.0f ms, %.0f x write); chain: %s',
    r.run_min, r.inflight_of_conc, r.hit_floor, r.queue_ms, r.queue_x_write,
    (SELECT group_concat(printf('%s +%.0f s', signal, offset_s), ' -> ') FROM (SELECT * FROM atom_agentx_chain ORDER BY first_s, signal)))
FROM atom_agentx_collapse c, atom_agentx_rule r
UNION ALL
SELECT 1500, 'AgentX handoff', 'collapse detector',
  CASE WHEN c.start_minute IS NOT NULL
    THEN printf('collapse from minute %d (%d of %d minutes wrong way%s)', c.start_minute, c.minutes_in_collapse, c.window_minutes,
      iif(c.to_window_end, ', to the window end', ''))
    WHEN st.state = 'not judged' THEN 'not judged: ' || st.why
    WHEN EXISTS (SELECT 1 FROM atom_agentx_chain) THEN printf('no collapse; transient at minute %d recovered',
      (SELECT anchor_minute FROM atom_agentx_chain LIMIT 1))
    ELSE 'no collapse' END
    || iif(st.state != 'not judged' AND st.minutes_not_judged > 0,
           printf(' (%d of %d minutes not judged: a leg missing there)', st.minutes_not_judged, st.minutes), ''),
  printf('rule: >= %d consecutive minutes of in-flight >= %.2f x C%.0f, decode prefix hit < %.1f, worst pd-send queue >= max(%.0f ms, %.0f x write), each leg measured; per minute: atom_agentx_collapse_minute',
    r.run_min, r.inflight_of_conc, r.conc, r.hit_floor, r.queue_ms, r.queue_x_write)
FROM atom_agentx_collapse_status st, atom_agentx_rule r LEFT JOIN atom_agentx_collapse c
WHERE EXISTS (SELECT 1 FROM atom_process WHERE node GLOB 'P-*') AND EXISTS (SELECT 1 FROM atom_process WHERE node GLOB 'D[0-9]*-*')
UNION ALL
SELECT 1500, 'AgentX handoff', 'collapse detector', 'not applicable', 'not applicable: aggregated server: no P/D hand-off'
WHERE EXISTS (SELECT 1 FROM atom_process WHERE node GLOB 'S[0-9]*-*')
  AND NOT EXISTS (SELECT 1 FROM atom_process WHERE node GLOB 'P-*')
UNION ALL
SELECT 1501, 'AgentX handoff', printf('chain (%s at minute %d)', (SELECT anchor FROM atom_agentx_chain LIMIT 1), (SELECT anchor_minute FROM atom_agentx_chain LIMIT 1)),
  group_concat(printf('%s +%.0f s', signal, offset_s), ' -> '),
  'first 10 s bin each signal stays past its threshold (atom_agentx_chain.rule); scrape signals lag client ones by <= 10 s'
    || coalesce('; not measured (never fired is not shown for these): '
                || (SELECT group_concat(signal, ', ') FROM atom_agentx_chain_unmeasured), '')
FROM (SELECT * FROM atom_agentx_chain ORDER BY first_s, signal) HAVING count(*) > 0
UNION ALL
SELECT 1502, 'AgentX handoff', 'in-flight / mean latency', printf('%.0f / %.1f s', inflight, latency_mean_s),
  printf('client requests in service (time-weighted); Little: %.2f req/s x %.1f s = %.0f; TTFT mean %.1f s', finished_per_s, latency_mean_s,
    inflight_little, ttft_mean_s)
FROM atom_agentx_summary WHERE inflight IS NOT NULL
UNION ALL
SELECT 1503, 'AgentX handoff', 'decode prefix hit', printf('%.2f', s.d_hit),
  printf('prefix-cached / prompt tokens over the decodes%s', iif(x.retention_s IS NULL, '; decode LRU retention not in the trace (no [Cache Pool] lines)',
    printf('; LRU retention %.1f s (min node %s s) vs follow-up decode gap (think + TTFT) %s',
      x.retention_s, _atom_card_num(s.d_retention_min_s, '%.1f'),
      iif(x.decode_gap_p50_s IS NULL, 'not measured (no follow-up turn paired)',
          printf('p50 %.1f s: %s%% of follow-ups land after eviction', x.decode_gap_p50_s,
                 _atom_card_num(100 * x.gaps_over_retention, '%.0f'))))))
FROM atom_agentx_summary s, atom_agentx_session x WHERE s.d_hit IS NOT NULL
UNION ALL
SELECT 1504, 'AgentX handoff', 'P->D bytes per request', printf('%.2f GB', pd_gb_per_req),
  iif(pd_new_ktok_per_req IS NULL, '', printf('%.1fK prompt tokens per request the decodes did not hold; ', pd_new_ktok_per_req))
    || printf('GB = the decodes'' NIC rx / requests finished in the window, '
    || 'incl. Store puts into segments the decodes host (not separable); decode rx %s GB/s, tx %s GB/s, producer tx %s GB/s',
    _atom_card_num(d_rx_gbs, '%.1f'), _atom_card_num(d_tx_gbs, '%.1f'), _atom_card_num(p_tx_gbs, '%.1f'))
FROM atom_agentx_summary WHERE pd_gb_per_req IS NOT NULL
UNION ALL
SELECT 1504, 'AgentX handoff', 'P->D bytes per request', 'not applicable',
  printf('not applicable: aggregated server: no P/D hand-off; the servers'' NIC rx %s GB/s, tx %s GB/s',
    _atom_card_num(d_rx_gbs, '%.1f'), _atom_card_num(d_tx_gbs, '%.1f'))
FROM atom_agentx_summary WHERE d_rx_gbs IS NOT NULL
  AND EXISTS (SELECT 1 FROM atom_process WHERE node GLOB 'S[0-9]*-*')
  AND NOT EXISTS (SELECT 1 FROM atom_process WHERE node GLOB 'P-*')
UNION ALL
SELECT 1505, 'AgentX handoff', 'pd-send stage 0 utilization / queue',
  printf('%.2f / %s ms (write %s ms)', pd0_util, _atom_card_num(pd0_queue_ms, '%.0f'), _atom_card_num(pd0_write_ms, '%.0f')),
  printf('worst stage %s: queue %s ms; utilization = (lookup + write + notify) s/s / (%d workers x the stage''s sender '
    || 'pools: one per tp_rank x dp_rank series, else one), worst stage %.2f',
    coalesce(pd_queue_stage, 'n/a'), _atom_card_num(pd_queue_ms_max, '%.0f'), atom_agentx_pd_send_workers(), pd_util_max)
FROM atom_agentx_summary WHERE pd0_util IS NOT NULL
UNION ALL
SELECT 1505, 'AgentX handoff', 'pd-send stage 0 utilization / queue', 'not measured',
  coalesce((SELECT status FROM atom_coverage WHERE family = 'pd-send-phase' AND NOT measured LIMIT 1),
           'not measured: needs atom:pd_send_phase_seconds (ROCm/ATOM#4369 (open))')
FROM atom_agentx_summary WHERE pd0_util IS NULL AND p_computed_tok_s IS NOT NULL
UNION ALL
SELECT 1506, 'AgentX handoff', 'producer KV held by finished requests',
  printf('%.0f%% of blocks · kv_blocks gate closed %s', 100 * p_kv_held_share,
    iif(gate_kv_blocks IS NULL, 'not measured (M-PR: atom:prefill_admission_gate_seconds_total)',
        printf('%.1f%%', 100 * gate_kv_blocks))),
  printf('deferred-free requests %s%s; pp_inflight gate closed %s',
    iif(p_deferred_free IS NULL, 'not measured', printf('%.1f', p_deferred_free)),
    iif(p_held_send IS NULL, '; send leg not measured (M-PR: atom:requests_deferred_free_seconds_total)',
        printf(' (send leg %.1f)', p_held_send)),
    iif(gate_pp_inflight IS NULL, 'not measured', printf('%.0f%%', 100 * gate_pp_inflight)))
FROM atom_agentx_summary WHERE p_kv_held_share IS NOT NULL
UNION ALL
SELECT 1507, 'AgentX handoff', 'producer computed tok/s', printf('%,d', CAST(round(p_computed_tok_s) AS INT)),
  printf('prompt hit HBM %s · Store %s; producer queue %s; %s',
    iif(p_hbm_share IS NULL, 'not measured', printf('%.1f%%', 100 * p_hbm_share)),
    iif(p_store_share IS NULL, 'not measured (no atom:prefix_cache_offload_tokens: no Store, or not exported)',
        printf('%.1f%%', 100 * p_store_share)),
    iif(p_queue_s IS NULL, 'not measured', printf('%.1f s', p_queue_s)),
    iif(p_starved IS NULL, 'starved not measured (M-PR pp-stage: atom:pp_stage_seconds_total)',
        printf('starved %.2f (the busiest stage not computing)', p_starved)))
FROM atom_agentx_summary WHERE p_computed_tok_s IS NOT NULL
UNION ALL
SELECT 1508, 'AgentX handoff', 'result tok/s/GPU', printf('%,d', CAST(round(tok_s_gpu) AS INT)),
  'AIPerf records (InferenceX method)'
FROM atom_agentx_summary WHERE tok_s_gpu IS NOT NULL
UNION ALL
SELECT 1509, 'AgentX handoff', 'decode seats',
  printf('running %.0f + waiting for KV %s · KV transfer %s', d_running,
    iif(d_waiting_kv IS NULL, 'not measured (no atom:scheduler_requests{state=waiting_kv})', printf('%.0f', d_waiting_kv)),
    iif(d_xfer_s IS NULL, 'not measured (no atom:pd_kv_transfer_seconds)', printf('%.1f s', d_xfer_s))),
  'summed over the decodes; per node and minute: atom_agentx_decode_minute'
FROM atom_agentx_summary WHERE d_running IS NOT NULL
UNION ALL
SELECT 1510, 'AgentX handoff', 'sessions',
  printf('%d follow-up turns of %d requests · think p50 %.1f s (p90 %.0f) · decode gap p50 %.1f s (p90 %.0f)',
    follow_ups, requests, think_p50_s, think_p90_s, decode_gap_p50_s, decode_gap_p90_s),
  'follow-up = turn k-1 ended before turn k started; decode gap = think + TTFT; by gap: atom_agentx_gap_buckets'
FROM atom_agentx_session WHERE follow_ups > 0
UNION ALL
SELECT 1511, 'AgentX handoff', 'router', printf('%.0f%% of decode routes relocated', 100 * r_relocate_share),
  'a relocated turn lands on a decode without its prefix'
FROM atom_agentx_summary WHERE r_relocate_share IS NOT NULL
UNION ALL
SELECT 1520 + row_number() OVER (ORDER BY gap_ms DESC), 'AgentX handoff', printf('slow decode node %s', node),
  printf('+%.1f ms per step vs the fastest node at equal batch', gap_ms),
  printf('%d batch bands of 16 rows (%d-%d), %d 10 s bins; rule: >= 3 ms; per band: atom_agentx_decode_bands', bands, band_from, band_to, bins)
FROM atom_agentx_decode_node_gap WHERE gap_ms >= 3
-- tracepoints (atom.tp, the engine's notes; atom.tp_summary): per request, per send, per PP
-- pass over the window. Every row reads a tp table, so none shows on a trace without notes.
UNION ALL
SELECT 1540, 'request chain (tracepoints)', 'chains in the window',
  iif(chains > 0, printf('%d whole, %d complete (%.0f%%)', chains, complete, 100 * complete_share), 'no whole chain')
    || iif(unplaced > 0, printf(' · %d unplaced', unplaced), ''),
  'atom_req_chain; whole = P arrive and D first token both in the window; the segments read the complete ones'
    || iif(readmitted > 0, printf(' except the %d re-admitted on D (their sends and landing mix two admissions)', readmitted), '')
    || iif(missing IS NULL, '', '; whole, not complete, missing: ' || missing)
    || iif(unplaced > 0, '; unplaced = no P arrive or D first token, only counted: cut at the notes'' edge (export-run '
      || 'keeps them 2 s past its cut), lost, or no pd.handoff (chunked / early handoff); missing: ' || unplaced_missing, '')
FROM atom_tp_chain_cover
UNION ALL
SELECT 1540 + seg_ord, 'request chain (tracepoints)',
  iif(segment = 'decode queue', 'decode queue (inside pd wait)', segment),
  printf('p50 %.1f · p90 %.1f · mean %.1f ms · %.0f%% of the mean e2e', p50_ms, p90_ms, mean_ms, 100 * share_of_e2e),
  CASE segment
    WHEN 'producer queue' THEN 'P: Scheduler.extend -> admit'
    WHEN 'prefill' THEN 'P: admit -> the prefill''s token (its PP passes, Store loads)'
    WHEN 'pd wait' THEN 'P''s token -> the critical stage''s pd.submit: handoff, router, D admission (P clock)'
    WHEN 'send queue' THEN 'the critical send (the last one done): pd.submit -> pd.exec'
    WHEN 'send ready wait' THEN 'the critical send waits for its stage''s READY'
    WHEN 'send write' THEN 'the critical send: build, staging, RDMA, completion'
    WHEN 'notify landing' THEN 'last pd.done -> D takes the KV (notifier, network, D poll, seat wait); carries the P-D clock error'
    WHEN 'first decode' THEN 'D: KV landed -> first token'
    WHEN 'e2e' THEN coalesce((SELECT printf('P arrive -> D first token; client TTFT p50 %.1f · p90 %.1f · mean %.1f ms over %d '
        || 'requests sent and answered in the window: API ingress, router and D''s response path are outside e2e',
        1e3 * p50_s, 1e3 * p90_s, 1e3 * mean_s, requests) FROM atom_tp_client_ttft),
      'P arrive -> D first token; no client request was sent and answered in the window')
    ELSE 'D: arrive -> receive (D clock)' END
FROM atom_tp_chain_split
UNION ALL
SELECT 1550 + row_number() OVER (ORDER BY node), 'decode prefix hit per request (tracepoints)', node,
  printf('%d landed · hit < 0.5: %d (%.0f%%) · warm on P, missed here: %d (%.0f%%) · token hit %s', requests, low_hit,
    100 * low_hit_share, missed, 100 * missed_share, iif(hit_share_tok IS NULL, 'n/a', printf('%.2f', hit_share_tok))),
  printf('hit = this decode''s own prefix hit at landing; missed = P hit >= 0.5 and this decode >= 0.25 less (%d with P''s hit); '
    || 'per minute: atom_route_miss', with_p)
FROM atom_tp_route_node
UNION ALL
SELECT 1560 + coalesce(stage, 9), 'P->D send exact (tracepoints)', printf('%s stage %s', node, coalesce(stage, '?')),
  iif(paired = 0, 'no send paired',
    printf('queue p50 %.1f · p90 %.1f ms · write p50 %s · p90 %s ms · ready wait mean %s ms', queue_p50_ms, queue_p90_ms,
      iif(write_p50_ms IS NULL, 'n/a', printf('%.1f', write_p50_ms)), iif(write_p90_ms IS NULL, 'n/a', printf('%.1f', write_p90_ms)),
      iif(ready_wait_mean_ms IS NULL, 'n/a', printf('%.1f', ready_wait_mean_ms)))),
  printf('%d sends (%d paired, %d failed), %.1f dst blocks each; queue = pd.submit -> pd.exec, write = exec -> done minus the '
    || 'ready wait, of the ok sends (atom_pd_send_exact); the engine metrics'' means: P->D send', sends, paired, failed, blocks_mean)
FROM atom_tp_pd_send_stage
UNION ALL
SELECT 1570, 'PP pass (tracepoints)', printf('%s passes', node),
  printf('%d · head send -> last stage done p50 %s · p90 %s ms', passes,
    iif(pass_p50_ms IS NULL, 'n/a', printf('%.1f', pass_p50_ms)), iif(pass_p90_ms IS NULL, 'n/a', printf('%.1f', pass_p90_ms))),
  'atom_pp_pass: a pass by its metadata batch seq; a stage on another node than the head has none'
FROM atom_tp_pp_node
UNION ALL
SELECT 1571 + coalesce(stage, 0), 'PP pass (tracepoints)', printf('%s stage %s', node, coalesce(stage, '?')),
  printf('forward p50 %s · p90 %s ms · meta wait p50 %s · p90 %s ms · transit p50 %s ms',
    iif(fwd_p50_ms IS NULL, 'n/a', printf('%.1f', fwd_p50_ms)), iif(fwd_p90_ms IS NULL, 'n/a', printf('%.1f', fwd_p90_ms)),
    iif(meta_wait_p50_ms IS NULL, 'n/a', printf('%.1f', meta_wait_p50_ms)),
    iif(meta_wait_p90_ms IS NULL, 'n/a', printf('%.1f', meta_wait_p90_ms)),
    iif(transit_p50_ms IS NULL, 'n/a', printf('%.2f', transit_p50_ms))),
  printf('%d passes; forward = recv -> done (upstream wait + compute + launch), upstream recv mean %s ms of it; meta wait = '
    || 'previous done -> recv (the head''s next metadata: head dispatch, not the PP bubble)', passes,
    iif(upstream_recv_mean_ms IS NULL, 'n/a', printf('%.1f', upstream_recv_mean_ms)))
FROM atom_tp_pp_stage
-- tracepoint findings
UNION ALL
SELECT 51, 'finding', 'TTFT: one segment dominates (tracepoints)',
  printf('%s: %.0f%% of the mean P arrive -> D first token (mean %.1f of %.1f ms; p50 %.1f · p90 %.1f ms) over %d complete chains',
    s.segment, 100 * s.share_of_e2e, s.mean_ms, e.mean_ms, s.p50_ms, s.p90_ms, s.chains),
  printf('rule: one segment''s mean >= %g%% of the mean e2e over >= %g complete chains (atom_req_chain), prefill (the expected '
    || 'work) left out; e2e leaves out API ingress, router and D''s response path', 100 * atom_th('ttft_segment_share'),
    atom_th('ttft_segment_share.chains'))
    || iif(s.segment = 'notify landing', '; notify landing also holds the P-D clock error (a p50 below 0 = skew, not time)', '')
FROM atom_tp_chain_split s JOIN atom_tp_chain_split e ON e.segment = 'e2e'
WHERE s.seg_ord <= 8 AND s.segment != 'prefill' AND s.share_of_e2e >= atom_th('ttft_segment_share')
  AND s.chains >= atom_th('ttft_segment_share.chains')
UNION ALL
SELECT 52, 'finding', 'decode missed warm prefixes (tracepoints)',
  printf('%s: %d of %d landed requests (%.0f%%) were warm on P (hit >= 0.5) but held >= 0.25 less here; hit < 0.5 on %.0f%%',
    node, missed, requests, 100 * missed_share, 100 * low_hit_share),
  printf('rule: missed > %g%% of a decode''s landed requests, >= %g landed (atom_route_miss): routed where the prefix was not held, '
    || 'or evicted before the turn came back', 100 * atom_th('route_miss_share'), atom_th('route_miss_share.requests'))
FROM atom_tp_route_node WHERE requests >= atom_th('route_miss_share.requests') AND missed_share > atom_th('route_miss_share')
UNION ALL
SELECT 53, 'finding', 'P->D sends queue longer than they write (tracepoints, exact)',
  printf('%s stage %s: queue p50 %.1f ms vs write p50 %.1f ms (p90 %.1f vs %.1f) over %d paired sends, %d failed', node,
    coalesce(stage, '?'), queue_p50_ms, write_p50_ms, queue_p90_ms, write_p90_ms, paired, failed),
  printf('rule: exact queue p50 > %gx write p50 (of the ok sends), >= %g paired sends (atom_pd_send_exact); finding 13 reads '
    || 'the engine metrics'' means', atom_th('pd_send.queue_over_write'), atom_th('pd_send.paired'))
FROM atom_tp_pd_send_stage
WHERE paired >= atom_th('pd_send.paired') AND queue_p50_ms > atom_th('pd_send.queue_over_write') * write_p50_ms
-- capacity (atom.capacity): A, the binding stage's 30 s pass-time fit, the closed loop (ord 1800-1819)
UNION ALL
SELECT ord, section, item, value, note FROM atom_capacity_card
-- sessions (atom.sessions): the window's turns paired into sessions, avoidable prefill (ord 1820)
UNION ALL
SELECT 1820, 'sessions', 'avoidable prefill',
  CASE WHEN cached_n = 0 THEN 'not measured'
       WHEN followups > 0 AND paired = 0 THEN 'not measured'
       ELSE printf('%.1f%% of computed (big prefix losses %.1f%%, draft window rebuild %.1f%%); %d turns lost >= %,d tokens',
         100 * avoidable_share, 100 * big_share, 100 * rebuild_share, big_n, (SELECT big_loss_tok FROM atom_sess_param)) END,
  CASE WHEN cached_n = 0 THEN 'the AIPerf records carry no usage_prompt_cache_read_tokens: computed prompt tokens unknown; '
       WHEN followups > 0 AND paired = 0 THEN printf('none of the %d follow-up turns paired with its previous turn; ', followups)
       ELSE '' END
    || printf('pairing by %s (%s), %,d window requests', pairing,
      iif(match_rate IS NULL, 'no follow-up turns', printf('match %.1f%%', 100 * match_rate)), requests)
    || iif(computed_per_req IS NULL, '', printf(', %,d computed tok/request', CAST(round(computed_per_req) AS INT)))
    || iif(pairing = 'instance', '', '; no session ids on the request slices: replays of one conversation pair with each '
      || 'other (re-import, or python -m hostview sessions TRACE reads the records)')
FROM atom_sess_summary
UNION ALL
SELECT 1820, 'sessions', 'avoidable prefill', 'not measured',
  iif(EXISTS (SELECT 1 FROM atom_sess_window), 'no client request with a prompt started in the window (no request slices)',
      'no profiling window in the trace')
WHERE NOT EXISTS (SELECT 1 FROM atom_sess_summary)
-- Store load (atom.storeload): per request from the importer's summary of the Store's load log, the load
-- threads from samples, the head's dispatch from spans (ord 1830-1859)
UNION ALL
SELECT 1830 + ord, 'Store load', item,
  CASE unit WHEN 'ms' THEN printf('%.0f ms', value) WHEN 'share' THEN printf('%.1f%%', 100 * value)
    WHEN 'share of busy' THEN printf('%.1f%% of busy', 100 * value) WHEN 'threads' THEN printf('%.2f threads', value)
    ELSE printf('%.2f', value) END,
  coalesce(note, '')
FROM atom_storeload_summary WHERE value IS NOT NULL
UNION ALL
SELECT 1855 + row_number() OVER (ORDER BY part), 'Store load', part, 'not measured', coalesce(reason, '')
FROM atom_storeload_status
WHERE status != 'measured'
-- hand-off hold (atom.hold): both definitions per producer process, the gauge's read phase, the steps per node,
-- what is not measured (ord 2000 + 3 x process + definition; 2100 + 100 x node + the split's ord; then status)
UNION ALL
SELECT 2000 + 3 * (dense_rank() OVER (ORDER BY process) - 1)
    + CASE definition WHEN 'leg request-seconds, all legs' THEN 0 WHEN 'leg request-seconds, P->D send legs' THEN 1 ELSE 2 END,
  'hand-off hold',
  iif((SELECT count(DISTINCT process) FROM atom_hold_metrics) > 1, substr(process, 1, instr(process, ' · ') - 1) || ': ', '')
    || 'held per finished request: ' || definition || iif(definition = 'leg request-seconds, all legs', ' (primary)', '')
    || iif(definition = 'Little on the gauge', ' (biased high)', ''),
  printf('%.0f ms (%.1f held / %.2f finished per s)', hold_ms, held_requests, finished_per_s),
  window || ': ' || note
    || iif(definition = 'Little on the gauge', '; read at each metrics push at the top of the head loop, mostly right after '
      || 'a pass''s collect added its finished requests and before their frees', '')
FROM atom_hold_metrics
WHERE definition != 'gauge - all legs' AND window = iif(EXISTS (SELECT 1 FROM atom_hold_metrics WHERE window = 'full window'),
  'full window', 'profiling window')
UNION ALL
SELECT 2040, 'hand-off hold', 'gauge read phase (spans)',
  printf('%.0f%% of %d metrics pushes within 20 ms of a collect vs %.0f%% of random instants', 100 * push_within_20ms, pushes,
    100 * random_within_20ms),
  printf('a push %.0f ms after the last collect on average vs %.0f ms at random', push_since_collect_ms, random_since_collect_ms)
FROM atom_hold_gauge_phase WHERE pushes > 0
UNION ALL
SELECT 2041, 'hand-off hold', 'report path', group_concat(node || ': ' || path, ', '), group_concat(note, '; ')
FROM atom_hold_path HAVING count(*) > 0
UNION ALL
SELECT 2100 + 100 * coalesce(n.k - 1, 0) + x.ord, 'hand-off hold',
  iif(x.node IS NULL OR (SELECT count(DISTINCT node) FROM atom_hold_split) < 2, '', x.node || ': ') || trim(x.part),
  iif(x.ms IS NULL, 'not measured', printf('%.0f ms', x.ms)),
  x.source || coalesce('; ' || x.note, '')
FROM atom_hold_split x LEFT JOIN (SELECT node, row_number() OVER (ORDER BY node) AS k
  FROM (SELECT DISTINCT node FROM atom_hold_split WHERE node IS NOT NULL)) n USING (node)
WHERE x.ord >= 10 AND (x.ms IS NOT NULL OR x.note GLOB 'not measured*')
UNION ALL
SELECT 2100 + 100 * (SELECT count(DISTINCT node) FROM atom_hold_split) + row_number() OVER (ORDER BY part), 'hand-off hold', part,
  'not measured', coalesce(reason, '')
FROM atom_hold_status
WHERE status = 'not measured' AND part != 'send done per request (spans)'
-- PP head (atom.headreplay, spans): the stage-0 GPU held by the head, its GIL, block accounting (ord 3000-3029)
UNION ALL
SELECT 3000, 'PP head (replay)', 'head holds the stage-0 GPU',
  iif(quality = 'ok', '', 'not judged: ' || quality_why || '; ')
    || printf('anchored gaps %.2f pts of stage-0 wall (%d of %d gaps > 5 ms at an exact anchor), all gaps %.2f (an upper '
    || 'bound; scaled to the engine''s idle %s); %s', coalesce(head_share_anchored_pts, 0),
    anchored_gaps5, gaps5, head_share_pts,
    iif(head_share_scaled_pts IS NULL, 'not measured', printf('%.2f', head_share_scaled_pts)),
    iif(bind_pts_lo IS NULL, 'carry not measured (no engine interval with a stage''s compute share and upstream wait)',
        printf('carried to stage %d ~%.2f-%.2f pts', bind_stage, bind_pts_lo, bind_pts_hi))),
  printf('%.0f s; %d stage-0 gaps > 5 ms (%.1f s): downstream %.0f%%, runner host %.0f%%, waiting for the head %.0f%%; '
    || 'G from %s; the carry is an estimate (c 0.5-0.7) to the stage with the highest F over this trace''s window '
    || '(the verdict uses its own binding stage)', window_s, gaps5, gaps5_s, 100 * coalesce(downstream, 0),
    100 * coalesce(runner_host, 0), 100 * coalesce(waits_head, 0), g_source)
FROM atom_head_share
UNION ALL
SELECT 3000 + row_number() OVER (ORDER BY share_s DESC), 'PP head (replay)', printf('head busy in %s · %s', phase, span),
  printf('%.0f%% of the head share', 100 * of_share), printf('%.1f s', share_s)
FROM (SELECT * FROM atom_head_share_by_span ORDER BY share_s DESC LIMIT 3)
UNION ALL
SELECT 3005, 'PP head (replay)', 'head GIL',
  printf('busy off-CPU %.1f%% of the main thread; another head thread on CPU %.0f%% of it (base %.0f%% when on CPU)',
    100 * o.of_main, 100 * coalesce(o.other_on_cpu, 0), 100 * coalesce(n.other_on_cpu, 0)),
  'stack samples, threads of the head process only (a helper process shares no GIL)'
FROM atom_head_gil o JOIN atom_head_gil n ON n.cls = 'busy, on-CPU' WHERE o.cls = 'busy, off-CPU'
UNION ALL
SELECT 3005 + row_number() OVER (ORDER BY at_busy_off_threads DESC), 'PP head (replay)', printf('on CPU while it waits: %s', grp),
  printf('%.2f threads', at_busy_off_threads), printf('%d threads; %.0f%% of the window on CPU', threads, 100 * on_cpu_share)
FROM (SELECT * FROM atom_head_gil_thread ORDER BY at_busy_off_threads DESC LIMIT 3)
UNION ALL
SELECT 3010, 'PP head (replay)', printf('head block accounting (%s)', b.scope),
  printf('%.1f ms/pass (%.0f%% of the main thread''s wall): allocate %.1f, publish %.1f, free %.1f', b.ms_per_pass, 100 * b.of_wall,
    coalesce((SELECT ms_per_pass FROM atom_head_blocks x WHERE x.scope = b.scope AND x.kind = 'allocate' AND x.caller = '(all)'), 0),
    coalesce((SELECT ms_per_pass FROM atom_head_blocks x WHERE x.scope = b.scope AND x.kind = 'publish' AND x.caller = '(all)'), 0),
    coalesce((SELECT ms_per_pass FROM atom_head_blocks x WHERE x.scope = b.scope AND x.kind = 'free' AND x.caller = '(all)'), 0)),
  printf('%d passes; self time of admit.allocate, schedule.publish_store_hit, poll.free per batch.build', b.passes)
FROM atom_head_blocks b WHERE b.kind = '(all)' AND b.caller = '(all)'
  AND b.scope = iif(EXISTS (SELECT 1 FROM atom_head_blocks WHERE scope = 'full window'), 'full window', 'profiling window')
UNION ALL
SELECT 3012, 'PP head (replay)', printf('head process >= 1 core (%s)', scope),
  printf('%.0f%% of 3 s means (%.0f%% of seconds); mean %.2f, p99 %.2f cores', 100 * coalesce(ge_100_3s, 0), 100 * ge_100,
    cores_mean, cores_p99),
  'one GIL: a process near one core has no CPU left for its other threads'
FROM atom_head_cpu WHERE EXISTS (SELECT 1 FROM atom_hr_head)
UNION ALL
SELECT 3015 + row_number() OVER (ORDER BY item), 'PP head (replay)', item, status, coalesce(detail, '')
FROM atom_head_replay_status
WHERE status NOT IN ('measured', 'n/a') AND EXISTS (SELECT 1 FROM atom_hr_head)
UNION ALL
SELECT 3015, 'PP head (replay)', 'head', 'not measured', detail
FROM atom_head_replay_status WHERE item = 'head' AND NOT EXISTS (SELECT 1 FROM atom_hr_head)
-- findings of the modules above
UNION ALL
SELECT 54, 'finding', 'Store load threads wait for the forward stream',
  group_concat(printf('stage %d: %.2f of %d threads busy, %.0f%% of it fence + slot wait', stage, busy_threads, threads,
    100 * forward_stream_waits), ' · '),
  printf('rule: fence + slot wait > %g%% of the load threads'' busy time and > %g%% of them busy (atom_storeload_busy): '
    || 'loads queue behind the forward', 100 * atom_th('storeload_stream_wait'), 100 * atom_th('storeload_stream_wait.busy'))
FROM atom_storeload_busy WHERE stage IS NOT NULL AND forward_stream_waits > atom_th('storeload_stream_wait')
  AND busy_threads > atom_th('storeload_stream_wait.busy') * threads
HAVING count(*) > 0
UNION ALL
SELECT 55, 'finding', 'hold gauge phase-locked',
  printf('%.0f%% of the metrics pushes within 20 ms of a collect vs %.0f%% of random instants', 100 * push_within_20ms,
    100 * random_within_20ms),
  printf('rule: > %gx random over >= %g pushes: Little on requests_deferred_free runs high; read the leg request-seconds',
    atom_th('hold_gauge_phase'), atom_th('hold_gauge_phase.pushes'))
FROM atom_hold_gauge_phase
WHERE pushes >= atom_th('hold_gauge_phase.pushes') AND push_within_20ms > atom_th('hold_gauge_phase') * random_within_20ms
UNION ALL
SELECT 56, 'finding', 'PP head holds the stage-0 GPU',
  printf('%.2f pts of stage-0 wall (anchored gaps); %s', head_share_anchored_pts,
    iif(bind_pts_lo IS NULL, 'its carry to a stage not measured',
        printf('~%.2f-%.2f pts of stage %d', bind_pts_lo, bind_pts_hi, bind_stage))),
  printf('rule: anchored gaps >= %g pts and the replay judged (quality ok): the stage-0 runner waits for the head''s next RPC '
    || 'while the head is busy (atom_head_share)', atom_th('head_share'))
FROM atom_head_share WHERE quality = 'ok' AND head_share_anchored_pts >= atom_th('head_share')
UNION ALL
SELECT 57, 'finding', 'head GIL contention',
  printf('busy off-CPU %.1f%% of the main thread, another head thread on CPU %.0f%% of it (base %.0f%%)', 100 * o.of_main,
    100 * o.other_on_cpu, 100 * n.other_on_cpu),
  printf('rule: busy off-CPU >= %g%% of the main thread''s samples and another head thread on CPU >= %g points above the base rate',
    100 * atom_th('head_gil_off_cpu'), 100 * atom_th('head_gil_off_cpu.excess'))
FROM atom_head_gil o JOIN atom_head_gil n ON n.cls = 'busy, on-CPU'
WHERE o.cls = 'busy, off-CPU' AND o.of_main >= atom_th('head_gil_off_cpu')
  AND o.other_on_cpu - n.other_on_cpu >= atom_th('head_gil_off_cpu.excess')
UNION ALL
SELECT 58, 'finding', 'head block bookkeeping',
  printf('%.1f ms/pass, %.0f%% of the head main thread''s wall (%s)', ms_per_pass, 100 * of_wall, scope),
  printf('rule: block accounting (allocate, publish, free) >= %g%% of the head main thread''s wall (atom_head_blocks)',
    100 * atom_th('head_blocks'))
FROM atom_head_blocks WHERE kind = '(all)' AND caller = '(all)' AND of_wall >= atom_th('head_blocks')
  AND scope = iif(EXISTS (SELECT 1 FROM atom_head_blocks WHERE scope = 'full window'), 'full window', 'profiling window')
-- not measured: the importer's atom.coverage entries that are absent or not applicable, one row per family and
-- status (the scopes it holds for) with the vocabulary key (ord 5000+)
UNION ALL
SELECT 5000 + row_number() OVER (ORDER BY key = 'M-NA', family, status), 'not measured',
  family || iif(scopes = '', '', ' (' || scopes || ')'), key, status
FROM (SELECT family, status, key, group_concat(scope, ', ') AS scopes
      FROM (SELECT * FROM atom_coverage WHERE NOT measured ORDER BY family, scope) GROUP BY family, status, key)
) u LEFT JOIN _atom_card_na na ON na.section = u.section AND u.value = 'not measured'
WHERE u.value IS NOT NULL;

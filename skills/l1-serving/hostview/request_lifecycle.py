# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Reconstruct observed engine request lifecycles with explicit capture boundaries."""
from __future__ import annotations

import zlib
from collections import Counter, defaultdict

NS = 1_000_000_000
LOSS_FIELDS = ('error', 'lost', 'lost_total', 'unwritten', 'truncated', 'corrupt',
               'repaired', 'notes_partial')
STAGES = ('arrive_to_first_admit', 'arrive_to_last_admit', 'arrive_to_first_output',
          'first_admit_to_load_start', 'load_service', 'load_end_to_first_output')
LIMITATIONS = [
    'd.first denotes an internal engine first output. It does not measure client first content or end-to-end TTFT.',
    'Arrival to admission includes all preceding scheduler work and waits. It does not isolate one admission policy.',
    'A req.admit note is an observed allocation/admission event and does not establish first forward dispatch.',
    'LOAD absence requires declared worker-process count, complete supplied worker capture and the store.load target. Missing evidence remains unknown.',
    'No observed KV LOAD can include state-only restoration. It does not establish a compute-only or HBM-only request.',
    'LOAD end is the host KV call endpoint. Joint state completion, engine lane release and ready queue entry require their own observations.',
    'The LOAD-end cohort requires a complete observed host span. It does not infer successful retrieval from the span endpoint.',
    'Multiple admissions are retained. Their calling paths and reasons are not inferred from these notes.',
    'Multiple or uncertain LOAD spans remain visible and are excluded from the single-LOAD duration cohort.',
    'Finite-window occupancy clips every observed eligible interval, including requests with endpoints outside the window. It is not a steady-state Little law estimate.',
    'Fingerprint uniqueness is checked within supplied engine lifetimes. No client UUID bridge is established without independent external identity evidence.',
    'Loss-free supplied capture does not establish that every worker or every application request was recorded. Worker topology must be declared independently.',
    'Clock-anchor conversion and residuals are inherited from prefill_flow inputs. No additional clock-error guarantee is inferred.',
]


def identity(process):
    return {k: process.get(k) for k in ('node', 'instance', 'pid', 'dp_rank', 'process_instance')}


def scope(process):
    return process['node'], process.get('instance')


def process_key(process):
    return (*scope(process), process.get('process_instance'))


def stats(values):
    values = sorted(values)
    n = len(values)
    return dict(count=n, mean=sum(values)/n if n else None, min=values[0] if n else None,
                max=values[-1] if n else None, p50=values[(n-1)//2] if n else None,
                p95=values[(95*n+99)//100-1] if n else None)


def capture(process, interval):
    """An explicit decoder and anchors are required to assert absence or firstness."""
    decode = process.get('decode_stats', {})
    reasons = [name for name in LOSS_FIELDS if decode.get(name)]
    if 'lost_total' not in decode or 'notes_partial' not in decode:
        reasons.append('decode_integrity_not_recorded')
    for name in ('metadata_errors', 'arg_faults', 'threads_overflow', 'tracepoint_dropped'):
        if process.get(name):
            reasons.append(name)
    chunks = [decode.get(name) for name in ('chunks_decoded', 'chunks_total')]
    if any(type(value) is not int or value < 0 for value in chunks) or chunks[1] == 0:
        reasons.append('chunk_integrity_not_recorded')
    elif chunks[0] != chunks[1]:
        reasons.append('partial_chunk_decode')
    anchors = process.get('observed_anchor_interval_ns')
    if not interval or not anchors or not (anchors[0] <= interval[0] <= interval[1] <= anchors[1]):
        reasons.append('capture_does_not_cover_interval')
    return dict(complete=not reasons, reasons=reasons)


def worker_links(processes, engines):
    links = defaultdict(list)
    excluded = []
    all_pid = defaultdict(list)
    keys = Counter(process_key(p) for p in processes)
    for process in processes:
        all_pid[(*scope(process), process.get('pid'))].append(process)
    engine_keys = {process_key(p) for p in engines}
    for worker in processes:
        if worker.get('role') != 'model_worker':
            continue
        parents = all_pid.get((*scope(worker), worker.get('ppid')), [])
        reason = None
        if not worker.get('process_instance') or keys[process_key(worker)] != 1:
            reason = 'missing_or_duplicate_worker_process_instance'
        elif len(all_pid[(*scope(worker), worker.get('pid'))]) != 1:
            reason = 'worker_pid_has_multiple_lifetimes'
        elif len(parents) != 1 or process_key(parents[0]) not in engine_keys:
            reason = 'parent_engine_lifetime_not_unique'
        elif (worker.get('dp_rank') is not None and parents[0].get('dp_rank') is not None
              and worker['dp_rank'] != parents[0]['dp_rank']):
            reason = 'worker_parent_dp_mismatch'
        if reason:
            excluded.append(dict(identity(worker), reason=reason,
                                 observed_load_spans=sum(s['label'] == 'store.load' for s in worker['spans'])))
        else:
            links[process_key(parents[0])].append(worker)
    return links, excluded


def external_identity(engine, notes):
    arrivals = [n for n in notes if n['name'] == 'req.arrive']
    values = [n.get('b') for n in arrivals]
    # atom.utils.tracepoints.key(None), using the documented signed crc32-pair encoding.
    raw = zlib.crc32(b'None') << 32 | zlib.crc32(b'enoN')
    none_key = raw - (1 << 64) if raw >> 63 else raw
    invalid = {None, 0, none_key}
    counts = Counter(v for v in values if v not in invalid)
    missing = sum(v in invalid for v in values)
    duplicates = sum(n for n in counts.values() if n > 1)
    return dict(identity(engine), arrival_notes=len(arrivals), missing_or_sentinel=missing,
                duplicated_fingerprint_notes=duplicates, unique_candidate_fingerprints=sum(n == 1 for n in counts.values()),
                status='unavailable' if missing or duplicates or not arrivals else 'candidate fingerprints only',
                client_bridge_established=False)


def load_evidence(engine, workers, worker_data, req, interval):
    observed = []
    absence_reasons = []
    expected = engine.get('expected_worker_processes')
    if type(expected) is not int or expected <= 0:
        absence_reasons.append('expected_worker_processes_not_declared')
    elif expected != len(workers):
        absence_reasons.append('worker_process_count_mismatch')
    for worker in workers:
        integrity = capture(worker, interval)
        if not integrity['complete']:
            absence_reasons.extend(integrity['reasons'])
        if 'store.load' not in worker.get('recorded_labels', []):
            absence_reasons.append('store_load_target_not_recorded')
        data = worker_data[process_key(worker)]
        if data['missing_req']:
            absence_reasons.append('load_request_identity_missing')
        observed.extend(data['requests'].get(req, []))
    status = 'observed_load' if observed else 'unknown' if absence_reasons else 'no_observed_load'
    return dict(status=status, spans=observed, count=len(observed),
                absence_coverage_complete=not absence_reasons, absence_reasons=sorted(set(absence_reasons)))


def summarize(rows):
    valid = [r for r in rows if r['status'] == 'complete_observed_chain']
    return dict(requests=len(rows), complete_observed_chains=len(valid),
                status_counts=dict(Counter(r['status'] for r in rows)),
                request_reason_counts=dict(Counter(reason for r in rows for reason in r['reasons'])),
                load_status_counts=dict(Counter(r['load']['status'] for r in rows)),
                load_absence_reason_counts=dict(Counter(reason for r in rows for reason in r['load']['absence_reasons'])),
                multiple_admission_requests=sum(len(r['admit_ns']) > 1 for r in rows),
                multiple_load_requests=sum(r['load']['count'] > 1 for r in rows),
                stage_seconds={name: stats([r['durations_ns'][name]/NS for r in valid if name in r['durations_ns']])
                               for name in STAGES})


def cohort(rows):
    result = summarize(rows)
    result['by_load_status'] = {status: summarize([r for r in rows if r['load']['status'] == status])
                                for status in ('observed_load', 'no_observed_load', 'unknown')}
    return result


def interval_occupancy(rows, window):
    if window is None:
        return dict(status='not measured', reason='explicit window required')
    result = {}
    for group in ('all', 'observed_load', 'no_observed_load', 'unknown'):
        selected = [r for r in rows if r['status'] == 'complete_observed_chain'
                    and (group == 'all' or r['load']['status'] == group)]
        result[group] = {}
        for stage in STAGES:
            intervals = [r['intervals_ns'][stage] for r in selected if stage in r['intervals_ns']]
            clipped = [max(0, min(hi, window[1])-max(lo, window[0])) for lo, hi in intervals]
            total = sum(clipped)
            result[group][stage] = dict(status='observed' if intervals else 'not measured',
                                       eligible_intervals=len(intervals),
                                       intervals_overlapping_window=sum(v > 0 for v in clipped),
                                       request_seconds=total/NS if intervals else None,
                                       mean_requests=total/(window[1]-window[0]) if intervals else None)
    observed = any(stage['eligible_intervals'] for group in result.values() for stage in group.values())
    return dict(status='observed' if observed else 'not measured', window_ns=window, groups=result,
                semantics='sum of observed eligible interval intersections divided by window duration')


def lifecycle(processes, window=None, *, include_records=True):
    """Use only exact process scope, lifetime and numeric request identity."""
    engines = [p for p in processes if p.get('role') == 'engine']
    keys = Counter(process_key(p) for p in processes)
    excluded_engines = [dict(identity(p), reason='missing_or_duplicate_process_instance') for p in engines
                        if not p.get('process_instance') or keys[process_key(p)] != 1]
    engines = [p for p in engines if p.get('process_instance') and keys[process_key(p)] == 1]
    links, excluded_workers = worker_links(processes, engines)
    worker_data = {}
    for workers in links.values():
        for worker in workers:
            data = dict(requests=defaultdict(list), missing_req=False)
            for span in worker['spans']:
                if span['label'] != 'store.load':
                    continue
                req = span.get('args', {}).get('req')
                if req is None:
                    data['missing_req'] = True
                else:
                    data['requests'][str(req)].append(dict(worker=identity(worker), **span))
            worker_data[process_key(worker)] = data
    rows, fingerprints, engine_coverage = [], [], []
    for engine in engines:
        notes = engine['notes']
        workers = links[process_key(engine)]
        fingerprints.append(external_identity(engine, notes))
        engine_coverage.append(dict(identity(engine), window_capture=capture(engine, window),
                                    linked_worker_processes=len(workers),
                                    expected_worker_processes=engine.get('expected_worker_processes')))
        groups = defaultdict(list)
        for note in notes:
            groups[str(note['req'])].append(note)
        for req, events in groups.items():
            times = {name: sorted(n['time_ns'] for n in events if n['name'] == name)
                     for name in ('req.arrive', 'req.admit', 'd.first')}
            arrive = times['req.arrive'][0] if len(times['req.arrive']) == 1 else None
            first = times['d.first'][0] if len(times['d.first']) == 1 else None
            admits = times['req.admit']
            reasons = []
            if arrive is None:
                reasons.append('arrival_note_count_not_one')
            if first is None:
                reasons.append('first_output_note_count_not_one')
            if not admits:
                reasons.append('admission_not_observed')
            ordered = arrive is not None and first is not None and arrive <= first
            if arrive is not None and first is not None and (not ordered or any(not arrive <= a <= first for a in admits)):
                reasons.append('note_time_contradiction')
            interval = [arrive, first] if ordered else None
            quality = capture(engine, interval)
            if not quality['complete']:
                reasons.append('engine_capture_incomplete')
            load = load_evidence(engine, workers, worker_data, req, interval)
            row = dict(identity(engine), req=req, arrive_ns=arrive, first_output_ns=first, admit_ns=admits,
                       note_counts={k: len(v) for k, v in times.items()}, notes=events, load=load,
                       status='incomplete_or_contradictory' if reasons else 'complete_observed_chain',
                       reasons=reasons, engine_capture=quality, intervals_ns={}, durations_ns={})
            if not reasons:
                intervals = row['intervals_ns']
                intervals.update(arrive_to_first_admit=[arrive, admits[0]],
                                 arrive_to_last_admit=[arrive, admits[-1]], arrive_to_first_output=[arrive, first])
                if load['count'] == 1:
                    span = load['spans'][0]
                    start, end = span['start_ns'], span['end_ns']
                    if not load['absence_coverage_complete']:
                        row['load_chain_exclusion'] = 'worker_capture_or_topology_incomplete'
                    elif span.get('flag') or span.get('slot') == 255:
                        row['load_chain_exclusion'] = 'uncertain_load_span'
                    elif not admits[0] <= start <= end <= first:
                        row['load_chain_exclusion'] = 'load_time_contradiction'
                    else:
                        intervals.update(first_admit_to_load_start=[admits[0], start],
                                         load_service=[start, end], load_end_to_first_output=[end, first])
                elif load['count'] > 1:
                    row['load_chain_exclusion'] = 'multiple_load_spans'
                row['durations_ns'] = {name: hi-lo for name, (lo, hi) in intervals.items()}
            rows.append(row)
    selected_first = [r for r in rows if r['first_output_ns'] is not None
                      and (window is None or window[0] <= r['first_output_ns'] < window[1])]
    selected_load = [r for r in rows if 'load_service' in r['intervals_ns']
                     and (window is None or window[0] <= r['intervals_ns']['load_service'][1] < window[1])]
    result = dict(status='observed' if rows else 'not measured', window_ns=window,
                  identity='node, instance, engine process lifetime, numeric request ID',
                  quantiles='nearest-rank P95 and lower median, matching prefill_flow statistics',
                  all_observed=cohort(rows), first_output_selected=cohort(selected_first),
                  single_load_completion_selected=cohort(selected_load),
                  load_chain_exclusion_counts=dict(Counter(r['load_chain_exclusion'] for r in rows
                                                          if 'load_chain_exclusion' in r)),
                  interval_occupancy=interval_occupancy(rows, window), external_identity=fingerprints,
                  engine_coverage=engine_coverage, excluded_engines=excluded_engines,
                  excluded_workers=excluded_workers, limitations=LIMITATIONS)
    if include_records:
        result['requests'] = rows
    return result

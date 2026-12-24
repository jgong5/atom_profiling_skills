# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Offline prefill LOAD, ready and first-schedule evidence with explicit identity and time bounds."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from hostview.prefill_flow_inputs import (LOAD_TERMINAL_LABELS, NS, descriptor, read_logs,
                                         read_metrics, read_spans, source_identity)
from hostview.prefill_sync import synchronization
from hostview.request_lifecycle import lifecycle

SCHEMA = 'atom.sysprof.prefill-flow/1'
LIMITATIONS = [
    'LOAD get_ms accumulates GET time over a LOAD call. It is not one native GET latency or physical DMA time.',
    'LOAD service includes GET, unpack, host work and waiting. Completion-selected durations may cross the analysis window.',
    'OFFLOAD-PROMOTE identifies the logged ready transition. It does not expose every later per-request admission reason.',
    'Timestamp intervals preserve recorded precision. Causal lower bounds retain the raw interval and time contradictions.',
    'Runtime epoch timestamps use the decoder median clock-anchor offset. Observed anchor residuals are reported separately and are not a clock-error guarantee.',
    'Same-host request identity is required. Forward steps are never paired across DP ranks or hosts.',
    'Gate seconds integrate scheduler wall time between observations, may overlap and may flush periodically. They do not measure GPU idle time.',
    'Host runner.forward spans do not measure GPU compute coverage. Missing host spans do not establish GPU inactivity.',
    'Sampling and complete capture require input evidence. Slow-threshold samples cannot establish population latency or throughput.',
    'Scheduled new tokens, client input/output tokens and forward-executed tokens have different counting semantics.',
    'No collection, service changes, network access or GPU work is performed by this analyzer.',
]


def not_measured(reason):
    return dict(status='not measured', reason=reason)


def statistics(values):
    values = sorted(values)
    if not values:
        return dict(status='not measured', count=0, mean=None, min=None, max=None)
    return dict(status='observed', count=len(values), mean=sum(values)/len(values),
                min=values[0], max=values[-1], p50=values[(len(values)-1)//2],
                p95=values[min(len(values)-1, (95*len(values)+99)//100-1)])


def scope_match(a, b):
    return a['node'] == b['node'] and (a.get('instance') is None or b.get('instance') is None or
                                      a['instance'] == b['instance'])


def process_key(row):
    return (row['node'], row.get('instance'), row.get('process_instance'))


def identity(row):
    return {k: row.get(k) for k in ('node', 'instance', 'pid', 'dp_rank', 'process_instance')}


def bounds(before, after):
    if before is None or after is None:
        return not_measured('one or both event time intervals unavailable')
    lower, upper = after[0]-before[1], after[1]-before[0]
    return dict(status='contradiction' if upper < 0 else 'bounded', raw_lower_ns=lower, raw_upper_ns=upper,
                causal_lower_ns=max(0, lower), causal_upper_ns=max(0, upper) if upper >= 0 else None,
                endpoint_semantics='log bucket ends are exclusive, span terminal endpoints are observed bounds')


def in_window(row, window):
    return window is None or row.get('time_ns') is not None and window[0] <= row['time_ns'][0] < window[1]


def infer_process_dp(processes, loads):
    for p in processes:
        if p.get('dp_rank') is None:
            possible = {r['dp_rank'] for r in loads if scope_match(p, r) and r['pid'] == p['pid'] and r['dp_rank'] is not None}
            if len(possible) == 1:
                p['dp_rank'] = next(iter(possible))
                p['dp_source'] = 'same-host LOAD pid'
    # Link a worker to an engine only through an unambiguous same-node parent PID.
    for parent in processes:
        children = [p for p in processes if p['ppid'] == parent['pid'] and scope_match(p, parent)]
        possible = {p['dp_rank'] for p in children if p.get('dp_rank') is not None}
        if parent.get('dp_rank') is None and len(possible) == 1:
            parent['dp_rank'] = next(iter(possible))
            parent['dp_source'] = 'same-host child ppid and LOAD dp_rank'


def indexes(processes):
    by_pid, notes, loads, done = defaultdict(list), defaultdict(list), {}, {}
    for p in processes:
        by_pid[(p['node'], p['pid'])].append(p)
        per_load, per_done = defaultdict(list), defaultdict(list)
        for span in p['spans']:
            req = str(span['args'].get('req'))
            if span['label'] == 'store.load':
                per_load[req].append(span)
            elif span['label'] == 'store.load_done':
                per_done[req].append(span)
        loads[process_key(p)], done[process_key(p)] = per_load, per_done
        for req in {n['req'] for n in p['notes']}:
            notes[(p['node'], req)].append(p)
    return by_pid, notes, loads, done


def match_load(row, by_pid, span_loads, span_done):
    candidates = [p for p in by_pid.get((row['node'], row['pid']), []) if scope_match(row, p)
                  and (p.get('dp_rank') is None or p['dp_rank'] == row['dp_rank'])
                  and (row.get('process_instance') is None or row['process_instance'] == p['process_instance'])]
    result = dict(identity(row), req=row['req'], source=row['source'], time_ns=row['time_ns'],
                  hbm=row.get('hbm'), lmc=row.get('lmc'), status=row['status'],
                  host_load=not_measured('no matching runtime process'), terminal=not_measured('no complete load_done span'))
    if len(candidates) > 1:
        result['host_load'] = dict(status='ambiguous', reason='multiple process lifetimes', candidates=len(candidates))
        return result
    if not candidates:
        return result
    p = candidates[0]
    result['process_instance'] = p['process_instance']
    result['instance'] = p.get('instance') or row.get('instance')
    ss = span_loads[process_key(p)].get(row['req'], [])
    if len(ss) != 1:
        result['host_load'] = dict(status='ambiguous' if ss else 'not measured', reason='LOAD request span count', candidates=len(ss))
        return result
    span = ss[0]
    if span['flag']:
        reason = 'resumed generator segment does not establish a complete LOAD call' if span['flag'] == 'resumed' else 'uncertain LOAD span'
        result['host_load'] = dict(status='incomplete', reason=reason, flag=span['flag'])
        return result
    result['host_load'] = dict(status='matched', **span)
    ds = [s for s in span_done[process_key(p)].get(row['req'], []) if s['slot'] == span['slot']
          and span['start_ns'] <= s['start_ns'] <= s['end_ns'] <= span['end_ns']]
    if len(ds) != 1:
        result['terminal'] = dict(status='ambiguous' if ds else 'not measured', reason='contained load_done count', candidates=len(ds))
    elif ds[0]['flag'] or ds[0]['args'].get('ok') not in (1, True):
        reason = 'resumed generator segment does not establish a complete terminal call' if ds[0]['flag'] == 'resumed' else 'uncertain or unsuccessful load_done'
        result['terminal'] = dict(status='incomplete', reason=reason, span=ds[0])
    else:
        result['terminal'] = dict(status='matched', time_ns=[ds[0]['start_ns'], ds[0]['end_ns']], span=ds[0])
        if row['time_ns'] and not (span['start_ns'] <= row['time_ns'][1] and span['end_ns'] >= row['time_ns'][0]):
            result['terminal']['status'] = 'contradiction'
            result['terminal']['reason'] = 'complete LOAD span does not intersect terminal log bucket'
    return result


def assign_engine(row, request_ids, notes, by_pid):
    possibilities = []
    for req in request_ids:
        choices = [p for p in notes.get((row['node'], req), []) if scope_match(row, p)
                   and p.get('dp_rank') is not None
                   and (row.get('pid') is None or p['pid'] == row['pid'])
                   and (row.get('dp_rank') is None or p['dp_rank'] == row['dp_rank'])
                   and (row.get('process_instance') is None or p['process_instance'] == row['process_instance'])]
        possibilities.append({process_key(p): p for p in choices})
    if possibilities and all(len(p) == 1 for p in possibilities):
        all_keys = {next(iter(p)) for p in possibilities}
        if len(all_keys) == 1:
            p = possibilities[0][next(iter(all_keys))]
            return dict(status='assigned', method='same-host engine request notes', **identity(p))
    # Fully explicit logs do not require a new instrumentation schema or request notes.
    if row.get('pid') is not None and row.get('dp_rank') is not None:
        candidates = [p for p in by_pid.get((row['node'], row['pid']), []) if scope_match(p, row)
                      and (row.get('process_instance') is None or p['process_instance'] == row['process_instance'])]
        if len(candidates) == 1:
            return dict(status='assigned', method='explicit pid and DP', **identity(candidates[0]))
        if not candidates and row.get('process_instance') is not None:
            return dict(status='assigned', method='explicit process instance and DP', **identity(row))
    ambiguous = any(len(p) > 1 for p in possibilities)
    disagreement = len({k for p in possibilities for k in p}) > 1
    return dict(status='ambiguous' if ambiguous or disagreement else 'not measured',
                reason='request engine identity unavailable or inconsistent',
                request_candidate_counts={r: len(p) for r, p in zip(request_ids, possibilities, strict=True)})


def engine_compatible(load, engine, processes):
    if engine.get('status') != 'assigned' or engine['node'] != load['node'] or engine['dp_rank'] != load['dp_rank']:
        return False
    if load.get('instance') and engine.get('instance') and load['instance'] != engine['instance']:
        return False
    worker = [p for p in processes if process_key(p) == process_key(load)]
    if len(worker) == 1:
        parents = [p for p in processes if p['pid'] == worker[0]['ppid'] and scope_match(p, worker[0])]
        return len(parents) == 1 and process_key(parents[0]) == process_key(engine)
    return load.get('process_instance') == engine.get('process_instance') and load['pid'] == engine['pid']


def correlate(records, processes, window):
    infer_process_dp(processes, records['load'])
    by_pid, notes, span_loads, span_done = indexes(processes)
    promote_index, schedule_index = defaultdict(list), defaultdict(list)
    for row in records['promote']:
        row['engine'] = assign_engine(row, [row['req']], notes, by_pid)
        promote_index[(row['node'], row['req'])].append(row)
    for row in records['schedule']:
        row['engine'] = assign_engine(row, row['req_ids'], notes, by_pid)
        for req, cursor, new in zip(row['req_ids'], row['done'], row['new'], strict=True):
            schedule_index[(row['node'], req)].append(dict(row, req=req, cursor=cursor, request_new_tokens=new))
    load_counts = Counter((r['node'], r.get('instance'), r['pid'], r['dp_rank'], r.get('process_instance'), r['req']) for r in records['load'])
    rows = []
    for row in records['load']:
        if not in_window(row, window):
            continue
        result = match_load(row, by_pid, span_loads, span_done)
        key = (row['node'], row.get('instance'), row['pid'], row['dp_rank'], row.get('process_instance'), row['req'])
        result['full_input_LOAD_records_for_identity'] = load_counts[key]
        result['ready'] = not_measured('no unique ready marker with matching engine and cursor')
        result['first_schedule'] = not_measured('no unique first schedule with matching engine and cursor')
        result['terminal_to_ready'] = not_measured('terminal or ready event unavailable')
        result['ready_to_first_schedule'] = not_measured('ready or first schedule unavailable')
        result['terminal_to_first_schedule'] = not_measured('terminal or first schedule unavailable')
        if any(row.get(k) is None for k in ('req', 'pid', 'dp_rank')):
            result['correlation'] = 'not measured because request, process or DP identity is unavailable'
            rows.append(result)
            continue
        if load_counts[key] > 1:
            result['correlation'] = 'ambiguous repeated request LOAD in process'
            rows.append(result)
            continue
        ready = [r for r in promote_index.get((row['node'], row['req']), [])
                 if engine_compatible(result, r['engine'], processes)]
        schedules = [r for r in schedule_index.get((row['node'], row['req']), [])
                     if engine_compatible(result, r['engine'], processes)]
        if len(ready) == 1 and row.get('hbm') is not None and row.get('lmc') is not None and (
                ready[0]['hbm'], ready[0]['lmc']) == (row['hbm'], row['lmc']):
            result['ready'] = dict(status='matched', record=ready[0], time_ns=ready[0]['time_ns'])
        elif ready:
            result['ready'] = dict(status='ambiguous' if len(ready) > 1 else 'cursor_mismatch', candidates=len(ready))
        if schedules:
            # Never pick a later chunk just because its cursor happens to fit.
            # Same-file physical order disambiguates records in the same second.
            paths = {r['source']['path'] for r in schedules}
            if len(paths) == 1:
                first = min(schedules, key=lambda r: (r['source']['line'], r['source']['column']))
            elif all(r['time_ns'] for r in schedules):
                ordered = sorted(schedules, key=lambda r: r['time_ns'][0])
                first = ordered[0] if len(ordered) == 1 or ordered[0]['time_ns'][1] <= ordered[1]['time_ns'][0] else None
            else:
                first = None
            if first is None:
                result['first_schedule'] = dict(status='ambiguous', reason='first schedule order across input files')
            elif row.get('lmc') is not None and first['cursor'] == row['lmc']:
                result['first_schedule'] = dict(status='matched', record=first, time_ns=first['time_ns'])
            else:
                result['first_schedule'] = dict(status='cursor_mismatch', record=first)
        terminal = result['terminal'].get('time_ns') if result['terminal']['status'] == 'matched' else None
        rt = result['ready'].get('time_ns')
        st = result['first_schedule'].get('time_ns')
        result['terminal_to_ready'] = bounds(terminal, rt)
        result['ready_to_first_schedule'] = bounds(rt, st)
        result['terminal_to_first_schedule'] = bounds(terminal, st)
        result['correlation'] = 'matched' if rt and st else 'partial'
        rows.append(result)
    return rows


def schedule_accounting(rows, sources, window):
    selected = [r for r in rows if in_window(r, window)]
    groups = defaultdict(list)
    for row in selected:
        engine = row['engine']
        group = (row['node'], engine.get('instance', row.get('instance')), engine.get('dp_rank'),
                 engine.get('process_instance'))
        groups[group].append(row)
    seconds = (window[1]-window[0])/NS if window else None
    boundary = sum(bool(window and r['time_ns'] and r['time_ns'][0] < window[1] and
                        r['time_ns'][1] > window[0] and not (window[0] <= r['time_ns'][0] and r['time_ns'][1] <= window[1]))
                   for r in rows)
    complete = bool(sources) and window is not None and all(s.get('complete_capture') is True and
                  s.get('declared_coverage_ns') and s['declared_coverage_ns'][0] <= window[0] and
                  s['declared_coverage_ns'][1] >= window[1] and not s.get('parse_errors') and s.get('sampling') == 'all' for s in sources)
    def summary(rs):
        return dict(passes=len(rs), new_tokens=sum(r['new_tokens'] for r in rs),
                    tokens_per_pass=statistics([r['new_tokens'] for r in rs]))
    return dict(**summary(selected), status='observed_samples' if selected else 'not measured', semantics='scheduled_new_prefill_tokens', unit='tokens', window_ns=window,
                covered_seconds=seconds if complete else None, window_seconds=seconds,
                complete_coverage=complete if complete else 'not measured',
                selection='record timestamp bucket start in half-open window',
                boundary_uncertain_records=boundary,
                unassigned_passes=sum(r['engine']['status'] != 'assigned' for r in selected),
                rank_step_pairing='not measured',
                per_dp=[dict(node=k[0], instance=k[1], dp_rank=k[2], process_instance=k[3], **summary(v))
                        for k, v in sorted(groups.items(), key=lambda x: str(x[0]))])


def gate_deltas(rows, window, *, parse_errors=()):
    groups, scrapes, output = defaultdict(list), defaultdict(list), []
    def scope(row):
        return row['node'], row.get('instance'), row.get('target'), row.get('recorded_node')
    for row in rows:
        if window and not window[0] <= row['time_ns'] <= window[1]:
            continue
        if row.get('kind') == 'scrape':
            scrapes[scope(row)].append(row)
            continue
        key = (*scope(row), row['metric'], tuple(sorted(row['labels'].items())))
        groups[key].append(row)
    for key, samples in sorted(groups.items(), key=lambda x: str(x[0])):
        samples.sort(key=lambda r: r['time_ns'])
        first, last = samples[0], samples[-1]
        canonical = (key[4], key[5])
        interruptions = [dict(time_ns=s['time_ns'], source=s['source'],
                              reason='failed scrape' if s['failed'] else 'gate series absent or invalid')
                         for s in scrapes[key[:4]] if first['time_ns'] <= s['time_ns'] <= last['time_ns'] and
                         (s['failed'] or canonical not in s['series_keys'])]
        input_errors = [e for e in parse_errors if any(e.get('path') == s['source']['path'] for s in samples)]
        values_at_time = defaultdict(set)
        for sample in samples:
            values_at_time[sample['time_ns']].add(sample['value'])
        conflict_times = {t for t, values in values_at_time.items() if len(values) > 1}
        resets, duplicates, increment, accepted_ns = [], [], 0, 0
        for a, b in zip(samples, samples[1:]):
            if a['time_ns'] == b['time_ns']:
                duplicates.append(dict(time_ns=a['time_ns'], conflicting=a['value'] != b['value']))
            if b['value'] < a['value']:
                resets.append(dict(before_source=a['source'], after_source=b['source'],
                                   before=float(a['value']), after=float(b['value'])))
            elif b['time_ns'] > a['time_ns'] and a['time_ns'] not in conflict_times and b['time_ns'] not in conflict_times and not any(a['time_ns'] <= q['time_ns'] <= b['time_ns'] for q in interruptions) and not input_errors:
                increment += b['value']-a['value']
                accepted_ns += b['time_ns']-a['time_ns']
        conflict = any(d['conflicting'] for d in duplicates)
        valid = len(samples) > 1 and not resets and not conflict and not interruptions and not input_errors
        status = 'observed_delta' if valid else 'counter_reset' if resets else 'ambiguous' if conflict else 'interrupted' if interruptions or input_errors else 'not measured'
        output.append(dict(node=key[0], instance=key[1], target=key[2], recorded_node=key[3], metric=key[4], labels=dict(key[5]),
            dp_rank=dict(key[5]).get('dp_rank'), sample_count=len(samples), status=status,
            delta=float(last['value']-first['value']) if valid else None,
            observed_nonnegative_segment_delta=float(increment), accepted_interval_seconds=accepted_ns/NS,
            counter_resets=resets, duplicate_samples=duplicates, interruptions=interruptions, input_parse_errors=input_errors,
            first=dict(time_ns=first['time_ns'], value=float(first['value']), source=first['source']),
            last=dict(time_ns=last['time_ns'], value=float(last['value']), source=last['source']),
            observed_seconds=(last['time_ns']-first['time_ns'])/NS, window_ns=window,
            continuity_evidence='raw target scrapes inspected' if scrapes[key[:4]] else 'not measured',
            restart_detection='decreasing counters or explicit input instance partitions',
            semantics='scheduler counter delta, no GPU-idle attribution'))
    return dict(status='observed' if output else 'not measured', series=output)


def worker_declarations(processes, startup_rows, overrides):
    """Use existing startup evidence, with explicit manifest overrides taking precedence."""
    specs = []
    used = set()
    for p in processes:
        if not any(s['label'] == 'store.load' for s in p['spans']):
            continue
        override = [(i, s) for i, s in enumerate(overrides) if s['node'] == p['node'] and
                    (int(s['dp_rank']) if s.get('dp_rank') is not None else None) == p['dp_rank'] and
                    (s.get('pid') is None or s['pid'] == p['pid']) and
                    (s.get('instance') is None or s['instance'] == p.get('instance')) and
                    (s.get('process_instance') is None or s['process_instance'] == p['process_instance'])]
        startup = [s for s in startup_rows if scope_match(p, s) and s.get('pid') == p['pid'] and
                   s.get('dp_rank') == p['dp_rank'] and s.get('load_workers') is not None and
                   (s.get('process_instance') is None or s['process_instance'] == p['process_instance'])]
        peers = [q for q in processes if q['pid'] == p['pid'] and scope_match(p, q)]
        counts = {s['workers'] for _, s in override} if override else {s['load_workers'] for s in startup}
        known = len(counts) == 1 and (bool(override) or len(peers) == 1)
        count = next(iter(counts)) if known else None
        if count is not None and (type(count) is not int or count <= 0):
            raise ValueError('worker count must be a positive integer')
        used.update(i for i, _ in override)
        specs.append(dict(identity(p), workers=count,
                          worker_count_source='explicit override' if override else 'startup log' if known else 'not measured',
                          worker_count_evidence=[s['source'] for s in startup],
                          worker_count_ambiguity=not known and bool(counts)))
    specs.extend(dict(s, worker_count_source='explicit override') for i, s in enumerate(overrides) if i not in used)
    return specs


def observed_union_seconds(spans, label, window, recorded_labels=()):
    if label not in recorded_labels and not any(s['label'] == label for s in spans):
        return None
    intervals = sorted((max(window[0], s['start_ns']), min(window[1], s['end_ns']))
                       for s in spans if s['label'] == label and s['start_ns'] < window[1] and s['end_ns'] > window[0])
    total, right = 0, window[0]
    for lo, hi in intervals:
        total += max(0, hi-max(lo, right))
        right = max(right, hi)
    return total/NS


def occupancy(processes, workers, window):
    if window is None:
        return not_measured('explicit integer-nanosecond analysis window required')
    output = []
    for spec in workers:
        if spec.get('workers') is not None and (type(spec['workers']) is not int or spec['workers'] <= 0):
            raise ValueError('worker count must be a positive integer')
        matches = [p for p in processes if p['node'] == spec['node'] and p['dp_rank'] == (int(spec['dp_rank']) if spec.get('dp_rank') is not None else None)
                   and (spec.get('pid') is None or p['pid'] == spec['pid'])
                   and (spec.get('instance') is None or p.get('instance') == spec['instance'])
                   and (spec.get('process_instance') is None or p['process_instance'] == spec['process_instance'])
                   and any(s['label'] == 'store.load' for s in p['spans'])]
        if len(matches) != 1:
            output.append(dict(spec, status='ambiguous' if matches else 'not measured', candidates=len(matches)))
            continue
        p = matches[0]
        parents = [q for q in processes if q['pid'] == p['ppid'] and scope_match(p, q)]
        parent = parents[0] if len(parents) == 1 else None
        forward_recorded = 'runner.forward' in p.get('recorded_labels', []) or any(s['label'] == 'runner.forward' for s in p['spans'])
        events = defaultdict(Counter)
        events[window[0]]
        events[window[1]]
        flagged = Counter()
        for s in p['spans']:
            if s['label'] not in ('store.load', 'runner.forward', 'rpc.dequeue.wait'):
                continue
            lo, hi = max(window[0], s['start_ns']), min(window[1], s['end_ns'])
            if lo < hi:
                if s['flag']:
                    flagged[(s['label'], s['flag'])] += 1
                name = ('load_slot', s['slot']) if s['label'] == 'store.load' else (s['label'], 0)
                events[lo][name] += 1
                events[hi][name] -= 1
        active, durations = Counter(), Counter()
        previous, overlapping_slot = window[0], 0
        for t, delta in sorted(events.items()):
            if t > previous:
                load_slots = sum(1 for k, v in active.items() if k[0] == 'load_slot' and v > 0)
                forward = active[('runner.forward', 0)] > 0
                durations[(load_slots, forward)] += t-previous
                if any(v > 1 for k, v in active.items() if k[0] == 'load_slot'):
                    overlapping_slot += t-previous
            active.update(delta)
            previous = t
        seconds = (window[1]-window[0])/NS
        busy = sum(ns for (n, _), ns in durations.items() if n >= spec['workers']) if spec.get('workers') else None
        count_exceeded = max((n for n, _ in durations), default=0) > spec['workers'] if spec.get('workers') else None
        anchors = p.get('observed_anchor_interval_ns')
        decode = p['decode_stats']
        missing = any(decode.get(k) for k in ('error', 'lost_total', 'unwritten', 'truncated', 'corrupt'))
        # RESUME-to-EXIT/YIELD is a fully observed generator slice in the runtime decoder.
        # Preserve its count, while clipped, unwound and unknown flags remain uncertain.
        uncertain = {key: count for key, count in flagged.items() if key[1] != 'resumed'}
        coverage = bool(anchors and anchors[0] <= window[0] and anchors[1] >= window[1] and not missing and not uncertain)
        output.append(dict(identity(p), status='observed', declared_workers=spec.get('workers'),
            worker_count_source=spec.get('worker_count_source', 'explicit override'),
            worker_count_evidence=spec.get('worker_count_evidence', []),
            worker_count_ambiguity=spec.get('worker_count_ambiguity', False), window_ns=window,
            window_seconds=seconds, recorded_span_coverage_complete=coverage, population_sampling='not measured', zero_observation_is_idle=False,
            semantics='observed host LOAD thread occupancy, not DMA or GPU utilization',
            simultaneous_observed_load_threads_seconds={str(n): sum(v for (k, _), v in durations.items() if k == n)/NS
                                                        for n in sorted({k[0] for k in durations})},
            load_active_union_seconds=sum(ns for (n, _), ns in durations.items() if n > 0)/NS,
            total_observed_load_thread_seconds=sum(n*ns for (n, _), ns in durations.items())/NS,
            all_declared_workers_observed_active_seconds=busy/NS if busy is not None and not count_exceeded and not overlapping_slot else None,
            mean_observed_active_load_threads=sum(n*ns for (n, _), ns in durations.items())/(window[1]-window[0]),
            observed_worker_occupancy_fraction=sum(n*ns for (n, _), ns in durations.items())/((window[1]-window[0])*spec['workers']) if spec.get('workers') and not count_exceeded and not overlapping_slot else None,
            host_forward_union_seconds=sum(ns for (_, f), ns in durations.items() if f)/NS if forward_recorded else None,
            host_forward_with_load_seconds=sum(ns for (n, f), ns in durations.items() if f and n)/NS if forward_recorded else None,
            no_observed_host_forward_load_active_seconds=sum(ns for (n, f), ns in durations.items() if not f and n)/NS,
            host_forward_recording_available=forward_recorded,
            host_rpc_wait_union_seconds=observed_union_seconds(p['spans'], 'rpc.dequeue.wait', window, p.get('recorded_labels', [])),
            engine_kv_wait_union_seconds=observed_union_seconds(parent['spans'], 'loop.kv_wait', window, parent.get('recorded_labels', [])) if parent else None,
            engine_identity=identity(parent) if parent else None,
            declared_worker_count_exceeded=count_exceeded, same_slot_overlapping_load_seconds=overlapping_slot/NS,
            flagged_intervals=[dict(label=k[0], flag=k[1], count=v) for k, v in sorted(flagged.items())],
            uncertain_intervals=[dict(label=k[0], flag=k[1], count=v) for k, v in sorted(uncertain.items())],
            decode_loss_or_error=bool(missing)))
    load_spans_observed = any(s['label'] == 'store.load' for p in processes for s in p['spans'])
    return dict(status='observed' if output else 'not measured', processes=output,
                reason=None if output else 'worker declarations unavailable for observed store.load spans'
                if load_spans_observed else 'no store.load spans observed')


def analyze(logs, *, window_ns=None, log_date=None, log_timezone=None, spans=(), metrics=(),
            worker_counts=(), include_records=True):
    if window_ns is not None:
        if len(window_ns) != 2 or any(type(v) is not int for v in window_ns) or window_ns[0] >= window_ns[1]:
            raise ValueError('window_ns requires two increasing integer epoch nanoseconds')
        window_ns = list(window_ns)
    records, sources, errors = read_logs(logs, log_date=log_date, log_timezone=log_timezone)
    processes, span_errors = read_spans(spans) if spans else ([], [])
    samples, metric_sources, metric_errors = read_metrics(metrics)
    rows = correlate(records, processes, window_ns)
    workers = worker_declarations(processes, records['worker'], worker_counts)
    selected = [r for r in records['load'] if in_window(r, window_ns)]
    fields = ('get_ms', 'unpack_ms', 'retrieve_ms', 'total_ms', 'total_bytes', 'retrieved')
    summary = dict(records=len(selected), successful=sum(r['status'] == 'ok' for r in selected),
                   fields={k: statistics([r[k] for r in selected if k in r]) for k in fields},
                   status_counts=dict(Counter(r['status'] for r in selected)), population_scope='observed records only',
                   sampling=[dict(path=s['path'], sampling=s['sampling']) for s in sources],
                   host_load_match_counts=dict(Counter(r['host_load']['status'] for r in rows)),
                   ready_match_counts=dict(Counter(r['ready']['status'] for r in rows)),
                   first_schedule_match_counts=dict(Counter(r['first_schedule']['status'] for r in rows)))
    for name in ('terminal_to_ready', 'ready_to_first_schedule', 'terminal_to_first_schedule'):
        good = [r[name] for r in rows if r[name]['status'] == 'bounded']
        summary[name] = dict(bounded=len(good), contradictions=sum(r[name]['status'] == 'contradiction' for r in rows),
                            causal_lower_ns=statistics([r['causal_lower_ns'] for r in good]),
                            raw_upper_ns=statistics([r['raw_upper_ns'] for r in good]),
                            lower_at_least_one_second=sum(r['raw_lower_ns'] >= NS for r in good))
    result = dict(schema_version=SCHEMA, window_ns=window_ns, analysis_source=source_identity(__file__),
                  analysis_dependencies=[source_identity(Path(__file__).with_name('prefill_flow_inputs.py')),
                                         source_identity(Path(__file__).with_name('metrics_summary.py')),
                                         source_identity(Path(__file__).with_name('prefill_sync.py')),
                                         source_identity(Path(__file__).with_name('request_lifecycle.py')),
                                         source_identity(Path(__file__).resolve().parents[1]/'runtime'/'atom_sysprof_spans.py')], inputs=dict(logs=sources, metrics=metric_sources),
                  load_summary=summary, schedule_accounting=schedule_accounting(records['schedule'], sources, window_ns),
                  gate_deltas=gate_deltas(samples, window_ns, parse_errors=metric_errors), occupancy=occupancy(processes, workers, window_ns),
                  load_synchronization=synchronization(processes, window_ns),
                  request_lifecycle=lifecycle(processes, window_ns, include_records=include_records),
                  processes=[dict({k: v for k, v in p.items() if k not in ('spans', 'notes')},
                      load_terminal_notes=[dict(n, generation=n['b']) for n in p.get('notes', [])
                                           if n['name'] in LOAD_TERMINAL_LABELS]) for p in processes],
                  coverage=dict(parsed={k: len(v) for k, v in records.items()},
                      missing_log_times={k: sum(r['time_ns'] is None for r in v) for k, v in records.items()},
                      log_parse_errors=len(errors), span_errors=len(span_errors), metric_errors=len(metric_errors),
                      population_sampling=[dict(path=s['path'], sampling=s['sampling']) for s in sources]),
                  errors=dict(logs=errors, spans=span_errors, metrics=metric_errors), limitations=LIMITATIONS)
    if include_records:
        result['load_ready_schedule'] = rows
        result['schedules'] = records['schedule']
    return result


def markdown(report):
    """A compact observed-data report, with unavailable denominators kept visible."""
    def cell(value):
        if value is None:
            return 'not measured (None)'
        if isinstance(value, float):
            return f'{value:.6f}'
        return str(value).replace('|', r'\|').replace('\n', ' ')
    summary = report['load_summary']
    lines = ['# Prefill flow evidence', '',
             f"Observed LOAD records {summary['records']}",
             f"Successful LOAD records {summary['successful']}", '',
             'Latency statistics describe the observed LOAD cohort. Sampling and complete capture remain separate evidence.', '',
             '| LOAD field | Recorded values | Mean ms | P95 ms |', '|---|---|---|---|']
    for field, label in [('total_ms', 'Total service'), ('get_ms', 'GET accumulation'),
                         ('unpack_ms', 'Unpack'), ('retrieve_ms', 'Retrieve')]:
        row = summary['fields'][field]
        lines.append(f"| {label} | {row['count']} | {cell(row.get('mean'))} | {cell(row.get('p95'))} |")
    lines += ['', '## LOAD completion, ready and first schedule', '',
              '| Interval | Bounded records | Lower bound at least one second | Time contradictions |',
              '|---|---|---|---|']
    for name, label in [('terminal_to_ready', 'LOAD terminal to ready'),
                        ('ready_to_first_schedule', 'Ready to first schedule'),
                        ('terminal_to_first_schedule', 'LOAD terminal to first schedule')]:
        row = summary[name]
        lines.append(f"| {label} | {row['bounded']} | {row['lower_at_least_one_second']} | {row['contradictions']} |")
    lines += ['', '## Observed host worker activity', '',
              'These intervals describe recorded host calls. GPU utilization, DMA utilization and population sampling require separate evidence.', '',
              '| Recording node | DP | PID | LOAD-active union s | Mean active LOAD threads | Declared workers | Observed worker occupancy fraction | Recorded-span coverage complete |',
              '|---|---|---|---|---|---|---|---|']
    for row in report['occupancy'].get('processes', []):
        values = [row.get(k) for k in ('node', 'dp_rank', 'pid', 'load_active_union_seconds',
                  'mean_observed_active_load_threads', 'declared_workers', 'observed_worker_occupancy_fraction',
                  'recorded_span_coverage_complete')]
        lines.append('| '+' | '.join(map(cell, values))+' |')
    if not report['occupancy'].get('processes'):
        lines.append('| not measured | not measured | not measured | not measured (None) | not measured (None) | not measured (None) | not measured (None) | not measured |')
    sync = report.get('load_synchronization', {})
    lines += ['', '## Synchronization inside LOAD calls', '',
              'Same-process host overlap is an observation. GPU occupancy and effects on later batch supply remain unmeasured.', '',
              '| Recording node | DP | PID | Sync sum s | Sync union s | With host forward s | CPU lower s | CPU upper s |',
              '|---|---|---|---|---|---|---|---|']
    for row in sync.get('processes', []):
        lines.append('| '+' | '.join(cell(row.get(k)) for k in (
            'node', 'dp_rank', 'pid', 'sync_sum_seconds', 'sync_union_seconds', 'sync_with_host_forward_seconds',
            'cpu_inside_observed_sync_lower_seconds', 'cpu_inside_observed_sync_upper_seconds'))+' |')
    for row in sync.get('processes', []):
        lines += ['', f"Process {cell(row.get('process_instance'))} has synchronization status {cell(row.get('status'))}. "
                  f"Window capture coverage is {cell(row.get('capture_covers_window'))}. "
                  f"Forward overlap observation incomplete is {cell(row.get('forward_overlap_observation_incomplete'))}. "
                  f"Excluded counts are {cell(row.get('excluded'))}."]
    if not sync.get('processes'):
        lines += ['', 'Nested synchronization was not measured.']
    lines += ['', *['- '+s for s in sync.get('limitations', [])]]
    lifecycle_report = report.get('request_lifecycle', {})
    lines += ['', '## Internal request lifecycle', '',
              'The first-output cohort is selected by the engine d.first note. Client TTFT requires an independent client identity bridge.', '',
              '| Cohort | Requests | Complete observed chains | Multiple admissions | Observed LOAD | No observed LOAD | Unknown LOAD observation |',
              '|---|---|---|---|---|---|---|']
    for key, label in [('first_output_selected', 'Internal first output in window'),
                       ('single_load_completion_selected', 'Single complete LOAD ending in window')]:
        row = lifecycle_report.get(key, {})
        counts = row.get('load_status_counts', {})
        lines.append('| '+' | '.join(map(cell, [label, row.get('requests'), row.get('complete_observed_chains'),
                     row.get('multiple_admission_requests'), counts.get('observed_load', 0),
                     counts.get('no_observed_load', 0), counts.get('unknown', 0)]))+' |')
    lines += ['', '| First-output cohort stage | Recorded values | Mean s | P95 s |', '|---|---|---|---|']
    for stage, row in lifecycle_report.get('first_output_selected', {}).get('stage_seconds', {}).items():
        lines.append('| '+' | '.join(map(cell, [stage, row['count'], row['mean'], row['p95']]))+' |')
    lines += ['', *['- '+s for s in lifecycle_report.get('limitations', [])]]
    schedule = report['schedule_accounting']
    lines += ['', '## Scheduled new prefill tokens', '',
              f"Observed passes {schedule['passes']} and scheduled new tokens {schedule['new_tokens']}.",
              f"Nominal window seconds {cell(schedule.get('window_seconds'))}. Independently established covered seconds {cell(schedule.get('covered_seconds'))}.",
              f"Complete coverage {cell(schedule.get('complete_coverage'))}. Unassigned passes {schedule['unassigned_passes']}.", '',
              '| Recording node | DP | Process instance | Passes | Scheduled new tokens |', '|---|---|---|---|---|']
    for row in schedule['per_dp']:
        lines.append('| '+' | '.join(cell(row.get(k)) for k in ('node', 'dp_rank', 'process_instance', 'passes', 'new_tokens'))+' |')
    lines += ['', '## Gate counter observations', '',
              'Each metric is listed separately. Up to ten positive observed deltas per metric are shown in descending delta order. Counts and seconds use separate tables. The JSON retains all zero, missing, reset and interrupted series.']
    gates = report['gate_deltas']['series']
    for metric in sorted({row['metric'] for row in gates}):
        unit = 'seconds' if metric.endswith('_seconds_total') else 'stops'
        rows = [r for r in gates if r['metric'] == metric]
        positive = [r for r in rows if r['status'] == 'observed_delta' and r['delta'] is not None and r['delta'] > 0]
        positive.sort(key=lambda r: r['delta'], reverse=True)
        unavailable = sum(r['delta'] is None for r in rows)
        lines += ['', f'### {metric}', '',
                  f"Positive observed series {len(positive)}. Unavailable whole-interval deltas {unavailable}.", '',
                  f'| Recording node | Target | DP | Gate or reason | Observed delta in {unit} | Sample-endpoint interval s |',
                  '|---|---|---|---|---|---|']
        for row in positive[:10]:
            values = [row['node'], row['target'], row['dp_rank'],
                      row['labels'].get('gate', row['labels'].get('reason')), row['delta'], row['observed_seconds']]
            lines.append('| '+' | '.join(map(cell, values))+' |')
    if not gates:
        lines += ['', 'Gate counters are not measured.']
    lines += ['', '## Coverage and parsing', '',
              f"Log parse errors {report['coverage']['log_parse_errors']}, span errors {report['coverage']['span_errors']}, metric errors {report['coverage']['metric_errors']}."]
    lines += [f"- Sampling for {cell(row['path'])} is {cell(row['sampling'])}." for row in summary['sampling']]
    lines.extend(['', '## Evidence boundaries', ''] + ['- '+x for x in report['limitations']])
    return '\n'.join(lines)+'\n'


def node_path(value):
    node, separator, path = value.partition('=')
    if not separator or not node or not path:
        raise argparse.ArgumentTypeError('expected NODE=PATH')
    return dict(node=node, path=path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for kind in ('log', 'span', 'metrics'):
        parser.add_argument('--'+kind, action='append', type=node_path, default=[])
    parser.add_argument('--manifest', type=Path, help='optional existing-input descriptors and explicit identity/coverage metadata')
    parser.add_argument('--log-date')
    parser.add_argument('--log-timezone')
    parser.add_argument('--window-start-ns', type=int)
    parser.add_argument('--window-end-ns', type=int)
    parser.add_argument('--summary-only', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--markdown', type=Path)
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(args.manifest.read_text()) if args.manifest else {}
        if not isinstance(manifest, dict):
            raise ValueError('manifest must be a JSON object')
        window = manifest.get('window_ns')
        if args.window_start_ns is not None or args.window_end_ns is not None:
            if args.window_start_ns is None or args.window_end_ns is None:
                parser.error('both window endpoints are required')
            window = [args.window_start_ns, args.window_end_ns]
        log_inputs = manifest.get('logs', [])+args.log
        span_inputs = manifest.get('spans', [])+args.span
        metric_inputs = manifest.get('metrics', [])+args.metrics
        # Guard explicit output destinations so accidental input overwrite is impossible.
        inputs = [Path(descriptor(x)['path']).resolve() for x in log_inputs+span_inputs+metric_inputs]
        if args.manifest:
            inputs.append(args.manifest.resolve())
        outputs = [p.resolve() for p in (args.output, args.markdown) if p]
        if any(p in inputs for p in outputs) or len(outputs) != len(set(outputs)):
            parser.error('output destinations must be distinct from all inputs and each other')
        report = analyze(log_inputs, window_ns=window,
                         log_date=args.log_date or manifest.get('log_date'),
                         log_timezone=args.log_timezone or manifest.get('log_timezone'),
                         spans=span_inputs, metrics=metric_inputs,
                         worker_counts=manifest.get('worker_counts', []), include_records=not args.summary_only)
        encoded = json.dumps(report, indent=2, allow_nan=False)+'\n'
        if args.output:
            args.output.write_text(encoded)
        else:
            print(encoded, end='')
        if args.markdown:
            args.markdown.write_text(markdown(report))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Offline, same-host correlation of completed save and native put events."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re

MARKERS = {'save': '[OFFLOAD-SAVE-TIMING]', 'put': '[OFFLOAD-NATIVE-PUT-PROF]',
           'native': '[BATCH-PUT-TRACE]'}
PHASES = ('prepare', 'start', 'pre_submit', 'submit', 'wait', 'post_wait', 'finalize', 'collect')
ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
UNKNOWN = (None, 'unrecorded')


def integer(v, name, minimum=0):
    if isinstance(v, bool) or not re.fullmatch(r'[0-9]+', str(v)):
        raise ValueError(f'{name} must be an integer')
    v = int(v)
    if v < minimum:
        raise ValueError(f'{name} must be at least {minimum}')
    return v


def normalize(kind, d):
    d = dict(d)
    for key in ('pid', 'native_tid'):
        d[key] = integer(d.get(key), key, 1)
    if kind == 'native':
        if type(d.get('schema_version')) is not int or d['schema_version'] != 1 or d.get('clock_domain') != 'CLOCK_MONOTONIC':
            raise ValueError('unsupported native schema or clock')
        for key in ('batch_id', 'parent_batch_id', 'mono_start_ns', 'mono_end_ns',
                    'key_count', 'requested_bytes', 'slice_count', 'result_count',
                    'ok_count', 'error_count', 'already_exists_count', 'no_available_handle_count'):
            d[key] = integer(d.get(key), key, int(key == 'batch_id'))
        for key in ('clock_valid', 'requested_bytes_valid', 'results_known', 'exception',
                    'client_entered', 'group_by_target', 'has_stager', 'has_cold'):
            if not isinstance(d.get(key), bool):
                raise ValueError(f'{key} must be boolean')
        if d.get('api') not in ('batch_put_from', 'BatchPut') or not d['clock_valid']:
            raise ValueError('invalid native API or clock reading')
        if d['exception'] and d['results_known']:
            raise ValueError('exception with known results')
        if d['results_known'] and (d['ok_count'] + d['error_count'] != d['result_count']
                                  or d['no_available_handle_count'] > d['error_count']):
            raise ValueError('inconsistent result counts')
        if not isinstance(d.get('phases'), dict) or set(d['phases']) != set((*PHASES, 'client', 'start_rpc')):
            raise ValueError('incomplete native phase schema')
        for name, phase in d['phases'].items():
            if phase is None:
                continue
            if not isinstance(phase, dict):
                raise ValueError('invalid phase object')
            p = {k: integer(phase.get(k), k, int(k == 'calls'))
                 for k in ('mono_start_ns', 'mono_end_ns', 'duration_ns', 'calls', 'exceptions')}
            if not d['mono_start_ns'] <= p['mono_start_ns'] <= p['mono_end_ns'] <= d['mono_end_ns']:
                raise ValueError(f'{name} outside native interval')
            envelope = p['mono_end_ns'] - p['mono_start_ns']
            if p['duration_ns'] > envelope or (p['calls'] == 1 and p['duration_ns'] != envelope) or p['exceptions'] > p['calls']:
                raise ValueError(f'{name} inconsistent duration or exception count')
            d['phases'][name] = p
        previous_end = d['mono_start_ns']
        for name in PHASES:
            p = d['phases'][name]
            if p is None:
                continue
            if p['mono_start_ns'] < previous_end:
                raise ValueError('overlapping top-level native phases')
            previous_end = p['mono_end_ns']
        for child, parent in [(p, 'client') for p in PHASES] + [('start_rpc', 'start')]:
            c, p = d['phases'][child], d['phases'][parent]
            if c and (not p or c['mono_start_ns'] < p['mono_start_ns'] or c['mono_end_ns'] > p['mono_end_ns']):
                raise ValueError(f'{child} outside {parent}')
    else:
        if d.get('schema') != '1' or d.get('clock') != 'CLOCK_MONOTONIC' or d.get('path') != 'save_thread':
            raise ValueError('unsupported Python schema, path or clock')
        for key in ('save_id', 'rank', 'dp_rank'):
            d[key] = -1 if key == 'dp_rank' and str(d.get(key)) == '-1' else integer(d.get(key), key, int(key == 'save_id'))
        if 'req' not in d or 'save_generation' not in d:
            raise ValueError('missing request identity')
        if kind == 'save':
            if d.get('phase') not in ('submit', 'entry', 'service', 'end'):
                raise ValueError('unknown save phase')
            for key in ('mono_ns', 'submit_mono_ns', 'entry_mono_ns', 'service_start_mono_ns'):
                if key == 'mono_ns' or d.get(key) not in UNKNOWN:
                    d[key] = integer(d.get(key), key)
            if d['phase'] == 'end' and d.get('status') not in ('ok', 'put_failed', 'put_raised', 'put_refused', 'pool_exhausted', 'source_read_deadline', 'stream_stopped', 'empty', 'raised'):
                raise ValueError('unknown save end status')
        else:
            for key in ('put_id', 'mono_start_ns', 'mono_end_ns', 'key_count', 'attempted_bytes', 'run_start', 'run_stop'):
                d[key] = integer(d.get(key), key, int(key == 'put_id'))
            for key in ('return_count', 'failed_keys'):
                if d.get(key) not in UNKNOWN:
                    d[key] = integer(d[key], key)
            if d['run_stop'] - d['run_start'] != d['key_count']:
                raise ValueError('inconsistent run range')
            if d.get('native_status') not in ('returned', 'raised') or d.get('result_status') not in ('ok', 'failed_codes', 'invalid_result', 'raised'):
                raise ValueError('unknown put status')
            if (d['native_status'] == 'raised') != (d['result_status'] == 'raised'):
                raise ValueError('inconsistent raised status')
            if d['result_status'] == 'raised' and any(d.get(k) not in UNKNOWN for k in ('return_count', 'failed_keys')):
                raise ValueError('raised call has result counts')
            if d['result_status'] == 'failed_codes' and (d.get('return_count') != d['key_count'] or not isinstance(d.get('failed_keys'), int) or not 0 < d['failed_keys'] <= d['key_count']):
                raise ValueError('inconsistent failed put counts')
            if isinstance(d.get('failed_keys'), int) and isinstance(d.get('return_count'), int) and d['failed_keys'] > d['return_count']:
                raise ValueError('failed keys exceed returned count')
            if d['result_status'] == 'ok' and (d.get('return_count') != d['key_count'] or d.get('failed_keys') != 0):
                raise ValueError('inconsistent successful put counts')
    if kind != 'save' and d['mono_end_ns'] < d['mono_start_ns']:
        raise ValueError('negative call duration')
    return d


def read_logs(logs):
    """Explicit node identities prevent accidental cross-host PID matching."""
    records = {kind: [] for kind in MARKERS}
    errors = []
    for node, path in logs:
        path = Path(path)
        opener = gzip.open if path.suffix == '.gz' else open
        with opener(path, 'rt', errors='replace') as stream:
            for number, line in enumerate(stream, 1):
                line = ANSI.sub('', line)
                kinds = [k for k, marker in MARKERS.items() if marker in line]
                if not kinds:
                    continue
                source = {'path': str(path), 'line': number}
                try:
                    if len(kinds) != 1 or line.count(MARKERS[kinds[0]]) != 1:
                        raise ValueError('interleaved or multiple trace markers')
                    kind = kinds[0]
                    body = line.split(MARKERS[kind], 1)[1].strip()
                    if kind == 'native':
                        d = json.loads(body)
                    else:
                        tokens = body.split()
                        if any('=' not in t for t in tokens):
                            raise ValueError('invalid key-value token')
                        pairs = [t.split('=', 1) for t in tokens]
                        d = dict(pairs)
                        if len(d) != len(pairs):
                            raise ValueError('duplicate field')
                    if not isinstance(d, dict):
                        raise ValueError('record must be an object')
                    d = normalize(kind, d)
                    records[kind].append({'node': node, 'data': d, 'source': source})
                except (ValueError, TypeError, KeyError) as e:
                    errors.append({'node': node, **source, 'error': str(e)})
    return records, errors


def group_unique(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        d = row['data']
        groups[(row['node'], *(d[f] for f in fields))].append(row)
    result, conflicts, duplicates = {}, [], 0
    for key, values in groups.items():
        distinct = {json.dumps(v['data'], sort_keys=True) for v in values}
        if len(distinct) != 1:
            conflicts.append({'identity': list(key), 'sources': [v['source'] for v in values], 'variants': [json.loads(v) for v in sorted(distinct)]})
        else:
            result[key] = values[0]
            duplicates += len(values) - 1
    return result, conflicts, duplicates


class IntervalUnion:
    """Union coverage queries in logarithmic time, including overlapping inputs."""
    def __init__(self, intervals):
        merged = []
        for lo, hi in sorted(intervals):
            if hi <= lo:
                continue
            if merged and lo <= merged[-1][1]:
                merged[-1][1] = max(hi, merged[-1][1])
            else:
                merged.append([lo, hi])
        self.intervals = merged
        self.starts = [a for a, _ in merged]
        self.prefix = [0]
        for lo, hi in merged:
            self.prefix.append(self.prefix[-1] + hi - lo)

    def integral(self, t):
        i = bisect_right(self.starts, t) - 1
        if i < 0:
            return 0
        lo, hi = self.intervals[i]
        return self.prefix[i] + min(t, hi) - lo

    def overlap(self, lo, hi):
        return self.integral(hi) - self.integral(lo)


def conflicting_intervals(rows, lo, hi):
    """Find every row in any positive overlap within one execution thread."""
    bad = set()
    furthest, owner = -1, None
    for row in sorted(rows, key=lambda r: (r[lo], r[hi])):
        if row[hi] <= row[lo]:
            continue
        if row[lo] < furthest:
            bad.add(id(row))
            bad.add(id(owner))
        if row[hi] > furthest:
            furthest, owner = row[hi], row
    return bad


def stats(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return {'count': 0, 'sum_ns': 0, 'mean_ns': None, 'p50_ns': None, 'p99_ns': None, 'max_ns': None}
    import math
    return {'count': len(values), 'sum_ns': sum(values), 'mean_ns': sum(values) / len(values),
            'p50_ns': values[math.ceil(len(values) * .5) - 1],
            'p99_ns': values[math.ceil(len(values) * .99) - 1], 'max_ns': values[-1]}


def analyze(logs):
    records, errors = read_logs(logs)
    unique, conflicts, duplicates = {}, {}, {}
    fields = {'save': ('pid', 'save_id', 'phase'), 'put': ('pid', 'put_id'), 'native': ('pid', 'batch_id')}
    for kind in MARKERS:
        unique[kind], conflicts[kind], duplicates[kind] = group_unique(records[kind], fields[kind])
    save_groups = defaultdict(dict)
    bad_save = {tuple(c['identity'][:3]) for c in conflicts['save']}
    for key, row in unique['save'].items():
        save_groups[key[:3]][key[3]] = row['data']
    for key in bad_save:
        save_groups[key]  # preserve conflict-only identities
    saves = {}
    for key, phases in sorted(save_groups.items()):
        node, pid, sid = key
        row = {'node': node, 'pid': pid, 'save_id': sid, 'observed_phases': sorted(phases),
               'issues': [], 'put_ids': []}
        if key in bad_save:
            row['issues'].append('conflicting_duplicate_phase')
        for field in ('req', 'save_generation', 'rank', 'dp_rank'):
            vals = {d[field] for d in phases.values()}
            row[field] = next(iter(vals)) if len(vals) == 1 else None
            if len(vals) > 1:
                row['issues'].append(f'inconsistent_{field}')
        tids = {d['native_tid'] for p, d in phases.items() if p != 'submit'}
        row['native_tid'] = next(iter(tids)) if len(tids) == 1 else None
        if len(tids) > 1:
            row['issues'].append('inconsistent_execution_thread')
        row['status'] = phases.get('end', {}).get('status')
        for phase, field in (('submit', 'submit_mono_ns'), ('entry', 'entry_mono_ns'),
                             ('service', 'service_start_mono_ns'), ('end', 'end_mono_ns')):
            vals = {d[field] for d in phases.values() if d.get(field) not in UNKNOWN}
            if phase in phases:
                vals.add(phases[phase]['mono_ns'])
            row[field] = next(iter(vals)) if len(vals) == 1 else None
            if len(vals) > 1:
                row['issues'].append(f'inconsistent_{field}')
        stamps = [row[f] for f in ('submit_mono_ns', 'entry_mono_ns', 'service_start_mono_ns', 'end_mono_ns') if row[f] is not None]
        if stamps != sorted(stamps):
            row['issues'].append('nonmonotonic_save_phases')
        for label, a, b in (('queue_ns', 'submit_mono_ns', 'entry_mono_ns'),
                            ('entry_prepare_ns', 'entry_mono_ns', 'service_start_mono_ns'),
                            ('service_ns', 'service_start_mono_ns', 'end_mono_ns'),
                            ('worker_ns', 'entry_mono_ns', 'end_mono_ns'),
                            ('total_ns', 'submit_mono_ns', 'end_mono_ns')):
            row[label] = row[b] - row[a] if not row['issues'] and row[a] is not None and row[b] is not None else None
        row['completion'] = 'invalid' if row['issues'] else 'observed_end' if 'end' in phases else 'end_unobserved'
        saves[key] = row

    execution_groups = defaultdict(list)
    for row in saves.values():
        if row['worker_ns'] is not None and row['native_tid'] is not None:
            execution_groups[(row['node'], row['pid'], row['native_tid'])].append(row)
    for rows in execution_groups.values():
        bad = conflicting_intervals(rows, 'entry_mono_ns', 'end_mono_ns')
        for row in rows:
            if id(row) in bad:
                row['issues'].append('overlapping_save_execution')
                row['completion'] = 'invalid'
                for f in ('queue_ns', 'entry_prepare_ns', 'service_ns', 'worker_ns', 'total_ns'):
                    row[f] = None

    puts = []
    put_threads = defaultdict(list)
    for key, source in sorted(unique['put'].items()):
        node, pid, put_id = key
        d = source['data']
        row = {'node': node, **d, 'duration_ns': d['mono_end_ns'] - d['mono_start_ns'],
               'native_match': 'unobserved', 'native_batch_id': None, 'python_outside_native_ns': None, 'save_match': 'unobserved', 'execution_issues': []}
        s = saves.get((node, pid, d['save_id']))
        if s:
            s['put_ids'].append(put_id)
            same_identity = all(d[k] == s[k] for k in ('req', 'save_generation', 'rank', 'dp_rank', 'native_tid'))
            inside = (s['service_start_mono_ns'] is not None and s['end_mono_ns'] is not None
                      and s['service_start_mono_ns'] <= d['mono_start_ns'] <= d['mono_end_ns'] <= s['end_mono_ns'])
            row['save_match'] = 'matched' if same_identity and inside and not s['issues'] else 'inconsistent_or_incomplete'
        puts.append(row)
        put_threads[(node, pid, d['native_tid'])].append(row)

    natives = []
    # Usually each thread has disjoint calls. Binary search prunes future starts,
    # while prefix-max ends retain every candidate if a corrupt log overlaps.
    for rows in put_threads.values():
        bad = conflicting_intervals(rows, 'mono_start_ns', 'mono_end_ns')
        for row in rows:
            if id(row) in bad:
                row['execution_issues'].append('overlapping_python_puts')
    put_indexes = {}
    for key, rows in put_threads.items():
        rows.sort(key=lambda p: p['mono_start_ns'])
        ends, largest = [], -1
        for p in rows:
            largest = max(largest, p['mono_end_ns'])
            ends.append(largest)
        put_indexes[key] = (rows, [p['mono_start_ns'] for p in rows], ends)
    candidates_by_put = defaultdict(list)
    bad_python_intervals = defaultdict(list)
    for c in conflicts['put']:
        for d in c['variants']:
            bad_python_intervals[(c['identity'][0], d['pid'], d['native_tid'])].append((d['mono_start_ns'], d['mono_end_ns']))
    blocked_puts = set()
    for c in conflicts['native']:
        for d in c['variants']:
            if d['api'] != 'batch_put_from' or d['parent_batch_id'] != 0:
                continue
            for p in put_threads.get((c['identity'][0], d['pid'], d['native_tid']), []):
                if p['mono_start_ns'] <= d['mono_start_ns'] <= d['mono_end_ns'] <= p['mono_end_ns']:
                    blocked_puts.add((p['node'], p['pid'], p['put_id']))
    for key, source in sorted(unique['native'].items()):
        node, pid, bid = key
        d = source['data']
        row = {'node': node, **d, 'duration_ns': d['mono_end_ns'] - d['mono_start_ns'],
               'put_match': 'unobserved', 'put_id': None}
        row['top_level_phase_ns'] = sum(d['phases'][p]['duration_ns'] for p in PHASES if d['phases'][p])
        row['outer_unattributed_ns'] = row['duration_ns'] - row['top_level_phase_ns']
        natives.append(row)
        if d['api'] != 'batch_put_from' or d['parent_batch_id'] != 0:
            row['put_match'] = 'different_api_or_nested'
            continue
        indexed = put_indexes.get((node, pid, d['native_tid']))
        matches = []
        if indexed:
            rows, starts, ends = indexed
            i = bisect_right(starts, d['mono_start_ns']) - 1
            while i >= 0 and ends[i] >= d['mono_end_ns']:
                p = rows[i]
                if p['mono_end_ns'] >= d['mono_end_ns']:
                    matches.append(p)
                i -= 1
        conflict_overlap = any(lo <= d['mono_start_ns'] <= d['mono_end_ns'] <= hi for lo, hi in bad_python_intervals[(node, pid, d['native_tid'])])
        if conflict_overlap:
            row['put_match'] = 'conflicting_input'
            for p in matches:
                blocked_puts.add((node, pid, p['put_id']))
                candidates_by_put[(node, pid, p['put_id'])].append((row, False))
            continue
        if len(matches) != 1:
            row['put_match'] = 'ambiguous' if matches else 'unobserved'
            for p in matches:
                candidates_by_put[(node, pid, p['put_id'])].append((row, False))
        else:
            p = matches[0]
            row['put_id'] = p['put_id']
            candidates_by_put[(node, pid, p['put_id'])].append((row, True))
    for p in puts:
        candidates = candidates_by_put[(p['node'], p['pid'], p['put_id'])]
        if (p['node'], p['pid'], p['put_id']) in blocked_puts:
            p['native_match'] = 'conflicting_input'
            for n, _ in candidates:
                n['put_match'] = 'conflicting_input'
        elif len(candidates) == 1 and candidates[0][1]:
            n = candidates[0][0]
            consistent = (n['key_count'] == p['key_count'] and
                          (not n['requested_bytes_valid'] or n['requested_bytes'] == p['attempted_bytes']) and
                          n['exception'] == (p['native_status'] == 'raised'))
            if n['results_known'] and p.get('return_count') not in UNKNOWN:
                consistent = consistent and n['result_count'] == p['return_count']
            if n['results_known'] and p.get('failed_keys') not in UNKNOWN:
                consistent = consistent and n['error_count'] == p['failed_keys']
            p['native_match'] = n['put_match'] = 'invalid_python_overlap' if p['execution_issues'] else 'matched' if consistent else 'inconsistent'
            if consistent and not p['execution_issues']:
                p['native_batch_id'] = n['batch_id']
                p['python_outside_native_ns'] = p['duration_ns'] - n['duration_ns']
        elif candidates:
            p['native_match'] = 'ambiguous'
            for n, _ in candidates:
                n['put_match'] = 'ambiguous'

    # Only same node/process/executing thread overlaps are meaningful. Unknown
    # gaps remain unattributed and do not become idle time.
    worker_intervals, put_intervals = defaultdict(list), defaultdict(list)
    for s in saves.values():
        if s['worker_ns'] is not None and s['native_tid'] is not None:
            worker_intervals[(s['node'], s['pid'], s['native_tid'])].append((s['entry_mono_ns'], s['end_mono_ns']))
    for p in puts:
        if p['save_match'] == 'matched' and not p['execution_issues']:
            put_intervals[(p['node'], p['pid'], p['native_tid'])].append((p['mono_start_ns'], p['mono_end_ns']))
    unions = {k: IntervalUnion(v) for k, v in worker_intervals.items()}
    put_unions = {k: IntervalUnion(v) for k, v in put_intervals.items()}
    for s in saves.values():
        key = (s['node'], s['pid'], s['native_tid'])
        s['queue_overlap_worker_ns'] = s['queue_overlap_put_ns'] = s['queue_unattributed_ns'] = None
        if s['queue_ns'] is not None and s['native_tid'] is not None:
            lo, hi = s['submit_mono_ns'], s['entry_mono_ns']
            worker = unions.get(key, IntervalUnion([])).overlap(lo, hi)
            put = put_unions.get(key, IntervalUnion([])).overlap(lo, hi)
            s.update(queue_overlap_worker_ns=worker, queue_overlap_put_ns=put,
                     queue_unattributed_ns=s['queue_ns'] - worker)

    summaries = []
    processes = {(r['node'], r['pid']) for rows in (list(saves.values()), puts, natives) for r in rows}
    for node, pid in sorted(processes):
        ss = [s for s in saves.values() if (s['node'], s['pid']) == (node, pid)]
        pp = [p for p in puts if (p['node'], p['pid']) == (node, pid)]
        nn = [n for n in natives if (n['node'], n['pid']) == (node, pid) and n['put_match'] == 'matched']
        summaries.append({'node': node, 'pid': pid, 'saves': len(ss),
                          'completion': dict(Counter(s['completion'] for s in ss)),
                          'status': dict(Counter(str(s['status']) for s in ss)),
                          'durations': {f: stats(s[f] for s in ss) for f in ('queue_ns', 'entry_prepare_ns', 'service_ns', 'worker_ns', 'total_ns', 'queue_overlap_worker_ns', 'queue_overlap_put_ns', 'queue_unattributed_ns')},
                          'python_put_duration': stats(p['duration_ns'] for p in pp),
                          'python_put_status': dict(Counter(p['result_status'] for p in pp)),
                          'native_match': dict(Counter(p['native_match'] for p in pp)),
                          'matched_native_phases': {f: stats(n['phases'][f]['duration_ns'] if n['phases'][f] else None for n in nn) for f in (*PHASES, 'client', 'start_rpc')}})
    return {'schema_version': 1, 'inputs': [{'node': n, 'path': str(p)} for n, p in logs],
            'clock_domain': 'CLOCK_MONOTONIC per node', 'quantile_method': 'nearest_rank', 'parse_errors': errors,
            'data_quality': 'issues_present' if errors or any(conflicts.values()) or any(s['issues'] for s in saves.values()) or any(p['execution_issues'] for p in puts) else 'no_parse_or_duplicate_conflict',
            'conflicts': conflicts, 'identical_duplicates': duplicates, 'summary': summaries,
            'saves': list(saves.values()), 'puts': puts, 'native': natives,
            'limitations': [
                'Input node labels must identify both host and PID namespace. Use one process lifetime per label and PID. Do not concatenate restarts or boots.',
                'Native traces are threshold-filtered. An unmatched Python call has no measured native breakdown.',
                'Missing completion records cannot distinguish a live call, a crash, or lost log lines.',
                'Submit-to-entry includes executor dispatch, host scheduling and GIL delay. It does not isolate executor queue residence.',
                'Queue overlap is temporal evidence. Throughput causality requires scheduler and resource measurements.',
                'Queue overlap sums count concurrent waiting saves and can exceed elapsed wall time.',
                'Client includes top-level phases and start_rpc is nested within start. Do not sum these together.',
                'wait includes future completion and is not a pure device-copy measurement.',
                'Node monotonic timestamps need separate clock calibration for cross-host or wall-clock alignment.',
                'Observed interval coverage omits instrumentation after end timestamps and is not CPU utilization.',
            ]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log', action='append', required=True, metavar='NODE=PATH',
                        help='server log from one run, with explicit host/PID-namespace identity, repeatable')
    parser.add_argument('-o', '--output', type=Path)
    args = parser.parse_args(argv)
    logs = []
    for value in args.log:
        node, sep, path = value.partition('=')
        if not sep or not node or not path:
            parser.error('--log needs NODE=PATH')
        logs.append((node, Path(path)))
    report = analyze(logs)
    payload = json.dumps(report, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.write_text(payload)
    else:
        print(payload, end='')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

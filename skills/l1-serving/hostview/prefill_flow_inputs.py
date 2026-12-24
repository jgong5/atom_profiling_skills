# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Read existing prefill logs, raw scrape samples and runtime spans without collection."""
from __future__ import annotations

import ast
import datetime as dt
import gzip
import hashlib
import importlib.util
import math
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

NS = 1_000_000_000
ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
STAMP = re.compile(r'\[atom (?:(\d{4}-\d\d-\d\d)[ T])?(\d\d:\d\d:\d\d)(\.\d{1,9})?\]\s*')
KV = re.compile(r'([A-Za-z_][\w]*)=([^\s]+)')
SCHEDULE = re.compile(r'Scheduled prefill batch:\s*(\d+) reqs, (\d+) new tokens '
                      r'\(done: (\[[^\]]*\]), new: (\[[^\]]*\])\), req_ids: (\([^\)]*\)|\[[^\]]*\])')
PROMOTE = re.compile(r'\[OFFLOAD-PROMOTE\]\s+seq=(\S+) loaded_range=(\d+):(\d+) gpu_indexed_tokens=(\d+)')
MARKERS = ('[OFFLOAD-LOAD-PROF]', '[OFFLOAD-PROMOTE]', 'Scheduled prefill batch:', 'offload worker rank=')
SPAN_LABELS = {'store.load', 'store.load_done', 'runner.forward', 'rpc.dequeue.wait', 'loop.kv_wait', 'cuda.event_sync'}
LOAD_TERMINAL_LABELS = {
    'state.load_ok', 'state.load_failed', 'load.joint_ok', 'load.joint_failed',
    'load.engine_ok', 'load.engine_failed',
}
NOTE_LABELS = {'req.arrive', 'req.admit', 'd.first', 'load.identity_unsupported'} | LOAD_TERMINAL_LABELS


def descriptor(value):
    result = dict(value) if isinstance(value, dict) else dict(zip(('node', 'path'), value, strict=True))
    if not result.get('node') or not result.get('path'):
        raise ValueError('each input requires node and path')
    result['path'] = str(result['path'])
    return result


def source_identity(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=digest.hexdigest())


def binary_lines(path):
    """Only LF increments source line numbers, including logs containing CR progress text."""
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rb') as stream:
        yield from enumerate(stream, 1)


def timezone(value):
    if value is None:
        return None
    if isinstance(value, int):
        return dt.timezone(dt.timedelta(seconds=value))
    if value in ('UTC', 'Z'):
        return dt.timezone.utc
    match = re.fullmatch(r'([+-])(\d\d):(\d\d)', str(value))
    if match:
        sign, hour, minute = match.groups()
        return dt.timezone(dt.timedelta(minutes=(int(hour) * 60 + int(minute)) * (-1 if sign == '-' else 1)))
    return ZoneInfo(value)


class LogClock:
    def __init__(self, date=None, zone=None):
        self.day = dt.date.fromisoformat(date) if isinstance(date, str) else date
        self.zone = timezone(zone)
        self.previous = None
        self.rollovers = 0

    def interval(self, match):
        day, hms, fraction = match.groups()
        h, m, s = map(int, hms.split(':'))
        if h > 23 or m > 59 or s > 59:
            raise ValueError('invalid log time')
        seconds = h * 3600 + m * 60 + s
        if day:
            self.day = dt.date.fromisoformat(day)
        elif self.previous is not None and seconds < self.previous - 43200 and self.day:
            self.day += dt.timedelta(days=1)
            self.rollovers += 1
        self.previous = seconds
        precision = 10 ** (9 - len(fraction[1:])) if fraction else NS
        if self.day is None or self.zone is None:
            return None, precision
        stamp = dt.datetime.combine(self.day, dt.time(h, m, s), self.zone)
        # Ambiguous/nonexistent local wall times cannot be assigned to one epoch bucket.
        other = stamp.replace(fold=1)
        if stamp.utcoffset() != other.utcoffset():
            raise ValueError('ambiguous or nonexistent local log time at daylight-saving transition')
        epoch = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)
        delta = stamp.astimezone(dt.timezone.utc) - epoch
        ns = (delta.days * 86400 + delta.seconds) * NS + int((fraction or '.0')[1:].ljust(9, '0'))
        return [ns, ns + precision], precision


def parse_load(text):
    fields = dict(KV.findall(text.split('[OFFLOAD-LOAD-PROF]', 1)[1]))
    if not fields:
        raise ValueError('empty LOAD record')
    missing_identity = [name for name in ('req', 'pid', 'dp_rank') if name not in fields]
    fields['missing_identity'] = missing_identity
    fields.setdefault('status', 'not measured')
    for name in ('pid', 'dp_rank', 'rank', 'hbm', 'lmc', 'retrieved', 'chunks', 'windows',
                 'in_place_windows', 'total_bytes', 'unpack_runs'):
        if name in fields:
            fields[name] = int(fields[name])
            if fields[name] < 0 and name not in ('dp_rank', 'rank'):
                raise ValueError('negative LOAD ' + name)
    for name in ('get_ms', 'unpack_ms', 'retrieve_ms', 'total_ms', 'effective_gbps'):
        if name in fields:
            fields[name] = float(fields[name])
            if not math.isfinite(fields[name]) or fields[name] < 0:
                raise ValueError('invalid LOAD ' + name)
    for name in ('req', 'pid', 'dp_rank'):
        fields.setdefault(name, None)
    if fields.get('hbm', 0) > fields.get('lmc', math.inf):
        raise ValueError('LOAD cursor range reversed')
    return fields


def parse_schedule(text):
    match = SCHEDULE.search(text)
    if not match:
        raise ValueError('incomplete schedule record')
    nr, nt, done, new, requests = match.groups()
    done, new, requests = [ast.literal_eval(x) for x in (done, new, requests)]
    if not isinstance(requests, (tuple, list)):
        raise ValueError('request IDs must be a sequence')
    if len(done) != int(nr) or len(new) != int(nr) or len(requests) != int(nr):
        raise ValueError('schedule lengths disagree')
    if any(type(x) is not int or x < 0 for x in done + new) or sum(new) != int(nt):
        raise ValueError('schedule token counts disagree or invalid')
    if any(type(x) not in (int, str) for x in requests) or len(set(map(str, requests))) != len(requests):
        raise ValueError('invalid or duplicated request IDs within schedule')
    result = dict(nreq=int(nr), new_tokens=int(nt), done=done, new=new, req_ids=list(map(str, requests)))
    # Newer formats may provide identity. Legacy formats can use same-host engine request notes.
    extra = dict(KV.findall(text))
    for field in ('pid', 'dp_rank'):
        if field in extra:
            result[field] = int(extra[field])
    return result


def read_logs(inputs, *, log_date=None, log_timezone=None):
    records = {k: [] for k in ('load', 'promote', 'schedule', 'worker')}
    sources, errors = [], []
    for item in inputs:
        spec = descriptor(item)
        path, node = spec['path'], spec['node']
        clock = LogClock(spec.get('log_date', log_date), spec.get('log_timezone', log_timezone))
        counts, stamped, previous_time = Counter(), None, None
        initial_errors = len(errors)
        try:
            source = dict(source_identity(path), node=node, instance=spec.get('instance'),
                          log_date=spec.get('log_date', log_date), log_timezone=spec.get('log_timezone', log_timezone))
            for number, raw in binary_lines(path):
                line = ANSI.sub('', raw.decode(errors='replace'))
                stamps = list(STAMP.finditer(line))
                chunks = [(m, line[m.end():stamps[i+1].start() if i+1 < len(stamps) else len(line)])
                          for i, m in enumerate(stamps)]
                if not stamps and any(marker in line for marker in MARKERS):
                    # Legacy logs without a timestamp are still parsed with missing time explicitly represented.
                    chunks = [(None, line)]
                for match, body in chunks:
                    interval, precision = None, None
                    try:
                        if match:
                            interval, precision = clock.interval(match)
                            if interval:
                                if previous_time is not None and interval[0] < previous_time:
                                    counts['backward_timestamp_records'] += 1
                                previous_time = interval[0]
                                stamped = [min(stamped[0], interval[0]), max(stamped[1], interval[1])] if stamped else interval.copy()
                        if not any(marker in body for marker in MARKERS):
                            continue
                        common = dict(node=node, instance=spec.get('instance'), source=dict(path=path, line=number,
                                      column=match.start() if match else 0), time_ns=interval,
                                      time_precision_ns=precision, process_instance=spec.get('process_instance'))
                        if '[OFFLOAD-LOAD-PROF]' in body:
                            kind, data = 'load', parse_load(body)
                        elif '[OFFLOAD-PROMOTE]' in body:
                            p = PROMOTE.search(body)
                            if not p:
                                raise ValueError('incomplete PROMOTE record')
                            req, a, b, nt = p.groups()
                            data = dict(req=req, hbm=int(a), lmc=int(b), gpu_indexed_tokens=int(nt))
                            fields = dict(KV.findall(body))
                            for key in ('pid', 'dp_rank'):
                                if key in fields:
                                    data[key] = int(fields[key])
                            kind = 'promote'
                        elif 'Scheduled prefill batch:' in body:
                            kind, data = 'schedule', parse_schedule(body)
                        else:
                            kind, data = 'worker', dict(KV.findall(body))
                            for key in ('pid', 'dp_rank', 'load_workers'):
                                if key in data:
                                    data[key] = int(data[key])
                        counts[kind] += 1
                        records[kind].append(dict(common, **data))
                    except (ValueError, SyntaxError, TypeError) as exc:
                        errors.append(dict(node=node, path=path, line=number, column=match.start() if match else 0,
                                           error=str(exc), text=body[:500]))
            source.update(record_counts=dict(counts), observed_log_interval_ns=stamped, parse_errors=len(errors)-initial_errors, midnight_rollovers=clock.rollovers,
                          complete_capture=spec.get('complete_capture', 'not measured'),
                          declared_coverage_ns=spec.get('coverage_ns'),
                          sampling=spec.get('sampling', 'not measured'))
            sources.append(source)
        except OSError as exc:
            errors.append(dict(node=node, path=path, error=str(exc)))
    return records, sources, errors


def _decoder():
    path = Path(__file__).resolve().parents[1] / 'runtime' / 'atom_sysprof_spans.py'
    spec = importlib.util.spec_from_file_location('_prefill_flow_spans', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.decode


def read_spans(inputs, decoder=None):
    """Decode every lifetime so the runtime decoder's last-life default cannot hide PID reuse."""
    decoder = decoder or _decoder()
    processes, errors = [], []
    for item in inputs:
        spec = descriptor(item)
        try:
            source = source_identity(spec['path'])
            scan_cache = {}
            header = decoder(spec['path'], headers_only=True, count_before=False, scan_cache=scan_cache)
            lives = header['stats'].get('lives', [])
            choices = [spec['life']] if 'life' in spec else list(range(len(lives)))
            if not choices:
                errors.append(dict(node=spec['node'], path=spec['path'], error=header['stats'].get('error') or 'no span lifetime'))
            for life in choices:
                d = decoder(spec['path'], life=life, count_before=False, scan_cache=scan_cache)
                meta, stat = d['meta'], d['stats']
                process_id = f"{meta.get('pid')}:{meta.get('start_ticks')}:{stat.get('life')}:{source['sha256'][:16]}"
                result = dict(node=spec['node'], instance=spec.get('instance'), pid=meta.get('pid'),
                              ppid=meta.get('ppid'), start_ticks=meta.get('start_ticks'),
                              process_instance=process_id, dp_rank=spec.get('dp_rank'), role=meta.get('role'),
                              source=source, life=stat.get('life'), recorded_host=meta.get('host'),
                              lifetime_source='runtime pid/start_ticks, input digest and lifetime block',
                              recorded_labels=[t['label'] for t in meta.get('targets', []) if t.get('label') and 'fid' in t and 'refused' not in t],
                              decode_stats=stat, spans=[], notes=[], note_diagnostics=[],
                              mono_to_epoch_ns=d['mono_to_epoch'], threads=d['threads'],
                              metadata_errors=meta.get('errors'), arg_faults=meta.get('arg_faults'),
                              threads_overflow=meta.get('threads_overflow'),
                              tracepoint_dropped=meta.get('tp_dropped'),
                              expected_worker_processes=spec.get('expected_worker_processes'))
                if result['dp_rank'] is not None:
                    result['dp_rank'] = int(result['dp_rank'])
                offset = d['mono_to_epoch']
                anchors = d.get('anchors', [])
                residuals = [r-m-offset for m, r, _ in anchors] if offset is not None else []
                result['anchor_offset_residual_ns'] = dict(min=min(residuals), max=max(residuals)) if residuals else None
                result['observed_anchor_interval_ns'] = [min(a[1] for a in anchors), max(a[1] for a in anchors)] if anchors else None
                if offset is not None:
                    for i in range(len(d['slices'])):
                        slot, label, ts, duration, depth, flag, cpu = d['slices'][i]
                        if label in SPAN_LABELS:
                            result['spans'].append(dict(label=label, slot=slot, start_ns=ts+offset,
                                end_ns=ts+duration+offset, flag=flag, cpu_ns=cpu, depth=depth,
                                args=d['slices'].args_of(i), source_slice=i))
                    for i in range(len(d['notes'])):
                        ts, slot, kind, a, b = d['notes'][i]
                        name = d['notes'].name(i)
                        if name == 'load.identity_unsupported':
                            result['note_diagnostics'].append(dict(name=name, time_ns=ts+offset,
                                slot=slot, kind=kind, terminal_kind=a, b=b, source_note=i))
                        elif name in NOTE_LABELS:
                            result['notes'].append(dict(name=name, req=str(a), time_ns=ts+offset,
                                                       slot=slot, kind=kind, a=a, b=b, source_note=i))
                if stat.get('error'):
                    errors.append(dict(node=spec['node'], path=spec['path'], life=life, error=stat['error']))
                processes.append(result)
        except (OSError, ValueError, TypeError) as exc:
            errors.append(dict(node=spec['node'], path=spec['path'], error=str(exc)))
    return processes, errors


def read_metrics(inputs):
    import json
    from hostview.metrics_summary import series_key

    rows, sources, errors = [], [], []
    for item in inputs:
        spec = descriptor(item)
        try:
            sources.append(dict(source_identity(spec['path']), node=spec['node'], instance=spec.get('instance')))
            for number, raw in binary_lines(spec['path']):
                try:
                    row = json.loads(raw, parse_float=Decimal)
                    if not isinstance(row, dict) or 't' not in row:
                        raise ValueError('raw scrape requires timestamp t')
                    stamp = int(Decimal(str(row['t'])) * NS)
                    common = dict(node=spec['node'], recorded_node=row.get('node'), instance=spec.get('instance'),
                                  target=row.get('target'), time_ns=stamp, source=dict(path=spec['path'], line=number))
                    payload = row.get('m')
                    failed = bool(row.get('error')) or not isinstance(payload, dict)
                    payload = payload if isinstance(payload, dict) else {}
                    observed_keys = set()
                    invalid_keys = []
                    for key, value in payload.items():
                        if not isinstance(key, str) or not (key.startswith('atom:prefill_admission_stops_total') or
                                key.startswith('atom:prefill_admission_gate_seconds_total')):
                            continue
                        try:
                            name, labels = series_key(key)
                            canonical = (name, labels)
                            if canonical in observed_keys:
                                raise ValueError('duplicate canonical gate series')
                            if isinstance(value, bool):
                                raise ValueError('invalid boolean gate counter')
                            value = Decimal(str(value))
                            if not value.is_finite() or value < 0:
                                raise ValueError('invalid gate counter')
                            observed_keys.add(canonical)
                            rows.append(dict(common, kind='metric', metric=name, labels=dict(labels), value=value))
                        except (ValueError, TypeError, ArithmeticError) as exc:
                            invalid_keys.append(key)
                            errors.append(dict(node=spec['node'], path=spec['path'], line=number, error=str(exc), metric=key))
                    rows.append(dict(common, kind='scrape', failed=failed, series_keys=observed_keys, invalid_keys=invalid_keys))
                except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
                    errors.append(dict(node=spec['node'], path=spec['path'], line=number, error=str(exc)))
        except OSError as exc:
            errors.append(dict(node=spec['node'], path=spec['path'], error=str(exc)))
    return rows, sources, errors

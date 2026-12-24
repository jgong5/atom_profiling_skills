"""Summarize captured relay phase traces and join explicitly identified slowest RPCs."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import re


MARKERS = {
    'requester': '[STORE-RELAY-REQUESTER-TRACE]',
    'owner': '[STORE-RELAY-OWNER-TRACE]',
}
MARKER = re.compile('|'.join(re.escape(value) for value in MARKERS.values()))
ROLE = {value: key for key, value in MARKERS.items()}
ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
TIMINGS = {
    'requester': (
        'wall_ns', 'queue_ns', 'plan_ns', 'plan_publish_wait_ns', 'scheduler_idle_ns',
        'round_wall_sum_ns', 'round_completion_lock_wait_sum_ns', 'lookup_sum_ns',
        'outbound_slot_wait_sum_ns', 'requester_copy_in_sum_ns', 'owner_rpc_sum_ns',
        'requester_copy_out_sum_ns', 'fence_sum_ns', 'max_rpc_ns', 'fallback_ns',
    ),
    'owner': (
        'handler_wall_ns', 'queue_wait_ns', 'enter_ns', 'regions_lock_ns',
        'validate_lookup_ns', 'open_segment_ns', 'inbound_slot_wait_ns',
        'one_hop_map_ns', 'one_hop_copy_ns', 'copy_sum_ns', 'engine_sum_ns',
    ),
}
COUNTERS = {
    'requester': (
        'bytes', 'transfers', 'rounds_planned', 'rounds_started', 'rounds_completed',
        'rounds_succeeded', 'round_bound', 'peak_concurrent',
        'dispatch_running_rounds_max', 'dispatch_running_operations_max',
        'rpc_calls', 'direct_rpc_calls',
    ),
    'owner': ('bytes_requested', 'pieces', 'owner_rounds'),
}
IDS = {
    'requester': ('operation_id', 'task_id', 'parent_task_id', 'api_call_id',
                  'batch_get_call_id', 'max_rpc_sequence', 'submit_ns', 'completed_ns'),
    'owner': ('sequence', 'handler_begin_ns', 'handler_end_ns'),
}
FLAGS = {
    'requester': ('fallback',),
    'owner': ('queue_observed', 'direct', 'one_hop', 'ok', 'direct_failed'),
}
ID_FIELD = {'requester': 'operation_id', 'owner': 'sequence'}
IDENTITY_FIELDS = ['node', 'process_namespace', 'pid', 'requester', 'id']


class Pairs(list):
    """Keep JSON object pairs until identities and duplicate keys are checked."""


class InvalidConstant(str):
    pass


DECODER = json.JSONDecoder(object_pairs_hook=Pairs, parse_constant=InvalidConstant)


def plain(value):
    if isinstance(value, Pairs):
        keys = [key for key, _ in value]
        if len(keys) != len(set(keys)):
            raise ValueError('duplicate JSON key')
        return {key: plain(item) for key, item in value}
    if isinstance(value, list):
        return [plain(item) for item in value]
    if isinstance(value, InvalidConstant) or (isinstance(value, float) and not math.isfinite(value)):
        raise ValueError('nonfinite JSON number')
    return value


def integer(value, name, minimum=0):
    if type(value) is not int or (minimum is not None and value < minimum):
        raise ValueError(f'invalid integer {name}')
    return value


def normalize(role, data):
    """Preserve extension fields so differences also participate in conflicts."""
    if not isinstance(data, dict):
        raise ValueError('trace must be a JSON object')
    if integer(data.get('schema_version'), 'schema_version') != 1:
        raise ValueError('unsupported schema_version')
    if data.get('clock_domain') != 'CLOCK_MONOTONIC':
        raise ValueError('unsupported clock_domain')
    integer(data.get('pid'), 'pid', 1)
    if data['pid'] > 2**31 - 1:
        raise ValueError('pid exceeds native signed 32-bit range')
    if type(data.get('requester')) is not str or not data['requester'].strip():
        raise ValueError('missing requester identity')
    if data.get('op') not in ('READ', 'WRITE'):
        raise ValueError('invalid op')
    for field in (*TIMINGS[role], *COUNTERS[role], *IDS[role]):
        integer(data.get(field), field)
        if data[field] > 2**64 - 1:
            raise ValueError(f'{field} exceeds native unsigned 64-bit range')
    integer(data[ID_FIELD[role]], ID_FIELD[role], 1)
    for field in FLAGS[role]:
        if type(data.get(field)) is not bool:
            raise ValueError(f'invalid boolean {field}')
    if role == 'requester':
        integer(data.get('result'), 'result', None)
        if not -(2**31) <= data['result'] < 2**31:
            raise ValueError('result exceeds native signed 32-bit range')
        begin, end, wall = 'submit_ns', 'completed_ns', 'wall_ns'
        if data['direct_rpc_calls'] > data['rpc_calls']:
            raise ValueError('direct_rpc_calls exceeds rpc_calls')
        if data['rpc_calls'] == 0 and (data['max_rpc_sequence'] or data['max_rpc_ns']):
            raise ValueError('max RPC recorded without rpc_calls')
        if data['rpc_calls'] and not data['max_rpc_sequence']:
            raise ValueError('rpc_calls without explicit max_rpc_sequence')
    else:
        integer(data.get('device'), 'device', -1)
        if data['device'] > 2**31 - 1:
            raise ValueError('device exceeds native signed 32-bit range')
        begin, end, wall = 'handler_begin_ns', 'handler_end_ns', 'handler_wall_ns'
    if not data[begin] or data[end] < data[begin] or data[wall] != data[end] - data[begin]:
        raise ValueError('inconsistent monotonic interval')
    return data


def identity_candidates(role, pairs, node, namespace):
    """Recover all typed top-level IDs from decoded objects, even duplicate-key ones."""
    if not isinstance(pairs, Pairs):
        return []
    fields = ('pid', 'requester', ID_FIELD[role])
    values = []
    for field in fields:
        vals = {v for k, v in pairs if k == field and
                ((field == 'requester' and type(v) is str and v.strip()) or
                 (field != 'requester' and type(v) is int and v > 0))}
        values.append(sorted(vals))
    # Bound work on adversarial repeated keys. The caller invalidates this
    # entire input namespace if a decoded object cannot be enumerated safely.
    if math.prod(map(len, values)) > 256:
        raise ValueError('too many identity candidates')
    return [(node, namespace, *parts) for parts in itertools.product(*values)]


def join_candidates(role, pairs):
    """A malformed record can still name an RPC even when its PID is missing."""
    if not isinstance(pairs, Pairs):
        return []
    sequence_field = 'max_rpc_sequence' if role == 'requester' else 'sequence'
    requesters = {v for k, v in pairs if k == 'requester' and type(v) is str and v.strip()}
    sequences = {v for k, v in pairs if k == sequence_field and type(v) is int and v > 0}
    if len(requesters) * len(sequences) > 256:
        raise ValueError('too many join-key candidates')
    return list(itertools.product(sorted(requesters), sorted(sequences)))


def identity_dict(key, role):
    result = dict(zip(IDENTITY_FIELDS, key))
    result[ID_FIELD[role]] = result.pop('id')
    return result


def read_logs(logs, *, namespaces=None, source_limit=8, detail_limit=64):
    namespaces = namespaces or {}
    groups = {role: {} for role in MARKERS}
    blocked = {role: set() for role in MARKERS}
    blocked_join_keys = {role: set() for role in MARKERS}
    blocked_namespaces = set()
    seen, errors, error_count, unidentified, unidentified_rpc = Counter(), [], 0, 0, 0
    for node, path in logs:
        namespace = namespaces.get(node, node)
        path = Path(path)
        opener = gzip.open if path.suffix == '.gz' else open
        # Binary LF iteration keeps physical line numbers stable with embedded
        # carriage-return progress output. CR fragments get a separate index.
        with opener(path, 'rb') as stream:
            for number, physical in enumerate(stream, 1):
                for fragment_number, raw in enumerate(physical.split(b'\r'), 1):
                    fragment = ANSI.sub('', raw.decode('utf-8', errors='replace'))
                    matches = list(MARKER.finditer(fragment))
                    for index, match in enumerate(matches):
                        role = ROLE[match.group()]
                        seen[role] += 1
                        source = {'path': str(path), 'line': number, 'fragment': fragment_number}
                        end = matches[index + 1].start() if index + 1 < len(matches) else len(fragment)
                        payload = fragment[match.end():end].strip()
                        identities, join_keys = [], []
                        try:
                            raw.decode('utf-8', errors='strict')
                            pairs, stop = DECODER.raw_decode(payload)
                            try:
                                join_keys = join_candidates(role, pairs)
                                identities = identity_candidates(role, pairs, node, namespace)
                            except ValueError:
                                blocked_namespaces.add((role, node, namespace))
                                raise
                            if len(matches) != 1:
                                raise ValueError('interleaved or multiple relay markers in one CR fragment')
                            if payload[stop:].strip():
                                raise ValueError('trailing text after trace JSON')
                            data = normalize(role, plain(pairs))
                            key = (node, namespace, data['pid'], data['requester'], data[ID_FIELD[role]])
                            group = groups[role].setdefault(key, {
                                'data': data, 'observations': 0, 'sources': [],
                                'fingerprints': set(), 'variants': [], 'join_keys': set(),
                            })
                            group['observations'] += 1
                            if len(group['sources']) < source_limit:
                                group['sources'].append(source)
                            fingerprint = hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).digest()
                            if fingerprint not in group['fingerprints'] and len(group['variants']) < 3:
                                group['variants'].append(data)
                            group['fingerprints'].add(fingerprint)
                            if role == 'requester' and data['max_rpc_sequence']:
                                group['join_keys'].add((data['requester'], data['max_rpc_sequence']))
                        except (ValueError, TypeError, RecursionError) as error:
                            error_count += 1
                            blocked[role].update(identities)
                            blocked_join_keys[role].update(join_keys)
                            unidentified += not bool(identities)
                            unidentified_rpc += not bool(join_keys)
                            if len(errors) < detail_limit:
                                errors.append({'role': role, 'node': node, 'process_namespace': namespace,
                                               **source, 'error': str(error),
                                               'identities': [identity_dict(key, role) for key in identities],
                                               'join_keys': [{'requester': uuid, 'sequence': seq} for uuid, seq in join_keys]})
    return groups, blocked, blocked_join_keys, blocked_namespaces, {
        'records_seen': {role: seen[role] for role in MARKERS},
        'parse_error_count': error_count, 'parse_errors': errors,
        'parse_errors_omitted': error_count - len(errors),
        'errors_without_recoverable_identity': unidentified,
        'errors_without_recoverable_join_key': unidentified_rpc,
    }


def stats(values, *, nanoseconds=False):
    values = list(values)
    known = sorted(value for value in values if value is not None)
    suffix = '_ns' if nanoseconds else ''
    result = {'count': len(known), 'missing_count': len(values) - len(known)}
    result.update({key + suffix: value for key, value in {
        'sum': sum(known) if known else None,
        'mean': sum(known) / len(known) if known else None,
        'p50': known[math.ceil(len(known) * .5) - 1] if known else None,
        'p99': known[math.ceil(len(known) * .99) - 1] if known else None,
        'max': known[-1] if known else None,
    }.items()})
    return result


def timing(role, data, field):
    if role == 'owner' and field == 'queue_wait_ns' and not data['queue_observed']:
        return None
    if role == 'requester' and field == 'max_rpc_ns' and not data['rpc_calls']:
        return None
    return data[field]


def summarize(rows, *, per_process=False):
    cohorts = defaultdict(list)
    for role, key, group in rows:
        data = group['data']
        result = data['result'] if role == 'requester' else ('ok' if data['ok'] else 'error')
        cohort = (role, data['op'], result)
        if per_process:
            cohort += key[:3]
        cohorts[cohort].append(data)
    result = []
    for key, data in sorted(cohorts.items(), key=lambda item: str(item[0])):
        role, op, outcome = key[:3]
        row = {'role': role, 'op': op, 'result': outcome, 'count': len(data),
               'timings': {field: stats((timing(role, d, field) for d in data), nanoseconds=True)
                           for field in TIMINGS[role]},
               'counters': {field: stats(d[field] for d in data) for field in COUNTERS[role]},
               'flags': {field: dict(Counter(str(d[field]).lower() for d in data)) for field in FLAGS[role]}}
        if per_process:
            row.update(zip(('node', 'process_namespace', 'pid'), key[3:]))
        result.append(row)
    return result


def analyze(logs, *, namespaces=None, join_limit=100, detail_limit=64, source_limit=8):
    logs = [(node, Path(path)) for node, path in logs]
    namespaces = namespaces or {}
    for name, value in (('join_limit', join_limit), ('detail_limit', detail_limit), ('source_limit', source_limit)):
        integer(value, name)
    for node, _path in logs:
        if not isinstance(node, str) or not node or not isinstance(namespaces.get(node, node), str) or not namespaces.get(node, node):
            raise ValueError('input node and process namespace must be nonempty strings')
    if set(namespaces) - {node for node, _ in logs}:
        raise ValueError('namespace must name an input node')
    groups, blocked, blocked_join_keys, blocked_namespaces, diagnostics = read_logs(
        logs, namespaces=namespaces, source_limit=source_limit, detail_limit=detail_limit)

    def issues(role, key):
        group = groups[role].get(key)
        result = []
        if group and len(group['fingerprints']) > 1:
            result.append('conflicting_records')
        if key in blocked[role]:
            result.append('malformed_record_same_identity')
        if (role, *key[:2]) in blocked_namespaces:
            result.append('unresolved_identity_overflow_in_namespace')
        return result

    def reference(role, key, *, data=False):
        group = groups[role].get(key)
        row = {'identity': identity_dict(key, role), 'issues': issues(role, key),
               'observations': group['observations'] if group else 0,
               'distinct_variants': len(group['fingerprints']) if group else 0,
               'sources': group['sources'] if group else [],
               'sources_omitted': max(0, group['observations'] - len(group['sources'])) if group else 0}
        if data:
            row['data'] = group['data'] if group and not row['issues'] else None
        return row

    trusted = [(role, key, group) for role in MARKERS for key, group in groups[role].items() if not issues(role, key)]
    diagnostics['identical_duplicates'] = {
        role: sum(group['observations'] - len(group['fingerprints']) for group in groups[role].values())
        for role in MARKERS}
    for name, predicate in (
            ('duplicates', lambda role, key, group: group['observations'] > len(group['fingerprints'])),
            ('conflicts', lambda role, key, group: len(group['fingerprints']) > 1)):
        rows = []
        count = 0
        for role in MARKERS:
            for key, group in sorted(groups[role].items()):
                if predicate(role, key, group):
                    count += 1
                    if len(rows) < detail_limit:
                        row = {'role': role, **reference(role, key)}
                        if name == 'conflicts':
                            row['variants'] = group['variants']
                            row['variants_omitted'] = len(group['fingerprints']) - len(group['variants'])
                        rows.append(row)
        diagnostics[name] = rows
        diagnostics[name + '_identity_count'] = count
        diagnostics[name + '_omitted'] = count - len(rows)
    diagnostics['coverage'] = {
        role: {'valid_observations': sum(g['observations'] for g in groups[role].values()),
               'parsed_identities': len(groups[role]),
               'trusted_identities': sum(r == role for r, _, _ in trusted),
               'malformed_identities': len(blocked[role])}
        for role in MARKERS}
    diagnostics['blocked_namespaces'] = [list(key) for key in sorted(blocked_namespaces)]
    diagnostics['malformed_join_key_count'] = {role: len(keys) for role, keys in blocked_join_keys.items()}

    owners = defaultdict(set)
    requester_keys = defaultdict(set)
    for key in set(groups['owner']) | blocked['owner']:
        owners[key[3:]].add(key)
    for key, group in groups['requester'].items():
        # Keep keys from every variant, including those omitted from examples.
        for join_key in group['join_keys']:
            requester_keys[join_key].add(key)
    joins, join_counts = [], Counter()
    ordered = sorted(groups['requester'], key=lambda key: (
        bool(issues('requester', key)),
        -groups['requester'][key]['data']['max_rpc_ns'] if not issues('requester', key) else 0, key))
    for key in ordered:
        data = groups['requester'][key]['data']
        join_key = (data['requester'], data['max_rpc_sequence'])
        candidates = sorted(owners.get(join_key, ())) if data['rpc_calls'] else []
        owner = None
        if issues('requester', key):
            status = 'invalid_requester'
        elif not data['rpc_calls']:
            status = 'no_rpc'
        elif join_key in blocked_join_keys['requester'] or any(role == 'requester' for role, _, _ in blocked_namespaces):
            status = 'invalid_requester_reference'
        elif len(requester_keys[join_key]) > 1:
            status = 'ambiguous_requester_reference'
        elif any(role == 'owner' for role, _, _ in blocked_namespaces):
            status = 'unresolved_owner_namespace'
        elif join_key in blocked_join_keys['owner']:
            status = 'invalid_owner'
        elif not candidates:
            status = 'owner_unobserved'
        elif len(candidates) > 1:
            status = 'ambiguous_owner'
        elif issues('owner', candidates[0]):
            status = 'invalid_owner'
        elif groups['owner'][candidates[0]]['data']['op'] != data['op']:
            status = 'op_mismatch'
        else:
            status = 'matched'
            owner = reference('owner', candidates[0], data=True)
        join_counts[status] += 1
        if len(joins) < join_limit:
            invalid_requester = status == 'invalid_requester'
            joins.append({'requester': reference('requester', key, data=True),
                          'join_key': {'requester': join_key[0], 'sequence': join_key[1]}
                          if data['rpc_calls'] and not invalid_requester else None,
                          'status': status, 'owner': owner,
                          'malformed_requester_reference': None if invalid_requester else join_key in blocked_join_keys['requester'],
                          'malformed_owner_reference': None if invalid_requester else join_key in blocked_join_keys['owner'],
                          'owner_candidate_count': None if invalid_requester else len(candidates),
                          'owner_candidates': [] if invalid_requester else
                          [reference('owner', candidate) for candidate in candidates[:detail_limit]],
                          'owner_candidates_omitted': None if invalid_requester else max(0, len(candidates) - detail_limit)})
    return {
        'schema_version': 1,
        'inputs': [{'node': node, 'process_namespace': namespaces.get(node, node), 'path': str(path)} for node, path in logs],
        'quantile_method': 'nearest_rank',
        'data_quality': 'issues_present' if diagnostics['parse_error_count'] or diagnostics['conflicts_identity_count'] or
                        any(join_counts[name] for name in ('op_mismatch', 'ambiguous_owner', 'ambiguous_requester_reference'))
                        else 'no_observed_parse_or_identity_conflict',
        'limits': {'join_details': join_limit, 'diagnostic_details': detail_limit,
                   'sources_per_identity': source_limit, 'variants_per_conflict': 3},
        'diagnostics': diagnostics,
        'summary': summarize(trusted), 'process_summary': summarize(trusted, per_process=True),
        'records': {role: {'identity_count': len(groups[role]),
                           'details': [reference(role, key, data=True) for key in sorted(groups[role])[:detail_limit]],
                           'details_omitted': max(0, len(groups[role]) - detail_limit)} for role in MARKERS},
        'joins': {'counts': dict(join_counts), 'details': joins,
                  'details_omitted': len(ordered) - len(joins),
                  'detail_order': 'valid requesters by descending max_rpc_ns, then identity. Invalid requester identities last'},
        'limitations': [
            'Input node and process namespace labels are supplied by the caller. Keep one process lifetime per label and PID. Separate boots and restarts.',
            'Only requester UUID and explicit max_rpc_sequence identify an owner candidate. No time-proximity or cross-host monotonic timestamp matching is performed.',
            'Only the slowest recorded RPC of each requester operation can be joined. Other RPCs remain unassociated.',
            'Owner absence remains unknown. Threshold filtering can omit every owner RPC of a slow requester operation.',
            'Failed operations are also emitted. Observed slow-log bytes and distributions cannot estimate overall traffic or throughput gains.',
            'Round phase sums accumulate work that can overlap across concurrent rounds. They are never summed into wall-time shares.',
            'owner_rpc_sum_ns includes connection, transport, owner queue and execution, and response consumption. It does not isolate network time.',
            'peak_concurrent is within one operation. Dispatch maxima are sampled scheduler states for traced operations and do not establish device concurrency or a full-run peak.',
            'queue_wait_ns with queue_observed=false is unknown. Its raw zero placeholder is retained only in record data.',
            'Malformed records with recoverable identities block those identities. Recoverable RPC keys also block unique joins when a PID is missing. Unrecoverable malformed JSON cannot rule out additional candidates and is counted explicitly.',
            'Identical valid repeats are counted once. Conflicting or identified malformed records are excluded from distributions and unique joins.',
            'This tool does not parse transfer-parent records, sum nested transfer bytes, estimate instrumentation overhead, or predict optimization benefit.',
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log', action='append', required=True, metavar='NODE=PATH',
                        help='captured plain or gzip log with explicit input domain, repeatable')
    parser.add_argument('--namespace', action='append', default=[], metavar='NODE=NAME',
                        help='PID namespace and process lifetime label, defaults to the input node label')
    parser.add_argument('--join-limit', type=int, default=100)
    parser.add_argument('--detail-limit', type=int, default=64)
    parser.add_argument('--source-limit', type=int, default=8)
    parser.add_argument('-o', '--output', type=Path)
    args = parser.parse_args(argv)
    logs, namespaces = [], {}
    for value in args.log:
        node, separator, path = value.partition('=')
        if not separator or not node or not path:
            parser.error('--log needs NODE=PATH')
        logs.append((node, Path(path)))
    for value in args.namespace:
        node, separator, namespace = value.partition('=')
        if not separator or not node or not namespace or node in namespaces:
            parser.error('--namespace needs one NODE=NAME per input node')
        namespaces[node] = namespace
    try:
        report = analyze(logs, namespaces=namespaces, join_limit=args.join_limit,
                         detail_limit=args.detail_limit, source_limit=args.source_limit)
        payload = json.dumps(report, indent=2, allow_nan=False) + '\n'
        if args.output:
            args.output.write_text(payload)
        else:
            print(payload, end='')
    except (ValueError, OSError) as error:
        parser.error(str(error))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

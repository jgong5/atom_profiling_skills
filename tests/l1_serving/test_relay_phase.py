"""CPU-only trace fixtures check identity, provenance and unknown measurements."""

import copy
import gzip
import json

import pytest

from hostview.relay_phase import COUNTERS, FLAGS, IDS, MARKERS, TIMINGS, analyze, main, normalize, stats


def requester(**extra):
    data = {field: 0 for field in (*TIMINGS['requester'], *COUNTERS['requester'], *IDS['requester'])}
    data.update(schema_version=1, clock_domain='CLOCK_MONOTONIC', pid=101,
                requester='123456-987654', operation_id=1, op='READ',
                submit_ns=1000, completed_ns=1100, wall_ns=100,
                rpc_calls=1, max_rpc_sequence=7, max_rpc_ns=50,
                rounds_planned=1, rounds_started=1, rounds_completed=1,
                rounds_succeeded=1, peak_concurrent=1, round_bound=1,
                round_wall_sum_ns=90, owner_rpc_sum_ns=50, bytes=1024,
                fallback=False, result=0)
    data.update(extra)
    return 'requester', data


def owner(**extra):
    data = {field: 0 for field in (*TIMINGS['owner'], *COUNTERS['owner'], *IDS['owner'])}
    data.update({field: False for field in FLAGS['owner']})
    data.update(schema_version=1, clock_domain='CLOCK_MONOTONIC', pid=202,
                requester='123456-987654', sequence=7, op='READ',
                handler_begin_ns=5000, handler_end_ns=5030, handler_wall_ns=30,
                queue_wait_ns=4, queue_observed=True, device=-1, ok=True,
                bytes_requested=1024, pieces=1, owner_rounds=1)
    data.update(extra)
    return 'owner', data


def line(row):
    role, data = row
    return MARKERS[role] + ' ' + json.dumps(data)


def log(tmp_path, rows, name='server.log'):
    path = tmp_path / name
    path.write_text('\n'.join(row if isinstance(row, str) else line(row) for row in rows) + '\n')
    return path


def run(tmp_path, rows, **kwargs):
    return analyze([('node-a', log(tmp_path, rows))], **kwargs)


def summary(report, role, result=None):
    return next(row for row in report['summary'] if row['role'] == role and (result is None or row['result'] == result))


def test_cross_node_join_uses_only_explicit_identity_and_keeps_sources(tmp_path):
    a = log(tmp_path, [requester()], 'p.log')
    b = log(tmp_path, [owner(handler_begin_ns=5, handler_end_ns=35)], 'd.log')
    report = analyze([('P', a), ('D', b)], namespaces={'P': 'prefill-boot1', 'D': 'owner-boot2'})
    assert report['joins']['counts'] == {'matched': 1}
    row = report['joins']['details'][0]
    assert row['requester']['identity'] == {
        'node': 'P', 'process_namespace': 'prefill-boot1', 'pid': 101,
        'requester': '123456-987654', 'operation_id': 1}
    assert row['owner']['identity']['node'] == 'D'
    assert row['owner']['identity']['process_namespace'] == 'owner-boot2'
    assert row['owner']['sources'] == [{'path': str(b), 'line': 1, 'fragment': 1}]
    assert row['owner']['data']['handler_begin_ns'] < row['requester']['data']['submit_ns']
    assert 'network_ns' not in row


@pytest.mark.parametrize('changed', [{'requester': 'other'}, {'sequence': 8}])
def test_no_match_by_time_proximity(tmp_path, changed):
    report = run(tmp_path, [requester(), owner(handler_begin_ns=1010, handler_end_ns=1040, **changed)])
    assert report['joins']['counts'] == {'owner_unobserved': 1}
    assert report['joins']['details'][0]['owner'] is None
    assert report['joins']['details'][0]['owner_candidate_count'] == 0


def test_missing_owner_and_unobserved_queue_remain_unknown(tmp_path):
    report = run(tmp_path, [requester(), owner(sequence=8, queue_observed=False, queue_wait_ns=0)])
    assert report['joins']['details'][0]['owner'] is None
    metric = summary(report, 'owner')['timings']['queue_wait_ns']
    assert metric == {'count': 0, 'missing_count': 1, 'sum_ns': None, 'mean_ns': None,
                      'p50_ns': None, 'p99_ns': None, 'max_ns': None}
    assert report['records']['owner']['details'][0]['data']['queue_wait_ns'] == 0


def test_identical_duplicates_count_once_with_bounded_provenance(tmp_path):
    report = run(tmp_path, [requester()] * 5 + [owner()] * 4, source_limit=2)
    assert report['diagnostics']['identical_duplicates'] == {'requester': 4, 'owner': 3}
    assert report['diagnostics']['duplicates_identity_count'] == 2
    assert summary(report, 'owner')['count'] == summary(report, 'requester')['count'] == 1
    row = report['joins']['details'][0]
    assert row['status'] == 'matched'
    assert row['requester']['observations'] == 5
    assert len(row['requester']['sources']) == 2
    assert row['requester']['sources_omitted'] == 3


@pytest.mark.parametrize('role', ['requester', 'owner'])
def test_conflicts_never_pick_a_representative_for_join_or_distribution(tmp_path, role):
    rows = [requester(), owner()]
    changed = copy.deepcopy(rows[0 if role == 'requester' else 1])
    changed[1]['extension'] = 'different'
    report = run(tmp_path, rows + [changed])
    assert report['diagnostics']['conflicts_identity_count'] == 1
    conflict = report['diagnostics']['conflicts'][0]
    assert conflict['role'] == role and conflict['distinct_variants'] == 2
    assert len(conflict['sources']) == 2
    assert not any(row['role'] == role for row in report['summary'])
    row = report['joins']['details'][0]
    assert row['status'] == 'invalid_' + role
    assert row['owner'] is None
    if role == 'requester':
        assert row['requester']['data'] is None
        assert row['join_key'] is None and row['owner_candidate_count'] is None


def test_same_sequence_in_multiple_owner_namespaces_is_ambiguous(tmp_path):
    a = log(tmp_path, [requester(), owner()], 'one')
    b = log(tmp_path, [owner()], 'two')
    report = analyze([('a', a), ('b', b)], namespaces={'a': 'container1', 'b': 'container2'})
    row = report['joins']['details'][0]
    assert row['status'] == 'ambiguous_owner'
    assert row['owner'] is None and row['owner_candidate_count'] == 2
    assert {item['identity']['process_namespace'] for item in row['owner_candidates']} == {'container1', 'container2'}
    assert report['data_quality'] == 'issues_present'


def test_same_sequence_in_multiple_owner_pids_is_ambiguous(tmp_path):
    report = run(tmp_path, [requester(), owner(), owner(pid=303)])
    assert report['joins']['counts'] == {'ambiguous_owner': 1}


def test_distinct_requester_processes_do_not_collapse_and_block_shared_sequence(tmp_path):
    report = run(tmp_path, [requester(), requester(pid=303), owner()])
    assert report['diagnostics']['coverage']['requester']['parsed_identities'] == 2
    assert report['joins']['counts'] == {'ambiguous_requester_reference': 2}


def test_op_mismatch_does_not_join(tmp_path):
    report = run(tmp_path, [requester(), owner(op='WRITE')])
    assert report['joins']['counts'] == {'op_mismatch': 1}
    assert report['joins']['details'][0]['owner'] is None
    assert report['data_quality'] == 'issues_present'


def test_groups_keep_result_and_role_separate_and_sums_can_exceed_wall(tmp_path):
    report = run(tmp_path, [requester(round_wall_sum_ns=200, owner_rpc_sum_ns=160), owner(),
                            requester(operation_id=2, max_rpc_sequence=8, result=-12, fallback=True),
                            owner(sequence=8, ok=False, direct=True, direct_failed=True),
                            requester(operation_id=3, max_rpc_sequence=9, op='WRITE')])
    assert len(report['summary']) == 5
    successful = summary(report, 'requester', 0)
    assert successful['timings']['round_wall_sum_ns']['sum_ns'] == 200
    assert successful['timings']['wall_ns']['sum_ns'] == 100
    assert summary(report, 'requester', -12)['flags']['fallback'] == {'true': 1}
    assert summary(report, 'owner', 'error')['flags']['direct_failed'] == {'true': 1}
    assert all('share' not in key for row in report['summary'] for key in row)


def test_no_rpc_is_explicit_and_does_not_match_sequence_zero(tmp_path):
    report = run(tmp_path, [requester(rpc_calls=0, max_rpc_sequence=0, max_rpc_ns=0)])
    assert report['joins']['counts'] == {'no_rpc': 1}
    row = report['joins']['details'][0]
    assert row['join_key'] is None and row['owner'] is None
    assert summary(report, 'requester')['timings']['max_rpc_ns']['sum_ns'] is None


def test_gzip_cr_and_ansi_preserve_physical_lf_lines_and_fragments(tmp_path):
    path = tmp_path / 'server.log.gz'
    body = ('noise\rprogress\nignored\r\x1b[32m' + line(requester()) + '\x1b[0m\r' + line(owner()) + '\r\n')
    with gzip.open(path, 'wb') as stream:
        stream.write(body.encode())
    report = analyze([('p', path)])
    row = report['joins']['details'][0]
    assert row['status'] == 'matched'
    assert row['requester']['sources'][0] == {'path': str(path), 'line': 2, 'fragment': 2}
    assert row['owner']['sources'][0] == {'path': str(path), 'line': 2, 'fragment': 3}


@pytest.mark.parametrize('bad', ['{"pid":', '[]', 'null', '{"pid": true}', 'oops'])
def test_malformed_json_is_reported_without_crashing(tmp_path, bad):
    report = run(tmp_path, [MARKERS['owner'] + ' ' + bad])
    assert report['diagnostics']['parse_error_count'] == 1
    assert report['diagnostics']['parse_errors'][0]['line'] == 1
    assert report['diagnostics']['errors_without_recoverable_identity'] == 1
    assert report['summary'] == []


@pytest.mark.parametrize('replacement', [
    '"queue_wait_ns": NaN', '"queue_wait_ns": Infinity', '"queue_wait_ns": 1e309',
    '"queue_wait_ns": true', '"queue_wait_ns": -1', '"queue_wait_ns": "4"',
])
def test_invalid_timing_values_poison_identifiable_owner(tmp_path, replacement):
    bad = line(owner()).replace('"queue_wait_ns": 4', replacement)
    report = run(tmp_path, [requester(), owner(), bad])
    assert report['diagnostics']['parse_error_count'] == 1
    assert report['joins']['counts'] == {'invalid_owner': 1}
    assert not any(row['role'] == 'owner' for row in report['summary'])


def test_duplicate_json_keys_poison_every_recovered_identity(tmp_path):
    bad = line(owner()).replace('"sequence": 7', '"sequence": 7, "sequence": 8')
    report = run(tmp_path, [requester(), requester(operation_id=2, max_rpc_sequence=8), owner(), bad])
    assert report['diagnostics']['parse_error_count'] == 1
    assert report['diagnostics']['coverage']['owner']['malformed_identities'] == 2
    assert report['joins']['counts'] == {'invalid_owner': 2}
    error = report['diagnostics']['parse_errors'][0]
    assert error['error'] == 'duplicate JSON key'
    assert {row['sequence'] for row in error['identities']} == {7, 8}


def test_interleaved_markers_and_trailing_text_are_not_salvaged_as_valid(tmp_path):
    report = run(tmp_path, [requester(), owner(), line(owner()) + ' glog-prefix ' + line(requester())])
    assert report['diagnostics']['parse_error_count'] == 2
    assert report['summary'] == []
    assert report['joins']['counts'] == {'invalid_requester': 1}
    report = run(tmp_path, [requester(), owner(), line(owner()) + ' trailing'])
    assert report['joins']['counts'] == {'invalid_owner': 1}


def test_invalid_utf8_in_trace_is_reported(tmp_path):
    path = tmp_path / 'invalid'
    path.write_bytes(line(owner()).encode().replace(b'123456', b'123\xff456'))
    report = analyze([('n', path)])
    assert report['diagnostics']['parse_error_count'] == 1
    assert report['summary'] == []


def test_unknown_fields_are_preserved_and_nested_duplicate_keys_rejected(tmp_path):
    report = run(tmp_path, [requester(extension={'future': [1, 2]})])
    assert report['joins']['details'][0]['requester']['data']['extension'] == {'future': [1, 2]}
    bad = line(owner(extension={'x': 1})).replace('"x": 1', '"x": 1, "x": 2')
    report = run(tmp_path, [requester(), owner(), bad])
    assert report['joins']['counts'] == {'invalid_owner': 1}


def test_detail_bounds_preserve_counts_and_do_not_change_distributions(tmp_path):
    rows = [requester(operation_id=i, max_rpc_sequence=i, max_rpc_ns=i) for i in range(1, 11)]
    rows += [owner(sequence=i) for i in range(1, 11)]
    rows += [MARKERS['owner'] + ' bad'] * 5
    report = run(tmp_path, rows, join_limit=2, detail_limit=1, source_limit=0)
    assert report['joins']['counts'] == {'matched': 10}
    assert report['joins']['details_omitted'] == 8
    assert [row['join_key']['sequence'] for row in report['joins']['details']] == [10, 9]
    assert report['diagnostics']['parse_error_count'] == 5
    assert len(report['diagnostics']['parse_errors']) == 1
    assert report['diagnostics']['parse_errors_omitted'] == 4
    assert len(report['records']['owner']['details']) == 1
    assert report['records']['owner']['details_omitted'] == 9
    assert summary(report, 'requester')['count'] == 10
    assert all(row['requester']['sources'] == [] for row in report['joins']['details'])
    zero = run(tmp_path, rows, join_limit=0, detail_limit=0)
    assert zero['joins']['details'] == [] and zero['joins']['counts'] == {'matched': 10}
    assert zero['summary'] == report['summary']


def test_candidate_and_conflict_variant_bounds_keep_ambiguity(tmp_path):
    rows = [requester()] + [owner(pid=i) for i in range(200, 210)]
    report = run(tmp_path, rows, detail_limit=2)
    row = report['joins']['details'][0]
    assert row['status'] == 'ambiguous_owner' and row['owner_candidate_count'] == 10
    assert len(row['owner_candidates']) == 2 and row['owner_candidates_omitted'] == 8
    rows = [requester(max_rpc_sequence=i) for i in range(1, 8)]
    rows += [requester(operation_id=2, max_rpc_sequence=7), owner()]
    report = run(tmp_path, rows)
    assert report['joins']['counts'] == {'invalid_requester': 1, 'ambiguous_requester_reference': 1}
    conflict = report['diagnostics']['conflicts'][0]
    assert len(conflict['variants']) == 3 and conflict['variants_omitted'] == 4


def test_identity_candidate_overflow_is_explicit_and_blocks_owner_uniqueness(tmp_path):
    bad = line(owner()).replace('"sequence": 7', ', '.join(f'"sequence": {i}' for i in range(1, 300)))
    report = run(tmp_path, [requester(), owner(), bad])
    assert report['diagnostics']['blocked_namespaces'] == [['owner', 'node-a', 'node-a']]
    assert report['joins']['counts'] == {'unresolved_owner_namespace': 1}
    assert not any(row['role'] == 'owner' for row in report['summary'])


def test_malformed_owner_without_pid_still_blocks_known_rpc(tmp_path):
    bad = owner()[1]
    del bad['pid']
    report = run(tmp_path, [requester(), owner(), ('owner', bad)])
    assert report['joins']['counts'] == {'invalid_owner': 1}
    row = report['joins']['details'][0]
    assert row['malformed_owner_reference'] and row['owner'] is None
    assert report['diagnostics']['errors_without_recoverable_identity'] == 1
    assert report['diagnostics']['errors_without_recoverable_join_key'] == 0


def test_malformed_requester_can_block_another_requester_reference(tmp_path):
    bad = requester(operation_id=2)[1]
    del bad['wall_ns']
    report = run(tmp_path, [requester(), owner(), ('requester', bad)])
    assert report['joins']['counts'] == {'invalid_requester_reference': 1}
    assert report['joins']['details'][0]['malformed_requester_reference']


@pytest.mark.parametrize('factory,updates', [
    (requester, {'schema_version': True}), (requester, {'schema_version': 2}),
    (requester, {'clock_domain': 'wall'}), (requester, {'pid': 0}),
    (requester, {'operation_id': 0}), (requester, {'requester': ''}),
    (requester, {'op': 'COPY'}), (requester, {'fallback': 0}),
    (requester, {'result': True}), (requester, {'wall_ns': 101}),
    (requester, {'completed_ns': 999}), (requester, {'submit_ns': 0}),
    (requester, {'direct_rpc_calls': 2}), (requester, {'rpc_calls': 0}),
    (requester, {'max_rpc_sequence': 0}), (owner, {'device': -2}),
    (owner, {'queue_observed': None}), (owner, {'sequence': 0}),
    (requester, {'bytes': 2**64}), (requester, {'pid': 2**31}),
    (requester, {'result': -(2**31) - 1}), (owner, {'device': 2**31}),
])
def test_strict_schema(factory, updates):
    role, data = factory(**updates)
    with pytest.raises(ValueError):
        normalize(role, data)


def test_all_required_fields_are_checked():
    for factory in (requester, owner):
        role, data = factory()
        for field in data:
            incomplete = {key: value for key, value in data.items() if key != field}
            with pytest.raises(ValueError, match='.'):
                normalize(role, incomplete)


def test_nearest_rank_and_empty_stats():
    assert stats([1, None, 9, 3]) == {
        'count': 3, 'missing_count': 1, 'sum': 13, 'mean': 13 / 3,
        'p50': 3, 'p99': 9, 'max': 9}
    assert stats([], nanoseconds=True)['sum_ns'] is None


def test_cli_output_and_empty_log(tmp_path, capsys):
    path = log(tmp_path, [requester(), owner()])
    output = tmp_path / 'report.json'
    assert main(['--log', f'p={path}', '--namespace', 'p=container-boot', '-o', str(output)]) == 0
    report = json.loads(output.read_text())
    assert report['inputs'][0]['process_namespace'] == 'container-boot'
    assert report['joins']['counts'] == {'matched': 1}
    path.write_text('no trace\n')
    assert main(['--log', f'p={path}', '--join-limit', '0']) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['summary'] == [] and report['joins']['counts'] == {}


@pytest.mark.parametrize('arguments', [
    ['--log', 'bad'], ['--log', '=foo'], ['--log', 'p='],
    ['--log', 'p=missing', '--namespace', 'p='],
    ['--log', 'p=missing', '--namespace', 'p=x', '--namespace', 'p=y'],
    ['--log', 'p=missing', '--namespace', 'q=x'],
    ['--log', 'p=missing', '--join-limit', '-1'], ['--log', 'p=missing'],
])
def test_cli_input_errors(arguments):
    with pytest.raises(SystemExit) as error:
        main(arguments)
    assert error.value.code == 2

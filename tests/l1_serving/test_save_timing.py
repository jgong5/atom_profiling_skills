"""Synthetic clocks exercise exact identity, missing data and interval accounting."""
import copy
import gzip
import json
import random

import pytest
from hostview.save_timing import IntervalUnion, PHASES, analyze, main, normalize, stats


def save(sid=1, *, submit=10, entry=20, service=25, end=100, pid=101, tid=202, status='ok'):
    common = dict(schema=1, save_id=sid, req=str(sid), save_generation=1, rank=0,
                  dp_rank=0, pid=pid, native_tid=tid, path='save_thread', clock='CLOCK_MONOTONIC')
    result = []
    for phase, t in [('submit', submit), ('entry', entry), ('service', service), ('end', end)]:
        if t is None:
            continue
        d = dict(common, phase=phase, mono_ns=t)
        if phase == 'submit':
            d['native_tid'] = tid + 1
        else:
            d.update(submit_mono_ns=submit if submit is not None else 'unrecorded',
                     entry_mono_ns=entry if entry is not None else 'unrecorded',
                     service_start_mono_ns=service if service is not None else 'unrecorded')
        if phase == 'end':
            d['status'] = status
        result.append(('save', d))
    return result


def put(sid=1, put_id=1, lo=30, hi=90, **extra):
    d = dict(schema=1, save_id=sid, req=str(sid), save_generation=1, rank=0, dp_rank=0,
             pid=101, native_tid=202, path='save_thread', clock='CLOCK_MONOTONIC',
             put_id=put_id, run_start=0, run_stop=2, key_count=2, attempted_bytes=4096,
             mono_start_ns=lo, mono_end_ns=hi, native_status='returned', result_status='ok',
             return_count=2, failed_keys=0, first_bad_code='none', error_type='none')
    d.update(extra)
    return ('put', d)


def phase(lo, hi, **extra):
    return dict(mono_start_ns=lo, mono_end_ns=hi, duration_ns=hi-lo, calls=1, exceptions=0, **extra)


def native(bid=1, lo=31, hi=89, **extra):
    phases = {p: None for p in (*PHASES, 'client', 'start_rpc')}
    phases.update(client=phase(lo+1, hi-1), prepare=phase(lo+2, lo+3),
                  start=phase(lo+4, lo+10), start_rpc=phase(lo+5, lo+9),
                  submit=phase(lo+11, lo+13), wait=phase(lo+14, hi-5),
                  finalize=phase(hi-4, hi-3), collect=phase(hi-2, hi-1))
    d = dict(schema_version=1, api='batch_put_from', clock_domain='CLOCK_MONOTONIC',
             pid=101, native_tid=202, batch_id=bid, parent_batch_id=0,
             mono_start_ns=lo, mono_end_ns=hi, key_count=2, requested_bytes=4096,
             slice_count=2, result_count=2, ok_count=2, error_count=0,
             already_exists_count=0, no_available_handle_count=0,
             requested_bytes_valid=True, results_known=True, client_entered=True,
             exception=False, clock_valid=True, group_by_target=False, has_stager=False,
             has_cold=False, phases=phases)
    d.update(extra)
    return ('native', d)


def line(row):
    kind, d = row
    if kind == 'native':
        return '[BATCH-PUT-TRACE] ' + json.dumps(d)
    marker = '[OFFLOAD-SAVE-TIMING]' if kind == 'save' else '[OFFLOAD-NATIVE-PUT-PROF]'
    return marker + ' ' + ' '.join(f'{k}={v}' for k, v in d.items())


def run(tmp_path, rows, node='p', name='server.log'):
    path = tmp_path / name
    path.write_text('\n'.join(line(row) for row in rows) + '\n')
    return analyze([(node, path)])


def test_complete_order_independent_and_nested_phases_not_double_counted(tmp_path):
    rows = save() + [put(), native()]
    random.Random(3).shuffle(rows)
    r = run(tmp_path, rows)
    assert not r['parse_errors']
    s = r['saves'][0]
    assert (s['queue_ns'], s['entry_prepare_ns'], s['service_ns'], s['total_ns']) == (10, 5, 75, 90)
    assert s['completion'] == 'observed_end'
    assert r['puts'][0]['native_match'] == 'matched'
    n = r['native'][0]
    assert n['put_match'] == 'matched'
    assert n['top_level_phase_ns'] == sum(v['duration_ns'] for k, v in n['phases'].items() if k in PHASES and v)
    assert n['outer_unattributed_ns'] + n['top_level_phase_ns'] == 58


def test_queue_overlap_same_worker_and_put_subinterval(tmp_path):
    r = run(tmp_path, save() + [put()] + save(2, submit=40, entry=110, service=115, end=150))
    s = r['saves'][1]
    assert s['queue_ns'] == 70
    assert s['queue_overlap_worker_ns'] == 60
    assert s['queue_overlap_put_ns'] == 50
    assert s['queue_unattributed_ns'] == 10


def test_other_thread_does_not_explain_queue(tmp_path):
    r = run(tmp_path, save(tid=400) + [put(native_tid=400)] + save(2, submit=40, entry=110, service=115, end=150))
    assert r['saves'][1]['queue_overlap_worker_ns'] == 0


def test_nodes_never_share_monotonic_identity(tmp_path):
    a, b = tmp_path/'a', tmp_path/'b'
    a.write_text('\n'.join(line(r) for r in save()+[put()]))
    b.write_text(line(native()))
    r = analyze([('node-a', a), ('node-b', b)])
    assert r['puts'][0]['native_match'] == 'unobserved'
    assert r['native'][0]['put_match'] == 'unobserved'


@pytest.mark.parametrize('field,value', [('pid', 999), ('native_tid', 999)])
def test_pid_tid_never_cross_match(tmp_path, field, value):
    r = run(tmp_path, save()+[put(), native(**{field: value})])
    assert r['puts'][0]['native_match'] == 'unobserved'


def test_missing_end_is_unknown_not_hung_or_zero(tmp_path):
    r = run(tmp_path, save(end=None))
    s = r['saves'][0]
    assert s['completion'] == 'end_unobserved' and s['service_ns'] is None
    assert s['queue_ns'] == 10 and s['worker_ns'] is None


def test_submit_only_has_no_claimed_queue(tmp_path):
    r = run(tmp_path, save()[:1])
    s = r['saves'][0]
    assert s['queue_ns'] is None and s['native_tid'] is None


def test_end_embedded_timestamps_recover_missing_events(tmp_path):
    r = run(tmp_path, save()[-1:])
    s = r['saves'][0]
    assert s['observed_phases'] == ['end']
    assert s['queue_ns'] == 10 and s['service_ns'] == 75


def test_direct_save_has_unrecorded_submit(tmp_path):
    s = run(tmp_path, save(submit=None))['saves'][0]
    assert s['queue_ns'] is None and s['worker_ns'] == 80


def test_early_entry_exception_without_service(tmp_path):
    s = run(tmp_path, save(service=None, status='raised'))['saves'][0]
    assert s['worker_ns'] == 80 and s['service_ns'] is None and s['status'] == 'raised'


def test_identical_duplicates_are_counted_without_inflation(tmp_path):
    rows = save()+[put(), native()]
    r = run(tmp_path, rows+rows)
    assert r['identical_duplicates'] == {'save': 4, 'put': 1, 'native': 1}
    assert len(r['saves']) == len(r['puts']) == len(r['native']) == 1


@pytest.mark.parametrize('kind', ['save', 'put', 'native'])
def test_conflicting_duplicates_reported(tmp_path, kind):
    rows = save()+[put(), native()]
    target = next(r for r in rows if r[0] == kind)
    changed = copy.deepcopy(target)
    if kind == 'save':
        changed[1]['mono_ns'] += 1
    elif kind == 'put':
        changed[1]['attempted_bytes'] += 1
    else:
        changed[1]['requested_bytes'] += 1
    r = run(tmp_path, rows+[changed])
    assert len(r['conflicts'][kind]) == 1
    if kind == 'save':
        assert r['saves'][0]['completion'] == 'invalid'
        assert r['saves'][0]['queue_ns'] is None
    else:
        assert not r['puts'] or r['puts'][0]['native_match'] != 'matched'


def test_timestamp_conflicts_in_embedded_fields(tmp_path):
    rows = save()
    rows[-1][1]['entry_mono_ns'] += 1
    s = run(tmp_path, rows)['saves'][0]
    assert s['completion'] == 'invalid' and s['worker_ns'] is None


def test_nonmonotonic_save_rejected(tmp_path):
    s = run(tmp_path, save(entry=9))['saves'][0]
    assert 'nonmonotonic_save_phases' in s['issues'] and s['queue_ns'] is None


def test_different_request_identity_is_invalid(tmp_path):
    rows = save()
    rows[-1][1]['req'] = 'different'
    assert run(tmp_path, rows)['saves'][0]['completion'] == 'invalid'


def test_multiple_puts_one_save(tmp_path):
    r = run(tmp_path, save()+[put(put_id=1, lo=30, hi=50), put(put_id=2, lo=55, hi=80)])
    assert r['saves'][0]['put_ids'] == [1, 2]
    assert all(p['save_match'] == 'matched' for p in r['puts'])


def test_call_outside_service_is_explicitly_inconsistent(tmp_path):
    p = run(tmp_path, save()+[put(lo=5)])['puts'][0]
    assert p['save_match'] == 'inconsistent_or_incomplete'


@pytest.mark.parametrize('change', [dict(key_count=3), dict(requested_bytes=4097),
                                   dict(result_count=1, ok_count=1), dict(error_count=1, ok_count=1)])
def test_native_must_match_counts_as_well_as_interval(tmp_path, change):
    r = run(tmp_path, save()+[put(), native(**change)])
    assert r['puts'][0]['native_match'] == 'inconsistent'


def test_ambiguous_native_containment_is_rejected(tmp_path):
    r = run(tmp_path, save()+[put(), put(put_id=2), native()])
    assert all(p['native_match'] == 'ambiguous' for p in r['puts'])
    assert r['native'][0]['put_match'] == 'ambiguous'


def test_two_native_candidates_for_one_python_put_are_ambiguous(tmp_path):
    r = run(tmp_path, save()+[put(), native(), native(bid=2)])
    assert r['puts'][0]['native_match'] == 'ambiguous'


@pytest.mark.parametrize('change', [dict(parent_batch_id=7), dict(api='BatchPut')])
def test_nested_and_direct_cpp_are_preserved_but_not_attached(tmp_path, change):
    r = run(tmp_path, save()+[put(), native(**change)])
    assert r['native'][0]['put_match'] == 'different_api_or_nested'
    assert r['puts'][0]['native_match'] == 'unobserved'


def test_exception_counts_unknown_and_duration_retained(tmp_path):
    p = put(native_status='raised', result_status='raised', return_count='unrecorded',
            failed_keys='unrecorded', error_type='RuntimeError')
    n = native(exception=True, results_known=False, result_count=0, ok_count=0)
    r = run(tmp_path, save(status='put_raised')+[p, n])
    assert r['puts'][0]['duration_ns'] == 60
    assert r['puts'][0]['native_match'] == 'matched'
    assert not r['native'][0]['results_known']


def test_failed_put_and_no_handle_counts(tmp_path):
    p = put(result_status='failed_codes', failed_keys=2, first_bad_code=-200)
    n = native(ok_count=0, error_count=2, no_available_handle_count=2)
    r = run(tmp_path, save(status='put_failed')+[p, n])
    assert r['puts'][0]['native_match'] == 'matched'


def test_repeated_rpc_duration_can_be_less_than_envelope(tmp_path):
    n = native()
    n[1]['phases']['start_rpc'].update(duration_ns=2, calls=2)
    r = run(tmp_path, save()+[put(), n])
    assert not r['parse_errors']
    assert r['native'][0]['phases']['start_rpc']['duration_ns'] == 2


@pytest.mark.parametrize('mutate', [
    lambda d: d.update(clock_valid=False),
    lambda d: d.update(clock_domain='CLOCK_REALTIME'),
    lambda d: d.update(schema_version=2),
    lambda d: d.update(mono_end_ns=1),
    lambda d: d.update(exception=True),
    lambda d: d.update(ok_count=3),
    lambda d: d.update(no_available_handle_count=2),
    lambda d: d['phases']['wait'].update(duration_ns=1000),
    lambda d: d['phases']['wait'].update(mono_start_ns=1),
    lambda d: d['phases']['wait'].update(exceptions=2),
    lambda d: d['phases'].pop('wait'),
    lambda d: d['phases'].update(start=None),
    lambda d: d['phases'].update(client=None),
])
def test_invalid_native_rejected(tmp_path, mutate):
    n = native()
    mutate(n[1])
    r = run(tmp_path, [n])
    assert len(r['parse_errors']) == 1 and not r['native']


def test_overlapping_top_phases_rejected(tmp_path):
    n = native()
    n[1]['phases']['submit'] = phase(38, 45)
    assert run(tmp_path, [n])['parse_errors']


@pytest.mark.parametrize('kind,change', [
    ('save', dict(pid=0)), ('save', dict(schema=2)), ('save', dict(clock='bad')),
    ('save', dict(native_tid=-1)), ('save', dict(phase='bad')), ('save', dict(path='pipeline')),
    ('put', dict(mono_start_ns=999)), ('put', dict(key_count=3)),
    ('put', dict(return_count=1)), ('put', dict(native_status='raised')),
])
def test_invalid_python_records_rejected(tmp_path, kind, change):
    row = save()[0] if kind == 'save' else put()
    row[1].update(change)
    r = run(tmp_path, [row])
    assert len(r['parse_errors']) == 1


def test_partial_and_interleaved_lines_reported(tmp_path):
    path = tmp_path/'mixed.log'
    path.write_text('[BATCH-PUT-TRACE] {\n'+line(put())+' '+line(native())+'\n'+line(save()[0])+' pid=5\n')
    r = analyze([('p', path)])
    assert len(r['parse_errors']) == 3


def test_ansi_gzip_and_noise_supported(tmp_path):
    path = tmp_path/'log.gz'
    with gzip.open(path, 'wt') as f:
        f.write('noise\n\x1b[31mPREFIX ' + line(put()) + '\x1b[0m\n')
    r = analyze([('p', path)])
    assert len(r['puts']) == 1 and not r['parse_errors']


def test_interval_union_matches_exhaustive_random_integer_grid():
    rng = random.Random(8)
    for _ in range(100):
        intervals = [sorted((rng.randrange(100), rng.randrange(100))) for _ in range(20)]
        union = IntervalUnion(intervals)
        for _ in range(20):
            lo, hi = sorted((rng.randrange(120), rng.randrange(120)))
            expected = sum(any(a <= t < b for a, b in intervals) for t in range(lo, hi))
            assert union.overlap(lo, hi) == expected


def test_stats_nearest_rank_and_missing():
    assert stats([])['mean_ns'] is None
    assert stats([0, None])['mean_ns'] == 0
    assert stats(range(1, 101))['p99_ns'] == 99


def test_cli_writes_json(tmp_path):
    src, dst = tmp_path/'in', tmp_path/'out.json'
    src.write_text('\n'.join(line(r) for r in save()+[put(), native()]))
    assert main(['--log', f'node={src}', '-o', str(dst)]) == 0
    assert json.loads(dst.read_text())['puts'][0]['native_match'] == 'matched'


def test_cli_requires_node(tmp_path):
    with pytest.raises(SystemExit):
        main(['--log', str(tmp_path/'x')])


@pytest.mark.parametrize('status', ['pool_exhausted', 'source_read_deadline', 'stream_stopped', 'put_refused', 'empty'])
def test_other_terminal_statuses(tmp_path, status):
    r = run(tmp_path, save(status=status))
    assert not r['parse_errors']
    assert r['saves'][0]['status'] == status


def test_native_boolean_schema_rejected(tmp_path):
    assert run(tmp_path, [native(schema_version=True)])['parse_errors']


def test_unknown_dp_rank_minus_one_is_preserved(tmp_path):
    rows = save()+[put()]
    for _, d in rows:
        d['dp_rank'] = -1
    r = run(tmp_path, rows)
    assert not r['parse_errors'] and r['saves'][0]['dp_rank'] == -1
    assert r['puts'][0]['save_match'] == 'matched'


def test_conflicting_native_identity_cannot_promote_other_trace_to_matched(tmp_path):
    bad1, bad2 = native(bid=2), native(bid=2, requested_bytes=9999)
    r = run(tmp_path, save()+[put(), native(), bad1, bad2])
    assert r['puts'][0]['native_match'] == 'conflicting_input'
    assert r['native'][0]['put_match'] == 'conflicting_input'


def test_conflicting_python_identity_cannot_promote_other_call_to_matched(tmp_path):
    bad1, bad2 = put(put_id=2), put(put_id=2, attempted_bytes=9999)
    r = run(tmp_path, save()+[put(), native(), bad1, bad2])
    assert r['puts'][0]['native_match'] == 'conflicting_input'
    assert r['native'][0]['put_match'] == 'conflicting_input'


@pytest.mark.parametrize('change', [dict(result_status='raised'), dict(result_status='failed_codes'),
    dict(result_status='failed_codes', failed_keys='unrecorded'), dict(result_status='failed_codes', failed_keys=3),
    dict(native_status='raised', result_status='raised'), dict(result_status='invalid_result', failed_keys=3)])
def test_inconsistent_result_combinations_rejected(tmp_path, change):
    assert run(tmp_path, [put(**change)])['parse_errors']


def test_no_save_logs_still_produces_summary(tmp_path):
    r = run(tmp_path, [put(), native()])
    assert r['summary'][0]['saves'] == 0
    assert r['summary'][0]['native_match'] == {'matched': 1}


def test_overlapping_save_intervals_cannot_explain_queue(tmp_path):
    r = run(tmp_path, save()+save(2, submit=11, entry=22, service=27, end=110))
    assert all(s['completion'] == 'invalid' for s in r['saves'])
    assert all(s['queue_overlap_worker_ns'] is None for s in r['saves'])
    assert r['data_quality'] == 'issues_present'


def test_crossing_python_puts_cannot_receive_unique_native_match(tmp_path):
    # Native interval is uniquely in put1, but both Python calls claim execution
    # on the same thread during [80, 90). Preserve that contradiction.
    r = run(tmp_path, save(end=200)+[put(), put(put_id=2, lo=80, hi=150), native()])
    assert r['puts'][0]['native_match'] == 'invalid_python_overlap'
    assert r['native'][0]['put_match'] == 'invalid_python_overlap'


def test_separate_threads_may_overlap_save_execution(tmp_path):
    r = run(tmp_path, save()+save(2, submit=11, entry=22, service=27, end=110, tid=300))
    assert all(s['completion'] == 'observed_end' for s in r['saves'])

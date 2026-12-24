"""CPU log fixtures verify profile accounting and preserve existing outputs."""
import copy
import gzip
import json
from decimal import localcontext

import pytest
from hostview.save_timing import analyze, main, profile_nanoseconds
from test_save_timing import line, native, put, save


def complete(sid=1, **extra):
    bounds = {'submit': 0, 'entry': 1_000_000, 'service': 2_000_000, 'end': 12_000_000}
    bounds.update(extra)
    return save(sid, **bounds)


def profile(sid=1, *, omit=(), **extra):
    fields = {'pid': 101, 'save_id': sid, 'req': str(sid), 'save_generation': 1, 'rank': 0,
                  'dp_rank': 0, 'status': 'ok', 'path': 'save_thread', 'pack_ms': '2.00',
                  'put_ms': '6.00', 'exists_ms': '1.00', 'pack_gpu_ms': '0.00', 'slot_wait_ms': '0.00'}
    fields.update(extra)
    return '[OFFLOAD-SAVE-PROF] ' + ' '.join(f'{k}={v}' for k, v in fields.items() if k not in omit)


def run(tmp_path, saves=None, profiles=None, *, windows=None, name='server.log'):
    path = tmp_path / name
    text = '\n'.join([*(line(row) for row in (saves or [])), *(profiles or [])]) + '\n'
    if path.suffix == '.gz':
        with gzip.open(path, 'wt') as stream:
            stream.write(text)
    else:
        path.write_text(text)
    return analyze([('p', path)], service_windows=windows)


def breakdown(result):
    return result['summary'][0]['completed_service_breakdown']


def legacy(result):
    result = copy.deepcopy(result)
    for key in ('save_profiles', 'save_profile_diagnostics', 'save_profile_scope'):
        result.pop(key)
    for summary in result['summary']:
        summary.pop('completed_service_breakdown')
    return result


def test_complete_profile_has_exact_components_denominator_and_status_cohorts(tmp_path):
    saves = complete() + complete(2, submit=13_000_000, entry=14_000_000,
                                 service=15_000_000, end=35_000_000, status='put_failed')
    result = run(tmp_path, saves, [profile(), profile(2, status='put_failed', pack_ms='4.00')])
    summary = breakdown(result)
    assert summary['included_complete_services'] == 2
    overall = summary['overall']
    assert overall['service_ns']['sum_ns'] == 30_000_000
    assert overall['components']['pack_host_fenced_ns']['sum_ns'] == 6_000_000
    assert overall['components']['pack_host_fenced_ns']['p50_ns'] == 2_000_000
    assert overall['components']['pack_host_fenced_ns']['p99_ns'] == 4_000_000
    assert overall['shares_of_service'] == {'pack_host_fenced_ns': .2, 'put_host_ns': .4, 'exists_host_ns': 2 / 30}
    assert overall['component_remainder_ns'] == 10_000_000
    assert overall['component_rounding_tolerance_ns'] == 30_000
    assert summary['by_status']['ok']['service_ns']['sum_ns'] == 10_000_000
    assert summary['by_status']['put_failed']['service_ns']['sum_ns'] == 20_000_000
    assert summary['by_status']['put_failed']['shares_of_service']['put_host_ns'] == .3
    assert result['schema_version'] == 1
    assert result['save_profile_diagnostics']['data_quality'] == 'no_parse_or_correlation_conflict'


def test_original_output_unchanged_by_profiles_or_service_window(tmp_path):
    rows = save() + [put(), native()]
    original = run(tmp_path, rows)
    prof = profile(pack_ms='.00002', put_ms='.00003', exists_ms='.00001')
    with_profile = run(tmp_path, rows, [prof])
    outside = run(tmp_path, rows, [prof], windows={'p': (1000, 2000)})
    assert legacy(original) == legacy(with_profile) == legacy(outside)
    assert breakdown(with_profile)['included_complete_services'] == 1
    assert breakdown(outside)['included_complete_services'] == 0
    assert 'outside_complete_service_window' in outside['save_profiles'][0]['issues']
    assert outside['save_profile_diagnostics']['data_quality'] == 'no_parse_or_correlation_conflict'
    assert 'remain unfiltered' in outside['save_profile_scope']['affects']


@pytest.mark.parametrize('field,value', [('req', 'other'), ('save_generation', 2),
                                         ('rank', 1), ('dp_rank', 1), ('status', 'put_failed')])
def test_identity_and_status_mismatches_never_aggregate(tmp_path, field, value):
    result = run(tmp_path, complete(), [profile(**{field: value})])
    assert breakdown(result)['included_complete_services'] == 0
    assert result['save_profiles'][0]['save_match'] == 'identity_or_status_mismatch'


@pytest.mark.parametrize('extra', [{'pid': 999}, {'save_id': 999}])
def test_pid_and_save_id_are_required_to_match(tmp_path, extra):
    result = run(tmp_path, complete(), [profile(**extra)])
    assert result['save_profiles'][0]['save_match'] == 'unobserved'
    assert breakdown(result)['included_complete_services'] == 0


def test_node_boundaries_are_never_crossed(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    a.write_text('\n'.join(line(row) for row in complete()))
    b.write_text(profile())
    result = analyze([('p', a), ('q', b)])
    assert result['save_profiles'][0]['save_match'] == 'unobserved'
    assert breakdown(result)['save_records_without_profile'] == 1


@pytest.mark.parametrize('extra', [{'end': None}, {'service': None}])
def test_missing_end_or_service_is_incomplete_without_inventing_failure(tmp_path, extra):
    result = run(tmp_path, complete(**extra), [profile()])
    row = result['save_profiles'][0]
    assert row['save_match'] == 'incomplete_service'
    assert row['issues'] == [] and row['service_ns'] is None
    assert breakdown(result)['exclusion_reasons'] == {'incomplete_service': 1}
    assert not result['save_profile_scope']['missing_end_is_failure']


def test_embedded_service_boundary_in_end_is_sufficient(tmp_path):
    result = run(tmp_path, complete()[-1:], [profile()])
    assert breakdown(result)['included_complete_services'] == 1


@pytest.mark.parametrize('kind', ['conflicting_phase', 'overlap', 'nonmonotonic'])
def test_invalid_save_never_contributes(tmp_path, kind):
    rows = complete()
    if kind == 'conflicting_phase':
        changed = copy.deepcopy(rows[-1])
        changed[1]['mono_ns'] += 1
        rows.append(changed)
    elif kind == 'overlap':
        rows += complete(2)
    else:
        rows = complete(entry=15_000_000)
    result = run(tmp_path, rows, [profile()])
    assert result['save_profiles'][0]['save_match'] == 'invalid_save'
    assert breakdown(result)['included_complete_services'] == 0


def test_identical_records_are_folded_with_bounded_source_examples(tmp_path):
    result = run(tmp_path, complete(), [profile()] * 30)
    row = result['save_profiles'][0]
    assert row['observations'] == 30 and len(row['sources']) == 8
    assert result['save_profile_diagnostics']['identical_duplicates'] == 29
    assert breakdown(result)['included_complete_services'] == 1


@pytest.mark.parametrize('extra', [{'pack_ms': '2.01'}, {'req': 'other'}, {'put_chunks': 1}])
def test_conflicting_profile_fields_are_reported_and_excluded(tmp_path, extra):
    result = run(tmp_path, complete(), [profile(), profile(**extra)])
    row = result['save_profiles'][0]
    assert 'conflicting_profile_records' in row['issues']
    assert breakdown(result)['included_complete_services'] == 0
    conflict = result['save_profile_diagnostics']['conflicts'][0]
    assert conflict['identity'] == ['p', 101, 1]
    assert len(conflict['variants']) == 2


def test_conflict_variants_are_bounded_and_repeated_variants_counted(tmp_path):
    profiles = [profile(pack_ms=str(i)) for i in range(10)] * 2
    result = run(tmp_path, complete(), profiles)
    diagnostics = result['save_profile_diagnostics']
    assert diagnostics['identical_duplicates'] == 10
    conflict = diagnostics['conflicts'][0]
    assert conflict['distinct_variants'] == 10 and len(conflict['variants']) == 4


@pytest.mark.parametrize('bad', [profile(pack_ms='NaN'), profile() + ' pack_ms=3',
                                profile() + ' incomplete', profile(omit=('put_ms',)),
                                profile() + ' ' + profile()])
def test_malformed_identifiable_observation_blocks_valid_record(tmp_path, bad):
    result = run(tmp_path, complete(), [profile(), bad])
    assert result['save_profile_diagnostics']['parse_error_count'] == 1
    assert result['save_profile_diagnostics']['malformed_identities'] == [['p', 101, 1]]
    assert 'malformed_profile_same_identity' in result['save_profiles'][0]['issues']
    assert breakdown(result)['included_complete_services'] == 0
    assert result['data_quality'] == 'no_parse_or_duplicate_conflict'
    assert result['save_profile_diagnostics']['data_quality'] == 'issues_present'


def test_ambiguous_duplicate_ids_block_each_identifiable_candidate(tmp_path):
    rows = complete() + complete(2, submit=13_000_000, entry=14_000_000,
                                 service=15_000_000, end=25_000_000)
    result = run(tmp_path, rows, [profile(), profile(2), profile() + ' save_id=2'])
    assert breakdown(result)['included_complete_services'] == 0
    assert result['save_profile_diagnostics']['malformed_identities'] == [['p', 101, 1], ['p', 101, 2]]


@pytest.mark.parametrize('value', ['-1', 'NaN', 'sNaN', 'Infinity', '-Infinity', 'oops',
                                  '.0000001', '9223372036854.775808', '1e999999999',
                                  '1e-999999999', '.0000010000000000000000000000000000000000001'])
def test_invalid_duration_is_diagnostic(tmp_path, value):
    result = run(tmp_path, complete(), [profile(pack_ms=value)])
    assert result['save_profiles'] == []
    assert result['save_profile_diagnostics']['parse_error_count'] == 1


def test_decimal_conversion_is_exact_and_context_independent():
    with localcontext() as context:
        context.prec = 2
        assert profile_nanoseconds('1234.56', 'test') == 1_234_560_000
        assert profile_nanoseconds('9223372036854.775807', 'test') == 2**63 - 1
        assert profile_nanoseconds('.0000010000000000000000000000000000000000000', 'test') == 1
        assert profile_nanoseconds('0e-999999999', 'test') == 0


@pytest.mark.parametrize('field', ['pack_ms', 'put_ms', 'exists_ms', 'req', 'save_generation', 'status', 'rank', 'dp_rank'])
def test_missing_required_field_is_diagnostic(tmp_path, field):
    result = run(tmp_path, complete(), [profile(omit=(field,))])
    assert result['save_profile_diagnostics']['parse_error_count'] == 1
    assert breakdown(result)['included_complete_services'] == 0


def test_legacy_without_ids_keeps_counts_and_bounded_sources(tmp_path):
    rows = [profile(omit=('pid', 'save_id'))] * 100 + [profile(save_id='unrecorded')] * 100
    result = run(tmp_path, complete(), rows)
    diagnostics = result['save_profile_diagnostics']
    assert diagnostics['records_seen'] == diagnostics['legacy_unassociated_count'] == 200
    assert diagnostics['parse_error_count'] == 0 and result['save_profiles'] == []
    assert [row['count'] for row in diagnostics['legacy_unassociated']] == [100, 100]
    assert all(len(row['sources']) == 8 for row in diagnostics['legacy_unassociated'])
    assert len(json.dumps(diagnostics)) < 4000
    assert all(set(row) == {'node', 'pid', 'count', 'sources'} for row in diagnostics['legacy_unassociated'])


def test_parse_error_examples_are_bounded(tmp_path):
    result = run(tmp_path, complete(), [profile(pack_ms='NaN')] * 100)
    diagnostics = result['save_profile_diagnostics']
    assert diagnostics['parse_error_count'] == 100 and len(diagnostics['parse_errors']) == 64


@pytest.mark.parametrize('text', ['[OFFLOAD-SAVE-PROF]', '[OFFLOAD-SAVE-PROF] rank=0 req=1'])
def test_cut_prefix_is_an_error_instead_of_a_legacy_complete_profile(tmp_path, text):
    result = run(tmp_path, complete(), [text])
    assert result['save_profile_diagnostics']['parse_error_count'] == 1
    assert result['save_profile_diagnostics']['legacy_unassociated_count'] == 0


def test_placeholder_fields_never_enter_service_accounting(tmp_path):
    result = run(tmp_path, complete(), [profile()])
    row = result['save_profiles'][0]
    assert row['reported_pack_gpu_ns'] == row['reported_slot_wait_ns'] == 0
    assert row['pack_gpu_interpretation'] == row['slot_wait_interpretation'] == 'zero_placeholder_for_save_thread'
    assert set(breakdown(result)['overall']['components']) == {'pack_host_fenced_ns', 'put_host_ns', 'exists_host_ns'}
    nonzero = run(tmp_path, complete(), [profile(pack_gpu_ms=99, slot_wait_ms=99)])
    assert nonzero['save_profiles'][0]['pack_gpu_interpretation'] == 'not_aggregated'
    assert breakdown(result)['overall'] == breakdown(nonzero)['overall']


def test_optional_profile_fields_can_be_absent(tmp_path):
    result = run(tmp_path, complete(), [profile(omit=('pack_gpu_ms', 'slot_wait_ms'))])
    assert result['save_profiles'][0]['reported_pack_gpu_ns'] is None
    assert result['save_profiles'][0]['pack_gpu_interpretation'] == 'unobserved'
    assert breakdown(result)['included_complete_services'] == 1


def test_other_path_is_visible_without_aggregation(tmp_path):
    result = run(tmp_path, complete(), [profile(path='pipeline')])
    assert 'unsupported_profile_path' in result['save_profiles'][0]['issues']
    assert breakdown(result)['included_complete_services'] == 0


@pytest.mark.parametrize('remainder,included', [(-1, True), (-15_000, True), (-15_001, False)])
def test_negative_remainder_is_preserved_and_rounding_limit_enforced(tmp_path, remainder, included):
    result = run(tmp_path, complete(end=11_000_000 + remainder), [profile()])
    row = result['save_profiles'][0]
    assert row['component_remainder_ns'] == remainder
    assert row['included_in_breakdown'] is included
    assert ('components_exceed_service_beyond_rounding' in row['issues']) is not included
    if included:
        summary = breakdown(result)['overall']
        assert summary['component_remainder_ns'] == remainder
        assert summary['component_remainder_distribution_ns']['max_ns'] == remainder
        assert summary['component_remainder_share_of_service'] < 0


def test_zero_duration_never_divides_by_zero(tmp_path):
    result = run(tmp_path, complete(end=2_000_000), [profile(pack_ms=0, put_ms=0, exists_ms=0)])
    assert breakdown(result)['included_complete_services'] == 1
    assert set(breakdown(result)['overall']['shares_of_service'].values()) == {None}
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('window,included', [((2_000_000, 12_000_000), True),
                                           ((2_000_001, 12_000_000), False),
                                           ((0, 11_999_999), False),
                                           ((0, 2_000_000), False)])
def test_window_contains_complete_service_only(tmp_path, window, included):
    result = run(tmp_path, complete(), [profile()], windows={'p': window})
    assert result['save_profiles'][0]['included_in_breakdown'] is included
    assert breakdown(result)['service_window_ns'] == list(window)


def test_unspecified_nodes_keep_unwindowed_breakdown(tmp_path):
    path = tmp_path / 'both'
    path.write_text('\n'.join([*(line(row) for row in complete()), profile()]))
    result = analyze([('p', path), ('q', path)], service_windows={'p': (20_000_000, 30_000_000)})
    assert [s['completed_service_breakdown']['included_complete_services'] for s in result['summary']] == [0, 1]


def test_gzip_ansi_and_final_line_without_newline(tmp_path):
    result = run(tmp_path, complete(), ['\x1b[32m' + profile() + '\x1b[0m'], name='server.log.gz')
    assert breakdown(result)['included_complete_services'] == 1
    path = tmp_path / 'tail'
    path.write_text('\n'.join([*(line(row) for row in complete()), profile()]))
    assert analyze(iter([('p', path)]))['save_profiles'][0]['included_in_breakdown']


@pytest.mark.parametrize('window', ['p=2:1', 'p=1:1', 'p=-1:2', 'p=1:x', 'p=1:2:3', 'p=1', '=1:2', 'q=1:2'])
def test_cli_rejects_invalid_windows(tmp_path, capsys, window):
    path = tmp_path / 'empty'
    path.write_text('')
    with pytest.raises(SystemExit) as error:
        main(['--log', f'p={path}', '--service-window', window])
    assert error.value.code == 2
    assert capsys.readouterr().err


def test_cli_rejects_repeated_node_window_and_documents_scope(tmp_path, capsys):
    path = tmp_path / 'empty'
    path.write_text('')
    with pytest.raises(SystemExit) as error:
        main(['--log', f'p={path}', '--service-window', 'p=1:2', '--service-window', 'p=2:3'])
    assert error.value.code == 2
    assert 'per node' in capsys.readouterr().err
    with pytest.raises(SystemExit) as error:
        main(['--help'])
    assert error.value.code == 0
    assert 'remain unfiltered' in capsys.readouterr().out


def test_cli_writes_valid_windowed_json(tmp_path):
    run(tmp_path, complete(), [profile()])
    output = tmp_path / 'report.json'
    assert main(['--log', f'p={tmp_path / "server.log"}', '--service-window', 'p=2000000:12000000', '-o', str(output)]) == 0
    result = json.loads(output.read_text())
    assert breakdown(result)['included_complete_services'] == 1

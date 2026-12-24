"""Offline prefill evidence preserves identity, timestamp precision and missing observations."""
import copy
import json
from decimal import Decimal

import pytest

from hostview import prefill_flow as flow
from hostview.prefill_flow_inputs import LogClock, STAMP, read_logs, read_metrics, read_spans

NS = 1_000_000_000
DAY = 1798070400 * NS  # 2026-12-24 UTC


def source(line=1, path='p.log'):
    return dict(path=path, line=line, column=0)


def span(label='store.load', req='7', start=2*NS, end=3*NS, slot=1, flag='', **args):
    return dict(label=label, args=dict(req=req, **args), start_ns=start, end_ns=end,
                slot=slot, flag=flag, source_slice=0, cpu_ns=None)


def process(pid=20, ppid=10, dp=0, instance='run', node='p', life='20:100:0', spans=None, notes=None):
    return dict(node=node, instance=instance, pid=pid, ppid=ppid, dp_rank=dp,
                process_instance=life, spans=spans or [], notes=notes or [],
                decode_stats={}, observed_anchor_interval_ns=[0, 20*NS])


def fixture():
    common = dict(node='p', instance='run', process_instance=None, time_precision_ns=NS)
    load = dict(common, pid=20, dp_rank=0, req='7', hbm=0, lmc=128, status='ok',
                time_ns=[2*NS, 3*NS], source=source())
    ready = dict(common, req='7', hbm=0, lmc=128, gpu_indexed_tokens=128,
                 time_ns=[3*NS, 4*NS], source=source(2))
    schedule = dict(common, req_ids=['7'], done=[128], new=[64], new_tokens=64, nreq=1,
                    time_ns=[5*NS, 6*NS], source=source(3))
    worker = process(spans=[span(), span('store.load_done', start=2_900_000_000, end=2_900_000_100, ok=1)])
    engine = process(pid=10, ppid=1, life='10:90:0', notes=[dict(req='7', time_ns=NS, name='req.admit')])
    return dict(load=[load], promote=[ready], schedule=[schedule], worker=[]), [worker, engine]


def test_complete_matching_and_precision_bounds():
    records, processes = fixture()
    row = flow.correlate(records, processes, [0, 10*NS])[0]
    assert row['host_load']['status'] == 'matched'
    assert row['terminal']['status'] == 'matched'
    assert row['ready_to_first_schedule']['raw_lower_ns'] == NS
    assert row['ready_to_first_schedule']['raw_upper_ns'] == 3*NS
    assert row['terminal_to_first_schedule']['raw_lower_ns'] == 5*NS-2_900_000_100


def test_cross_host_request_collision_is_never_joined():
    records, processes = fixture()
    processes[1]['node'] = 'other'
    row = flow.correlate(records, processes, None)[0]
    assert row['first_schedule']['status'] == 'not measured'
    assert row['ready_to_first_schedule']['status'] == 'not measured'


def test_same_pid_restart_lifetimes_do_not_pick_nearest():
    records, processes = fixture()
    extra = copy.deepcopy(processes[0])
    extra['process_instance'] = '20:200:0'
    extra['spans'][0]['start_ns'] = 100*NS
    extra['spans'][0]['end_ns'] = 101*NS
    processes.append(extra)
    row = flow.correlate(records, processes, None)[0]
    assert row['host_load']['status'] == 'ambiguous'
    assert row['terminal']['status'] == 'not measured'


def test_explicit_process_lifetime_resolves_reused_pid():
    records, processes = fixture()
    extra = copy.deepcopy(processes[0])
    extra['process_instance'] = '20:200:0'
    processes.append(extra)
    records['load'][0]['process_instance'] = '20:100:0'
    row = flow.correlate(records, processes, None)[0]
    assert row['host_load']['status'] == 'matched'


def test_repeat_load_request_is_ambiguous():
    records, processes = fixture()
    records['load'].append(copy.deepcopy(records['load'][0]))
    result = flow.correlate(records, processes, None)
    assert all(row['correlation'].startswith('ambiguous') for row in result)
    assert all(row['ready']['status'] == 'not measured' for row in result)


def test_reused_request_in_two_dp_engine_notes_is_ambiguous():
    records, processes = fixture()
    other = process(pid=11, dp=1, life='11:90:0', notes=[dict(req='7', time_ns=NS, name='req.admit')])
    processes.append(other)
    flow.correlate(records, processes, None)
    assert records['schedule'][0]['engine']['status'] == 'ambiguous'


def test_first_schedule_cursor_is_checked_before_later_chunk():
    records, processes = fixture()
    early = copy.deepcopy(records['schedule'][0])
    early['done'] = [0]
    early['source']['line'] = 0
    records['schedule'].append(early)
    row = flow.correlate(records, processes, None)[0]
    assert row['first_schedule']['status'] == 'cursor_mismatch'


def test_full_load_done_requires_same_thread_containment_success():
    for change in (dict(slot=2), dict(start_ns=0), dict(flag='clipped'), dict(args={'req': '7', 'ok': 0})):
        records, processes = fixture()
        processes[0]['spans'][1].update(change)
        row = flow.correlate(records, processes, None)[0]
        assert row['terminal']['status'] != 'matched'


def test_time_contradiction_retains_negative_upper_bound():
    result = flow.bounds([5*NS, 6*NS], [1*NS, 2*NS])
    assert result['status'] == 'contradiction'
    assert result['raw_upper_ns'] == -3*NS
    assert result['causal_upper_ns'] is None


def test_binary_lf_nccl_prefix_multiple_records_and_fractional_time(tmp_path):
    path = tmp_path / 'p.log'
    path.write_bytes(b'NCCL INFO hello\rprogress [atom 00:00:01] [OFFLOAD-LOAD-PROF] req=7 pid=20 dp_rank=0 status=ok total_ms=12\n'
                     b'NCCL junk [atom 00:00:02.123456789] [OFFLOAD-PROMOTE] seq=7 loaded_range=0:128 gpu_indexed_tokens=128 '
                     b'[atom 00:00:03] Scheduled prefill batch: 1 reqs, 64 new tokens (done: [128], new: [64]), req_ids: (7,)\n')
    records, sources, errors = read_logs([('p', path)], log_date='2026-12-24', log_timezone='UTC')
    assert not errors
    assert records['load'][0]['source']['line'] == 1
    assert records['schedule'][0]['source']['line'] == 2
    assert records['promote'][0]['time_ns'] == [DAY+2*NS+123456789, DAY+2*NS+123456790]
    assert sources[0]['record_counts']['schedule'] == 1


def test_missing_clock_is_not_epoch_zero(tmp_path):
    path = tmp_path / 'p.log'
    path.write_text('[atom 00:00:01] [OFFLOAD-LOAD-PROF] req=7 pid=20 dp_rank=0 status=ok\n')
    result = flow.analyze([('p', path)])
    assert result['coverage']['missing_log_times']['load'] == 1
    assert result['load_summary']['fields']['get_ms']['status'] == 'not measured'
    assert result['load_ready_schedule'][0]['time_ns'] is None


def test_midnight_rollover_and_nonzero_timezone():
    clock = LogClock('2026-12-23', '+08:00')
    a, _ = clock.interval(STAMP.search('[atom 23:59:59] '))
    b, _ = clock.interval(STAMP.search('[atom 00:00:00] '))
    assert b[0]-a[0] == NS
    assert clock.rollovers == 1
    assert b[0] == DAY-8*3600*NS


def test_daylight_saving_ambiguity_rejected():
    clock = LogClock('2026-11-01', 'America/Chicago')
    with pytest.raises(ValueError, match='ambiguous'):
        clock.interval(STAMP.search('[atom 01:30:00] '))


def test_invalid_schedule_is_recorded_without_throwing(tmp_path):
    path = tmp_path / 'p.log'
    path.write_text('[atom 00:00:01] Scheduled prefill batch: 1 reqs, 64 new tokens (done: [128], new: [32]), req_ids: (7,)\n')
    records, _, errors = read_logs([('p', path)], log_date='2026-12-24', log_timezone='UTC')
    assert not records['schedule']
    assert 'disagree' in errors[0]['error']


def metric(t, value, dp='0', node='p', **extra):
    return dict(node=node, instance='run', target='prefill', metric='atom:prefill_admission_gate_seconds_total',
                labels=dict(dp_rank=dp, gate='cost_limit'), time_ns=t*NS, value=Decimal(str(value)), source=source(t), **extra)


def test_gate_deltas_preserve_dp_and_counter_reset():
    rows = [metric(1, 2), metric(2, 5), metric(3, 1), metric(4, 4), metric(1, 8, dp='1'), metric(4, 10, dp='1')]
    result = flow.gate_deltas(rows, [0, 5*NS])['series']
    assert result[0]['status'] == 'counter_reset'
    assert result[0]['delta'] is None
    assert result[0]['observed_nonnegative_segment_delta'] == 6
    assert result[1]['delta'] == 2
    assert result[1]['observed_seconds'] == 3


def test_raw_metrics_decimal_nanosecond_timestamp(tmp_path):
    path = tmp_path / 'scrape.jsonl'
    path.write_text('{"t": 1798070400.123456789, "target":"prefill", "m":{"atom:prefill_admission_stops_total{dp_rank=\\"0\\",reason=\\"cost_limit\\"}": 26}}\n')
    rows, sources, errors = read_metrics([('p', path)])
    assert not errors
    assert rows[0]['time_ns'] == DAY+123456789
    assert rows[0]['labels']['reason'] == 'cost_limit'


def test_window_requires_exact_integer_ns(tmp_path):
    with pytest.raises(ValueError, match='integer'):
        flow.analyze([], window_ns=[1.1, 2.2])


def test_occupancy_explicit_counts_unioned_by_worker_thread():
    p = process(spans=[span(start=0, end=5*NS), span(req='8', slot=2, start=2*NS, end=7*NS),
                       span('runner.forward', start=NS, end=4*NS)])
    result = flow.occupancy([p], [dict(node='p', dp_rank=0, workers=2)], [0, 10*NS])['processes'][0]
    assert result['all_declared_workers_observed_active_seconds'] == 3
    assert result['simultaneous_observed_load_threads_seconds'] == {'0': 3, '1': 4, '2': 3}
    assert result['mean_observed_active_load_threads'] == 1
    assert result['host_forward_union_seconds'] == 3
    assert result['zero_observation_is_idle'] is False


def test_occupancy_unknown_workers_and_clipped_coverage():
    p = process(spans=[span(flag='clipped')])
    unmeasured = flow.occupancy([p], [], [0, 10*NS])
    assert unmeasured['status'] == 'not measured'
    assert unmeasured['reason'] == 'worker declarations unavailable for observed store.load spans'
    row = flow.occupancy([p], [dict(node='p', dp_rank=0, workers=2)], [0, 10*NS])['processes'][0]
    assert row['recorded_span_coverage_complete'] is False
    assert row['flagged_intervals'][0]['flag'] == 'clipped'


def test_schedule_accounting_has_no_fixed_model_batch_size():
    records, processes = fixture()
    records['schedule'][0]['new_tokens'] = 123
    records['schedule'][0]['new'] = [123]
    flow.correlate(records, processes, None)
    result = flow.schedule_accounting(records['schedule'], [], [0, 10*NS])
    assert result['new_tokens'] == 123
    assert result['semantics'] == 'scheduled_new_prefill_tokens'
    assert result['complete_coverage'] == 'not measured'
    assert result['covered_seconds'] is None
    assert result['rank_step_pairing'] == 'not measured'


def test_cli_cannot_overwrite_inputs(tmp_path):
    path = tmp_path / 'input.log'
    path.write_text('original')
    with pytest.raises(SystemExit):
        flow.main(['--log', f'p={path}', '--output', str(path)])
    assert path.read_text() == 'original'


def test_cli_summary_output(tmp_path):
    output = tmp_path / 'output.json'
    assert flow.main(['--summary-only', '--output', str(output)]) == 0
    data = json.loads(output.read_text())
    assert data['schema_version'] == flow.SCHEMA
    assert 'load_ready_schedule' not in data


class EmptySlices:
    def __len__(self):
        return 0


def test_span_reader_decodes_every_lifetime(tmp_path):
    path = tmp_path / 'fake.bin'
    path.write_bytes(b'fake')
    calls = []
    def decoder(path, *, headers_only=False, life=None, **kwargs):
        calls.append((headers_only, life))
        return dict(meta=dict(pid=20, ppid=10, start_ticks=100+int(life or 0)),
                    stats=dict(lives=[{}, {}], life=life, error=None), mono_to_epoch=0,
                    anchors=[], threads={}, slices=EmptySlices(), notes=[])
    processes, errors = read_spans([('p', path)], decoder=decoder)
    assert not errors
    assert calls == [(True, None), (False, 0), (False, 1)]
    assert len({p['process_instance'] for p in processes}) == 2


def test_reused_parent_pid_cannot_bind_worker_to_arbitrary_engine_lifetime():
    records, processes = fixture()
    extra = copy.deepcopy(processes[1])
    extra['process_instance'] = '10:190:0'
    extra['notes'] = []
    processes.append(extra)
    row = flow.correlate(records, processes, None)[0]
    assert row['ready']['status'] == 'not measured'


def test_service_instances_allow_request_reuse_without_cross_join():
    records, processes = fixture()
    later = copy.deepcopy(processes)
    for p in later:
        p['instance'] = 'later'
    processes.extend(later)
    row = flow.correlate(records, processes, None)[0]
    assert row['terminal']['status'] == 'matched'
    assert row['ready']['status'] == 'matched'


def test_raw_recorded_nodes_are_separate_counter_series():
    a, b = metric(1, 5), metric(2, 7)
    a['recorded_node'] = 'P'
    b['recorded_node'] = 'D0'
    rows = flow.gate_deltas([a, b], None)['series']
    assert len(rows) == 2
    assert all(r['delta'] is None for r in rows)


def test_conflicting_same_time_gate_samples_are_ambiguous():
    rows = flow.gate_deltas([metric(1, 5), metric(1, 7)], None)['series']
    assert rows[0]['status'] == 'ambiguous'
    assert rows[0]['delta'] is None


def test_slow_threshold_declared_sampling_stays_sample_scoped(tmp_path):
    path = tmp_path / 'p.log'
    path.write_text('[atom 00:00:01] [OFFLOAD-LOAD-PROF] req=7 pid=20 dp_rank=0 status=ok total_ms=4000\n')
    report = flow.analyze([dict(node='p', path=path, sampling='slow_threshold')],
                          log_date='2026-12-24', log_timezone='UTC')
    assert report['load_summary']['population_scope'] == 'observed records only'
    assert report['load_summary']['sampling'][0]['sampling'] == 'slow_threshold'
    assert report['schedule_accounting']['covered_seconds'] is None


def test_covered_seconds_requires_explicit_capture_evidence_and_no_parse_error():
    records, processes = fixture()
    flow.correlate(records, processes, None)
    src = dict(complete_capture=True, coverage_ns=[0, 10*NS], declared_coverage_ns=[0, 10*NS], sampling='all')
    good = flow.schedule_accounting(records['schedule'], [src], [0, 10*NS])
    assert good['covered_seconds'] == 10
    src['parse_errors'] = 1
    bad = flow.schedule_accounting(records['schedule'], [src], [0, 10*NS])
    assert bad['covered_seconds'] is None


def test_existing_worker_startup_supplies_occupancy_denominator():
    records, processes = fixture()
    startup = [dict(node='p', instance='run', pid=20, dp_rank=0, load_workers=2, source=source(1))]
    specs = flow.worker_declarations(processes, startup, [])
    assert specs[0]['workers'] == 2
    assert specs[0]['worker_count_source'] == 'startup log'
    row = flow.occupancy(processes, specs, [0, 10*NS])['processes'][0]
    assert row['declared_workers'] == 2
    assert row['load_active_union_seconds'] == 1


@pytest.mark.parametrize('startup_count', [None, 2])
def test_absent_load_spans_explain_unmeasured_occupancy_even_with_startup_workers(startup_count):
    processes = [process(spans=[span('runner.forward')])]
    startup = [] if startup_count is None else [
        dict(node='p', instance='run', pid=20, dp_rank=0, load_workers=startup_count, source=source())]
    workers = flow.worker_declarations(processes, startup, [])
    result = flow.occupancy(processes, workers, [0, 10*NS])
    assert result == dict(status='not measured', processes=[], reason='no store.load spans observed')


def test_missing_worker_denominator_retains_measured_active_union():
    _, processes = fixture()
    specs = flow.worker_declarations(processes, [], [])
    assert specs[0]['workers'] is None
    row = flow.occupancy(processes, specs, [0, 10*NS])['processes'][0]
    assert row['declared_workers'] is None
    assert row['load_active_union_seconds'] == 1
    assert row['all_declared_workers_observed_active_seconds'] is None
    assert row['observed_worker_occupancy_fraction'] is None


def test_explicit_worker_count_overrides_existing_startup():
    _, processes = fixture()
    startup = [dict(node='p', pid=20, dp_rank=0, load_workers=2, source=source())]
    specs = flow.worker_declarations(processes, startup, [dict(node='p', dp_rank=0, workers=3)])
    assert specs[0]['workers'] == 3
    assert specs[0]['worker_count_source'] == 'explicit override'


def test_conflicting_startup_counts_are_unknown():
    _, processes = fixture()
    startup = [dict(node='p', pid=20, dp_rank=0, load_workers=n, source=source(n)) for n in (2, 3)]
    specs = flow.worker_declarations(processes, startup, [])
    assert specs[0]['workers'] is None
    assert specs[0]['worker_count_ambiguity'] is True


def test_legacy_load_format_preserves_duration_without_new_identity_fields(tmp_path):
    path = tmp_path / 'p.log'
    path.write_text('[atom 00:00:01] [OFFLOAD-LOAD-PROF] rank=0 req=7 status=ok total_ms=123\n')
    report = flow.analyze([('p', path)])
    assert report['load_summary']['fields']['total_ms']['mean'] == 123
    assert report['errors']['logs'] == []
    assert report['load_ready_schedule'][0]['correlation'].startswith('not measured')
    assert report['load_ready_schedule'][0]['dp_rank'] is None


def test_malformed_gate_labels_and_missing_scrapes_prevent_delta(tmp_path):
    path = tmp_path / 'scrape.jsonl'
    key = 'atom:prefill_admission_stops_total{dp_rank="0",reason="cost_limit"}'
    rows = [dict(t=1, target='prefill', m={key: 1}), dict(t=2, target='prefill', error='timeout'),
            dict(t=3, target='prefill', m={key: 3}), dict(t=4, target='prefill', m={}),
            dict(t=5, target='prefill', m={key: 5}),
            dict(t=6, target='prefill', m={'atom:prefill_admission_stops_total{dp_rank="0",dp_rank="1"}': 6}),
            dict(t=7, target='prefill', m={'atom:prefill_admission_stops_total{dp_rank="0",bogus}': 7})]
    path.write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
    records, _, errors = read_metrics([('p', path)])
    assert len(errors) == 2
    report = flow.gate_deltas(records, [0, 8*NS], parse_errors=errors)['series'][0]
    assert report['status'] == 'interrupted'
    assert report['delta'] is None
    assert len(report['interruptions']) == 2
    assert report['accepted_interval_seconds'] == 0


def test_gate_delta_preserves_disjoint_accepted_segments(tmp_path):
    path = tmp_path / 'scrape.jsonl'
    key = 'atom:prefill_admission_stops_total{dp_rank="0",reason="cost_limit"}'
    rows = [dict(t=1, target='prefill', m={key: 1}), dict(t=2, target='prefill', m={key: 2}),
            dict(t=3, target='prefill', error='timeout'), dict(t=4, target='prefill', m={key: 4}),
            dict(t=5, target='prefill', m={key: 5})]
    path.write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
    records, _, errors = read_metrics([('p', path)])
    assert not errors
    report = flow.gate_deltas(records, None)['series'][0]
    assert report['status'] == 'interrupted'
    assert report['delta'] is None
    assert report['observed_nonnegative_segment_delta'] == 2
    assert report['accepted_interval_seconds'] == 2


def test_missing_span_label_produces_unknown_and_installed_label_can_measure_zero():
    _, processes = fixture()
    specs = flow.worker_declarations(processes, [], [])
    report = flow.occupancy(processes, specs, [0, 10*NS])['processes'][0]
    assert report['host_forward_union_seconds'] is None
    assert report['host_rpc_wait_union_seconds'] is None
    assert report['engine_kv_wait_union_seconds'] is None
    processes[0]['recorded_labels'] = ['runner.forward', 'rpc.dequeue.wait']
    processes[1]['recorded_labels'] = ['loop.kv_wait']
    report = flow.occupancy(processes, specs, [0, 10*NS])['processes'][0]
    assert report['host_forward_union_seconds'] == 0
    assert report['host_rpc_wait_union_seconds'] == 0
    assert report['engine_kv_wait_union_seconds'] == 0


@pytest.mark.parametrize('contents', ['{broken', '[]', '{"logs": 3}', '{"window_ns": [1, 1]}'])
def test_cli_malformed_manifest_reports_controlled_error(tmp_path, capsys, contents):
    path = tmp_path / 'manifest.json'
    path.write_text(contents)
    with pytest.raises(SystemExit) as error:
        flow.main(['--manifest', str(path)])
    assert error.value.code == 2
    assert 'Traceback' not in capsys.readouterr().err


def test_analysis_source_fingerprints_the_executed_reader():
    report = flow.analyze([])
    assert report['analysis_source']['path'].endswith('prefill_flow.py')
    assert len(report['analysis_source']['sha256']) == 64
    names = {item['path'].rsplit('/', 1)[-1] for item in report['analysis_dependencies']}
    assert names == {'prefill_flow_inputs.py', 'metrics_summary.py', 'atom_sysprof_spans.py',
                     'prefill_sync.py', 'request_lifecycle.py'}


@pytest.mark.parametrize('legacy_log', [False, True])
def test_spans_without_dp_identity_still_report_observed_occupancy(tmp_path, monkeypatch, legacy_log):
    p = process(dp=None, spans=[span()])
    monkeypatch.setattr(flow, 'read_spans', lambda inputs: ([p], []))
    logs = []
    if legacy_log:
        path = tmp_path / 'p.log'
        path.write_text('[atom 00:00:02] [OFFLOAD-LOAD-PROF] rank=0 req=7 status=ok total_ms=1000\n')
        logs = [('p', path)]
    report = flow.analyze(logs, spans=[('p', 'already-decoded.bin')], window_ns=[0, 10*NS])
    row = report['occupancy']['processes'][0]
    assert row['status'] == 'observed'
    assert row['dp_rank'] is None
    assert row['process_instance'] == p['process_instance']
    assert row['load_active_union_seconds'] == 1
    assert row['declared_workers'] is None


def test_explicit_unknown_dp_worker_count_can_use_pid_and_lifetime():
    p = process(dp=None, spans=[span()])
    spec = dict(node='p', dp_rank=None, pid=p['pid'], process_instance=p['process_instance'], workers=2)
    workers = flow.worker_declarations([p], [], [spec])
    row = flow.occupancy([p], workers, [0, 10*NS])['processes'][0]
    assert row['dp_rank'] is None
    assert row['declared_workers'] == 2
    assert row['observed_worker_occupancy_fraction'] == 0.05


def test_markdown_exposes_observed_metrics_and_missing_denominators(tmp_path):
    path = tmp_path / 'p.log'
    path.write_text('[atom 00:00:01] [OFFLOAD-LOAD-PROF] rank=0 req=7 status=ok total_ms=123 get_ms=100\n')
    report = flow.analyze([('p', path)])
    text = flow.markdown(report)
    assert '| Total service | 1 | 123.000000 |' in text
    assert '| GET accumulation | 1 | 100.000000 |' in text
    assert '| Unpack | 0 | not measured (None) |' in text
    assert 'Observed worker occupancy fraction' in text
    assert 'Independently established covered seconds not measured (None)' in text
    assert 'Gate counters are not measured' in text


def test_markdown_gate_metrics_are_separate_and_limited():
    report = flow.analyze([])
    gates = []
    for metric in ('atom:prefill_admission_stops_total', 'atom:prefill_admission_gate_seconds_total'):
        for i in range(12):
            gates.append(dict(node='p', target='prefill', dp_rank='0', metric=metric,
                              labels={'gate': f'gate{i}'}, status='observed_delta', delta=i+1, observed_seconds=10))
    report['gate_deltas']['series'] = gates
    text = flow.markdown(report)
    assert 'Observed delta in seconds' in text and 'Observed delta in stops' in text
    assert text.count('| gate11 |') == 2
    assert '| gate0 |' not in text and '| gate1 |' not in text
    assert 'Up to ten positive observed deltas per metric' in text


@pytest.mark.parametrize('flag,complete', [('resumed', True), ('clipped', False), ('unwound', False), ('unknown', False)])
def test_generator_resume_is_observed_coverage_and_uncertain_flags_remain_visible(flag, complete):
    p = process(spans=[span(), span('rpc.dequeue.wait', flag=flag, start=4*NS, end=5*NS)])
    row = flow.occupancy([p], [dict(node='p', dp_rank=0, workers=2)], [0, 10*NS])['processes'][0]
    assert row['recorded_span_coverage_complete'] is complete
    assert row['flagged_intervals'] == [dict(label='rpc.dequeue.wait', flag=flag, count=1)]
    assert bool(row['uncertain_intervals']) is not complete
    assert row['host_rpc_wait_union_seconds'] == 1
    assert row['load_active_union_seconds'] == 1


@pytest.mark.parametrize('index,name', [(0, 'host_load'), (1, 'terminal')])
def test_resumed_segment_cannot_establish_complete_load_or_terminal_call(index, name):
    records, processes = fixture()
    processes[0]['spans'][index]['flag'] = 'resumed'
    row = flow.correlate(records, processes, None)[0]
    assert row[name]['status'] == 'incomplete'
    assert 'resumed generator segment' in row[name]['reason']


def test_markdown_node_headers_name_the_recording_source():
    text = flow.markdown(flow.analyze([]))
    assert '| Recording node |' in text
    assert '| Node |' not in text

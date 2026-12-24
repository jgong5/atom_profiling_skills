"""Request lifecycles retain population, process identity and unavailable evidence."""
import copy

import pytest

from hostview import prefill_flow
from hostview.prefill_flow_inputs import read_spans
from hostview.request_lifecycle import lifecycle

NS = 1_000_000_000


def fixture():
    common = dict(node='p', instance='run', dp_rank=0, decode_stats=dict(lost_total=0, notes_partial=0,
                  chunks_decoded=10, chunks_total=10), observed_anchor_interval_ns=[0, 20*NS],
                  metadata_errors=[], arg_faults=0, threads_overflow=0, tracepoint_dropped=0)
    notes = [dict(req='7', name=name, time_ns=t*NS, slot=0, b=991, source_note=i)
             for i, (name, t) in enumerate([('req.arrive', 1), ('req.admit', 4), ('d.first', 9)])]
    engine = dict(copy.deepcopy(common), pid=10, ppid=1, role='engine', process_instance='10:1',
                  expected_worker_processes=1, spans=[], notes=notes)
    load = dict(label='store.load', start_ns=5*NS, end_ns=7*NS, slot=1,
                args=dict(req='7'), flag='', source_slice=0)
    worker = dict(copy.deepcopy(common), pid=20, ppid=10, role='model_worker', process_instance='20:2',
                  spans=[load], notes=[], recorded_labels=['store.load'])
    return copy.deepcopy([engine, worker])


def request(processes):
    return lifecycle(processes, [0, 10*NS])['requests'][0]


def test_complete_chain_and_clipped_occupancy():
    report = lifecycle(fixture(), [3*NS, 8*NS])
    assert report['first_output_selected']['requests'] == 0
    assert report['single_load_completion_selected']['requests'] == 1
    row = report['requests'][0]
    assert row['durations_ns'] == dict(arrive_to_first_admit=3*NS, arrive_to_last_admit=3*NS,
                                     arrive_to_first_output=8*NS, first_admit_to_load_start=NS,
                                     load_service=2*NS, load_end_to_first_output=2*NS)
    occ = report['interval_occupancy']['groups']['all']
    assert occ['arrive_to_first_admit']['mean_requests'] == .2
    assert occ['arrive_to_first_output']['mean_requests'] == 1
    assert occ['load_end_to_first_output']['request_seconds'] == 1


def test_window_is_half_open_and_endpoint_population_is_separate():
    assert lifecycle(fixture(), [7*NS, 9*NS])['single_load_completion_selected']['requests'] == 1
    assert lifecycle(fixture(), [7*NS, 9*NS])['first_output_selected']['requests'] == 0
    assert lifecycle(fixture(), [9*NS, 10*NS])['first_output_selected']['requests'] == 1


def test_multiple_admits_retain_first_and_last_without_assigning_reason():
    processes = fixture()
    processes[0]['notes'].append(dict(req='7', name='req.admit', time_ns=6*NS))
    row = request(processes)
    assert row['admit_ns'] == [4*NS, 6*NS]
    assert row['durations_ns']['arrive_to_last_admit'] == 5*NS
    assert row['durations_ns']['first_admit_to_load_start'] == NS


@pytest.mark.parametrize('change,reason', [
    ('arrive', 'arrival_note_count_not_one'), ('first', 'first_output_note_count_not_one'),
    ('admit', 'admission_not_observed'), ('duplicate', 'arrival_note_count_not_one'),
    ('bad_time', 'note_time_contradiction')])
def test_incomplete_or_contradictory_notes_never_enter_durations(change, reason):
    processes = fixture()
    notes = processes[0]['notes']
    if change in ('arrive', 'admit', 'first'):
        notes.pop({'arrive': 0, 'admit': 1, 'first': 2}[change])
    elif change == 'duplicate':
        notes.append(copy.deepcopy(notes[0]))
    else:
        notes[1]['time_ns'] = 10*NS
    row = request(processes)
    assert reason in row['reasons']
    assert not row['durations_ns']


def test_no_observed_load_requires_complete_capture_and_topology():
    processes = fixture()
    processes[1]['spans'] = []
    assert request(processes)['load']['status'] == 'no_observed_load'
    del processes[0]['expected_worker_processes']
    assert request(processes)['load']['status'] == 'unknown'


@pytest.mark.parametrize('change', ['missing_worker', 'cross_node', 'cross_instance', 'cross_dp',
                                    'short_capture', 'missing_target', 'lost', 'missing_arg', 'unknown_decode'])
def test_absence_is_unknown_when_evidence_is_incomplete(change):
    processes = fixture()
    worker = processes[1]
    worker['spans'] = []
    if change == 'missing_worker':
        processes.pop()
    elif change.startswith('cross_'):
        worker[{'cross_node': 'node', 'cross_instance': 'instance', 'cross_dp': 'dp_rank'}[change]] = 'other'
    elif change == 'short_capture':
        worker['observed_anchor_interval_ns'][0] = 2*NS
    elif change == 'missing_target':
        worker['recorded_labels'] = []
    elif change == 'lost':
        worker['decode_stats']['lost_total'] = 1
    elif change == 'unknown_decode':
        worker['decode_stats'] = {}
    else:
        worker['spans'] = [dict(label='store.load', args={}, start_ns=5*NS, end_ns=7*NS)]
    assert request(processes)['load']['status'] == 'unknown'


@pytest.mark.parametrize('index', [0, 1])
def test_reused_pid_lifetimes_are_never_selected_by_time_proximity(index):
    processes = fixture()
    extra = copy.deepcopy(processes[index])
    extra['process_instance'] += ':later'
    extra['observed_anchor_interval_ns'] = [100*NS, 120*NS]
    extra['notes'] = []
    processes.append(extra)
    report = lifecycle(processes, [0, 10*NS])
    assert report['requests'][0]['load']['status'] == 'unknown'
    assert report['excluded_workers']


def test_duplicate_input_is_diagnosed():
    processes = fixture()
    processes.append(copy.deepcopy(processes[0]))
    report = lifecycle(processes, [0, 10*NS])
    assert not report['requests']
    assert len(report['excluded_engines']) == 2


@pytest.mark.parametrize('duplicate', [False, True])
def test_worker_process_instance_must_be_present_and_unique(duplicate):
    processes = fixture()
    if duplicate:
        extra = copy.deepcopy(processes[1])
        extra['pid'] = 21
        extra['spans'] = []
        processes.append(extra)
        processes[0]['expected_worker_processes'] = 2
    else:
        processes[1]['process_instance'] = None
    report = lifecycle(processes, [0, 10*NS])
    assert report['requests'][0]['load']['status'] == 'unknown'
    assert all(p['reason'] == 'missing_or_duplicate_worker_process_instance'
               for p in report['excluded_workers'])


def test_missing_chunk_statistics_do_not_establish_complete_capture():
    processes = fixture()
    for name in ('chunks_decoded', 'chunks_total'):
        del processes[1]['decode_stats'][name]
    processes[1]['spans'] = []
    row = request(processes)
    assert row['load']['status'] == 'unknown'
    assert 'chunk_integrity_not_recorded' in row['load']['absence_reasons']


@pytest.mark.parametrize('count', [0, True, 1.0])
def test_chunk_statistics_require_positive_integer_total(count):
    processes = fixture()
    processes[1]['decode_stats'].update(chunks_decoded=count, chunks_total=count)
    processes[1]['spans'] = []
    assert request(processes)['load']['status'] == 'unknown'


def test_occupancy_distinguishes_unavailable_intervals_from_zero_intersection():
    processes = fixture()
    processes[1]['spans'] = []
    processes[0]['expected_worker_processes'] = None
    report = lifecycle(processes, [10*NS, 15*NS])
    stages = report['interval_occupancy']['groups']['all']
    assert stages['arrive_to_first_admit']['status'] == 'observed'
    assert stages['arrive_to_first_admit']['eligible_intervals'] == 1
    assert stages['arrive_to_first_admit']['mean_requests'] == 0
    assert stages['load_service']['status'] == 'not measured'
    assert stages['load_service']['eligible_intervals'] == 0
    assert stages['load_service']['mean_requests'] is None
    processes[0]['notes'].pop(0)
    report = lifecycle(processes, [0, 10*NS])
    assert report['interval_occupancy']['status'] == 'not measured'
    assert report['interval_occupancy']['groups']['all']['arrive_to_first_output']['request_seconds'] is None


@pytest.mark.parametrize('change', ['multiple', 'flag', 'shared_slot', 'bad_time'])
def test_uncertain_load_retains_observation_without_single_load_phase(change):
    processes = fixture()
    load = processes[1]['spans'][0]
    if change == 'multiple':
        processes[1]['spans'].append(copy.deepcopy(load))
    elif change == 'flag':
        load['flag'] = 'clipped'
    elif change == 'shared_slot':
        load['slot'] = 255
    else:
        load['end_ns'] = 10*NS
    row = request(processes)
    assert row['load']['status'] == 'observed_load'
    assert 'load_service' not in row['durations_ns']
    assert row['load_chain_exclusion']


def test_engine_note_loss_prevents_first_admit_claim():
    processes = fixture()
    processes[0]['decode_stats']['notes_partial'] = 1
    row = request(processes)
    assert not row['durations_ns']
    assert 'engine_capture_incomplete' in row['reasons']


def test_worker_loss_retains_positive_load_without_claiming_only_one_load():
    processes = fixture()
    processes[1]['decode_stats']['lost_total'] = 1
    row = request(processes)
    assert row['load']['status'] == 'observed_load'
    assert 'load_service' not in row['durations_ns']
    assert row['load_chain_exclusion'] == 'worker_capture_or_topology_incomplete'


@pytest.mark.parametrize('fingerprint', [None, 0, -2332108206916753928])
def test_missing_external_fingerprint_never_claims_client_bridge(fingerprint):
    processes = fixture()
    processes[0]['notes'][0]['b'] = fingerprint
    external = lifecycle(processes)['external_identity'][0]
    assert external['status'] == 'unavailable'
    assert external['missing_or_sentinel'] == 1
    assert external['client_bridge_established'] is False


def test_repeated_external_fingerprint_is_ambiguous():
    processes = fixture()
    more = copy.deepcopy(processes[0]['notes'])
    for n in more:
        n['req'] = '8'
    processes[0]['notes'].extend(more)
    external = lifecycle(processes)['external_identity'][0]
    assert external['duplicated_fingerprint_notes'] == 2
    assert external['status'] == 'unavailable'


def test_summary_only_omits_per_request_records():
    report = lifecycle(fixture(), [0, 10*NS], include_records=False)
    assert 'requests' not in report
    assert report['all_observed']['requests'] == 1


def test_reader_preserves_note_payload_and_source_index(tmp_path):
    class Notes(list):
        def name(self, index):
            return 'req.arrive'
    path = tmp_path/'fake.bin'
    path.write_bytes(b'fake')
    def decoder(path, **kwargs):
        return dict(meta=dict(pid=10, ppid=1, start_ticks=2, tp_dropped=0),
                    stats=dict(lives=[{}], life=0), mono_to_epoch=100, anchors=[], threads={},
                    slices=[], notes=Notes([(7, 3, 19, 44, -123)]))
    processes, errors = read_spans([dict(node='p', path=path, expected_worker_processes=2)], decoder=decoder)
    assert not errors
    assert processes[0]['notes'] == [dict(name='req.arrive', req='44', time_ns=107, slot=3,
                                         kind=19, a=44, b=-123, source_note=0)]
    assert processes[0]['expected_worker_processes'] == 2


def test_prefill_flow_additive_integration(monkeypatch):
    monkeypatch.setattr(prefill_flow, 'read_spans', lambda _: (fixture(), []))
    report = prefill_flow.analyze([], spans=['ignored'], window_ns=[0, 10*NS], include_records=False)
    assert report['schema_version'] == 'atom.sysprof.prefill-flow/1'
    assert report['request_lifecycle']['first_output_selected']['requests'] == 1
    assert 'requests' not in report['request_lifecycle']
    assert 'Internal request lifecycle' in prefill_flow.markdown(report)

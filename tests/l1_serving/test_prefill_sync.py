"""Synchronization attribution retains thread identity and observation boundaries."""
import random

import pytest

from hostview.prefill_sync import duration, intersection_duration, synchronization, union
from hostview.prefill_flow_inputs import read_spans


def span(label, lo, hi, slot=1, depth=0, cpu=None, flag=''):
    return dict(label=label, start_ns=lo, end_ns=hi, slot=slot, depth=depth, cpu_ns=cpu, flag=flag)


def process(spans=(), **kwargs):
    return dict(node='p', pid=20, process_instance='run:20:0', dp_rank=0,
                spans=list(spans), recorded_labels=[], **kwargs)


def one(spans, window=(0, 200)):
    return synchronization([process(spans)], list(window))['processes'][0]


def test_random_unions_and_intersections():
    rng = random.Random(838)
    for _ in range(1000):
        a = [(rng.randrange(-20, 21), rng.randrange(-20, 21)) for _ in range(12)]
        b = [(rng.randrange(-20, 21), rng.randrange(-20, 21)) for _ in range(12)]
        ac = {x for lo, hi in a for x in range(lo, hi)}
        bc = {x for lo, hi in b for x in range(lo, hi)}
        assert duration(union(a)) == len(ac)
        assert intersection_duration(union(a), union(b)) == len(ac & bc)


def test_cpu_bounds_and_overlap():
    r = one([span('store.load', 0, 100, cpu=70),
             span('cuda.event_sync', 10, 90, depth=1),
             span('runner.forward', 40, 100)])
    assert r['cpu_inside_observed_sync_lower_seconds'] == 50/1e9
    assert r['cpu_inside_observed_sync_upper_seconds'] == 70/1e9
    assert r['sync_with_host_forward_seconds'] == 50/1e9
    assert r['sync_with_host_forward_fraction'] == 50/80


def test_concurrent_threads_do_not_sum_into_union():
    r = one([span('store.load', 0, 100), span('cuda.event_sync', 0, 100, depth=1),
             span('store.load', 50, 150, slot=2), span('cuda.event_sync', 50, 150, slot=2, depth=1),
             span('runner.forward', 25, 125)])
    assert r['sync_sum_seconds'] == 200/1e9
    assert r['sync_union_seconds'] == 150/1e9
    assert r['sync_with_host_forward_seconds'] == 100/1e9
    assert r['cpu_inside_observed_sync_lower_seconds'] is None


def test_ambiguous_parents_are_not_selected():
    r = one([span('store.load', 0, 100), span('store.load', 0, 90),
             span('cuda.event_sync', 10, 80, depth=1)])
    assert r['observed_nested_sync_calls'] == 0
    assert r['excluded']['ambiguous_parent'] == 1


def test_wrong_thread_depth_and_flag_are_excluded():
    r = one([span('store.load', 0, 100),
             span('cuda.event_sync', 10, 80, slot=2, depth=1),
             span('cuda.event_sync', 10, 80, depth=0),
             span('cuda.event_sync', 10, 80, depth=1, flag='clipped'),
             span('cuda.event_sync', 10, 80, depth=None)])
    assert r['excluded'] == {'no_complete_parent': 2, 'sync_flag_or_missing_depth': 2}


def test_clipped_parent_is_not_a_complete_load():
    r = one([span('store.load', 0, 100, flag='clipped'),
             span('cuda.event_sync', 10, 80, depth=1)])
    assert r['observed_nested_sync_calls'] == 0
    assert r['excluded']['load_flag_or_missing_depth'] == 1


def test_window_crossing_load_has_no_cpu_bound():
    r = one([span('store.load', -100, 100, cpu=180),
             span('cuda.event_sync', -80, 80, depth=1)], window=(0, 50))
    assert r['sync_union_seconds'] == 50/1e9
    assert r['cpu_bounded_complete_loads'] == 0
    assert r['excluded']['cpu_parent_crosses_window'] == 1


def test_missing_labels_and_forward_are_unknown():
    r = one([span('store.load', 0, 100)])
    assert r['status'] == 'not measured'
    assert r['sync_union_seconds'] is None
    r = one([span('store.load', 0, 100), span('cuda.event_sync', 10, 80, depth=1)])
    assert r['sync_with_host_forward_seconds'] is None


def test_captured_zero_is_not_idle_claim():
    p = process([span('store.load', 0, 100)])
    p['recorded_labels'] = ['cuda.event_sync', 'runner.forward']
    p['observed_anchor_interval_ns'] = [0, 200]
    r = synchronization([p], [0, 200])['processes'][0]
    assert r['sync_union_seconds'] == 0
    assert r['sync_with_host_forward_fraction'] is None
    assert r['population_sampling'] == 'not measured'


def test_process_lifetimes_cannot_cross_join():
    p = process([span('store.load', 0, 100)])
    q = process([span('cuda.event_sync', 10, 80, depth=1)])
    q['process_instance'] = 'run:20:1'
    r = synchronization([p, q], [0, 200])
    assert len(r['processes']) == 1
    assert r['processes'][0]['observed_nested_sync_calls'] == 0


@pytest.mark.parametrize('cpu', [None, -1, 101, True, 20.5])
def test_invalid_cpu_is_not_zero(cpu):
    r = one([span('store.load', 0, 100, cpu=cpu), span('cuda.event_sync', 10, 80, depth=1)])
    assert r['cpu_bounded_complete_loads'] == 0
    assert r['cpu_inside_observed_sync_lower_seconds'] is None


def test_no_window_is_unmeasured():
    assert synchronization([], None)['status'] == 'not measured'


def test_decoder_preserves_sync_depth_and_cpu(tmp_path):
    path = tmp_path/'spans.bin'
    path.write_bytes(b'fixture')
    class Slices:
        def __len__(self): return 1
        def __getitem__(self, index): return (1, 'cuda.event_sync', 10, 20, 3, '', 7)
        def args_of(self, index): return {}
    def decoder(path, *, headers_only=False, life=None, **kwargs):
        return dict(meta=dict(pid=20, ppid=10, start_ticks=100),
                    stats=dict(lives=[{}], life=life, error=None), mono_to_epoch=1000,
                    anchors=[], threads={}, slices=Slices(), notes=[])
    rows, errors = read_spans([('p', path)], decoder=decoder)
    assert not errors
    s = rows[0]['spans'][0]
    assert s['depth'] == 3 and s['cpu_ns'] == 7 and s['start_ns'] == 1010


def test_shared_slot_never_establishes_thread_identity():
    r = one([span('store.load', 0, 100, slot=255, cpu=70),
             span('cuda.event_sync', 10, 90, slot=255, depth=1)])
    assert r['observed_nested_sync_calls'] == 0
    assert r['cpu_bounded_complete_loads'] == 0
    assert r['excluded']['shared_slot_sync'] == 1


def test_window_outside_capture_is_unmeasured():
    p = process([span('store.load', 0, 100)])
    p['recorded_labels'] = ['cuda.event_sync', 'runner.forward']
    p['observed_anchor_interval_ns'] = [0, 100]
    r = synchronization([p], [200, 300])['processes'][0]
    assert r['status'] == 'not measured' and r['sync_union_seconds'] is None


def test_unwound_forward_is_excluded_from_overlap():
    r = one([span('store.load', 0, 100, cpu=70), span('cuda.event_sync', 10, 90, depth=1),
             span('runner.forward', 0, 100, slot=2, flag='unwound')])
    assert r['sync_with_host_forward_seconds'] is None
    assert r['forward_overlap_observation_incomplete']


def test_nested_load_groups_are_conservatively_excluded():
    n = 10000
    spans = [span('store.load', 0, 3*n)]
    for i in range(n):
        spans += [span('store.load', 3*i, 3*i+2, depth=1), span('cuda.event_sync', 3*i, 3*i+1, depth=2)]
    r = one(spans, window=(0, 3*n))
    assert r['excluded']['load_overlaps_same_thread_load'] == n+1
    assert r['excluded']['ambiguous_parent'] == n
    assert r['observed_nested_sync_calls'] == 0


@pytest.mark.parametrize('case', ['shared_slot', 'unwound_forward'])
def test_binary_recording_preserves_uncertainty(tmp_path, case):
    import json
    from hostview.prefill_flow_inputs import _decoder
    from hostview.prefill_sync import SHARED_SLOT
    decoder = _decoder()
    import drain
    assert decoder.__globals__['SHARED_SLOT'] == SHARED_SLOT
    if case == 'shared_slot':
        targets = {1: 'store.load', 2: 'cuda.event_sync'}
        records = [(0, 1, 1, 255), (0, 1, 7, 255), (10, 2, 1, 255), (90, 2, 2, 255),
                   (70, 1, 8, 255), (100, 1, 2, 255)]
    else:
        targets = {1: 'store.load', 2: 'cuda.event_sync', 3: 'other.parent', 4: 'runner.forward'}
        records = [(0, 1, 1, 1), (0, 1, 7, 1), (0, 3, 1, 2), (5, 4, 1, 2),
                   (10, 2, 1, 1), (90, 2, 2, 1), (70, 1, 8, 1), (100, 1, 2, 1), (100, 3, 2, 2)]
    path = tmp_path/(case+'.bin')
    ring = bytearray(drain.BASE)
    metadata = dict(meta_version=2, role='model_worker', pid=20, ppid=10, start_ticks=100,
                    host='fixture', threads_overflow=2 if case == 'shared_slot' else 0,
                    targets=[dict(fid=fid, label=label) for fid, label in targets.items()])
    blob = json.dumps(metadata).encode()
    ring[drain.HDR.size:drain.HDR.size+len(blob)] = blob
    for slot in {r[3] for r in records}:
        drain.THR.pack_into(ring, drain.THR_OFF+slot*drain.THR.size, 100+slot, slot, b'fixture-thread')
    def anchor(t):
        drain.HDR.pack_into(ring, 0, drain.HDR_MAGIC, 1, 20, drain.REC.size, 1024,
                            t, 1000+t, t, len(blob))
        return ring
    body = b''.join(drain.REC.pack(t, index, fid, kind, slot)
                    for index, (t, fid, kind, slot) in enumerate(records))
    with path.open('wb') as output:
        good = drain.write_header(output.fileno(), anchor(0), drain.write_block(output.fileno()))
        drain.write_records(output.fileno(), anchor(200), 0, len(records), [(0, body)], good)
    processes, errors = read_spans([('p', path)], decoder=decoder)
    assert not errors
    row = synchronization(processes, [1000, 1200])['processes'][0]
    if case == 'shared_slot':
        assert row['observed_nested_sync_calls'] == 0 and row['cpu_bounded_complete_loads'] == 0
    else:
        assert row['sync_with_host_forward_seconds'] is None
        assert row['forward_flag_counts'] == {'unwound': 1}
        assert row['decode_loss_or_error']

"""LOAD terminal names, payloads and invalid identity markers stay distinct."""
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from hostview.export import tpnotes as tp
from hostview.prefill_flow_inputs import read_spans, NOTE_LABELS
from hostview.request_lifecycle import lifecycle

EXPECTED = {16: 'state.load_ok', 17: 'state.load_failed', 18: 'load.joint_ok',
            19: 'load.joint_failed', 20: 'load.engine_ok', 21: 'load.engine_failed',
            22: 'load.identity_unsupported'}


class Notes(list):
    names = EXPECTED

    def name(self, index):
        return self.names[self[index][2]]


def test_source_consumer_contract_when_atom_source_supplied():
    root = os.environ.get('ATOM_SOURCE_ROOT')
    if not root:
        pytest.skip('ATOM_SOURCE_ROOT is required for cross-repository contract check')
    path = Path(root)/'atom/utils/tracepoints.py'
    spec = importlib.util.spec_from_file_location('contract_atom_tp', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.NAMES == tp.NAMES
    assert all(name in NOTE_LABELS for name in EXPECTED.values())


def test_reader_retains_generations_and_separates_invalid_identity(tmp_path):
    path = tmp_path/'span.bin'
    path.write_bytes(b'fixture')
    rows = Notes([(i, 0, i, 7, -1 if i <= 17 else 3) for i in range(16, 22)]
                 + [(22, 0, 22, 20, 0)])
    def decode(*args, **kwargs):
        return dict(meta=dict(pid=1, ppid=0, start_ticks=1, role='engine'),
                    stats=dict(lives=[{}], life=0), mono_to_epoch=100, anchors=[],
                    slices=[], notes=rows, threads={})
    processes, errors = read_spans([dict(node='p', path=path)], decoder=decode)
    assert not errors
    process = processes[0]
    assert len(process['notes']) == 6
    assert [n['b'] for n in process['notes']] == [-1, -1, 3, 3, 3, 3]
    assert {n['req'] for n in process['notes']} == {'7'}
    assert process['note_diagnostics'] == [dict(name='load.identity_unsupported',
        time_ns=122, slot=0, kind=22, terminal_kind=20, b=0, source_note=6)]
    report = lifecycle(processes)
    assert {row['req'] for row in report['requests']} == {'7'}
    assert report['all_observed']['requests'] == 1


def test_export_keeps_generation_and_adds_no_unguarded_request_flows():
    notes = tp.TpNotes()
    rows = Notes([(i, 0, i, 7, -1 if i <= 17 else 3) for i in range(16, 22)]
                 + [(22, 0, 22, 20, 0)])
    data = dict(notes=rows, meta=dict(host='p', pid=3, start_ticks=4),
                mono_to_epoch=100, stats={})
    notes.add(data, 'life1', 0, 'P', (100, 200), {0: 3}, lambda tid: tid)
    assert not notes.links()
    emitted = []
    notes.write(SimpleNamespace(instant=lambda *args, **kwargs: emitted.append((args, kwargs))))
    for i, (args, kwargs) in enumerate(emitted[:6]):
        assert args[2] == EXPECTED[i+16]
        assert args[3]['request_id'] == 7
        assert args[3]['generation'] == (-1 if i < 2 else 3)
        assert 'seq_key' not in args[3]
    assert emitted[-1][0][2] == 'load.identity_unsupported'
    assert 'request_id' not in emitted[-1][0][3]


@pytest.mark.parametrize('include_records', [True, False])
def test_analyze_retains_worker_terminals_with_process_identity(monkeypatch, include_records):
    from hostview import prefill_flow
    from test_request_lifecycle import fixture
    processes = fixture()
    worker = processes[1]
    worker['notes'] = [dict(name=EXPECTED[k], req='7', time_ns=k, slot=0,
                           kind=k, a=7, b=-1 if k < 18 else 3, source_note=k-16)
                       for k in range(16, 20)]
    worker['note_diagnostics'] = [dict(name=EXPECTED[22], terminal_kind=19,
                                      time_ns=22, slot=0, kind=22, b=0, source_note=4)]
    monkeypatch.setattr(prefill_flow, 'read_spans', lambda _: (processes, []))
    report = prefill_flow.analyze([], spans=['unused'], include_records=include_records)
    saved = next(p for p in report['processes'] if p['role'] == 'model_worker')
    assert saved['process_instance'] == worker['process_instance']
    assert saved['node'] == worker['node'] and saved['ppid'] == worker['ppid']
    assert saved['load_terminal_notes'] == [dict(n, generation=n['b']) for n in worker['notes']]
    assert saved['note_diagnostics'] == worker['note_diagnostics']
    assert report['request_lifecycle']['all_observed']['requests'] == 1

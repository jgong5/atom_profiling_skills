"""Optional recording regression with input and expected measurements supplied externally."""
import json
import os
from pathlib import Path

import pytest

from hostview.prefill_flow import analyze, gate_deltas
from hostview.prefill_flow_inputs import read_metrics


def _subset(actual, expected):
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(key in actual and _subset(actual[key], value)
                                                for key, value in expected.items())
    if isinstance(expected, float):
        return actual == pytest.approx(expected)
    return actual == expected


@pytest.mark.skipif(not all(os.environ.get(name) for name in
                           ('PREFILL_FLOW_HISTORICAL_MANIFEST', 'PREFILL_FLOW_HISTORICAL_EXPECTATIONS')),
                    reason='optional recordings and their expected measurements are supplied externally')
def test_optional_full_capture_regression():
    manifest = json.loads(Path(os.environ['PREFILL_FLOW_HISTORICAL_MANIFEST']).read_text())
    expected = json.loads(Path(os.environ['PREFILL_FLOW_HISTORICAL_EXPECTATIONS']).read_text())
    result = analyze(**manifest, include_records=False)
    assert _subset(result, expected['report'])
    if 'gate_window_ns' in expected:
        rows, _, errors = read_metrics(manifest.get('metrics', []))
        gates = gate_deltas(rows, expected['gate_window_ns'], parse_errors=errors)['series']
        for item in expected.get('gate_series', []):
            matching = [row for row in gates if _subset(row, item['match'])]
            assert len(matching) == 1, item['match']
            assert _subset(matching[0], item['expected']), item

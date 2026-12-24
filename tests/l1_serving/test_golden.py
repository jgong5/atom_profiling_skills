"""The host fixture's export equals the recorded golden: every track's digest (trace_canon) and the export's notes.

The golden was recorded before the host view moved into L1. A PR that changes it is a behaviour change and lists
every track it moves. HOSTVIEW_UPDATE_GOLDEN=1 rewrites it.
"""

import json
import os
from pathlib import Path

import host_fixture
import pytest
import trace_canon

GOLDEN = Path(__file__).parent / "golden" / "host_run.json"


def test_golden_host_run_export(tmp_path, monkeypatch):
    pytest.importorskip("perfetto", reason="the perfetto package (v59.1) is not importable")
    from hostview.export.run import export_run

    monkeypatch.delenv("ATOM_SYSPROF_OVERLAY", raising=False)
    run = host_fixture.build(tmp_path / "runs")
    sub = {str(run): "<RUN>"}
    notes = export_run(str(run), str(tmp_path / "run.pftrace"), point=host_fixture.POINT, agg_jobs=1)
    spans = {a["scope"]: a for _, name, a in trace_canon.events(str(tmp_path / "run.pftrace"), "run phases")
             if name == "atom.coverage" and a.get("family") == "span files"}
    # This fixture declares its old drain paths without creating those files.
    assert set(spans) == {"D0", "D1", "P"}
    assert all(a["key"] == "M-HOOK" and a["measured"] is False and "unreadable" in a["status"]
               for a in spans.values())
    got = {"tracks": trace_canon.digest(str(tmp_path / "run.pftrace"), sub),
           "notes": [trace_canon._sub(n, sub) for n in notes]}
    if os.environ.get("HOSTVIEW_UPDATE_GOLDEN"):
        GOLDEN.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n")
    want = json.loads(GOLDEN.read_text())
    diff = trace_canon.compare(got["tracks"], want["tracks"])
    if got["notes"] != want["notes"]:
        diff.append(f"notes {got['notes']}")
    assert not diff, "\n".join(diff)

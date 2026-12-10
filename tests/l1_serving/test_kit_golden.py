# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The kit importer's output on the synthetic kit run equals the recorded golden (import-kit and export-run --point).

The golden was recorded before the RunSource refactor; a change of it is a behaviour change and lists, in its commit,
every track it moves. SYSPROF_UPDATE_GOLDEN=1 rewrites it.
"""

import json
import os
from pathlib import Path

import pytest

import trace_canon

GOLDEN = Path(__file__).parent / "golden" / "kit_run.json"


def _outputs(run: Path, point: str, tmp: Path) -> dict:
    pytest.importorskip("perfetto", reason="the perfetto package (v59.1) is not importable")
    from hostview.export.run import export_run
    from hostview.legacy.kit_run import import_kit_run

    sub = {str(run): "<RUN>"}
    notes = import_kit_run(str(run), point, str(tmp / "kit.pftrace"))
    export_run(str(run), str(tmp / "export.pftrace"), point=point, agg_jobs=1)
    return {"import-kit": {"tracks": trace_canon.by_process(trace_canon.digest(str(tmp / "kit.pftrace"), sub)),
                           "notes": [trace_canon._sub(n, sub) for n in notes]},
            "export-run": {"tracks": trace_canon.by_process(trace_canon.digest(str(tmp / "export.pftrace"), sub))}}


def test_kit_import_and_export_match_the_golden(kit_run, tmp_path):
    got = _outputs(*kit_run, tmp_path)
    if os.environ.get("SYSPROF_UPDATE_GOLDEN"):
        GOLDEN.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n")
    want = json.loads(GOLDEN.read_text())
    diff = []
    for part in want:
        diff += [f"{part}: {x}" for x in trace_canon.compare(got[part]["tracks"], want[part]["tracks"])]
        if want[part].get("notes") != got[part].get("notes"):
            diff.append(f"{part}: notes {got[part].get('notes')}")
    assert not diff, "\n".join(diff)

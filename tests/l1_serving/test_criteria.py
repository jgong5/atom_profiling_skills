# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A criterion is declared once: a row added to (or changed in) ``hostview/criteria.py: CRITERIA`` reaches the
verdict's order, status, judgement, lever, gain and both outputs with no other edit."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

import host_fixture as sf


def test_criterion_declared_once(tp_bin, tmp_path, monkeypatch):
    from hostview import criteria, verdict
    from hostview import coverage as cov
    from hostview.export.run import export_run

    run = sf.build(tmp_path / "runs")
    trace = str(tmp_path / "run.pftrace")
    export_run(str(run), trace, point=sf.POINT, agg_jobs=1)
    rows = list(criteria.CRITERIA)
    at = [r.id for r in rows].index("S8") + 1
    rows.insert(at, criteria.Row("S12", "S", "system", "window", "probe_share", ("pp-stage", "tracepoints")))
    monkeypatch.setattr(criteria, "CRITERIA", tuple(rows))

    out = tmp_path / "out"
    args = SimpleNamespace(trace=trace, out_dir=str(out), ceiling=None, register=None, stage_ref=None,
                           decode_ref=None, held_ok=None)
    assert verdict.main_verdict(args) == 0
    js = json.loads((out / "verdict.json").read_text())
    ids = [c["id"] for c in js["criteria"]]
    assert ids[ids.index("S12") - 1:ids.index("S12") + 2] == ["S8", "S12", "C"]  # the table's place
    c = js["criteria"][ids.index("S12")]
    # the producer's intervals are present: only the absent need is named, by its coverage status
    assert (c["role"], c["scope"], c["pass"], c["status"], c["note"]) == (
        "system", "window", None, "not measured", cov.TP_UNMEASURED)
    md = (out / "verdict.md").read_text()
    lines = [ln for ln in md.splitlines() if ln.startswith(("| S8 |", "| S12 |", "| C |"))]
    assert [ln.split(" | ")[0] for ln in lines] == ["| S8", "| S12", "| C"]
    assert f"| S12 | system | window | - | - | not measured | n/a |  |  | - | {cov.TP_UNMEASURED} |" in md


def _failing(verdict, cid: str, scope: str):
    v = verdict.Verdict(run="", point="", binding_role="producer", binding_why="", gpu_bound="", first_fail=None)
    v.criteria = [verdict.Criterion(cid, scope, 0.5, "<= 0.1", False, "-", "M")]
    return v


def test_a_rows_flags_lever_and_gain_decide_the_judgement(tmp_path, monkeypatch):
    from hostview import criteria, verdict

    reg = tmp_path / "register.md"
    reg.write_text("| S1 | probe topic |\n| S2 | KFD probe topic |\n")
    v = _failing(verdict, "S8", "nodes")
    verdict._gains(v, {"infx": {"tok_s_gpu": 100.0}}, None)
    verdict._levers(v, str(reg))
    verdict._judge(v)
    assert (v.criteria[0].gain_tok_s_gpu, v.criteria[0].lever, v.structural) == (
        0.0, "measurement: the node sampler (gpuclk) on every host", [])
    assert v.failing == ["S8 ~+0 tok/s/GPU [lever measurement: the node sampler (gpuclk) on every host]"]

    def gain(k, c):
        return k.tok * 0.25, "probe model"

    rows = [replace(r, flags=("structural",), lever=("probe",), gain=gain) if r.id == "S8" else r
            for r in criteria.CRITERIA]
    monkeypatch.setattr(criteria, "CRITERIA", tuple(rows))
    v = _failing(verdict, "S8", "nodes")
    verdict._gains(v, {"infx": {"tok_s_gpu": 100.0}}, None)
    verdict._levers(v, str(reg))
    verdict._judge(v)
    c = v.criteria[0]
    # the KFD row is V1's alone; the structural row is listed apart, not ranked
    assert (c.gain_tok_s_gpu, c.gain_basis, c.lever) == (25.0, "probe model", "S1")
    assert (v.structural, v.failing, v.gpu_bound) == ([c], [], "no")


def test_a_criterion_without_a_row_fails_where_it_is_made():
    from hostview import criteria, verdict

    with pytest.raises(KeyError, match="criterion S99: no row in CRITERIA"):
        verdict.Criterion("S99", "window", None, "-", None, "-", "n/a")
    with pytest.raises(ValueError, match="criterion S12"):
        criteria.Row("S12", "S", "system", "window", None, ("no such input",))


def test_a_row_no_input_made_names_its_engine_families_and_keeps_its_target():
    """A placeholder's engine family reads as the trace lacks its track: the GC row the engine-GC why, the gate rows
    the re-import of a family the scrape has; S9 keeps its target."""
    from hostview import verdict

    v = verdict.Verdict(run="", point="", binding_role="", binding_why="", gpu_bound="", first_fail=None)
    v.coverage = {("gc-pause", ""): "present", ("prefill-admission", ""): "present"}
    v.why = {"producer": "not measured: P", "decode": "not measured: D", "engine gc": "in the trace (atom.gc, the card)"}
    verdict._complete(v)
    by = {c.id: c for c in v.criteria}
    assert by["P9"].note == ("not measured: no hook coverage row in the trace; producer stage intervals: not measured: P; "
                             "engine GC pauses: in the trace (atom.gc, the card)")
    assert by["S5"].note == f"not measured: P; gate seconds: {verdict._engine_why(v, 'prefill-admission')}"
    assert verdict.REIMPORT in by["S5"].note
    assert (by["S9"].target, by["S9"].note) == ("<= 0.15", "not measured: P; decode steps: not measured: D")
    assert "V1" not in by  # the validity rows are built after

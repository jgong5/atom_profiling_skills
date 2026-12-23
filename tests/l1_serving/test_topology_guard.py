# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import json
from pathlib import Path

import pytest

from hostview.topology import guard_from_launch, guard_from_recording, guarded_card_rows


@pytest.mark.parametrize("argv", [
    ["--enable-dp-attention", "--tensor-parallel-size", "2"],
    ["--enable_dp_attention", "-tp", "4"],
    ["--data-parallel-size", "2"],
    ["-dp=4"],
    ["--data_parallel_size=2", "-pp", "2"],
    ["--tensor-parallel-size", "bad"],
])
def test_explicit_unsupported_topologies(argv):
    result = guard_from_launch({"prefill": {"argv": argv}})
    assert result["status"] == "not judged"
    assert result["affected_servers"][0]["server"] == "prefill"


@pytest.mark.parametrize("argv", [
    [], ["-tp", "2", "-pp", "2"], ["--pipeline-parallel-size", "2"],
    ["--enable-dp-attention", "-tp", "1"], ["-dp", "1"],
])
def test_single_dp_unchanged(argv):
    assert guard_from_launch({"prefill": {"argv": argv}}) == {}


def test_last_option_and_string_argv():
    assert not guard_from_launch({"p": {"argv": "-dp 4 --data-parallel-size=1"}})
    assert guard_from_launch({"p": {"argv": "-dp 1 --data-parallel-size=4"}})


def test_recording_snapshots_are_read_only(tmp_path):
    (tmp_path / "launch").mkdir()
    manifest = {"servers": [{"name": "p", "snapshot": "launch/p.json"}]}
    (tmp_path / "run.json").write_text(json.dumps(manifest))
    snapshot = tmp_path / "launch/p.json"
    snapshot.write_text(json.dumps({"argv": ["--enable-dp-attention", "-tp", "2"]}))
    before = snapshot.read_bytes()
    assert guard_from_recording(tmp_path)
    assert snapshot.read_bytes() == before


def test_card_hides_derived_values_and_keeps_client_facts():
    guard = guard_from_launch({"p": {"argv": ["-dp", "2"]}})
    rows = [{"ord": 1, "section": "run", "item": "TTFT", "value": "5", "note": "client"},
            {"ord": 2, "section": "producer PP stage", "item": "F", "value": "1.9", "note": "old"},
            {"ord": 3, "section": "finding", "item": "decode full", "value": "yes", "note": "old"}]
    output = guarded_card_rows(rows, guard)
    assert output[1] == rows[0]
    assert output[2]["value"] == output[3]["value"] == "not judged"
    assert rows[1]["value"] == "1.9"
    assert guarded_card_rows(rows, {}) is rows


def test_guard_does_not_erase_direct_validity_or_client_errors():
    from hostview.verdict import Criterion, Verdict, _apply_topology_guard

    value = Verdict(run="fixture", point="profiling", binding_role="", binding_why="", gpu_bound="", first_fail=None)
    value.topology_guard = guard_from_launch({"d": {"argv": ["--enable-dp-attention", "-tp", "4"]}})
    value.criteria = [Criterion("D6", "d", 1.9, "target", False, "source", "M"),
                      Criterion("S7", "client", 7, "target", False, "source", "M"),
                      Criterion("V1", "host", 0.1, "target", False, "source", "M"),
                      Criterion("V3", "Store", 0.9, "target", True, "source", "M"),
                      Criterion("V4", "Store", 0.0, "target", True, "source", "M")]
    value.invalid = "Measured KFD eviction exceeds the threshold"
    _apply_topology_guard(value)
    assert value.criteria[0].passed is None
    assert value.criteria[0].value is None
    assert value.criteria[1].passed is False and value.criteria[1].value == 7
    assert value.criteria[2].passed is False and value.criteria[2].value == 0.1
    assert all(c.passed is None and c.value is None for c in value.criteria[3:])
    assert value.gpu_bound == "invalid"
    assert value.ceiling["tok_s"] is None
    assert not value.ranked and not value.losses and not value.binding_role


def test_l1_does_not_invent_ratio_when_guarded():
    from l1_timeline import breakdown

    guard = guard_from_launch({"p": {"argv": ["-dp", "2"]}})
    report = {"panels": [{"id": "prefill_ttft", "role": "prefill", "series": {}},
                         {"id": "decode_itl", "role": "decode", "series": {}}]}
    e2e, verdict = breakdown(report, topology_guard=guard)
    assert verdict["verdict"] == "not judged"
    assert verdict["itl_forward_share"] is None
    assert not e2e["itl_vs_batch"]


def test_l1_hides_unreviewed_report_means_and_split():
    from l1_timeline import breakdown

    guard = guard_from_launch({"p": {"argv": ["-dp", "2"]}})
    report = {"panels": [
        {"id": name, "role": role, "unit": "ms", "series": {"mean": [[1, 20]]},
         "instances": {"combined": {"series": {"mean": [[1, 20]]}}}}
        for name, role in [("prefill_ttft", "prefill"), ("decode_ttft", "decode"),
                           ("prefill_gpu_forward", "prefill"), ("decode_itl", "decode"),
                           ("mesh_ttft", "mesh")]]}
    e2e, verdict = breakdown(report, topology_guard=guard)
    assert e2e["ttft_ms"] is e2e["itl_ms"] is None
    assert all(value is None for value in e2e["ttft_split_ms"].values())
    assert not e2e["per_instance"] and not e2e["itl_vs_batch"]
    assert verdict["verdict"] == "not judged"


def test_capacity_does_not_execute_legacy_ledger(monkeypatch):
    from hostview import capacity, topology

    guard = guard_from_launch({"p": {"argv": ["-dp", "2"]}})
    monkeypatch.setattr(topology, "guard_from_trace", lambda tp: guard)

    class Trace:
        def query(self, *args):
            raise AssertionError("legacy capacity SQL executed")

    output = capacity.ledger(Trace())
    assert output["topology_guard"] == guard
    assert output["skipped"]
    assert "not measured" in capacity.render_md(output)


def test_compare_load_does_not_execute_legacy_metrics(monkeypatch):
    from hostview import compare, topology

    guard = guard_from_launch({"p": {"argv": ["-dp", "2"]}})
    monkeypatch.setattr(topology, "guard_from_trace", lambda tp: guard)

    class Trace:
        closed = False

        def query(self, *args):
            raise AssertionError("legacy compare SQL executed")

        def close(self):
            self.closed = True

    trace = Trace()
    monkeypatch.setattr(compare, "_tp", lambda path: trace)
    run = compare.load("fixture", "DEP2")
    assert trace.closed
    assert run.norm["topology_guard"] == guard
    assert not run.rows and not run.absent


def test_compare_cli_withholds_automatic_attribution(monkeypatch, capsys):
    from types import SimpleNamespace
    from hostview import compare

    guard = guard_from_launch({"p": {"argv": ["-dp", "2"]}})
    monkeypatch.setattr(compare, "source", lambda path: (path, None))
    monkeypatch.setattr(compare, "load_refs", lambda args: {})
    monkeypatch.setattr(compare, "load", lambda path, label, **kw:
                        compare.Run(path, label, norm={"topology_guard": guard} if label == "DEP2" else {}))
    args = SimpleNamespace(labels="", label_a="DEP2", label_b="PP2", traces=["a", "b"], json=True)
    assert compare.main_compare(args) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["status"] == "not judged"
    assert output["rows"] == [] and output["attribution"] is None


def test_query_warns_but_preserves_user_sql(monkeypatch, capsys):
    from types import SimpleNamespace
    from hostview import cli, topology

    guard = guard_from_launch({"p": {"argv": ["-dp", "2"]}})
    monkeypatch.setattr(topology, "guard_from_trace", lambda tp: guard)
    monkeypatch.setattr(cli, "_tp", lambda path: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(cli, "_rows", lambda tp, sql: [{"explicit_query_value": 1.408}])
    assert cli.cmd_query(SimpleNamespace(trace="fixture", include=[], sql="SELECT 1.408", json=True)) == 0
    output = capsys.readouterr()
    assert json.loads(output.out) == [{"explicit_query_value": 1.408}]
    assert "Warning." in output.err and "Raw SQL output remains unmodified" in output.err


def test_verdict_bypasses_pp_and_d6_calculation(tmp_path, monkeypatch):
    import os
    import host_fixture as sf
    from hostview import verdict
    from hostview.export.run import export_run

    binary = os.environ.get("ATOM_SYSPROF_TP_BIN")
    if not binary or not os.access(binary, os.X_OK):
        pytest.skip("trace_processor_shell unavailable")
    pytest.importorskip("perfetto")
    run = sf.build(tmp_path / "run")
    snapshot = run / "launch/prefill.json"
    data = json.loads(snapshot.read_text())
    data["argv"] += ["--enable-dp-attention", "--tensor-parallel-size", "2"]
    snapshot.write_text(json.dumps(data))
    trace = tmp_path / "run.pftrace"
    export_run(str(run), str(trace), point=sf.POINT, agg_jobs=1)

    def forbidden(*args, **kwargs):
        raise AssertionError("unsupported derived calculation executed")

    for name in ("_producer", "_decode", "_capacity", "_binding", "_gains", "_store"):
        monkeypatch.setattr(verdict, name, forbidden)
    result = verdict.build(str(trace))
    assert result.topology_guard
    assert result.gpu_bound == "undetermined"
    assert not result.producer and not result.decode and not result.capacity and not result.decode_peers
    assert all(c.passed is None for c in result.criteria if c.id not in {"V1", "S7"})
    assert "Derived serving verdict is not judged" in verdict.render_md(result)

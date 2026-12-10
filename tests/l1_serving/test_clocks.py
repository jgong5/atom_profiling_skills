# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""One clock path (hostview.clocks): a host's offset is the mean of the two the recording measured, and the exporter,
the recorder's log slicer and sessions place one moment of that host at the same time with it; a host whose two
offsets moved more than 1 ms apart gets a warning."""

import json
import tomllib

import pytest

import harness_fixture as hf
import host_fixture as sf
import trace_canon


def test_shift_is_the_mean_of_both_ends_and_a_drift_over_1_ms_warns():
    from hostview import clocks

    def host(name, start, end):
        return {"name": name, "clock": {"start": {"offset_us": start, "uncertainty_us": 5.0},
                                        "end": {"offset_us": end, "uncertainty_us": 9.0}}}

    hosts = [host("a", 100.0, 300.0), host("b", 0.0, 2500.0), {"name": "c", "clock": {"start": {"offset_us": None}}}]
    t = clocks.table(hosts)
    assert clocks.shift(hosts, "a") == pytest.approx(200e-6) and "warning" not in t["a"]
    assert (t["a"]["drift_us"], t["a"]["uncertainty_us"]) == (200.0, 9.0)
    assert clocks.shift(hosts, "b") == pytest.approx(1250e-6) and t["b"]["warning"].startswith("clock of b moved +2.5 ms")
    assert clocks.shift(hosts, "c") == clocks.shift(hosts, None) == 0.0 and "c" not in t  # not measured: not moved


def test_one_moment_of_a_skewed_host_lands_at_one_time_everywhere(tmp_path):
    pytest.importorskip("perfetto", reason="the perfetto package (v59.1) is not importable")
    from hostview import record, sessions
    from hostview.export.run import export_run
    from hostview.harness import spec

    run = sf.build(tmp_path / "runs")  # host-b's clock: 0.250 s ahead at the start, 0.252 s at the end
    mean = sum(sf.OFF_B) / 2
    # the exporter: D1's first process sample, stamped TA + mean on host-b, is at TA
    export_run(str(run), str(tmp_path / "t.pftrace"), point=sf.POINT, agg_jobs=1)
    first = trace_canon.decoded(str(tmp_path / "t.pftrace"))[f"D1-{sf.HOST_B[-1]} · EngineCore / threads"][0]
    assert first[1] == pytest.approx(sf.TA * 1e9, abs=1e3)
    # the log slicer: a server log on host-b asked for from a mark the mean carries into the next second, the start
    # offset alone would not
    d = hf.fast({"aiperf": ["aiperf"]}, hosts=[{"name": sf.HOST_B, "exec": []}], nodes=[{"name": "D1"}],
                servers=[{"name": "decode1", "role": "decode", "url": "http://127.0.0.1:1"}])
    s = spec.resolve(spec.parse(tomllib.loads(spec.dump(d))), tmp_path / "rec")
    dr = record.Driver(s, tmp_path / "rec" / "host")
    dr.create("given", "test")
    dr.m["hosts"] = json.loads((run / "run.json").read_text())["hosts"]
    dr.m["servers"][0]["log"] = {"kind": "log_exec", "argv": ["echo", "{since}"]}
    mark = sf.TA + 0.7495
    assert int(mark + mean) == int(sf.TA) + 1 != int(mark + sf.OFF_B[0])
    out = dr.log_slices({"decode1": {"t0": mark}})
    assert out["decode1"]["range"][0] == (dr.root / "logs/decode1.log").read_text().strip() == str(int(sf.TA) + 1)
    # sessions: AIPerf on host-b, its record of that moment matches the trace's request at TA
    rj = json.loads((run / "run.json").read_text())
    rj["load"] = {"node": "D1", "host": sf.HOST_B}
    (run / "run.json").write_text(json.dumps(rj))
    off = sessions.records_offset_ns(str(run))
    assert off == -round(mean * 1e9)
    t_host = round((sf.TA + mean) * 1e9)
    rec = (t_host, t_host + 10**9, True, None, None, None, 0, 0, 1000, 10, 0)
    assert sessions.match_records([rec], [(round(sf.TA * 1e9), 1000, 0)], off)["matched"] == 1
    assert sessions.match_records([rec], [(round(sf.TA * 1e9), 1000, 0)])["matched"] == 0  # the record's own clock

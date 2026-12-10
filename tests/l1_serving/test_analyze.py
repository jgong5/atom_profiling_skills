# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""hostview analyze: a recording into L1's timeline (artifacts/l1_timeline.pftrace.gz, with a global counter track
per report-data panel, statistic and instance) and artifacts/host/ (card, verdict and host.json, the findings' host
block)."""

import json
import os

import pytest

import host_fixture as sf

KEYS = {"spans", "clocks", "trace", "card", "verdict", "roles", "tp_state", "records_lost", "missing", "l2_target"}


def test_analyze_writes_l1_s_timeline_and_the_host_block(tmp_path, tp_bin):
    import l1_report
    from hostview import cli, query

    run = sf.build(tmp_path / "runs")
    run_dir = run.parent
    assert l1_report.main([str(run_dir)]) == 0
    assert cli.main(["analyze", str(run_dir)]) == 0
    host = json.loads((run_dir / "artifacts" / "host" / "host.json").read_text())
    assert set(host) == KEYS
    assert host["trace"] == "artifacts/l1_timeline.pftrace.gz" and (run_dir / host["trace"]).is_file()
    assert (run_dir / host["card"]).read_text().startswith("# Bottleneck card")
    vj = json.loads((run_dir / "artifacts" / "host" / "verdict.json").read_text())
    assert host["verdict"] == {"path": "artifacts/host/verdict.md", "gpu_bound": vj["gpu_bound"],
                               "binding_role": vj["binding_role"], "failing": ["S7"]}  # its KV-transfer failures
    assert (run_dir / host["verdict"]["path"]).is_file()
    assert host["spans"] is True  # prefill and decode0 run with the hook env
    assert host["clocks"] == [
        {"host": sf.HOST_A, "start_us": sf.OFF_A * 1e6, "end_us": sf.OFF_A * 1e6, "uncertainty_us": 30.0,
         "method": "exec"},
        {"host": sf.HOST_B, "start_us": sf.OFF_B[0] * 1e6, "end_us": sf.OFF_B[1] * 1e6, "uncertainty_us": 40.0,
         "method": "exec"}]
    assert host["roles"] == ["pp_head_engine", "pp_stage_engine", "model_worker", "kv_sender", "engine", "api"]
    assert (host["tp_state"], host["records_lost"]) == ("not measured: no readable drain header", None)
    assert {"input": "log decode0", "status": "not measured: no log for decode0 (stdout is a pipe)"} in host["missing"]
    assert not [m for m in host["missing"] if m["input"] == "inputs/report-data.json"]
    assert host["l2_target"] is None  # neither the producer binds nor a decode fails D6

    report = json.loads((run_dir / "inputs" / "report-data.json").read_text())
    want = {}
    for p in report["panels"]:
        for inst, series in (p.get("instances") or {}).items():
            for stat, pts in series["series"].items():
                if pts := [x for x in pts if x[1] is not None]:
                    want[f"{p['id']} {stat} [{inst}]"] = (len(pts), round((pts[0][0] - sf.OFF_A) * 1e9))
    assert "prefill_queue_time mean [10.0.0.1:8000]" in want and "decode_queues running [10.0.0.3:8000]" in want
    tp = query._tp(str(run_dir / host["trace"]))
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.base")
        names = ", ".join(f"'{n}'" for n in want)
        got = {r["name"]: (r["n"], r["ts"]) for r in query._rows(
            tp, f"SELECT t.name, count(*) AS n, min(c.ts) AS ts FROM counter_track t JOIN counter c ON c.track_id = t.id "
                f"WHERE t.name IN ({names}) GROUP BY t.name")}
        scoped = query._rows(tp, f"SELECT name FROM process_counter_track WHERE name IN ({names}) "
                                 f"UNION ALL SELECT track AS name FROM atom_proc_counter_iv WHERE track IN ({names})")
    finally:
        tp.close()
    assert got == {k: (n, pytest.approx(ts, abs=1e3)) for k, (n, ts) in want.items()}  # at their time, shifted
    assert scoped == []  # global tracks: no process view reads them


def test_without_report_data_the_host_block_names_it(tmp_path, tp_bin):
    from hostview import analyze

    run = sf.build(tmp_path / "runs")
    assert analyze.analyze(run)["status"] == "ok"
    host = json.loads((run.parent / "artifacts" / "host" / "host.json").read_text())
    (miss,) = [m for m in host["missing"] if m["input"] == "inputs/report-data.json"]
    assert miss["status"].startswith("not measured: no inputs/report-data.json")


def test_a_clock_not_taken_reads_why():
    from hostview.analyze import _clocks

    hosts = [{"name": "h", "clock": {"start": {"host": "h", "offset_us": None, "error": "ssh: timed out"},
                                     "end": {"host": "h", "offset_us": None, "error": "ssh: timed out"}}},
             {"name": "g", "clock": {}}]
    assert _clocks(hosts) == [
        {"host": "h", "start_us": None, "end_us": None, "uncertainty_us": None, "method": "not measured: ssh: timed out"},
        {"host": "g", "start_us": None, "end_us": None, "uncertainty_us": None, "method": "not measured: no clock taken"}]


def test_the_drain_headers_give_tp_state_and_records_lost(tmp_path):
    """Two drain files: each header's tracepoint state once, and the records the ring lapped between chunks."""
    import drain
    from hostview.analyze import _drains
    from hostview.runsrc import SkillRun

    run = sf.build(tmp_path / "runs")
    spans = run / "nodes" / "P" / "spans"
    spans.mkdir()
    for pid, tp, chunks in ((20, "armed (/atom/utils/tracepoints.py)", ((0, 10), (15, 20))),
                            (21, "armed (/atom/utils/tracepoints.py)", ((0, 10), (10, 12))),
                            (30, "off (ATOM_SYSPROF_TP=0)", ((0, 4),))):
        meta = json.dumps({"role": "pp_head_engine", "tp": tp, "targets": []}).encode()
        ring = bytearray(drain.BASE)
        drain.HDR.pack_into(ring, 0, drain.HDR_MAGIC, 1, pid, drain.REC.size, 1024, 0, 0, 0, len(meta))
        ring[drain.HDR.size:drain.HDR.size + len(meta)] = meta
        fd = os.open(spans / f"spans-{sf.HOST_A}-{pid}-1.bin", os.O_RDWR | os.O_CREAT)
        try:
            good = drain.write_header(fd, ring, drain.write_block(fd))
            for lo, hi in chunks:
                body = b"".join(drain.REC.pack(k, k, 1, 1, 1) for k in range(lo, hi))
                good = drain.write_records(fd, ring, lo, hi, [(lo, body)], good)
        finally:
            os.close(fd)
    assert _drains(SkillRun(run)) == ("armed (/atom/utils/tracepoints.py); off (ATOM_SYSPROF_TP=0)", 5)


@pytest.mark.parametrize("vj, want", [
    ({"binding_role": "producer", "producer": {"binding_stage": 1}, "criteria": []},
     {"role": "prefill", "instance": "10.0.0.1:8000", "host": sf.HOST_A, "stage": 1,
      "reason": "the producer binds; PP stage 1 paces it"}),
    ({"binding_role": "decode", "producer": {"binding_stage": 1}, "criteria": [
        {"id": "D6", "scope": "D0-a", "pass": False, "value": 1.2, "note": "1.200 over its peers"},
        {"id": "D6", "scope": "D1-b", "pass": False, "value": 1.4, "note": "1.400 over its peers"},
        {"id": "D6", "scope": "D0-a/decode0", "pass": True, "value": 2.0, "note": "passes"}]},
     {"role": "decode", "instance": "10.0.0.3:8000", "host": sf.HOST_B, "stage": None,
      "reason": "decode D1-b fails D6: 1.400 over its peers"}),
    ({"binding_role": "decode", "criteria": [{"id": "D6", "scope": "D0-a/decode0", "pass": False, "value": 1.1,
                                              "note": "slow"}]},
     {"role": "decode", "instance": "10.0.0.2:8000", "host": sf.HOST_A, "stage": None,
      "reason": "decode D0-a/decode0 fails D6: slow"}),
    ({"binding_role": "demand", "criteria": [{"id": "D6", "scope": "D1-b", "pass": None, "value": None}]}, None),
])
def test_l2_target_follows_the_verdict(tmp_path, vj, want):
    """The producer's pacing stage when it binds, else the decode node that fails D6 by the most (a node's key or
    <node>/<server>), its /metrics instance and host from targets.json; else none."""
    from hostview.analyze import l2_target
    from hostview.runsrc import SkillRun

    assert l2_target(SkillRun(sf.build(tmp_path / "runs")), vj) == want

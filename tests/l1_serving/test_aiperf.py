# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""aiperf.AiperfDir on synthetic AIPerf artifact dirs (host_fixture's AIPerf host, host-a), and the importer's client
health built on it."""

import json

import pytest

import host_fixture as sf
import trace_canon

S, A = sf.S, sf.OFF_A  # the AIPerf host's clock minus the reference, s


def _dir(tmp_path, **kw):
    from hostview.aiperf import AiperfDir

    return AiperfDir(sf.write_aiperf(tmp_path / "aiperf", **kw))


def _on_a(events) -> list[float]:
    """The events' reference stamps on host-a's clock, to the ms."""
    return [round(e[0] + A, 3) for e in events]


def test_records_stream_once_in_file_order(tmp_path):
    recs = sf.records()
    late = recs[sf.N_WARM + sf.ERRS[1]]  # no answer: it ends where it starts
    late["metadata"]["request_end_ns"] = late["metadata"]["request_start_ns"]
    late["metrics"]["error_isl"] = {"value": 2500}
    recs[10]["metadata"].update(parent_correlation_id="sess-0-0", agent_depth=1)
    ad = _dir(tmp_path, recs=recs)
    with open(ad.path / "profile_export.jsonl", "a") as f:
        f.write('{"metadata": {"request_st')  # a torn last line
    got = ad.records()
    assert got is ad.records() and len(got) == sf.N_WARM + sf.N_PROF
    assert ad.record_stats == {"lines": 35, "bad_lines": 1, "no_start": 0, "records": 34}
    assert [r.x_request_id for r in got[:2]] == ["req-0000", "req-0001"]
    failed = [r for r in got if r.error]
    assert [(r.x_request_id, r.error, r.error_isl) for r in failed] == [
        ("req-0014", ("RequestError", "upstream 503"), 1140), ("req-0024", ("RequestError", "upstream 503"), 2500)]
    assert failed[1].t1 == failed[1].t0 and failed[0].ttft_ms == 0.0
    assert got[0].credit_ns == recs[0]["metadata"]["credit_issued_ns"] and got[0].phase == "warmup"
    assert got[10].parent == "sess-0-0" and got[10].depth == 1


def test_window_is_the_span_of_the_successful_profiling_records(tmp_path):
    recs = sf.records()
    md = [r["metadata"] for r in recs]
    assert _dir(tmp_path / "a").window() == (md[sf.N_WARM]["request_start_ns"], md[-1]["request_end_ns"])
    recs[-1]["error"] = {"type": "RequestError", "message": "late"}
    assert _dir(tmp_path / "b", recs=recs).window() == (md[sf.N_WARM]["request_start_ns"], md[-2]["request_end_ns"])
    assert _dir(tmp_path / "c", recs=recs[: sf.N_WARM]).window() is None


def test_phases_prefer_phase_time_ranges_then_either_log(tmp_path):
    ad = _dir(tmp_path / "a")
    assert ad.phases() == {k: [round((a + A) * S) / S, round((b + A) * S) / S] for k, (a, b) in sf.RANGES.items()}
    want = {k: [round(a + A, 3), round(b + A, 3)] for k, (a, b) in sf.RANGES.items()}
    dated = _dir(tmp_path / "b", ranges=None, console=True)
    assert dated.log_path.name == "aiperf.log" and dated.log_path.parent.name == "logs"
    assert {k: [round(x, 3) for x in v] for k, v in dated.phases().items()} == want
    (dated.path / "logs" / "aiperf.log").unlink()
    con = type(dated)(dated.path)
    assert con.log_path.name == "aiperf.log" and con.log_path.parent == con.path
    assert {k: [round(x, 3) for x in v] for k, v in con.phases().items()} == want  # its end is past local midnight
    credit_only = [e for e in sf.AIPERF if "started" not in e[3]] + [
        (sf.W0 - 0.45, "INFO", "records_manager", "Credit phase start: profiling")]
    ad = _dir(tmp_path / "d", ranges=None, events=credit_only)
    assert round(ad.phases()["profiling"][0], 3) == round(sf.W0 - 0.45 + A, 3)


@pytest.mark.parametrize("gmtoff", [8 * 3600, -5 * 3600, 5 * 3600 + 1800])
@pytest.mark.parametrize("anchor", ["ranges", "credit"])
def test_the_log_zone_comes_from_a_phase_start(tmp_path, gmtoff, anchor):
    ad = _dir(tmp_path, gmtoff=gmtoff, ranges=sf.RANGES if anchor == "ranges" else None, console=True)
    off, how = ad.zone()
    assert off == gmtoff and ("phase_time_ranges" if anchor == "ranges" else "credit_issued_ns") in how
    assert [round(t, 3) for t, _, _ in ad.lines()] == _on_a(sf.AIPERF)
    assert round(ad.client_start(), 3) == round(sf.AIPERF[0][0] + A, 3)  # 'Starting AIPerf System'
    (ad.path / "logs" / "aiperf.log").unlink()
    con = type(ad)(ad.path)
    assert con.zone()[0] == gmtoff
    assert [round(t, 3) for t, _, _ in con.lines()] == _on_a(sf.AIPERF)


def test_a_console_log_crossing_local_midnight_in_another_zone(tmp_path):
    t = sf.W0 + 13 * 3600 + 90  # 05:00:00 UTC: 00:00:00 at UTC-5
    ev = [(t - 30, "INFO", "cli", "Starting AIPerf System"),
          (t - 10, "NOTICE", "PhaseRunner", "Phase profiling (profiling) started"),
          (t + 10, "ERROR", "w", "Request x failed"),
          (t + 40, "NOTICE", "PhaseRunner", "Phase profiling (profiling) complete | completed=1,000, cancelled=0, "
           "errors=1")]
    ad = _dir(tmp_path, events=ev, gmtoff=-5 * 3600, ranges={"profiling": (t - 10.004, t + 39.990)}, console=True)
    (ad.path / "logs" / "aiperf.log").unlink()
    ad = type(ad)(ad.path)
    assert [round(x, 3) for x, _, _ in ad.lines()] == _on_a(ev)
    assert [round(x, 3) for x, _, _ in ad.lines(ref=t - 30)] == _on_a(ev)


def test_without_an_anchor_the_log_is_utc_and_a_console_log_is_not_placed(tmp_path):
    ad = _dir(tmp_path, recs=[], ranges=None, gmtoff=0, console=True)
    assert ad.zone() == (0, "UTC assumed (no phase start on the epoch clock)")
    assert [round(t, 3) for t, _, _ in ad.lines()] == _on_a(sf.AIPERF)
    (ad.path / "logs" / "aiperf.log").unlink()
    con = type(ad)(ad.path)
    assert con.lines() == [] and con.client_start() is None
    assert len(con.lines(ref=sf.AIPERF[0][0] - 1.0)) == len(sf.AIPERF)


def test_counts_drop_separators_and_cancelled_comes_from_the_log_only(tmp_path):
    ev = [*sf.AIPERF[:-1], (sf.W1 + 1.0, "NOTICE", "PhaseRunner", "Phase profiling (profiling) complete | "
                            "completed=67,300, cancelled=1,204, errors=0 | elapsed=181.50s")]
    recs = sf.records()
    recs[-1]["metadata"]["was_cancelled"] = True
    ad = _dir(tmp_path / "a", events=ev, recs=recs)
    assert ad.phase_counts() == {"phase": "profiling", "kind": "profiling", "completed": 67300, "cancelled": 1204,
                                 "errors": 0}
    assert ad.phase_counts("warmup")["cancelled"] == 0
    no_line = _dir(tmp_path / "b", events=sf.AIPERF[:-1], recs=recs)
    assert no_line.phase_counts() is None and any(r.cancelled for r in no_line.records())


def test_concurrency_and_aiperf_throughput_from_the_summary(tmp_path):
    ad = _dir(tmp_path)
    assert ad.concurrency() == (8, "profile_export_aiperf.json input_config.phases[profiling].concurrency")
    assert ad.total_tok_s() == 640.5
    (ad.path / "profile_export_aiperf.json").write_text(json.dumps(
        {"run_info": {"cli_command": "aiperf profile --url 'http://x' --concurrency 640 --benchmark-duration 60"}}))
    assert ad.concurrency() == (640, "profile_export_aiperf.json run_info.cli_command") and ad.total_tok_s() is None
    (ad.path / "profile_export_aiperf.json").unlink()
    assert ad.concurrency() == (None, "not measured: no concurrency in profile_export_aiperf.json")


def test_phase_ranges_are_read_from_the_head_of_a_large_export(tmp_path):
    from hostview.aiperf import AiperfDir

    head = '{"summary": {"pad": "' + "x" * ((1 << 20) - 40) + '", "phase_time_ranges": {"profiling": '
    body = '{"start_ns": 1000000000, "end_ns": 2000000000}}}, "metrics": {"m": [' + "1, " * 600000 + "1]}}"
    (tmp_path / "server_metrics_export.json").write_text(head + body)
    assert AiperfDir(tmp_path).phase_ranges() == {"profiling": (1_000_000_000, 2_000_000_000)}
    (tmp_path / "server_metrics_export.json").write_text('{"summary": {}, "metrics": {}}')
    assert AiperfDir(tmp_path).phase_ranges() == {}


def test_event_loop_overhead_with_a_thousands_separator():
    from hostview.export.importer import _rh_aiperf_log

    t = sf.W0 + 1.5
    late, errs, ev, last, n = _rh_aiperf_log(
        [(t, "WARNING", "Event loop for records_manager is taking too long to run. Overhead: 1,250.75ms")], t - 1, t + 1)
    assert late == {int(t): 1250.75} and n == 1 and last == t and not errs
    assert ev[(int(t), "aiperf: event loop late records_manager")]["severity"] == 2


def _health(run, tmp_path) -> tuple[set, str]:
    """The client health tracks of the run's export, and what its sources instant says of them."""
    from hostview.export.run import export_run

    tmp_path.mkdir(parents=True)
    out = str(tmp_path / "run.pftrace")
    export_run(str(run), out, point=sf.POINT, agg_jobs=1)
    tracks = {k.split(" / ")[-1] for k in trace_canon.digest(out) if "router / client health" in k}
    (src,) = [e[3] for v in trace_canon.decoded(out).values() for e in v if e[0] == "I" and e[2] == "atom.sources"]
    return tracks, src["router / client health"]


def test_client_health_writes_no_zeros_for_what_it_could_not_parse(tmp_path):
    pytest.importorskip("perfetto", reason="the perfetto package (v59.1) is not importable")
    run = sf.build(tmp_path / "runs")
    ad = run / "points" / sf.POINT / "aiperf"
    tracks, note = _health(run, tmp_path / "a")
    assert {"aiperf event loop late ms (max)", "aiperf log errors/s", "client send delay ms (max)",
            "client request errors/s", "responses 5xx/s"} <= tracks
    (ad / "logs" / "aiperf.log").write_text("not an AIPerf line\n")
    recs = sf.records()
    for r in recs:
        r["metadata"].pop("credit_issued_ns")
    (ad / "profile_export.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (run / "points" / sf.POINT / "logs" / "router.log").write_text("")
    tracks, note = _health(run, tmp_path / "b")
    assert not {"aiperf event loop late ms (max)", "aiperf log errors/s", "client send delay ms (max)",
                "responses 5xx/s", "requests started/s"} & tracks
    assert "client request errors/s" in tracks and "aiperf phases" in tracks
    assert "send delay not measured (no credit_issued_ns)" in note
    assert "logs/aiperf.log: no line in range in a known format (not parsed)" in note
    assert "router.log: 0 lines in range" in note


def test_the_source_digest_covers_the_shared_aiperf_log(tmp_path):
    _digest_moves_with(tmp_path, "shared/aiperf_log.py")


def test_the_source_digest_covers_the_runtime_launch_facts(tmp_path):
    _digest_moves_with(tmp_path, "skills/l1-serving/runtime/launchfacts.py")


def _digest_moves_with(tmp_path, edited):
    import shutil
    from pathlib import Path

    from hostview import source_digest

    root = Path(__file__).resolve().parents[2]
    for d in ("skills/l1-serving/hostview", "skills/l1-serving/runtime", "shared"):  # the repository's layout
        shutil.copytree(root / d, tmp_path / d, ignore=shutil.ignore_patterns("__pycache__"))
    away = tmp_path / "skills" / "l1-serving" / "hostview"
    before = source_digest(away)
    assert before == source_digest()
    with open(tmp_path / edited, "a") as f:
        f.write("\n")
    assert source_digest(away) != before

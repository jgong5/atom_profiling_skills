# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""aiperf.AiperfDir on synthetic AIPerf artifact dirs, and the kit importer's client health built on it."""

import json

import pytest

import kitrun_fixture as kf
import trace_canon

S = kf.S


def _dir(tmp_path, **kw):
    from hostview.aiperf import AiperfDir

    return AiperfDir(kf.write_aiperf_dir(tmp_path / "aiperf", **kw))


def test_records_stream_once_in_file_order(tmp_path):
    ad = _dir(tmp_path)
    recs = ad.records()
    assert recs is ad.records() and len(recs) == kf.N_WARM + kf.N_PROF
    assert ad.record_stats == {"lines": 41, "bad_lines": 1, "no_start": 0, "records": 40}
    assert [r.x_request_id for r in recs[:2]] == ["req-0000", "req-0001"]
    failed = [r for r in recs if r.error]
    assert [(r.x_request_id, r.error, r.error_isl) for r in failed] == [
        ("req-0026", ("RequestError", "upstream 503"), 2300), ("req-0031", ("RequestError", "no answer"), 2550)]
    assert failed[1].t1 == failed[1].t0 and failed[0].ttft_ms == 0.0
    assert recs[0].credit_ns == round((kf.W0 - 60 - 0.002) * S) and recs[0].phase == "warmup"
    assert recs[10].parent == "sess-b-0" and recs[10].depth == 1


def test_window_is_the_span_of_the_successful_profiling_records(tmp_path):
    assert _dir(tmp_path / "a").window() == (round((kf.W0 + 0.2) * S), round((kf.W1 + 0.4) * S))
    recs = kf._records()
    recs[-1]["error"] = {"type": "RequestError", "message": "late"}
    end = recs[-2]["metadata"]["request_end_ns"]
    assert _dir(tmp_path / "b", records=recs).window() == (round((kf.W0 + 0.2) * S), end)
    assert _dir(tmp_path / "c", records=recs[: kf.N_WARM]).window() is None


def test_phases_prefer_phase_time_ranges_then_either_log(tmp_path):
    ad = _dir(tmp_path / "a")
    assert ad.phases() == {k: [round(a * S) / S, round(b * S) / S] for k, (a, b) in kf.RANGES.items()}
    want = {"warmup": [kf.W0 - 60.0, kf.W0 - 3.0], "profiling": [kf.W0 - 0.5, kf.W1 + 1.0]}
    dated = _dir(tmp_path / "b", ranges=None)
    assert dated.log_path.name == "aiperf.log" and dated.log_path.parent.name == "logs"
    assert {k: [round(x, 3) for x in v] for k, v in dated.phases().items()} == want
    con = _dir(tmp_path / "c", ranges=None)
    (con.path / "logs" / "aiperf.log").unlink()
    con = type(con)(con.path)
    assert con.log_path.name == "aiperf.log" and con.log_path.parent == con.path
    assert {k: [round(x, 3) for x in v] for k, v in con.phases().items()} == want  # its end is past midnight
    credit_only = [e for e in kf.AIPERF_EVENTS if "started" not in e[3]]
    ad = _dir(tmp_path / "d", ranges=None, events=credit_only)
    assert round(ad.phases()["profiling"][0], 3) == round(kf.W0 - 0.45, 3)


@pytest.mark.parametrize("gmtoff", [8 * 3600, -5 * 3600, 5 * 3600 + 1800])
@pytest.mark.parametrize("anchor", ["ranges", "credit"])
def test_the_log_zone_comes_from_a_phase_start(tmp_path, gmtoff, anchor):
    ad = _dir(tmp_path, gmtoff=gmtoff, ranges=kf.RANGES if anchor == "ranges" else None)
    off, how = ad.zone()
    assert off == gmtoff and ("phase_time_ranges" if anchor == "ranges" else "credit_issued_ns") in how
    assert [round(t, 3) for t, _, _ in ad.lines()] == [round(e[0], 3) for e in kf.AIPERF_EVENTS]
    assert round(ad.client_start(), 3) == round(kf.CLIENT_START + 1.0, 3)
    (ad.path / "logs" / "aiperf.log").unlink()
    con = type(ad)(ad.path)
    assert con.zone()[0] == gmtoff
    assert [round(t, 3) for t, _, _ in con.lines()] == [round(e[0], 3) for e in kf.AIPERF_EVENTS]


def test_a_console_log_crossing_local_midnight_in_another_zone(tmp_path):
    t = kf.W0 + 5 * 3600 + 90  # 05:00:00 UTC: 00:00:00 at UTC-5
    ev = [(t - 30, "INFO", "cli", "Starting AIPerf System", "a.py:1"),
          (t - 10, "NOTICE", "PhaseRunner", "Phase profiling (profiling) started", "r.py:1"),
          (t + 10, "ERROR", "w", "Request x failed", "w.py:2"),
          (t + 40, "NOTICE", "PhaseRunner", "Phase profiling (profiling) complete | completed=1,000, cancelled=0, "
           "errors=1", "r.py:3")]
    ad = _dir(tmp_path, events=ev, gmtoff=-5 * 3600, ranges={"profiling": (t - 10.004, t + 39.990)})
    (ad.path / "logs" / "aiperf.log").unlink()
    ad = type(ad)(ad.path)
    assert [round(x, 3) for x, _, _ in ad.lines()] == [round(e[0], 3) for e in ev]
    assert [round(x, 3) for x, _, _ in ad.lines(ref=t - 30)] == [round(e[0], 3) for e in ev]


def test_without_an_anchor_the_log_is_utc_and_a_console_log_is_not_placed(tmp_path):
    ad = _dir(tmp_path, records=[], ranges=None)
    assert ad.zone() == (0, "UTC assumed (no phase start on the epoch clock)")
    assert [round(t, 3) for t, _, _ in ad.lines()] == [round(e[0], 3) for e in kf.AIPERF_EVENTS]
    (ad.path / "logs" / "aiperf.log").unlink()
    con = type(ad)(ad.path)
    assert con.lines() == [] and con.client_start() is None
    assert len(con.lines(ref=kf.CLIENT_START)) == len(kf.AIPERF_EVENTS)


def test_counts_drop_separators_and_cancelled_comes_from_the_log_only(tmp_path):
    ev = [*kf.AIPERF_EVENTS[:-1], (kf.W1 + 1.0, "NOTICE", "PhaseRunner", "Phase profiling (profiling) complete | "
                                  "completed=67,300, cancelled=1,204, errors=0 | elapsed=181.50s", "r.py:610")]
    recs = kf._records()
    recs[-1]["metadata"]["was_cancelled"] = True
    ad = _dir(tmp_path / "a", events=ev, records=recs)
    assert ad.phase_counts() == {"phase": "profiling", "kind": "profiling", "completed": 67300, "cancelled": 1204,
                                 "errors": 0}
    assert ad.phase_counts("warmup")["cancelled"] == 0
    no_line = _dir(tmp_path / "b", events=kf.AIPERF_EVENTS[:-1], records=recs)
    assert no_line.phase_counts() is None and any(r.cancelled for r in no_line.records())


def test_concurrency_and_aiperf_throughput_from_the_summary(tmp_path):
    ad = _dir(tmp_path)
    assert ad.concurrency() == (8, "profile_export_aiperf.json input_config.phases[profiling].concurrency")
    assert ad.total_tok_s() == 812.5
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
    from hostview.legacy.kit_run import _rh_aiperf_log

    t = kf.W0 + 1.5
    late, errs, ev, last, n = _rh_aiperf_log(
        [(t, "WARNING", "Event loop for records_manager is taking too long to run. Overhead: 1,250.75ms")], t - 1, t + 1)
    assert late == {int(t): 1250.75} and n == 1 and last == t and not errs
    assert ev[(int(t), "aiperf: event loop late records_manager")]["severity"] == 2


def _health(run, point, tmp_path) -> tuple[dict, str]:
    from hostview.legacy.kit_run import import_kit_run

    tmp_path.mkdir(parents=True)
    out = str(tmp_path / "kit.pftrace")
    notes = import_kit_run(str(run), point, out)
    tracks = {k.split(" / ")[-1] for k in trace_canon.digest(out) if "router / client health" in k}
    return tracks, next(n for n in notes if n.startswith("router / client health"))


def test_client_health_writes_no_zeros_for_what_it_could_not_parse(kit_run, tmp_path):
    pytest.importorskip("perfetto", reason="the perfetto package (v59.1) is not importable")
    run, point = kit_run
    tracks, note = _health(run, point, tmp_path / "a")
    assert {"aiperf event loop late ms (max)", "aiperf log errors/s", "client send delay ms (max)",
            "client request errors/s", "responses 5xx/s"} <= tracks
    pt = run / "points" / point
    for p in (pt / "aiperf.log", pt / "logs" / "aiperf.log"):
        p.write_text("not an AIPerf line\n")
    recs = [json.loads(x) for x in (pt / "profile_export.jsonl").read_text().splitlines()[:-1]]
    for r in recs:
        r["metadata"].pop("credit_issued_ns")
    (pt / "profile_export.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (run / "router" / "router.log").write_text("")
    tracks, note = _health(run, point, tmp_path / "b")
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

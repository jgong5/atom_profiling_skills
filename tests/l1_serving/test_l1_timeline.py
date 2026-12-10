import copy
import gzip
import importlib.util
import json
import sys
from pathlib import Path

import pytest

import atomprof
import l1_timeline
from atomprof import atom_root

OBS = atom_root() / ".github" / "scripts" / "atomesh" / "observability"
T0 = 1_788_854_400  # Unix seconds, as in ATOM's report-data.example.json
STEP, N = 5, 12
NS0 = T0 * 10**9 + 123_456_789
INST = {"standalone": "10.0.0.1:8000", "prefill": "10.0.0.1:8010", "decode": "10.0.0.2:8020"}


def export_report():
    spec = importlib.util.spec_from_file_location("export_report", OBS / "export_report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_report(deployment, means, spikes=None):
    """ATOM's panel set for `deployment` with flat series; p90 is 1.2x mean.

    `spikes` maps a panel id to {step index: p90 factor}.
    """
    er = export_report()
    panels = er.panels_for(deployment)
    for p in panels:
        v = means.get(p["id"], 1.0)
        spike = (spikes or {}).get(p["id"], {})
        p["series"] = {"mean": [[T0 + i * STEP, v] for i in range(N)],
                       "p90": [[T0 + i * STEP, v * 1.2 * spike.get(i, 1)] for i in range(N)]}
        p["instances"] = ({} if p["role"] == "overall"
                          else {INST[p["role"]]: {"series": copy.deepcopy(p["series"])}})
    report = {"meta": {"start": T0, "end": T0 + STEP * (N - 1), "step": STEP, "window": 60},
              "panels": panels}
    er.validate_data(report)
    return report


AGG = {"api_ttft": 100.0, "standalone_queue_time": 20.0, "standalone_request_gpu_forward": 60.0,
       "decode_itl": 10.0, "standalone_gpu_forward": 8.0, "decode_batch_size": 16.0}
PD = {"mesh_ttft": 300.0, "prefill_ttft": 250.0, "prefill_queue_time": 30.0,
      "prefill_request_gpu_forward": 100.0, "pd_kv_transfer": 40.0, "decode_ttft": 70.0,
      "decode_itl": 10.0, "decode_gpu_forward": 4.0, "decode_batch_size": 32.0}


def record(i, start_ns, phase="profiling"):
    return {"metadata": {"benchmark_phase": phase, "request_start_ns": start_ns,
                         "request_end_ns": start_ns + 2 * 10**9, "x_request_id": f"r{i}",
                         "root_correlation_id": f"s{i % 2}", "turn_index": 0, "session_num": i},
            "metrics": {"time_to_first_token": {"value": 100.0, "unit": "ms"},
                        "full_decode_duration": {"value": 1900.0, "unit": "ms"},
                        "input_sequence_length": {"value": 1000, "unit": "tokens"},
                        "output_sequence_length": {"value": 200, "unit": "tokens"}}}


RECORDS = [record(-1, NS0 - 10**10, phase="warmup")] + [
    record(i, NS0 + i * 10**9) for i in range(4)]


def test_timeline_on_epoch_microseconds_with_counter_tracks():
    trace = l1_timeline.build_timeline(RECORDS, make_report("standalone", AGG))
    events = trace["traceEvents"]
    ts = [e["ts"] for e in events if "ts" in e]
    assert ts and all(1e15 <= t <= 1e17 for t in ts)
    requests = sorted(e["ts"] for e in events if e.get("cat") == "request")
    assert requests == [pytest.approx((NS0 + i * 10**9) / 1000, abs=1) for i in range(4)]
    counters = [e for e in events if e["ph"] == "C"]
    itl = [e for e in counters if e["name"] == "decode_itl [all] (ms)"]
    assert [e["ts"] for e in itl] == [(T0 + i * STEP) * 1e6 for i in range(N)]
    assert itl[0]["args"] == {"mean": 10.0, "p90": 12.0}
    assert any(e["name"] == f"decode_itl [{INST['standalone']}] (ms)" for e in counters)


def test_counter_tracks_of_atom_example_skip_nulls():
    report = json.loads((OBS / "report-data.example.json").read_text())
    events = [e for e in l1_timeline.counter_events(report) if e["ph"] == "C"]
    assert [e["ts"] for e in events] == [1788854400e6, 1788854405e6, 1788854410e6]
    assert "p99" in events[1]["args"] and "p99" not in events[2]["args"]


def test_aggregated_split_and_verdict():
    e2e, verdict = l1_timeline.breakdown(make_report("standalone", AGG))
    assert e2e["ttft_split_ms"] == {"routing": None, "prefill_queue": 20.0,
                                    "prefill_forward": 60.0, "kv_transfer_wait": None,
                                    "first_decode": None}
    assert verdict == {"verdict": "inside", "itl_forward_share": pytest.approx(0.8),
                       "ttft_forward_share": pytest.approx(0.6),
                       "ttft_queue_share": pytest.approx(0.2)}
    assert e2e["itl_vs_batch"] == [{"batch_size": 16, "steps": N, "itl_mean_ms": 10.0,
                                    "itl_p90_ms": 12.0}]
    rows = {(r["role"], r["instance"]): r["means_ms"] for r in e2e["per_instance"]}
    assert rows[("standalone", INST["standalone"])]["standalone_gpu_forward"] == 8.0


def test_pd_split_and_verdict():
    e2e, verdict = l1_timeline.breakdown(make_report("pd", PD))
    assert e2e["ttft_ms"] == 300.0
    assert e2e["ttft_split_ms"] == {"routing": -20.0, "prefill_queue": 30.0,
                                    "prefill_forward": 100.0, "kv_transfer_wait": 40.0,
                                    "first_decode": 30.0}
    chunked, _ = l1_timeline.breakdown(make_report("pd", PD), chunked=True)
    assert chunked["ttft_split_ms"]["routing"] == 230.0
    assert verdict["verdict"] == "outside"
    assert verdict["itl_forward_share"] == pytest.approx(0.4)
    assert verdict["ttft_forward_share"] == pytest.approx(1 / 3)
    assert verdict["ttft_queue_share"] == pytest.approx(0.1)
    handoff = l1_timeline.l2_handoff(make_report("pd", PD))
    assert (handoff["role"], handoff["instance"], handoff["baseline_forward_ms"]) == (
        "decode", INST["decode"], 4.0)
    assert handoff["step_regime"]["decode_batch_size"] == 32.0


def test_anomaly_windows_merge_adjacent_steps():
    report = make_report("standalone", AGG, spikes={"decode_itl": {5: 3, 6: 3, 9: 3}})
    windows = [w for w in l1_timeline.anomalies(report) if w["series"] == "decode_itl.p90"]
    assert [(w["start_us"], w["end_us"]) for w in windows] == [
        ((T0 + 4 * STEP) * 1e6, (T0 + 6 * STEP) * 1e6),
        ((T0 + 8 * STEP) * 1e6, (T0 + 9 * STEP) * 1e6)]
    assert {(w["role"], w["instance"]) for w in windows} == {("standalone", INST["standalone"])}
    assert windows[0]["regime"]["decode_batch_size"] == 16.0
    assert l1_timeline.anomalies(make_report("standalone", AGG)) == []


def test_cli_output_passes_the_l1_checker(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    import accept

    run = tmp_path / "run"
    (run / "inputs").mkdir(parents=True)
    aiperf, rd = run / "inputs" / "profile_export.jsonl", run / "inputs" / "report-data.json"
    aiperf.write_text("".join(json.dumps(r) + "\n" for r in RECORDS))
    rd.write_text(json.dumps(make_report("standalone", AGG, {"api_ttft": {3: 4}})))
    assert l1_timeline.main(["--aiperf", str(aiperf), "--report", str(rd),
                             "--out", str(run / "artifacts"), "--anomalies"]) == 0
    out = json.loads((run / "artifacts" / "l1_breakdown.json").read_text())
    assert out["e2e"]["throughput"]["requests"] == 4
    assert out["e2e"]["throughput"]["output_tok_per_s"] == pytest.approx(800 / 5)
    assert [w["series"] for w in out["anomalies"]] == ["api_ttft.p90"]
    with gzip.open(run / out["timeline"], "rt") as f:
        assert json.load(f)["traceEvents"]
    block = {"layer": "l1", "inputs": ["inputs/profile_export.jsonl", "inputs/report-data.json"],
             "clock_offsets": [{"host": "node-39", "offset_us": 0.0, "uncertainty_us": 0.0,
                                "method": "local"}], "intrusions": [], **out}
    (run / "findings.md").write_text(f"# L1\n\n```json\n{json.dumps(block)}\n```\n")
    assert accept.check("l1", run) == []


def test_means_and_handoff_skip_points_before_the_phase(tmp_path):
    report = make_report("standalone", AGG)
    report["meta"]["window"] = 2 * STEP
    for p in report["panels"]:  # warmup and ramp: the first four points read 3x
        for series in [p["series"]] + [b["series"] for b in p["instances"].values()]:
            for pt in series["mean"][:4]:
                pt[1] *= 3
    records = [record(-1, T0 * 10**9, phase="warmup")] + [
        record(i, (T0 + 10 + 10 * i) * 10**9) for i in range(5)]
    aiperf, rd = tmp_path / "profile_export.jsonl", tmp_path / "report-data.json"
    aiperf.write_text("".join(json.dumps(r) + "\n" for r in records))
    rd.write_text(json.dumps(report))
    l1_timeline.main(["--aiperf", str(aiperf), "--report", str(rd), "--out", str(tmp_path / "a")])
    out = json.loads((tmp_path / "a" / "l1_breakdown.json").read_text())
    assert out["e2e"]["means_window_s"] == [T0 + 20, T0 + 52]
    assert out["e2e"]["ttft_ms"] == 100.0
    assert out["e2e"]["ttft_split_ms"]["prefill_forward"] == 60.0
    assert out["forward_verdict"]["ttft_forward_share"] == pytest.approx(0.6)
    assert out["l2_handoff"]["baseline_forward_ms"] == 8.0
    assert out["l2_handoff"]["step_regime"]["decode_batch_size"] == 16.0


SKEW_NS = 5 * 10**9


def skewed_inputs(tmp_path, aiperf_skew_ns=0, report_skew_ns=0):
    """The fixture records and PD report as hosts skewed by these offsets would write them."""
    records = copy.deepcopy(RECORDS)
    for r in records:
        r["metadata"]["request_start_ns"] += aiperf_skew_ns
        r["metadata"]["request_end_ns"] += aiperf_skew_ns
    report = make_report("pd", PD)
    for p in report["panels"]:
        for series in [p["series"]] + [b["series"] for b in p["instances"].values()]:
            for pts in series.values():
                for pt in pts:
                    pt[0] += report_skew_ns / 1e9
    aiperf, rd = tmp_path / "profile_export.jsonl", tmp_path / "report-data.json"
    aiperf.write_text("".join(json.dumps(r) + "\n" for r in records))
    rd.write_text(json.dumps(report))
    return ["--aiperf", str(aiperf), "--report", str(rd), "--out", str(tmp_path / "a")]


def timeline_events(tmp_path):
    with gzip.open(tmp_path / "a" / "l1_timeline.json.gz", "rt") as f:
        return json.load(f)["traceEvents"]


def test_skew_of_the_aiperf_host_is_removed_from_every_span(tmp_path, fake_ssh):
    fake_ssh(SKEW_NS)
    row = atomprof.clock_offset("decode-node")
    offset, tol = row["offset_us"], row["uncertainty_us"] + 1
    argv = skewed_inputs(tmp_path, aiperf_skew_ns=SKEW_NS)
    assert l1_timeline.main(argv + ["--aiperf-offset-us", str(offset)]) == 0
    truth = l1_timeline.build_timeline(copy.deepcopy(RECORDS), make_report("pd", PD))["traceEvents"]
    spans = [e for e in timeline_events(tmp_path) if e.get("ph") == "X"]
    true_spans = [e for e in truth if e.get("ph") == "X"]
    assert len(spans) == len(true_spans) > len(RECORDS)
    for got, want in zip(spans, true_spans):
        assert (got["name"], got["ts"]) == (want["name"], pytest.approx(want["ts"], abs=tol))


def test_skew_of_the_report_host_is_removed_from_every_point(tmp_path, fake_ssh):
    fake_ssh(SKEW_NS)
    row = atomprof.clock_offset("prefill-node")
    offset, tol = row["offset_us"], row["uncertainty_us"] + 1
    argv = skewed_inputs(tmp_path, report_skew_ns=SKEW_NS)
    assert l1_timeline.main(argv + ["--report-offset-us", str(offset)]) == 0
    true_points = [e for e in l1_timeline.counter_events(make_report("pd", PD)) if e["ph"] == "C"]
    counters = [e for e in timeline_events(tmp_path) if e.get("ph") == "C"]
    assert len(counters) == len(true_points) > 0
    for got, want in zip(counters, true_points):
        assert (got["name"], got["ts"]) == (want["name"], pytest.approx(want["ts"], abs=tol))


DECODE_LOG = """[atom 20:07:01] [CONSUMER] req 53 has waited 30s for its producer ranks: 1 of 2
[atom 20:08:06] [CONSUMER] req 55 failed; its pages stay held 60s before the failure is reported
[atom 20:08:06] [CONSUMER] req 55 failed; its pages stay held 60s before the failure is reported
[atom 20:08:06] [CONSUMER] req 54 failed; its pages stay held 60s before the failure is reported
[atom 20:09:06] [CONSUMER] Producer reported transfer failure for req 55
[atom 20:09:09] [CONSUMER] Producer reported transfer failure for req 57
"""
# A second server logs 55 too: one request, counted once over every log.
DECODE_LOG2 = "[atom 20:08:07] [CONSUMER] Producer reported transfer failure for req 55\n"
AIPERF_LOG = """2026-12-02 20:05:08.700 - PhaseRunner - NOTICE - Phase warmup complete | completed=8, cancelled=2, errors=0 | elapsed=9.00s
2026-12-02 20:08:08.752 - PhaseRunner - WARNING - Phase profiling timed out, cancelling all credits. Stats: sent=1,300, completed=66, cancelled=0, in_flight=1,234
2026-12-02 20:08:08.754 - PhaseRunner - NOTICE - Phase profiling complete | completed=66, cancelled=1,234, errors=0 | sessions: completed=66, cancelled=1,234 | elapsed=180.00s
"""


def failure_run(tmp_path, deployment, logs):
    """main on PD or aggregated inputs with one empty reply per phase; the run dir and e2e."""
    records = copy.deepcopy(RECORDS)
    empty = {"type": "InvalidInferenceResultError", "message": "no content"}
    records[0]["error"] = records[1]["error"] = empty
    run = tmp_path / "run"
    (run / "inputs").mkdir(parents=True)
    aiperf, rd = run / "inputs" / "profile_export.jsonl", run / "inputs" / "report-data.json"
    aiperf.write_text("".join(json.dumps(r) + "\n" for r in records))
    rd.write_text(json.dumps(make_report(deployment, PD if deployment == "pd" else AGG)))
    argv = ["--aiperf", str(aiperf), "--report", str(rd), "--out", str(run / "artifacts"),
            "--anomalies"]
    for flag, name, text in logs:
        (run / "inputs" / name).write_text(text)
        argv += [flag, str(run / "inputs" / name)]
    assert l1_timeline.main(argv) == 0
    return run, json.loads((run / "artifacts" / "l1_breakdown.json").read_text())


def test_failures_count_distinct_kv_ids_per_log_and_the_phase_cancellations(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    import accept

    run, out = failure_run(tmp_path, "pd", [("--decode-log", "decode.log", DECODE_LOG),
                                            ("--decode-log", "decode2.log", DECODE_LOG2),
                                            ("--aiperf-log", "aiperf.log", AIPERF_LOG)])
    assert out["e2e"]["failures"] == {"kv_transfer": 3, "cancelled": 1234, "empty_replies": 1}
    block = {"layer": "l1", "inputs": ["inputs/profile_export.jsonl"], "clock_offsets": [
        {"host": "node-39", "offset_us": 0.0, "uncertainty_us": 0.0, "method": "local"}],
        "intrusions": [], **out}
    (run / "findings.md").write_text(f"# L1\n\n```json\n{json.dumps(block)}\n```\n")
    assert accept.check("l1", run) == []


def test_failures_are_null_without_their_log_and_kv_null_when_aggregated(tmp_path):
    _, out = failure_run(tmp_path / "pd", "pd", [])
    assert out["e2e"]["failures"] == {"kv_transfer": None, "cancelled": None, "empty_replies": 1}
    _, out = failure_run(tmp_path / "agg", "standalone", [("--decode-log", "d.log", DECODE_LOG)])
    assert out["e2e"]["failures"]["kv_transfer"] is None


def test_an_aiperf_log_without_the_phase_complete_line_fails(tmp_path):
    with pytest.raises(ValueError, match="no `Phase profiling complete` line"):
        failure_run(tmp_path, "pd", [("--aiperf-log", "aiperf.log", AIPERF_LOG.splitlines()[0])])


def test_the_aiperf_0_12_phase_wording_counts_too(tmp_path):
    log = AIPERF_LOG.replace("Phase warmup complete", "Phase warmup (warmup) complete").replace(
        "Phase profiling complete", "Phase profiling (profiling) complete")
    _, out = failure_run(tmp_path, "pd", [("--aiperf-log", "aiperf.log", log)])
    assert out["e2e"]["failures"]["cancelled"] == 1234


def test_failures_count_the_producer_s_lines_and_only_those_in_the_window():
    prefill = [(5.0, "[PRODUCER] transfer FAILED for req p1 (transfer_id=1); notifying consumer"),
               (6.0, "KV receive failed for request p2; aborting it"),
               (6.5, "KV receive failed for request p9, which is not waiting for it; nothing to abort"),
               (7.0, "[PRODUCER] block transfer failed for req p3"),
               (8.0, "[PRODUCER] transfer failed for req d1 (transfer_id=2); not sending write-done"),
               (None, "[PRODUCER] transfer failed for req p4 (transfer_id=3)"),
               (30.0, "[PRODUCER] transfer failed for req p5 (transfer_id=4)")]
    decode = [(9.0, "[CONSUMER] req d1 failed; its pages stay held 60s"), (1.0, "[CONSUMER] req d0 failed; held")]
    got = l1_timeline.failures([], True, [prefill, decode], window=(2.0, 20.0))
    assert got["kv_transfer"] == 3  # p1, p2, d1: d1 on both sides once; sub-request lines and p4, p5, d0 outside
    assert l1_timeline.failures([], True, [prefill, decode])["kv_transfer"] == 6  # no window: every request line

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""runsrc.SkillRun and pointsum on the synthetic skill run (host_fixture): no trace written."""

import json

import pytest

import host_fixture as sf

S = sf.S


@pytest.fixture
def skill_run(tmp_path, monkeypatch):
    monkeypatch.delenv("ATOM_SYSPROF_OVERLAY", raising=False)
    return sf.build(tmp_path / "runs")


def _src(run):
    from hostview.runsrc import SkillRun

    return SkillRun(run)


def test_open_run_picks_the_source(skill_run, kit_run, tmp_path):
    from hostview.runsrc import KitRun, RunSource, SkillRun, open_run

    assert isinstance(open_run(skill_run), SkillRun) and isinstance(open_run(kit_run[0]), KitRun)
    with pytest.raises(ValueError, match="neither run.json"):
        open_run(tmp_path)
    want = {k for k in vars(RunSource) if not k.startswith("_")} - {"root"}
    assert want <= {k for k in dir(SkillRun) if callable(getattr(SkillRun, k))}
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "run.json").write_text('{"schema": "other/1"}')
    with pytest.raises(ValueError, match="not atom.sysprof.run/1"):
        SkillRun(bad)


def test_nodes_servers_and_aliases(skill_run):
    src = _src(skill_run)
    nodes = src.nodes()
    assert [(n.idx, n.name, n.host, n.tag) for n in nodes] == [
        (0, "P", sf.HOST_A, "P-a"), (1, "D0", sf.HOST_A, "D0-a"), (2, "D1", sf.HOST_B, "D1-b")]
    assert nodes[1].pci_gpus() == {g for g, _ in sf.GPUS_D0} and nodes[0].pci_gpus() == set()
    assert src.server("prefill")["name"] == "prefill" and src.server("decode1")["node"] == "D1"
    assert src.server("router")["kind"] == "router" and src.server("standalone0") is None
    assert [src.server_of(n) for n in nodes] == ["prefill", "decode0", "decode1"]
    assert src.launch("decode0")["source"] == "launch/decode0.json" and src.launch("nothing") is None
    assert {k: (t.node, t.kind, t.role) for k, t in src.targets().items()} == {
        "prefill": (0, "atom", "prefill"), "decode0": (1, "atom", "decode"), "decode1": (2, "atom", "decode"),
        "router": (0, "router", "router")}
    assert src.scrape()[0].name == "scrape.jsonl.gz" and src.load_host() == src.scrape_host() == sf.HOST_A
    assert [(n.name, d.name) for n, d in src.collector_dirs()] == [("P", "P"), ("D0", "D0"), ("D1", "D1")]


def test_clock_offsets_and_window(skill_run):
    src = _src(skill_run)
    assert src.clock_offsets() == pytest.approx({sf.HOST_A: sf.OFF_A, sf.HOST_B: sf.OFF_B_MEAN})
    assert src.clock_table()[sf.HOST_B]["drift_us"] == pytest.approx(2000.0)
    pj = src.point(sf.POINT)
    assert pj["window_ns"] == [round((sf.W0 + 0.2 + sf.OFF_A) * S), round((sf.W1 + 0.4 + sf.OFF_A) * S)]
    assert src.window(sf.POINT) == pytest.approx((sf.W0 + 0.2, sf.W1 + 0.4), abs=1e-6)


def test_point_summary_fields(skill_run):
    from hostview import pointsum

    src = _src(skill_run)
    d = pointsum.summarize(src, sf.POINT)
    assert (d["conc"], d["completed"], d["errors"], d["cancelled"]) == (8, 28, 2, 2)
    assert d["cancelled_source"] == "AIPerf log phase-complete line"
    ok = [r for r in sf.records()[sf.N_WARM:] if not r.get("error")]
    a = min(r["metadata"]["request_start_ns"] for r in ok)
    b = max(r["metadata"]["request_end_ns"] for r in ok)
    tok = sum(r["metrics"]["input_sequence_length"]["value"] + r["metrics"]["output_sequence_length"]["value"]
              for r in ok)
    assert d["tok_s"] == pytest.approx(tok / ((b - a) / S), abs=1e-3)
    assert d["tok_s_source"] == "interactivity.agentic_throughput (InferenceX method)"
    assert (d["aiperf_total_tok_s"], d["gpus"], d["topo"]) == (640.5, 6, "1p2d")
    assert d["tok_s_gpu"] == pytest.approx(d["tok_s"] / 6, abs=1e-3)
    ttft = sorted(r["metrics"]["time_to_first_token"]["value"] / 1000 for r in ok)  # errors excluded
    assert d["ttft_p50_s"] == pytest.approx(pointsum.percentile_linear(ttft, 50), abs=1e-4)
    assert d["ttft_p90_s"] == pytest.approx(ttft[24] + 0.3 * (ttft[25] - ttft[24]), abs=1e-4)  # rank 27 x 0.9
    itl = sorted(r["metrics"]["inter_token_latency"]["value"] for r in ok)
    assert d["tpot_p90_ms"] == pytest.approx(pointsum.percentile_linear(itl, 90), abs=1e-3)
    assert d["req_s"] == pytest.approx(28 / ((b - a) / S), abs=1e-4)
    assert d["phase_source"] == "server_metrics_export.json phase_time_ranges"


def test_events_in_the_window_on_the_log_clock(skill_run):
    from hostview import pointsum

    d = pointsum.summarize(_src(skill_run), sf.POINT)
    assert d["events"] == {"kv_receive_failed": 1, "producer_transfer_failed": 1, "consumer_failed": 1,
                           "producer_reported_failure": 1, "store_taint": 0, "traceback": 0}
    assert d["events_outside_window"] == 5  # FAILED in the warm-up, three tracebacks, the taint line after the window
    assert d["transfer_sub_failures"] == {"block": 1, "slot": 0, "staged_index": 0, "labelled": 1, "chunked": 0,
                                          "receive_not_waiting": 1}
    assert d["events_status"] == "not measured: no log for decode0 (stdout is a pipe)"


def test_without_logs_events_are_not_measured(skill_run):
    from hostview import pointsum

    for name in ("prefill", "decode1"):
        (skill_run / "points" / sf.POINT / "logs" / f"{name}.log").unlink()
    d = pointsum.summarize(_src(skill_run), sf.POINT)
    assert d["events"] is None and d["events_outside_window"] is None
    assert d["events_status"] == ("not measured: no log for prefill (not readable); not measured: no log for decode0 "
                                  "(stdout is a pipe); not measured: no log for decode1 (not readable)")


def test_without_interactivity_the_aiperf_throughput_stands(tmp_path):
    from hostview import pointsum

    run = sf.build(tmp_path / "runs", interactivity=False)
    d = pointsum.summarize(_src(run), sf.POINT)
    assert d["tok_s"] is None and d["tpot_p90_ms"] is None and d["tok_s_gpu"] is None
    assert d["tok_s_source"] == ("not measured: interactivity.py not found in /opt/atom (non-checkout install); "
                                 "AIPerf total_token_throughput shown instead")
    assert d["aiperf_total_tok_s"] == 640.5 and d["ttft_p50_s"] is not None  # TTFT: the same rule, by the skill


def test_pointsum_writes_the_record_and_the_source_reads_it(skill_run, capsys):
    from hostview import pointsum

    assert pointsum.main([str(skill_run), "--point", sf.POINT, "--write"]) == 0
    assert "events_status: not measured: no log for decode0" in capsys.readouterr().out
    p = skill_run / "points" / sf.POINT / "sysprof-point.json"
    d = json.loads(p.read_text())
    assert d["schema"] == "atom.sysprof.point/1" and d["status"] == "ok"
    args = _src(skill_run).point_args(sf.POINT)
    assert args["events_kv_receive_failed"] == 1 and args["transfer_sub_failures"] == 3
    assert args["window_ns"] == "-".join(map(str, d["window_ns"])) and "tok_s_source" in args
    assert "p90_tpot_ms" not in args and args["source"] == "sysprof-point.json"


def test_log_clock_zone_offset_and_local_midnight(skill_run):
    from hostview.runsrc import LOG_ATOM

    src = _src(skill_run)
    log = src.log("prefill", sf.POINT)
    assert (log.gmtoff, log.offset, log.fmt) == (sf.GMT, pytest.approx(sf.OFF_A), LOG_ATOM)
    assert log.zone == "UTC+8 h (TZ=Etc/GMT-8)"
    with log.path.open() as f:
        got = [t for t, _ in log.stamped(f, "[OFFLOAD-LOOKUP-STATS]")]
    want = [int(sf.W0 - 60 + 60 * k + sf.OFF_A) - sf.OFF_A for k in range(5)]  # whole-second stamps
    assert got == pytest.approx(want, abs=1e-6)  # 23:58 -> 00:02 local: the day steps
    d1 = src.log("decode1", sf.POINT)
    with d1.path.open() as f:
        t = next(t for t, line in d1.stamped(f, "[CONSUMER] req"))
    assert t == pytest.approx(int(sf.W0 + 90 + sf.OFF_B_MEAN) - sf.OFF_B_MEAN, abs=1e-6)
    assert src.log("decode0", sf.POINT) is None and src.log_reason("decode0", sf.POINT) == "stdout is a pipe"


def test_atom_log_more_is_not_parsed(skill_run):
    from hostview.runsrc import LOG_MORE, log_format

    p = skill_run / "points" / sf.POINT / "logs" / "prefill.log"
    p.write_text("[atom INFO] 2026-01-05 23:58:31.1 - MainProcess:1 - /x.py:1 - f\nScheduled prefill batch: x\n")
    assert log_format(p) == LOG_MORE and log_format(p.with_name("decode1.log")) != LOG_MORE
    assert log_format(p.with_name("decode1.log"), {"ATOM_LOG_MORE": "1"}) == LOG_MORE
    src = _src(skill_run)
    log = src.log("prefill", sf.POINT)
    assert log.fmt == LOG_MORE and list(log.stamped(p.open(), "Scheduled")) == []
    assert src.coverage(sf.POINT)["log prefill"] == "not measured: no log for prefill (ATOM_LOG_MORE format)"


def test_coverage_names_every_absent_input(skill_run):
    src = _src(skill_run)
    cov = src.coverage(sf.POINT)
    assert cov["records"] == "present" and cov["interactivity"] == "present"
    assert cov["log prefill"] == cov["log router"] == cov["log decode1"] == "present"
    assert cov["log decode0"] == "not measured: no log for decode0 (stdout is a pipe)"
    assert cov["hook prefill"] == cov["hook decode0"] == "present"
    assert cov["hook decode1"] == "not measured: decode1 not launched with the sysprof hook env"
    (skill_run / "sysprof" / "D0" / "procs.jsonl").write_text("")  # hooked, but its collector saw no drain file
    assert _src(skill_run).coverage(sf.POINT)["hook decode0"] == (
        "not measured: decode0 launched with the sysprof hook env, but no process of node D0 opened a drain file (no "
        "catalog target ran: a server Python below 3.12, or a build the catalog does not match)")
    assert cov["stacks D1"] == "not measured: no stack samples (austin not configured)"
    assert cov[f"node telemetry {sf.HOST_A}"] == "present"
    assert cov[f"node telemetry {sf.HOST_B}"] == f"not recorded: no node sampler on {sf.HOST_B}"
    (skill_run / "telemetry" / "scrape.jsonl.gz").unlink()
    cov = _src(skill_run).coverage("C9")
    assert cov["records"] == "not measured: no AIPerf records for point C9"
    assert cov["scrape decode1"] == "not measured: no /metrics scrape of decode1 (scraper not run)"


def test_coverage_instants_carry_family_scope_and_key():
    from hostview import coverage as cov

    got = cov.instants({"node telemetry host-a": "present", "gc-pause decode0": "not measured: needs x (y); z",
                        "store lookups prefill": "not applicable: no Store in the deployment", "records": "present"})
    assert [(a["family"], a["scope"], a["key"], a["measured"]) for a in got] == [
        ("gc-pause", "decode0", "M-PR", False), ("node telemetry", "host-a", "", True), ("records", "", "", True),
        ("store lookups", "prefill", "M-NA", False)]
    names = {"atom:gc_pause_seconds_sum", "atom:pp_stage_steps_total"}
    assert cov.engine_status("gc-pause", names, cov.CAUSE_SKILL) == "present"
    assert cov.engine_status("pp-stage", names, cov.CAUSE_SKILL) == (
        "not measured: needs atom:pp_stage_seconds_total (ROCm/ATOM#4369 (open)); "
        "this ATOM build does not export it")
    assert cov.device_timer_status("d", set(), True) == (
        "not measured: device timer off on d (set ATOM_ENABLE_METRICS_DEVICE_TIMER=1)")
    assert cov.device_timer_status("d", set(), False) == "present"


@pytest.mark.parametrize("argv,n", [
    (["-tp", "4", "-dp", "2"], 8), (["-tp", "4", "-dp", "2", "--enable-dp-attention"], 4),
    (["--tensor-parallel-size=2", "--pipeline_parallel_size", "4"], 8), ([], 1)])
def test_gpus_per_server_follow_the_argv_rule(argv, n):
    from hostview.pointsum import server_gpus

    assert server_gpus(argv) == n


def test_count_events_splits_request_level_sub_request_and_outside():
    from hostview.pointsum import count_events

    lines = [(None, "Traceback (most recent call last):\n"), (5.0, "[PRODUCER] slot transfer failed for req a\n"),
             (5.0, "[PRODUCER] staged index transfer failed for req a region 2\n"),
             (6.0, "Chunked KV transfer failed for t1\n"), (7.0, "[PRODUCER] transfer failed for req a\n"),
             (20.0, "[CONSUMER] req a failed; held\n"), (8.0, "nothing to see\n")]
    inside, outside, sub = count_events(lines, 0.0, 10.0)
    assert inside["producer_transfer_failed"] == 1 and sum(inside.values()) == 1 and outside == 2
    assert sub == {"block": 0, "slot": 1, "staged_index": 1, "labelled": 0, "chunked": 1, "receive_not_waiting": 0}


def test_the_point_record_side_imports_no_perfetto():
    import subprocess
    import sys
    from pathlib import Path

    src = str(Path(__file__).resolve().parents[2] / "skills" / "l1-serving")
    code = (f"import sys; sys.path[:0] = [{src!r}]; import hostview.pointsum, hostview.coverage; "
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('perfetto', 'google')))")
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def _rewrite_records(run, edit) -> None:
    p = run / "points" / sf.POINT / "aiperf" / "profile_export.jsonl"
    recs = [json.loads(x) for x in p.read_text().splitlines()]
    edit(recs)
    p.write_text("".join(json.dumps(r) + "\n" for r in recs))


def test_ttft_percentiles_leave_failed_requests_out(skill_run):
    from hostview import pointsum

    def failed_after_a_slow_first_token(recs):
        for r in recs:
            if r.get("error"):
                r["metrics"]["time_to_first_token"] = {"value": 90_000.0}

    _rewrite_records(skill_run, failed_after_a_slow_first_token)
    ok = [r for r in sf.records()[sf.N_WARM:] if not r.get("error")]
    ttft = [r["metrics"]["time_to_first_token"]["value"] / 1000 for r in ok]
    d = pointsum.summarize(_src(skill_run), sf.POINT)
    assert d["ttft_p90_s"] == pytest.approx(pointsum.percentile_linear(ttft, 90), abs=1e-4)
    assert abs(pointsum.percentile_linear(ttft + [90.0, 90.0], 90) - d["ttft_p90_s"]) > 0.01  # with the failures


def test_without_records_no_count_reads_as_zero(skill_run):
    from hostview import pointsum

    for name in ("profile_export.jsonl", "profile_export_aiperf.json"):
        (skill_run / "points" / sf.POINT / "aiperf" / name).unlink()
    src = _src(skill_run)
    d = pointsum.summarize(src, sf.POINT)
    assert (d["completed"], d["errors"], d["conc"], d["window_ns"]) == (None, None, None, None)
    assert d["tok_s_source"] == d["records_status"] == f"not measured: no AIPerf records for point {sf.POINT}"
    assert d["events"]["kv_receive_failed"] == 1 and d["events_outside_window"] == 5  # the profiling phase's range
    pointsum.write(src, sf.POINT)
    args = _src(skill_run).point_args(sf.POINT)
    assert not {"conc", "completed", "errors", "window_ns"} & args.keys()  # agentx falls back on in-flight, not C 0
    assert args["conc_source"].startswith("not measured") and args["records_status"].startswith("not measured")


def test_warm_up_records_alone_count_nothing(skill_run):
    from hostview import pointsum

    _rewrite_records(skill_run, lambda recs: recs.__delitem__(slice(sf.N_WARM, None)))
    d = pointsum.summarize(_src(skill_run), sf.POINT)
    assert (d["completed"], d["errors"], d["status"]) == (None, None, "no records")
    assert d["records_status"] == _src(skill_run).coverage(sf.POINT)["records"]
    assert d["records_status"] == f"not measured: no AIPerf records for point {sf.POINT}"


def test_a_whole_server_log_is_dated_from_the_run_start(skill_run):
    from hostview import pointsum

    rj = json.loads((skill_run / "run.json").read_text())
    rj["created_utc"] = "2026-01-05T10:00:00Z"  # a long run: the point comes hours after the servers started
    (skill_run / "run.json").write_text(json.dumps(rj))
    sliced = skill_run / "points" / sf.POINT / "logs" / "prefill.log"
    whole = skill_run / "logs" / "prefill.log"
    whole.parent.mkdir()
    first = f"[atom {sf._hms(sf.W0 - 5 * 3600 + sf.OFF_A + sf.GMT)}] API server started\n"
    whole.write_text(first + sliced.read_text())
    sliced.unlink()
    src = _src(skill_run)
    log = src.log("prefill", sf.POINT)
    assert log.path == whole
    with log.path.open() as f:
        got = [t for t, _ in log.stamped(f, "[OFFLOAD-LOOKUP-STATS]")]
    assert got == pytest.approx([int(sf.W0 - 60 + 60 * k + sf.OFF_A) - sf.OFF_A for k in range(5)], abs=1e-6)
    assert pointsum.summarize(src, sf.POINT)["events"]["kv_receive_failed"] == 1

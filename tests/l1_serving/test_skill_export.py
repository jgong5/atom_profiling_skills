# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""export-run on the synthetic skill run: the source is picked from run.json, and the trace carries the point's
args, the launches, the clocks, the coverage, the lookup stats, the per-node GPU split, the KFD tick rule and the
clock offsets."""

import pytest

import host_fixture as sf
import trace_canon

S = sf.S


def _ns(t: float) -> int:
    return round(t * S)


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    pytest.importorskip("perfetto", reason="the perfetto package (v59.1) is not importable")
    from hostview.export.run import export_run

    tmp = tmp_path_factory.mktemp("skill")
    run = sf.build(tmp / "runs")
    out = str(tmp / "run.pftrace")
    notes = export_run(str(run), out, point=sf.POINT, agg_jobs=1)
    return run, notes, trace_canon.decoded(out)


def _events(tracks: dict, suffix: str, kind: str | None = None) -> list:
    return [e for k, v in tracks.items() if k.endswith(suffix) for e in v if kind is None or e[0] == kind]


def _instants(tracks: dict, name: str) -> list[dict]:
    return [e[3] for v in tracks.values() for e in v if e[0] == "I" and e[2] == name]


def test_the_run_json_picks_the_skill_source(exported):
    _run, notes, tracks = exported
    (contract,) = _instants(tracks, "atom.contract")
    assert contract["run_schema"] == "skill" and contract["point"] == sf.POINT
    assert contract["source"] == "sysprof export-run" and contract["point_schema"] == "atom.sysprof.point/1"
    (win,) = [e for e in _events(tracks, "run phases", "S") if e[3] == "profiling window"]
    assert abs(win[1] - _ns(sf.W0 + 0.2)) < 1000 and abs(win[1] + win[2] - _ns(sf.W1 + 0.4)) < 1000
    a = win[4]
    assert (a["conc"], a["completed"], a["errors"], a["cancelled"], a["gpus"], a["topo"]) == (8, 28, 2, 2, 6, "1p2d")
    assert a["events_kv_transfer"] == 3 and a["events_traceback"] == 0
    assert (a["events_outside_window"], a["transfer_sub_failures"]) == (5, 3)
    assert a["events_status"] == "not measured: no log for decode0 (stdout is a pipe)"
    assert "p90_tpot_ms" not in a and a["tpot_p90_ms"] > 0
    assert any("clock warning: clock of host-b moved +2.0 ms" in n for n in notes)


def test_launch_and_clock_instants(exported):
    _run, _notes, tracks = exported
    launch = {a["name"]: a for a in _instants(tracks, "atom.launch")}
    assert sorted(launch) == ["decode0", "decode1", "prefill", "router"]
    assert "-pp 2" in launch["prefill"]["argv"] and launch["prefill"]["server_gpus"] == 2
    assert launch["prefill"]["log_gmtoff"] == sf.GMT and '"ATOM_KV_OFFLOAD"' in launch["prefill"]["env"]
    assert (launch["decode0"]["log"], launch["router"]["kind"]) == ("pipe", "router")
    clocks = {a["host"]: a for a in _instants(tracks, "atom.clock")}
    assert clocks["host-a"]["offset_ms"] == pytest.approx(-100.0) and "warning" not in clocks["host-a"]
    assert clocks["host-b"]["drift_ms"] == pytest.approx(2.0) and "moved +2.0 ms" in clocks["host-b"]["warning"]


def test_coverage_says_what_was_not_measured(exported):
    _run, _notes, tracks = exported
    cov = {(a["family"], a["scope"]): a for a in _instants(tracks, "atom.coverage")}
    pr = "(ROCm/ATOM#4369 (open)); this ATOM build does not export it"
    assert cov[("pp-stage", "prefill")]["status"] == (
        f"not measured: needs atom:pp_stage_seconds_total, atom:pp_stage_steps_total {pr}")
    assert cov[("gc-pause", "decode1")]["status"] == f"not measured: needs atom:gc_pause_seconds {pr}"
    for fam in ("pd-send-phase", "deferred-free", "prefill-admission", "gc-pause"):
        assert cov[(fam, "prefill")]["key"] == "M-PR" and not cov[(fam, "prefill")]["measured"]
    for d in ("decode0", "decode1"):  # no atom:forward_steps_total on main: the decode-batch stand-in, by name
        assert cov[("forward-steps", d)]["status"].startswith(
            'present (atom:decode_batch_size_count{dp_rank="0"} (stand-in for atom:forward_steps_total: decode batches')
        assert cov[("forward-steps", d)]["measured"]
    assert cov[("device timer", "decode1")]["status"] == (
        "not measured: device timer off on decode1 (set ATOM_ENABLE_METRICS_DEVICE_TIMER=1)")
    assert cov[("device timer", "decode0")]["status"] == cov[("device timer", "prefill")]["status"] == "present"
    assert cov[("scrape", "decode0")]["status"] == "present (target down 1 of 34 rounds)"
    assert cov[("scrape", "router")]["status"] == "present"
    assert cov[("node telemetry", "host-b")]["key"] == "M-NODE"
    assert cov[("gpus", "P")]["status"] == "present (kfd: 0000:05:00.0, 0000:15:00.0)"
    assert cov[("gpus", "D0")]["status"] == "present (kfd: 0000:85:00.0, 0000:95:00.0)"
    assert cov[("gpus", "D1")]["status"] == "present (every GPU of host host-b)"
    assert cov[("offload profile", "prefill")]["status"] == "not measured: OFFLOAD_PROFILE off on prefill"
    assert cov[("store lookups", "prefill")]["status"] == "present"
    assert cov[("hook", "decode1")]["key"] == "M-HOOK" and cov[("stacks", "P")]["key"] == "M-AUS"
    assert cov[("clock", "host-b")]["status"].startswith("present (clock of host-b moved")
    assert cov[("tracepoints", "")]["key"] == "M-PR" and cov[("tracepoints", "")]["status"].startswith(
        "not measured: needs atom.utils.tracepoints (ROCm/ATOM#4348 (open)); no tracepoint note in this trace")
    assert all(a["status"] and (a["measured"] or a["key"]) for a in cov.values())


def test_store_lookups_peak_minute(exported):
    _run, _notes, tracks = exported
    (a,) = _instants(tracks, "atom.store_lookups")
    assert (a["stranded_objects"], a["stranded_objects_window"], a["lookups"], a["uneven"]) == (70, 90, 300, 9)
    per_min = [e[2] for e in _events(tracks, "stranded objects/min (lookup stats)", "C")]
    assert per_min == [0.0, 15.0, 70.0, 5.0]


def test_gpus_split_per_node_and_nics_on_the_host(exported):
    _run, _notes, tracks = exported

    def counters(proc: str) -> set[str]:
        return {k.split(" / ", 1)[1] for k in tracks if k.startswith(proc + " / ")}

    p, d0 = counters("P-a · node (host-a)"), counters("D0-a · node (host-a)")
    assert {x for x in p if "busy" in x} == {"gpu0 busy % (0000:05:00.0)", "gpu1 busy % (0000:15:00.0)"}
    assert {x for x in d0 if "busy" in x} == {"gpu0 busy % (0000:85:00.0)", "gpu1 busy % (0000:95:00.0)"}
    assert not any("GB/s" in x for x in p | d0)
    host = counters("host-a · host (P-a,D0-a)")
    assert {"rdma0 tx GB/s", "rdma1 rx GB/s"} <= host and not any("busy" in x for x in host)
    busy = _events(tracks, "P-a · node (host-a) / gpu0 busy % (0000:05:00.0)", "C")
    assert abs(busy[0][1] - _ns(sf.TA)) < 1000  # host-a's stamps moved by its -0.1 s offset


def test_a_hosts_only_node_reads_its_spec_gpus_by_a_short_pci_id(tmp_path):
    # P alone on host-a with its GPU as 05:00.0: its GPU rows hold that GPU, not every GPU of the host
    import json

    run = sf.build(tmp_path / "runs")
    m = json.loads((run / "run.json").read_text())
    for n in m["nodes"]:
        if n["name"] == "D0":
            n["host"] = sf.HOST_B
        elif n["name"] == "P":
            n["gpus"], n["gpu_source"] = ["05:00.0"], "spec"
    (run / "run.json").write_text(json.dumps(m))
    _notes, tracks = _export(run, tmp_path)
    busy = {k.split(" / ", 1)[1] for k in tracks if k.startswith("P-a · node (host-a) / ") and "busy" in k}
    assert busy == {"gpu0 busy % (0000:05:00.0)"}
    assert _coverage(tracks)[("gpus", "P")]["status"] == "present (spec: 0000:05:00.0)"


def test_a_hosts_only_node_without_spec_gpus_reads_the_gpu_its_processes_hold(tmp_path):
    # P alone on host-a (D0 moved off, its KFD rows gone) holds VRAM on 05:00.0 only: not every GPU of the host
    import json

    run = sf.build(tmp_path / "runs")
    m = json.loads((run / "run.json").read_text())
    for n in m["nodes"]:
        if n["name"] == "D0":
            n["host"] = sf.HOST_B
        elif n["name"] == "P":
            n["gpus"], n["gpu_source"] = [], "host-all"
    (run / "run.json").write_text(json.dumps(m))
    kv = run / "telemetry" / f"kfdvram-{sf.HOST_A}.csv"
    kv.write_text("".join(x for x in kv.read_text().splitlines(keepends=True) if x.split(",")[1] in ("pid", "5020")))
    _notes, tracks = _export(run, tmp_path)
    busy = {k.split(" / ", 1)[1] for k in tracks if k.startswith("P-a · node (host-a) / ") and "busy" in k}
    assert busy == {"gpu0 busy % (0000:05:00.0)"}
    assert _coverage(tracks)[("gpus", "P")]["status"] == "present (kfd: 0000:05:00.0)"


@pytest.mark.parametrize("vram", ["other pids", "none"])
def test_a_hosts_only_node_with_kfd_vram_under_other_pids_reads_no_gpu(tmp_path, vram):
    # D0 alone on host-a with no spec gpus. KFD lists VRAM under pids that are not D0's (its collector saw a
    # container's pids, KFD the host's): no GPU is D0's, and its GPU-active row is not measured. No VRAM: every GPU.
    import json

    from hostview import analyze
    from test_parity import _need_tp

    _need_tp()
    run = sf.build(tmp_path / "runs")
    m = json.loads((run / "run.json").read_text())
    for n in m["nodes"]:
        if n["name"] == "P":
            n["host"] = sf.HOST_B
        elif n["name"] == "D0":
            n["gpus"], n["gpu_source"] = [], "host-all"
    (run / "run.json").write_text(json.dumps(m))
    kv = run / "telemetry" / f"kfdvram-{sf.HOST_A}.csv"
    head, *rows = kv.read_text().splitlines(keepends=True)
    kv.write_text(head + ("".join(x.replace(",", ",139", 1) for x in rows) if vram == "other pids" else ""))
    _notes, tracks = _export(run, tmp_path)
    busy = {k.split(" / ", 1)[1] for k in tracks if k.startswith("D0-a · node (host-a) / ") and "busy" in k}
    status = _coverage(tracks)[("gpus", "D0")]["status"]
    assert analyze.analyze(run)["status"] == "ok"
    vj = json.loads((run.parent / "artifacts" / "host" / "verdict.json").read_text())
    (active,) = [c for c in vj["criteria"] if c["id"] == "D1" and c["scope"] == "D0-a"]
    (clocks,) = [c for c in vj["criteria"] if c["id"] == "S8"]  # P's and D1's host-b runs no node sampler
    if vram == "none":
        assert len(busy) == len(sf.GPUS_P + sf.GPUS_D0) and status == "present (every GPU of host host-a)"
        assert active["value"] is not None and clocks["value"] == "1/3 with gpuclk" and "D0-a" not in clocks["note"]
        return
    assert busy == set() and status == (
        "not measured: GPUs of D0 not identified (KFD lists GPU memory only under pids that are not D0's: a pid "
        "namespace mismatch, as when recorded inside a container; give gpus in the spec)")
    assert active["value"] is None and status in active["note"]
    # no GPU of D0 to read clocks from: not judged with its gpus status, not a failed sampler
    assert clocks["status"] == "not judged" and f"D0-a: {status}" in clocks["note"] and "missing" not in clocks["note"]
    (src,) = _instants(tracks, "atom.sources")
    assert src["gpu clocks D0-a"] == "not recorded: this node's GPUs not identified"


@pytest.mark.parametrize(("on_b", "host", "spec"), [
    (("D1",), "host-b", False), (("P",), "host-b", False), (("D1",), "other-a", False), (("D0",), "host-b", True),
    (("D0", "D1"), "host-b", False), (("D0", "D1"), "host-b", True)],
    ids=["D1-alone", "P-alone", "D1-alone-other-a", "D0-spec-alone", "D0-D1", "D0-spec-D1"])
def test_a_nodes_gpu_busy_notes_name_its_own_status(tmp_path, on_b, host, spec):
    # ``on_b`` on ``host``, which runs no node sampler, the rest on host-a, which does but lists no KFD GPU memory.
    # Only D0 has spec gpus, and only when ``spec``. A node on ``host`` reads no GPU, whatever its GPUs' status: its
    # notes name the missing sampler. Two nodes on host-a without spec gpus are not identified: their notes name
    # their GPUs' status. A node alone on host-a reads every GPU of it. Each node's GPU-active, device-time, producer
    # side-work and GPU-clock notes name its own status, never another node's, also when ``host`` shares host-a's
    # suffix (other-a: every tag ends in -a).
    import json

    from hostview import analyze
    from test_parity import _need_tp

    _need_tp()
    run = sf.build(tmp_path / "runs", pr=True)  # pr: the stages' F is measured, so P6 reads their side work
    m = json.loads((run / "run.json").read_text())
    for n in m["nodes"]:
        n["host"] = sf.HOST_B if n["name"] in on_b else sf.HOST_A
        if n["name"] == "D0" and not spec:
            n["gpus"], n["gpu_source"] = [], "host-all"
    (run / "run.json").write_text(json.dumps(m))
    for f in (run / "run.json", run / "telemetry" / "targets.json"):  # host-b renamed to ``host``
        f.write_text(f.read_text().replace(f'"{sf.HOST_B}"', f'"{host}"'))
    kv = run / "telemetry" / f"kfdvram-{sf.HOST_A}.csv"
    kv.write_text(kv.read_text().splitlines(keepends=True)[0])
    _notes, tracks = _export(run, tmp_path)
    cov = _coverage(tracks)
    on_a = [n for n in ("P", "D0", "D1") if n not in on_b]
    own = {n: cov[("node telemetry", host) if n in on_b else ("gpus", n)]["status"] for n in ("P", "D0", "D1")}
    for n in on_b:
        assert own[n] == f"not recorded: no node sampler on {host}"
        gpus = cov[("gpus", n)]["status"]  # several nodes on ``host`` without spec gpus: both statuses are not present
        assert gpus.startswith(f"not measured: GPUs of {n} not identified (2 nodes" if len(on_b) > 1 and not (
            spec and n == "D0") else "present")
    for n in on_a:
        assert own[n].startswith(f"not measured: GPUs of {n} not identified (2 nodes" if len(on_a) > 1 else "present")
    assert analyze.analyze(run)["status"] == "ok"
    vj = json.loads((run.parent / "artifacts" / "host" / "verdict.json").read_text())
    crit = {(c["id"], c["scope"]): c["note"] for c in vj["criteria"]}
    tags = {n: f"{n}-{host[-1] if n in on_b else 'a'}" for n in own}
    absent = [n for n in own if not own[n].startswith("present")]
    for n in absent:
        if n == "P":
            assert crit[("P6", "all stages")] == own["P"]
        else:
            assert crit[("D1", tags[n])] == own[n]
            assert f"{tags[n]} GPU busy % not measured ({own[n]})" in crit[("V2", "device time")]
        assert f"{tags[n]}: {own[n]}" in crit[("S8", "nodes")]


def test_kfd_deltas_across_tick_covered_gaps(exported):
    _run, _notes, tracks = exported
    share = {k: [e for e in v if e[0] == "C"] for k, v in tracks.items() if k.endswith("kfd evicted share")
             or "kfd evicted share ·" in k}
    flat_then = [k for k, v in share.items() if any(abs(e[2] - 0.7) < 1e-9 for e in v)]
    assert len(flat_then) == 1 and flat_then[0].startswith("P-a ·")  # 0.7 s in 1 s after 160 s flat
    (ev,) = [e for e in share[flat_then[0]] if abs(e[2] - 0.7) < 1e-9]
    assert abs(ev[1] - _ns(sf.W0 + 69)) < 1000
    gap = [k for k, v in share.items() if any(abs(e[2] - round(0.6 / 190, 3)) < 1e-9 for e in v)]
    assert len(gap) == 1 and gap[0].startswith("P-a ·")  # no previous read: the ticks cover 190 s
    assert any(k.startswith("P-a · kfd /") and "5999" in k for k in share)  # a process no node named: the first node
    assert not any(k.startswith("P-a") and ("6020" in k or "6021" in k) for k in share)
    (tel,) = [e[3] for e in _events(tracks, "P-a · kfd / kfd telemetry", "I")]
    assert tel["window_sampled_s"] == pytest.approx(180.2, abs=0.01)


def test_node_dir_data_takes_its_host_offset(exported):
    _run, notes, tracks = exported
    (cpu,) = [v for k, v in tracks.items() if k.startswith("D1-b ·") and k.endswith("/ cpu cores")]
    assert abs(cpu[0][1] - _ns(sf.TA)) < 2000  # its CSV is on host-b's clock, 0.251 s ahead
    assert "D1-b: clock offset +251.000 ms applied" in notes


def test_run_lane_instants_stay_on_the_reference_clock(exported):
    # written between nodes: no node's clock offset on them (P is on host-a's, D1 on host-b's)
    _run, _notes, tracks = exported
    (win,) = [e for e in _events(tracks, "run phases", "S") if e[3] == "profiling window"]
    coll = [e for e in _events(tracks, "run / sysprof", "I") if e[2].startswith("sysprof.collector ")]
    assert len(coll) == 3 and {e[1] for e in coll} == {win[1]}


def test_a_target_down_in_every_round_is_not_scraped(tmp_path):
    run = sf.build(tmp_path / "runs", down={"decode1": set(range(34))})
    cov = {k: a["status"] for k, a in _coverage(_export(run, tmp_path)[1]).items()}
    assert cov[("scrape", "decode1")] == "not measured: no /metrics scrape of decode1 (target down 34 of 34 rounds)"
    assert ("gc-pause", "decode1") not in cov and ("device timer", "decode1") not in cov


def _export(run, tmp_path) -> tuple[list[str], dict]:
    pytest.importorskip("perfetto", reason="the perfetto package (v59.1) is not importable")
    from hostview.export.run import export_run

    out = str(tmp_path / "run.pftrace")
    notes = export_run(str(run), out, point=sf.POINT, agg_jobs=1)
    return notes, trace_canon.decoded(out)


def _coverage(tracks: dict) -> dict:
    return {(a["family"], a["scope"]): a for a in _instants(tracks, "atom.coverage")}


def test_client_send_delay_is_on_the_aiperf_clock(exported):
    _run, _notes, tracks = exported
    delay = [e[2] for e in _events(tracks, "client send delay ms (max)", "C")]
    assert delay and max(delay) == pytest.approx(2.0, abs=0.01)  # credits 2 ms before each start; host-a at -0.1 s


def test_no_scrape_and_no_producer_log_say_why(tmp_path):
    run = sf.build(tmp_path / "runs")
    for p in ("telemetry/scrape.jsonl.gz", "telemetry/targets.json", f"logs/prefill.log"):
        (run / p).unlink()
    _notes, tracks = _export(run, tmp_path)
    cov = _coverage(tracks)
    for fam in ("pp-stage", "gc-pause", "forward-steps"):  # the servers exist: not 'not applicable'
        assert cov[(fam, "")]["key"] == "M-SCR" and cov[(fam, "")]["status"].startswith("not measured: no /metrics")
    assert cov[("offload profile", "prefill")]["status"] == "not measured: no log for prefill (not readable)"
    assert cov[("store lookups", "prefill")]["status"] == "not measured: no log for prefill (not readable)"


def test_one_lookup_line_gives_no_number(tmp_path):
    run = sf.build(tmp_path / "runs")
    p = run / "logs" / "prefill.log"
    lines = p.read_text().splitlines(keepends=True)
    p.write_text("".join(x for x in lines if "[OFFLOAD-LOOKUP-STATS]" not in x or "lookups=300 " in x))  # W0 + 60
    _notes, tracks = _export(run, tmp_path)
    (a,) = _instants(tracks, "atom.store_lookups")
    assert not {"stranded_objects", "stranded_objects_window", "lookups"} & a.keys()
    assert a["status"].startswith("not measured")
    assert _coverage(tracks)[("store lookups", "prefill")]["status"] == a["status"]


@pytest.mark.parametrize("unknown", ["P", "D0"])
def test_gpus_no_node_identifies_go_to_the_host_once(tmp_path, unknown):
    import json

    run = sf.build(tmp_path / "runs")
    if unknown == "D0":
        rj = json.loads((run / "run.json").read_text())
        for n in rj["nodes"]:
            if n["name"] == "D0":
                n["gpus"], n["gpu_source"] = [], "unidentified"
        (run / "run.json").write_text(json.dumps(rj))
    pids = {"P": ("5020", "5021"), "D0": ("6020", "6021")}[unknown]
    kv = run / "telemetry" / f"kfdvram-{sf.HOST_A}.csv"
    kv.write_text("".join(x for x in kv.read_text().splitlines(keepends=True) if x.split(",")[1] not in pids))
    _notes, tracks = _export(run, tmp_path)
    host = {k.split(" / ", 1)[1] for k in tracks if k.startswith("host-a · host (P-a,D0-a) / ") and "busy" in k}
    mine = {"P": sf.GPUS_P, "D0": sf.GPUS_D0}[unknown]
    assert host == {f"gpu{i} busy % ({g})" for i, (g, _) in enumerate(mine)}  # not the other node's, not none
    assert _coverage(tracks)[("gpus", unknown)]["key"] == "M-GPU"


def test_failed_requests_carry_error(exported):
    _run, _notes, tracks = exported
    req = [e for e in _events(tracks, "", "S") if e[3] == "request"]
    bad = [e[4] for e in req if e[4].get("error") == 1]
    assert len(req) == sf.N_PROF and len(bad) == len(sf.ERRS)
    assert {a["x_request_id"] for a in bad} == {f"req-{sf.N_WARM + j:04d}" for j in sf.ERRS}
    assert all("error" not in e[4] for e in req if e[4] not in bad)


def test_decode_steps_stand_in_and_the_busy_interim(exported):
    _run, notes, tracks = exported
    for d in ("D0-a", "D1-b"):
        steps = _events(tracks, f"{d} · decode engine (engine metrics) / decode steps/s", "C")
        assert steps and all(v == 8.0 for _, _, v in steps[1:])  # 80 batches a 10 s round on dp_rank 0
    # the producer has the device timer (pp_rank 0, tp_rank 0) and no pp-stage family: busy, never compute
    busy = _events(tracks, "P-a · PP stage 0 (engine metrics) / device: busy share (compute + upstream wait)", "C")
    assert busy and all(v == pytest.approx(0.5) for _, _, v in busy[1:])
    assert not [k for k in tracks if k.endswith("device: compute share")]

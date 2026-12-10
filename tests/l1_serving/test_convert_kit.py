# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""convert-kit on the synthetic kit run: the skill run dir it writes, and the import of both runs (the kit run through
KitRun, the converted one through SkillRun), equal apart from the listed intended differences (the producer's
processes named by the CPU-layout probe's registry on both). The scrape rewrite streams (a record outside the cut is
never decoded) and the keep-list comes with the package. Also the importer's scrape reading (two files, a record in
both, a target targets.json does not list) and a kit trace's coverage."""

import gzip
import json
import shutil
import subprocess
import sys
import tracemalloc
from pathlib import Path

import pytest

import kitrun_fixture as kf
import host_fixture as sf
import trace_canon

S = kf.S
SKILL = Path(__file__).resolve().parents[2] / "skills" / "l1-serving"


def _convert(run, point, out, **kw):
    from hostview import convert

    return convert.convert(run, point, out, **kw)


def _instants(path, name: str) -> list[dict]:
    return [e[3] for v in trace_canon.decoded(str(path)).values() for e in v if e[0] == "I" and e[2] == name]


def _coverage(path) -> dict:
    return {(a["family"], a["scope"]): a["status"] for a in _instants(path, "atom.coverage")}


def _processes(path) -> dict[str, list[str]]:
    """Process name -> its labels, from the trace's process descriptors."""
    from perfetto.protos.perfetto.trace import perfetto_trace_pb2 as pb

    out = {}
    for p in pb.Trace.FromString(Path(path).read_bytes()).packet:
        if p.HasField("track_descriptor") and p.track_descriptor.HasField("process"):
            out[p.track_descriptor.process.process_name] = list(p.track_descriptor.process.process_labels)
    return out


def test_both_sources_serve_every_protocol_method():
    from hostview.runsrc import KitRun, RunSource, SkillRun

    want = {k for k in vars(RunSource) if not k.startswith("_")} - {"root"}
    for cls in (KitRun, SkillRun):
        assert want <= {k for k in dir(cls) if callable(getattr(cls, k))}, cls


def test_the_converted_run_is_the_skill_contract(kit_run, tmp_path):
    from hostview.runsrc import SkillRun, open_run

    run, point = kit_run
    out = tmp_path / "conv"
    lines = _convert(run, point, out)
    src = open_run(out)
    assert isinstance(src, SkillRun)
    m = src.manifest
    assert (m["schema"], m["mode"], m["created_utc"]) == ("atom.sysprof.run/1", "converted", "2026-01-05T23:30:00Z")
    assert [(n.idx, n.host, n.tag, n.gpu_source) for n in src.nodes()] == [
        (0, kf.HOST_P, "P-a1", "host-all"), (1, kf.HOST_D, "D0-b2", "host-all")]
    assert [(s["name"], s["kind"], s.get("role"), s["node"]) for s in src.servers()] == [
        ("prefill", "server", "prefill", "P"), ("decode0", "server", "decode", "D0"),
        ("router", "router", "router", "P")]
    for rel, kit_rel in ((f"telemetry/sched-{kf.HOST_P}.csv", f"telemetry/sched-{kf.HOST_P}.csv"),
                         (f"telemetry/kfd-{kf.HOST_P}.csv", f"telemetry/kfd-{kf.HOST_P}.csv"),
                         ("telemetry/scrape.jsonl", "telemetry/scrape.jsonl"), ("logs/prefill.log", "p/server.log"),
                         ("logs/decode0.log", "d0/server.log"), ("logs/router.log", "router/router.log"),
                         (f"points/{point}/aiperf/profile_export.jsonl", f"points/{point}/profile_export.jsonl"),
                         (f"points/{point}/aiperf/logs", f"points/{point}/logs"),
                         (f"points/{point}/cpu", f"points/{point}/cpu"), ("sysprof/D0", f"sysprof/{kf.HOST_D}")):
        assert (out / rel).is_symlink() and (out / rel).resolve() == (run / kit_rel).resolve(), rel
    assert sorted(p.name for p in (out / "points" / point / "aiperf").iterdir()) == [
        "aiperf.log", "logs", "profile_export.jsonl", "profile_export_aiperf.json", "server_metrics_export.json"]
    assert set(m["converted_from"]["dropped"]) == {
        "store-start.log", "store_check_actual.json", f"points/{point}/client.txt", f"points/{point}/point.json"}
    assert src.probe_dir(point).resolve() == (run / "points" / point / "cpu").resolve()
    assert m["converted_from"]["scrape"] == "linked: scrape.jsonl" and lines[-1].startswith("not carried: ")
    snap = src.launch("prefill")
    assert snap["env"] == {"ATOM_PP_MAX_INFLIGHT": "0"} and snap["env_partial"] is True
    assert snap["argv"][:4] == ["--model", "/models/demo", "-tp", "1"] and snap["converted_from"] == "p/env.txt"
    assert snap["log_clock"] == {"gmtoff": 0, "source": "kit run: UTC"} and src.launch("router") is None
    assert {k: (t.node, t.kind, t.role) for k, t in src.targets().items()} == {
        "prefill": (0, "atom", "prefill"), "router": (0, "router", "router"), "decode0": (1, "atom", "decode"),
        "store0": (0, "mooncake", "store")}
    assert {d["keep"] for d in src.targets_json().values()} == {"kit"}
    pj = json.loads((out / "points" / point / "sysprof-point.json").read_text())  # the skill's rules
    assert pj["window_ns"][0] == round((kf.W0 + 0.2) * S) and abs(pj["window_ns"][1] - (kf.W1 + 0.4) * S) < 1e3
    assert src.window(point) == pytest.approx((kf.W0 + 0.2, kf.W1 + 0.4), abs=1e-6)
    assert (pj["conc"], pj["completed"], pj["errors"], pj["cancelled"], pj["gpus"], pj["topo"]) == (
        8, 32, 2, 3, 4, "1p1d")
    assert pj["tok_s"] is None and pj["aiperf_total_tok_s"] == 812.5 and pj["events_status"] == "present"
    assert pj["tok_s_source"] == ("not measured: interactivity.py not found in the kit run (a kit run records none: "
                                  "give convert-kit --interactivity); AIPerf total_token_throughput shown instead")
    cov = src.coverage(point)
    assert cov["hook prefill"] == "not measured: prefill not launched with the sysprof hook env"  # env.txt: partial
    assert cov["stacks D0"] == "not measured: no stack samples (austin not configured)"
    assert cov["log router"] == "present" and cov[f"node telemetry {kf.HOST_D}"] == "present"


def test_interactivity_given_is_copied_and_used(kit_run, tmp_path):
    run, point = kit_run
    ia = tmp_path / "interactivity.py"
    ia.write_text(sf.INTERACTIVITY)
    out = tmp_path / "conv"
    _convert(run, point, out, interactivity=ia)
    assert (out / "inputs" / "atom" / "interactivity.py").read_text() == sf.INTERACTIVITY
    pj = json.loads((out / "points" / point / "sysprof-point.json").read_text())
    assert pj["tok_s_source"] == "interactivity.agentic_throughput (InferenceX method)"
    assert pj["tok_s"] > 0 and pj["tok_s_gpu"] == round(pj["tok_s"] / 4, 3) and pj["tpot_p90_ms"] > 0


def test_the_cli_converts_and_refuses_a_bad_cut_or_a_used_dir(kit_run, tmp_path, capsys):
    from hostview.cli import main

    run, point = kit_run
    out = tmp_path / "conv"
    assert main(["convert-kit", str(run), "--point", point, "-o", str(out)]) == 0
    assert f"{out}: 2 nodes (P-a1, D0-b2), point {point}" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="exists and is not empty"):
        main(["convert-kit", str(run), "--point", point, "-o", str(out)])
    with pytest.raises(SystemExit):
        main(["convert-kit", str(run), "--point", point, "-o", str(tmp_path / "x"), "--cut", "60:10"])
    assert "--cut '60:10': give A:B seconds" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="point C9"):
        main(["convert-kit", str(run), "--point", "C9", "-o", str(tmp_path / "y")])


def test_cut_and_keep_rewrite_the_scrape_from_both_files(kit_run, tmp_path, monkeypatch):
    from hostview import convert
    from hostview.runsrc import SkillRun

    monkeypatch.setattr(convert, "SCAN_LINES", 1)  # the Store targets are found while rewriting, kinds and all
    run, point = kit_run
    tel = run / "telemetry"
    extra = [{"t": kf.W0 + 5.0, "target": "prefill", "m": {
                 "atom:requests_running": 3.0, "atom:requests_running_created": 1.0, "process_cpu_seconds_total": 9.0,
                 'atom:gpu_forward_seconds_bucket{le="1"}': 2.0,
                 'atom:request_queue_time_seconds_bucket{le="0.1"}': 4.0}},
             {"t": kf.W0 + 5.1, "target": "decode0", "error": "timed out"},
             {"t": kf.W0 + 5.2, "target": "store1", "m": {"master_allocated_bytes": 1.0, "other_total": 2.0}},
             {"t": kf.W0 + 500.0, "target": "prefill", "m": {"atom:requests_running": 3.0}}]
    (tel / "scrape.jsonl.gz").write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in extra).encode()))
    out = tmp_path / "conv"
    _convert(run, point, out, cut=(0.0, 60.0), pad=30.0, keep=True)
    p = out / "telemetry" / "scrape.jsonl.gz"
    assert not p.is_symlink() and not (out / "telemetry" / "scrape.jsonl").exists()
    rows = [json.loads(x) for x in gzip.decompress(p.read_bytes()).splitlines()]
    kit = [json.loads(x) for x in (tel / "scrape.jsonl").read_text().splitlines()[:-1]]  # its last line is torn
    lo, hi = kf.W0 - 30.0, kf.W0 + 90.0
    assert len(rows) == 3 + sum(lo <= r["t"] <= hi for r in kit) and all(lo <= r["t"] <= hi for r in rows)
    names = {k for r in rows for k in r.get("m", {})}
    assert not {"atom:requests_running_created", "process_cpu_seconds_total", 'atom:gpu_forward_seconds_bucket{le="1"}',
                "other_total"} & names
    assert {'atom:request_queue_time_seconds_bucket{le="0.1"}', "master_allocated_bytes", "mesh_router_requests_total",
            'atom:pd_send_phase_seconds_bucket{phase="queue",pp_rank="0",le="0.005"}'} <= names
    assert {"t": kf.W0 + 5.1, "target": "decode0", "error": "timed out"} in rows
    tj = SkillRun(out).targets_json()
    assert (tj["store1"]["kind"], tj["store1"]["node"], tj["store0"]["kind"]) == ("mooncake", "P", "mooncake")
    assert tj["prefill"]["keep"] == "kit; then atom.sysprof.keep/1 (convert-kit --keep)"
    how = SkillRun(out).manifest["converted_from"]["scrape"]
    assert how.startswith("rewritten: read ") and "torn 1" in how and "series dropped 4" in how


def test_the_scrape_rewrite_streams_and_decodes_only_the_cut(tmp_path, monkeypatch):
    """Big records outside the cut (60 x 300 KB, gzip and plain) are skipped by their head: never decoded, never
    held whole; the records inside are decoded once and written as read (--cut alone)."""
    from hostview import convert

    big = {f'atom:series_{i}{{tp_rank="{i % 8}"}}': float(i) for i in range(9000)}  # ~300 KB a line
    t0 = 1_767_000_000.0
    out_rec = [json.dumps({"t": t0 + 10 * k, "target": "prefill", "m": big}) + "\n" for k in range(30)]
    in_rec = [json.dumps({"t": t0 + 1000 + k, "target": f"decode{k % 2}", "m": {"atom:requests_running": k}}) + "\n"
              for k in range(4)]
    (tmp_path / "scrape.jsonl.gz").write_bytes(gzip.compress("".join(out_rec + in_rec[:2]).encode()))
    (tmp_path / "scrape.jsonl").write_text("".join(out_rec + in_rec[2:]) + '{"t": 9, "target": "prefill", "m": {"atom:')
    files = [tmp_path / "scrape.jsonl.gz", tmp_path / "scrape.jsonl"]
    decoded = []
    loads = json.loads

    def counting(x, *a, **k):
        if len(x) > 64:  # a record, not a target name
            decoded.append(len(x))
        return loads(x, *a, **k)

    monkeypatch.setattr(convert.json, "loads", counting)
    names: set[str] = set()
    tracemalloc.start()
    try:
        how = convert.rewrite_scrape(files, tmp_path / "out.jsonl.gz", (t0 + 900, t0 + 1100), None,
                                     lambda n: "atom", names)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    size = sum(len(x) for x in out_rec) * 2
    assert size > 15e6 and peak < size / 4, (peak, size)  # a line at a time, not the file
    assert len(decoded) == 4  # the records inside the cut only
    assert gzip.decompress((tmp_path / "out.jsonl.gz").read_bytes()).decode() == "".join(in_rec)  # bytes as read
    assert how == "rewritten: read 64, kept 4, outside 60, torn 1, series dropped 0"
    assert names == {"prefill", "decode0", "decode1"}


def test_the_keep_list_comes_with_the_package(tmp_path):
    """The package's copy of the scraper is the runtime's, and a package copied away from runtime/ still has it."""
    runtime, package = SKILL / "runtime" / "atom_sysprof_metrics.py", SKILL / "hostview/sampling/scrape.py"
    assert runtime.read_bytes() == package.read_bytes()  # the harness deploys runtime/, convert-kit imports the package
    away = tmp_path / "elsewhere" / "skills" / "l1-serving"  # the repository's layout, without runtime/
    shutil.copytree(SKILL / "hostview", away / "hostview", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(SKILL.parents[1] / "shared", tmp_path / "elsewhere" / "shared",
                    ignore=shutil.ignore_patterns("__pycache__"))
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from hostview import convert; m = convert.keep_list(); "
            "print(m.KEEP_VERSION, m.keep('atom:requests_running', '', 'atom'), m.__file__.startswith(sys.argv[1]))")
    r = subprocess.run([sys.executable, "-I", "-c", code, str(away)], capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["atom.sysprof.keep/1", "True", "True"]


def test_the_converted_run_imports_as_the_kit_run(kit_run, tmp_path, monkeypatch):
    pytest.importorskip("perfetto", reason="the perfetto package (v59.1) is not importable")
    from hostview.export.run import export_run
    from hostview.legacy.kit_run import import_kit_run
    from hostview.runsrc import KitRun, SkillRun

    run, point = kit_run
    assert not (run / "sysprof" / kf.HOST_P).exists()  # the producer's registry is the probe's alone (cpu/)
    out = tmp_path / "conv"
    _convert(run, point, out)
    kit_notes = import_kit_run(str(run), point, str(tmp_path / "kit.pftrace"))
    own = tmp_path / "own.pftrace"
    import_kit_run(str(out), point, str(own))
    export_run(str(run), str(tmp_path / "kit-x.pftrace"), point=point, agg_jobs=1)
    win = KitRun(run).window(point)
    with monkeypatch.context() as mp:  # the one window: the records' ns window is an intended difference
        mp.setattr(SkillRun, "window", lambda self, p: win)
        conv_notes = import_kit_run(str(out), point, str(tmp_path / "conv.pftrace"))
        export_run(str(out), str(tmp_path / "conv-x.pftrace"), point=point, agg_jobs=1)
    for kit, conv in (("kit.pftrace", "conv.pftrace"), ("kit-x.pftrace", "conv-x.pftrace")):
        a, b = (trace_canon.digest(str(tmp_path / x)) for x in (kit, conv))
        assert a.keys() == b.keys()
        # intended: the run lane (contract, the point's args, launches, coverage, sources); the client's start
        # from the AIPerf log's first line, not the kit's client.txt (the 'start-up' phase)
        assert {k.split("] ", 1)[-1] for k in a if a[k] != b[k]} == {
            "run / run phases", "P-a1 · router / client health / aiperf phases"}, conv
    # the producer keeps its roles and container pids from the probe's registry, as in the kit's import
    p = {k.split(" · ", 1)[1]: v for k, v in _processes(own).items() if k.startswith("P-a1 · ")}
    for name, src in (("EngineCore_PP0 (head)", "probe"), ("EngineCore_PP1", "probe"),
                      ("TP0 (stage 1)", "parent (probe)")):
        assert {"pid_ns=container", f"stage_source={src}"} <= set(p[name]), (name, p[name])
    assert "store load: p/server.log [OFFLOAD-LOAD-PROF]: 72 rank-loads" in kit_notes
    assert "store load: prefill log [OFFLOAD-LOAD-PROF]: 72 rank-loads" in conv_notes
    (contract,) = _instants(own, "atom.contract")
    assert (contract["run_schema"], contract["source"]) == ("skill", "sysprof export-run")
    lane = trace_canon.decoded(str(own))["run / run phases"]
    (window,) = [e for e in lane if e[0] == "S" and e[3] == "profiling window"]
    assert window[1] == round((kf.W0 + 0.2) * S) and window[4]["completed"] == 32
    kc, cc = _coverage(tmp_path / "kit.pftrace"), _coverage(own)
    assert {k: v for k, v in kc.items() if k[0] != "gpus"} == {k: cc[k] for k in kc if k[0] != "gpus"}
    assert cc[("offload profile", "prefill")] == "present" and cc[("hook", "prefill")].startswith("not measured")
    assert cc[("store lookups", "prefill")] == "not measured: no [OFFLOAD-LOOKUP-STATS] line of prefill in the window"


def test_a_kit_trace_carries_its_coverage_and_run_schema(kit_run, tmp_path):
    pytest.importorskip("perfetto", reason="the perfetto package (v59.1) is not importable")
    from hostview import coverage
    from hostview.legacy.kit_run import import_kit_run

    run, point = kit_run
    out = tmp_path / "kit.pftrace"
    import_kit_run(str(run), point, str(out))
    (contract,) = _instants(out, "atom.contract")
    assert (contract["run_schema"], contract["source"]) == ("kit", "legacy kit import")
    cov = _coverage(out)
    assert cov[("prefill-admission", "prefill")] == (
        "not measured: needs atom:prefill_admission_gate_seconds_total (ROCm/ATOM#4369 (open)); "
        f"{coverage.CAUSE_KIT}")
    assert cov[("pp-stage", "prefill")] == cov[("forward-steps", "decode0")] == "present"
    assert cov[("device timer", "prefill")] == (
        f"not measured: device timer off on prefill or atom:gpu_forward_seconds dropped ({coverage.CAUSE_KIT})")
    assert cov[("device timer", "decode0")] == "present"
    assert {k: v for k, v in cov.items() if k[0] == "scrape"} == {
        ("scrape", t): "present" for t in ("prefill", "decode0", "router", "store0")}
    assert cov[("gpus", kf.HOST_P)] == f"present (every GPU of host {kf.HOST_P})" and cov[("records", "")] == "present"
    assert all(a["measured"] or a["key"] for a in _instants(out, "atom.coverage"))  # each absent one has its key


def _skill_import(run, out):
    from hostview.legacy.kit_run import RunImporter

    imp = RunImporter(run, sf.POINT, str(out))
    imp.run_all()
    return imp


def test_a_scrape_split_over_both_files_imports_as_one(tmp_path):
    pytest.importorskip("perfetto", reason="the perfetto package (v59.1) is not importable")
    run = sf.build(tmp_path / "runs")
    tel = run / "telemetry"
    _skill_import(run, tmp_path / "a.pftrace")
    whole = trace_canon.digest(str(tmp_path / "a.pftrace"))
    rows = gzip.decompress((tel / "scrape.jsonl.gz").read_bytes()).decode().splitlines(keepends=True)
    k = len(rows) // 2  # in time order only within a file: the .gz holds the later half, the .jsonl the rest
    (tel / "scrape.jsonl.gz").write_bytes(gzip.compress("".join(rows[k:]).encode()))
    (tel / "scrape.jsonl").write_text("".join(rows[:k + 1]))  # one record in both: a gzip killed before its rm
    imp = _skill_import(run, tmp_path / "b.pftrace")
    assert trace_canon.digest(str(tmp_path / "b.pftrace")) == whole
    assert "scrape.jsonl.gz + scrape.jsonl: 1 records in two files read once" in imp.notes
    assert imp.rounds["decode0"] == [34, 1] and imp.cov["scrape decode0"] == "present (target down 1 of 34 rounds)"


def test_a_target_targets_json_does_not_list_is_said(tmp_path):
    pytest.importorskip("perfetto", reason="the perfetto package (v59.1) is not importable")
    run = sf.build(tmp_path / "runs")
    rec = {"t": sf.W0 + sf.OFF_A, "target": "decode9", "m": {"atom:requests_running": 1.0}}
    (run / "telemetry" / "scrape.jsonl").write_text(json.dumps(rec) + "\n")
    imp = _skill_import(run, tmp_path / "t.pftrace")
    assert imp.cov["scrape decode9"] == ("not measured: no /metrics scrape of decode9 (no node for it in "
                                         "telemetry/targets.json: 1 records not read)")
    assert imp.sources["scrape targets unmapped"] == "decode9" and "decode9" not in imp.tg

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A role is declared once: a row added to the catalog's ROLES reaches the collector's role inference, rate and
order, the trace's process names and ``atom.procs``; the spec's rates and the hook environment are the rows'."""

import json

import host_fixture as hf

PROBE = {"triggers": (("probe.mod", "Probe.loop"),), "spans": (), "titles": (r"ATOM::Probe(?P<rank>\d+)",),
         "prefix": "probe.", "rate": 7, "label": ("Probe {rank}",), "order": 300}


def _rows(out: str, sql: str) -> list[dict]:
    from hostview.query import _rows, _tp

    tp = _tp(out)
    try:
        return _rows(tp, sql)
    finally:
        tp.close()


def test_role_declared_once(sp, tp_bin, tmp_path, monkeypatch, capsys):
    cli, export, collector = (sp.load(m) for m in ("hostview.cli", "hostview.export.run", "atom_sysprof_collector"))
    monkeypatch.setitem(sp.catalog.ROLES, "probe", PROBE)  # after the imports: the spec's defaults stay the catalog's
    assert sp.catalog.match_title("ATOM::Probe3") == {"role": "probe", "rank": 3}
    assert (collector.parse_rates("")["probe"], collector.role_rank("probe")) == (7.0, 300)
    assert cli.main(["env", "--node", "N0", "--spans-root", str(tmp_path / "spans")]) == 0
    assert next(x for x in capsys.readouterr().out.splitlines() if "ATOM_SYSPROF_ROLES=" in x).endswith(",probe")

    run = hf.build(tmp_path / "runs")
    # node P: a collector record joined to its host pid on its start time, and a host process no record names
    with open(run / "nodes" / "P" / "procs.jsonl", "a") as f:
        f.write(json.dumps({"pid": 77, "ppid": 1, "role": "probe", "title": "ATOM::Probe3", "rank": 3, "host": "P",
                            "first_seen": hf.TA, "start_ticks": 1700}) + "\n")
    tel, t0 = run / "telemetry", hf.W0 + hf.OFF_A
    with open(tel / f"procinfo-{hf.HOST_A}.csv", "a") as f:
        f.writelines(f"{t0:.3f},{pid},1,0,{ticks},{title},/docker/p,{title}\n"
                     for pid, ticks, title in ((5091, 1700, "ATOM::Probe3"), (5090, 1600, "ATOM::Probe4")))
    with open(tel / f"sched-{hf.HOST_A}.csv", "a") as f:
        f.writelines(f"{t0 + i:.3f},{pid},ATOM::Probe,20.0,1.50,0.70,4,1,1.5\n" for i in range(5) for pid in (5090, 5091))
    out = str(tmp_path / "run.pftrace")
    export.export_run(str(run), out, point=hf.POINT, agg_jobs=1)

    got = _rows(out, "INCLUDE PERFETTO MODULE atom.procs; "
                     "SELECT process, role, rank, real_pid FROM atom_process WHERE role = 'probe' ORDER BY rank")
    assert got == [{"process": "P-a · Probe 3", "role": "probe", "rank": 3, "real_pid": 77},
                   {"process": "P-a · Probe 4", "role": "probe", "rank": 4, "real_pid": 5090}]


def test_the_spec_rates_are_the_catalogs(sp):
    assert sp.load("hostview.harness.spec").DEFAULTS["record"]["rates"] == sp.catalog.default_rates()
    assert set(sp.load("atom_sysprof_collector").parse_rates("")) == {
        role for role, row in sp.catalog.ROLES.items() if row["triggers"]}


def test_the_pp_head_is_stage_0_without_a_title(sp):
    naming, rec = sp.load("hostview.export.naming"), sp.load("hostview.export.nodedir").ProcRec(9, role="pp_head_engine")
    naming.fill_stage_rank({9: rec}, {})
    assert (naming.label(rec), "stage=0" in naming.labels(rec, "P")) == ("EngineCore_PP0 (head)", True)


def test_the_send_mode_reads_the_process_table(sp, tp_bin, tmp_path):
    from hostview.trace.writer import TraceWriter

    out = str(tmp_path / "t.pftrace")
    with TraceWriter(out) as w:
        w.clock_identity(0)
        w.process(40, "P · pd-send pp0", ["node=P", "role=kv_sender", "stage=0"], 1)
    tp = sp.load("hostview.query")._tp(out)
    try:
        assert sp.load("hostview.compare")._send_spans(tp) == ("send process", "pd-send processes in the spans")
    finally:
        tp.close()



def test_a_kv_senders_xfer_carries_its_queue_wait(sp, tp_bin, tmp_path):
    import test_parity  # its drain writer

    export = sp.load("hostview.export.run")
    run = hf.build(tmp_path / "runs")
    proc = next(p for p in hf.PROCS_P if p[7] == "kv_sender")
    test_parity._drain(run / "nodes" / "P" / "spans" / f"spans-{proc[6]}.bin", hf.HOST_A, proc)
    out = str(tmp_path / "run.pftrace")
    export.export_run(str(run), out, point=hf.POINT, agg_jobs=1)
    got = _rows(out, "SELECT count(*) AS n FROM slice s JOIN args a USING (arg_set_id) "
                     "WHERE s.name = 'pd.xfer' AND a.key = 'debug.queue_ms'")
    assert got[0]["n"] > 0


def test_dp_engines_and_workers_keep_their_dp_rank(sp):
    naming, rec = sp.load("hostview.export.naming"), sp.load("hostview.export.nodedir").ProcRec
    titles = ("ATOM::EngineCore_DP0", "ATOM::EngineCore_DP1", "ATOM::DP0TP0", "ATOM::DP1TP0", "ATOM::EngineCore")
    recs = {pid: rec(pid, title=t) for pid, t in enumerate(titles, 1)}
    naming.fill_stage_rank(recs, {})
    assert [naming.label(r) for r in recs.values()] == ["EngineCore_DP0", "EngineCore_DP1", "DP0TP0", "DP1TP0", "EngineCore"]


def test_a_process_says_its_parent_and_where_its_stage_came_from(sp, tp_bin, tmp_path):
    export = sp.load("hostview.export.run")
    out = str(tmp_path / "run.pftrace")
    export.export_run(str(hf.build(tmp_path / "runs")), out, point=hf.POINT, agg_jobs=1)
    got = _rows(out, "SELECT p.name AS process, a.display_value AS label FROM process p JOIN args a USING (arg_set_id) "
                     "WHERE a.key GLOB 'chrome.process_label*' AND (a.display_value GLOB 'parent=*' "
                     "OR a.display_value GLOB 'stage_source=*') AND p.name GLOB 'P-a *' ORDER BY 1, 2")
    assert [(r["process"], r["label"]) for r in got] == [
        ("P-a · EngineCore_PP0 (head)", "parent=API server"), ("P-a · EngineCore_PP0 (head)", "stage_source=record"),
        ("P-a · EngineCore_PP1", "parent=API server"), ("P-a · EngineCore_PP1", "stage_source=record"),
        ("P-a · TP0 (stage 0)", "stage_source=parent (record)"), ("P-a · TP0 (stage 1)", "stage_source=parent (record)"),
        ("P-a · pd-send pp0", "stage_source=record")]


def test_a_stage_from_the_title_or_the_role_says_so(sp):
    naming, rec = sp.load("hostview.export.naming"), sp.load("hostview.export.nodedir").ProcRec
    recs = {8: rec(8, title="ATOM::EngineCore_PP2"), 9: rec(9, role="pp_head_engine")}
    naming.fill_stage_rank(recs, {})
    assert [(naming.label(r), r.stage_source) for r in recs.values()] == [
        ("EngineCore_PP2", "title"), ("EngineCore_PP0 (head)", "role")]


def test_each_record_of_a_reused_pid_keeps_its_stage_source(sp, tp_bin, tmp_path):
    export = sp.load("hostview.export.run")
    run = hf.build(tmp_path / "runs")
    with open(run / "nodes" / "P" / "procs.jsonl", "a") as f:  # two lives of pid 50, neither joined to a host pid
        f.writelines(json.dumps({"pid": 50, "key": key, "ppid": 1, "role": "kv_sender", "title": f"ATOM::pd-send-pp{st}",
                                 "stage": st, "host": "P", "first_seen": hf.TA + st, "start_ticks": 1400 + st}) + "\n"
                     for key, st in (("50", 2), ("50-r1", 3)))
    out = str(tmp_path / "run.pftrace")
    export.export_run(str(run), out, point=hf.POINT, agg_jobs=1)
    got = _rows(out, "SELECT p.name AS process, a.display_value AS label FROM process p JOIN args a USING (arg_set_id) "
                     "WHERE a.key GLOB 'chrome.process_label*' AND a.display_value GLOB 'stage_source=*' "
                     "AND p.name GLOB 'P-a · pd-send*' ORDER BY 1")
    assert [(r["process"], r["label"]) for r in got] == [
        ("P-a · pd-send pp0", "stage_source=record"), ("P-a · pd-send pp2", "stage_source=record"),
        ("P-a · pd-send pp3", "stage_source=record")]

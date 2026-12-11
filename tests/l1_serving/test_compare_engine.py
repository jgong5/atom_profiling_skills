# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""compare on synthetic traces: engine rows come from the trace (no run-dir point file), a series one trace lacks
reads 'not comparable', the config diff reads each server's launch argv and env, and a status line replaces the
silent [] of a rule whose inputs one run lacks."""

import pytest

import synth_trace as st

ARGV = ["python3", "-m", "atom.entrypoints.openai_server", "--model", "/m/demo", "-tp", "1", "--kv-cache-dtype", "fp8"]


@pytest.fixture
def cmp(sp, tp_bin, tmp_path):
    compare = sp.load("hostview.compare")

    def run(name: str, **kw):
        return compare.load(st.build(tmp_path / f"{name}.pftrace", **kw), name)

    return compare, run


def test_engine_rows_not_comparable_where_a_series_is_absent(cmp):
    compare, run = cmp
    a, b = run("main"), run("pr", pp_stage=True, pd_send=True, gate=True, pools=2)
    rows = {(r.section, r.metric, r.scope): r for r in compare.diff(a, b, 0.03)}
    us = rows[("engine", "producer GPU us/token, busiest stage (engine computed tokens)", "P")]
    assert us.note == "not comparable: atom:pp_stage_seconds_total absent on A"
    assert us.a is None and us.b == pytest.approx(0.6 * 1e6 / 8000.0) and not us.moved and us.score == 0
    q = rows[("engine", "producer pd-send queue ms/send (worst stage)", "P")]
    assert q.note == "not comparable: atom:pd_send_phase_seconds absent on A"
    tok = rows[("engine", "producer computed tok/s", "P")]
    assert tok.note == "" and tok.a == tok.b == pytest.approx(8000.0)
    # absent on both: no row (each card's 'not measured' section says it)
    assert ("engine", "decode acceptance length (tokens a verify step)", "D0") not in rows
    assert not any(r.section == "kit point.json (not in the trace)" for r in rows.values())
    text = compare.render(a, b, list(rows.values()), 0.03, 25)
    assert "not comparable: atom:pp_stage_seconds_total absent on A" in text
    assert "P->D handoff backlog: pd-send queue not compared: atom:pd_send_phase_seconds absent on A (M-PR)" in text
    assert "Admission: gate closed time" not in text  # B has the gate, A has none: the gate rule names it, not silent []
    att = compare.attribution(compare.Index(list(rows.values()), a, b), 0.03)
    assert att["config"] is None  # no launch instants in these traces: config not read
    assert "config not read: no atom.launch instant in A and B" in att["notes"]


def test_rules_say_what_one_run_lacks(cmp):
    compare, run = cmp
    a, b = run("a"), run("b", gate=False)
    ix = compare.Index(compare.diff(a, b, 0.03), a, b)
    assert compare._r_handoff(ix) == [
        "P->D handoff backlog: pd-send queue not compared: atom:pd_send_phase_seconds absent on A and B (M-PR); "
        "finished requests still holding producer KV 2.00 -> 2.00 (+0.0%); the deferred-free legs not compared: "
        "atom:requests_deferred_free_seconds_total absent on A and B (M-PR)."]
    assert compare._r_gates(ix) == ["Admission: gate closed time not compared: "
                                    "atom:prefill_admission_gate_seconds_total absent on A and B (M-PR)."]


def test_producer_factors_not_compared_without_pp_stage(cmp, tmp_path):
    compare, run = cmp
    a, b = run("a"), run("b", pp_stage=True)
    for r in (a, b):
        r.norm["verdict"] = {"role": "producer"}
    att = compare.attribution(compare.Index(compare.diff(a, b, 0.03), a, b), 0.03)
    assert ("tok/s/GPU not split into factors: the producer factors are not compared: atom:pp_stage_seconds_total "
            "absent on run A (M-PR) (pp-stage)") in att["notes"]


def test_config_diff_from_launch_snapshots(cmp):
    compare, run = cmp
    env = {"ATOM_SYSPROF_SPANS": "1", "AITER_LOG_LEVEL": "WARNING"}
    a = run("a", launches={"prefill": (ARGV, env), "decode0": (ARGV, {})})
    b = run("b", launches={"prefill": (ARGV[:6] + ["2"] + ARGV[7:], {**env, "ATOM_SYSPROF_SPANS": "0",
                                                                       "ATOM_PP_MAX_INFLIGHT": "4"}),
                           "decode0": (ARGV, {})})
    cfg, inst, notes = compare._config_diff(a, b)
    assert cfg == ["prefill argv: -tp 1 -> 2", "prefill env: ATOM_PP_MAX_INFLIGHT - -> 4"]
    assert inst == ["prefill env: ATOM_SYSPROF_SPANS 1 -> 0"] and notes == []
    c = run("c", launches={"prefill": (ARGV, env), "decode0": None})
    cfg, _inst, notes = compare._config_diff(a, c)
    assert cfg is None and notes == ["config not read: no launch snapshot for decode0"]
    ix = compare.Index(compare.diff(a, c, 0.03), a, c)
    assert compare.attribution(ix, 0.03)["config"] is None


def test_the_binding_stages_band_needs_one_pp_partition(sp):
    """The producer band reads the stage fit's binding stages only when both producers launched with one PP layer
    split (VLLM_PP_LAYER_PARTITION and the PP size), else the busiest stage, saying why."""
    import json
    import shlex

    compare = sp.load("hostview.compare")
    fit = {"ratio": 1.0, "half": 0.01, "n": 20}

    def run(label: str, env: dict | None, pp: str = "2"):
        r = compare.Run(path=label, label=label)
        r.norm["producer"] = {"t1": fit, "t1_stages": [1], "busiest": fit, "host": "h"}
        if env is not None:
            r.norm["launch_facts"] = {"prefill": {"kind": "server", "role": "prefill", "name": "prefill",
                                                  "argv": shlex.join(ARGV + ["-pp", pp]), "env": json.dumps(env)}}
        return r

    def measure(a, b) -> str:
        (band,) = compare._bands(a, b, [], [])
        return band.measure

    split = {"VLLM_PP_LAYER_PARTITION": "31,30"}
    one = "stage fit, binding stages [1], median of 30 s intervals"
    assert measure(run("a", split), run("b", split)) == one
    assert measure(run("a", {}), run("b", {})) == one  # both ATOM's even split
    changed = "stage fit, busiest stage, median of 30 s intervals: the PP partition changed"
    assert measure(run("a", split), run("b", {})) == changed
    assert measure(run("a", {}), run("b", {}, pp="4")) == changed
    assert measure(run("a", split), run("b", None)) == ("stage fit, busiest stage, median of 30 s intervals: the PP "
                                                        "partition was not read (no launch snapshot of the producer)")


def test_node_roles_cover_aggregated_nodes_and_server_keys(sp):
    compare = sp.load("hostview.compare")
    keys = ("P-a1", "D0-b", "S0-local", "S0-A/srv0", "D1-c/decode1", "R-r")
    got = {k: m.groups() for k in keys if (m := compare._NODE.match(k))}
    assert got == {"P-a1": ("P", "a1"), "D0-b": ("D0", "b"), "S0-local": ("S0", "local"), "S0-A/srv0": ("S0", "A"),
                   "D1-c/decode1": ("D1", "c"), "R-r": ("R", "r")}


def test_producer_work_rule_says_when_cached_tokens_are_absent(cmp):
    compare, run = cmp
    a, b = run("a"), run("b", cached=False)
    ix = compare.Index(compare.diff(a, b, 0.03), a, b)
    assert compare._r_computed(ix) == ["Producer work per request: not compared: uncached prompt tokens / request absent "
                                       "on B (its AIPerf records carry no usage_prompt_cache_read_tokens)."]
    assert ix.get("run", "prompt cached share (client)").b is None  # not a 0 share


def test_pd_send_phases_are_not_compared_across_send_modes(cmp):
    """A send process and a runner's send workers split queue / lookup / write differently: those rows, the handoff
    rule and the notes say so instead of a change; one mode on both sides compares as before."""
    compare, run = cmp
    proc = {"prefill": (ARGV, {"ATOM_PD_SEND_PROCESS": "1"})}
    a, b = run("proc", pd_send=True, launches=proc), run("runner", pd_send=True, launches={"prefill": (ARGV, {})})
    assert a.norm["send_mode"] == ("send process", "prefill launch env ATOM_PD_SEND_PROCESS=1")
    assert b.norm["send_mode"] == ("runner", "prefill launch env ATOM_PD_SEND_PROCESS=unset (the default 0)")
    why = ("send modes differ (A send process: prefill launch env ATOM_PD_SEND_PROCESS=1; B runner: prefill launch env "
           "ATOM_PD_SEND_PROCESS=unset (the default 0)): queue, lookup and write are not the same phases across send modes")
    rows = {(r.section, r.metric, r.scope): r for r in compare.diff(a, b, 0.03)}
    for k in (("engine", "producer pd-send queue ms/send (worst stage)", "P"),
              ("producer PP stage", "pd-send write ms/send", "stage 0")):
        assert rows[k].note == f"not comparable: {why}" and not rows[k].moved, k
    assert rows[("engine", "producer computed tok/s", "P")].note == ""
    ix = compare.Index(list(rows.values()), a, b)
    assert compare._r_handoff(ix) == [f"P->D handoff backlog: pd-send queue vs write not compared: {why}."]
    assert f"pd-send phases not compared: {why}" in compare.render(a, b, list(rows.values()), 0.03, 25)
    c = run("proc2", pd_send=True, launches=proc)
    same = {(r.section, r.metric, r.scope): r for r in compare.diff(a, c, 0.03)}
    assert same[("engine", "producer pd-send queue ms/send (worst stage)", "P")].note == ""


def test_compare_reads_l1_run_directories(tp_bin, tmp_path, capsys):
    """Two analysed host fixture runs, the second with decode0 at twice the seats and more generated tokens: compare
    reads each run's trace and verdict through its findings' host block and shows the launch fact's change and the
    moved decode row; a run without a host view is named and skipped."""
    import json

    import host_fixture as sf
    from hostview import cli

    runs = []
    for name, decode0 in (("a", (64, 500.0)), ("b", (128, 900.0))):
        run = sf.build(tmp_path / name, decode0=decode0).parent
        assert cli.main(["analyze", str(run)]) == 0
        host = json.loads((run / "artifacts" / "host" / "host.json").read_text())
        (run / "findings.md").write_text(f"```json\n{json.dumps({'layer': 'l1', 'host': host})}\n```\n")
        runs.append(str(run))
    bare = sf.build(tmp_path / "c").parent
    (bare / "findings.md").write_text('```json\n{"layer": "l1"}\n```\n')
    capsys.readouterr()
    assert cli.main(["compare", str(bare), *runs, "--labels", "c,a,b"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"not comparable: {bare} has no host view\n# sysprof compare: a -> b\n")
    assert "- config (launch argv and env): decode0 argv: --max-num-seqs 64 -> 128" in out
    row = next(x for x in out.splitlines() if x.startswith("| decode generated tok/s | D0 |"))
    assert "| 500.0 | 900.0 tok/s | +80.0% |" in row
    assert "Limiting role (verdict.json): A not read" not in out and "B not read" not in out

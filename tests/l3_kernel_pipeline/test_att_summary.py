import gzip
import json
import sqlite3
import sys
from pathlib import Path

import pytest

import l3_att_summary
import l3_ktrace_view

SCHEMA = Path("/opt/rocm/share/rocprofiler-sdk-rocpd")
UUID = "_00000000_0000_0000_0000_000000000000"
GUID = "00000000-0000-0000-0000-000000000000"
HEADER = '"CodeObj","Vaddr","Instruction","Hitcount","Latency","Stall","Idle","Source"\n'
NAME = "_moe_gemm_a16w4"
GRID, BLOCK = [1149, 1, 1], [512, 1, 1]
KA = ["--kernel", NAME, "--grid", "1149,1,1", "--block", "512,1,1"]


def make_db(path, gpu, dispatches, pmc=()):
    """A rocpd db from ROCm's own schema files: one process on `gpu`.

    `dispatches` are (dispatch_id, kernel_id, name, grid in workgroups,
    duration us), started in order; `pmc` is (dispatch_id, counter, value).
    Agents are numbered as on node-39: two CPUs, then GPUs 0-7.
    """
    con = sqlite3.connect(path)
    for f in ("rocpd_tables.sql", "rocpd_views.sql", "data_views.sql"):
        con.executescript((SCHEMA / f).read_text().replace("{{uuid}}", UUID).replace("{{guid}}", GUID))

    def put(table, **row):
        con.execute(f"INSERT INTO rocpd_{table}{UUID} ({','.join(row)}) VALUES ({','.join('?' * len(row))})",
                    tuple(row.values()))

    put("string", id=1, string="")
    put("info_node", id=1, hash=1, machine_id="node")
    put("info_process", id=1, nid=1, pid=100)
    put("info_thread", id=1, nid=1, pid=1, tid=100)
    put("info_queue", id=1, nid=1, pid=1)
    put("info_stream", id=1, nid=1, pid=1)
    put("info_code_object", id=1, nid=1, pid=1)
    for a in range(10):
        put("info_agent", id=a, nid=1, pid=1, type="CPU" if a < 2 else "GPU", absolute_index=a,
            logical_index=a, type_index=a if a < 2 else a - 2)
    for kernel_id, name in {(d[1], d[2]) for d in dispatches}:
        put("info_kernel_symbol", id=kernel_id, nid=1, pid=1, code_object_id=1, display_name=name)
    for i, (dispatch_id, kernel_id, _, grid, dur) in enumerate(dispatches):
        start = 10_000_000 * (i + 1)
        put("event", id=dispatch_id)
        put("kernel_dispatch", nid=1, pid=1, tid=1, agent_id=gpu + 2, kernel_id=kernel_id,
            dispatch_id=dispatch_id, queue_id=1, stream_id=1, start=start, end=start + int(dur * 1000),
            workgroup_size_x=BLOCK[0], workgroup_size_y=1, workgroup_size_z=1,
            grid_size_x=grid[0] * BLOCK[0], grid_size_y=grid[1], grid_size_z=grid[2],
            region_name_id=1, event_id=dispatch_id)
    for i, (dispatch_id, counter, value) in enumerate(pmc):
        put("info_pmc", id=i, nid=1, pid=1, agent_id=gpu + 2, name=counter, symbol=counter)
        put("pmc_event", event_id=dispatch_id, pmc_id=i, value=value)
    con.commit()
    con.close()


def stats_csv(path, rows):
    path.write_text(HEADER + f'94,6656,"; {NAME}",0,0,0,0,""\n' + "".join(
        f'94,{6660 + 4 * i},"{ins}",{hit},{lat},{stall},0,"moe.py:{i}"\n'
        for i, (ins, hit, lat, stall) in enumerate(rows)))


def other_rank(path):
    """A rank on GPU 5 whose agent absolute_index is 7; GPU 3's is 5."""
    make_db(path, 5, [(d, 1, NAME, GRID, 50.0) for d in range(1, 9)])


def test_count_is_position_within_kernel_id_on_rank0(tmp_path, capsys):
    other_rank(tmp_path / "run_2_results.db")
    # Warmup at the grid, a prefill at another grid, a second kernel_id of the same
    # name between, then the step's dispatch at the grid: 4th of kernel_id 7.
    make_db(tmp_path / "run_1_results.db", 3, [
        (10, 7, NAME, GRID, 100.0), (11, 7, NAME, [9, 1, 1], 5.0), (12, 8, NAME, GRID, 100.0),
        (13, 7, NAME, GRID, 100.0), (14, 8, NAME, [9, 1, 1], 5.0), (15, 7, NAME, GRID, 100.0),
        (16, 7, NAME, [9, 1, 1], 5.0)])
    l3_att_summary.main(["count", str(tmp_path), *KA, "--att-gpu-index", "3"])
    assert capsys.readouterr().out == "4\n"


def test_count_fails_without_a_matching_dispatch(tmp_path):
    make_db(tmp_path / "run_1_results.db", 3, [(10, 7, NAME, [9, 1, 1], 5.0)])
    with pytest.raises(SystemExit, match="no dispatch of"):
        l3_att_summary.main(["count", str(tmp_path), *KA, "--att-gpu-index", "3"])


def test_count_without_grid_takes_the_launch_with_most_time(tmp_path, capsys):
    other_rank(tmp_path / "run_2_results.db")  # 8 x 50 us at GRID on another GPU: not rank 0
    # Rank 0: GRID holds 3 x 100 us under kernel_id 7 and 8, [9,1,1] 12 x 20 us, so 0.56 of the time;
    # dispatch 12 is the 14th of kernel_id 7.
    small = [(d, 7, NAME, [9, 1, 1], 20.0) for d in range(20, 32)]
    make_db(tmp_path / "run_1_results.db", 3, [
        (10, 7, NAME, GRID, 100.0), *small[:6], (11, 8, NAME, GRID, 100.0), *small[6:],
        (12, 7, NAME, GRID, 100.0), (13, 9, "other", [9, 1, 1], 900.0)])
    con = sqlite3.connect(tmp_path / "run_1_results.db")
    con.execute(f"UPDATE rocpd_info_kernel_symbol{UUID} SET arch_vgpr_count = 128, accum_vgpr_count = 64,"
                " sgpr_count = 96 WHERE id = 7")
    con.execute(f"UPDATE rocpd_kernel_dispatch{UUID} SET group_segment_size = 4096 WHERE kernel_id = 7")
    con.commit()
    con.close()
    l3_att_summary.main(["count", str(tmp_path), "--kernel", NAME, "--att-gpu-index", "3"])
    got = json.loads(capsys.readouterr().out)
    assert got == {"kernel": NAME, "grid": GRID, "block": BLOCK, "time_share": 300 / 540, "dispatches": 3,
                   "vgpr_count": 128, "accum_vgpr_count": 64, "sgpr_count": 96, "lds_bytes": 4096,
                   "iteration": 14}


MARK = "_fill_deferred_decode_ids_kernel"  # ATOM's per-decode-forward kernel


def one_step_run(path):
    """Rank 0 of a decode-step run: warmup and prefill at [9,1,1], two read decodes, the deferred one."""
    decode = lambda d, us: [(d, 9, MARK, [1, 1, 1], 1.0), (d + 1, 7, NAME, GRID, us), (d + 2, 8, NAME, [5, 1, 1], 80.0)]
    make_db(path, 3, [(10, 7, NAME, [9, 1, 1], 500.0), (11, 7, NAME, [9, 1, 1], 500.0),
                      *decode(20, 100.0), *decode(23, 120.0), *decode(26, 900.0)])


def test_count_without_grid_reads_the_decodes_before_the_last(tmp_path, capsys):
    one_step_run(tmp_path / "run_1_results.db")
    l3_att_summary.main(["count", str(tmp_path), "--kernel", NAME, "--att-gpu-index", "3",
                         "--step-regime", "decode[bs=32 tok=32 d=32]"])
    got = json.loads(capsys.readouterr().out)
    # GRID holds 220 of the read decodes' 380 us; dispatch 24 is the 4th of kernel_id 7, the deferred 27 the 5th.
    assert (got["grid"], got["time_share"], got["dispatches"], got["iteration"]) == (GRID, 220 / 380, 2, 4)


def test_count_without_grid_reads_the_prefill_after_the_warmup(tmp_path, capsys):
    make_db(tmp_path / "run_1_results.db", 3, [
        (10, 7, NAME, [9, 1, 1], 900.0), (11, 8, NAME, [5, 1, 1], 10.0),  # warmup
        (12, 7, NAME, GRID, 100.0), (13, 8, NAME, [5, 1, 1], 10.0),  # prefill
        (20, 9, MARK, [1, 1, 1], 1.0), (14, 7, NAME, GRID, 50.0), (15, 8, NAME, [5, 1, 1], 10.0)])
    l3_att_summary.main(["count", str(tmp_path), "--kernel", NAME, "--att-gpu-index", "3",
                         "--step-regime", "prefill[bs=2 tok=6 ctx=[3, 3]]"])
    got = json.loads(capsys.readouterr().out)
    assert (got["grid"], got["time_share"], got["iteration"]) == (GRID, 100 / 110, 2)


def test_summary_consistency_reads_only_the_step(tmp_path):
    one_step_run(tmp_path / "run_1_results.db")
    stats_csv(tmp_path / "stats_ui_output_agent_14114_dispatch_24.csv", [("s_nop 0", 1, 4, 4)])
    c = summarise(tmp_path, "--per-call-us", "100", "--step-regime", "decode[bs=32 tok=32 d=32]")["consistency"]
    assert (c["untraced_dispatches"], c["untraced_median_us"]) == (1, 100.0)


def att_run(tmp_path, traced=13):
    other_rank(tmp_path / "run_2_results.db")
    make_db(tmp_path / "run_1_results.db", 3, [
        (10, 7, NAME, GRID, 100.0), (11, 7, NAME, GRID, 120.0), (12, 7, NAME, [9, 1, 1], 5.0),
        (13, 7, NAME, GRID, 99.0), (14, 7, NAME, GRID, 110.0)],
        pmc=[(13, "SQ_WAVES", 600.0), (13, "SQ_WAVES", 600.0), (13, "TCC_HIT_sum", 30.0),
             (13, "TCC_MISS_sum", 10.0), (13, "GRBM_GUI_ACTIVE", 1000.0), (13, "SQ_BUSY_CYCLES", 900.0),
             (13, "SQ_BUSY_CYCLES", 700.0), (13, "SQ_INSTS_VALU", 75.0), (13, "SQ_INSTS_MFMA", 25.0)])
    stats_csv(tmp_path / f"stats_ui_output_agent_14114_dispatch_{traced}.csv", [
        ("s_waitcnt vmcnt(4)", 48, 500, 480), ("v_mfma_f32_16x16x16_bf16 v[0:3], v[4:5], v[6:7], 0", 48, 300, 20),
        ("buffer_load_dwordx4 v[0:3], v8, s[0:3], 0 offen", 48, 900, 100), ("s_barrier", 48, 400, 400)])
    return tmp_path


def summarise(tmp_path, *extra):
    out = tmp_path / "artifacts" / "l3_att_summary.json"
    l3_att_summary.main(["summary", str(tmp_path), *KA, "--att-gpu-index", "3", "--out", str(out), *extra])
    return json.loads(out.read_text())


def test_summary_in_band(tmp_path):
    s = summarise(att_run(tmp_path), "--per-call-us", "100", "--wall-s", "201")
    (att,) = s["att"]
    assert [r["instruction"] for r in att["top_stall"]][:2] == ["s_waitcnt vmcnt(4)", "s_barrier"]
    assert att["top_latency"][0]["instruction"].startswith("buffer_load_dwordx4")
    assert att["stall_share"] == {"waitcnt": 0.48, "barrier": 0.4, "vmem": 0.1, "mfma": 0.02}
    assert s["dispatch"] == {"db": "run_1_results.db", "dispatch_id": 13, "kernel_id": 7, "iteration": 4,
                             "stats_csv": "stats_ui_output_agent_14114_dispatch_13.csv", "duration_us": 99.0}
    assert s["counters"]["sums"]["SQ_WAVES"] == 1200.0
    assert s["counters"]["derived"] == {"l2_hit_rate": 0.75, "sq_busy_share": 0.8,
                                        "inst_mix": {"SQ_INSTS_VALU": 0.75, "SQ_INSTS_MFMA": 0.25}}
    c = s["consistency"]
    assert (c["untraced_dispatches"], c["untraced_median_us"], c["ratio"]) == (3, 110.0, 1.1)
    assert (c["in_band"], c["verdict"]) == (True, "confirmed")
    assert s["perturbation"] == {"traced_over_untraced_median": 0.9, "wall_s": 201.0}


@pytest.mark.parametrize("per_call, in_band", [("54", False), ("56", True), ("219", True), ("221", False)])
def test_summary_band_edges(tmp_path, per_call, in_band):
    c = summarise(att_run(tmp_path), "--per-call-us", per_call)["consistency"]
    assert c["in_band"] is in_band
    assert c["verdict"] == ("confirmed" if in_band else "unconfirmed")


def test_summary_without_l2_time_is_unconfirmed(tmp_path):
    c = summarise(att_run(tmp_path))["consistency"]
    assert (c["untraced_median_us"], c["l2_per_call_us"], c["in_band"], c["verdict"]) == (
        110.0, None, None, "unconfirmed")


def test_summary_fails_without_a_traced_matching_dispatch(tmp_path):
    with pytest.raises(SystemExit, match="no traced dispatch"):
        summarise(att_run(tmp_path, traced=12))


def test_summary_without_kernel_summarises_every_csv(tmp_path):
    att_run(tmp_path)
    stats_csv(tmp_path / "stats_ui_output_agent_14114_dispatch_99.csv", [("s_nop 0", 1, 4, 4)])
    out = tmp_path / "plain.json"
    l3_att_summary.main(["summary", str(tmp_path), "--out", str(out)])
    s = json.loads(out.read_text())
    assert set(s) == {"rocprof_dir", "att"}
    assert [a["stall_share"] for a in s["att"]][1] == {"salu": 1.0}


# KTRACE mode. Two kernels per call, as aiter's argmax launches a fold0 and a fold1.
F0, F1 = "topk_per_row_argmax_fold0", "topk_per_row_argmax_fold1"
F0_GRID, F1_GRID = [64, 1, 1], [32, 1, 1]
DECODE = "decode[bs=4 tok=4 d=4]"
STUB = '''
import gzip, json, os

def write_trace(records, names, *, kernel="kernel", out_dir=None):
    path = os.path.join(out_dir, f"{kernel}_ktrace.pftrace.gz")
    with gzip.open(path, "wt") as f:
        json.dump({"stub": TAG, "records": records}, f)
    return path

def summarize(records, names):
    waves = {(r["queue_id"], r["dispatch_id"], r["wave"]) for r in records}
    return {"stub": TAG, "waves": len(waves), "records": len(records), "phases": {}}
'''


@pytest.fixture
def stubs(tmp_path, monkeypatch):
    """Two stub flydsl packages, as `ktrace_<pid>.json.gz` names them; sys.modules and sys.path restored."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    saved = {k: v for k, v in sys.modules.items() if k == "flydsl" or k.startswith("flydsl.")}
    dirs = {}
    for tag in ("a", "b"):
        pkg = tmp_path / f"stub_{tag}" / "flydsl" / "compiler" / "backends"
        pkg.mkdir(parents=True)
        for d in (pkg, pkg.parent, pkg.parent.parent):
            (d / "__init__.py").write_text("")
        (pkg / "_rocm_ktrace_trace.py").write_text(f"TAG = {tag!r}\n" + STUB)
        dirs[tag] = str(tmp_path / f"stub_{tag}")
    yield dirs
    for k in [k for k in sys.modules if k == "flydsl" or k.startswith("flydsl.")]:
        del sys.modules[k]
    sys.modules.update(saved)


def argmax_run(path, gpu, us, decodes=3):
    """One process's db: warmup and prefill forwards, then `decodes` decode forwards behind the marker.

    `us` is (fold0, fold1) in the step's decodes; every other forward runs 900 us, so a median off
    the step shows. Returns the dispatches of the annotated names in start order."""
    rows, d = [], iter(range(1000, 2000))
    for fwd in ["warmup", "prefill"] + [f"decode{i}" for i in range(decodes)]:
        if fwd.startswith("decode"):
            rows.append((next(d), 9, MARK, [1, 1, 1], 1.0))
        step = fwd.startswith("decode") and int(fwd[-1]) < decodes - 1
        rows += [(next(d), 7, F0, F0_GRID, us[0] if step else 900.0),
                 (next(d), 8, F1, F1_GRID, us[1] if step else 900.0)]
    make_db(path, gpu, rows)
    return [r for r in rows if r[2] != MARK]


def ktrace_dump(raw, pid, device, flydsl, n):
    """ktrace_<pid>.json.gz with n launches, each one wave of block 0 with a push and a pop."""
    launches = [{"queue_id": 0x7f00, "dispatch_id": 500 + i, "waves": 1, "records": 2, "phases": {},
                 "launch_id": i} for i in range(1, n + 1)]
    records = [{"queue_id": 0x7f00, "dispatch_id": 500 + i, "block": [0, 0, 0], "wave": 0, "kind": kind,
                "event_id": 1, "slot": 0, "ts": 1000 * i + kind}
               for i in range(1, n + 1) for kind in (1, 2)]
    with gzip.open(raw / f"ktrace_{pid}.json.gz", "wt") as f:
        json.dump({"pid": pid, "device": device, "flydsl": {"path": flydsl, "version": "0.5.1"},
                   "names": {"argmax.reduce": 1}, "launches": launches, "records": records}, f)


def ktrace_run(tmp_path, flydsl, runs=None, layers=2, **kw):
    """A KTRACE run directory: rank 0 on GPU 3 and rank 1 on GPU 5 in every run; T's dumps name `flydsl`.

    `runs` maps each run to rank 0's step (fold0, fold1) durations; rank 1 runs 100 times slower."""
    runs = runs or {"S": (8.0, 20.0), "O": (10.0, 20.0), "A": (11.0, 20.0), "T": (10.4, 24.0)}
    art = tmp_path / "run" / "artifacts"
    raw = art / "ktrace" / "raw"
    raw.mkdir(parents=True)
    for run, us in runs.items():
        (art / f"rocprof_{run}").mkdir()
        for rank, gpu in ((0, 3), (1, 5)):
            pid = 200 + rank if run == "T" else 300 + rank
            n = len(argmax_run(art / f"rocprof_{run}" / f"run_{pid}_results.db", gpu,
                               [u * (100 if rank else 1) for u in us], **kw))
            if run == "T":
                ktrace_dump(raw, pid, rank, flydsl, n)
    model = tmp_path / "gpt-oss-120b"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"num_hidden_layers": layers}))
    (art / "l2_named.json").write_text(json.dumps({"breakdown": {"named": {
        F0: [{"name": F0, "grid": F0_GRID, "block": BLOCK, "per_call_ms": 0.01}],
        F1: [{"name": F1, "grid": [7, 1, 1], "block": BLOCK, "per_call_ms": 0.02}]}}}))
    return tmp_path / "run"


def ktrace_main(run, *extra):
    l3_att_summary.main(["ktrace", str(run), "--kernel", F0, "--kernel", F1, "--model",
                         str(run.parent / "gpt-oss-120b"), *extra])
    return json.loads((run / "artifacts" / "l3_ktrace.json").read_text())


def read_gz(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def test_ktrace_keeps_the_step_per_rank_with_ratios_per_kernel_and_summed(tmp_path, stubs):
    run = ktrace_run(tmp_path, stubs["b"])
    out = ktrace_main(run, "--step-regime", DECODE, "--l2-named", str(run / "artifacts" / "l2_named.json"))
    k = out["pipeline"]["ktrace"]
    # 10 launches per process: warmup, prefill and three decodes of fold0 and fold1; the step is the
    # first two decodes, the 3rd and 4th of each name.
    assert k["ranks"] == [{"rank": r, "pid": 200 + r, "ordinals": [3, 3, 4, 4], "launches": 4, "waves": 4,
                           "records": 8, "trace": f"artifacts/ktrace/rank{r}.pftrace.gz", "view": None}
                          for r in (0, 1)]
    assert (k["group"], k["kernels"], k["build"]) == ("layer", [F0, F1], {"path": stubs["b"], "version": "0.5.1"})
    assert k["coverage"] == {F0: {"recorded_blocks": 4, "blocks": 256}, F1: {"recorded_blocks": 4, "blocks": 128}}
    assert out["pipeline"]["ktrace_summary"] == "artifacts/ktrace/rank0_summary.json"
    rec = read_gz(run / "artifacts" / "ktrace" / "rank1.records.json.gz")
    assert {x: rec[x] for x in ("rank", "pid", "model", "layers", "group")} == {
        "rank": 1, "pid": 201, "model": "gpt-oss-120b", "layers": 2, "group": "layer"}
    assert rec["launches"] == [
        {"queue_id": 0x7f00, "dispatch_id": 500 + i, "kernel": name, "ordinal": o, "group_index": g}
        for i, name, o, g in ((5, F0, 3, 1), (6, F1, 3, 1), (7, F0, 4, 2), (8, F1, 4, 2))]
    assert sorted({r["dispatch_id"] for r in rec["records"]}) == [505, 506, 507, 508]
    assert read_gz(run / "artifacts" / "ktrace" / "rank0.pftrace.gz")["stub"] == "b"
    assert json.loads((run / "artifacts" / "ktrace" / "rank0_summary.json").read_text())["records"] == 8

    p = out["run"]["perturbation"]
    assert p["runs"]["T"]["kernels"] == {F0: {"median_us": 10.4, "dispatches": 2},
                                         F1: {"median_us": 24.0, "dispatches": 2}}
    # A decode forward: the marker, then fold0 and fold1 10 ms apart; fold1 ends its span.
    assert p["runs"]["O"]["step_ms"] == pytest.approx(20.02)
    assert p["kernels"][F0] == pytest.approx({"build_switch_ratio": 1.25, "traced_ratio": 1.04,
                                              "annotated_ratio": 1.1})
    assert p["kernels"][F1] == pytest.approx({"build_switch_ratio": 1.0, "traced_ratio": 1.2,
                                              "annotated_ratio": 1.0})
    assert (p["build_switch_ratio"], p["traced_ratio"], p["annotated_ratio"]) == pytest.approx(
        (30 / 28, 34.4 / 30, 31 / 30))
    assert p["over_signal"] is True

    c = out["run"]["consistency"]
    assert (c[F0]["median_us"], c[F0]["l2_per_call_us"], c[F0]["ratio"], c[F0]["verdict"]) == (
        10.0, 10.0, 1.0, "confirmed")
    assert (c[F1]["grid"], c[F1]["l2_per_call_us"], c[F1]["l2_grids"], c[F1]["verdict"]) == (
        F1_GRID, None, [[7, 1, 1]], "unconfirmed")


def test_ktrace_without_a_step_keeps_every_launch_as_invocations(tmp_path, stubs):
    runs = {"O": (10.0, 20.0), "A": (10.0, 20.0), "T": (10.0, 20.0)}  # S is O
    out = ktrace_main(ktrace_run(tmp_path, stubs["a"], runs=runs, layers=36))
    k, p = out["pipeline"]["ktrace"], out["run"]["perturbation"]
    assert k["ranks"][0]["ordinals"] == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    assert k["group"] == "invocation"
    assert {r: t["step_ms"] for r, t in p["runs"].items()} == {"S": None, "O": None, "A": None, "T": None}
    assert p["runs"]["S"] == p["runs"]["O"] and p["build_switch_ratio"] == 1.0
    assert p["runs"]["O"]["kernels"][F0] == {"median_us": 900.0, "dispatches": 5}
    assert p["over_signal"] is False and "consistency" not in out["run"]


def test_ktrace_prefill_step_follows_the_warmup(tmp_path, stubs):
    runs = {"O": (10.0, 20.0), "A": (10.0, 20.0), "T": (10.0, 20.0)}
    # Output length 1: no decode; the forwards are the warmup's and the prefill's.
    run = ktrace_run(tmp_path, stubs["a"], runs=runs, decodes=0)
    out = ktrace_main(run, "--step-regime", "prefill[bs=4 tok=512 ctx=[128, 128, 128, 128]]")
    assert out["pipeline"]["ktrace"]["ranks"][0]["ordinals"] == [2, 2]
    # The prefill's fold0 starts at 30 ms and its fold1 runs from 40 ms for 900 us.
    assert out["run"]["perturbation"]["runs"]["O"]["step_ms"] == pytest.approx(10.9)


def test_ktrace_unequal_counts_fail_naming_both(tmp_path, stubs):
    run = ktrace_run(tmp_path, stubs["a"])
    raw = run / "artifacts" / "ktrace" / "raw"
    dump = read_gz(raw / "ktrace_201.json.gz")
    dump["launches"].pop()
    with gzip.open(raw / "ktrace_201.json.gz", "wt") as f:
        json.dump(dump, f)
    with pytest.raises(SystemExit, match="pid 201: 10 dispatches of .* but 9 KTRACE launches"):
        ktrace_main(run, "--step-regime", DECODE)


def test_ktrace_error_file_fails_naming_it(tmp_path, stubs):
    run = ktrace_run(tmp_path, stubs["a"])
    (run / "artifacts" / "ktrace" / "raw" / "ktrace_202.error").write_text(
        "RuntimeError: ktrace buffer overflow; FLYDSL_KTRACE_BUFFER_BYTES>=134217728\n")
    with pytest.raises(SystemExit, match=r"ktrace_202\.error: RuntimeError: ktrace buffer overflow"):
        ktrace_main(run, "--step-regime", DECODE)


def test_ktrace_loads_the_named_flydsl_over_one_already_imported(tmp_path, stubs):
    assert l3_att_summary.load_flydsl(stubs["a"]).TAG == "a"
    run = ktrace_run(tmp_path, stubs["b"])
    ktrace_main(run, "--step-regime", DECODE)
    assert json.loads((run / "artifacts" / "ktrace" / "rank0_summary.json").read_text())["stub"] == "b"


def test_ktrace_records_make_a_valid_view_with_the_real_flydsl(tmp_path, flydsl_path):
    # ktrace and the view load the real build in one process: a second import of it would abort.
    l3_ktrace_view.load_flydsl(flydsl_path)
    run = ktrace_run(tmp_path, flydsl_path)
    for dump_path in (run / "artifacts" / "ktrace" / "raw").glob("ktrace_*.json.gz"):
        dump = read_gz(dump_path)
        for rec in dump["records"]:  # the fields a real dump adds and FlyDSL's timeline reads
            rec.update(hw_id=0, wave_id=0, xcc_id=0, se=0, sh=0, cu=1, simd=0, payload=0, payload_type=None,
                       start_slot=0xFFFFFFFF)
        with gzip.open(dump_path, "wt") as f:
            json.dump(dump, f)
    ktrace_main(run, "--step-regime", DECODE)
    records, view = run / "artifacts" / "ktrace" / "rank0.records.json.gz", tmp_path / "rank0_view.pftrace.gz"
    assert l3_ktrace_view.main([str(records), "--out", str(view)]) == 0
    assert l3_ktrace_view.main(["--validate", str(view)]) == 0


def test_ktrace_two_processes_on_one_rank_fail(tmp_path, stubs):
    run = ktrace_run(tmp_path, stubs["a"])
    raw = run / "artifacts" / "ktrace" / "raw"
    dump = read_gz(raw / "ktrace_201.json.gz")
    dump["device"] = 0
    with gzip.open(raw / "ktrace_201.json.gz", "wt") as f:
        json.dump(dump, f)
    with pytest.raises(SystemExit, match="two processes on rank 0: pids 200 and 201"):
        ktrace_main(run, "--step-regime", DECODE)

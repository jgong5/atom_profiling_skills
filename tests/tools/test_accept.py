"""accept.py on good and broken run and overview directories.

tests/tools/data/ktrace_rank0.pftrace.gz is a native KTRACE trace of two launches, written once by FlyDSL's
write_trace (FlyDSL 61acf05) from synthetic records, so these tests decode it without FlyDSL:

  PYTHONPATH=$ATOM_L3_FLYDSL python3 -c '
  import os
  from flydsl.compiler.backends._rocm_ktrace_trace import write_trace
  hw = dict(queue_id=32, block=[0, 0, 0], wave_id=0, xcc_id=0, se=0, sh=0, cu=0, simd=0, wave=0, payload=0, event_id=1)
  records = [dict(hw, dispatch_id=d, ts=1000 * d + 5 * pop, kind=1 + pop, slot=2 * d + pop)
             for d in (1, 2) for pop in (0, 1)]
  os.replace(write_trace(records, {"x.load": 1}, kernel="rank0", out_dir="."),
             "tests/tools/data/ktrace_rank0.pftrace.gz")'
"""

import copy
import gzip
import json
import subprocess
import sys
from pathlib import Path

import pytest

import overview
from atomprof import REQUIRED, read_findings

ACCEPT = Path(__file__).resolve().parents[2] / "tools" / "accept.py"
T0 = 1_764_662_400_000_000  # Unix-epoch microseconds
TRACE = "inputs/inst/rank_{}/w_ts_20261202_081500_123.pt.trace.json.gz"
STATS = "artifacts/rocprof/stats_ui_output_agent_0_dispatch_72.csv"
KTRACE = "artifacts/ktrace/rank0.pftrace.gz"
VIEW = "artifacts/ktrace/rank0_view.pftrace.gz"
NATIVE = gzip.decompress((Path(__file__).parent / "data" / "ktrace_rank0.pftrace.gz").read_bytes())
EVENTS = [{"name": "process_name", "ph": "M", "pid": 1, "args": {"name": "AIPerf"}},
          {"name": "request", "ph": "X", "pid": 1, "tid": 1, "ts": T0, "dur": 900},
          {"name": "decode_itl", "ph": "C", "pid": 2, "ts": T0 + 5, "args": {"p90": 12.0}}]
NO_INTRUSIONS = []
WINDOW = [{"kind": "window", "start_us": T0, "end_us": T0 + 4e6, "what": "torch profiler"}]


def viewer(path):
    return [{"path": path, "open_with": "Perfetto UI"}]


L1 = {
    "layer": "l1", "inputs": ["inputs/profile_export.jsonl"],
    "e2e": {"ttft_split_ms": {"routing": None, "prefill_queue": 3.0, "prefill_forward": 40.0,
                              "kv_transfer_wait": None, "first_decode": None},
            "itl_vs_batch": [], "throughput": {},
            "failures": {"kv_transfer": None, "cancelled": 0, "empty_replies": 0}},
    "anomalies": [],
    "forward_verdict": {"verdict": "inside", "itl_forward_share": 0.8,
                        "ttft_forward_share": 0.6, "ttft_queue_share": 0.1},
    "clock_offsets": [{"host": "node-39", "offset_us": 0.0, "uncertainty_us": 0.0,
                       "method": "local"}],
    "intrusions": NO_INTRUSIONS, "timeline": "artifacts/l1_timeline.json.gz",
    "l2_handoff": {"role": "standalone", "instance": "inst", "suggested_window_s": 4,
                   "step_regime": "decode", "baseline_forward_ms": 11.5},
    "viewers": viewer("artifacts/l1_timeline.json.gz"),
}
ENV = {"HF_TOKEN": "<redacted>", "PATH": "/bin", "ATOM_PROFILER_RECORD_SHAPES": "0",
       "ATOM_PROFILER_TIMEOUT": "1"}
L2 = {
    "layer": "l2",
    "capture": {"instance": "inst", "host": "node-39", "window": {"seconds": 4}, "polluted_interval": [T0, T0 + 9],
                "server_profiler_flags": {}, "server_pid": 1234, "server_env": ENV,
                "inflation": 1.02, "l1_baseline_forward_ms": 11.5},
    "ranks": [{"rank": r, "trace": TRACE.format(r)} for r in (0, 1)],
    "rank_steps": [{"rank": r, "steps": 40, "step_ms": 11.0, "compute_ms": 9.0,
                    "collective_ms": 1.5, "wait_ms": 0.2, "straggler": False,
                    "dummy_share": None} for r in (0, 1)],
    "breakdown": {"rank": 0, "categories": {}, "top_kernels": [], "overlap_ms": 0.1,
                  "graph_mode": "graph", "launch_gap_share": 0.05},
    "kernel_verdict": "few kernels",
    "l3_handoff": {"kernel": "_moe_gemm_a16w4", "grid": [64, 1, 1], "block": [256, 1, 1],
                   "registers": 128, "lds_bytes": 65536, "time_share": 0.3, "shapes": {"M": 8},
                   "shapes_source": "derived", "step_regime": "decode[bs=8]", "tp": 4, "dcp": 1,
                   "family": "moe", "server_env": ENV},
    "intrusions": WINDOW, "viewers": viewer(TRACE.format(0)),
}
L3 = {
    "layer": "l3",
    "run": {"venue": "in_situ", "command": "python3 l3_one_step.py", "tool_flags": {},
            "arch": "gfx942", "consistency": {"in_band": True}, "perturbation": 0.97},
    "pipeline": {"att": {"stats_csv": STATS, "hotspots": [{"Instruction": "s_waitcnt"}]},
                 "counters": {"SQ_WAVES": 128}},
    "verdict": {"class": "memory", "evidence": ["roofline", "stalls"]},
    "directions": [{"text": "fuse the load", "confidence": "low"}],
    "intrusions": NO_INTRUSIONS, "viewers": viewer(STATS),
}
L3_STANDALONE = copy.deepcopy(L3)
L3_STANDALONE["run"].update(venue="standalone", command="python3 tests/kernels/test_x.py",
                            consistency=None)
L3_STANDALONE["run"]["perturbation"] = {
    "runs": {r: {"kernels": {"x": {"median_us": 4.0, "dispatches": 2}}, "step_ms": None} for r in "SOAT"},
    "kernels": {"x": {"build_switch_ratio": 1.0, "traced_ratio": 1.02, "annotated_ratio": 1.0}},
    "build_switch_ratio": 1.0, "traced_ratio": 1.02, "annotated_ratio": 1.0, "over_signal": False}
KTRACE_OBJ = {"mode": "probe", "build": {"path": "/flydsl", "version": "0.3"}, "trees": [], "kernels": ["x"],
              "phases": [{"name": "x.load", "class": None, "source": "x.py:3", "payload": None}],
              "group": "invocation",
              "ranks": [{"rank": 0, "pid": 7, "ordinals": [0, 1], "launches": 2, "waves": 2, "records": 4,
                         "trace": KTRACE, "view": None}]}
L3_STANDALONE.update(pipeline={"ktrace": KTRACE_OBJ, "ktrace_summary": None}, viewers=viewer(KTRACE))
# In situ panorama: no ATT or counters, each run's step_ms, views, phase classes and proposal fields.
L3_KTRACE = copy.deepcopy(L3_STANDALONE)
L3_KTRACE["run"].update(venue="in_situ", command="python3 l3_one_step.py",
                        consistency={"x": {"verdict": "confirmed"}})
for r in L3_KTRACE["run"]["perturbation"]["runs"].values():
    r["step_ms"] = 11.0
L3_KTRACE["pipeline"]["ktrace"].update(mode="panorama", phases=[dict(KTRACE_OBJ["phases"][0], **{"class": "memory"})])
L3_KTRACE["pipeline"]["ktrace"]["ranks"][0]["view"] = VIEW
L3_KTRACE["directions"] = [{"text": "fuse the load", "confidence": "low", "location": "x.py:3",
                            "change": "one load", "mechanism": "fewer bytes", "prerequisites": [], "risks": [],
                            "experiment": "A/B", "accept_reject": "x.load share drops", "status": "proposed"}]
L3_KTRACE["viewers"] = viewer(KTRACE) + viewer(VIEW)

# case: (layer, block, files, (the named artifact the deletion test removes, the keys naming it))
CASES = {
    "l1": ("l1", L1, {L1["timeline"]: {"traceEvents": EVENTS}},
           (L1["timeline"], "timeline, viewers[0].path")),
    "l2": ("l2", L2, {TRACE.format(0): {}, TRACE.format(1): {}},
           (TRACE.format(1), "ranks[1].trace")),
    "l3_in_situ": ("l3", L3, {STATS: "Instruction,Stall\ns_waitcnt,90\n"},
                   (STATS, "pipeline.att.stats_csv, viewers[0].path")),
    "l3_standalone": ("l3", L3_STANDALONE, {KTRACE: NATIVE},
                      (KTRACE, "pipeline.ktrace.ranks[0].trace, viewers[0].path")),
    "l3_ktrace": ("l3", L3_KTRACE, {KTRACE: NATIVE, VIEW: NATIVE},
                  (VIEW, "pipeline.ktrace.ranks[0].view, viewers[1].path")),
}


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, (dict, list)):
        content = json.dumps(content).encode()
    if isinstance(content, str):
        content = content.encode()
    path.write_bytes(gzip.compress(content) if path.name.endswith(".gz") else content)


def write_findings(run, block):
    (run / "findings.md").write_text(f"# Findings\n\nProse.\n\n```json\n{json.dumps(block)}\n```\n")


def make(tmp_path, case):
    layer, block, files, _ = CASES[case]
    run, block = tmp_path / "run", copy.deepcopy(block)
    for rel, content in files.items():
        write(run / rel, content)
    write_findings(run, block)
    return layer, run, block


def accept(layer, run):
    proc = subprocess.run([sys.executable, str(ACCEPT), layer, str(run)], capture_output=True,
                          text=True, cwd=run.parent)
    return proc.returncode, proc.stdout.splitlines()


@pytest.mark.parametrize("case", CASES)
def test_good_run_passes(tmp_path, case):
    layer, run, block = make(tmp_path, case)
    assert read_findings(run) == block
    assert accept(layer, run) == (0, [])


@pytest.mark.parametrize("case", CASES)
def test_deleting_the_named_artifact_fails_with_one_line_naming_it(tmp_path, case):
    layer, run, _ = make(tmp_path, case)
    gone, keys = CASES[case][3]
    (run / gone).unlink()
    assert accept(layer, run) == (1, [f"{gone}: missing (named by {keys})"])


@pytest.mark.parametrize("case", ["l1", "l2", "l3_in_situ"])
def test_each_required_key_is_checked(tmp_path, case):
    layer, run, block = make(tmp_path, case)
    for key in REQUIRED[layer]:
        write_findings(run, {k: v for k, v in block.items() if k != key})
        assert f"{key}: missing" in accept(layer, run)[1]


def rewrite(rel, content):
    return lambda run, b: write(run / rel, content)


def duplicate_rank_0(run, b):
    b["ranks"].append(b["ranks"][0])
    b["rank_steps"].append(b["rank_steps"][0])


def move_rank_1(run, b):
    (run / "inputs/inst/rank_1").rename(run / "inputs/inst/worker_1")
    b["ranks"][1]["trace"] = TRACE.format(1).replace("rank_1", "worker_1")


BROKEN = [
    ("l1", rewrite(L1["timeline"], [dict(e, ts=5) if "ts" in e else e for e in EVENTS]),
     "2 ts outside Unix-epoch microseconds"),
    ("l1", rewrite(L1["timeline"], EVENTS[:2]), "timeline: no counter tracks"),
    ("l1", rewrite(L1["timeline"], "{"), "does not parse"),
    ("l1", lambda run, b: b.update(intrusions=WINDOW), "intrusions: holds a window entry"),
    ("l1", lambda run, b: b["clock_offsets"][0].update(method=""), "clock_offsets[0].method"),
    ("l1", lambda run, b: b["e2e"].pop("failures"), "e2e.failures: missing"),
    ("l2", lambda run, b: b["capture"]["server_env"].update(ATOM_PROFILER_RECORD_SHAPES="1"),
     "capture.server_env: profiler flag set to 1: ATOM_PROFILER_RECORD_SHAPES"),
    ("l2", lambda run, b: b["capture"].update(polluted_interval=[T0 + 9, T0]),
     "capture.polluted_interval"),
    ("l2", lambda run, b: b["capture"].update(window=None), "intrusions: holds a window entry"),
    ("l2", lambda run, b: b["rank_steps"].pop(), "rank_steps: 0 rows for rank 1, 1 ranks entries"),
    ("l2", lambda run, b: b["rank_steps"].append(dict(b["rank_steps"][0], rank=2)),
     "rank_steps: 1 rows for rank 2, 0 ranks entries"),
    ("l2", rewrite(TRACE.format(2), {}), "inputs/inst/rank_2: rank directory has no ranks entry"),
    ("l2", rewrite(TRACE.format(0).replace("_123", "_456"), {}), "rank_0: 2 *_ts_*"),
    ("l2", move_rank_1, "ranks[1].trace"),
    ("l2", duplicate_rank_0, "inputs/inst/rank_0: 2 ranks entries, expected one"),
    ("l2", lambda run, b: b["l3_handoff"].update(server_env={"HF_TOKEN": "hf_x"}),
     "l3_handoff.server_env: not <redacted>: HF_TOKEN"),
    ("l2", lambda run, b: b["l3_handoff"].update(grid=[]), "l3_handoff.grid"),
    ("l2", lambda run, b: b["l3_handoff"].update(block=[256, 0, 1]),
     "l3_handoff.block: [256, 0, 1], expected positive integers"),
    ("l2", lambda run, b: b["l3_handoff"].update(shapes=None), "l3_handoff.shapes: empty"),
    ("l3_in_situ", lambda run, b: b["pipeline"]["att"].update(hotspots=[]),
     "pipeline.att.hotspots"),
    ("l3_in_situ", lambda run, b: b["pipeline"].update(counters={}), "pipeline.counters"),
    ("l3_in_situ", lambda run, b: b["run"].update(consistency=None), "run.consistency: null"),
    ("l3_in_situ", lambda run, b: b["pipeline"].pop("att"), "pipeline.att: missing"),
    ("l3_standalone", lambda run, b: b["run"].update(command=" "), "run.command: empty"),
    ("l3_standalone", lambda run, b: (run / KTRACE).write_bytes(b"plain"), "does not decode"),
    ("l3_standalone", rewrite(KTRACE, b"\x0a\x02\x08"), "does not decode"),
    # A track descriptor whose name is a varint, not bytes.
    ("l3_standalone", rewrite(KTRACE, b"\x0a\x05\xe2\x03\x02\x10\x01"), "does not decode"),
    # A packet field that is a varint, not a message.
    ("l3_standalone", rewrite(KTRACE, b"\x08\x01"), "does not decode"),
    ("l3_standalone", lambda run, b: b["pipeline"]["ktrace"]["ranks"][0].update(trace="artifacts/k.json"),
     "pipeline.ktrace.ranks[0].trace: artifacts/k.json is not a .pftrace.gz"),
    ("l3_standalone", lambda run, b: b["pipeline"].update(ktrace=[KTRACE]),
     "pipeline.ktrace: a list, expected the object {mode,"),
    ("l3_standalone", lambda run, b: b["pipeline"]["ktrace"].update(mode="full"), "pipeline.ktrace.mode: 'full'"),
    ("l3_standalone", lambda run, b: b["pipeline"]["ktrace"].update(ranks=[]), "pipeline.ktrace.ranks: []"),
    ("l3_standalone", lambda run, b: b["pipeline"]["ktrace"]["ranks"][0].update(ordinals=[0]),
     "pipeline.ktrace.ranks[0].launches: 2, expected the length of ordinals [0]"),
    ("l3_standalone", lambda run, b: b["pipeline"]["ktrace"]["ranks"][0].update(ordinals=[0, 1, 2], launches=3),
     "pipeline.ktrace.ranks[0].trace: artifacts/ktrace/rank0.pftrace.gz holds 2 launch tracks, launches says 3"),
    ("l3_standalone", lambda run, b: b["run"]["perturbation"].update(traced_ratio=None),
     "run.perturbation.traced_ratio: None, expected a number"),
    ("l3_ktrace", lambda run, b: b["run"]["perturbation"]["runs"]["T"].update(step_ms=None),
     "run.perturbation.runs.T.step_ms: None, expected a number in situ"),
    ("l3_ktrace", lambda run, b: b["run"].update(consistency=None), "run.consistency: null"),
    ("l3_ktrace", lambda run, b: b["pipeline"]["ktrace"]["phases"][0].pop("class"),
     "pipeline.ktrace.phases[0].class: None"),
    ("l3_ktrace", lambda run, b: b["directions"][0].pop("risks"),
     "directions[0]: missing risks; a panorama run's directions carry the proposal fields"),
    ("l3_ktrace", lambda run, b: b["directions"][0].update(status="done"), "directions[0].status: 'done'"),
]


@pytest.mark.parametrize("case, edit, expected", BROKEN)
def test_broken_run_fails_with_one_line(tmp_path, case, edit, expected):
    layer, run, block = make(tmp_path, case)
    edit(run, block)
    write_findings(run, block)
    code, lines = accept(layer, run)
    assert code == 1 and len(lines) == 1 and expected in lines[0], lines


def test_l2_handoff_may_leave_grid_block_registers_and_lds_null(tmp_path):
    # Kineto records none of them on a graph replay; L3 fills them later.
    layer, run, block = make(tmp_path, "l2")
    block["l3_handoff"].update(grid=None, block=None, registers=None, lds_bytes=None)
    write_findings(run, block)
    assert accept(layer, run) == (0, [])


def test_symlinked_inputs_fails_with_one_line(tmp_path):
    layer, run, block = make(tmp_path, "l2")
    (run / "inputs").rename(tmp_path / "inputs")
    (run / "inputs").symlink_to(tmp_path / "inputs")
    assert accept(layer, run) == (0, [])
    write(run / TRACE.format(2), {})
    assert accept(layer, run) == (1, ["inputs/inst/rank_2: rank directory has no ranks entry"])


def test_missing_findings_or_wrong_layer_fails(tmp_path):
    _, run, _ = make(tmp_path, "l1")
    assert accept("l2", run) == (1, ["layer: 'l1', expected 'l2'"])
    (run / "findings.md").unlink()
    code, lines = accept("l1", run)
    assert code == 1 and lines == [f"{run / 'findings.md'}: No such file or directory"]


def generate(tmp_path, dirs, lang="zh"):
    out = tmp_path / "overview-x"
    assert overview.main(["--lang", lang, "--out", str(out), *map(str, dirs)]) == 0
    return out


def accept_overview(out):
    """`python3 tools/accept.py overview <out>` from the repository root."""
    proc = subprocess.run([sys.executable, "tools/accept.py", "overview", str(out)],
                          capture_output=True, text=True, cwd=ACCEPT.parents[1])
    return proc.returncode, proc.stdout.splitlines()


def all_runs(runs):
    return [runs["l1"][0], *runs["l2"], runs["l3"][0]]


def test_good_overview_passes(overview_runs, tmp_path):
    assert accept_overview(generate(tmp_path, all_runs(overview_runs))) == (0, [])


def page_edit(old, new):
    def edit(out, runs):
        page = out / "overview.html"
        html = page.read_text()
        assert old in html
        page.write_text(html.replace(old, new, 1))
    return edit


def in_svg(markup):
    return page_edit("</svg>", f"{markup}</svg>")


LOADS = "overview.html: may load a resource: "
BROKEN_PAGES = [
    (lambda out, runs: (runs["l2"][1] / "findings.md").unlink(),
     "inputs.json: run ../atomprof_runs/l2-b: No such file or directory"),
    (page_edit('data-run="../atomprof_runs/l2-b"', 'data-run="../atomprof_runs/l2-c"'),
     'sections: missing <section data-run="../atomprof_runs/l2-b" data-layer="l2">'),
    (page_edit('data-result="partial"', 'data-result="one"'),
     "same analysis: #same-analysis data-result ['one'], sentence ['result_partial'], recomputed 'partial'"),
    (page_edit(f'data-t="result_partial">{overview.STRINGS["result_partial"]["zh"]}<',
               f'data-t="result_one">{overview.STRINGS["result_one"]["zh"]}<'),
     "same analysis: #same-analysis data-result ['partial'], sentence ['result_one'], recomputed 'partial'"),
    (page_edit('<html lang="zh"', '<html lang="en"'), "language: <html lang> 'en', inputs.json lang 'zh'"),
    (page_edit('data-t="summary">摘要<', 'data-t="summary">Summary<'),
     "language: not the 'zh' string: data-t 'summary' reads 'Summary'"),
    (page_edit('data-t="summary">摘要<', 'data-t="summary">摘要<code>x</code><'),
     "language: not the 'zh' string: data-t 'summary' reads '摘要<code>'"),
    (page_edit('data-t="summary">摘要<', 'data-t="summary">摘要</b>Summary<'),
     "language: not the 'zh' string: data-t 'summary' reads '摘要</b>'"),
    (page_edit("</html>", '</html><p data-t="summary">Summary'),
     "language: not the 'zh' string: data-t 'summary' reads 'Summary\\n'"),
    (in_svg('<image href="https://example.com/a.png"></image>'),
     LOADS + "<image>, <image href='https://example.com/a.png'>"),
    (page_edit("</style>", 'body{background:image-set("https://example.com/a.png" 1x)}</style>'),
     LOADS + "<style> holds '\"()/'"),
    (page_edit("</html>", "</html><style>body{background:url(https://example.com/a.png)}"),
     LOADS + "unparsed at end of file 'body{background:url(https://example.com/'"),
    (page_edit("</html>", "</html><!--><style>body{background:url(https://example.com/a.png)}"),
     LOADS + "'<!--><style>body{background:url(https://', unparsed at end of file 'body{background:url(https://example.com/'"),
    *((in_svg(f'<rect {attr}="url(https://example.com/a.svg#x)"></rect>'),
       LOADS + f"<rect {attr}='url(https://example.com/a.svg#x)'>")
      for attr in ("fill", "stroke", "style", "filter", "mask", "clip-path", "transform")),
    *((page_edit("<h1", f'<a href="{href}">x</a><h1'), LOADS + f"<a href='{href}'>")
      for href in ("https://example.com/", "/etc/passwd", "//example.com/x", "javascript:x")),
    (in_svg('<circle href="../x"></circle>'), LOADS + "<circle href='../x'>"),
    *((page_edit("</h1>", f"</h1>{markup}"), LOADS + refused) for markup, refused in [
        ("<style/>body{background:url(https://example.com/a.png)}</style>", "<style/>"),
        ("<!--><img src=https://example.com/a.png><!-- -->",
         "'<!--><img src=https://example.com/a.png>', <img>, <img src='https://example.com/a.png'>, '<!-- '"),
        ("<!---><img src=https://example.com/a.png>",
         "'<!---><img src=https://example.com/a.png', <img>, <img src='https://example.com/a.png'>"),
        ("<![CDATA[><img src=https://example.com/a.png>]]>", "'<![CDATA[><img src=https://example.com/a'"),
        ('<?xml-stylesheet href="https://example.com/a.css"?>', "'<?xml-stylesheet href=\"https://example.c'"),
        ('<!DOCTYPE html SYSTEM "https://example.com/a.dtd">', "'<!DOCTYPE html SYSTEM \"https://example.c'"),
        ("<style></ style>{}body{background:url(https://example.com/a.png)}</style>",
         "'</ style>{}body{background:url(https://e', <style> holds '()/'"),
        ("<![foo[ x ]]>", "'<![foo[ x ]]>'"),
        ("<<![![foo[ x ]]>", "'<![![foo[ x ]]>'")]),
]


@pytest.mark.parametrize("edit, expected", BROKEN_PAGES)
def test_broken_overview_fails_with_one_line(overview_runs, tmp_path, edit, expected):
    out = generate(tmp_path, all_runs(overview_runs))
    edit(out, overview_runs)
    assert accept_overview(out) == (1, [expected])


def test_overview_naming_a_sysprof_run_fails_with_one_line(overview_runs, tmp_path):
    out = generate(tmp_path, all_runs(overview_runs))
    (overview_runs["l2"][1] / "findings.md").write_text('```json\n{"layer": "sysprof"}\n```\n')
    code, lines = accept_overview(out)
    assert code == 1 and len(lines) == 1, lines
    assert lines[0].startswith("inputs.json: run ../atomprof_runs/l2-b: ")
    assert lines[0].endswith("layer: expected one of ['l1', 'l2', 'l3']")


def test_overview_whose_l3_copy_holds_no_block_fails_with_one_line(overview_runs, tmp_path):
    l1, l3 = overview_runs["l1"][0], overview_runs["l3"][0]
    out = generate(tmp_path, [l1, l3])
    (l3 / "inputs" / "l2_findings.md").write_text("no block\n")
    code, lines = accept_overview(out)
    assert code == 1 and len(lines) == 1 and lines[0].startswith("same analysis: cannot recompute: ")

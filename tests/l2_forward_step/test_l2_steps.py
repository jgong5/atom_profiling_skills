import gzip
import json
import subprocess
import sys
from pathlib import Path

import pytest

import l2_steps

SCRIPT = Path(l2_steps.__file__)
LABELS = ["prefill[bs=2 tok=512 ctx=[256, 256]]", "decode[bs=2 tok=2 p=0 d=2]",
          "eager_decode[bs=2 tok=2 ctx=[257, 257]]", "dummy_decode[bs=1 tok=1 p=0 d=1]"]
GEMM = {"grid": [304, 1, 1], "block": [256, 1, 1],
        "registers per thread": 128, "shared memory": 65536}


def write_trace(path, steps, shapes=False, extra=()):
    """A kineto trace with one CPU label, its GPU annotation and its kernels per step.

    `steps` holds (label, [(kernel name, duration us, args)...]); kernels run
    back to back from the window start, 100 us apart, and the window ends
    100 us after the last kernel.
    """
    events, t = list(extra), 1_000_000.0
    for ext, (label, kernels) in enumerate(steps, start=1):
        start = t
        events.append({"ph": "X", "cat": "user_annotation", "name": label, "pid": 1, "tid": 1,
                       "ts": start - 50, "dur": 10, "args": {"External id": ext}})
        events.append({"ph": "X", "cat": "cpu_op", "name": "aten::mm", "pid": 1, "tid": 1,
                       "ts": start - 40, "dur": 5,
                       "args": {"External id": 1000 + ext, **({"Input Dims": [[2, 8]]} if shapes else {})}})
        for name, dur, args in kernels:
            t += 100
            events.append({"ph": "X", "cat": "kernel", "name": name, "pid": 0, "tid": 0,
                           "ts": t, "dur": dur, "args": {"stream": 0, **args}})
            t += dur
        t += 100
        events.append({"ph": "X", "cat": "gpu_user_annotation", "name": label, "pid": 0, "tid": 0,
                       "ts": start, "dur": t - start, "args": {"External id": ext}})
        t += 5000
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump({"traceEvents": events}, f)
    return str(path)


def step(label, compute_us, collective_us):
    # The collective carries no grid or block, as ROCm kineto records a graph replay.
    return label, [("Cijk_gemm_bf16", compute_us, GEMM),
                   ("ncclDevKernel_Generic_32(ncclDevKernelArgsStorage<5120ul>)", collective_us,
                    {})]


@pytest.fixture
def two_ranks(tmp_path):
    # Rank 1 computes 3 ms longer per step; rank 0 waits 3 ms longer in the
    # collective for it, as a real all-reduce would.
    r0 = write_trace(tmp_path / "rank_0" / "m_ts_1.pt.trace.json.gz",
                     [step(label, 5000, 7000) for label in LABELS], shapes=True)
    r1 = write_trace(tmp_path / "rank_1" / "m_ts_2.pt.trace.json.gz",
                     [step(label, 8000, 4000) for label in LABELS])
    return r0, r1


def run(*args):
    out = subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_pre_collective_wait_is_the_excess_over_the_fastest_rank(two_ranks):
    out = run(*two_ranks)
    rows = {row["rank"]: row for row in out["rank_steps"]}
    assert rows["rank_0"]["wait_ms"] == [3.0] * 4
    assert rows["rank_1"]["wait_ms"] == [0.0] * 4
    assert rows["rank_0"]["compute_ms"] == [5.0] * 4
    assert rows["rank_1"]["collective_ms"] == [4.0] * 4
    assert rows["rank_0"]["step_ms"] == [12.3] * 4
    assert rows["rank_0"]["steps"] == LABELS
    assert [r["straggler"] for r in out["rank_steps"]] == [False, False]
    assert out["ranks"] == [{"rank": "rank_0", "trace": two_ranks[0]},
                            {"rank": "rank_1", "trace": two_ranks[1]}]


def test_steps_count_eager_and_dummy_labels_and_nothing_else(tmp_path):
    other = ["propose_draft[bs=2]", "ATOM::forward tokens=2", "xdecode[bs=1]", "prefill"]
    trace = write_trace(tmp_path / "rank_0" / "t.pt.trace.json.gz",
                        [step(label, 100, 100) for label in LABELS + other])
    row = run(trace)["rank_steps"][0]
    assert row["steps"] == LABELS
    assert row["dummy_share"] == 0.25


def test_straggler_is_over_ten_percent_above_the_median(tmp_path):
    traces = [write_trace(tmp_path / f"rank_{r}" / "t.pt.trace.json.gz",
                          [step(LABELS[1], c, 1000)]) for r, c in enumerate([4000, 4000, 5000])]
    assert [r["straggler"] for r in run(*traces)["rank_steps"]] == [False, False, True]


def test_input_dims_reports_whether_shapes_were_recorded(two_ranks, tmp_path):
    assert run(*two_ranks)["input_dims"] is True
    assert run(two_ranks[1])["input_dims"] is False


def test_breakdown_top_kernels_categories_and_verdict(two_ranks):
    out = run(*two_ranks, "--breakdown", "rank_1")
    b = out["breakdown"]
    assert b["rank"] == "rank_1" and b["steps"] == 3  # the dummy step is left out
    assert b["categories"] == {"gemm": 24.0, "collective": 12.0}
    gemm = b["top_kernels"][0]
    assert gemm == {"name": "Cijk_gemm_bf16", "grid": [304, 1, 1], "block": [256, 1, 1],
                    "registers": 128, "shared_memory": 65536, "calls": 3,
                    "step_regime": LABELS[0], "total_ms": 24.0, "per_call_ms": 8.0,
                    "time_share": round(24 / 36.9, 4)}
    nccl = b["top_kernels"][1]
    assert [nccl[k] for k in ("grid", "block", "registers", "shared_memory")] == [None] * 4
    assert nccl["per_call_ms"] == 4.0
    assert b["overlap_ms"] == 0.0
    assert b["launch_gap_share"] == round(0.9 / 36.9, 4)
    assert b["graph_mode"] == "mixed"
    assert out["kernel_verdict"] == "few kernels"


def test_breakdown_kind_graph_mode_and_gap_verdict(tmp_path):
    # Many short kernels with 100 us gaps between them: launch-bound.
    kernels = [(f"k{i}_elementwise", 50, {"grid": [1, 1, 1], "block": [64, 1, 1]}) for i in range(20)]
    trace = write_trace(tmp_path / "rank_0" / "t.pt.trace.json.gz",
                        [(LABELS[1], kernels), (LABELS[2], kernels)])
    out = run(trace, "--breakdown", "rank_0", "--kind", "decode")
    assert out["breakdown"]["steps"] == 1
    assert out["breakdown"]["graph_mode"] == "graph"
    assert out["breakdown"]["categories"] == {"norm_elementwise": 1.0}
    assert out["kernel_verdict"] == "between kernels"
    assert run(trace, "--breakdown", "rank_0", "--kind", "eager_decode")["breakdown"]["graph_mode"] == "eager"


def test_overlap_counts_compute_running_under_a_collective(tmp_path):
    trace = write_trace(tmp_path / "rank_0" / "t.pt.trace.json.gz", [step(LABELS[0], 1000, 1000)])
    data = json.loads(gzip.open(trace, "rt").read())
    gemm = next(e for e in data["traceEvents"] if e["name"] == "Cijk_gemm_bf16")
    gemm["dur"] = 2000  # now runs 900 us into the collective that starts 1200 us in
    with gzip.open(trace, "wt") as f:
        json.dump(data, f)
    assert run(trace, "--breakdown", "rank_0")["breakdown"]["overlap_ms"] == 0.9


def test_category_patterns():
    assert l2_steps.category("cross_device_reduce_1stage<bf16>") == "collective"
    assert l2_steps.category("fused_moe_kernel") == "moe"
    assert l2_steps.category("mla_decode_fwd") == "attention"
    assert l2_steps.category("rmsnorm2d_fwd") == "norm_elementwise"
    assert l2_steps.category("_copy_tiles_kernel") == "copy"
    assert l2_steps.category("mystery") == "other"


def test_output_fits_the_l2_handoff_block(two_ranks):
    import atomprof
    out = run(*two_ranks, "--breakdown", "rank_1")
    nccl = out["breakdown"]["top_kernels"][1]
    handoff = {"kernel": nccl["name"], "grid": nccl["grid"], "block": nccl["block"],
               "registers": nccl["registers"], "lds_bytes": nccl["shared_memory"],
               "time_share": nccl["time_share"], "shapes": None, "shapes_source": "derived",
               "step_regime": nccl["step_regime"], "tp": 2, "dcp": 1, "family": "nccl",
               "server_env": None}
    problems = []
    for key, value in [("rank_steps", out["rank_steps"]), ("breakdown", out["breakdown"]),
                       ("l3_handoff", handoff)]:
        atomprof._check(value, atomprof.REQUIRED["l2"][key], key, problems)
    assert problems == []


SAMPLER = "topk_per_row_argmax_fold0"


def add_kernels(trace, kernels):
    """Append (name, start offset us after the i-th GPU window's end, duration us, args)
    kernels, one per step in window order; a None offset starts it before every window."""
    data = json.loads(gzip.open(trace, "rt").read())
    windows = sorted((e for e in data["traceEvents"] if e["cat"] == "gpu_user_annotation"),
                     key=lambda e: e["ts"])
    for i, (name, offset, dur, args) in enumerate(kernels):
        ts = windows[0]["ts"] - 1000 if offset is None else windows[i]["ts"] + windows[i]["dur"] + offset
        data["traceEvents"].append({"ph": "X", "cat": "kernel", "name": name, "pid": 0, "tid": 0,
                                    "ts": ts, "dur": dur, "args": {"stream": 0, **args}})
    with gzip.open(trace, "wt") as f:
        json.dump(data, f)


def test_named_kernel_after_a_window_counts_in_that_step_and_kind_filters_after(tmp_path):
    second = "decode[bs=1 tok=1 p=0 d=1]"
    trace = write_trace(tmp_path / "rank_0" / "t.pt.trace.json.gz",
                        [step(LABELS[1], 1000, 1000), step(LABELS[0], 1000, 1000),
                         step(second, 1000, 1000)])
    plain = run(trace, "--breakdown", "rank_0", "--kind", "decode")
    # One sampler call after each window, outside it; the prefill's must not
    # land in the decode before it, nor the one before every window anywhere.
    add_kernels(trace, [(SAMPLER, 1000, 100, {"grid": [2, 1, 1], "block": [1024, 1, 1]}),
                        (SAMPLER, 1000, 900, {"grid": [512, 1, 1], "block": [1024, 1, 1]}),
                        (SAMPLER, 1000, 200, {"grid": [4, 1, 1], "block": [1024, 1, 1]})])
    add_kernels(trace, [(SAMPLER, None, 700, {"grid": [2, 1, 1], "block": [1024, 1, 1]})])
    out = run(trace, "--breakdown", "rank_0", "--kind", "decode",
              "--kernel", SAMPLER, "--kernel", "never_ran")
    named = out["breakdown"].pop("named")
    assert out == plain  # the window's kernels, and so everything else, are unchanged
    assert named == {
        SAMPLER: [{"name": SAMPLER, "grid": [4, 1, 1], "block": [1024, 1, 1], "registers": None,
                   "shared_memory": None, "calls": 1, "step_regime": second, "total_ms": 0.2,
                   "per_call_ms": 0.2, "time_share": round(200 / 4600, 4)},
                  {"name": SAMPLER, "grid": [2, 1, 1], "block": [1024, 1, 1], "registers": None,
                   "shared_memory": None, "calls": 1, "step_regime": LABELS[1], "total_ms": 0.1,
                   "per_call_ms": 0.1, "time_share": round(100 / 4600, 4)}],
        "never_ran": []}
    prefill = run(trace, "--breakdown", "rank_0", "--kind", "prefill", "--kernel", SAMPLER)
    assert [(g["grid"], g["calls"]) for g in prefill["breakdown"]["named"][SAMPLER]] == [([512, 1, 1], 1)]


def test_named_needs_breakdown_and_is_absent_without_kernel(two_ranks):
    out = subprocess.run([sys.executable, str(SCRIPT), *two_ranks, "--kernel", SAMPLER],
                         capture_output=True, text=True)
    assert out.returncode == 2 and "--kernel needs --breakdown" in out.stderr
    assert "named" not in run(*two_ranks, "--breakdown", "rank_1")["breakdown"]

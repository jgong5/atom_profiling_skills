import copy
import json
import re
import time

import pytest

from atomprof import atom_root, clock_offset, fetch, findings_block, read_findings, redact_env

VIEWER = [{"path": "artifacts/x.json.gz", "open_with": "Perfetto UI"}]
WINDOW = [{"kind": "window", "start_us": 1.0, "end_us": 2.0, "what": "torch profiler"}]

GOOD = {
    "l1": {
        "layer": "l1",
        "inputs": ["inputs/profile_export.jsonl"],
        "e2e": {
            "ttft_split_ms": {"routing": None, "prefill_queue": 3.0, "prefill_forward": 40.0,
                              "kv_transfer_wait": None, "first_decode": None},
            "itl_vs_batch": [{"batch": 8, "itl_ms": 12.0}],
            "throughput": {"output_tok_s": 900.0},
            "failures": {"kv_transfer": None, "cancelled": 0, "empty_replies": 0},
        },
        "anomalies": [{"start_us": 1.7e15, "end_us": 1.7e15 + 5e6, "role": "standalone",
                       "instance": "127.0.0.1:8000", "series": "api_ttft", "regime": "bs 64"}],
        "forward_verdict": {"verdict": "inside", "itl_forward_share": 0.8,
                            "ttft_forward_share": 0.6, "ttft_queue_share": 0.1},
        "clock_offsets": [{"host": "node-39", "offset_us": 0.0, "uncertainty_us": 0.0,
                           "method": "local"}],
        "intrusions": [],
        "timeline": "artifacts/l1_timeline.json.gz",
        "l2_handoff": {"role": "standalone", "instance": "127.0.0.1:8000",
                       "suggested_window_s": 4, "step_regime": "decode",
                       "baseline_forward_ms": 11.5},
        "viewers": VIEWER,
    },
    "l2": {
        "layer": "l2",
        "capture": {"instance": "127.0.0.1:8000", "host": "node-39", "window": {"seconds": 4},
                    "polluted_interval": [1.0, 2.0], "server_profiler_flags": {},
                    "server_pid": 1234, "server_env": {"HF_TOKEN": "<redacted>"},
                    "inflation": 1.02, "l1_baseline_forward_ms": 11.5},
        "ranks": [{"rank": 0, "trace": "inputs/i/rank_0/a_ts_1.pt.trace.json.gz"}],
        "rank_steps": [{"rank": 0, "steps": 40, "step_ms": 11.0, "compute_ms": 9.0,
                        "collective_ms": 1.5, "wait_ms": 0.2, "straggler": False,
                        "dummy_share": None}],
        "breakdown": {"rank": 0, "categories": {"GEMM": 6.0}, "top_kernels": [],
                      "overlap_ms": 0.1, "graph_mode": "graph", "launch_gap_share": 0.05},
        "kernel_verdict": "few kernels",
        "l3_handoff": {"kernel": "_moe_gemm_a16w4", "grid": [64, 1, 1], "block": [256, 1, 1],
                       "registers": 128, "lds_bytes": 65536, "time_share": 0.3,
                       "shapes": {"M": 8}, "shapes_source": "derived",
                       "step_regime": "decode[bs=8]", "tp": 4, "dcp": 1, "family": "moe",
                       "server_env": {}},
        "intrusions": WINDOW,
        "viewers": VIEWER,
    },
    "l3": {
        "layer": "l3",
        "run": {"venue": "standalone", "command": "python3 test_layernorm.py",
                "tool_flags": {}, "arch": "gfx942", "consistency": None, "perturbation": None},
        "pipeline": {"ktrace": ["artifacts/a.pftrace.gz"]},
        "verdict": {"class": "memory", "evidence": ["roofline", "stalls"]},
        "directions": [{"text": "fuse the load", "confidence": "low"}],
        "intrusions": [],
        "viewers": VIEWER,
    },
}
GOOD["l1_host"] = {**copy.deepcopy(GOOD["l1"]), "host": {
    "spans": True, "clocks": [{"host": "b", "start_us": None, "end_us": None, "uncertainty_us": None,
                               "method": "not measured: b not reachable"}],
    "trace": "artifacts/l1_timeline.pftrace.gz", "card": "artifacts/host/card.md",
    "verdict": {"path": "artifacts/host/verdict.md", "gpu_bound": "no", "binding_role": "decode", "failing": ["D6"]},
    "roles": ["engine"], "tp_state": "armed (/atom/utils/tracepoints.py)", "records_lost": 0,
    "missing": [{"input": "stacks D0", "status": "not measured: no stack samples (austin not configured)"}],
    "l2_target": None}}


def test_atom_root_is_the_checkout_import_atom_loads():
    root = atom_root()
    assert (root / "atom" / "__init__.py").is_file()
    assert (root / ".github" / "scripts" / "aiperf_to_chrome_trace.py").is_file()


def test_fetch_copies_local_file_and_directory(tmp_path):
    src = tmp_path / "src"
    (src / "rank_0").mkdir(parents=True)
    (src / "rank_0" / "t.json.gz").write_bytes(b"trace")
    (src / "export.jsonl").write_text("{}\n")
    run_dir = tmp_path / "run"

    got = fetch([str(src / "export.jsonl"), f"{src}/rank_0/"], run_dir)

    inputs = run_dir.resolve() / "inputs"
    assert got == [inputs / "export.jsonl", inputs / "rank_0"]
    assert (inputs / "export.jsonl").read_text() == "{}\n"
    assert (inputs / "rank_0" / "t.json.gz").read_bytes() == b"trace"


def test_fetch_from_unreachable_host_lists_one_scp_per_file(tmp_path):
    srcs = ["user@nohost.invalid:/traces/a.json.gz", "nohost.invalid:/traces/rank_1"]
    with pytest.raises(RuntimeError) as err:
        fetch(srcs, tmp_path)
    dest = tmp_path.resolve() / "inputs" / "nohost.invalid"
    scp = [line.strip() for line in str(err.value).splitlines() if line.strip().startswith("scp ")]
    assert scp == [f"scp -r {s} {dest}/" for s in srcs]


def test_clock_offset_of_local_host_is_zero():
    for host in (None, "localhost"):
        row = clock_offset(host)
        assert (row["offset_us"], row["uncertainty_us"], row["method"]) == (0.0, 0.0, "local")


def test_clock_offset_of_unreachable_host_raises():
    with pytest.raises(RuntimeError, match="ssh nohost.invalid failed"):
        clock_offset("nohost.invalid")


def timed_clock_offset(host):
    """clock_offset(host), checking its uncertainty against the call's length:
    ten disjoint round trips lie inside the call, so half the smallest is at
    most a twentieth of it, however loaded the host."""
    t0 = time.time_ns()
    row = clock_offset(host)
    elapsed_us = (time.time_ns() - t0) / 1000
    assert 0 < row["uncertainty_us"] <= elapsed_us / 20
    return row


def test_clock_offset_skew_of_5_s_is_measured_and_warned(fake_ssh):
    fake_ssh(5_000_000_000)
    row = timed_clock_offset("decode-node")
    assert (row["host"], row["method"]) == ("decode-node", "ssh")
    assert abs(row["offset_us"] - 5_000_000) <= row["uncertainty_us"] + 1
    assert "over 1 ms" in row["warning"]


def test_clock_offset_skew_of_0_is_measured_unwarned(fake_ssh):
    fake_ssh(0)
    row = timed_clock_offset("decode-node")
    assert abs(row["offset_us"]) <= row["uncertainty_us"] + 1
    # a loaded host can stretch the round trip, and so the uncertainty, past 1 ms
    assert ("warning" in row) == (abs(row["offset_us"]) + row["uncertainty_us"] > 1000)


def test_fetch_over_ssh_lands_under_the_host(fake_ssh, tmp_path):
    fake_ssh(5_000_000_000)  # skew touches only the stamp loop, not rsync
    src = tmp_path / "remote"
    (src / "rank_0").mkdir(parents=True)
    (src / "rank_0" / "t.json.gz").write_bytes(b"trace")
    (src / "cmdline").write_bytes(b"python3\0-m\0atom\0")

    got = fetch([f"prefill-node:{src}/cmdline", f"user@prefill-node:{src}/rank_0/"],
                tmp_path / "run")

    host = (tmp_path / "run").resolve() / "inputs" / "prefill-node"
    assert got == [host / "cmdline", host / "rank_0"]
    assert (host / "cmdline").read_bytes() == b"python3\0-m\0atom\0"
    assert (host / "rank_0" / "t.json.gz").read_bytes() == b"trace"


def test_fetch_over_ssh_of_a_missing_path_lists_its_scp(fake_ssh, tmp_path):
    fake_ssh()
    src = f"prefill-node:{tmp_path}/no_such_trace.json.gz"
    with pytest.raises(RuntimeError) as err:
        fetch([src], tmp_path / "run")
    dest = (tmp_path / "run").resolve() / "inputs" / "prefill-node"
    assert f"scp -r {src} {dest}/" in str(err.value)


def test_redact_env_hides_secret_names_only():
    env = {"HF_TOKEN": "hf_x", "aws_secret_access_key": "s", "DB_PASSWORD": "p",
           "API_KEY": "k", "PATH": "/bin", "ATOM_USE_TRITON_MOE": "1"}
    out = redact_env(env)
    assert out == {"HF_TOKEN": "<redacted>", "aws_secret_access_key": "<redacted>",
                   "DB_PASSWORD": "<redacted>", "API_KEY": "<redacted>", "PATH": "/bin",
                   "ATOM_USE_TRITON_MOE": "1"}
    assert env["HF_TOKEN"] == "hf_x"


def _write(run_dir, *blocks):
    text = "# Findings\n\nProse.\n\n" + "".join(
        f"```json\n{b if isinstance(b, str) else json.dumps(b, indent=2)}\n```\n\n" for b in blocks)
    (run_dir / "findings.md").write_text(text)
    return run_dir


@pytest.mark.parametrize("layer", sorted(GOOD))
def test_read_findings_returns_the_last_block(tmp_path, layer):
    earlier = {"layer": "l1", "note": "an example block in the prose"}
    assert read_findings(_write(tmp_path, earlier, GOOD[layer])) == GOOD[layer]


def _guarded_l1():
    block = copy.deepcopy(GOOD["l1"])
    block["e2e"]["topology_guard"] = {"status": "not judged", "reason": "DP unsupported",
                                       "affected_servers": [{"server": "p", "data_parallel_size": 2}]}
    block["e2e"]["ttft_split_ms"] = {key: None for key in block["e2e"]["ttft_split_ms"]}
    block["forward_verdict"] = {"verdict": "not judged", "itl_forward_share": None,
                                "ttft_forward_share": None, "ttft_queue_share": None,
                                "reason": "DP unsupported"}
    block["l2_handoff"] = {}
    block["anomalies"] = []
    return block


def test_read_guarded_l1_findings(tmp_path):
    block = _guarded_l1()
    assert read_findings(_write(tmp_path, block)) == block


@pytest.mark.parametrize("change,message", [
    (lambda b: b["e2e"].pop("topology_guard"), "forward_verdict.verdict"),
    (lambda b: b["e2e"]["topology_guard"].update(affected_servers=[]), "requires a reason"),
    (lambda b: b["l2_handoff"].update(role="prefill"), "l2_handoff: must be empty"),
    (lambda b: b["forward_verdict"].update(itl_forward_share=1.4), "forward_verdict.itl_forward_share"),
    (lambda b: b["e2e"]["ttft_split_ms"].update(prefill_forward=1.4), "ttft_split_ms: must have null"),
    (lambda b: b["e2e"].update(ttft_split_ms=[1.4]), "ttft_split_ms: expected an object"),
])
def test_guarded_findings_reject_derived_or_unexplained_values(tmp_path, change, message):
    block = _guarded_l1()
    change(block)
    with pytest.raises(ValueError, match=message):
        read_findings(_write(tmp_path, block))


def _broken(layer, edit):
    block = copy.deepcopy(GOOD[layer])
    edit(block)
    return block


@pytest.mark.parametrize("block, lines", [
    (_broken("l1", lambda b: b["e2e"]["ttft_split_ms"].pop("routing")),
     ["e2e.ttft_split_ms.routing: missing"]),
    (_broken("l1", lambda b: b["e2e"].pop("failures")), ["e2e.failures: missing"]),
    (_broken("l1", lambda b: b["e2e"]["failures"].update(cancelled="15")),
     ["e2e.failures.cancelled: str, expected int or null"]),
    (_broken("l1", lambda b: b["forward_verdict"].update(verdict="maybe")),
     ["forward_verdict.verdict: 'maybe' is not one of ['inside', 'outside']"]),
    (_broken("l1", lambda b: b.update(timeline=None, viewers={})),
     ["timeline: NoneType, expected str", "viewers: expected a list"]),
    (_broken("l2", lambda b: b["intrusions"][0].update(kind="peek")),
     ["intrusions[0].kind: 'peek' is not one of ['collection', 'download', 'install', 'window']"]),
    (_broken("l2", lambda b: b["capture"].pop("host")), ["capture.host: missing"]),
    (_broken("l2", lambda b: b["capture"].update(polluted_interval="1-2")),
     ["capture.polluted_interval: str, expected list or null"]),
    (_broken("l3", lambda b: b["directions"].append({"text": "x"})),
     ["directions[1].confidence: missing"]),
    (_broken("l1_host", lambda b: (b["host"].pop("spans"), b["host"].update(records_lost="0"))),
     ["host.spans: missing", "host.records_lost: str, expected int or null"]),
    (_broken("l1_host", lambda b: b["host"]["clocks"][0].update(start_us="0")),
     ["host.clocks[0].start_us: str, expected int or float or null"]),
    (_broken("l2", lambda b: b["intrusions"][0].update(kind="launch")),
     ["intrusions[0].kind: 'launch' is not one of ['collection', 'download', 'install', 'window']"]),
])
def test_read_findings_reports_each_bad_key(tmp_path, block, lines):
    with pytest.raises(ValueError) as err:
        read_findings(_write(tmp_path, block))
    assert str(err.value).splitlines() == lines


@pytest.mark.parametrize("blocks, message", [
    ((), "no fenced json block"),
    ((GOOD["l1"], "{not json"), "last json block does not parse"),
    (({"layer": "l4"},), "layer: expected one of ['l1', 'l2', 'l3']"),
    (({"layer": ["l1"]},), "layer: expected one of ['l1', 'l2', 'l3']"),
])
def test_read_findings_rejects_a_missing_or_unreadable_block(tmp_path, blocks, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        read_findings(_write(tmp_path, *blocks) / "findings.md")


def test_findings_block_returns_a_block_read_findings_rejects(tmp_path):
    # Runs written before a key was added to REQUIRED, such as e2e.failures.
    block = _broken("l1", lambda b: b["e2e"].pop("failures"))
    _write(tmp_path, block)
    assert findings_block(tmp_path) == block
    with pytest.raises(ValueError, match=re.escape("e2e.failures: missing")):
        read_findings(tmp_path)


@pytest.mark.parametrize("blocks, message", [
    ((), "no fenced json block"),
    (({"layer": "l1"}, "[1, 2]"), "layer: expected one of ['l1', 'l2', 'l3']"),
])
def test_findings_block_rejects_a_block_without_a_layer(tmp_path, blocks, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        findings_block(_write(tmp_path, *blocks))


def test_findings_block_takes_only_the_layers_asked_for(tmp_path):
    _write(tmp_path, GOOD["l3"])
    assert findings_block(tmp_path) == GOOD["l3"]
    with pytest.raises(ValueError, match=re.escape("layer: expected one of ['l1', 'l2']")):
        findings_block(tmp_path, ("l1", "l2"))

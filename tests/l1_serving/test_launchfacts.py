# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""launchfacts, the one parser of a server's argv: a case per parser it replaced, and its callers on the synthetic
skill run's server argv (host_fixture)."""

import json

import pytest

import host_fixture as sf
import hostview  # noqa: F401 - puts runtime/ on sys.path
import launchfacts as lf
from hostview import decode_index

PD = '{"kv_connector": "mooncake", "kv_role": "kv_producer"}'


def test_the_agents_option_and_flag_cases():
    argv = ["python3", "-m", "atom.entrypoints.openai_server", "--port", "8000", "--server_port=9000",
            "--tensor_parallel_size", "4", "--kv-transfer-config", PD, "--enable_dp_attention"]
    assert lf.option(argv, ("--port",)) == "8000" and lf.option(argv, ("--server-port",)) == "9000"
    assert lf.option(argv, ("-tp", "--tensor-parallel-size")) == "4"
    assert lf.option(argv, ("--kv-transfer-config",)) == PD
    assert lf.option(argv, ("--prometheus-port",)) is None  # absent: the agent's default applies
    assert lf.option(argv, ("--enable-dp-attention",)) == ""  # has_flag: present with no value
    assert lf.option(["--port", "1", "--port=2"], ("--port",)) == "2"  # the last one wins


@pytest.mark.parametrize("argv,n", [
    (["-tp", "4", "-dp", "2"], 8), (["-tp", "4", "-dp", "2", "--enable-dp-attention"], 4),
    (["--tensor-parallel-size=2", "--pipeline_parallel_size", "4"], 8), ([], 1)])
def test_gpus_per_server_follow_the_argv_rule(argv, n):
    assert lf.server_gpus(argv) == n


def test_a_bad_parallel_size_raises():
    with pytest.raises(ValueError):
        lf.server_gpus(["-tp", "two"])


def test_flags_map_a_command_line():
    assert lf.flags(["x", "--a=1", "--b", "2", "--c", "-tp", "8", "--n", "-1", "y", "--e="]) == {
        "argv[0]": "x", "--a": "1", "--b": "2", "--c": "on", "-tp": "8", "--n": "-1", "argv[1]": "y", "--e": ""}


def test_a_flag_before_another_flag_has_no_value():
    argv = ["--enforce-eager", "-tp", "2", "--max_num_seqs=64", "--cudagraph-capture-sizes", "[1,2,4]"]
    assert lf.option(argv, ("--enforce-eager",)) == "" and lf.option(argv, ("-tp",)) == "2"
    assert lf.flags(argv)["--enforce-eager"] == "on" and lf.flags(argv)["--max-num-seqs"] == "64"
    assert lf.resolve(argv)["cudagraph_capture_sizes"]["value"] == [1, 2, 4]


def test_the_token_budget_cases():
    def budget(argv):
        return lf.parse("max_num_batched_tokens", lf.option(argv, ("--max-num-batched-tokens",)))

    assert budget(["--max-num-batched-tokens", "8192"]) == 8192
    assert budget(["--max-num-batched-tokens=4096", "--max_num_batched_tokens", "8192"]) == 8192
    assert budget(["--max-num-batched-tokens", "lots"]) is None and budget([]) is None


@pytest.mark.parametrize("key,flag", [(k, f"--{f}") for k, f in decode_index.CONFIG if f"--{f}" in lf.SHORT])
def test_a_decode_config_key_reads_either_spelling(key, flag):
    assert decode_index.config_from_argv([lf.SHORT[flag], "3"])[key] == "3"
    assert decode_index.config_from_argv([flag, "3"])[key] == "3"


def test_the_fixture_decodes_share_one_config(tmp_path):
    run = sf.build(tmp_path / "runs")
    # decode0 says '-tp 2', decode1 '--tensor-parallel-size=2'
    cfgs = [decode_index.decode_config(str(run), n) for n in ("D0-a", "D1-c")]
    assert cfgs[0]["tp"] == cfgs[1]["tp"] == "2"
    assert not any(str(v).startswith("mixed") for v in decode_index._common(cfgs).values())


def test_callers_read_the_fixture_server_argv(tmp_path):
    from hostview import compare, decode_index, stagefit

    run = sf.build(tmp_path / "runs")
    # decode0 says '--model /models/demo -tp 2', decode1 '--model=/models/demo': one model, -tp not part of it
    cfgs = [decode_index.decode_config(str(run), n) for n in ("D0-a", "D1-c")]
    assert decode_index._common(cfgs)["model"] == "/models/demo"
    assert cfgs[1]["tp"] == "2" and cfgs[0]["seats"] == decode_index.DEFAULTS["seats"]
    prefill = json.loads((run / "launch" / "prefill.json").read_text())["argv"]
    assert compare.flags(prefill)["--kv-transfer-config"] == PD and compare.flags(prefill)["-pp"] == "2"
    assert stagefit.token_budget(str(run))[0] == lf.FALLBACK["max_num_batched_tokens"]


def test_the_verdict_reads_a_kit_runs_launch_facts(kit_run):
    from hostview import verdict

    class TP:
        def query(self, sql):
            return []

    v = verdict.Verdict(run=str(kit_run[0]), point="", binding_role="", binding_why="", gpu_bound="", first_fail=None)
    v.schema, v.nodes = "kit", ["P-a", "D0-b"]
    verdict._read_launch(TP(), v)
    assert v.launch["P-a"]["gpus"] == 2 and v.launch["D0-b"]["gpus"] == 2  # -tp 1 -pp 2; -tp 2
    assert v.launch["D0-b"]["facts"]["max_num_seqs"] == {"value": 64, "source": "launch argv (d0/env.txt) --max-num-seqs"}

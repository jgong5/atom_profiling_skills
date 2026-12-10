# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""runsrc: the KitRun source over the synthetic kit run, and the engine-log clock."""

import io

import pytest

import kitrun_fixture as kf
import trace_canon


def _kit(run):
    from hostview.runsrc import KitRun

    return KitRun(run)


def test_kit_run_serves_every_protocol_method():
    from hostview.runsrc import KitRun, RunSource

    want = {k for k in vars(RunSource) if not k.startswith("_")} - {"root"}
    assert want <= {k for k in dir(KitRun) if callable(getattr(KitRun, k))}


def test_nodes_window_and_point_args(kit_run):
    run, point = kit_run
    src = _kit(run)
    assert [(n.idx, n.host, n.tag) for n in src.nodes()] == [(0, kf.HOST_P, "P-a1"), (1, kf.HOST_D, "D0-b2")]
    assert src.window(point) == (kf.W0, kf.W1)  # the end is past UTC midnight: the next day
    args = src.point_args(point)
    assert args["tpot_p90_ms"] == 21.5 and "p90_tpot_ms" not in args
    assert args["window_utc"] == "23:58:30-00:01:30" and args["conc"] == 8


def test_paths_are_none_when_absent(kit_run):
    run, point = kit_run
    src = _kit(run)
    assert src.aiperf_dir(point) == run / "points" / point and src.aiperf_dir("C9") is None
    assert src.telemetry(kf.HOST_P, "gpuclk").name == "gpuclk-node-a1.csv"
    assert src.telemetry(kf.HOST_D, "gpuclk") is None
    path, targets = src.scrape()
    assert path.name == "scrape.jsonl"
    assert {k: (t.node, t.kind) for k, t in targets.items()} == {"prefill": (0, "atom"), "decode0": (1, "atom"),
                                                                 "router": (0, "router")}
    assert src.log("prefill").path == run / "p" / "server.log"
    assert src.log("decode0").path == run / "d0" / "server.log"
    assert src.log("router").path == run / "router" / "router.log"
    assert src.log("decode1") is None and src.log("nothing") is None
    assert [(n.tag, d.name) for n, d in src.collector_dirs()] == [("D0-b2", kf.HOST_D)]
    assert src.spans_dirs() == [] and src.clock_offsets() == {}
    assert src.client_start(point) == kf.CLIENT_START


def test_launch_reads_env_txt(kit_run):
    src = _kit(kit_run[0])
    p = src.launch("prefill")
    assert p["env"] == {"ATOM_PP_MAX_INFLIGHT": "0"} and "--max-num-batched-tokens" in p["argv"]
    assert src.launch("decode0")["env"] == {"ATOM_PD_SEND_PROCESS": "0"}
    assert src.launch("router") is None


def test_coverage_names_each_absent_family(kit_run):
    run, point = kit_run
    (run / "d0" / "server.log").unlink()
    (run / "telemetry" / "scrape.jsonl").unlink()
    cov = _kit(run).coverage(point)
    assert cov["records"] == "present" and cov["log prefill"] == "present"
    assert cov["log decode0"] == "not measured: no log for decode0 (not readable)"
    assert [(k, v) for k, v in cov.items() if k.startswith("scrape")] == [
        (f"scrape {t}", f"not measured: no /metrics scrape of {t} (scraper not run)")
        for t in ("prefill", "router", "decode0")]
    assert cov[f"node telemetry {kf.HOST_D}"] == "present"
    assert _kit(run).coverage("C9")["records"] == "not measured: no AIPerf records for point C9"



def test_a_run_without_its_start_in_the_name_has_no_window(kit_run):
    run, point = kit_run
    other = run.rename(run.parent / "demo-no-date")
    with pytest.raises(ValueError, match="cannot read the run start"):
        _kit(other).window(point)


@pytest.mark.parametrize("gmtoff", [0, 8 * 3600, -5 * 3600])
def test_log_clock_steps_the_day_and_applies_the_zone(gmtoff):
    from hostview.runsrc import LogSlice

    start = kf.START  # 23:30:00 UTC
    loc = start + gmtoff
    hms = lambda s: f"{int(s // 3600) % 24:02d}:{int(s // 60) % 60:02d}:{int(s) % 60:02d}"  # noqa: E731
    text = "".join(f"[atom {hms(loc % 86400 + d)}] Engine 000: x\n" for d in (600, 1800, 3600)) + "no stamp Engine 000\n"
    got = [t for t, _ in LogSlice(None, start, gmtoff).stamped(io.StringIO(text), "Engine 000")]
    assert got == [start + 600, start + 1800, start + 3600]
    first_past_midnight = f"[atom {hms(loc % 86400 + 3 * 3600)}] Engine 000\n"  # 02:30 local, after a 23:30 start
    assert [t for t, _ in LogSlice(None, start, gmtoff).stamped(io.StringIO(first_past_midnight), "Engine")] == \
        [start + 3 * 3600]


def test_the_tpot_key_reaches_the_window_slice(kit_run, tmp_path):
    pytest.importorskip("perfetto", reason="the perfetto package (v59.1) is not importable")
    from hostview.legacy.kit_run import import_kit_run

    run, point = kit_run
    out = str(tmp_path / "kit.pftrace")
    import_kit_run(str(run), point, out)
    win = [a for _, name, a in trace_canon.events(out, "run phases") if name == "profiling window"]
    assert win == [{"window_utc": "23:58:30-00:01:30", "conc": 8, "topo": "1p1d", "tok_s_gpu": 1234,
                    "tpot_p90_ms": 21.5, "ttft_p50_s": 0.45, "ttft_p90_s": 1.2, "req_s": 0.19}]

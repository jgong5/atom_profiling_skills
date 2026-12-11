# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The Store criteria V3 and V4 and the Store shrink on a host view run: the plan from the owners' command lines
(procinfo), what mounted and the objects written from the Mooncake master's scrape; each missing input named."""

import csv
import gzip
import json

import pytest

import host_fixture as sf


@pytest.fixture(autouse=True)
def _tp(tp_bin):
    """Every test here exports a trace and reads it."""


def _run(tmp_path, store=sf.STORE_OWNERS, edit=None):
    """(verdict, trace) of the host fixture with a Store of ``store`` owners, the recording changed by ``edit``."""
    from hostview import verdict
    from hostview.export.run import export_run

    rec = sf.build(tmp_path / "runs", store=store)
    if edit:
        edit(rec)
    trace = str(tmp_path / "run.pftrace")
    export_run(str(rec), trace, point=sf.POINT, agg_jobs=1)
    return verdict.build(trace), trace


def _by(v, cid):
    (c,) = [c for c in v.criteria if c.id == cid]
    return c


def test_a_pool_mounted_below_plan_is_judged(tmp_path, capsys):
    """Two owners plan 4 GiB each ('4 GB' with a space, and Mooncake's default), the pool mounts 2 GiB after a 0
    before the window: V3 fails at usable / planned, V4 is judged at stranded objects over the objects written a
    minute (20 keys added and 30 evicted every 10 s), and the shrink names the short pool."""
    from hostview import cli

    v, trace = _run(tmp_path)
    v3, v4 = _by(v, "V3"), _by(v, "V4")
    assert (v3.value, v3.passed) == (0.25, False)  # 2 of 8 GiB, not the pre-mount 0
    assert v3.note.startswith("usable 2 of 8 GiB planned (came up with 2); pool store 2 of 8 GiB")
    cause = "pool store mounted 2.0 of 8.0 GiB planned, 2 mount failures"
    assert f"; cause: {cause} (trace (atom.store_capacity))" in v3.note
    assert "Mooncake's 4 GB default for 1" in v3.source
    assert v4.passed is True and v4.value == pytest.approx(70 / 300, abs=0.002)
    assert "300 objects written per minute" in v4.note
    assert cli.main(["capacity", trace]) == 0
    assert f"cause: {cause}" in capsys.readouterr().out


def test_a_pool_that_mounted_nothing_is_judged_at_zero(tmp_path, capsys):
    """master_total_capacity_bytes 0 through the window: usable 0, a failed V3, not an unread one."""
    from hostview import cli

    def unmounted(rec):
        p = rec / "telemetry" / "scrape.jsonl.gz"
        rows = [json.loads(x) for x in gzip.open(p, "rt")]
        for r in rows:
            if "master_total_capacity_bytes" in (r.get("m") or {}):
                r["m"]["master_total_capacity_bytes"] = 0
        p.write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode()))

    v, trace = _run(tmp_path, edit=unmounted)
    v3 = _by(v, "V3")
    assert (v3.value, v3.passed) == (0.0, False)
    assert cli.main(["capacity", trace]) == 0
    assert "Store: usable 0 of 8 GiB planned (0.000); cause: pool store mounted 0.0 of 8.0 GiB" in capsys.readouterr().out


def test_every_size_form_counts_in_the_plan(tmp_path):
    """Bytes, a unit with or without a space, a single dash, a space before the value, the default: 768 + 4 x 4."""
    owners = ("mooncake_client --global_segment_size=768GB --master_server_address=10.0.0.1:50051",
              "mooncake_client --global_segment_size 4294967296 --master_server_address 10.0.0.1:50051",
              "mooncake_client -global_segment_size=4 GB -master_server_address=10.0.0.1:50051",
              "mooncake_client --global_segment_size=4096 MB --master_server_address=10.0.0.1:50051",
              "mooncake_client")  # every flag at its default: 4 GB on 127.0.0.1:50051
    v, _ = _run(tmp_path, owners)
    assert v.store["capacity"]["planned_gib"] == 784


def _drop_target(name):
    def edit(rec):
        tg = rec / "telemetry" / "targets.json"
        tg.write_text(json.dumps({k: x for k, x in json.loads(tg.read_text()).items() if k != name}))
        p = rec / "telemetry" / "scrape.jsonl.gz"
        rows = [json.loads(x) for x in gzip.open(p, "rt")]
        p.write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in rows if r["target"] != name).encode()))
    return edit


def _master_on(port):
    def edit(rec):
        tg = rec / "telemetry" / "targets.json"
        d = json.loads(tg.read_text())
        d["store2"] = {**d[sf.STORE], "url": f"http://127.0.0.1:{port}/metrics"}
        tg.write_text(json.dumps(d))
        with open(rec / "telemetry" / f"procinfo-{sf.HOST_A}.csv", "a", newline="") as f:
            csv.writer(f).writerow([f"{sf.TA:.3f}", 5090, 1, 0, 900, "mooncake_master", "",
                                    "mooncake_master --rpc_port=50051 --metrics_port=9004"])
    return edit


def _metrics_port(port):
    def edit(rec):
        tg = rec / "telemetry" / "targets.json"
        d = json.loads(tg.read_text())
        d[sf.STORE]["url"] = f"http://127.0.0.1:{port}/metrics"
        tg.write_text(json.dumps(d))
    return edit


def _no_key_count(rec):
    p = rec / "telemetry" / "scrape.jsonl.gz"
    rows = [json.loads(x) for x in gzip.open(p, "rt")]
    for r in rows:
        (r.get("m") or {}).pop("master_key_count", None)
    p.write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode()))


@pytest.mark.parametrize("store, edit, cid, status", [
    (sf.STORE_OWNERS, _drop_target(sf.STORE), "V3",
     "planned 8 GiB; usable not recorded: the Mooncake master's /metrics (master_total_capacity_bytes) is a scrape "
     "target off by default: [record] mooncake = true, the master a [[service]] of kind mooncake"),
    ((), None, "V3", "not measured: Store plan (no mooncake_client command line in the node sampler's procinfo)"),
    (("mooncake_client --global_segment_size=lots",), None, "V3",
     "not measured: Store plan (mooncake_client 5081 on host-a: --global_segment_size 'lots' is not a size)"),
    (sf.STORE_OWNERS, _metrics_port(9999), "V3",
     "not measured: Store plan (master target store joins no recorded mooncake_master (on host-a with "
     "--metrics_port 9999))"),
    (sf.STORE_OWNERS, _master_on(9004), "V3",
     "not measured: Store plan (no master_total_capacity_bytes of store2 in the window; mooncake_client 5081 on host-a "
     "matches pools store, store2; mooncake_client 5082 on host-a matches pools store, store2)"),
    (sf.STORE_OWNERS, _no_key_count, "V4",
     "70 stranded objects (peak minute); not judged: the Store's puts not measured: no master_key_count rows: the "
     "Mooncake master's /metrics (master_key_count, master_evicted_key_count) is a scrape target off by default: "
     "[record] mooncake = true, the master a [[service]] of kind mooncake"),
], ids=["no master scrape", "no owner", "unreadable size", "master joins no process", "owner in two pools",
        "no key count"])
def test_each_missing_store_input_is_named(tmp_path, store, edit, cid, status):
    c = _by(_run(tmp_path, store, edit)[0], cid)
    assert (c.passed, c.note) == (None, status)

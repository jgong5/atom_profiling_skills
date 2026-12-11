# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""runtime/atom_sysprof_node.py on fake /proc and /sys trees: every stream, the KFD rule, the CLI."""

import contextlib
import csv
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

RUNTIME = Path(__file__).resolve().parents[2] / "skills" / "l1-serving" / "runtime"
SRC = Path(__file__).resolve().parents[2] / "skills" / "l1-serving"
spec = importlib.util.spec_from_file_location("sysprof_rt_node", RUNTIME / "atom_sysprof_node.py")
node = importlib.util.module_from_spec(spec)
spec.loader.exec_module(node)
CLK = os.sysconf("SC_CLK_TCK")


class FakeHost:
    """A host's /proc and /sys as plain files under one root."""

    def __init__(self, root: Path):
        self.proc, self.sys = root / "proc", root / "sys"
        self.proc.mkdir(parents=True)
        self.sys.mkdir(parents=True)

    @staticmethod
    def put(path: Path, value) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value if isinstance(value, bytes) else f"{value}\n".encode())

    def process(self, pid, comm, cmdline, ticks=0, threads=None, start=5000, uid=0, cgroup="0::/user.slice"):
        d = self.proc / str(pid)
        threads = threads or {pid: 0}
        f = ["S", 1, *[0] * 9, ticks, 0, 0, 0, 20, 0, len(threads), 0, start, 0, 256, *[0] * 14, 3, *[0] * 13]
        self.put(d / "stat", f"{pid} ({comm}) " + " ".join(map(str, f)))
        self.put(d / "cmdline", "\0".join(cmdline.split()).encode() + b"\0")
        self.put(d / "status", f"Name:\t{comm}\nUid:\t{uid}\t{uid}\t{uid}\t{uid}")
        self.put(d / "cgroup", cgroup)
        for tid, runq_ns in threads.items():
            self.put(d / "task" / str(tid) / "schedstat", f"{ticks * 10**7} {runq_ns} 7")

    def gone(self, pid):
        for p in sorted((self.proc / str(pid)).rglob("*"), reverse=True):
            p.rmdir() if p.is_dir() else p.unlink()
        (self.proc / str(pid)).rmdir()

    def gpu(self, card, pci, busy=None, vram=None, hwmon=False):
        dev = self.sys / "devices" / "pci0000:00" / pci
        dev.mkdir(parents=True, exist_ok=True)
        (self.sys / "class" / "drm").mkdir(parents=True, exist_ok=True)
        link = self.sys / "class" / "drm" / card
        if not link.exists():
            link.mkdir()
            (link / "device").symlink_to(dev)
        if busy is not None:
            self.put(dev / "gpu_busy_percent", busy)
        if vram is not None:
            self.put(dev / "mem_info_vram_used", vram)
        if hwmon:
            hw = dev / "hwmon" / "hwmon0"
            for name, v in (("name", "amdgpu"), ("freq1_input", 2_100_000_000), ("freq2_input", 1_300_000_000),
                            ("power1_input", 550_000_000), ("power1_cap", 1_000_000_000),
                            ("temp2_input", 61_000), ("temp3_input", 70_000)):
                self.put(hw / name, v)

    def kfd(self, pid, gpu_id, evicted_ms=None, vram=None):
        d = self.sys / "class" / "kfd" / "kfd" / "proc" / str(pid)
        if evicted_ms is not None:
            self.put(d / f"stats_{gpu_id}" / "evicted_ms", evicted_ms)
        if vram is not None:
            self.put(d / f"vram_{gpu_id}", vram)

    def kfd_gone(self, pid):
        d = self.sys / "class" / "kfd" / "kfd" / "proc" / str(pid)
        for p in sorted(d.rglob("*"), reverse=True):
            p.rmdir() if p.is_dir() else p.unlink()
        d.rmdir()


def rows(out: Path, kind: str, host="h1") -> list[dict]:
    with open(out / f"{kind}-{host}.csv") as f:
        return [r for r in csv.DictReader(f) if not r["epoch"].startswith("#")]


def sampler(tmp_path, host: FakeHost, **kw):
    s = node.Sampler(tmp_path / "out", "h1", host.proc, host.sys, **kw)
    s.open()
    return s


@pytest.fixture
def fake(tmp_path):
    return FakeHost(tmp_path / "root")


def test_gpu_rows_by_pci_and_no_silent_zero(tmp_path, fake):
    fake.gpu("card0", "0000:03:00.0", busy=37, vram=2 << 30)
    fake.gpu("card1", "0000:13:00.0", vram=1 << 30)  # busy unreadable: no row, never 0
    (fake.sys / "class" / "drm" / "card0-DP-1").mkdir()
    s = sampler(tmp_path, fake)
    s.tick(1000.0)
    s.close()
    got = rows(tmp_path / "out", "gpu")
    assert [(r["gpu"], r["busy_pct"], r["vram_used_mib"]) for r in got] == [("0000:03:00.0", "37", "2048")]


def test_nic_vendor_then_standard_counters(tmp_path, fake):
    ib = fake.sys / "class" / "infiniband"
    hw = ib / "rdmaA" / "ports" / "1" / "hw_counters"
    for name, v in (("tx_rdma_ucast_bytes", 1000), ("rx_rdma_ucast_bytes", 2000), ("tx_rdma_retx_bytes", 5),
                    ("rx_rdma_cnp_pkts", 6), ("rx_rdma_ecn_pkts", 7), ("rx_rdma_mcast_bytes", 99)):
        fake.put(hw / name, v)
    for port in ("1", "2"):
        fake.put(ib / "ibB" / "ports" / port / "counters" / "port_xmit_data", 10)
        fake.put(ib / "ibB" / "ports" / port / "counters" / "port_rcv_data", 20)
    (ib / "ibC" / "ports" / "1").mkdir(parents=True)
    s = sampler(tmp_path, fake)
    s.tick(1000.0)
    s.close()
    got = {r["nic"]: r for r in rows(tmp_path / "out", "nic")}
    assert sorted(got) == ["ibB", "ibB:2", "rdmaA"]
    a = got["rdmaA"]
    assert (a["tx_bytes"], a["rx_bytes"], a["tx_retx_bytes"], a["rx_cnp_pkts"], a["rx_ecn_pkts"]) == \
        ("1000", "2000", "5", "6", "7")
    b = got["ibB:2"]  # the standard counters count 4-octet words
    assert (b["tx_bytes"], b["rx_bytes"], b["tx_retx_bytes"]) == ("40", "80", "")
    assert s.nic_info["rdmaA"]["source"] == "hw_counters"
    assert s.nic_info["ibB"]["source"].startswith("counters/port_")
    assert s.nic_info["ibC"].startswith("no byte counters")


def test_mem_and_vm(tmp_path, fake):
    fake.put(fake.sys / "devices/system/node/node0/meminfo",
             "Node 0 MemFree:  2097152 kB\nNode 0 FilePages: 1048576 kB\nNode 0 AnonHugePages: 0 kB")
    fake.put(fake.sys / "devices/system/node/node1/meminfo", "Node 1 MemFree:  1048576 kB")
    orders = [0] * 9 + [512, 256]  # order 9 and 10 blocks: 512 x 2 MiB + 256 x 4 MiB at 4 KiB pages
    fake.put(fake.proc / "buddyinfo", "Node 0, zone   Normal " + " ".join(map(str, orders)))
    fake.put(fake.proc / "vmstat", "compact_stall 3\npswpin 11\npswpout 12\nnr_free_pages 1")
    s = sampler(tmp_path, fake)
    s.tick(1000.0)
    s.close()
    mem = {r["node"]: r for r in rows(tmp_path / "out", "mem")}
    assert (mem["node0"]["memfree_gib"], mem["node0"]["filepages_gib"], mem["node1"]["memfree_gib"]) == \
        ("2.0", "1.0", "1.0")
    assert float(mem["node0"]["free_2m_gib"]) == pytest.approx(2.0 * os.sysconf("SC_PAGE_SIZE") / 4096, abs=0.05)
    assert mem["node1"]["free_2m_gib"] == ""  # no Normal zone of node1 in buddyinfo: not measured, never 0
    vm = rows(tmp_path / "out", "vm")[0]
    assert (vm["compact_stall"], vm["pswpin"], vm["pswpout"], vm["pgmajfault"]) == ("3", "11", "12", "")


def test_kfd_first_seen_zero_change_pairs_ticks_and_gone(tmp_path, fake):
    fake.process(700, "ATOM::TP0", "ATOM::TP0", ticks=1)
    fake.kfd(700, 1111, evicted_ms=0, vram=0)
    s = sampler(tmp_path, fake)
    for t in range(1000, 1067):
        if t == 1010:
            fake.kfd(701, 2222, evicted_ms=0)
            fake.kfd(701, 3333, evicted_ms=0)
        if t == 1061:  # an eviction after 60 s of a flat value
            fake.kfd(700, 1111, evicted_ms=1000)
        if t == 1065:
            fake.kfd_gone(701)
        s.tick(float(t))
    s.close()
    lines = (tmp_path / "out" / "kfd-h1.csv").read_text().splitlines()
    ticks = [ln.split() for ln in lines if ln.startswith("#tick")]
    assert [t[1] for t in ticks] == ["1000.000", "1030.000", "1060.000", "1066.000"]
    assert ticks[0][2:] == ["700"] and ticks[1][2:] == ["700", "701"] and ticks[3][2:] == ["700"]
    got = [(r["epoch"], r["pid"], r["gpu_id"], r["evicted_ms"]) for r in rows(tmp_path / "out", "kfd")]
    assert got == [
        ("1000.000", "700", "1111", "0"),  # first seen: a zero too
        ("1010.000", "701", "2222", "0"),
        ("1010.000", "701", "3333", "0"),
        ("1060.000", "700", "1111", "0"),  # the previous tick's row, then the change
        ("1061.000", "700", "1111", "1000"),
        ("1064.000", "701", "2222", "0"),  # gone: its last read
        ("1064.000", "701", "3333", "0"),
        ("1066.000", "700", "1111", "1000"),  # stop: the last read of what is still there
    ]
    procinfo = rows(tmp_path / "out", "procinfo")
    assert [r["pid"] for r in procinfo] == ["700"]  # named on first sight (701 has no /proc entry here)


def sysprof(*args, cwd) -> str:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (str(SRC), os.environ.get("PYTHONPATH")) if p))
    p = subprocess.run([sys.executable, "-m", "hostview", *args], cwd=cwd, env=env, capture_output=True,
                       text=True, timeout=300, check=False)
    assert p.returncode == 0, p.stdout + p.stderr
    return p.stdout


def test_kfd_eviction_after_a_flat_minute_is_counted_by_the_importer(tmp_path, fake):
    """The KFD rule end to end: the sampler's rows as host-a's KFD stream of the skill run, through the real
    export-run; rows without a previous read count nothing."""
    import host_fixture as sf

    if importlib.util.find_spec("perfetto") is None:
        pytest.skip("perfetto package not found (PYTHONPATH)")
    tp = os.environ.get("ATOM_SYSPROF_TP_BIN")
    if not tp or not os.access(tp, os.X_OK):
        pytest.skip("trace_processor_shell not found (ATOM_SYSPROF_TP_BIN)")
    base = sf.W0 + 10.0  # inside the run's window; 1111 is P's GPU
    fake.kfd(700, 1111, evicted_ms=0)
    s = sampler(tmp_path, fake)
    for i in range(67):
        if i == 61:  # an eviction after 60 s of a flat value
            fake.kfd(700, 1111, evicted_ms=1000)
        s.tick(base + i)
    s.close()
    ours = (tmp_path / "out" / "kfd-h1.csv").read_text()
    unseen = node.HEADERS["kfd"] + "\n" + "".join(f"{base + i:.3f},700,1111,1000\n" for i in range(61, 67))
    sql = ("SELECT (SELECT max(c.value) FROM counter c JOIN process_counter_track t ON c.track_id = t.id "
           "WHERE t.name GLOB 'kfd evicted share*') AS share, "
           "(SELECT count(*) FROM slice WHERE name = 'kfd evictions') AS runs")
    got = {}
    for name, text in (("sampler", ours), ("unseen", unseen)):
        run = sf.build(tmp_path / name)
        (run / "telemetry" / f"kfd-{sf.HOST_A}.csv").write_text(text)
        out = tmp_path / f"{name}.pftrace"
        sysprof("export-run", str(run), "--point", sf.POINT, "-o", str(out), "--agg-jobs", "1", cwd=tmp_path)
        (got[name],) = json.loads(sysprof("query", str(out), sql, "--json", cwd=tmp_path))
    assert got["sampler"] == {"share": 1.0, "runs": 1}  # 1 s evicted in the 1 s interval it spans
    assert not got["unseen"]["share"] and got["unseen"]["runs"] == 0


def test_kfdvram_first_step_and_refresh(tmp_path, fake):
    fake.kfd(700, 1111, evicted_ms=0, vram=0)
    s = sampler(tmp_path, fake)
    mib = {1000: 0, 1010: 32, 1020: 100, 1050: 100, 1051: 100}
    for t, v in mib.items():
        fake.kfd(700, 1111, vram=v << 20)
        s.tick(float(t))
    s.close()
    got = [(r["epoch"], r["vram_mib"]) for r in rows(tmp_path / "out", "kfdvram")]
    assert got == [("1000.000", "0"), ("1020.000", "100"), ("1050.000", "100")]


def test_kfd_not_readable_writes_no_tick_lines(tmp_path, fake):
    s = sampler(tmp_path, fake)
    s.tick(1000.0)
    s.close()
    assert (tmp_path / "out" / "kfd-h1.csv").read_text() == node.HEADERS["kfd"] + "\n"
    assert "not readable" in s.kfd_state


def sched_rows(out):
    return {(r["epoch"], r["pid"]): r for r in rows(out, "sched")}


def test_sched_watch_runq_per_second_and_procinfo(tmp_path, fake):
    eng = {100: 0, 101: 0}
    for t_i in range(4):
        t = 1000 + 2 * t_i  # 2 s ticks: run-queue ms are per second of the tick
        fake.process(100, "ATOM::EngineCor", "ATOM::EngineCore_PP0", ticks=t_i * CLK,
                     threads={100: eng[100], 101: eng[101]})
        fake.process(200, "python3", "python3 -m atom.entrypoints.openai_server --model m --port 8000",
                     threads={200: t_i * 4_000_000})
        fake.process(300, "bash", "/bin/bash -c do-something-private", ticks=t_i * CLK // 5,
                     threads={300: t_i * 10_000_000})
        fake.process(400, "idle", "/usr/bin/idle", threads={400: t_i * 10_000_000})
        if t_i == 0:
            s = sampler(tmp_path, fake)
        s.tick(float(t))
        eng[100] += 4_000_000
        eng[101] += 6_000_000
    s.close()
    out = tmp_path / "out"
    got = sched_rows(out)
    e = got[("1002.000", "100")]  # half a core; 2 + 3 ms/s of run-queue wait, the worst thread 3
    assert (e["comm"], e["cpu_pct"], e["runq_ms"], e["runq_max_ms"], e["threads"]) == \
        ("ATOM::EngineCor", "50.0", "5.0", "3.0", "2")
    api = got[("1002.000", "200")]  # watched by its command line: idle, but waiting 2 ms/s
    assert (api["cpu_pct"], api["runq_ms"]) == ("0.0", "2.0")
    assert got[("1002.000", "300")]["runq_ms"] == "0.0"  # busy since 1002: its threads read from 1004
    assert got[("1006.000", "300")]["runq_ms"] == "5.0"
    assert not any(pid == "400" for _, pid in got)  # neither busy nor watched
    info = {r["pid"]: r for r in rows(out, "procinfo")}
    assert info["100"]["cmdline"] == "ATOM::EngineCore_PP0"
    assert info["200"]["cmdline"].startswith("python3 -m atom.entrypoints.openai_server")
    assert info["300"]["cmdline"] == "bash"  # not watched: the program name only
    assert info["100"]["uid"] == "0" and info["100"]["start_ticks"] == "5000"


def test_an_idle_watched_process_gets_its_command_line(tmp_path, fake):
    """A Store owner and an ATOM-titled process that never use 1% of a core: each in procinfo once, with its full
    command line (a Store owner's plan); an idle process nobody watches is not."""
    owner = "/usr/local/bin/mooncake_client --global_segment_size=4 GB --master_server_address=10.0.0.1:50051"
    fake.process(500, "mooncake_client", owner)
    fake.process(510, "ATOM::TP0", "ATOM::TP0")
    fake.process(400, "idle", "/usr/bin/idle")
    s = sampler(tmp_path, fake)
    for t in (1000.0, 1001.0, 1002.0):
        s.tick(t)
    s.close()
    out = tmp_path / "out"
    assert sched_rows(out) == {}
    assert sorted((r["pid"], r["cmdline"]) for r in rows(out, "procinfo")) == [("500", owner), ("510", "ATOM::TP0")]


def test_procinfo_again_when_comm_changes(tmp_path, fake):
    fake.process(600, "python3", "python3 -c from multiprocessing.spawn import spawn_main", ticks=0)
    s = sampler(tmp_path, fake)
    s.tick(1000.0)
    fake.process(600, "python3", "python3 -c from multiprocessing.spawn import spawn_main", ticks=CLK // 10)
    s.tick(1001.0)
    fake.process(600, "ATOM::TP0", "ATOM::TP0", ticks=CLK // 5)
    s.tick(1002.0)
    s.close()
    got = [(r["comm"], r["cmdline"]) for r in rows(tmp_path / "out", "procinfo")]
    assert got == [("python3", "python3"), ("ATOM::TP0", "ATOM::TP0")]


def test_an_idle_process_is_read_every_tenth_tick_and_busy_and_watched_every_tick(tmp_path, fake, monkeypatch):
    idle = range(1000, 2000)
    for pid in idle:
        fake.process(pid, "idle", "/usr/bin/idle")
    fake.process(20, "mooncake_master", "/usr/bin/mooncake_master")  # watched and idle
    reads = []
    read_bytes = node.read_bytes
    monkeypatch.setattr(node, "read_bytes", lambda path: reads.append(str(path)) or read_bytes(path))
    s = sampler(tmp_path, fake)
    per_tick = []
    for i in range(22):
        for pid in (10, 11):  # a core each
            fake.process(pid, "busy", "/usr/bin/busy", ticks=i * CLK)
        reads.clear()
        s.tick(1000.0 + i)
        per_tick.append({int(p.split("/")[-2]) for p in reads if p.endswith("/stat")})
    s.close()
    steady = per_tick[2:]  # from the third tick: the first two read everything, and find who is idle
    assert all({10, 11, 20} <= got for got in steady)
    assert max(len(got & set(idle)) for got in steady) <= 100
    assert all(sum(pid in got for got in steady) == 2 for pid in idle)  # once per 10 ticks


def test_an_idle_process_that_wakes_gets_one_row_averaged_since_its_last_read(tmp_path, fake):
    fake.process(1001, "batch", "/usr/bin/batch")  # read on the ninth tick, 7 s after the second
    s = sampler(tmp_path, fake)
    for i in range(12):
        if i == 2:  # it is idle by now: one second of CPU, then idle again
            fake.process(1001, "batch", "/usr/bin/batch", ticks=CLK)
        s.tick(1000.0 + i)
    s.close()
    got = [(r["epoch"], float(r["cpu_pct"])) for r in rows(tmp_path / "out", "sched")]
    assert len(got) == 1 and 10 <= got[0][1] <= 100, got


def test_a_new_process_on_the_pid_of_an_idle_one_that_exited_is_read_every_tick(tmp_path, fake):
    fake.process(1001, "idle", "/usr/bin/idle")
    s = sampler(tmp_path, fake)
    for i in range(6):
        if i == 2:
            fake.gone(1001)
        if i >= 3:  # a new process on a core takes its pid
            fake.process(1001, "busy", "/usr/bin/busy", ticks=(i - 3) * CLK, start=6000)
        s.tick(1000.0 + i)
    s.close()
    assert [r["epoch"] for r in rows(tmp_path / "out", "sched")] == ["1004.000", "1005.000"]


def test_title_prefix_and_watch_override(tmp_path, fake):
    fake.process(100, "MYENG::Engine", "MYENG::EngineCore")
    fake.process(200, "ATOM::TP0", "ATOM::TP0")
    fake.process(300, "aiperf", "aiperf profile")
    s = sampler(tmp_path, fake, title_prefix="MYENG", watch="")
    assert [s.watched((p, 5000), c) for p, c in ((100, "MYENG::Engine"), (200, "ATOM::TP0"), (300, "aiperf"))] == \
        [True, False, False]
    s.close()
    s = sampler(tmp_path, fake)
    assert [s.watched((p, 5000), c) for p, c in ((100, "MYENG::Engine"), (200, "ATOM::TP0"), (300, "aiperf"))] == \
        [False, True, True]
    s.close()


def test_restart_appends_without_a_second_header(tmp_path, fake):
    for t in (1000.0, 1001.0):
        s = sampler(tmp_path, fake)
        s.tick(t)
        s.close()
    text = (tmp_path / "out" / "gpu-h1.csv").read_text()
    assert text.count("epoch,gpu") == 1


def wait_for(cond, what: str, proc, deadline_s: float = 30.0) -> None:
    end = time.monotonic() + deadline_s
    while not cond():
        assert proc.poll() is None, f"{what}: the sampler exited ({proc.returncode})"
        if time.monotonic() >= end:
            proc.kill()
            raise AssertionError(f"{what}: not within {deadline_s:g} s")
        time.sleep(0.1)


def complete_lines(path: Path) -> list[str]:
    """The lines a writer has finished: a poll may read the last one mid-write."""
    return path.read_text().split("\n")[:-1] if path.exists() else []


def run_cli(tmp_path, fake, *extra, until, term=False):
    """until=(what, cond(out)): once cond holds, stop the sampler by SIGTERM when term, else by the stop file."""
    out, stop = tmp_path / "out", tmp_path / "STOP"
    rt = shutil.copytree(RUNTIME, tmp_path / "runtime", ignore=shutil.ignore_patterns("__pycache__"))
    argv = [sys.executable, "-I", str(rt / "atom_sysprof_node.py"), "--out", str(out), "--stop-file", str(stop),
            "--host", "h1", "--proc", str(fake.proc), "--sys", str(fake.sys), *extra]
    p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    what, cond = until
    wait_for(lambda: cond(out), what, p)
    if term:
        p.send_signal(signal.SIGTERM)
    else:
        stop.touch()
    _, err = p.communicate(timeout=30)
    return p.returncode, err, out, json.loads((out / "sampler-h1.json").read_text())


def test_cli_stop_file_with_gpuclk_child(tmp_path, fake):
    fake.gpu("card0", "0000:03:00.0", busy=40, vram=1 << 30, hwmon=True)
    fake.process(700, "ATOM::TP0", "ATOM::TP0", ticks=1)
    fake.kfd(700, 1111, evicted_ms=0, vram=1 << 30)
    rc, err, out, st = run_cli(tmp_path, fake, until=(
        "three gpu rows and a gpuclk row",  # each CSV starts with its header
        lambda out: len(complete_lines(out / "gpu-h1.csv")) > 3 and len(complete_lines(out / "gpuclk-h1.csv")) > 1))
    assert rc == 0, err
    assert (st["status"], st["stop_reason"], st["schema"]) == ("stopped", "stop-file", "atom.sysprof.node/1")
    assert st["ticks"] >= 3 and st["rows"]["gpu"] >= 3 and st["max_rss_mib"] > 0
    assert st["pid_ns"] in ("host", "container") and st["uid"] == os.getuid() and st["nice"] == 19
    assert st["gpus"] == ["0000:03:00.0"] and st["kfd"] == "read" and st["errors"] == {}
    assert st["gpuclk"]["rc"] == 0  # it saw the same stop file
    clk = rows(out, "gpuclk")
    assert clk and clk[0]["gpu"] == "0000:03:00.0" and clk[0]["sclk_mhz"] == "2100"
    assert (out / "gpumap-h1.csv").exists()
    for kind, header in node.HEADERS.items():
        assert (out / f"{kind}-h1.csv").read_text().splitlines()[0] == header


def test_cli_sigterm_and_no_gpuclk(tmp_path, fake):
    rc, err, _out, st = run_cli(tmp_path, fake, "--no-gpuclk", term=True,
                                until=("sampler-h1.json", lambda out: (out / "sampler-h1.json").exists()))
    assert rc == 0, err
    assert (st["stop_reason"], st["gpuclk"]) == ("signal SIGTERM", "off (--no-gpuclk)")


def test_cli_refuses_bad_arguments(tmp_path, fake):
    for extra in (["--watch", "("], ["--host", "a/b"]):
        p = subprocess.run([sys.executable, "-I", str(RUNTIME / "atom_sysprof_node.py"), "--out", str(tmp_path / "o"),
                            "--stop-file", str(tmp_path / "S"), *extra], capture_output=True, text=True, timeout=30, check=False)
        assert p.returncode == 2, extra


def test_the_spec_sysfs_and_procfs_reach_the_node_sampler(tmp_path, fake):
    import tomllib

    import harness_fixture as hf
    from hostview import record
    from hostview.harness import spec

    fake.gpu("card0", "0000:03:00.0", busy=40, vram=1 << 30, hwmon=True)
    fake.process(700, "ATOM::TP0", "ATOM::TP0", ticks=1)
    fake.kfd(700, 1111, evicted_ms=0, vram=1 << 30)
    d = hf.fast({"aiperf": [sys.executable]}, record={"scrape": False, "gpuclk": True},
                hosts=[{"name": "h1", "exec": [], "python": sys.executable, "procfs": str(fake.proc),
                        "sysfs": str(fake.sys)}])
    s = spec.resolve(spec.parse(tomllib.loads(spec.dump(d))), tmp_path / "run")
    dr = record.Driver(s, tmp_path / "run" / "host")
    dr.create("given", "test")
    dr.runtime()
    dr.observers()
    tel = dr.root / "telemetry"
    started = json.loads((dr.root / "agent" / "observers-h1.json").read_text())["node"]
    try:
        end = time.monotonic() + 30
        while not all((tel / f"{k}-h1.csv").exists() and rows(tel, k) for k in ("procinfo", "gpuclk")):
            assert time.monotonic() < end, "no procinfo and gpuclk rows within 30 s"
            time.sleep(0.2)
        stop = dr.hosts["h1"].call("observers-stop", {"host": "h1", "timeout": 30})["observers"]["node"]
        assert (stop["stopped"], stop["how"]) == (True, "stop file")
        st = json.loads((tel / "sampler-h1.json").read_text())
        assert (st["status"], st["proc"], st["sys"]) == ("stopped", str(fake.proc), str(fake.sys))
        assert st["gpus"] == ["0000:03:00.0"] and st["errors"] == {}
        assert {r["pid"] for r in rows(tel, "procinfo")} == {"700"}  # no process of this host's /proc
        assert {r["gpu"] for r in rows(tel, "gpuclk")} == {"0000:03:00.0"}
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(started["pid"], signal.SIGKILL)

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""atom_sysprof_node.py: one host's node telemetry from /proc and /sys, every second, until a stop file or SIGTERM.

    python3 -I <skill-dir>/runtime/atom_sysprof_node.py --out <run>/telemetry --stop-file <path> \\
        [--host <spec host name>] [--title-prefix ATOM] [--watch REGEX] [--no-gpuclk]

Runs on the host, outside containers, as an ordinary user (no root, no capability), nice 19 under the
normal policy, from before the servers start until after they stop: KFD process dirs and the run queue of
the router and the client need the host's pid namespace. It reads /proc and /sys and writes only under
--out; its one child is gpuclk_sampler.py beside it. Stdlib only, Python >= 3.10. Epochs to the ms:

  gpu-<host>.csv      epoch,gpu,busy_pct,vram_used_mib: drm card<N>/device, gpu = its PCI address
  nic-<host>.csv      epoch,nic,tx_bytes,rx_bytes,tx_retx_bytes,rx_cnp_pkts,rx_ecn_pkts, cumulative, every
                      RDMA port (nic = <dev> for port 1, else <dev>:<port>): vendor hw_counters
                      (*ucast_bytes, *retx_bytes, *cnp_pkts, *ecn_pkts) first, else the standard
                      counters/port_{xmit,rcv}_data x 4 (sysfs ABI: octets divided by four); empty = no counter
  mem-<host>.csv      epoch,node,memfree_gib,filepages_gib,anonhuge_gib,free_2m_gib per NUMA node
                      (free_2m: the Normal zone's free blocks of order 9 and 10; empty without one)
  vm-<host>.csv       epoch + VM_KEYS of /proc/vmstat (compaction, THP, migration, reclaim, swap), cumulative
  kfd-<host>.csv      epoch,pid,gpu_id,evicted_ms: each GPU process's cumulative queue-eviction ms per GPU.
                      A (pid, gpu) row when first seen (a zero too); on a change, also the row of its
                      previous read, so each delta spans one tick; its last read when it is gone or at stop.
                      Every 30 s and at stop "#tick <epoch> <pids>": the GPU processes read at that tick.
  kfdvram-<host>.csv  epoch,pid,gpu_id,vram_mib: first seen, a 64 MiB change, or every 30 s
  sched-<host>.csv    epoch,pid,comm,cpu_pct,runq_ms,runq_max_ms,threads,last_cpu,rss_gib: processes on
                      >= 1% of a core or >= 1 ms/s run-queue wait (runq: ms per second of the tick, summed over
                      the threads, and the worst thread's); thread schedstat for watched processes and those
                      on >= 5% of a core
  procinfo-<host>.csv epoch,pid,ppid,uid,start_ticks,comm,cgroup,cmdline: a process a stream names, again when
                      its comm changes; the full command line for watched processes, else the program name
  sampler-<host>.json the sampler: user, pid namespace, NIC counter sources, CPU per tick, max RSS, rows,
                      the first error of each stream; rewritten every 30 s and at the end
  gpuclk-/gpumap-<host>.csv  gpuclk_sampler.py's (its docstring), unless --no-gpuclk

Watched: a comm or command line starting with the ATOM process-title prefix and '::' (ATOM's
atom/utils set_process_title; --title-prefix, default $ATOM_PROCESS_NAME_PREFIX or ATOM), or matching
--watch (default DEFAULT_WATCH). No GPU row while <out>/GPU_PAUSE exists (gpuclk_sampler.py pauses too).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import resource
import signal
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

SCHEMA = "atom.sysprof.node/1"
VM_KEYS = (
    "compact_stall", "compact_fail", "compact_success", "compact_migrate_scanned", "compact_isolated",
    "thp_fault_alloc", "thp_fault_fallback", "thp_collapse_alloc", "thp_collapse_alloc_failed",
    "pgmigrate_success", "pgmigrate_fail", "compact_free_scanned", "compact_daemon_wake",
    "compact_daemon_migrate_scanned", "compact_daemon_free_scanned", "thp_split_page",
    "thp_migration_success", "thp_migration_fail", "pgmajfault", "allocstall_normal",
    "allocstall_movable", "pgscan_kswapd", "pgscan_direct", "pgsteal_kswapd", "pgsteal_direct",
    "pswpin", "pswpout",
)
NIC_COLS = ("tx_bytes", "rx_bytes", "tx_retx_bytes", "rx_cnp_pkts", "rx_ecn_pkts")
NIC_HW = tuple(re.compile(p) for p in (r"tx_\w*ucast_bytes", r"rx_\w*ucast_bytes", r"tx_\w*retx_bytes",
                                       r"rx_\w*cnp_pkts", r"rx_\w*ecn_pkts"))
NIC_STD = ("port_xmit_data", "port_rcv_data")  # tx, rx in units of 4 octets
HEADERS = {
    "gpu": "epoch,gpu,busy_pct,vram_used_mib",
    "nic": "epoch,nic," + ",".join(NIC_COLS),
    "mem": "epoch,node,memfree_gib,filepages_gib,anonhuge_gib,free_2m_gib",
    "vm": "epoch," + ",".join(VM_KEYS),
    "kfd": "epoch,pid,gpu_id,evicted_ms",
    "kfdvram": "epoch,pid,gpu_id,vram_mib",
    "sched": "epoch,pid,comm,cpu_pct,runq_ms,runq_max_ms,threads,last_cpu,rss_gib",
    "procinfo": "epoch,pid,ppid,uid,start_ticks,comm,cgroup,cmdline",
}
DEFAULT_WATCH = r"atom\.entrypoints|atomesh|aiperf"
KFD_TICK_S = 30.0
VRAM_STEP_MIB, VRAM_EVERY_S = 64, 30.0
STATUS_EVERY_S = 30.0
BUSY_PCT, ROW_PCT, ROW_RUNQ_MS = 5.0, 1.0, 1.0
CMDLINE_MAX = 4096
HOST_PID_NS = 0xEFFFFFFC  # PROC_PID_INIT_INO: the host's (initial) pid namespace
STREAM_ERRORS = (OSError, ValueError, IndexError, KeyError)
CLK_TCK, PAGE = os.sysconf("SC_CLK_TCK"), os.sysconf("SC_PAGE_SIZE")
GIB = float(1 << 30)


def read_bytes(path) -> bytes:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return b""
    try:  # os-level reads: the /proc walk runs every second over every process
        return b"".join(iter(lambda: os.read(fd, 65536), b""))
    except OSError:
        return b""
    finally:
        os.close(fd)


def read(path) -> str:
    return read_bytes(path).decode(errors="replace").strip()


def text(s: str) -> str:
    return s.replace(",", ";").replace("\n", " ").replace("\r", " ")


class Sampler:
    """The streams; tick(t) reads each once and flushes the files. Testable on fake /proc and /sys roots."""

    def __init__(self, out: Path, host: str, proc: Path, sysfs: Path, title_prefix: str = "ATOM",
                 watch: str | None = DEFAULT_WATCH):
        self.out, self.host, self.proc, self.sys = out, host, proc, sysfs
        self.title = f"{title_prefix}::"
        self.watch = re.compile(watch) if watch else None
        self.files: dict = {}
        self.rows = dict.fromkeys(HEADERS, 0)
        self.errors: dict[str, str] = {}  # stream -> its first error
        self.cpu: dict = {}  # (pid, start) -> (epoch, cpu ticks)
        self.runq: dict = {}  # ((pid, start), tid) -> run-queue wait ns
        self.busy: set = set()  # (pid, start) on >= BUSY_PCT last tick
        self.wcache: dict = {}  # (pid, start) -> (comm, watched, command line)
        self.seen: set = set()  # (pid, start, comm) in procinfo
        self.kfd_last: dict = {}  # (pid, gpu_id) -> [epoch read, evicted_ms, written]
        self.vram: dict = {}  # (pid, gpu_id) -> (epoch, MiB) last written
        self.kfd_state: str | None = None  # why KFD is not read, None while it is
        self.kfd_read: tuple[float, list[str]] | None = None  # the last tick's (epoch, pids)
        self.kfd_tick_t: float | None = None
        self.nic_src: dict = {}  # nic -> ([path per column], [scale per column]) or None
        self.nic_info: dict = {}  # nic -> its counter source, for the status file
        self.cards: dict = {}  # card<N> -> PCI address
        self.gpu_pauses = 0
        self.paused = False

    def open(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        for kind, header in HEADERS.items():
            f = open(self.out / f"{kind}-{self.host}.csv", "a")  # noqa: SIM115 - closed in close()
            if f.tell() == 0:
                f.write(header + "\n")
            self.files[kind] = f

    def close(self) -> None:
        for (pid, gid), (tl, ms, written) in sorted(self.kfd_last.items()):
            if not written:
                self.row("kfd", f"{tl:.3f}", pid, gid, ms)
        if self.kfd_read is not None and self.kfd_read[0] != self.kfd_tick_t:
            self.tick_line(*self.kfd_read)
        for f in self.files.values():
            f.close()
        self.files = {}

    def row(self, kind: str, *values) -> None:
        self.files[kind].write(",".join(str(v) for v in values) + "\n")
        self.rows[kind] += 1

    def tick(self, t: float) -> None:
        for fn in (self.gpu, self.nic, self.mem, self.vmstat, self.kfd, self.sched):
            try:
                fn(t)
            except Exception as e:  # noqa: BLE001 - one stream's failure keeps the others
                self.errors.setdefault(fn.__name__, f"{t:.3f} {e!r}")
        for f in self.files.values():
            f.flush()

    # -- GPUs, NICs, memory ----------------------------------------------------------
    def gpu(self, t: float) -> None:
        pause = (self.out / "GPU_PAUSE").exists()
        if pause != self.paused:
            self.paused, self.gpu_pauses = pause, self.gpu_pauses + pause
        for d in [] if pause else sorted((self.sys / "class/drm").glob("card*")):
            if not re.fullmatch(r"card\d+", d.name):
                continue
            busy = read(d / "device/gpu_busy_percent")
            if not busy.isdigit():
                continue  # not an amdgpu card, or unreadable now: no row, never a 0
            pci = self.cards.get(d.name) or self.cards.setdefault(d.name, (d / "device").resolve().name)
            vram = read(d / "device/mem_info_vram_used")
            self.row("gpu", f"{t:.3f}", pci, int(busy), int(vram) // 1048576 if vram.isdigit() else "")

    def nic(self, t: float) -> None:
        ib = self.sys / "class/infiniband"
        for dev in sorted(ib.iterdir()) if ib.is_dir() else ():
            ports = dev / "ports"
            for port in sorted(ports.iterdir(), key=lambda p: p.name.zfill(4)) if ports.is_dir() else ():
                if not port.name.isdigit():
                    continue
                name = dev.name if port.name == "1" else f"{dev.name}:{port.name}"
                if name not in self.nic_src:
                    self.nic_src[name] = self.nic_counters(name, port)
                if self.nic_src[name] is None:
                    continue
                paths, scales = self.nic_src[name]
                vals = []
                for p, k in zip(paths, scales, strict=True):
                    v = read(p) if p else ""
                    vals.append(int(v) * k if v.isdigit() else "")
                if vals[0] != "" and vals[1] != "":
                    self.row("nic", f"{t:.3f}", name, *vals)

    def nic_counters(self, name: str, port: Path):
        """A port's counter file and scale per NIC_COLS column; None without byte counters."""
        hw = port / "hw_counters"
        names = sorted(os.listdir(hw)) if hw.is_dir() else []
        paths: list = []
        for pat in NIC_HW:
            hit = sorted((n for n in names if pat.fullmatch(n)), key=lambda n: ("rdma" not in n, n))
            paths.append(hw / hit[0] if hit else None)
        scales = [1] * len(NIC_COLS)
        source = "hw_counters"
        if paths[0] is None or paths[1] is None:
            std = [port / "counters" / f for f in NIC_STD]
            if not all(p.exists() for p in std):
                self.nic_info[name] = "no byte counters (neither hw_counters/*ucast_bytes nor counters/port_*_data)"
                return None
            paths[:2], scales[:2] = std, [4, 4]
            source = "counters/port_{xmit,rcv}_data x 4"
        files = {c: p.name if p else None for c, p in zip(NIC_COLS, paths, strict=True)}
        self.nic_info[name] = {"source": source, "files": files}
        return paths, scales

    def mem(self, t: float) -> None:
        free2m = {}  # each node's Normal zone: free blocks of order 9 and 10 (>= 2 MiB)
        for line in read(self.proc / "buddyinfo").splitlines():
            f = line.replace(",", " ").split()
            if len(f) >= 15 and f[0] == "Node" and f[3] == "Normal":
                free2m[f[1]] = sum(int(f[4 + o]) * PAGE * 2**o for o in (9, 10)) / GIB
        nodes = self.sys.glob("devices/system/node/node[0-9]*")
        for n in sorted(nodes, key=lambda p: int(p.name[4:])):
            kb = {}
            for line in read(n / "meminfo").splitlines():
                f = line.split()
                if len(f) >= 4:
                    kb[f[2].rstrip(":")] = int(f[3])
            if not kb:
                continue
            gib = [kb.get(k, 0) / 1048576 for k in ("MemFree", "FilePages", "AnonHugePages")]
            gib.append(free2m.get(n.name[4:]))  # None: buddyinfo has no Normal zone of this node (not measured)
            self.row("mem", f"{t:.3f}", n.name, *("" if g is None else f"{g:.1f}" for g in gib))

    def vmstat(self, t: float) -> None:
        v = dict(line.split()[:2] for line in read(self.proc / "vmstat").splitlines() if " " in line)
        if v:
            self.row("vm", f"{t:.3f}", *(v.get(k, "") for k in VM_KEYS))

    # -- KFD: GPU processes ------------------------------------------------------------
    def kfd(self, t: float) -> None:
        root = self.sys / "class/kfd/kfd/proc"
        try:
            names = os.listdir(root)
        except OSError as e:
            self.kfd_state = f"{root} not readable ({e.strerror or e})"
            return
        self.kfd_state = None
        live, live_vram, pids = set(), set(), []
        for name in sorted((n for n in names if n.isdigit()), key=int):
            try:
                self.kfd_one(t, root / name, name, live, live_vram)
            except STREAM_ERRORS:  # it exited mid-read
                continue
            pids.append(name)
        for k in [k for k in self.kfd_last if k not in live]:
            tl, ms, written = self.kfd_last.pop(k)
            if not written:  # gone: its last read bounds the delta before it
                self.row("kfd", f"{tl:.3f}", k[0], k[1], ms)
        self.vram = {k: v for k, v in self.vram.items() if k in live_vram}
        self.kfd_read = (t, pids)
        if self.kfd_tick_t is None or t - self.kfd_tick_t >= KFD_TICK_S:
            self.tick_line(t, pids)

    def kfd_one(self, t: float, p: Path, pid: str, live: set, live_vram: set) -> None:
        for f in sorted(p.glob("stats_*/evicted_ms")):
            v = read(f)
            if not v.isdigit():
                continue
            key, ms = (pid, f.parent.name[6:]), int(v)
            live.add(key)
            last = self.kfd_last.get(key)
            if last is not None and ms == last[1]:
                last[0], last[2] = t, False
                continue
            if last is not None and not last[2]:
                self.row("kfd", f"{last[0]:.3f}", pid, key[1], last[1])
            self.row("kfd", f"{t:.3f}", pid, key[1], ms)
            self.kfd_last[key] = [t, ms, True]
            if last is None:
                self.note(t, int(pid))
        for f in sorted(p.glob("vram_*")):
            v = read(f)
            if not v.isdigit():
                continue
            key, mib = (pid, f.name[5:]), int(v) // 1048576
            live_vram.add(key)
            last = self.vram.get(key)
            if last is None or abs(mib - last[1]) >= VRAM_STEP_MIB or t - last[0] >= VRAM_EVERY_S:
                self.vram[key] = (t, mib)
                self.row("kfdvram", f"{t:.3f}", pid, key[1], mib)

    def tick_line(self, t: float, pids: list[str]) -> None:
        self.files["kfd"].write(" ".join(["#tick", f"{t:.3f}", *pids]) + "\n")
        self.kfd_tick_t = t

    # -- processes ---------------------------------------------------------------------
    def stat(self, pid) -> tuple | None:
        s = read(f"{self.proc}/{pid}/stat")
        if not s or ")" not in s:
            return None
        comm, f = s[s.index("(") + 1 : s.rindex(")")], s[s.rindex(")") + 2 :].split()
        # f[0] = field 3 (state): ppid 4, utime 14, stime 15, threads 20, start 22, rss 24, last CPU 39
        return comm, int(f[1]), int(f[11]) + int(f[12]), int(f[17]), int(f[19]), int(f[21]), int(f[36])

    def watched(self, key: tuple[int, int], comm: str) -> bool:
        """The process-title prefix or --watch on comm or command line (read again when comm changes)."""
        hit = self.wcache.get(key)
        if hit is None or hit[0] != comm:
            raw = read_bytes(f"{self.proc}/{key[0]}/cmdline")[:CMDLINE_MAX]
            cmd = raw.rstrip(b"\0").replace(b"\0", b" ").decode(errors="replace")
            w = comm.startswith(self.title[:15]) or cmd.startswith(self.title)
            w = w or bool(self.watch and (self.watch.search(comm) or self.watch.search(cmd)))
            hit = self.wcache[key] = (comm, w, cmd)
        return hit[1]

    def sched(self, t: float) -> None:
        busy, runq = set(), {}
        for name in os.listdir(self.proc):
            if name.isdigit():
                try:
                    self.sched_one(t, name, busy, runq)
                except STREAM_ERRORS:  # it exited mid-read
                    continue
        self.busy, self.runq = busy, runq
        self.cpu = {k: v for k, v in self.cpu.items() if v[0] == t}  # the live ones
        self.wcache = {k: v for k, v in self.wcache.items() if k in self.cpu}

    def sched_one(self, t: float, name: str, busy: set, runq: dict) -> None:
        st = self.stat(name)
        if st is None:
            return
        comm, _, ticks, threads, start, rss, cpu = st
        key = (int(name), start)
        prev, self.cpu[key] = self.cpu.get(key), (t, ticks)
        dt = t - prev[0] if prev else 0.0
        pct = (ticks - prev[1]) / CLK_TCK / dt * 100 if dt > 0 else 0.0
        if pct >= BUSY_PCT:
            busy.add(key)
        waits = []
        if key in self.busy or self.watched(key, comm):
            tasks = f"{self.proc}/{name}/task"
            for tid in os.listdir(tasks):
                ns = read(f"{tasks}/{tid}/schedstat").split()
                if len(ns) >= 2 and ns[1].isdigit():
                    k = (key, tid)
                    runq[k] = int(ns[1])
                    if k in self.runq and dt > 0:
                        waits.append(max(0, runq[k] - self.runq[k]) / 1e6 / dt)
        q, qmax = sum(waits), max(waits, default=0.0)
        if pct >= ROW_PCT or q >= ROW_RUNQ_MS:
            vals = (f"{pct:.1f}", f"{q:.1f}", f"{qmax:.1f}", threads, cpu, f"{rss * PAGE / GIB:.2f}")
            self.row("sched", f"{t:.3f}", key[0], text(comm), *vals)
            self.note(t, key[0], st)

    def note(self, t: float, pid: int, st: tuple | None = None) -> None:
        """procinfo: who a pid is, the first time a stream names it and when its comm changes."""
        try:
            st = st or self.stat(pid)
        except STREAM_ERRORS:  # it exited mid-read: no procinfo, the stream row stays
            return
        if st is None or (pid, st[4], st[0]) in self.seen:
            return
        self.seen.add((pid, st[4], st[0]))
        d = self.proc / str(pid)
        uid = read(d / "status").partition("\nUid:")[2].split()[:1] or ["?"]
        cgroup = (read(d / "cgroup").splitlines() or [""])[-1].rsplit("/", 1)[-1]
        watched = self.watched((pid, st[4]), st[0])
        cmd = self.wcache[(pid, st[4])][2]
        cmd = cmd if watched else cmd.split(" ", 1)[0].rsplit("/", 1)[-1]  # others: the program name only
        self.row("procinfo", f"{t:.3f}", pid, st[1], uid[0], st[4], text(st[0]), text(cgroup), text(cmd))


# -- the process ---------------------------------------------------------------------------
def stop_file_seen(path: Path) -> bool:
    """From a listing of its dir: on NFS a bare stat may trust a cached 'no such file' for a minute."""
    try:
        return path.name in os.listdir(path.parent)
    except OSError:
        return path.exists()


def identity() -> dict:
    out: dict = {"uid": os.getuid(), "euid": os.geteuid()}
    try:
        import pwd

        out["user"] = pwd.getpwuid(os.getuid()).pw_name
    except (ImportError, KeyError):
        out["user"] = None
    try:
        ino = os.stat("/proc/self/ns/pid").st_ino
        out["pid_ns_inode"], out["pid_ns"] = ino, "host" if ino == HOST_PID_NS else "container"
    except OSError:
        out["pid_ns_inode"], out["pid_ns"] = None, "unknown"
    return out


def write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def start_gpuclk(a: argparse.Namespace) -> tuple[subprocess.Popen | None, object]:
    g = Path(__file__).resolve().with_name("gpuclk_sampler.py")
    if a.no_gpuclk:
        return None, "off (--no-gpuclk)"
    if not g.exists():
        return None, f"not started: no {g.name} beside this file"
    # it stops on the same stop file, or when this pid is gone (watched in our own /proc)
    argv = [sys.executable, "-I", str(g), str(a.out), str(a.stop_file), "--with-pid", str(os.getpid()),
            "--every", str(a.every), "--sys", str(a.sys), "--proc", "/proc", "--host", a.host]
    p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return p, {"pid": p.pid}


def stop_gpuclk(p: subprocess.Popen, grace_s: float) -> int | None:
    try:
        return p.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        p.terminate()
    try:
        return p.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        p.kill()
        return p.wait()


class Account:
    """The sampler's own cost per tick, for its status file."""

    def __init__(self, every: float):
        self.every, self.ticks, self.late, self.max_gap = every, 0, 0, 0.0
        self.cpu_s = self.cpu_max = self.wall_s = self.wall_max = 0.0
        self.prev: float | None = None

    def add(self, m0: float, cpu: float, wall: float) -> None:
        if self.prev is not None:
            self.max_gap = max(self.max_gap, m0 - self.prev)
            self.late += m0 - self.prev > 2 * self.every
        self.prev, self.ticks = m0, self.ticks + 1
        self.cpu_s, self.cpu_max = self.cpu_s + cpu, max(self.cpu_max, cpu)
        self.wall_s, self.wall_max = self.wall_s + wall, max(self.wall_max, wall)

    def fields(self) -> dict:
        n = max(self.ticks, 1)
        ru = resource.getrusage(resource.RUSAGE_SELF)
        return {"ticks": self.ticks, "late_ticks": self.late, "max_gap_s": round(self.max_gap, 3),
                "tick_cpu_ms_mean": round(1e3 * self.cpu_s / n, 3), "tick_cpu_ms_max": round(1e3 * self.cpu_max, 3),
                "tick_wall_ms_mean": round(1e3 * self.wall_s / n, 3),
                "tick_wall_ms_max": round(1e3 * self.wall_max, 3),
                "cpu_s": round(ru.ru_utime + ru.ru_stime, 3), "max_rss_mib": round(ru.ru_maxrss / 1024, 1)}


def run(a: argparse.Namespace) -> int:
    status_path = a.out / f"sampler-{a.host}.json"
    info: dict = {"schema": SCHEMA, "host": a.host, "pid": os.getpid(), "argv": sys.argv,
                  "python": sys.version.split()[0], "proc": str(a.proc), "sys": str(a.sys), "every_s": a.every,
                  "watch": {"title_prefix": a.title_prefix, "regex": a.watch}, "status": "running",
                  "start_epoch": round(time.time(), 3), **identity()}
    try:
        os.setpriority(os.PRIO_PROCESS, 0, 19)
    except OSError as e:
        info["nice_error"] = str(e)
    info["nice"] = os.getpriority(os.PRIO_PROCESS, 0)
    got: list[str] = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda s, _f: got.append(signal.Signals(s).name))
    s = Sampler(a.out, a.host, a.proc, a.sys, a.title_prefix, a.watch or None)
    s.open()
    acct = Account(a.every)
    child, info["gpuclk"] = start_gpuclk(a)

    def status(**final) -> None:
        info.update(acct.fields(), rows=s.rows, errors=s.errors, nic=s.nic_info, gpus=sorted(set(s.cards.values())),
                    gpu_pauses=s.gpu_pauses, kfd=s.kfd_state or "read", now_epoch=round(time.time(), 3), **final)
        write_json(status_path, info)

    reason = None
    t_start = due = next_status = time.monotonic()
    try:
        while True:
            if got:
                reason = f"signal {got[0]}"
            elif stop_file_seen(a.stop_file):
                reason = "stop-file"
            elif a.duration and time.monotonic() - t_start >= a.duration:
                reason = "duration"
            if reason:
                break
            m0, c0 = time.monotonic(), time.process_time()
            s.tick(time.time())
            acct.add(m0, time.process_time() - c0, time.monotonic() - m0)
            if m0 >= next_status:
                status()
                next_status = m0 + STATUS_EVERY_S
            due = max(due + a.every, time.monotonic())  # a slow tick does not pile up
            time.sleep(max(due - time.monotonic(), 0.0))
    except Exception:  # noqa: BLE001 - the status file keeps why
        info["traceback"] = traceback.format_exc()
        reason = "failed"
    finally:
        s.close()
        if child is not None:
            info["gpuclk"]["rc"] = stop_gpuclk(child, 3.0 if reason == "stop-file" else 0.5)
        done = "failed" if reason == "failed" else "stopped"
        status(status=done, stop_reason=reason, stop_epoch=round(time.time(), 3))
    return 1 if reason == "failed" else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True, help="the run's telemetry dir")
    ap.add_argument("--stop-file", type=Path, required=True, help="stops when this file exists")
    ap.add_argument("--host", default=socket.gethostname(), help="<host> in the file names (the spec's host name)")
    ap.add_argument("--every", type=float, default=1.0, help="tick, s")
    ap.add_argument("--title-prefix", default=os.environ.get("ATOM_PROCESS_NAME_PREFIX") or "ATOM",
                    help="ATOM's process-title prefix (ATOM_PROCESS_NAME_PREFIX)")
    ap.add_argument("--watch", default=DEFAULT_WATCH,
                    help=f"regex on comm or command line of other watched processes ('' = none; default {DEFAULT_WATCH})")
    ap.add_argument("--no-gpuclk", action="store_true", help="do not start gpuclk_sampler.py")
    ap.add_argument("--duration", type=float, default=0.0, help="stop after this many s (0 = no limit)")
    ap.add_argument("--proc", type=Path, default=Path("/proc"))
    ap.add_argument("--sys", type=Path, default=Path("/sys"))
    a = ap.parse_args(argv)
    if a.every <= 0 or not re.fullmatch(r"[\w.-]+", a.host):
        ap.error("--every must be > 0 and --host a plain name ([A-Za-z0-9_.-])")
    try:
        re.compile(a.watch)
    except re.error as e:
        ap.error(f"--watch {a.watch!r}: {e}")
    a.out.mkdir(parents=True, exist_ok=True)
    return run(a)


if __name__ == "__main__":
    sys.exit(main())

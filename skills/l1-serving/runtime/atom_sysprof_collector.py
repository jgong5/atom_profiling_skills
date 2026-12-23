# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM sysprof per-node collector .

Standalone, stdlib only: copied into the run's runtime dir as `atom_sysprof_collector.py`
and run inside the server container, so it sees the engine's pid namespace:

    docker exec -d <ctr> python3 -I atom_sysprof_collector.py --out <node dir> \\
        --austin <austin bin> --tap <austin_tap.py> [--spans-dir <node dir>/spans | --title-prefix ATOM] \\
        [--rates model_worker=50,...] [--proc /proc] \\
        [--cpu-period 1] [--stop-file <path>] [--duration <s>] [--max-austin 32]

What it does
  * Lowers itself to SCHED_IDLE + nice 19 first; the taps and austin inherit both.
    No CPU pinning, no threads (one loop; PR_SET_PDEATHSIG needs a single thread).
  * A process is armed when its drain file spans-<host>-<pid>-<start_ticks>.bin (or
    the v1 name spans-<host>-<pid>.bin) appears in the spans dir
    (atom_sysprof_spans.py, read through drain.py). Only those pids are read or sampled, and only
    once the pid is shown to be the file's writer: it started no later than the
    name's start_ticks and before the file's last clock anchor, and /proc/<pid>/fd
    shows it holding the file (an unreadable fd dir proves nothing: skipped).
    role / title / ppid / stage /
    rank come from the drain header's JSON, else from /proc/<pid>/cmdline through
    the catalog's title patterns (atom_sysprof_catalog.ROLES).
    With --title-prefix (a recording whose servers run without the hook) the processes
    are instead those of --proc titled <prefix>:: (comm or command line) when the
    collector starts, each sampled as an armed one, its role from its title.
  * Per armed process: austin through the tap at its role's rate (Hz, 0 = none; the
    catalog's rates, --rates over them), at most --max-austin at once, a freed slot
    going to the waiting process of the lowest role order (the catalog's); /proc/<pid>/task/*/schedstat (stat where missing) and
    /proc/<pid>/stat every --cpu-period. A process that exits is closed out; a new one is picked up when
    its file appears; a pid seen again with another start time, or by a collector
    restarted on the same node dir, gets <pid>-r<n> file names.
  * Stops on --stop-file (looked up through a listing of its dir, so a file another
    NFS client created is seen at once), SIGTERM / SIGINT or --duration: SIGINT to
    every tap (austin writes its closing metadata), then the final CPU rows; taps
    still running near the end of --stop-timeout are SIGKILLed (their own process
    group), and the final collector.json lands within --stop-timeout of the stop.

Node dir (all streamed; a SIGKILLed collector leaves readable files, and its taps
get SIGINT through PR_SET_PDEATHSIG, so their MOJO streams still close; when
everything is SIGKILLed at once, docker rm -f, each file holds all but its last
second or so, possibly a torn last line or record):
  procs.jsonl        one line per discovered process: pid, ppid, role, title, host,
                     first_seen, key, stage, rank, start_ticks (/proc stat field 22,
                     clock ticks since boot; start_boot_s = start_ticks / clk_tck),
                     and its file names below
  samples/<key>.mojo (+ .mojo.idx, .mojo.end.json from the tap, .log)
  threads/<key>.csv  "# clk_tck=N", then epoch,tid,comm,ticks,cpu_ns,runq_ns,slices
                     from /proc/<pid>/task/<tid>/schedstat (on-CPU ns, run-queue wait
                     ns, time slices; ticks = floor(cpu_ns * clk_tck / 1e9); comm from
                     .../comm), or from .../stat (ticks = utime+stime, the last three
                     empty) where schedstat is missing. A row when a thread is first
                     seen, when its ticks or name change (preceded by its last
                     unchanged sample), and for every thread at stop: the deltas
                     between consecutive rows of a tid are exact. A thread unchanged
                     for HOT_IDLE reads is read every COLD_EVERY periods only
                     (pd-send ~2,200 threads, TP ~4,500).
  proc/<key>.csv     "# clk_tck=N", then epoch,ticks,threads,rss_kb (whole process)
  events.jsonl       discover / skip / austin start, exit, retry / proc exit / stop
  collector.json     self-accounting, rewritten every SNAPSHOT_S, every
                     STOPPING_SNAPSHOT_S while stopping ("stop_epoch" set) and at
                     the end ("status": "running" | "stopped")
  spans/             external drains copied from their verified file descriptors
                     at shutdown, before packaging. A failed or interrupted copy
                     is reported in collector.json's drain_archive and errors.
"""

from __future__ import annotations

import argparse
import contextlib
import fnmatch
import json
import os
import resource
import select
import signal
import socket
import stat
import subprocess
import sys
import time

_runtime = os.path.dirname(os.path.abspath(__file__))
if _runtime not in sys.path:
    sys.path.insert(0, _runtime)

import atom_sysprof_catalog as catalog  # noqa: E402
import daemon  # noqa: E402
import drain  # noqa: E402

try:
    import ctypes

    _LIBC = ctypes.CDLL(None, use_errno=True)
except (ImportError, OSError):  # a stripped image: taps then outlive a SIGKILLed collector
    _LIBC = None

UNKNOWN_ROLE_HZ = 5.0  # a role --rates does not name ("default=<hz>" overrides)
AUSTIN_ARGS = ("-P", "-f", "-g")  # pipe (the tap stamps reads), wall + idle + mem, GC
THREAD_COLS = "epoch,tid,comm,ticks,cpu_ns,runq_ns,slices"  # the last three: schedstat
HOT_IDLE = 5  # unchanged reads before a thread drops to the cold rotation
COLD_EVERY = 30  # a cold thread is read every this many periods
AUSTIN_ATTEMPTS = 3  # austin starts per process when one wrote no sample
MAX_FDS = 16384  # /proc stat fds kept open
SNAPSHOT_S = 10.0  # collector.json rewritten this often
LIST_EVERY_S = 10.0  # /proc/<pid>/task relisted at least this often,
LIST_GAP_S = 2.0  # and on a thread count change, at most this often
TAP_GRACE_S = 10.0  # a tap still running this long after its target exited gets SIGINT
KILL_RESERVE_S = 2.0  # of --stop-timeout, kept for SIGKILLing stuck taps and the last snapshot
STOPPING_SNAPSHOT_S = 5.0  # collector.json refreshed this often while stopping (a waiter's age check)
FAILED_MOJO_BYTES = 64  # a tap that ended with no more than this wrote no sample
MAX_ERRORS = 500
CLK = os.sysconf("SC_CLK_TCK")
PAGE_KB = os.sysconf("SC_PAGE_SIZE") // 1024
PR_SET_PDEATHSIG = 1


# --------------------------------------------------------------------- helpers
def parse_rates(text: str) -> dict[str, float]:
    rates: dict[str, float] = {}
    for spec in (catalog.default_rates(), text or ""):
        for item in filter(None, (s.strip() for s in spec.split(","))):
            role, sep, hz = item.partition("=")
            if not sep:
                raise ValueError(f"--rates item {item!r} is not role=hz")
            rates[role.strip()] = float(hz)
    return rates


def interval_us(hz: float) -> int:
    """austin -i for a rate; a whole-millisecond interval gets +7 us so the sampler
    walks across, rather than locks onto, a loop with a millisecond period."""
    iv = max(1, round(1e6 / hz))
    return iv + 7 if iv % 1000 == 0 else iv


def role_rank(role: str) -> int:
    return catalog.ROLES.get(role, {}).get("order", 1000)


def stat_fields(raw: bytes, n: int) -> tuple[bytes, list[bytes]]:
    """A /proc stat line -> (comm, fields 3..3+n); fields[k] is stat field k + 3."""
    i = raw.rfind(b")")
    return raw[raw.find(b"(") + 1 : i], raw[i + 2 :].split(None, n)


def read_stat(pid: int, proc: str = "/proc") -> list[bytes] | None:
    try:
        with open(f"{proc}/{pid}/stat", "rb") as f:
            raw = f.read(1024)
    except OSError:
        return None
    return stat_fields(raw, 22)[1] if raw else None


def read_cmdline(pid: int, proc: str) -> str:
    try:
        with open(f"{proc}/{pid}/cmdline", "rb") as f:
            raw = f.read(4096)
    except OSError:
        return ""
    return b" ".join(p for p in raw.split(b"\0") if p).decode(errors="replace").strip()[:256]


def read_drain_header(fd: int):
    """The last readable header of a drain file's last life: (fixed header tuple, meta dict),
    or None before the writer's first drain round."""
    st = {"corrupt": []}
    lives = drain.scan(fd, os.fstat(fd).st_size, st)
    if not lives:
        if st["corrupt"]:
            raise ValueError(st["corrupt"][0])
        return None
    meta, fixed, _ = drain.read_header(fd, lives[-1])
    return None if meta is None else (fixed, meta)


def holds_file(pid: int, path: str, proc: str, want: os.stat_result) -> bool | None:
    """Does pid hold path open (the drainer keeps its fd)? None: /proc/<pid>/fd unreadable."""
    try:
        fds = os.listdir(f"{proc}/{pid}/fd")
    except FileNotFoundError:
        return False
    except OSError:
        return None
    base = os.path.basename(path)
    for fd in fds:
        link = f"{proc}/{pid}/fd/{fd}"
        try:
            if base in os.readlink(link):
                st = os.stat(link)
                if (st.st_dev, st.st_ino) == (want.st_dev, want.st_ino):
                    return True
        except OSError:
            continue
    return False


def cpu_s_of(pid: int | None) -> float | None:
    fl = read_stat(pid) if pid else None
    return (int(fl[11]) + int(fl[12])) / CLK if fl else None


def child_pid(pid: int) -> int | None:
    try:
        with open(f"/proc/{pid}/task/{pid}/children") as f:
            kids = f.read().split()
    except OSError:
        return None
    return int(kids[0]) if kids else None


def read_json(path: str):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def file_size(path: str) -> int:
    try:
        return os.stat(path).st_size
    except OSError:
        return -1


# --------------------------------------------------------------------- one process
class Proc:
    """A sampled process: its identity, its CPU files and its austin tap."""

    def __init__(self, key, pid, start_ticks, rec, out, rate_hz, budget, proc):
        self.key, self.pid, self.start_ticks, self.rec = key, pid, start_ticks, rec
        self.role, self.stage, self.first_seen = rec["role"], rec.get("stage"), rec["first_seen"]
        self.rate_hz = rate_hz
        self.interval_us = interval_us(rate_hz) if rate_hz > 0 else None
        self.mojo = os.path.join(out, "samples", f"{key}.mojo")
        self.alive, self.exit_epoch, self.exit_mono, self.recheck_at = True, None, 0.0, 0.0
        self.tap = None
        self.austin = {"status": "off" if rate_hz <= 0 else "waiting", "attempts": 0}
        self.austin_pid, self.tap_started, self.not_before = None, None, 0.0
        self.task_dir = f"{proc}/{pid}/task"
        # schedstat: a third of stat's read cost (VM: 2.1-3.7 vs 6.0-7.6 us) and run-queue wait
        self.src = "schedstat" if os.path.exists(f"{proc}/{pid}/schedstat") else "stat"
        self.budget = budget  # [fds left], shared by every Proc
        self.stat_fd = os.open(f"{proc}/{pid}/stat", os.O_RDONLY)
        # open for the process's life, closed by close()
        self.tcsv = open(os.path.join(out, "threads", f"{key}.csv"), "w")  # noqa: SIM115
        self.pcsv = open(os.path.join(out, "proc", f"{key}.csv"), "w")  # noqa: SIM115
        self.tcsv.write(f"# clk_tck={CLK}\n{THREAD_COLS}\n")
        self.pcsv.write(f"# clk_tck={CLK}\nepoch,ticks,threads,rss_kb\n")
        self.tcsv.flush()
        self.pcsv.flush()
        # tid -> [fd, ticks, comm, epoch, pending, idle_reads, raw, comm_changed]
        self.th: dict[int, list] = {}
        self.hot: set[int] = set()
        self.order: list[int] = []
        self.cursor, self.nthreads, self.listed_at = 0, -1, -1e18
        self.reads = self.rows = self.max_threads = 0

    # -- CPU ---------------------------------------------------------------
    def sample(self, now: float, mono: float, cold_every: int, full: bool = False) -> bool:
        """One period: whole-process stat, then hot threads + a slice of the cold ones.
        False when the process is gone (or the pid now belongs to another one)."""
        try:
            raw = os.pread(self.stat_fd, 1024, 0)
        except OSError:
            raw = b""
        if not raw:
            return False
        fl = stat_fields(raw, 22)[1]
        if fl[0] in (b"Z", b"X") or int(fl[19]) != self.start_ticks:
            return False
        nthreads = int(fl[17])
        self.pcsv.write(f"{now:.3f},{int(fl[11]) + int(fl[12])},{nthreads},{int(fl[21]) * PAGE_KB}\n")
        since = mono - self.listed_at
        if full or since >= LIST_EVERY_S or (nthreads != self.nthreads and since >= LIST_GAP_S):
            self._list_tasks(mono)
            self.nthreads = nthreads
        rows: list[str] = []
        for tid in list(self.th) if full else self._due(cold_every):
            self._read_thread(tid, now, rows)
        if rows:
            self.tcsv.write("".join(rows))
            self.rows += len(rows)
        self.tcsv.flush()
        self.pcsv.flush()
        return True

    def _comm(self, tid: int) -> bytes:
        try:
            with open(f"{self.task_dir}/{tid}/comm", "rb") as f:
                return f.read(64).rstrip(b"\n")
        except OSError:
            return b""

    def _list_tasks(self, mono: float) -> None:
        """New and gone threads; with schedstat, also the names of the hot ones."""
        try:
            tids = {int(t) for t in os.listdir(self.task_dir)}
        except OSError:
            return
        for tid in [t for t in self.th if t not in tids]:
            self._drop(tid)
        if self.src == "schedstat":
            for tid in self.hot:
                e = self.th[tid]
                comm = self._comm(tid)
                if comm and comm != e[2] and e[1] is not None:
                    e[2], e[7] = comm, True
        for tid in tids.difference(self.th):
            fd = None
            if self.budget[0] > 0:
                try:
                    fd = os.open(f"{self.task_dir}/{tid}/{self.src}", os.O_RDONLY)
                    self.budget[0] -= 1
                except OSError:
                    continue  # exited since the listing
            comm = self._comm(tid) if self.src == "schedstat" else b""
            self.th[tid] = [fd, None, comm, 0.0, False, 0, b"", False]
            self.hot.add(tid)  # read next period, then cold once idle
        self.order = sorted(self.th)
        self.cursor = self.cursor % len(self.order) if self.order else 0
        self.listed_at = mono
        self.max_threads = max(self.max_threads, len(self.th))

    def _due(self, cold_every: int) -> list[int]:
        due = list(self.hot)
        n_cold = len(self.th) - len(self.hot)
        want, n, i, scanned = -(-n_cold // cold_every), len(self.order), self.cursor, 0
        while want > 0 and scanned < n:
            tid = self.order[i]
            i, scanned = (i + 1) % n, scanned + 1
            if tid not in self.hot and tid in self.th:
                due.append(tid)
                want -= 1
        self.cursor = i
        return due

    def _read_thread(self, tid: int, now: float, rows: list[str]) -> None:
        """A row when ticks or the name change (after the last unchanged sample, if one
        was skipped); a thread unchanged for HOT_IDLE reads drops to the cold rotation."""
        e = self.th[tid]
        try:
            if e[0] is not None:
                raw = os.pread(e[0], 512, 0)
            else:
                fd = os.open(f"{self.task_dir}/{tid}/{self.src}", os.O_RDONLY)
                try:
                    raw = os.pread(fd, 512, 0)
                finally:
                    os.close(fd)
        except OSError:
            raw = b""
        self.reads += 1
        if not raw:
            self._drop(tid)
            return
        if self.src == "schedstat":  # "cpu_ns runq_ns slices"
            ticks, comm = int(raw.split(None, 1)[0]) * CLK // 1_000_000_000, e[2]
        else:
            comm, fl = stat_fields(raw, 13)
            ticks = int(fl[11]) + int(fl[12])
        if e[1] is None:  # first read: one more, and an idle thread goes cold
            rows.append(self._row(now, tid, comm, ticks, raw))
            e[1:] = [ticks, comm, now, False, HOT_IDLE - 1, raw, False]
        elif ticks != e[1] or comm != e[2] or e[7]:
            if e[4]:
                rows.append(self._row(e[3], tid, e[2], e[1], e[6]))
            rows.append(self._row(now, tid, comm, ticks, raw))
            e[1:] = [ticks, comm, now, False, 0, raw, False]
            self.hot.add(tid)
        else:
            e[3], e[4], e[5], e[6] = now, True, e[5] + 1, raw
            if e[5] >= HOT_IDLE:
                self.hot.discard(tid)

    def _row(self, epoch: float, tid: int, comm: bytes, ticks: int, raw: bytes) -> str:
        name = comm.decode(errors="replace").replace(",", " ").replace("\n", " ")
        if self.src == "schedstat":
            cpu, runq, slices = raw.split()[:3]
            return f"{epoch:.3f},{tid},{name},{ticks},{int(cpu)},{int(runq)},{int(slices)}\n"
        return f"{epoch:.3f},{tid},{name},{ticks},,,\n"

    def _drop(self, tid: int) -> None:
        e = self.th.pop(tid)
        self.hot.discard(tid)
        if e[0] is not None:
            os.close(e[0])
            self.budget[0] += 1

    def close(self) -> None:
        """Pending rows (each thread's last unchanged sample), then the fds and files."""
        rows = [self._row(e[3], tid, e[2], e[1], e[6]) for tid, e in self.th.items() if e[4]]
        for tid in list(self.th):
            self._drop(tid)
        if rows:
            self.tcsv.write("".join(rows))
            self.rows += len(rows)
        for f in (self.tcsv, self.pcsv):
            f.close()
        os.close(self.stat_fd)

    def stats(self) -> dict:
        d = {"role": self.role, "title": self.rec["title"], "alive": self.alive,
             "first_seen": self.first_seen, "exit_epoch": self.exit_epoch, "cpu_source": self.src,
             "max_threads": self.max_threads, "stat_reads": self.reads, "csv_rows": self.rows,
             "austin": dict(self.austin, rate_hz=self.rate_hz, interval_us=self.interval_us)}
        if self.tap is not None and self.tap.poll() is None:
            aus = self.austin_pid if self.austin_pid and child_pid(self.tap.pid) == self.austin_pid else None
            d["austin"]["live_cpu_s"] = cpu_s_of(aus)
            d["austin"]["live_tap_cpu_s"] = cpu_s_of(self.tap.pid)
        return d


# --------------------------------------------------------------------- collector
class Collector:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.out = a.out
        self.spans_dir = a.spans_dir or os.path.join(a.out, "spans")
        self.host = a.host or socket.gethostname()
        self.rates = parse_rates(a.rates)
        self.procs: dict[str, Proc] = {}  # key -> every process seen
        self.active: dict[str, Proc] = {}  # key -> processes still running
        self.by_file: dict[str, str] = {}  # drain file name -> key of its latest writer
        self.drain_fds: dict[str, int] = {}  # verified external drains, pinned until shutdown
        self.drain_archive: dict[str, dict] = {}
        self.skipped: dict[str, dict] = {}  # drain file name -> why it is not sampled
        self.awaiting: dict[str, float] = {}  # drain files with no header yet
        self.pending: list[str] = []  # keys waiting for an austin slot
        self.taps: dict[str, Proc] = {}  # keys with a running tap
        self.errors: list[dict] = []
        self.errors_dropped = 0
        self.counters = {"loops": 0, "discover_rounds": 0, "cpu_rounds": 0,
                         "austin_started": 0, "max_concurrent_austin": 0, "cpu_late_s": 0.0}
        self.austin_cpu_s = self.tap_cpu_s = 0.0
        self.sched: dict = {}
        self.signals: list[str] = []
        self.stopping = False
        self.start_epoch = time.time()
        self.start_mono = time.monotonic()
        self.end_epoch: float | None = None
        self.stop_epoch: float | None = None
        self.stop_reason: str | None = None
        self.next_stop_check = 0.0
        self.budget = [0]
        self.my_pid = os.getpid()
        self.austin_ok = self._check_austin()
        self.child_env = {k: v for k, v in os.environ.items()
                          if not k.startswith(("ATOM_SYSPROF", "PYTHON"))}

    # -- setup -------------------------------------------------------------
    def _check_austin(self) -> bool:
        missing = [p for p in (self.a.austin, self.a.tap) if not p or not os.path.exists(p)]
        if not missing and not os.access(self.a.austin, os.X_OK):
            missing = [f"{self.a.austin} (not executable)"]
        if missing:
            self.sched["austin_disabled"] = f"missing: {missing}"
        return not missing

    def _raise_nofile(self) -> None:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if hard != resource.RLIM_INFINITY and soft < hard:
            try:
                resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
                soft = hard
            except (OSError, ValueError):
                pass
        self.budget[0] = max(0, min(MAX_FDS, soft - 512))
        self.sched["fd_budget"] = self.budget[0]

    def _open_outputs(self) -> None:
        for d in ("samples", "threads", "proc"):
            os.makedirs(os.path.join(self.out, d), exist_ok=True)
        prev = os.path.join(self.out, "collector.json")
        if os.path.exists(prev):  # a restarted collector keeps the last one's accounting
            os.replace(prev, os.path.join(self.out, f"collector.prev-{int(self.start_epoch)}.json"))
        # open for the collector's life; line writes are flushed as they happen
        self.procs_f = open(os.path.join(self.out, "procs.jsonl"), "a")  # noqa: SIM115
        self.events_f = open(os.path.join(self.out, "events.jsonl"), "a")  # noqa: SIM115

    # -- records -----------------------------------------------------------
    def event(self, ev: str, **kw) -> None:
        self.events_f.write(json.dumps({"t": round(time.time(), 3), "ev": ev, **kw}) + "\n")
        self.events_f.flush()

    def error(self, what: str, **kw) -> None:
        if len(self.errors) < MAX_ERRORS:
            self.errors.append({"t": round(time.time(), 3), "what": what, **kw})
        else:
            self.errors_dropped += 1
        self.event("error", what=what, **kw)

    def skip(self, name: str, path: str, reason: str, mono: float) -> None:
        prev = self.skipped.get(name)
        self.skipped[name] = {"reason": reason, "size": file_size(path), "recheck_at": mono + 30}
        self.awaiting.pop(name, None)
        if prev is None or prev["reason"] != reason:
            self.event("skip", file=name, reason=reason)

    # -- discovery ---------------------------------------------------------
    def discover(self, now: float, mono: float) -> None:
        self.counters["discover_rounds"] += 1
        try:
            names = os.listdir(self.spans_dir)
        except FileNotFoundError:
            return
        except OSError as e:
            self.error(f"listdir {self.spans_dir}: {e}")
            return
        found = []
        for n in names:
            if (got := drain.parse_drain_name(n, self.host)) is not None:
                found.append((got[0], n, got[1]))
            elif fnmatch.fnmatchcase(n, drain.DRAIN_GLOB) and n not in self.skipped:
                self.skip(n, os.path.join(self.spans_dir, n), f"not a drain file of host {self.host}", mono)
        for pid, name, life in sorted(found):  # parents (lower pids) first: a runner finds its stage
            path = os.path.join(self.spans_dir, name)
            key = self.by_file.get(name)
            if key is not None:
                p = self.procs[key]
                if p.alive or mono < p.recheck_at or life is not None:
                    continue  # a new name's pid, once reused, writes another file
                p.recheck_at = mono + 5
                life_now = daemon.start_ticks(pid, self.a.proc)  # its writer exited: has the pid come back (reuse)?
                if life_now is None or life_now == p.start_ticks:
                    continue
            if name in self.skipped:
                sk = self.skipped[name]
                if mono < sk["recheck_at"] or file_size(path) == sk["size"]:
                    continue  # nothing new written since the verdict
            self._arm(name, path, pid, life, now, mono)

    def _arm(self, name: str, path: str, pid: int, life: int | None, now: float, mono: float) -> None:
        fd = None
        try:
            # Never open a FIFO or follow a candidate symlink. Every identity check
            # and the eventual copy use this fd, including after the writer exits.
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError("not a regular drain file")
            hdr = read_drain_header(fd)
            self._arm_drain(name, path, fd, st, hdr, pid, life, now, mono)
        except (OSError, ValueError) as e:
            self.skip(name, path, f"unreadable drain file: {e}", mono)
        finally:
            if fd is not None and fd not in self.drain_fds.values():
                os.close(fd)

    def _arm_drain(self, name: str, path: str, fd: int, st: os.stat_result, hdr,
                   pid: int, life: int | None, now: float, mono: float) -> None:
        if hdr is None:
            self.awaiting.setdefault(name, now)  # the writer drains ~1 s after arming
            return None
        fixed, meta = hdr
        if fixed[2] != pid:
            return self.skip(name, path, f"header pid {fixed[2]} != file pid", mono)
        fl = read_stat(pid, self.a.proc)
        if fl is None:
            return self.skip(name, path, "no such process", mono)
        start_ticks = int(fl[19])
        if life is not None and start_ticks > life:  # == : the writer; < : the name's boot-time fallback
            return self.skip(name, path, f"pid reused: started at tick {start_ticks}, the writer at {life}", mono)
        if start_ticks * 1e9 / CLK > fixed[7] + 2e9 / CLK:  # boot0 of the last anchor
            return self.skip(name, path, "pid started after the file's last anchor (reused)", mono)
        held = holds_file(pid, path, self.a.proc, st)
        if held is not True:  # None: /proc/<pid>/fd unreadable (another pid namespace or user)
            why = "pid does not hold the file open" if held is False else "cannot prove the pid holds the file"
            return self.skip(name, path, why, mono)
        self.awaiting.pop(name, None)
        self.skipped.pop(name, None)
        source, root = os.path.realpath(path), os.path.realpath(self.out)
        external = os.path.commonpath((source, root)) != root
        found = {"drain": os.path.join("spans", name) if external else os.path.relpath(source, root)}
        if external:
            found["drain_source"] = source
        try:
            key = self.by_file[name] = self._track(pid, fl, meta, now, found)
        except OSError as e:
            return self.skip(name, path, f"process vanished while opening /proc: {e}", mono)
        if external:
            self.drain_fds[key] = fd
            self.drain_archive[key] = {"status": "pending", "source": source, "drain": found["drain"],
                                       "device": st.st_dev, "inode": st.st_ino}
        return None

    def archive_drains(self, deadline: float) -> None:
        """Snapshot only verified external drains under this node's pack subtree.

        Each copy stops at the size sampled from its pinned source fd. A partial
        copy is never published. Output directory fds and atomic replacement keep
        symlinks out of the destination, without reopening an external source path.
        """
        for key, fd in list(self.drain_fds.items()):
            item = self.drain_archive[key]
            name = os.path.basename(item["drain"])
            tmp = f".{name}.{self.my_pid}.tmp"
            root_fd = out_fd = None
            created = False
            try:
                root_fd = os.open(self.out, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                with contextlib.suppress(FileExistsError):
                    os.mkdir("spans", dir_fd=root_fd)
                out_fd = os.open("spans", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd)
                size, pos = os.fstat(fd).st_size, 0
                dest = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=out_fd)
                created = True
                with os.fdopen(dest, "wb") as f:
                    next_snap = time.monotonic() + STOPPING_SNAPSHOT_S
                    while pos < size:
                        if time.monotonic() >= deadline:
                            raise TimeoutError("span copy exceeded collector stop timeout")
                        buf = os.pread(fd, min(1 << 20, size - pos), pos)
                        if not buf:
                            raise OSError(f"drain cut short at {pos} of {size} bytes")
                        f.write(buf)
                        pos += len(buf)
                        if time.monotonic() >= next_snap:
                            self.snapshot()
                            next_snap = time.monotonic() + STOPPING_SNAPSHOT_S
                os.replace(tmp, name, src_dir_fd=out_fd, dst_dir_fd=out_fd)
                created = False
                item.update(status="saved", bytes=size)
                self.event("drain_archived", key=key, drain=item["drain"], bytes=size)
            except OSError as e:
                item.update(status="failed", error=str(e))
                self.error(f"span archive failed: {e}", key=key, drain=item["drain"])
            finally:
                if created:
                    with contextlib.suppress(OSError):
                        os.unlink(tmp, dir_fd=out_fd)
                for opened in (out_fd, root_fd, fd):
                    if opened is not None:
                        os.close(opened)
                del self.drain_fds[key]

    def discover_titled(self, now: float) -> None:
        """Each live process of --proc titled <--title-prefix>:: (comm or command line, as the node sampler watches),
        parents (lower pids) first. A zombie keeps its comm but runs nothing: it is skipped."""
        for pid in sorted(int(n) for n in os.listdir(self.a.proc) if n.isdigit()):
            try:
                with open(f"{self.a.proc}/{pid}/stat", "rb") as f:
                    comm, fl = stat_fields(f.read(1024), 22)
            except OSError:  # exited since the listing
                continue
            title = read_cmdline(pid, self.a.proc)
            if len(fl) > 19 and fl[0] != b"Z" and daemon.titled(self.a.title_prefix, comm.decode(errors="replace"), title):
                with contextlib.suppress(OSError):
                    self._track(pid, fl, {"title": title}, now, {})

    def _track(self, pid: int, fl: list[bytes], meta: dict, now: float, found: dict) -> str:
        """Sample pid from now on: its procs.jsonl line (with `found`, how it was found), CPU files and austin slot;
        its key. OSError: it exited before its /proc files opened."""
        start_ticks = int(fl[19])
        title = meta.get("title") or read_cmdline(pid, self.a.proc)
        guess = catalog.match_title(title)
        role = meta.get("role") or guess.get("role") or "unknown"
        ppid = meta.get("ppid") or int(fl[1])
        stage = _first(meta.get("stage"), meta.get("pp_rank"), guess.get("stage"))
        rank = _first(meta.get("rank"), meta.get("tp_rank"), guess.get("rank"))
        if stage is None and role == "model_worker":
            parent = next((q for q in self.active.values() if q.pid == ppid), None)
            stage = parent.stage if parent is not None else None
        key = self._new_key(pid)
        rate = self.rates.get(role, self.rates.get("default", UNKNOWN_ROLE_HZ)) if self.austin_ok else 0.0
        rec = {"pid": pid, "ppid": ppid, "role": role, "title": title,
               "host": meta.get("host") or self.host, "first_seen": round(now, 3), "key": key,
               "role_from": "header" if meta.get("role") else ("title" if guess else "none"),
               "start_ticks": start_ticks, "start_boot_s": round(start_ticks / CLK, 2), **found,
               "threads_csv": f"threads/{key}.csv", "proc_csv": f"proc/{key}.csv",
               "mojo": f"samples/{key}.mojo" if rate > 0 else None,
               "austin_hz": rate, "austin_interval_us": interval_us(rate) if rate > 0 else None}
        if stage is not None:
            rec["stage"] = stage
        if rank is not None:
            rec["rank"] = rank
        p = Proc(key, pid, start_ticks, rec, self.out, rate, self.budget, self.a.proc)
        self.procs[key] = self.active[key] = p
        self.procs_f.write(json.dumps(rec) + "\n")
        self.procs_f.flush()
        self.event("discover", key=key, pid=pid, role=role, title=title)
        if rate > 0:
            self.pending.append(key)
        return key

    def _new_key(self, pid: int) -> str:
        """<pid>, else <pid>-r<n>: never a key whose files exist (a reused pid, or a
        collector restarted on the same node dir; procs.jsonl's start_boot_s tells
        one process seen twice from two processes)."""
        n = 0
        while True:
            key = str(pid) if n == 0 else f"{pid}-r{n}"
            if key not in self.procs and not os.path.exists(os.path.join(self.out, "threads", f"{key}.csv")):
                return key
            n += 1

    # -- austin ------------------------------------------------------------
    def _child_setup(self) -> None:
        """preexec_fn of a tap: SIGINT when the collector dies, even by SIGKILL."""
        if _LIBC is not None:
            _LIBC.prctl(PR_SET_PDEATHSIG, int(signal.SIGINT), 0, 0, 0)
        if os.getppid() != self.my_pid:  # died before prctl took
            os.kill(os.getpid(), signal.SIGINT)

    def schedule_austin(self, now: float, mono: float) -> None:
        while self.pending and len(self.taps) < self.a.max_austin and not self.stopping:
            ready = [k for k in self.pending if self.procs[k].not_before <= mono]
            if not ready:
                return
            key = min(ready, key=lambda k: (role_rank(self.procs[k].role), self.procs[k].first_seen))
            self.pending.remove(key)
            self._start_tap(self.procs[key], now, mono)

    def _start_tap(self, p: Proc, now: float, mono: float) -> None:
        if not p.alive or daemon.start_ticks(p.pid, self.a.proc) != p.start_ticks:
            p.austin["status"] = "target exited before a slot"
            return
        cmd = [sys.executable, "-I", self.a.tap, p.mojo, "--", self.a.austin, *AUSTIN_ARGS,
               "-i", f"{p.interval_us}us", "-p", str(p.pid)]
        try:
            with open(p.mojo[: -len(".mojo")] + ".log", "ab") as log:
                # its own process group (tap + austin): a stop's SIGKILL never reaches a recycled pid
                p.tap = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log,
                                         stderr=subprocess.STDOUT, close_fds=True,
                                         env=self.child_env, start_new_session=True,
                                         preexec_fn=self._child_setup)  # noqa: PLW1509 (no threads)
        except (OSError, subprocess.SubprocessError) as e:
            p.austin["status"] = "spawn failed"
            self.error(f"tap spawn: {e}", key=p.key)
            return
        p.tap_started, p.austin_pid = mono, None
        p.austin.update(status="running", start_epoch=round(now, 3), attempts=p.austin["attempts"] + 1)
        self.taps[p.key] = p
        self.counters["austin_started"] += 1
        self.counters["max_concurrent_austin"] = max(self.counters["max_concurrent_austin"], len(self.taps))
        self.event("austin_start", key=p.key, pid=p.pid, role=p.role, interval_us=p.interval_us,
                   tap_pid=p.tap.pid)

    def reap_taps(self, now: float, mono: float) -> None:
        for key, p in list(self.taps.items()):
            rc = p.tap.poll()
            if rc is None:
                if p.austin_pid is None:  # only of a live tap: a reaped one's pid can be recycled
                    p.austin_pid = child_pid(p.tap.pid)
                if not p.alive and not p.austin.get("sigint") and mono - p.exit_mono > TAP_GRACE_S:
                    p.tap.send_signal(signal.SIGINT)  # austin should have ended with its target
                    p.austin["sigint"] = round(now, 3)
                continue
            del self.taps[key]
            end = read_json(p.mojo + ".end.json") or {}
            self.austin_cpu_s += end.get("austin_cpu_s", 0.0)
            self.tap_cpu_s += end.get("tap_cpu_s", 0.0)
            size = file_size(p.mojo)
            p.austin.update(end_epoch=round(now, 3), tap_rc=rc, austin_rc=end.get("rc"),
                            austin_cpu_s=(p.austin.get("austin_cpu_s") or 0) + end.get("austin_cpu_s", 0),
                            tap_cpu_s=(p.austin.get("tap_cpu_s") or 0) + end.get("tap_cpu_s", 0),
                            mojo_bytes=size, ran_s=round(mono - p.tap_started, 3))
            no_samples = size <= FAILED_MOJO_BYTES
            if no_samples and p.alive and not self.stopping and p.austin["attempts"] < AUSTIN_ATTEMPTS:
                p.austin["status"] = "retry"
                p.not_before = mono + 5.0 * p.austin["attempts"]
                self.pending.append(key)
                self.event("austin_retry", key=key, tap_rc=rc, austin_rc=end.get("rc"))
                continue
            p.austin["status"] = "failed (no samples)" if no_samples else "ended"
            if no_samples:
                self.error("austin wrote no samples (see the .log)", key=key, austin_rc=end.get("rc"))
            self.event("austin_exit", key=key, tap_rc=rc, austin_rc=end.get("rc"), mojo_bytes=size,
                       austin_cpu_s=end.get("austin_cpu_s"))

    # -- CPU ---------------------------------------------------------------
    def sample_cpu(self, now: float, mono: float, full: bool = False) -> None:
        self.counters["cpu_rounds"] += 1
        for key, p in list(self.active.items()):
            try:
                alive = p.sample(now, mono, COLD_EVERY, full)
            except (OSError, ValueError, IndexError) as e:
                self.error(f"cpu sample: {e!r}", key=key)
                alive = False
            if not alive:
                self.proc_exit(p, now, mono)

    def proc_exit(self, p: Proc, now: float, mono: float) -> None:
        p.alive, p.exit_epoch, p.exit_mono = False, round(now, 3), mono
        p.close()
        del self.active[p.key]
        if p.key in self.pending:
            self.pending.remove(p.key)
            p.austin["status"] = "target exited before a slot"
        self.event("proc_exit", key=p.key, pid=p.pid, role=p.role)

    # -- self-accounting ---------------------------------------------------
    def snapshot(self, final: bool = False) -> None:
        now = time.time()
        ru_s = resource.getrusage(resource.RUSAGE_SELF)
        ru_c = resource.getrusage(resource.RUSAGE_CHILDREN)
        wall = (self.end_epoch or now) - self.start_epoch
        own = ru_s.ru_utime + ru_s.ru_stime
        live = [p.stats()["austin"] for p in self.taps.values()]
        doc = {
            "status": "stopped" if final else "running", "host": self.host, "pid": os.getpid(),
            "argv": sys.argv, "start_epoch": round(self.start_epoch, 3),
            "end_epoch": round(self.end_epoch, 3) if self.end_epoch else None,
            "stop_epoch": round(self.stop_epoch, 3) if self.stop_epoch else None,
            "snapshot_epoch": round(now, 3), "wall_s": round(wall, 3), "stop_reason": self.stop_reason,
            "self_cpu_s": round(own, 3), "self_cpu_core_pct": round(100 * own / max(wall, 1e-9), 3),
            "self_maxrss_kb": ru_s.ru_maxrss,
            "children_cpu_s": round(ru_c.ru_utime + ru_c.ru_stime, 3),  # reaped taps + their austin
            "austin_cpu_s": round(self.austin_cpu_s, 3), "tap_cpu_s": round(self.tap_cpu_s, 3),
            "austin_live_cpu_s": round(sum(d.get("live_cpu_s") or 0 for d in live), 3),
            "sched": self.sched, "spans_dir": self.spans_dir,
            "drain_archive": self.drain_archive,
            "config": {"rates_hz": self.rates, "max_austin": self.a.max_austin,
                       "austin_args": list(AUSTIN_ARGS), "cpu_period_s": self.a.cpu_period,
                       "cold_every": COLD_EVERY, "hot_idle": HOT_IDLE, "clk_tck": CLK,
                       "austin": self.a.austin, "tap": self.a.tap, "duration_s": self.a.duration,
                       "stop_file": self.a.stop_file},
            "counters": self.counters, "pending_austin": list(self.pending),
            "procs": {k: p.stats() for k, p in self.procs.items()},
            "skipped": {n: s["reason"] for n, s in self.skipped.items()},
            "awaiting_header": sorted(self.awaiting),
            "errors": self.errors, "errors_dropped": self.errors_dropped,
        }
        try:
            daemon.write_json(os.path.join(self.out, "collector.json"), doc)
        except OSError as e:
            self.error(f"collector.json: {e}")

    # -- main loop ---------------------------------------------------------
    def _stop_reason(self, mono: float) -> str | None:
        if self.signals:
            return f"signal {self.signals[0]}"
        if self.a.stop_file and mono >= self.next_stop_check:
            self.next_stop_check = mono + 0.5
            if daemon.stop_file_seen(self.a.stop_file):
                return "stop-file"
        if self.a.duration and mono - self.start_mono >= self.a.duration:
            return "duration"
        return None

    def run(self) -> int:
        self.sched.update(daemon.lower_priority())
        self._raise_nofile()
        self._open_outputs()
        rfd, wfd = os.pipe()
        os.set_blocking(rfd, False)
        os.set_blocking(wfd, False)
        signal.set_wakeup_fd(wfd)
        self.signals = daemon.stop_signals()
        signal.signal(signal.SIGHUP, signal.SIG_IGN)  # a closing exec session is not a stop
        self.event("start", pid=os.getpid(), host=self.host, spans_dir=self.spans_dir, sched=self.sched)
        self.snapshot()
        period = self.a.cpu_period
        mono = time.monotonic()
        next_disc = next_cpu = mono
        if self.a.title_prefix:  # ponytail: titles read once, at the start (a full /proc scan); a process started
            self.discover_titled(time.time())  # later is not sampled: rescan when servers restart mid-phase
            next_disc = float("inf")
        next_snap = mono + SNAPSHOT_S
        while True:
            mono, now = time.monotonic(), time.time()
            self.stop_reason = self._stop_reason(mono)
            if self.stop_reason:
                break
            self.counters["loops"] += 1
            if mono >= next_disc:
                self.discover(now, mono)
                next_disc = mono + 1.0
            if mono >= next_cpu:
                self.sample_cpu(now, mono)
                late = mono - next_cpu
                self.counters["cpu_late_s"] = round(max(self.counters["cpu_late_s"], late), 3)
                next_cpu = daemon.next_due(next_cpu, period)
            self.reap_taps(now, mono)
            self.schedule_austin(now, mono)
            if mono >= next_snap:
                self.snapshot()
                next_snap = mono + SNAPSHOT_S
            wait = min(next_disc, next_cpu, next_snap, mono + 0.5) - time.monotonic()
            if wait > 0 and select.select([rfd], [], [], wait)[0]:
                try:
                    os.read(rfd, 512)  # a signal woke us: drain the wakeup fd
                except BlockingIOError:
                    pass
        self.shutdown()
        return 0

    def shutdown(self) -> None:
        """Everything within --stop-timeout: SIGINT to the taps, the final CPU rows while
        they close, then SIGKILL to the process group of any tap still running
        KILL_RESERVE_S before the end, and the final collector.json."""
        self.stopping = True
        start = time.monotonic()
        deadline = start + self.a.stop_timeout
        self.stop_epoch = now = time.time()
        self.event("stop", reason=self.stop_reason)
        for p in self.taps.values():
            p.tap.send_signal(signal.SIGINT)  # the tap forwards it; austin closes its stream
            p.austin["sigint"] = round(now, 3)
        self.sample_cpu(now, start, full=True)  # every thread's last row
        self.snapshot()  # still "running", with stop_epoch: a waiter keeps waiting
        wait_until = deadline - min(KILL_RESERVE_S, self.a.stop_timeout / 2)
        next_snap = time.monotonic() + STOPPING_SNAPSHOT_S
        while self.taps and time.monotonic() < wait_until:
            time.sleep(0.1)
            self.reap_taps(time.time(), time.monotonic())
            if time.monotonic() >= next_snap:
                self.snapshot()
                next_snap = time.monotonic() + STOPPING_SNAPSHOT_S
        for p in list(self.taps.values()):
            self.error("tap did not stop on SIGINT: killed", key=p.key)
            try:  # the tap leads its own group and is not reaped yet: the group cannot be another's
                os.killpg(p.tap.pid, signal.SIGKILL)
            except OSError:
                pass
        for p in list(self.taps.values()):
            try:
                p.tap.wait(timeout=max(0.1, deadline - time.monotonic() - 0.5))
            except subprocess.TimeoutExpired:
                self.error("tap did not exit on SIGKILL", key=p.key)
        self.reap_taps(time.time(), time.monotonic())
        for p in list(self.active.values()):
            p.close()
        self.archive_drains(deadline)
        self.end_epoch = time.time()
        self.event("stopped", reason=self.stop_reason, shutdown_s=round(time.monotonic() - start, 3))
        self.snapshot(final=True)


def _first(*vals):
    return next((v for v in vals if v is not None), None)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    ap.add_argument("--out", required=True, help="node dir")
    where = ap.add_mutually_exclusive_group()
    where.add_argument("--spans-dir", help="drain files (default <out>/spans)")
    where.add_argument("--title-prefix", help="sample the processes titled <prefix>:: instead of drain files' writers")
    ap.add_argument("--proc", default="/proc", help="procfs of the processes sampled")
    ap.add_argument("--austin", help="austin binary")
    ap.add_argument("--tap", help="austin_tap.py")
    ap.add_argument("--rates", default="", help="role=Hz,... (over the catalog's; 0 = none)")
    ap.add_argument("--cpu-period", type=float, default=1.0, help="s between /proc reads")
    ap.add_argument("--stop-file", help="stop when this path exists")
    ap.add_argument("--duration", type=float, default=0.0, help="stop after this many s (0 = never)")
    ap.add_argument("--max-austin", type=int, default=32, help="austin processes at once")
    ap.add_argument("--stop-timeout", type=float, default=20.0,
                    help="s from the stop to the final collector.json (stuck taps SIGKILLed before)")
    ap.add_argument("--host", help="host name in drain file names (default: this host)")
    a = ap.parse_args(argv)
    if a.cpu_period <= 0 or a.max_austin < 0 or a.stop_timeout <= 0:
        ap.error("--cpu-period > 0, --max-austin >= 0, --stop-timeout > 0")
    os.makedirs(a.out, exist_ok=True)
    return Collector(a).run()


if __name__ == "__main__":
    sys.exit(main())

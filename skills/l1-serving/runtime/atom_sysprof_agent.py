# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""atom_sysprof_agent.py: the one program the sysprof driver runs on a host or node, through the user's exec prefix.

    <host.exec> [<node.exec>] python3 -I <run>/runtime/atom_sysprof_agent.py [--run <run>] <command> [options]

Stdlib only, Python >= 3.10, one file: `python3 -I` puts no sibling module on sys.path; the scripts it starts
(node sampler, scraper, collector) sit beside it. <run> defaults to the parent of this file's directory. Each
command prints one JSON object ("ok" true or false, "error" on a refusal) and exits 0, or 1 when "ok" is false;
`stamp-loop` and `pack` stream instead. An ssh prefix hands the argv to a remote shell and a docker one does not, so
an argv carries only [A-Za-z0-9_./:=,@%+-]; any other value (a regex, a server argv, JSON) comes as one JSON object
on stdin with --json-stdin, its keys the options' names. It acts as the identity of the exec prefix, no more.

  install [--dest runtime]             a tar stream on stdin into <run>/<dest>: regular files only, nothing outside
  host-facts [--name H] [--out F]      hostname, kernel, user, pid namespace, Python, clk_tck, CPUs, NUMA memory,
                                       compaction and THP settings, zone offset (one shot)
  stamp-loop                           one time.time_ns() per stdin line: D9's stamp loop for clock_offset(exec=...)
  discover [--title-prefix P]          ATOM servers by entrypoint argv or <P>:: titles, the router, weight-cache
                                       daemons: ports, kv role, GPU count, hook env, spans dir, fd-1 log
  atom-root --pid P                    under the server's interpreter (-I, no ATOM import): the ATOM root, its git
                                       sha, interactivity.py, and the argv defaults read from source by ast
  caps [--austin B] [--pid P]          CAP_SYS_PTRACE in CapEff, yama ptrace_scope, `austin -V`; never attaches
  gpus-idle / vram [--gpus ids|all]    per GPU (PCI address or GPU-<hex> UUID): VRAM, busy %, KFD holders
  disk --path D [--growth-s S]         free space, writable, size and growth of a dir
  launch --name N --run-id R -- argv   hook env + run marker + env, own session, log under <run>/logs/
  ready --url U                        /health, a greedy completion (model from /v1/models), fatal log lines,
                                       the process alive, VRAM in use (--no-vram-check: a router or service)
  snapshot --pid P                     full cmdline, filtered + redacted environ, ids, spans dir, log and log clock
  log-locate --pid P / log-offset      where fd 1 points / the log's size now
  stop-run (--name N | --pid P)        SIGTERM to the group; after the timeout SIGKILL to its members that carry the
                                       run marker; detached marker carriers reported, never killed; no name patterns;
                                       a pid without the run marker is refused, never signalled
  observers-start / observers-stop     this host's node sampler and /metrics scraper
  collect-start / collect-stop         the collector on <run>/sysprof/<node>; STOP written by this identity, liveness
                                       from the pid or collector.json snapshot_epoch, never a file's mtime
  pack SUBTREE...                      a tar stream of <run>/SUBTREE on stdout, names relative to <run>
  read-from --path F [--offset N]      F's whole lines from byte N on (at most --max bytes), as text
  log-slice (--path F | --pid P) --start N --out REL   bytes [N, --end or the size now) of a log into <run>/REL
  status                               each process this agent started under <run> in this pid namespace: alive?
"""

from __future__ import annotations

import argparse
import ast
import collections
import contextlib
import hashlib
import json
import os
import re
import signal
import socket
import stat
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, NamedTuple

RUNTIME = Path(os.path.abspath(__file__)).parent
MARKER = "ATOM_SYSPROF_RUN"  # the run marker in every launched process's environ, for teardown
HOST_PID_NS = 0xEFFFFFFC  # PROC_PID_INIT_INO: the host's (initial) pid namespace
NAME = re.compile(r"[A-Za-z0-9_.@%+-]+")  # a name that becomes part of a file name
ENTRYPOINTS = ("atom.entrypoints.openai_server", "atom.entrypoints.openai.api_server",
               "atom.entrypoints.atomesh.server")
MESH_ENTRY, MESH_PORT = "atom.entrypoints.atomesh.server", 30000  # atomesh standalone: the router's --port
WEIGHT_CACHE = "atom.model_loader.weight_cache"
ROUTER = "atomesh"  # ATOM's router binary (atom/mesh), --port 30000, --prometheus-port 29000
PD_BACKENDS, PD_DEFAULT = ("moriio", "mooncake"), "moriio"  # ATOM kv_transfer/disaggregation/factory.py
DRAIN = re.compile(r"spans-.+-\d+(?:-\d+)?\.bin")
ENV_PREFIXES = ("ATOM_", "AITER_", "AIPERF_", "OFFLOAD_")
ENV_NAMES = {"TZ", "PYTHONPATH", "OMP_NUM_THREADS", "GPU_MAX_HW_QUEUES", "MORI_SHMEM_HEAP_SIZE",
             "ENABLE_TORCH_PROFILER", "ENABLE_RTL_PROFILER", "USE_ATOMESH_ENTRYPOINTS", "VLLM_PP_LAYER_PARTITION"}
SECRET = re.compile("TOKEN|KEY|SECRET|PASSWORD", re.IGNORECASE)  # shared/conventions.md redaction rule
FATAL = (r"Traceback \(most recent call last\)|proc died unexpectedly|Memory access fault|HSA_STATUS_ERROR"
         r"|out of memory|OutOfMemoryError|Segmentation fault|core dumped")
INTERACTIVITY = ".github/scripts/atomesh/interactivity.py"
ARG_UTILS = "atom/model_engine/arg_utils.py"
DEFAULT_FLAGS = {"max_num_seqs": "--max-num-seqs", "cudagraph_capture_sizes": "--cudagraph-capture-sizes",
                 "max_num_batched_tokens": "--max-num-batched-tokens"}
FALLBACK = {"max_num_seqs": 512, "cudagraph_capture_sizes": [1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 48, 64, 128, 256, 512],
            "max_num_batched_tokens": 16384}
FALLBACK_SOURCE = "fallback: ATOM main f8b83d0805 defaults (atom/model_engine/arg_utils.py)"
CAP_SYS_PTRACE = 19
STALE_S, PROBATION_S = 30.0, 12.0  # collector.json: a fresh snapshot_epoch, and the wait's first seconds
PAGE_KIB = os.sysconf("SC_PAGE_SIZE") // 1024
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # cluster endpoints: never via a proxy


class Fail(Exception):
    """A refusal: printed as {"ok": false, "error": ...}, exit 1."""


# -- small readers ---------------------------------------------------------------------------------------------
def read(path, default: str = "") -> str:
    try:
        with open(path, "rb") as f:
            return f.read().decode(errors="replace").strip()
    except OSError:
        return default


def load(path) -> dict | None:
    try:
        with open(path) as f:
            d = json.load(f)
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(tmp, path)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_name(name: str | None, what: str = "name") -> str:
    if not name or not NAME.fullmatch(name) or name in (".", ".."):
        raise Fail(f"{what} {name!r}: letters, digits and _.@%+- only")
    return name


def opt(argv: list[str], names, default=None):
    """The last value of any of `names` in an argv (`--x v` or `--x=v`; `--a_b` reads as `--a-b`)."""
    def norm(s: str) -> str:
        return s.replace("_", "-") if s.startswith("--") else s
    want, val = {norm(n) for n in names}, default
    for i, x in enumerate(argv):
        key, eq, v = x.partition("=")
        if eq and norm(key) in want:
            val = v
        elif norm(x) in want and i + 1 < len(argv):
            val = argv[i + 1]
    return val


def has_flag(argv: list[str], name: str) -> bool:
    return any(x.replace("_", "-") == name for x in argv)


def redact(env: dict) -> dict:
    return {k: "<redacted>" if SECRET.search(k) else v for k, v in env.items()}


def env_filter(env: dict) -> dict:
    """The recorded subset of a process environment: ATOM, AITER and AIPerf settings, the PP layer partition, GPU
    selection, TZ, redacted."""
    keep = {k: v for k, v in env.items()
            if k.startswith(ENV_PREFIXES) or k in ENV_NAMES or k.endswith("_VISIBLE_DEVICES")}
    return redact(dict(sorted(keep.items())))


class Proc:
    """One /proc tree (a fake one in tests). Unreadable entries read as None, never as empty."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def raw(self, pid, name: str) -> tuple[bytes | None, str | None]:
        try:
            with open(self.root / str(pid) / name, "rb") as f:
                return f.read(), None
        except OSError as e:
            return None, e.strerror or str(e)

    def pids(self) -> list[int]:
        try:
            return sorted(int(n) for n in os.listdir(self.root) if n.isdigit())
        except OSError:
            return []

    def stat(self, pid) -> dict | None:
        raw = self.raw(pid, "stat")[0]
        if not raw:
            return None
        text = raw.decode(errors="replace")
        lo, hi = text.find("("), text.rfind(")")
        f = text[hi + 2:].split()
        try:  # fields 3 (state) .. 22 (starttime, clock ticks after boot)
            return {"pid": int(pid), "comm": text[lo + 1:hi], "state": f[0], "ppid": int(f[1]), "pgid": int(f[2]),
                    "sid": int(f[3]), "start_ticks": int(f[19])}
        except (IndexError, ValueError):
            return None

    def cmdline(self, pid) -> list[str]:
        raw = self.raw(pid, "cmdline")[0] or b""
        return [os.fsdecode(x) for x in raw.rstrip(b"\0").split(b"\0")] if raw.strip(b"\0") else []

    def environ(self, pid) -> tuple[dict | None, str | None]:
        raw, err = self.raw(pid, "environ")
        if raw is None:
            return None, err
        env = {}
        for item in raw.split(b"\0"):
            k, eq, v = item.partition(b"=")
            if eq and k:
                env[os.fsdecode(k)] = os.fsdecode(v)
        return env, None

    def marked(self, pid, run_id: str) -> bool:
        raw = self.raw(pid, "environ")[0]
        return raw is not None and f"{MARKER}={run_id}".encode() in raw.split(b"\0")

    def uid(self, pid) -> int | None:
        for line in (self.raw(pid, "status")[0] or b"").decode(errors="replace").splitlines():
            if line.startswith("Uid:"):
                return int(line.split()[1])
        return None

    def link(self, pid, name: str) -> str | None:
        try:
            return os.readlink(self.root / str(pid) / name)
        except OSError:
            return None

    def fds(self, pid) -> dict[str, str]:
        d = self.root / str(pid) / "fd"
        try:
            names = os.listdir(d)
        except OSError:
            return {}
        out = {}
        for n in names:
            with contextlib.suppress(OSError):  # an fd closed while it is read
                out[n] = os.readlink(d / n)
        return out

    def alive(self, pid, start_ticks) -> bool:
        st = self.stat(pid) if pid else None
        return bool(st) and st["start_ticks"] == start_ticks and st["state"] not in ("Z", "X")

    def listening(self, pid, fds: dict[str, str]) -> list[int]:
        inodes = {t[8:-1] for t in fds.values() if t.startswith("socket:[")}
        ports = set()
        for name in ("net/tcp", "net/tcp6"):
            for line in (self.raw(pid, name)[0] or b"").decode(errors="replace").splitlines()[1:]:
                f = line.split()
                if len(f) > 9 and f[3] == "0A" and f[9] in inodes:
                    ports.add(int(f[1].rsplit(":", 1)[1], 16))
        return sorted(ports)

    def pid_ns(self) -> int | None:
        try:
            return os.stat(self.root / "self/ns/pid").st_ino
        except OSError:
            return None


def brief(st: dict, P: Proc) -> dict:
    return {"pid": st["pid"], "comm": st["comm"], "title": title(P.cmdline(st["pid"])), "pgid": st["pgid"],
            "sid": st["sid"], "state": st["state"]}


def title(argv: list[str]) -> str:
    return " ".join(argv).strip()[:200]


def ns_kind(ino: int | None) -> str:
    return "unknown" if ino is None else "host" if ino == HOST_PID_NS else "container"


def ours(rec: dict, P: Proc) -> bool:
    """A record this agent's pid namespace wrote: its pids mean the same processes here."""
    return rec.get("pid_ns") == P.pid_ns() and rec.get("hostname") == socket.gethostname()


def spawn(argv: list[str], log: Path, P: Proc, env: dict | None = None, cwd: str | None = None) -> dict:
    """Start a process in its own session, stdio to `log`, detached from the exec prefix's channel."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "ab") as f:
        offset = f.tell()
        try:
            p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                 start_new_session=True, close_fds=True, env=env, cwd=cwd)
        except OSError as e:
            raise Fail(f"cannot start {argv[0]}: {e.strerror or e}") from None
    st = P.stat(p.pid) or {}
    return {"pid": p.pid, "pgid": st.get("pgid"), "sid": st.get("sid"), "start_ticks": st.get("start_ticks"),
            "argv": argv, "log": str(log), "log_offset": offset, "started_epoch": round(time.time(), 3),
            "hostname": socket.gethostname(), "pid_ns": P.pid_ns(), "_popen": p}


def save_record(path: Path, rec: dict) -> dict:
    out = {k: v for k, v in rec.items() if not k.startswith("_")}
    write_json(path, out)
    return out


def exited_at_once(p: subprocess.Popen, settle: float) -> int | None:
    """The exit code of a process that ended within `settle` s of its start, else None."""
    end = time.monotonic() + settle
    while p.poll() is None and time.monotonic() < end:
        time.sleep(0.05)
    return p.poll()


def log_tail(path, n: int = 3) -> list[str]:
    try:
        with open(path, "rb") as f:
            f.seek(max(0, os.fstat(f.fileno()).st_size - 4096))
            return [x[:300] for x in f.read().decode(errors="replace").splitlines()[-n:]]
    except OSError:
        return []


def kill(pid: int, sig: int) -> bool:
    """Signal a process just seen alive; False when it exited in between."""
    try:
        os.kill(pid, sig)
        return True
    except ProcessLookupError:
        return False


def wait_gone(P: Proc, procs: list[tuple[int, int]], timeout: float) -> list[tuple[int, int]]:
    """Poll until none of (pid, start_ticks) runs, up to `timeout` s; the ones still running."""
    end = time.monotonic() + timeout
    while True:
        left = [p for p in procs if P.alive(*p)]
        if not left or time.monotonic() >= end:
            return left
        time.sleep(0.1)


# -- GPUs ------------------------------------------------------------------------------------------------------
def pci_of(domain: int, location_id: int) -> str:
    bus, dev, fn = location_id >> 8, (location_id >> 3) & 0x1F, location_id & 0x7
    return f"{domain:04x}:{bus:02x}:{dev:02x}.{fn:x}"


def mib(path) -> int | None:
    v = read(path)
    return int(v) >> 20 if v.isdigit() else None


def gpu_table(sysfs: Path) -> list[dict]:
    """Every GPU of drm (busy, VRAM) and KFD topology (gpu_id, UUID), keyed by PCI address."""
    rows: dict[str, dict] = {}
    for d in sorted((sysfs / "class/drm").glob("card*")):
        dev = d / "device"
        if re.fullmatch(r"card\d+", d.name) and (dev / "mem_info_vram_used").exists():
            pci = dev.resolve().name
            rows[pci] = {"pci": pci, "card": d.name, "dev": str(dev), "kfd_gpu_id": None, "uuid": None}
    for n in (sysfs / "class/kfd/kfd/topology/nodes").glob("*"):
        gid = read(n / "gpu_id")
        if not gid.isdigit() or gid == "0":
            continue  # a CPU node
        props = dict(line.split()[:2] for line in read(n / "properties").splitlines() if len(line.split()) >= 2)
        try:
            pci = pci_of(int(props.get("domain", "0")), int(props["location_id"]))
        except (KeyError, ValueError):
            continue
        row = rows.setdefault(pci, {"pci": pci, "card": None, "dev": None, "kfd_gpu_id": None, "uuid": None})
        row["kfd_gpu_id"] = gid
        if props.get("unique_id", "").isdigit():  # ROCR_VISIBLE_DEVICES names it GPU-<16 hex digits>
            row["uuid"] = f"GPU-{int(props['unique_id']):016x}"
    return [rows[k] for k in sorted(rows)]


def select_gpus(rows: list[dict], ids) -> tuple[list[dict], list[str]]:
    if ids in (None, "", "all") or ids == ["all"]:
        return rows, []
    want = ids if isinstance(ids, list) else [x.strip() for x in str(ids).split(",") if x.strip()]
    got, missing = [], []
    for w in want:
        hit = [r for r in rows if r["pci"] == w or r["pci"].endswith(":" + w)
               or (r["uuid"] or "").lower() == w.lower()]
        if hit:
            got += [h for h in hit if h not in got]
        else:
            missing.append(w)
    return got, missing


def kfd_holders(sysfs: Path, P: Proc) -> tuple[dict[str, list[dict]], str]:
    """KFD gpu_id -> the processes holding VRAM on it (host pids: KFD's own namespace)."""
    root = sysfs / "class/kfd/kfd/proc"
    try:
        procs = sorted(os.listdir(root), key=lambda n: int(n) if n.isdigit() else -1)
    except OSError as e:
        return {}, f"{root} not readable ({e.strerror or e})"
    out: dict[str, list[dict]] = {}
    here = ns_kind(P.pid_ns()) == "host"  # KFD lists host pids: a name only where they mean the same process
    for name in procs:
        for f in sorted((root / name).glob("vram_*")):
            v = read(f)
            if v.isdigit() and int(v) > 0:
                st = P.stat(name) if here else None
                out.setdefault(f.name[5:], []).append({"pid": int(name), "vram_mib": int(v) >> 20,
                                                       "comm": st["comm"] if st else None})
    return out, "read"


def gpu_report(a, samples: int) -> tuple[list[dict], list[str], str]:
    rows, missing = select_gpus(gpu_table(a.sys), a.gpus)
    holders, kfd = kfd_holders(a.sys, Proc(a.proc))
    for r in rows:
        busy, vram = [], []
        for i in range(samples):
            if i:
                time.sleep(a.every)
            if r["dev"]:
                b, m = read(Path(r["dev"]) / "gpu_busy_percent"), mib(Path(r["dev"]) / "mem_info_vram_used")
                busy += [int(b)] if b.isdigit() else []
                vram += [m] if m is not None else []
        r["busy_pct"] = max(busy) if busy else None
        r["vram_used_mib"] = max(vram) if vram else None
        r["holders"] = holders.get(r["kfd_gpu_id"] or "", [])
        r.pop("dev")
    return rows, missing, kfd


def cmd_gpus_idle(a) -> dict:
    rows, missing, kfd = gpu_report(a, max(1, a.samples))
    for r in rows:  # unreadable counts as not idle: never a silent pass
        r["idle"] = (r["vram_used_mib"] is not None and r["vram_used_mib"] <= a.vram_mib
                     and r["busy_pct"] == 0 and not r["holders"])
    ok = bool(rows) and not missing and all(r["idle"] for r in rows)
    return {"ok": ok, "idle": ok, "gpus": rows, "missing": missing, "kfd": kfd, "vram_idle_mib": a.vram_mib,
            "uuid_source": "KFD topology unique_id"}


def cmd_vram(a) -> dict:
    """held: over the idle VRAM or KFD holders; unknown: VRAM not readable, never read as free (clear is False)."""
    rows, missing, kfd = gpu_report(a, 1)
    held = [r["pci"] for r in rows if (r["vram_used_mib"] or 0) > a.vram_mib or r["holders"]]
    unknown = [r["pci"] for r in rows if r["vram_used_mib"] is None and r["pci"] not in held]
    out = {"held": held, "unknown": unknown, "clear": bool(rows) and not (held or unknown or missing), "gpus": rows,
           "missing": missing, "kfd": kfd, "vram_idle_mib": a.vram_mib}
    gaps = [f"{p} (not readable)" for p in unknown] + [f"{p} (not found)" for p in missing]
    if gaps or not rows:
        out["status"] = (f"not measured: VRAM of {', '.join(gaps)}" if gaps
                         else "not measured: no GPU found (sysfs drm and KFD topology)")
    return out


# -- facts -----------------------------------------------------------------------------------------------------
def identity(P: Proc) -> dict:
    out = {"uid": os.getuid(), "euid": os.geteuid(), "user": None}
    try:
        import pwd

        out["user"] = pwd.getpwuid(os.getuid()).pw_name
    except (ImportError, KeyError):
        pass
    ino = P.pid_ns()
    out.update(pid_ns_inode=ino, pid_ns=ns_kind(ino))
    return out


def log_clock(tz: str | None) -> dict:
    """The zone offset an `[atom HH:MM:SS]` stamp carries: TZ when given, else this namespace's /etc/localtime."""
    old = os.environ.get("TZ")
    try:
        if tz is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = tz
        time.tzset()
        lt = time.localtime()
        return {"tz": tz, "tm_gmtoff": lt.tm_gmtoff, "zone": lt.tm_zone, "at_epoch": round(time.time(), 3),
                "source": "TZ" if tz is not None else "/etc/localtime"}
    finally:
        if old is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = old
        time.tzset()


def numa(sysfs: Path, proc: Path) -> list[dict]:
    free2m = {}
    for line in read(proc / "buddyinfo").splitlines():
        f = line.replace(",", " ").split()
        if len(f) >= 15 and f[0] == "Node" and f[3] == "Normal":  # orders 9 and 10: >= 2 MiB at 4 KiB pages
            free2m[f[1]] = round(sum(int(f[4 + o]) * PAGE_KIB * 2**o for o in (9, 10)) / 2**20, 2)
    out = []
    for n in sorted(sysfs.glob("devices/system/node/node[0-9]*"), key=lambda p: int(p.name[4:])):
        kb = {}
        for line in read(n / "meminfo").splitlines():
            f = line.split()
            if len(f) >= 4 and f[3].isdigit():
                kb[f[2].rstrip(":")] = int(f[3])
        out.append({"node": int(n.name[4:]), "cpus": read(n / "cpulist") or None,
                    **{f"{k.lower()}_gib": round(kb[k] / 2**20, 2) for k in
                       ("MemTotal", "MemFree", "FilePages", "AnonHugePages") if k in kb},
                    "free_2m_gib": free2m.get(n.name[4:])})
    return out


def cmd_host_facts(a) -> dict:
    stat_lines = read(a.proc / "stat").splitlines()
    btime = next((int(x.split()[1]) for x in stat_lines if x.startswith("btime ")), None)
    uptime = read(a.proc / "uptime").split()
    thp = a.sys / "kernel/mm/transparent_hugepage"
    meminfo = dict(line.split(":", 1) for line in read(a.proc / "meminfo").splitlines() if ":" in line)
    facts = {"name": a.name or socket.gethostname(), "hostname": socket.gethostname(), "kernel": os.uname().release,
             "machine": os.uname().machine, **identity(Proc(a.proc)), "python": sys.version.split()[0],
             "python_exe": sys.executable, "clk_tck": os.sysconf("SC_CLK_TCK"), "cpus": os.cpu_count(),
             "cpus_allowed": len(os.sched_getaffinity(0)), "btime": btime,
             "uptime_s": float(uptime[0]) if uptime else None, "epoch": round(time.time(), 3),
             "numa": numa(a.sys, a.proc),
             "vm": {k: read(a.proc / "sys/vm" / k) or None for k in
                    ("compaction_proactiveness", "extfrag_threshold", "zone_reclaim_mode", "swappiness")},
             "thp": {"enabled": read(thp / "enabled") or None, "defrag": read(thp / "defrag") or None,
                     "khugepaged_defrag": read(thp / "khugepaged/defrag") or None},
             "hugepages": {k: meminfo[k].strip() for k in ("HugePages_Total", "HugePages_Free", "Hugepagesize")
                           if k in meminfo},
             "clock": log_clock(os.environ.get("TZ"))}
    if a.out:
        write_json(Path(a.out), facts)
    return facts


def cmd_stamp_loop(a) -> None:
    out, inp = sys.stdout.buffer, sys.stdin.buffer
    while inp.readline():
        out.write(b"%d\n" % time.time_ns())
        out.flush()


def cmd_disk(a) -> dict:
    p = Path(a.path)
    base = next((q for q in (p, *p.parents) if q.exists()), Path("/"))
    vfs = os.statvfs(base)

    def size() -> int:
        total = 0
        for root, _, files in os.walk(p):
            for f in files:
                with contextlib.suppress(OSError):
                    total += os.lstat(os.path.join(root, f)).st_size
        return total

    s0 = size()
    out = {"path": str(p), "exists": p.exists(), "writable": os.access(base, os.W_OK | os.X_OK),
           "free_gib": round(vfs.f_bavail * vfs.f_frsize / 2**30, 2),
           "total_gib": round(vfs.f_blocks * vfs.f_frsize / 2**30, 2), "size_bytes": s0}
    if a.growth_s > 0:
        time.sleep(a.growth_s)
        rate = (size() - s0) / a.growth_s
        out["growth_bytes_per_s"] = round(rate, 1)
        out["hours_to_full"] = round(vfs.f_bavail * vfs.f_frsize / rate / 3600, 1) if rate > 0 else None
    return out


def cmd_caps(a) -> dict:
    P = Proc(a.proc)
    caps = next((x.split()[1] for x in read(a.proc / "self/status").splitlines() if x.startswith("CapEff:")), None)
    has = None if caps is None else bool(int(caps, 16) >> CAP_SYS_PTRACE & 1)
    scope_s = read(a.proc / "sys/kernel/yama/ptrace_scope")
    scope = int(scope_s) if scope_s.isdigit() else None
    target_uid = P.uid(a.pid) if a.pid else None
    same_uid = target_uid is None or target_uid == os.geteuid()
    if scope == 3:
        ok, why = False, "yama ptrace_scope 3: no process may attach"
    elif scope in (1, 2):  # a profiler attaches to processes it did not start, so scope 1 needs the capability too
        ok, why = bool(has), f"yama ptrace_scope {scope}: attach needs CAP_SYS_PTRACE"
    else:
        ok = bool(has) or same_uid
        why = ("CAP_SYS_PTRACE" if has else "same uid" if same_uid
               else f"target uid {target_uid}: needs CAP_SYS_PTRACE")
    out = {"cap_eff": caps, "cap_sys_ptrace": has, "ptrace_scope": scope, "euid": os.geteuid(),
           "target_uid": target_uid, "ptrace_ok": ok, "why": why}
    if a.austin:
        try:
            r = subprocess.run([a.austin, "-V"], capture_output=True, text=True, timeout=10, check=False)
            text = (r.stdout + r.stderr).strip().splitlines()
            out["austin"] = {"bin": a.austin, "ok": r.returncode == 0, "version" if r.returncode == 0 else "error":
                             text[0] if text else f"exit {r.returncode}"}
        except (OSError, subprocess.TimeoutExpired) as e:
            out["austin"] = {"bin": a.austin, "ok": False, "error": getattr(e, "strerror", None) or str(e)}
    else:
        out["austin"] = {"bin": None, "ok": False, "error": "not configured"}
    return out


# -- discovery -------------------------------------------------------------------------------------------------
def entrypoint(argv: list[str]) -> str | None:
    for i, x in enumerate(argv):
        if x in ENTRYPOINTS and i and argv[i - 1] == "-m":
            return x
        if x.endswith(("atom/entrypoints/openai_server.py", "atom/entrypoints/openai/api_server.py")):
            return x
    return None


def server_port(argv: list[str], env: dict | None) -> tuple[int | None, str | None]:
    """The API port and its source: --server-port (default 8000); atomesh standalone (its entrypoint, or
    USE_ATOMESH_ENTRYPOINTS=1) serves on --port, else --server-port (default 30000, the mesh router's)."""
    ep = entrypoint(argv)
    if not ep:
        return None, None
    if ep == MESH_ENTRY or (env or {}).get("USE_ATOMESH_ENTRYPOINTS") == "1":
        p = opt(argv, ("--port",)) or opt(argv, ("--server-port",))
        return (int(p), "argv --port / --server-port (atomesh)") if p and p.isdigit() else (MESH_PORT,
                                                                                         "atomesh default")
    p = opt(argv, ("--server-port",))
    if p and p.isdigit():
        return int(p), "argv --server-port"
    return 8000, "ATOM default" if env is not None else "ATOM default (environ not readable: atomesh mode unknown)"


def kv_role(argv: list[str]) -> dict:
    """The P/D role of a server from its --kv-transfer-config: ATOM's disaggregated_kv_role rule
    (pd_producer.py): the connector name classifies, a missing name is moriio, `multi` nests."""
    raw = opt(argv, ("--kv-transfer-config",))
    if raw is None:
        return {"role": "aggregated", "kv_role": None, "kv_connector": None, "source": "no --kv-transfer-config"}
    try:
        cfg = json.loads(raw)
    except ValueError:
        return {"role": None, "kv_role": None, "kv_connector": None, "source": "--kv-transfer-config is not JSON"}
    entries = [cfg] if isinstance(cfg, dict) and cfg else []
    nested = cfg.get("connectors") if isinstance(cfg, dict) else None
    entries += [e for e in nested if isinstance(e, dict)] if isinstance(nested, list) else []
    for e in entries:
        name = e.get("kv_connector", PD_DEFAULT)
        if isinstance(name, str) and name.strip().casefold() in PD_BACKENDS:
            role = e.get("kv_role", "kv_producer")
            if role in ("kv_producer", "kv_consumer"):
                return {"role": "prefill" if role == "kv_producer" else "decode", "kv_role": role,
                        "kv_connector": name, "source": "argv --kv-transfer-config"}
    first = entries[0] if entries else {}
    return {"role": "aggregated", "kv_role": first.get("kv_role"), "kv_connector": first.get("kv_connector"),
            "source": "argv --kv-transfer-config (no P/D connector)"}


def parallel(argv: list[str]) -> dict:
    """GPUs of one server: tp x pp x dp, without dp under --enable-dp-attention (ATOM benchmarks metadata.py)."""
    try:
        tp, pp, dp = (int(opt(argv, names, "1")) for names in
                      (("-tp", "--tensor-parallel-size"), ("-pp", "--pipeline-parallel-size"),
                       ("-dp", "--data-parallel-size")))
    except ValueError:
        return {"gpus": None, "error": "a parallel size is not an integer"}
    dpa = has_flag(argv, "--enable-dp-attention")
    return {"tp": tp, "pp": pp, "dp": dp, "dp_attention": dpa, "gpus": tp * pp * (1 if dpa else dp)}


def hook_state(env: dict | None, err: str | None, drains: list[str]) -> dict:
    out = {"recording": bool(drains)}
    if env is None:
        out.update(armed=True if drains else None, why=f"environ not readable ({err})")
        return out
    out["env"] = {k: v for k, v in sorted(env.items()) if k.startswith("ATOM_SYSPROF_")}
    rt = next((p for p in env.get("PYTHONPATH", "").split(":")
               if p and all(os.path.isfile(os.path.join(p, f)) for f in ("sitecustomize.py", "atom_sysprof_spans.py"))),
              None)
    out["runtime_dir"] = rt
    if env.get("ATOM_SYSPROF_SPANS") != "1":
        out.update(armed=bool(drains), why="ATOM_SYSPROF_SPANS is not 1")
    elif rt is None and not drains:
        out.update(armed=False, why="no sysprof runtime dir on PYTHONPATH")
    else:
        out.update(armed=True, why="drain file open" if drains else "hook env set; no role has triggered yet")
    return out


def log_locate(P: Proc, pid, fd: int = 1) -> dict:
    link = P.link(pid, f"fd/{fd}")
    if link is None:
        return {"fd": fd, "kind": "unreadable", "path": None}
    kind = ("pipe" if link.startswith("pipe:") else "socket" if link.startswith("socket:")
            else "null" if link == "/dev/null" else "tty" if link.startswith(("/dev/pts/", "/dev/tty")) else None)
    if kind is None and link.startswith("/"):
        try:  # through the fd: the file's own size even when its path is in another mount namespace
            st = os.stat(P.root / str(pid) / "fd" / str(fd))
            kind = "file" if stat.S_ISREG(st.st_mode) else "other"
            out = {"fd": fd, "kind": kind, "path": link.removesuffix(" (deleted)"), "size": st.st_size,
                   "deleted": link.endswith(" (deleted)")}
            return out
        except OSError:
            kind = "unreadable"
    return {"fd": fd, "kind": kind or "other", "path": None, "target": link}


def spans_dirs(env: dict | None, drains: list[str]) -> dict:
    if env and env.get("ATOM_SYSPROF_SPANS_DIR"):
        return {"path": env["ATOM_SYSPROF_SPANS_DIR"], "source": "environ", "drain_dirs": drains}
    if drains:
        return {"path": drains[0], "source": "drain fd", "drain_dirs": drains}
    return {"path": None, "source": None, "drain_dirs": []}


def cmd_discover(a) -> dict:
    P = Proc(a.proc)
    stats = {pid: st for pid in P.pids() if (st := P.stat(pid))}
    cmds = {pid: P.cmdline(pid) for pid in stats}
    kids: dict[int, list[int]] = {}
    for pid, st in stats.items():
        kids.setdefault(st["ppid"], []).append(pid)

    def tree(pid: int) -> list[int]:
        out, todo = [], [pid]
        while todo:
            for c in kids.get(todo.pop(), []):
                out.append(c)
                todo.append(c)
        return sorted(out)

    def titled(pid: int, prefix: str) -> bool:
        return title(cmds.get(pid, [])).startswith(prefix + "::")

    servers, routers, caches, claimed = [], [], [], set()
    roots = [p for p in sorted(stats) if entrypoint(cmds[p])]
    for pid in sorted(stats):  # servers found by title alone: the parent of the topmost titled process
        if pid in claimed or not titled(pid, a.title_prefix):
            continue
        top = pid
        while stats.get(stats[top]["ppid"]) and titled(stats[top]["ppid"], a.title_prefix):
            top = stats[top]["ppid"]
        parent = stats[top]["ppid"]
        root = parent if parent in stats and parent > 1 else top
        if root not in roots:
            roots.append(root)
        claimed.update([root, *tree(root)])
    nested = {c for r in roots for c in tree(r)}
    for pid in sorted(set(roots) - nested):
        argv, members = cmds[pid], tree(pid)
        if WEIGHT_CACHE in argv:
            caches.append({**brief(stats[pid], P), "argv": argv, "processes": len(members)})
            continue
        env, err = P.environ(pid)
        fds = {p: P.fds(p) for p in [pid, *members]}
        drains = sorted({os.path.dirname(t) for d in fds.values() for t in d.values()
                         if DRAIN.fullmatch(os.path.basename(t))})
        prefix = (env or {}).get("ATOM_PROCESS_NAME_PREFIX") or a.title_prefix
        port, port_source = server_port(argv, env)
        servers.append({
            **brief(stats[pid], P), "start_ticks": stats[pid]["start_ticks"], "uid": P.uid(pid),
            "exe": P.link(pid, "exe"), "found_by": "argv" if entrypoint(argv) else "title",
            "entrypoint": entrypoint(argv), "argv": argv,
            "port": port,
            "port_source": port_source,
            "listening": P.listening(pid, fds[pid]), "kv": kv_role(argv), "parallel": parallel(argv),
            "hook": hook_state(env, err, drains), "spans_dir": spans_dirs(env, drains), "log": log_locate(P, pid),
            "title_prefix": prefix, "processes": [{"pid": c, "title": title(cmds[c])} for c in members
                                                  if titled(c, prefix)]})
    for pid in sorted(stats):
        argv = cmds[pid]
        if argv and os.path.basename(argv[0]) == ROUTER:
            port, prom = opt(argv, ("--port",)), opt(argv, ("--prometheus-port",))
            routers.append({**brief(stats[pid], P), "argv": argv,
                            "port": int(port) if port and port.isdigit() else 30000,
                            "prometheus_port": int(prom) if prom and prom.isdigit() else 29000,
                            "log": log_locate(P, pid)})
        elif WEIGHT_CACHE in argv and pid not in {c["pid"] for c in caches} and pid not in nested:
            caches.append({**brief(stats[pid], P), "argv": argv})
    return {"hostname": socket.gethostname(), **{k: v for k, v in identity(P).items() if k.startswith("pid_ns")},
            "title_prefix": a.title_prefix, "servers": servers, "routers": routers, "weight_cache": caches}


# -- atom-root -------------------------------------------------------------------------------------------------
PROBE = ("import importlib.util, json, sys\n"
         "sys.path[:0] = json.loads(sys.argv[1])\n"
         "try:\n"
         "    s = importlib.util.find_spec('atom')\n"
         "    o, e = (s.origin if s else None), None\n"
         "except Exception as x:\n"
         "    o, e = None, repr(x)\n"
         "print(json.dumps({'origin': o, 'error': e, 'python': list(sys.version_info[:3])}))\n")


def server_paths(argv: list[str], env: dict, cwd: str | None) -> list[str]:
    """What the server's interpreter put before site-packages: -m / -c the cwd, a script its dir; PYTHONPATH."""
    paths, i = [], 1
    while i < len(argv):
        x = argv[i]
        if x[:2] in ("-m", "-c"):
            paths += [cwd] if cwd else []
            break
        if x.startswith("-"):
            i += 2 if x in ("-W", "-X", "--check-hash-based-pycs") else 1
            continue
        paths.append(os.path.dirname(os.path.join(cwd or "", x)))
        break
    for p in env.get("PYTHONPATH", "").split(":"):
        if p:
            paths.append(p if os.path.isabs(p) or not cwd else os.path.join(cwd, p))
    return paths


def git_sha(root: Path) -> str | None:
    """HEAD of the checkout at `root`, read from .git without running git (a worktree's .git file too)."""
    g = root / ".git"
    if g.is_file():
        gd = read(g)
        if not gd.startswith("gitdir:"):
            return None
        g = (root / gd[7:].strip()).resolve()
    if not g.is_dir():
        return None
    head = read(g / "HEAD")
    if not head.startswith("ref:"):
        return head if re.fullmatch(r"[0-9a-f]{40}", head) else None
    ref = head[4:].strip()
    common = (g / read(g / "commondir")).resolve() if (g / "commondir").exists() else g
    for d in (g, common):
        sha = read(d / ref)
        if re.fullmatch(r"[0-9a-f]{40}", sha):
            return sha
    for line in read(common / "packed-refs").splitlines():
        sha, _, name = line.partition(" ")
        if name == ref:
            return sha
    return None


def argv_defaults(path: Path) -> dict:
    """The ATOM server's argv defaults that sysprof reads, from source by ast: the add_argument default,
    which may name an EngineArgs field. A miss is the fallback summary, labelled as such."""
    out = {k: {"value": v, "source": FALLBACK_SOURCE} for k, v in FALLBACK.items()}
    try:
        tree = ast.parse(path.read_text(), str(path))
    except (OSError, SyntaxError, ValueError) as e:
        for v in out.values():
            v["miss"] = f"{path}: {getattr(e, 'strerror', None) or e}"
        return out
    fields = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "EngineArgs":
            for st in node.body:
                if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                    try:
                        fields[st.target.id] = ast.literal_eval(st.value)
                    except (ValueError, TypeError, SyntaxError):
                        pass  # field(default_factory=...) and the like: not a literal
    flags = {}
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "add_argument" and node.args
                and isinstance(node.args[0], ast.Constant) and node.args[0].value in DEFAULT_FLAGS.values()):
            d = next((k.value for k in node.keywords if k.arg == "default"), None)
            if isinstance(d, ast.Attribute) and isinstance(d.value, ast.Name) and d.value.id == "EngineArgs":
                if d.attr in fields:
                    flags[node.args[0].value] = fields[d.attr]
            elif d is not None:
                try:
                    flags[node.args[0].value] = ast.literal_eval(d)
                except (ValueError, TypeError, SyntaxError):
                    pass
    for key, flag in DEFAULT_FLAGS.items():
        v = flags.get(flag, fields.get(key))
        if key == "cudagraph_capture_sizes" and isinstance(v, str):
            try:
                v = ast.literal_eval(v)
            except (ValueError, SyntaxError):
                v = None
        if key == "cudagraph_capture_sizes":
            good = isinstance(v, list) and bool(v) and all(isinstance(x, int) for x in v)
        else:
            good = isinstance(v, int) and not isinstance(v, bool)
        if good:
            out[key] = {"value": v, "source": f"ast {path}"}
        else:
            out[key]["miss"] = f"{flag} default not found in {path}"
    return out


def cmd_atom_root(a) -> dict:
    P = Proc(a.proc)
    if not P.stat(a.pid):
        raise Fail(f"no process {a.pid}")
    argv, (env, err) = P.cmdline(a.pid), P.environ(a.pid)
    exe = a.python or (P.link(a.pid, "exe") or "").removesuffix(" (deleted)")
    if not exe:
        raise Fail(f"/proc/{a.pid}/exe not readable by uid {os.geteuid()}: give --python")
    cwd = P.link(a.pid, "cwd")
    paths = server_paths(argv, env or {}, cwd)
    try:
        r = subprocess.run([exe, "-I", "-c", PROBE, json.dumps(paths)], capture_output=True, text=True,
                           timeout=a.timeout, cwd=cwd if cwd and os.path.isdir(cwd) else None,
                           env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")}, check=False)
        info = json.loads(r.stdout.strip().splitlines()[-1])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired) as e:
        raise Fail(f"{exe} -I could not look ATOM up: {e}") from None
    py = info["python"]
    out = {"pid": a.pid, "exe": exe, "python": ".".join(map(str, py)), "python_ok": py[:2] >= [3, 12],
           "paths": paths, "environ": "read" if env is not None else f"not readable ({err})"}
    origin = info.get("origin")
    if not origin or not origin.endswith("__init__.py"):
        out.update(root=None, why=info.get("error") or "the server's interpreter finds no `atom` package")
        out["defaults"] = argv_defaults(Path("/nonexistent") / ARG_UTILS)
        return out
    root = Path(origin).parents[1]
    inter = root / INTERACTIVITY
    out.update(root=str(root), sha=git_sha(root), interactivity={"path": str(inter), "present": inter.is_file()})
    if inter.is_file():
        out["interactivity"]["sha256"] = sha256(inter)
        if a.copy_inputs:
            dst = a.run / "inputs/atom/interactivity.py"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(inter.read_bytes())
            out["interactivity"]["copied_to"] = str(dst)
    out["defaults"] = argv_defaults(root / ARG_UTILS)
    out["argv"] = {k: opt(argv, (f,)) for k, f in DEFAULT_FLAGS.items()}
    return out


# -- snapshot and logs -----------------------------------------------------------------------------------------
def cmd_snapshot(a) -> dict:
    P = Proc(a.proc)
    st = P.stat(a.pid)
    if not st:
        raise Fail(f"no process {a.pid}")
    env, err = P.environ(a.pid)
    fds = P.fds(a.pid)
    drains = sorted({os.path.dirname(t) for t in fds.values() if DRAIN.fullmatch(os.path.basename(t))})
    rec = {"name": a.name, **brief(st, P), "ppid": st["ppid"], "start_ticks": st["start_ticks"], "uid": P.uid(a.pid),
           "exe": P.link(a.pid, "exe"), "cwd": P.link(a.pid, "cwd"), "argv": P.cmdline(a.pid),
           "environ": env_filter(env) if env is not None else None,
           "environ_error": err, "title_prefix": (env or {}).get("ATOM_PROCESS_NAME_PREFIX") or "ATOM",
           "title_prefix_source": "environ" if (env or {}).get("ATOM_PROCESS_NAME_PREFIX") else "ATOM default"
           if env is not None else "assumed ATOM default (environ not readable)",
           "hook": hook_state(env, err, drains), "spans_dir": spans_dirs(env, drains), "log": log_locate(P, a.pid),
           "log_clock": log_clock(env.get("TZ")) if env is not None else None,
           "log_more": (env or {}).get("ATOM_LOG_MORE"), "kv": kv_role(P.cmdline(a.pid)),
           "parallel": parallel(P.cmdline(a.pid)), "hostname": socket.gethostname(), "pid_ns": P.pid_ns()}
    if a.out:
        write_json(Path(a.out), rec)
    return rec


def cmd_log_locate(a) -> dict:
    P = Proc(a.proc)
    if not P.stat(a.pid):
        raise Fail(f"no process {a.pid}")
    out = log_locate(P, a.pid, a.fd)
    if out["kind"] != "file":
        out["status"] = f"not measured: no log for pid {a.pid} (stdout is a {out['kind']}: give log or log_exec)"
    return out


def cmd_log_offset(a) -> dict:
    path = Path(a.path) if a.path else Proc(a.proc).root / str(a.pid) / "fd" / str(a.fd)
    try:
        return {"size": os.stat(path).st_size, "epoch": round(time.time(), 3), "path": str(path)}
    except OSError as e:
        raise Fail(f"{path}: {e.strerror or e}") from None


# -- launch, ready, stop-run -----------------------------------------------------------------------------------
def skill_src(path: str) -> bool:
    """Whether a path entry is the skill dir that holds hostview (its analysis tree), never an ATOM checkout."""
    return os.path.isfile(os.path.join(path, "hostview", "__main__.py"))


def launch_path(a, name: str) -> Path:
    return a.run / "agent" / f"launch-{check_name(name)}.json"


def cmd_launch(a) -> dict:
    P = Proc(a.proc)
    if not a.argv:
        raise Fail("launch: no command after --")
    if not a.run_id or not NAME.fullmatch(a.run_id):
        raise Fail("launch: --run-id (the run marker) is required, letters, digits and _.@%+- only")
    rec_path = launch_path(a, a.name)
    old = load(rec_path)
    if old and ours(old, P) and P.alive(old["pid"], old["start_ticks"]):
        raise Fail(f"{a.name} already runs: pid {old['pid']}")
    env = dict(os.environ)
    if env.get("PYTHONPATH"):  # the driver's <skill-dir>: the analysis tree stays off a server's path
        env["PYTHONPATH"] = ":".join(p for p in env["PYTHONPATH"].split(":") if p and not skill_src(p))
    env.update({k: str(v) for k, v in a.env.items()})
    hook = {}
    if a.hook:
        if not (RUNTIME / "sitecustomize.py").is_file():
            raise Fail(f"no sysprof hook beside the agent ({RUNTIME}/sitecustomize.py): install the runtime first")
        spans = a.spans_dir or (str(a.run / "sysprof" / check_name(a.node, "node") / "spans") if a.node else None)
        if not spans:
            raise Fail("launch: --spans-dir or --node (spans in <run>/sysprof/<node>/spans)")
        os.makedirs(spans, exist_ok=True)
        hook = {"PYTHONPATH": ":".join(filter(None, [str(RUNTIME), env.get("PYTHONPATH")])),
                "ATOM_SYSPROF_SPANS": "1", "ATOM_SYSPROF_SPANS_DIR": spans}
        if a.roles:
            hook["ATOM_SYSPROF_ROLES"] = a.roles
        env.update(hook)
    env[MARKER] = a.run_id
    log = Path(a.log) if a.log else a.run / "logs" / f"{a.name}.log"
    rec = spawn(list(a.argv), log, P, env=env, cwd=a.cwd)
    p = rec.pop("_popen")
    rec.update(name=a.name, run_id=a.run_id, cwd=a.cwd, hook=hook, env_set=sorted(redact(a.env)))
    save_record(rec_path, rec)  # on record at once: a driver that loses this answer still finds and stops it
    time.sleep(a.settle)
    rc = p.poll()
    if rc is not None:
        rec.update(ok=False, exited=rc, error=f"{a.name} exited at once with {rc} (log {log})")
    return save_record(rec_path, rec)


def http(url: str, body: dict | None = None, timeout: float = 10.0) -> tuple[int | None, str]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with OPENER.open(req, timeout=timeout) as r:
            return r.status, r.read(1 << 20).decode(errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read(4096).decode(errors="replace")
    except (OSError, ValueError) as e:
        return None, str(getattr(e, "reason", None) or e)


class LogScan:
    """Fatal lines in a log from a byte offset on; only whole lines, so a line split across reads still matches."""

    def __init__(self, path: str | None, offset: int, pattern: re.Pattern):
        self.path, self.pos, self.pattern = path, offset, pattern
        self.tail = collections.deque(maxlen=12)

    def scan(self) -> str | None:
        if not self.path:
            return None
        try:
            with open(self.path, "rb") as f:
                f.seek(self.pos)
                data = f.read(64 << 20)
        except OSError:
            return None
        end = data.rfind(b"\n") + 1
        self.pos += end
        for line in data[:end].decode(errors="replace").splitlines():
            self.tail.append(line[:300])
            if self.pattern.search(line):
                return line[:500]
        return None


def tree_pids(P: Proc, pid: int) -> set[int]:
    kids: dict[int, list[int]] = {}
    for p in P.pids():
        st = P.stat(p)
        if st:
            kids.setdefault(st["ppid"], []).append(p)
    out, todo = {pid}, [pid]
    while todo:
        for c in kids.get(todo.pop(), []):
            out.add(c)
            todo.append(c)
    return out


def vram_check(a, P: Proc, pid: int | None) -> dict:
    """VRAM in use after ready (health can answer before the model is up): the given GPUs, else KFD by pid."""
    if a.gpus:
        rows, missing = select_gpus(gpu_table(a.sys), a.gpus)
        used = {r["pci"]: mib(Path(r["dev"]) / "mem_info_vram_used") if r["dev"] else None for r in rows}
        idle = [k for k, v in used.items() if v is None or v <= a.vram_mib] + missing
        return {"checked": True, "ok": bool(used) and not idle, "used_mib": used, "idle": idle}
    holders, kfd = kfd_holders(a.sys, P)
    if pid is None or kfd != "read" or ns_kind(P.pid_ns()) != "host":  # KFD pids are host pids: compare only there
        why = ("no pid" if pid is None else kfd if kfd != "read"
               else "KFD lists host pids and this agent is not in the host pid namespace: give --gpus")
        return {"checked": False, "ok": True, "why": why, "status": f"not measured: VRAM in use not checked ({why})"}
    mine = tree_pids(P, pid)
    held = sum(h["vram_mib"] for hs in holders.values() for h in hs if h["pid"] in mine)
    if held:
        return {"checked": True, "ok": True, "used_mib": held}
    return {"checked": True, "ok": False, "used_mib": 0, "why": "no VRAM held by the server's processes"}


def cmd_ready(a) -> dict:
    P = Proc(a.proc)
    rec = load(launch_path(a, a.name)) if a.name else None
    pid = a.pid or (rec or {}).get("pid")
    ticks = (rec or {}).get("start_ticks") if rec and pid == rec.get("pid") else (P.stat(pid) or {}).get("start_ticks")
    offset = a.log_offset if a.log_offset is not None else (rec or {}).get("log_offset", 0)
    logs = LogScan(a.log or (rec or {}).get("log"), offset, re.compile(a.fatal or FATAL))
    url, t0, last = a.url.rstrip("/"), time.monotonic(), None

    def vram_now() -> dict:  # a router or service holds no VRAM: --no-vram-check
        if a.no_vram_check:
            return {"checked": False, "ok": True, "why": "not a GPU process (--no-vram-check)"}
        return vram_check(a, P, pid)

    def result(ok: bool, reason: str, **kw) -> dict:
        return {"ok": ok, "ready": ok, "reason": reason, "url": url, "pid": pid,
                "after_s": round(time.monotonic() - t0, 1), "last": last, **kw,
                **({"status": kw["vram"]["status"]} if "status" in kw.get("vram", {}) else {}),
                **({} if ok else {"log_tail": list(logs.tail)})}

    while True:
        if pid and not P.alive(pid, ticks):
            logs.scan()
            return result(False, "process exited")
        hit = logs.scan()
        if hit:
            return result(False, "fatal log line", line=hit)
        code, body = http(url + a.health_path, timeout=5)
        if code == 200 and a.mode == "health":
            vram = vram_now()
            return result(vram["ok"], "health" if vram["ok"] else "VRAM not in use", vram=vram)
        if code == 200:
            model = a.model
            if not model:
                c, b = http(url + "/v1/models", timeout=10)
                try:
                    model = json.loads(b)["data"][0]["id"] if c == 200 else None
                except (ValueError, KeyError, IndexError, TypeError):
                    model = None
            c, b = http(url + "/v1/completions", {"model": model, "prompt": "The capital of France is",
                                                   "max_tokens": a.max_tokens, "temperature": 0}, a.request_timeout)
            try:
                text = json.loads(b)["choices"][0]["text"] if c == 200 else None
            except (ValueError, KeyError, IndexError, TypeError):
                text = None
            if isinstance(text, str):
                vram = vram_now()
                return result(vram["ok"], "completion" if vram["ok"] else "VRAM not in use", model=model,
                              text=text[:200], vram=vram)
            last = f"completion: HTTP {c}: {b[:200]}"
        else:
            last = f"health: {code if code is not None else body}"[:300]
        left = a.timeout - (time.monotonic() - t0)
        if left <= 0:
            return result(False, "timeout")
        time.sleep(min(a.poll, left))


def cmd_stop_run(a) -> dict:
    P = Proc(a.proc)
    if a.name:
        rec = load(launch_path(a, a.name))
        if rec is None:
            raise Fail(f"no launch record for {a.name}")
        if not ours(rec, P):
            raise Fail(f"{a.name} was launched in another pid namespace ({rec.get('hostname')})")
    elif a.pid:
        st = P.stat(a.pid)
        if not st:
            raise Fail(f"no process {a.pid}")
        if not a.run_id or not P.marked(a.pid, a.run_id):  # a port's or a reused pid: not this run's to signal
            raise Fail(f"pid {a.pid} ({st['comm']}) carries no {MARKER}={a.run_id}: not this run's, not signalled")
        rec = {"name": f"pid {a.pid}", **st}
    else:
        raise Fail("stop-run: --name or --pid")
    run_id = a.run_id or rec.get("run_id")
    if not run_id:
        raise Fail("stop-run: --run-id (the run marker)")
    me = os.getpid()

    def members() -> list[dict]:
        out = []
        for pid in P.pids():
            st = P.stat(pid)
            if (st and pid != me and st["state"] not in ("Z", "X") and st["start_ticks"] >= rec["start_ticks"]
                    and (st["pgid"] == rec["pgid"] or st["sid"] == rec["sid"])):
                out.append(st)
        return out

    env = P.environ(rec["pid"])[0] if P.alive(rec["pid"], rec["start_ticks"]) else None
    shutdown = (env or {}).get("ATOM_SHUTDOWN_TIMEOUT_S") or os.environ.get("ATOM_SHUTDOWN_TIMEOUT_S") or "5"
    try:
        timeout = a.timeout if a.timeout is not None else float(shutdown) + a.grace
    except ValueError:
        timeout = 5 + a.grace
    out = {"name": rec["name"], "pgid": rec["pgid"], "sid": rec["sid"], "run_id": run_id,
           "leader_alive": P.alive(rec["pid"], rec["start_ticks"]), "timeout_s": timeout, "sigterm": False,
           "sigkill": [], "unmarked": [], "survivors": [], "detached": []}
    before = members()
    if any(m["pgid"] == rec["pgid"] for m in before):
        try:
            os.killpg(rec["pgid"], signal.SIGTERM)
            out["sigterm"] = True
        except OSError as e:
            out["sigterm_error"] = e.strerror or str(e)
    left = wait_gone(P, [(m["pid"], m["start_ticks"]) for m in members()], timeout)
    for pid, ticks in left:
        st = P.stat(pid)
        if not st:
            continue
        if P.marked(pid, run_id):
            try:
                os.kill(pid, signal.SIGKILL)
                out["sigkill"].append(brief(st, P))
            except OSError as e:
                out["unmarked"].append({**brief(st, P), "why": f"SIGKILL failed: {e.strerror or e}"})
        else:
            out["unmarked"].append({**brief(st, P),
                                    "why": "no run marker in its environ (or not readable): not killed"})
    survivors = wait_gone(P, [(m["pid"], m["start_ticks"]) for m in members()], a.kill_wait)
    out["survivors"] = [brief(st, P) for pid, _ in survivors if (st := P.stat(pid))]
    others = []  # the other live launches of this run: their marked processes are theirs, not detached
    for f in sorted((a.run / "agent").glob("launch-*.json")):
        o = load(f)
        if o and o.get("name") != rec["name"] and ours(o, P):
            others.append((o.get("pgid"), o.get("sid")))
    for pid in P.pids():
        st = P.stat(pid)
        if (st and pid != me and st["state"] not in ("Z", "X") and P.marked(pid, run_id)
                and st["pgid"] != rec["pgid"] and st["sid"] != rec["sid"]
                and not any(st["pgid"] == g or st["sid"] == s for g, s in others)):
            out["detached"].append(brief(st, P))
    out["ok"] = not out["survivors"]
    return out


# -- observers and the collector -------------------------------------------------------------------------------
class Observer(NamedTuple):
    """One out-of-process recorder, a script beside the agent. scope: where it runs -- "host" (each host, or each
    node when node telemetry runs per container), "load" (the load node), "node" (each server node) or "collector"
    (started by the collector, its options added to the collector's); spans_only: it runs in span mode only;
    option: the agent option that asks for it; argv, stop file and log (or the dir of its per-process logs): from the
    agent's options, which the recorder fills from the spec."""

    name: str
    script: str
    scope: str
    spans_only: bool
    option: str
    argv: Callable[[argparse.Namespace], list[str]]
    stop_file: Callable[[argparse.Namespace], Path]
    log: Callable[[argparse.Namespace], Path]


def node_dir(a) -> Path:
    return a.run / "sysprof" / check_name(a.node, "node")


def node_argv(a) -> list[str]:
    return ["--out", str(a.run / "telemetry"), "--host", a.host, "--proc", str(a.proc), "--sys", str(a.sys),
            *(["--title-prefix", a.title_prefix] if a.title_prefix else []),
            *(["--watch", a.watch] if a.watch else []), *(["--no-gpuclk"] if a.no_gpuclk else [])]


def scrape_argv(a) -> list[str]:
    if not a.target:
        raise Fail("observers-start --scrape: --target name=url")
    return ["--out", str(a.run / "telemetry" / "scrape.jsonl"), "--interval", str(a.interval),
            *(x for t in a.target for x in ("--target", t)), *(["--mooncake"] if a.mooncake else [])]


def collector_argv(a) -> list[str]:
    return ["--out", str(node_dir(a)), "--spans-dir", str(a.spans_dir or node_dir(a) / "spans"),
            "--cpu-period", str(a.cpu_period), "--max-austin", str(a.max_austin), "--stop-timeout", str(a.stop_timeout),
            *(["--rates", a.rates] if a.rates else []), *(["--duration", str(a.duration)] if a.duration else []),
            *(["--host", a.host] if a.host else [])]


def collector_log(a) -> Path:
    return a.run / "points" / check_name(a.point, "point") / f"collect-{a.node}.log" if a.point else (
        node_dir(a) / "collect.log")


OBSERVERS = (
    Observer("node", "atom_sysprof_node.py", "host", False, "node_sampler", node_argv,
             stop_file=lambda a: a.run / "telemetry" / f"STOP-node-{a.host}",
             log=lambda a: a.run / "telemetry" / f"node-{a.host}.log"),
    Observer("scrape", "atom_sysprof_metrics.py", "load", False, "scrape", scrape_argv,
             stop_file=lambda a: a.run / "telemetry" / "STOP-scrape", log=lambda a: a.run / "telemetry" / "scrape.log"),
    Observer("collector", "atom_sysprof_collector.py", "node", False, "node", collector_argv,
             stop_file=lambda a: node_dir(a) / "STOP", log=collector_log),
    Observer("austin", "austin_tap.py", "collector", True, "austin",
             lambda a: ["--austin", a.austin, "--tap", str(RUNTIME / "austin_tap.py")],
             stop_file=lambda a: node_dir(a) / "STOP", log=lambda a: node_dir(a) / "samples"),
)
OBSERVER = {o.name: o for o in OBSERVERS}


def observers_path(a) -> Path:
    return a.run / "agent" / f"observers-{check_name(a.host, 'host')}.json"


def clear_stop_file(stop_file: Path) -> None:
    try:
        stop_file.unlink()
    except FileNotFoundError:
        pass
    except OSError as e:
        raise Fail(f"cannot remove the last {stop_file} ({e.strerror or e}): written by another identity?") from None


def cmd_observers_start(a) -> dict:
    P = Proc(a.proc)
    rec_path = observers_path(a)
    rec = load(rec_path) or {}
    plan = [o for o in OBSERVERS if o.scope in ("host", "load") and getattr(a, o.option)]
    if not plan:
        raise Fail("observers-start: --node-sampler and/or --scrape")
    argvs = [o.argv(a) for o in plan]  # each refusal before anything starts
    started = {}
    for o, argv in zip(plan, argvs):
        old = rec.get(o.name)
        if old and ours(old, P) and P.alive(old["pid"], old["start_ticks"]):
            raise Fail(f"the {o.name} observer of {a.host} already runs: pid {old['pid']}")
        if not (RUNTIME / o.script).is_file():
            raise Fail(f"no {o.script} beside the agent ({RUNTIME})")
        stop_file = o.stop_file(a)
        clear_stop_file(stop_file)
        got = spawn([sys.executable, "-I", str(RUNTIME / o.script), *argv, "--stop-file", str(stop_file)], o.log(a), P)
        rc = exited_at_once(got.pop("_popen"), a.settle)
        started[o.name] = {**got, "stop_file": str(stop_file), **({"exited": rc} if rc is not None else {})}
    rec.update(started)
    save_record(rec_path, rec)
    out = {"host": a.host, "started": started}
    dead = [f"the {k} observer exited at once with {v['exited']} (log {v['log']}): {' | '.join(log_tail(v['log']))}"
            for k, v in started.items() if "exited" in v]
    if dead:  # one that ended at start never ran: said now, not at stop
        out.update(ok=False, error="; ".join(dead))
    return out


def touch(path: Path) -> str | None:
    try:
        with open(path, "a"):
            pass
        return None
    except OSError as e:
        return e.strerror or str(e)


def cmd_observers_stop(a) -> dict:
    P = Proc(a.proc)
    rec = load(observers_path(a)) or {}
    out, ok = {}, True
    for kind in [o.name for o in reversed(OBSERVERS) if o.scope in ("host", "load")]:
        r = rec.get(kind)
        if not r:
            continue
        if not ours(r, P):
            out[kind] = {"stopped": None, "how": f"started in another pid namespace ({r.get('hostname')})"}
            ok = False
            continue
        if not P.alive(r["pid"], r["start_ticks"]):
            out[kind] = {"stopped": True, "how": "not running"}
            continue
        err = touch(Path(r["stop_file"]))
        how = "stop file" if err is None else f"stop file not written ({err})"
        left = wait_gone(P, [(r["pid"], r["start_ticks"])], a.timeout if err is None else 0)
        if left and kill(r["pid"], signal.SIGTERM):
            how += ", SIGTERM"
            left = wait_gone(P, left, 15)
        out[kind] = {"stopped": not left, "how": how, "pid": r["pid"]}
        ok = ok and not left
    status = load(a.run / "telemetry" / f"sampler-{a.host}.json")
    if status:
        out["sampler"] = {k: status.get(k) for k in ("stop_reason", "rows", "errors") if k in status}
    return {"ok": ok, "host": a.host, "observers": out}


def collect_path(a) -> Path:
    return a.run / "agent" / f"collect-{check_name(a.node, 'node')}.json"


def snapshot_live(d: dict | None, watch: dict, path: str, t0: float, stale: float, probation: float) -> bool:
    """A collector runs while its collector.json says running and its snapshot_epoch (its own clock) is fresh,
    changed within `stale` s on this clock, or the wait is younger than `probation` s: a file's mtime is the
    file server's clock and is never read."""
    if not d or d.get("status") != "running":
        return False
    snap, mono = d.get("snapshot_epoch") or 0, time.monotonic()
    if watch.setdefault(path, [snap, None])[0] != snap:
        watch[path] = [snap, mono]
    changed = watch[path][1]
    return (time.time() - snap < stale or (changed is not None and mono - changed < stale)
            or mono - t0 < probation)


def cmd_collect_start(a) -> dict:
    P = Proc(a.proc)
    col, aus = OBSERVER["collector"], OBSERVER["austin"]
    nd = node_dir(a)
    nd.mkdir(parents=True, exist_ok=True)
    rec_path = collect_path(a)
    old = load(rec_path)
    if old and ours(old, P):
        if P.alive(old["pid"], old["start_ticks"]):
            raise Fail(f"a collector already runs on {nd}: pid {old['pid']}")
    elif snapshot_live(load(nd / "collector.json"), {}, "x", 0.0, STALE_S, 0.0):
        raise Fail(f"{nd}/collector.json says running with a fresh snapshot: another collector writes there")
    if not a.spans_dir:
        (nd / "spans").mkdir(exist_ok=True)
    stop_file = col.stop_file(a)
    clear_stop_file(stop_file)
    argv = [sys.executable, "-I", str(RUNTIME / col.script), *col.argv(a), "--stop-file", str(stop_file)]
    austin = {"status": "not configured"}
    if getattr(a, aus.option):
        try:
            r = subprocess.run([a.austin, "-V"], capture_output=True, text=True, timeout=10, check=False)
            text = (r.stdout + r.stderr).strip().splitlines()
            austin = ({"status": "on", "bin": a.austin, "version": text[0] if text else ""} if r.returncode == 0 else
                      {"status": f"failed: {a.austin} -V exit {r.returncode}: {text[-1] if text else ''}"[:300]})
        except (OSError, subprocess.TimeoutExpired) as e:
            austin = {"status": f"failed: {getattr(e, 'strerror', None) or e}"}
        if austin["status"] == "on":
            argv += aus.argv(a)
    if austin["status"] != "on":  # no stacks: spans and /proc only
        austin["text"] = f"not measured: no stack samples (austin {austin['status']})"
    log = col.log(a)
    rec = spawn(argv, log, P)
    rc = exited_at_once(rec.pop("_popen"), a.settle)
    rec.update(node=a.node, node_dir=str(nd), stop_file=str(stop_file), spans_dir=str(a.spans_dir or nd / "spans"),
               austin=austin, point=a.point)
    out = save_record(rec_path, rec)
    if rc is not None:
        out = {**out, "ok": False, "exited": rc,
               "error": f"the collector exited at once with {rc} (log {log}): {' | '.join(log_tail(log))}"}
    return out


def cmd_collect_stop(a) -> dict:
    P = Proc(a.proc)
    nd = node_dir(a)
    rec = load(collect_path(a))
    mine = rec if rec and ours(rec, P) else None
    err = touch(OBSERVER["collector"].stop_file(a))
    how = ["STOP"] if err is None else [f"STOP not written ({err})"]
    if err is not None and mine and P.alive(mine["pid"], mine["start_ticks"]) and kill(mine["pid"], signal.SIGTERM):
        how.append("SIGTERM")
    t0, watch, cj = time.monotonic(), {}, nd / "collector.json"

    def live() -> bool:
        if mine:  # same namespace: the pid is the truth (a crashed collector leaves "running" behind)
            return P.alive(mine["pid"], mine["start_ticks"])
        return snapshot_live(load(cj), watch, str(cj), t0, STALE_S, PROBATION_S)

    while live() and time.monotonic() - t0 < a.timeout:
        time.sleep(0.5)
    if live() and mine and kill(mine["pid"], signal.SIGTERM):
        how.append("SIGTERM after the timeout")
        wait_gone(P, [(mine["pid"], mine["start_ticks"])], 15)
    still = live()
    d = load(cj) or {}
    return {"ok": not still, "node": a.node, "how": how, "live": still, "status": d.get("status"),
            "stop_reason": d.get("stop_reason"), "snapshot_epoch": d.get("snapshot_epoch"),
            "waited_s": round(time.monotonic() - t0, 1)}


# -- files: install, pack, status ------------------------------------------------------------------------------
def member_path(name: str) -> Path:
    p = Path(name)
    if p.is_absolute() or ".." in p.parts or not p.parts or name.startswith("/"):
        raise Fail(f"tar member {name!r}: not a plain relative path")
    return p


def cmd_install(a) -> dict:
    dest = a.run / member_path(a.dest)
    files, total = [], 0
    try:
        with tarfile.open(fileobj=sys.stdin.buffer, mode="r|*") as tf:
            for m in tf:  # all checked and read before any is written
                if m.isdir():
                    continue
                if not m.isreg():
                    raise Fail(f"tar member {m.name!r}: not a regular file")
                total += m.size
                if total > 64 << 20:
                    raise Fail("install: over 64 MiB")
                files.append((member_path(m.name), tf.extractfile(m).read(), m.mode))
    except tarfile.TarError as e:
        raise Fail(f"install: not a tar stream ({e})") from None
    out = []
    for rel, data, mode in files:
        p = dest / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
        tmp.write_bytes(data)
        os.chmod(tmp, 0o644 | (mode & 0o111))
        os.replace(tmp, p)
        out.append({"path": str(p), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    return {"dest": str(dest), "files": out}


def cmd_pack(a) -> int:
    root = a.run.resolve()
    subs = []
    for s in a.subtree:
        p = (root / member_path(s)).resolve()
        if p != root and root not in p.parents:
            raise Fail(f"pack {s}: outside {root}")
        subs.append(p)
    n, size, skipped = 0, 0, []
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz" if a.gzip else "w|") as tf:
        for sub in subs:
            if not sub.exists():
                skipped.append(f"{sub.relative_to(root)}: missing")
            walk = [(str(sub.parent), [], [sub.name])] if sub.is_file() else os.walk(sub)
            for d, dirs, names in walk:
                dirs.sort()
                for name in sorted(names):
                    p = Path(d) / name
                    try:  # lstat first: a link or FIFO is never opened
                        if not stat.S_ISREG(os.lstat(p).st_mode):
                            skipped.append(str(p.relative_to(root)))
                            continue
                        f = open(p, "rb")  # noqa: SIM115
                    except OSError as e:
                        skipped.append(f"{p.relative_to(root)}: {e.strerror or e}")
                        continue
                    with f:  # the size at open: a file still growing is cut there; one cut short fails the pack
                        try:
                            ti = tf.gettarinfo(arcname=str(p.relative_to(root)), fileobj=f)
                            tf.addfile(ti, f)
                        except OSError as e:
                            print(json.dumps({"ok": False, "error": f"pack {p}: {e}"}), file=sys.stderr)
                            return 1
                    n, size = n + 1, size + ti.size
    print(json.dumps({"ok": True, "files": n, "bytes": size, "skipped": skipped}), file=sys.stderr)
    return 0


def cmd_read_from(a) -> dict:
    """The driver's view of a file behind the prefix (an AIPerf log, an exit-code file): whole lines only."""
    try:
        with open(a.path, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            start = a.offset if a.offset <= size else 0  # a file cut shorter (rewritten): read it again
            f.seek(start)
            data = f.read(max(0, int(a.max)))
    except FileNotFoundError:
        return {"exists": False, "size": None, "next": a.offset, "text": ""}
    except OSError as e:
        raise Fail(f"{a.path}: {e.strerror or e}") from None
    end = len(data) if a.partial else data.rfind(b"\n") + 1
    return {"exists": True, "size": size, "start": start, "next": start + end, "reset": start != a.offset,
            "text": data[:end].decode(errors="replace")}


def cmd_log_slice(a) -> dict:
    """Bytes [start, end) of a server log (a path, or the pid's fd) into <run>/<out>: one point's slice."""
    if not (a.path or a.pid):
        raise Fail("log-slice: --path or --pid")
    src = Path(a.path) if a.path else Proc(a.proc).root / str(a.pid) / "fd" / str(a.fd)
    out = a.run / member_path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    try:
        with open(src, "rb") as f, open(tmp, "wb") as o:
            size = os.fstat(f.fileno()).st_size
            end = size if a.end is None else min(int(a.end), size)
            start = min(int(a.start), end)
            f.seek(start)
            left = end - start
            while left > 0:
                chunk = f.read(min(left, 1 << 20))
                if not chunk:
                    break
                o.write(chunk)
                left -= len(chunk)
    except OSError as e:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise Fail(f"{src}: {e.strerror or e}") from None
    os.replace(tmp, out)
    return {"src": str(src), "out": str(out), "start": start, "end": end, "size": size,
            "bytes": end - start - left, "short": int(a.start) > size}


def cmd_status(a) -> dict:
    P = Proc(a.proc)
    rows = []
    for f in sorted((a.run / "agent").glob("*.json")):
        rec, (kind, _, name) = load(f) or {}, f.stem.partition("-")
        parts = [(k, v) for k, v in rec.items() if isinstance(v, dict)] if kind == "observers" else [(kind, rec)]
        for what, r in parts:
            here = ours(r, P)
            rows.append({"what": what, "name": name, "pid": r.get("pid"),
                         "alive": P.alive(r.get("pid"), r.get("start_ticks")) if here else None,
                         "where": "here" if here else f"another pid namespace ({r.get('hostname')})"})
    return {"processes": rows}


# -- command line ----------------------------------------------------------------------------------------------
COMMANDS = {"install": cmd_install, "host-facts": cmd_host_facts, "stamp-loop": cmd_stamp_loop,
            "discover": cmd_discover, "atom-root": cmd_atom_root, "caps": cmd_caps, "gpus-idle": cmd_gpus_idle,
            "vram": cmd_vram, "disk": cmd_disk, "launch": cmd_launch, "ready": cmd_ready, "snapshot": cmd_snapshot,
            "log-locate": cmd_log_locate, "log-offset": cmd_log_offset, "stop-run": cmd_stop_run,
            "observers-start": cmd_observers_start, "observers-stop": cmd_observers_stop,
            "collect-start": cmd_collect_start, "collect-stop": cmd_collect_stop, "pack": cmd_pack,
            "status": cmd_status, "read-from": cmd_read_from, "log-slice": cmd_log_slice}
STDIN_DATA = ("install", "stamp-loop", "pack")  # stdin carries data, not options
REQUIRED = {"atom-root": "pid", "snapshot": "pid", "log-locate": "pid", "disk": "path", "launch": "name",
            "ready": "url", "observers-start": "host", "observers-stop": "host", "collect-start": "node",
            "collect-stop": "node", "read-from": "path", "log-slice": "out"}  # checked after --json-stdin


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise Fail(f"{self.prog}: {message}")


def parser() -> argparse.ArgumentParser:
    ap = Parser(prog="atom_sysprof_agent.py", description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, default=RUNTIME.parent, help="the run dir as this namespace sees it")
    ap.add_argument("--proc", type=Path, default=Path("/proc"))
    ap.add_argument("--sys", type=Path, default=Path("/sys"))
    ap.add_argument("--json-stdin", action="store_true", help="more options as one JSON object on stdin")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = {name: sub.add_parser(name) for name in COMMANDS}
    p["install"].add_argument("--dest", default="runtime", help="dir under <run>")
    for name in ("host-facts", "snapshot"):
        p[name].add_argument("--out", help="also write the JSON here")
    p["host-facts"].add_argument("--name", help="the spec's host name")
    p["discover"].add_argument("--title-prefix", default=os.environ.get("ATOM_PROCESS_NAME_PREFIX") or "ATOM")
    for name in ("atom-root", "snapshot", "log-locate", "log-offset", "caps", "stop-run", "ready"):
        p[name].add_argument("--pid", type=int)
    p["atom-root"].add_argument("--python", help="the server's interpreter (default /proc/<pid>/exe)")
    p["atom-root"].add_argument("--copy-inputs", action="store_true", help="copy interactivity.py to <run>/inputs/atom")
    p["atom-root"].add_argument("--timeout", type=float, default=60.0)
    p["snapshot"].add_argument("--name")
    for name in ("log-locate", "log-offset"):
        p[name].add_argument("--fd", type=int, default=1)
    p["log-offset"].add_argument("--path")
    p["caps"].add_argument("--austin", help="austin binary to run with -V")
    for name in ("gpus-idle", "vram", "ready"):
        p[name].add_argument("--gpus", help="PCI addresses or GPU-<hex> UUIDs, comma separated, or all")
        p[name].add_argument("--vram-mib", type=float, default=1024.0, help="VRAM at or below this is idle")
    p["gpus-idle"].add_argument("--samples", type=int, default=3)
    for name in ("gpus-idle", "vram"):
        p[name].add_argument("--every", type=float, default=0.5)
    p["disk"].add_argument("--path")
    p["disk"].add_argument("--growth-s", type=float, default=0.0)
    for name in ("launch", "ready", "stop-run"):
        p[name].add_argument("--name")
    for name in ("launch", "stop-run"):
        p[name].add_argument("--run-id", help="the run marker's value")
    p["launch"].add_argument("--node", help="spans in <run>/sysprof/<node>/spans")
    p["launch"].add_argument("--spans-dir")
    p["launch"].add_argument("--roles", help="ATOM_SYSPROF_ROLES")
    p["launch"].add_argument("--env", action="append", default=[], help="K=V, repeated")
    p["launch"].add_argument("--no-hook", dest="hook", action="store_false", help="run marker only")
    p["launch"].add_argument("--log")
    p["launch"].add_argument("--cwd")
    p["launch"].add_argument("--settle", type=float, default=0.5, help="s to see an immediate exit")
    p["ready"].add_argument("--url")
    p["ready"].add_argument("--log")
    p["ready"].add_argument("--log-offset", type=int)
    p["ready"].add_argument("--mode", choices=("completion", "health"), default="completion")
    p["ready"].add_argument("--health-path", default="/health")
    p["ready"].add_argument("--model", help="default: the first of /v1/models")
    p["ready"].add_argument("--max-tokens", type=int, default=8)
    p["ready"].add_argument("--timeout", type=float, default=3600.0)
    p["ready"].add_argument("--request-timeout", type=float, default=300.0)
    p["ready"].add_argument("--poll", type=float, default=5.0)
    p["ready"].add_argument("--fatal", help="regex of fatal log lines (default FATAL)")
    p["ready"].add_argument("--no-vram-check", action="store_true", help="a router or service: it holds no VRAM")
    p["stop-run"].add_argument("--timeout", type=float,
                               help="s after SIGTERM (default ATOM_SHUTDOWN_TIMEOUT_S + grace)")
    p["stop-run"].add_argument("--grace", type=float, default=10.0)
    p["stop-run"].add_argument("--kill-wait", type=float, default=30.0)
    for name in ("observers-start", "observers-stop"):
        p[name].add_argument("--host", help="the spec's host name (telemetry file names)")
    p["observers-start"].add_argument("--node-sampler", action="store_true")
    p["observers-start"].add_argument("--scrape", action="store_true")
    p["observers-start"].add_argument("--target", action="append", default=[], help="name=url[,kind=..]")
    p["observers-start"].add_argument("--interval", type=float, default=10.0)
    p["observers-start"].add_argument("--mooncake", action="store_true")
    p["observers-start"].add_argument("--title-prefix")
    p["observers-start"].add_argument("--watch")
    p["observers-start"].add_argument("--no-gpuclk", action="store_true")
    for name in ("observers-start", "collect-start"):
        p[name].add_argument("--settle", type=float, default=0.5, help="s to see an immediate exit")
    p["observers-stop"].add_argument("--timeout", type=float, default=120.0)
    for name in ("collect-start", "collect-stop"):
        p[name].add_argument("--node")
    p["collect-start"].add_argument("--spans-dir")
    p["collect-start"].add_argument("--duration", type=float, default=0.0)
    p["collect-start"].add_argument("--austin")
    p["collect-start"].add_argument("--rates")
    p["collect-start"].add_argument("--max-austin", type=int, default=32)
    p["collect-start"].add_argument("--stop-timeout", type=float, default=20.0)
    p["collect-start"].add_argument("--cpu-period", type=float, default=1.0)
    p["collect-start"].add_argument("--host", help="host name in the drain file names")
    p["collect-start"].add_argument("--point", help="log to <run>/points/<point>/collect-<node>.log")
    p["collect-stop"].add_argument("--timeout", type=float, default=45.0)
    p["read-from"].add_argument("--path")
    p["read-from"].add_argument("--offset", type=int, default=0)
    p["read-from"].add_argument("--max", type=int, default=1 << 20, help="bytes read at most")
    p["read-from"].add_argument("--partial", action="store_true", help="also a last line without its newline")
    p["log-slice"].add_argument("--path")
    p["log-slice"].add_argument("--pid", type=int)
    p["log-slice"].add_argument("--fd", type=int, default=1)
    p["log-slice"].add_argument("--start", type=int, default=0)
    p["log-slice"].add_argument("--end", type=int)
    p["log-slice"].add_argument("--out", help="file under <run>")
    p["pack"].add_argument("subtree", nargs="+")
    p["pack"].add_argument("--gzip", action="store_true")
    return ap


def parse(argv: list[str]) -> argparse.Namespace:
    rest = []
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1:]
    a = parser().parse_args(argv)
    a.argv = rest
    if a.json_stdin:
        if a.cmd in STDIN_DATA:
            raise Fail(f"{a.cmd} reads stdin itself: no --json-stdin")
        try:
            more = json.loads(sys.stdin.read() or "{}")
        except ValueError as e:
            raise Fail(f"--json-stdin: {e}") from None
        if not isinstance(more, dict):
            raise Fail("--json-stdin: a JSON object")
        for k, v in more.items():
            key = k.replace("-", "_")
            if key not in vars(a) or key in ("cmd", "json_stdin"):
                raise Fail(f"--json-stdin: {a.cmd} has no option {k!r}")
            setattr(a, key, v)
    if a.cmd in REQUIRED and getattr(a, REQUIRED[a.cmd].replace("-", "_")) in (None, ""):
        raise Fail(f"{a.cmd}: --{REQUIRED[a.cmd]} is required")
    for key in ("run", "proc", "sys"):
        setattr(a, key, Path(getattr(a, key)))
    if isinstance(getattr(a, "env", None), list):
        bad = [e for e in a.env if "=" not in e]
        if bad:
            raise Fail(f"--env K=V: {bad}")
        a.env = dict(e.split("=", 1) for e in a.env)
    if isinstance(getattr(a, "target", None), str):
        a.target = [a.target]
    return a


def main(argv: list[str] | None = None) -> int:
    try:
        a = parse(sys.argv[1:] if argv is None else argv)
        out = COMMANDS[a.cmd](a)
    except Fail as e:
        out = {"ok": False, "error": str(e)}
    except Exception as e:  # noqa: BLE001 - the driver reads one JSON line, a bug included
        out = {"ok": False, "error": f"agent error: {e!r}"}
    if out is None or isinstance(out, int):  # a stream (stamp-loop, pack) wrote its own output
        return out or 0
    out = {"ok": True, **out} if "ok" not in out else out
    sys.stdout.write(json.dumps(out) + "\n")
    sys.stdout.flush()
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

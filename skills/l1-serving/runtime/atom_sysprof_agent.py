# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""atom_sysprof_agent.py: the one program the sysprof driver runs on a host or node, through the user's exec prefix.

    <host.exec> [<node.exec>] python3 -I <run>/runtime/atom_sysprof_agent.py [--run <run>] <command> [options]

Stdlib only, Python >= 3.10. It runs from the runtime installed in the run dir and puts its own directory first on
sys.path (`python3 -I` leaves it off) to import its siblings drain, daemon and launchfacts; the scripts it starts
(node sampler, scraper, collector) sit beside it. <run> defaults to the parent of this file's directory. Each
command prints one JSON object ("ok" true or false, "error" on a refusal) and exits 0, or 1 when "ok" is false;
`stamp-loop` and `pack` stream instead. An ssh prefix hands the argv to a remote shell and a docker one does not, so
an argv carries only [A-Za-z0-9_./:=,@%+-]; any other value (a regex, a server argv, JSON) comes as one JSON object
on stdin with --json-stdin, its keys the options' names. It acts as the identity of the exec prefix, no more.

  host-facts [--name H] [--out F]      hostname, kernel, user, pid namespace, Python, clk_tck, CPUs, NUMA memory,
                                       compaction and THP settings, zone offset, GPUs (drm and KFD topology)
                                       (one shot)
  stamp-loop                           one time.time_ns() per stdin line: the stamp loop of clock_offset(exec=...)
  discover [--title-prefix P]          ATOM servers by entrypoint argv or <P>:: titles, the router: ports, kv role,
                                       GPU count, hook env, spans dir, fd-1 log
  atom-root --pid P                    under the server's interpreter (-I, no ATOM import): the ATOM root, its git
                                       sha, interactivity.py, and the argv defaults read from source by ast
  caps [--austin B] [--pid P]          CAP_SYS_PTRACE in CapEff, yama ptrace_scope, `austin -V`; never attaches
  disk --path D [--growth-s S]         free space, writable, size and growth of a dir
  snapshot --pid P                     full cmdline, filtered + redacted environ, ids, spans dir, log and log clock
  log-locate --pid P / log-offset      where fd 1 points / the log's size now
  observers-start / observers-stop     this host's node sampler and /metrics scraper
  collect-start / collect-stop         the collector on <run>/nodes/<node>; STOP written by this identity, liveness
                                       from the pid or collector.json snapshot_epoch, never a file's mtime
  pack SUBTREE...                      a tar stream of <run>/SUBTREE on stdout, names relative to <run>
  read-from --path F [--offset N]      F's whole lines from byte N on (at most --max bytes), as text
  log-slice (--path F | --pid P) --start N --out REL   bytes [N, --end or the size now) of a log into <run>/REL
  status                               each process this agent started under <run> in this pid namespace: alive?
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import fnmatch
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
from pathlib import Path
from typing import Callable, NamedTuple

RUNTIME = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(RUNTIME))

import daemon  # noqa: E402
import drain  # noqa: E402
from launchfacts import FALLBACK, FALLBACK_SOURCE, option, server_gpus  # noqa: E402
from launchfacts import FLAGS as DEFAULT_FLAGS  # noqa: E402

HOST_PID_NS = 0xEFFFFFFC  # PROC_PID_INIT_INO: the host's (initial) pid namespace
NAME = re.compile(r"[A-Za-z0-9_.@%+-]+")  # a name that becomes part of a file name
ENTRYPOINTS = ("atom.entrypoints.openai_server", "atom.entrypoints.openai.api_server",
               "atom.entrypoints.atomesh.server")
MESH_ENTRY, MESH_PORT = "atom.entrypoints.atomesh.server", 30000  # atomesh standalone: the router's --port
WEIGHT_CACHE = "atom.model_loader.weight_cache"  # its daemon is titled like a server: never one
ROUTER = "atomesh"  # ATOM's router binary (atom/mesh), --port 30000, --prometheus-port 29000
PD_BACKENDS, PD_DEFAULT = ("moriio", "mooncake"), "moriio"  # ATOM kv_transfer/disaggregation/factory.py
ENV_PREFIXES = ("ATOM_", "AITER_", "AIPERF_", "OFFLOAD_")
ENV_NAMES = {"TZ", "PYTHONPATH", "OMP_NUM_THREADS", "GPU_MAX_HW_QUEUES", "MORI_SHMEM_HEAP_SIZE",
             "ENABLE_TORCH_PROFILER", "ENABLE_RTL_PROFILER", "USE_ATOMESH_ENTRYPOINTS", "VLLM_PP_LAYER_PARTITION"}
SECRET = re.compile("TOKEN|KEY|SECRET|PASSWORD", re.IGNORECASE)  # shared/conventions.md redaction rule
INTERACTIVITY = ".github/scripts/atomesh/interactivity.py"
ARG_UTILS = "atom/model_engine/arg_utils.py"
CAP_SYS_PTRACE = 19
STALE_S, PROBATION_S = 30.0, 12.0  # collector.json: a fresh snapshot_epoch, and the wait's first seconds
PAGE_KIB = os.sysconf("SC_PAGE_SIZE") // 1024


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
    daemon.write_json(path, data)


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


OWN = Proc(Path("/proc"))  # the processes this agent starts, tracked in its own namespace whatever --proc observes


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


def gpu_table(sysfs: Path) -> list[dict]:
    """Every GPU of drm and KFD topology (card, gpu_id, UUID), keyed by PCI address; reads nothing it judges."""
    rows: dict[str, dict] = {}
    for d in sorted((sysfs / "class/drm").glob("card*")):
        dev = d / "device"
        if re.fullmatch(r"card\d+", d.name) and (dev / "mem_info_vram_used").exists():
            pci = dev.resolve().name
            rows[pci] = {"pci": pci, "card": d.name, "kfd_gpu_id": None, "uuid": None}
    for n in (sysfs / "class/kfd/kfd/topology/nodes").glob("*"):
        gid = read(n / "gpu_id")
        if not gid.isdigit() or gid == "0":
            continue  # a CPU node
        props = dict(line.split()[:2] for line in read(n / "properties").splitlines() if len(line.split()) >= 2)
        try:
            pci = pci_of(int(props.get("domain", "0")), int(props["location_id"]))
        except (KeyError, ValueError):
            continue
        row = rows.setdefault(pci, {"pci": pci, "card": None, "kfd_gpu_id": None, "uuid": None})
        row["kfd_gpu_id"] = gid
        if props.get("unique_id", "").isdigit():  # ROCR_VISIBLE_DEVICES names it GPU-<16 hex digits>
            row["uuid"] = f"GPU-{int(props['unique_id']):016x}"
    return [rows[k] for k in sorted(rows)]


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
             "clock": log_clock(os.environ.get("TZ")), "gpus": gpu_table(a.sys)}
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
           "target_uid": target_uid, "ptrace_ok": ok, "why": why, "austin_spans_only": OBSERVER["austin"].spans_only}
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
        p = option(argv, ("--port",)) or option(argv, ("--server-port",))
        return (int(p), "argv --port / --server-port (atomesh)") if p and p.isdigit() else (MESH_PORT,
                                                                                         "atomesh default")
    p = option(argv, ("--server-port",))
    if p and p.isdigit():
        return int(p), "argv --server-port"
    return 8000, "ATOM default" if env is not None else "ATOM default (environ not readable: atomesh mode unknown)"


def kv_role(argv: list[str]) -> dict:
    """The P/D role of a server from its --kv-transfer-config: ATOM's disaggregated_kv_role rule
    (pd_producer.py): the connector name classifies, a missing name is moriio, `multi` nests."""
    raw = option(argv, ("--kv-transfer-config",))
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
    """GPUs of one server (launchfacts.server_gpus) and the sizes it is the product of."""
    try:
        gpus = server_gpus(argv)
    except ValueError:
        return {"gpus": None, "error": "a parallel size is not an integer"}
    tp, pp, dp = (int(option(argv, (name,)) or 1) for name in
                  ("--tensor-parallel-size", "--pipeline-parallel-size", "--data-parallel-size"))
    return {"tp": tp, "pp": pp, "dp": dp, "dp_attention": option(argv, ("--enable-dp-attention",)) is not None,
            "gpus": gpus}


HOOK_NO_DIR = ("ATOM_SYSPROF_SPANS=1 but no PYTHONPATH entry is a sysprof runtime dir (sitecustomize.py beside "
               "atom_sysprof_spans.py): the hook never loads; PYTHONPATH={pythonpath!r}")
HOOK_SHADOWED = ("ATOM_SYSPROF_SPANS=1 but {other} holds a sitecustomize before the sysprof runtime dir {runtime} on "
                 "PYTHONPATH: Python imports only the first sitecustomize, so the hook loads only if that one runs "
                 "the next (as the runtime's own does)")


def _has_sitecustomize(d: str) -> bool:
    """Whether the sys.path entry ``d`` gives a ``sitecustomize`` (a source, bytecode or extension file, or a package):
    site imports only the first one on the path."""
    try:
        names = os.listdir(d)
    except OSError:
        return False
    return any(n.startswith("sitecustomize.") and n.endswith((".py", ".pyc", ".so")) for n in names) or any(
        os.path.isfile(os.path.join(d, "sitecustomize", f"__init__.{x}")) for x in ("py", "pyc"))


def hook_path(env: dict, cwd: str | None) -> tuple[str | None, str | None]:
    """The sysprof runtime dir a server's PYTHONPATH loads the hook from, and why it does not: no runtime dir on it
    (HOOK_NO_DIR) or another sitecustomize before it (HOOK_SHADOWED). An entry resolves as the interpreter resolves
    it at start-up: a relative one against the server's cwd, an empty one is the cwd."""
    pp, before = env.get("PYTHONPATH", ""), []
    for p in pp.split(os.pathsep) if pp else []:
        d = p if os.path.isabs(p) else os.path.normpath(os.path.join(cwd, p)) if cwd else (p or os.curdir)
        if all(os.path.isfile(os.path.join(d, f)) for f in ("sitecustomize.py", "atom_sysprof_spans.py")):
            return d, (HOOK_SHADOWED.format(other=before[0], runtime=d) if before else None)
        if _has_sitecustomize(d):
            before.append(d)
    return None, HOOK_NO_DIR.format(pythonpath=pp)


def hook_state(env: dict | None, err: str | None, drains: list[str], cwd: str | None = None) -> dict:
    """Whether a server's hook is armed. ``path_error`` (the harness refuses the server) when its env asks for the hook
    (ATOM_SYSPROF_SPANS=1), no drain file is open and its PYTHONPATH has no runtime dir (hook_path); armed None (not
    told) with another sitecustomize before the runtime dir: the hook loads when that one runs the next."""
    out = {"recording": bool(drains)}
    if env is None:
        out.update(armed=True if drains else None, why=f"environ not readable ({err})")
        return out
    out["env"] = {k: v for k, v in sorted(env.items()) if k.startswith("ATOM_SYSPROF_")}
    out["runtime_dir"], problem = hook_path(env, cwd)
    if env.get("ATOM_SYSPROF_SPANS") != "1":
        out.update(armed=bool(drains), why="ATOM_SYSPROF_SPANS is not 1")
    elif problem and not drains and out["runtime_dir"] is None:
        out.update(armed=False, why=problem, path_error=problem)
    elif problem and not drains:  # shadowed: armed only if that sitecustomize chains, which no path tells
        out.update(armed=None, why=problem)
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

    servers, routers, claimed = [], [], set()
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
            continue
        env, err = P.environ(pid)
        fds = {p: P.fds(p) for p in [pid, *members]}
        drains = sorted({os.path.dirname(t) for d in fds.values() for t in d.values()
                         if fnmatch.fnmatchcase(os.path.basename(t), drain.DRAIN_GLOB)})
        prefix = (env or {}).get("ATOM_PROCESS_NAME_PREFIX") or a.title_prefix
        port, port_source = server_port(argv, env)
        servers.append({
            **brief(stats[pid], P), "start_ticks": stats[pid]["start_ticks"], "uid": P.uid(pid),
            "exe": P.link(pid, "exe"), "found_by": "argv" if entrypoint(argv) else "title",
            "entrypoint": entrypoint(argv), "argv": argv,
            "port": port,
            "port_source": port_source,
            "listening": P.listening(pid, fds[pid]), "kv": kv_role(argv), "parallel": parallel(argv),
            "hook": hook_state(env, err, drains, P.link(pid, "cwd")), "spans_dir": spans_dirs(env, drains),
            "log": log_locate(P, pid), "title_prefix": prefix,
            "processes": [{"pid": c, "title": title(cmds[c])} for c in members if titled(c, prefix)]})
    for pid in sorted(stats):
        argv = cmds[pid]
        if argv and os.path.basename(argv[0]) == ROUTER:
            port, prom = option(argv, ("--port",)), option(argv, ("--prometheus-port",))
            routers.append({**brief(stats[pid], P), "argv": argv,
                            "port": int(port) if port and port.isdigit() else 30000,
                            "prometheus_port": int(prom) if prom and prom.isdigit() else 29000,
                            "log": log_locate(P, pid)})
    return {"hostname": socket.gethostname(), **{k: v for k, v in identity(P).items() if k.startswith("pid_ns")},
            "title_prefix": a.title_prefix, "servers": servers, "routers": routers}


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
    out["argv"] = {k: option(argv, (f,)) for k, f in DEFAULT_FLAGS.items()}
    return out


# -- snapshot and logs -----------------------------------------------------------------------------------------
def cmd_snapshot(a) -> dict:
    P = Proc(a.proc)
    st = P.stat(a.pid)
    if not st:
        raise Fail(f"no process {a.pid}")
    env, err = P.environ(a.pid)
    fds = P.fds(a.pid)
    drains = sorted({os.path.dirname(t) for t in fds.values()
                     if fnmatch.fnmatchcase(os.path.basename(t), drain.DRAIN_GLOB)})
    rec = {"name": a.name, **brief(st, P), "ppid": st["ppid"], "start_ticks": st["start_ticks"], "uid": P.uid(a.pid),
           "exe": P.link(a.pid, "exe"), "cwd": P.link(a.pid, "cwd"), "argv": P.cmdline(a.pid),
           "environ": env_filter(env) if env is not None else None,
           "environ_error": err, "title_prefix": (env or {}).get("ATOM_PROCESS_NAME_PREFIX") or "ATOM",
           "title_prefix_source": "environ" if (env or {}).get("ATOM_PROCESS_NAME_PREFIX") else "ATOM default"
           if env is not None else "assumed ATOM default (environ not readable)",
           "hook": hook_state(env, err, drains, P.link(a.pid, "cwd")), "spans_dir": spans_dirs(env, drains),
           "log": log_locate(P, a.pid),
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
    return a.run / "nodes" / check_name(a.node, "node")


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
    """A default recording's collector (--title-prefix) samples the processes with that title, a span mode one the
    writers of the spans dir's drain files."""
    found = (["--title-prefix", a.title_prefix] if a.title_prefix else
             ["--spans-dir", str(a.spans_dir or node_dir(a) / "spans")])
    return ["--out", str(node_dir(a)), *found, "--proc", str(a.proc),
            "--cpu-period", str(a.cpu_period), "--max-austin", str(a.max_austin), "--stop-timeout", str(a.stop_timeout),
            *(["--rates", a.rates] if a.rates else []), *(["--duration", str(a.duration)] if a.duration else []),
            *(["--host", a.host] if a.host else [])]


def collector_log(a) -> Path:
    return node_dir(a) / "collect.log"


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
    P = OWN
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
    P = OWN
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
    P = OWN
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
    if not a.spans_dir and not a.title_prefix:
        (nd / "spans").mkdir(exist_ok=True)
    stop_file = col.stop_file(a)
    clear_stop_file(stop_file)
    argv = [sys.executable, "-I", str(RUNTIME / col.script), *col.argv(a), "--stop-file", str(stop_file)]
    austin = {"status": "not configured"}
    if getattr(a, aus.option) and aus.spans_only and a.title_prefix:
        austin = {"status": "off: it runs in span mode only"}
    elif getattr(a, aus.option):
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
    rec.update(node=a.node, node_dir=str(nd), stop_file=str(stop_file),
               spans_dir=None if a.title_prefix else str(a.spans_dir or nd / "spans"), austin=austin)
    out = save_record(rec_path, rec)
    if rc is not None:
        out = {**out, "ok": False, "exited": rc,
               "error": f"the collector exited at once with {rc} (log {log}): {' | '.join(log_tail(log))}"}
    return out


def cmd_collect_stop(a) -> dict:
    P = OWN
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


# -- files: pack, status ------------------------------------------------------------------------------
def member_path(name: str) -> Path:
    p = Path(name)
    if p.is_absolute() or ".." in p.parts or not p.parts or name.startswith("/"):
        raise Fail(f"tar member {name!r}: not a plain relative path")
    return p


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
    P = OWN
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
COMMANDS = {"host-facts": cmd_host_facts, "stamp-loop": cmd_stamp_loop,
            "discover": cmd_discover, "atom-root": cmd_atom_root, "caps": cmd_caps, "disk": cmd_disk,
            "snapshot": cmd_snapshot, "log-locate": cmd_log_locate, "log-offset": cmd_log_offset,
            "observers-start": cmd_observers_start, "observers-stop": cmd_observers_stop,
            "collect-start": cmd_collect_start, "collect-stop": cmd_collect_stop, "pack": cmd_pack,
            "status": cmd_status, "read-from": cmd_read_from, "log-slice": cmd_log_slice}
STDIN_DATA = ("stamp-loop", "pack")  # stdin carries data, not options
REQUIRED = {"atom-root": "pid", "snapshot": "pid", "log-locate": "pid", "disk": "path", "observers-start": "host",
            "observers-stop": "host", "collect-start": "node", "collect-stop": "node", "read-from": "path",
            "log-slice": "out"}  # checked after --json-stdin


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
    for name in ("host-facts", "snapshot"):
        p[name].add_argument("--out", help="also write the JSON here")
    p["host-facts"].add_argument("--name", help="the spec's host name")
    p["discover"].add_argument("--title-prefix", default=os.environ.get("ATOM_PROCESS_NAME_PREFIX") or "ATOM")
    for name in ("atom-root", "snapshot", "log-locate", "log-offset", "caps"):
        p[name].add_argument("--pid", type=int)
    p["atom-root"].add_argument("--python", help="the server's interpreter (default /proc/<pid>/exe)")
    p["atom-root"].add_argument("--copy-inputs", action="store_true", help="copy interactivity.py to <run>/inputs/atom")
    p["atom-root"].add_argument("--timeout", type=float, default=60.0)
    p["snapshot"].add_argument("--name")
    for name in ("log-locate", "log-offset"):
        p[name].add_argument("--fd", type=int, default=1)
    p["log-offset"].add_argument("--path")
    p["caps"].add_argument("--austin", help="austin binary to run with -V")
    p["disk"].add_argument("--path")
    p["disk"].add_argument("--growth-s", type=float, default=0.0)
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
    p["collect-start"].add_argument("--title-prefix", help="a default recording: the processes titled <prefix>::")
    p["collect-start"].add_argument("--duration", type=float, default=0.0)
    p["collect-start"].add_argument("--austin")
    p["collect-start"].add_argument("--rates")
    p["collect-start"].add_argument("--max-austin", type=int, default=32)
    p["collect-start"].add_argument("--stop-timeout", type=float, default=20.0)
    p["collect-start"].add_argument("--cpu-period", type=float, default=1.0)
    p["collect-start"].add_argument("--host", help="host name in the drain file names")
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
    a = parser().parse_args(argv)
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

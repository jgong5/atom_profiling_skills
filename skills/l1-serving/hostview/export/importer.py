# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Import one point of a run directory (``runsrc.SkillRun``) into one run-level Perfetto trace.

Every stream is shifted onto the reference clock by its host's clock offset. Sources, all optional:
- ``telemetry/sched-<host>.csv`` / ``procinfo-<host>.csv``: per-process CPU,
  run-queue wait and thread count at 1 Hz -> process counter tracks.
- ``telemetry/{gpu,nic,mem}-<host>.csv``: node counters at 1 Hz.
- ``telemetry/gpuclk-<host>.csv`` / ``gpumap-<host>.csv`` (the gpuclk sampler): each GPU's sclk, power, power cap
  and junction temperature at 1 Hz on the node, and per PP stage on ``PP stage <k> GPU (<pci>)``: the GPU its
  runner holds (``kfdvram-<host>.csv`` pid -> KFD gpu_id -> gpumap's PCI address) with that GPU's busy %.
- ``telemetry/scrape.jsonl[.gz]``: Prometheus samples every ~10 s -> engine tracks, one per row of
  ``tracks.ENGINE_TRACKS`` (PP stage parts and loop parts, pd-send phases, scheduler queues, admission stops and
  gate-closed seconds, deferred-free legs, decode steps, GC pauses, router branches, Store masters) and the few
  that combine two series. The PP stages are the union of the pp-stage family's ``pp_rank`` labels and pd-send's
  ``pp_rank`` labels; without the pp-stage family a stage carries the device timer's busy share
  (``gpu_forward_seconds``, compute + upstream wait: an upper bound of compute, never 'device: compute share').
  Failed requests carry ``error = 1`` on their slice. Error records count as rounds a target was down;
  ``.jsonl.gz`` (one gzip member per stopped scraper) and ``.jsonl`` (a scraper killed after a resume) are both
  read, a record in both once; targets map to nodes through ``telemetry/targets.json``, and a target it does not
  list is said, not guessed.
- ``nodes/<node>/procs.jsonl`` (the collector, read by export-run): the processes it recorded, their roles and
  namespace pids, joined to the node sampler's host pids on their start time.
- ``logs/<server>.log``: the producer's 'Scheduled prefill batch' passes, 'Gates closed' summaries,
  ``[OFFLOAD-LOAD-PROF]`` (``storeload.py``: one ``store load summary`` instant) and ``[OFFLOAD-LOOKUP-STATS]``
  (``atom.store_lookups``) lines; each decode's '[Cache Pool]' prefix-cache retention.
- the point's AIPerf dir (``aiperf.AiperfDir``, read once): per-request records -> request lanes (request slice with
  a TTFT child; the session instance and its parent, ``x_correlation_id`` / ``parent_correlation_id``, for
  ``atom.sessions``).
- the router's log, the point's AIPerf log (its zone and phases per ``aiperf.py``), the records and the sched csv:
  router / client health per second from the client's start (``router_client_health``, ``atom.router``).
- A decode's steps: ``atom:forward_steps_total`` (dp_rank 0 when labelled), else ATOM main's
  ``atom:decode_batch_size_count{dp_rank="0"}`` (``tracks.STEPS_STAND_IN``), named by a 'decode steps source'
  instant, the process label ``decode_steps=`` and the target's forward-steps coverage.

Also the 'profiling window' args from the phase summary (``pointsum``), one ``atom.launch`` instant per server,
router and service (its launch snapshot; a server's node tag and its launch facts: seats, graph sizes and token
budget with their sources, ``launchfacts``), one ``atom.clock`` instant per host with an offset, ``atom.coverage``
instants (``coverage``: what was measured and the status of what was not), and on a host with several nodes the GPU
tracks split per node and the NICs on a host-level process. KFD rows with ``#tick`` coverage lines (the node sampler
writes a row on change) count a delta across a gap the ticks cover; older CSVs keep the 5 s rule.

Processes come from one table per node keyed by host pid (``_table``), named once (``naming``). A process the
collector recorded uses its container pid in ``node_pid`` (``pid_ns=container``), the pid its sysprof data is
written under; otherwise the host pid (``pid_ns=host``).
"""

from __future__ import annotations

import bisect
import csv
import datetime as dt
import gzip
import itertools
import json
import re
import shlex
import urllib.parse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import launchfacts
from hostview import CONTRACT, clocks
from hostview import coverage as cov
from atom_sysprof_catalog import match_title
from hostview.aiperf import LOG, AiperfDir, Record
from hostview.export import naming
from hostview.export.nodedir import ProcRec
from hostview.export.tracks import ENGINE_TRACKS
from hostview.query import thresholds
from hostview.runsrc import LOG_ATOM, POINT_SCHEMA, Node, SkillRun
from hostview.trace.writer import TraceWriter, node_pid

S = 1_000_000_000
_LABEL = re.compile(r'(\w+)="([^"]*)"')
_CACHE_POOL = re.compile(r"\[Cache Pool\s*\] used \d+ \(\d+%\), free \d+ \(\d+%\), retained-cache (\d+), "
                         r"evicted this interval \d+ \(total (\d+)\)")
_GATE_SECS = re.compile(r"(\w+) ([\d.]+)s")
_QUANTILE_HISTS = ("atom:pd_send_phase_seconds_bucket", "atom:pd_kv_transfer_seconds_bucket", "atom:request_queue_time_seconds_bucket")
_PP_STAGE = ("atom:pp_stage_seconds_total", "atom:pp_stage_steps_total")  # the pp-stage family (ROCm/ATOM#4369)
_FORWARD_STEPS = next(t for t in ENGINE_TRACKS if t.coverage == "forward-steps")  # its stand-in names its source
_PASS = re.compile(r"Scheduled prefill batch: \d+ reqs, (\d+) new tokens")
_LOOKUPS = re.compile(r"\[OFFLOAD-LOOKUP-STATS\] lookups=(\d+) uneven_lookups=(\d+) stranded_objects=(\d+)")
# Mooncake's flags (gflags: '--' or '-', '=' or a space) and their defaults; a size is bytes or a number with a unit
MC_SEGMENT, MC_MASTER, MC_METRICS_PORT, MC_PORT = "4 GB", "127.0.0.1:50051", 9003, 50051
_MC_SIZE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:([KMGT])B)?", re.I)
_MC_UNIT = re.compile(r"(?<=\d)\s+(?=[KMGT]B(?:\s|$))", re.I)  # '4 GB': one argv item, two words in procinfo
KFD_EVICTED = thresholds()["kfd_evicted_share"]  # the verdict's V1: a GPU process evicted over this share of the window
KFD_TICK_GAP_S = 45.0  # tick lines further apart: the sampler stopped between them (it writes one every 30 s)
SMALL_PASS_SHORT = 64  # new tokens: a pass more than this short of the token budget left it unfilled
_USER_HZ = 100  # /proc/<pid>/stat start time unit when the collector does not say (clk_tck)
_STAGE_GPU_MIB = 256  # a stage process's GPU: where it holds >= this much VRAM (a context alone is ~2 MiB)
# gpuclk-<host>.csv column -> (track name, unit); the node's tracks are "gpu<i> <name> (<pci>)"
_GPUCLK = (("sclk_mhz", "sclk MHz", "MHz"), ("power_w", "power W", "W"), ("power_cap_w", "power cap W", "W"),
           ("temp_junction_c", "junction C", "C"))


def _ns(t: float) -> int:
    return round(t * S)


def _labels(key: str) -> tuple[str, dict[str, str]]:
    name, _, rest = key.partition("{")
    return name, dict(_LABEL.findall(rest))


def _num(x: str | None) -> float | None:
    """A CSV cell as a number; empty (unreadable when sampled) or torn -> None."""
    try:
        return float(x) if x else None
    except ValueError:
        return None


class Sample(dict):
    """One scrape of one target, {series key: value}, indexed by metric name."""

    __slots__ = ("by_name",)
    _parsed: ClassVar[dict[str, dict[str, str]]] = {}  # series key -> labels, shared by every sample

    def __init__(self, m: dict[str, float]):
        super().__init__(m)
        self.by_name: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for k, v in m.items():
            self.by_name[k.partition("{")[0]].append((k, v))

    def series(self, name: str):
        """(labels, value) of every series of metric ``name``."""
        for k, v in self.by_name.get(name, ()):
            lab = self._parsed.get(k)
            if lab is None:
                lab = self._parsed[k] = _labels(k)[1]
            yield lab, v


@dataclass
class Proc:
    pid: int  # host pid (the node sampler's)
    ppid: int
    comm: str
    cmdline: str
    start_ticks: int = 0
    cgroup: str = ""


@dataclass
class RegEntry:
    """One collector record with its start time (container pid namespace)."""

    ns_pid: int
    start_ticks: int
    rec: ProcRec


class RunImporter:
    """One point of a run dir into a trace. Streams are shifted onto the reference clock by their host's offset
    (``_sh``): node telemetry by the node's host, the scrape by the scraper's, the AIPerf records and log by the load
    host's, an engine log by its server's (``runsrc.LogSlice``)."""

    def __init__(self, run: Path, point: str, out: str, pad_s: float = 600.0, src: SkillRun | None = None):
        self.run = Path(run)
        self.point = point
        self.src = src or SkillRun(self.run)  # every input is read through it
        d = self.src.aiperf_dir(point)
        self.aiperf = AiperfDir(d) if d is not None else None  # its records are read once, here and in client health
        self.w = TraceWriter(out)
        self.nodes = self.src.nodes()
        self.host_nodes: dict[str, list[Node]] = defaultdict(list)
        for n in self.nodes:
            self.host_nodes[n.host].append(n)
        self.win = self.src.window(point)
        self.t0, self.t1 = self.win[0] - pad_s, self.win[1] + 120.0
        self.notes: list[str] = []
        self.sources: dict[str, str] = {}
        self.cov: dict[str, str] = self.src.coverage(point)  # the atom.coverage instants
        self.tg = self.src.targets()  # scrape targets; _scrape adds the names it reads
        self.recs: dict[int, dict[str, ProcRec]] = {}  # node idx -> the collector's records (export-run sets them)
        self.procs: dict[int, dict[int, ProcRec]] = {}  # node idx -> host pid -> named process (_table)
        self.parents: dict[int, dict[int, int]] = {}  # node idx -> host pid -> its parent's
        self.proc_uuid: dict[tuple[int, int], int] = {}  # (node idx, host pid) -> process track
        self.rec_up: dict[tuple[int, str], int] = {}  # (node idx, record key) -> its process track
        self.run_up = 0  # the run's process
        self.host_up: dict[str, int] = {}  # a host with several nodes -> its host-level process
        self.gpu_sets: dict[int, tuple[set[str] | None, str]] = {}  # node idx -> _node_gpus, read once
        self.sched_up: int | None = None  # the producer's scheduler process (engine metrics)

    def _in(self, t: float) -> bool:
        return self.t0 <= t <= self.t1

    def _sh(self, host: str | None) -> float:
        """The clock offset (s) of ``host``'s stamps: subtracted to reach the reference clock."""
        return self.src.shift(host)

    def _shared(self, n: Node) -> list[Node]:
        """The nodes on n's host when it has more than one (two pid namespaces on one host), else []."""
        sib = self.host_nodes[n.host]
        return sib if len(sib) > 1 else []

    # ------------------------------------------------------------------
    def run_all(self) -> None:
        w = self.w
        w.clock_identity(_ns(self.t0))
        lane = self._run_track()
        self.node_tracks()
        self._engine_tracks()
        self._requests()
        router_client_health(self)
        self.finish(lane)
        w.close()

    def node_tracks(self) -> None:
        """Every node's processes first (a host shared by nodes splits by them), then its telemetry."""
        for n in self.nodes:
            self._processes(n)
        for n in self.nodes:
            self._node_counters(n)
            self._kfd_evictions(n)  # the health gate's inputs
            self._node_memory(n)

    def finish(self, lane: int) -> None:
        """The sources instant and the coverage instants (on the run's lane)."""
        if self.sources:  # router_client_health always adds one
            self.w.instant(lane, _ns(self.t0), "atom.sources", dict(sorted(self.sources.items())))
        cov.write(self.w, lane, _ns(self.t0), self.cov)

    # -- run metadata -----------------------------------------------------------
    def _run_track(self) -> int:
        w = self.w
        run_proc = self.run_up = w.process(node_pid(511, 1), "run", ["role=run"], rank=0)
        lane = w.track(run_proc, "run phases")
        contract = {"contract": CONTRACT, "source": "sysprof export-run", "run": str(self.run), "point": self.point,
                    "run_schema": self.src.schema, "point_schema": POINT_SCHEMA}
        w.instant(lane, _ns(self.t0), "atom.contract", contract)
        w.slice(lane, _ns(self.t0), _ns(self.win[0]) - _ns(self.t0), "before window (warm-up)")
        args = self.src.point_args(self.point)
        w.slice(lane, _ns(self.win[0]), _ns(self.win[1]) - _ns(self.win[0]), "profiling window", args)
        from hostview.overlay import overlay_problems

        if overlay_problems():
            self.sources["overlay"] = "; ".join(overlay_problems())
        self._launches(lane)
        self._clocks(lane)
        w.ui_state(_ns(self.win[0]), _ns(self.win[1]))  # the UI opens on the window, not the warm-up pad
        return lane

    def _launches(self, lane: int) -> None:
        """One atom.launch instant per server, router and service: its launch snapshot (argv, filtered env, GPUs,
        log clock), or why there is none."""
        for s in self.src.servers():
            snap = self.src.launch(s["name"])
            loc = s.get("log") if isinstance(s.get("log"), dict) else {}
            args = {"name": s["name"], "kind": s["kind"], "role": s.get("role") or "", "node": s.get("node") or "",
                    "log": loc.get("kind") or "none", "log_path": loc.get("path") or ""}
            if snap is None:
                args["snapshot"] = f"config not read: no launch snapshot for {s['name']}"
            else:
                argv = [str(x) for x in snap.get("argv") or []]
                args.update(snapshot=snap["source"], argv=shlex.join(argv),
                            env=json.dumps(snap.get("env") or {}, sort_keys=True),
                            gpus=",".join(snap.get("gpus") or []), gpu_source=snap.get("gpu_source") or "",
                            title_prefix=snap.get("title_prefix") or "ATOM",
                            log_gmtoff=(snap.get("log_clock") or {}).get("gmtoff", ""))
                if s["kind"] == "server" and argv:
                    try:
                        args["server_gpus"] = launchfacts.server_gpus(argv)
                    except ValueError:
                        pass
                    args.update(launchfacts.as_args(launchfacts.resolve(argv, snap.get("atom_root"))))
            if node := next((n for n in self.nodes if n.name == s.get("node")), None):
                args["tag"] = node.tag
                if s["kind"] == "server":  # the key its decode views carry (several servers on one node)
                    args["key"] = self._server_key(node, s["name"])
            self.w.instant(lane, _ns(self.t0), "atom.launch", args)

    def _server_key(self, n: Node, server: str) -> str:
        """A server's key in the trace: its node tag, or '<tag>/<server>' when its node runs several servers, so their
        launch facts and decode views stay apart."""
        on = [s for s in self.src.servers() if s["kind"] == "server" and s.get("node") == n.name]
        return f"{n.tag}/{server}" if len(on) > 1 else n.tag

    def _clocks(self, lane: int) -> None:
        """One atom.clock instant per host with an offset (applied: the mean of its start and end offsets); a drift
        above 1 ms between them is a note."""
        for host, c in sorted(clocks.table(self.src.manifest.get("hosts") or []).items()):
            args = {"host": host, "offset_ms": round(c["offset_s"] * 1e3, 4), "start_ms": round(c["start_us"] / 1e3, 4),
                    "end_ms": round(c["end_us"] / 1e3, 4), "drift_ms": round(c["drift_us"] / 1e3, 4),
                    "uncertainty_ms": round(c["uncertainty_us"] / 1e3, 4), "applied": "the mean of start and end"}
            if "warning" in c:
                args["warning"] = c["warning"]
                self.notes.append(f"clock warning: {args['warning']}")
            self.w.instant(lane, _ns(self.t0), "atom.clock", args)
            self.cov[f"clock {host}"] = "present" if "warning" not in args else f"present ({args['warning']})"

    # -- the process table ------------------------------------------------------------
    def _registry(self, n: Node) -> list[RegEntry]:
        """The collector's records of node ``n`` with their start ticks."""
        nd = next((d for m, d in self.src.collector_dirs() if m.idx == n.idx), None)
        clk = self._clk_tck(nd) if nd is not None else _USER_HZ
        out: list[RegEntry] = []
        for r in self.recs.get(n.idx, {}).values():
            ticks = r.extra.get("start_ticks")  # /proc stat field 22, exact
            if ticks is None and r.start_boot_s is not None:  # older collectors
                ticks = round(float(r.start_boot_s) * clk)
            if ticks:  # else it cannot be tied to the host pid the node sampler records
                out.append(RegEntry(r.pid, int(ticks), r))
        return out

    @staticmethod
    def _clk_tck(node_dir: Path) -> int:
        """The clock tick rate the collector read start times in (collector.json, else
        a thread CSV's "# clk_tck=N" line), else USER_HZ."""
        try:
            clk = json.loads((node_dir / "collector.json").read_text()).get("clk_tck")
            if clk:
                return int(clk)
        except (OSError, ValueError, AttributeError):
            pass
        for p in sorted((node_dir / "threads").glob("*.csv"))[:1]:
            try:
                with p.open() as f:
                    first = f.readline()
                if "clk_tck=" in first:
                    return int(first.strip().split("=")[1])
            except (OSError, ValueError):
                pass
        return _USER_HZ

    @staticmethod
    def _map_ns(entries: list[RegEntry], procs: dict[int, Proc]) -> dict[int, RegEntry]:
        """Host pid -> registry entry. Both namespaces allocate a fork's pids in the
        same order, so processes started in the same clock tick pair up by pid order."""
        reg: dict[int, list[RegEntry]] = defaultdict(list)
        host: dict[int, list[Proc]] = defaultdict(list)
        for e in entries:
            reg[e.start_ticks].append(e)
        for p in procs.values():
            if p.start_ticks:
                host[p.start_ticks].append(p)
        out: dict[int, RegEntry] = {}
        pending = []
        for tick, es in reg.items():
            hs = host.get(tick, [])
            if len(hs) == len(es):
                for e, p in zip(sorted(es, key=lambda e: e.ns_pid), sorted(hs, key=lambda p: p.pid)):
                    out[p.pid] = e
            else:
                pending.append((es, hs))
        cgroups = {procs[h].cgroup for h in out}
        # host pid - container pid of the pairs so far: a run of forks keeps it, so a tick
        # that also started an unregistered process pairs by the nearest tick's offset
        offs = sorted((e.start_ticks, h - e.ns_pid) for h, e in out.items())
        for es, hs in pending:  # same tick as a process outside the container: keep the container's
            hs = [p for p in hs if p.cgroup in cgroups]
            if len(hs) == len(es):
                for e, p in zip(sorted(es, key=lambda e: e.ns_pid), sorted(hs, key=lambda p: p.pid)):
                    out[p.pid] = e
            elif len(hs) > len(es) and offs:
                tick = es[0].start_ticks
                off = min(offs, key=lambda o: abs(o[0] - tick))[1]
                by_pid = {p.pid: p for p in hs}
                if all(e.ns_pid + off in by_pid for e in es):
                    for e in es:
                        out[e.ns_pid + off] = e
        return out

    # -- processes ------------------------------------------------------------
    def _procinfo(self, n: Node) -> dict[int, Proc]:
        out: dict[int, Proc] = {}
        p = self.src.telemetry(n.host, "procinfo")
        if p is None:
            return out
        with p.open() as f:
            for r in csv.DictReader(f):
                pid = int(r["pid"])
                if pid not in out:
                    out[pid] = Proc(pid, int(r["ppid"]), r["comm"], r["cmdline"], int(r.get("start_ticks") or 0), r.get("cgroup") or "")
        return out

    def _table(self, n: Node, every: dict[int, Proc]) -> tuple[dict[int, ProcRec], set[int]]:
        """Node n's process table, host pid -> its record, and the host pids a collector record holds. A process the
        collector recorded keeps that record (joined on its start time); another is named by the catalog's title
        patterns on its command line. Only the API servers' containers and the host's own processes are named:
        other containers on the node (a colleague's router or server) stay unnamed."""
        entries = self._registry(n)
        reg = self._map_ns(entries, every) if entries else {}
        if entries and 2 * len(reg) < len(entries):
            reg = {}  # a few start ticks match by chance
        if reg:
            self.sources[f"registry {n.tag}"] = f"sysprof: {len(reg)}/{len(entries)} processes mapped to host pids"
        rows = {hp: e.rec for hp, e in reg.items()}
        for hp, p in every.items():
            if hp not in rows and (m := match_title(p.cmdline)):
                rows[hp] = ProcRec(hp, ppid=p.ppid, role=m["role"], title=p.cmdline, host=n.host)
        api = [hp for hp, r in rows.items() if r.role == "api"]
        if len(api) > 1 and any(hp in reg for hp in api):
            api = [hp for hp in api if hp in reg]
        ours = {every[hp].cgroup for hp in api if every[hp].cgroup}
        if len(api) > 1:
            self.notes.append(f"{n.tag}: {len(api)} API servers in {len(ours)} cgroups; their processes may mix")
        # a host's processes outside containers (router, Store) are named once: on its first node
        later = bool(self._shared(n)) and self._shared(n)[0] is not n
        rows = {hp: r for hp, r in rows.items() if hp in api or r.role != "api" and (
            not ours or every[hp].cgroup in ours or not every[hp].cgroup and not later)}
        self.parents[n.idx] = {hp: every[hp].ppid for hp in rows}
        naming.fill_stage_rank(rows, self.parents[n.idx])
        return rows, set(reg) & set(rows)

    def _processes(self, n: Node) -> None:
        """Per-process CPU, run-queue and threads from sched-<host>.csv."""
        p = self.src.telemetry(n.host, "sched")
        if p is None:
            self.notes.append(f"{n.tag}: no sched csv")
            return
        series: dict[int, list[tuple[float, float, float, int]]] = defaultdict(list)
        comms: dict[int, str] = {}
        sh = self._sh(n.host)
        with p.open() as f:
            for r in csv.DictReader(f):
                pid = int(r["pid"])
                comms[pid] = r["comm"]  # the last comm: after setproctitle
                t = float(r["epoch"]) - sh
                if self._in(t):
                    series[pid].append((t, float(r["cpu_pct"]) / 100.0, float(r["runq_ms"]), int(r["threads"])))
        procs = self._procinfo(n)
        for pid, c in comms.items():
            procs.setdefault(pid, Proc(pid, 0, c, c))
        for pid, pr in procs.items():
            pr.comm = comms.get(pid, pr.comm)
        rows, mapped = self._table(n, procs)
        self.procs[n.idx] = rows
        # Aggregate everything that is not ATOM / Store / router into two lanes; a host shared by several nodes
        # has them once, on its last node, without the processes any of its nodes named.
        sib = self._shared(n)
        others = {q for m in sib if m is not n for q in self.procs.get(m.idx, {})}
        groups: dict[str, list[int]] = defaultdict(list)
        named = []
        for pid in series:
            pr = procs[pid]
            if pid in rows:
                named.append(pid)
            elif pid in others or sib and sib[-1] is not n:
                continue
            elif pr.comm.startswith("aiperf") or pr.comm == "python" and "aiperf" in pr.cmdline:
                groups["client (aiperf, all processes)"].append(pid)
            else:
                groups["other processes (not ATOM)"].append(pid)
        ns_used = {r.pid for r in self.recs.get(n.idx, {}).values()}  # export-run writes these under node_pid
        for pid in sorted(named, key=lambda q: (naming.order(rows[q]), q)):
            r = rows[pid]
            if pid in mapped:
                ns, upid = "container", node_pid(n.idx, r.pid)
            elif pid in ns_used:  # a host pid equal to a container pid stays apart
                ns, upid = "host (virtual pid: equals a container pid)", n.vpid()
            else:
                ns, upid = "host", node_pid(n.idx, pid)
            extra = [f"host_pid={pid}", f"pid_ns={ns}", f"comm={procs[pid].comm}"]
            if (pp := rows.get(self.parents[n.idx].get(pid))) is not None and pp.role == "api":
                extra.append(f"parent={naming.label(pp)}")
            up = naming.describe(self.w, r, n.tag, n.idx, upid, extra)
            self.proc_uuid[(n.idx, pid)] = up
            if pid in mapped:
                self.rec_up[(n.idx, r.key)] = up
            self._proc_counters(up, series[pid])
        rank = 10 + len(named)
        for gname, pids in groups.items():
            up = self.w.process(n.vpid(), f"{n.tag} · {gname}", [f"node={n.tag}", f"processes={len(pids)}"], rank=n.idx * 1000 + 900 + rank)
            rank += 1
            merged: dict[float, list[float]] = defaultdict(lambda: [0.0, 0.0, 0])
            for pid in pids:
                for t, cpu, rq, th in series[pid]:
                    acc = merged[round(t)]
                    acc[0] += cpu
                    acc[1] += rq
                    acc[2] += th
            self._proc_counters(up, [(t, a[0], a[1], int(a[2])) for t, a in sorted(merged.items())])

    def _proc_counters(self, up: int, rows: list[tuple[float, float, float, int]]) -> None:
        w = self.w
        cpu = w.counter_track(up, "cpu cores", "cores")
        rq = w.counter_track(up, "run-queue wait ms/s", "ms")
        th = w.counter_track(up, "threads", "threads")
        last_t = None
        for t, c, r, n in rows:  # a row's CPU and run-queue rates cover the 1 s sampler tick before it
            if last_t is not None and t - last_t > 1.5:  # absent from the sampler = below its 1% / 1 ms floor
                w.counter(cpu, _ns(last_t), 0.0)
                w.counter(rq, _ns(last_t), 0.0)
            ts = _ns(last_t if last_t is not None and t - last_t <= 1.5 else t - 1.0)
            w.counter(cpu, ts, round(c, 3))
            w.counter(rq, ts, round(r, 2))
            w.counter(th, _ns(t), n)
            last_t = t

    # -- node counters --------------------------------------------------------------
    def _node_gpus(self, n: Node) -> tuple[set[str] | None, str]:
        """n's GPUs (PCI, lower case) and how they were found: KFD (where n's processes hold >= _STAGE_GPU_MIB,
        gpumap's PCI), else the run record's set; else (None, 'pid namespace') when KFD lists such holders and none
        is n's (n's pids are a container's, KFD's the host's), (None, 'unidentified')."""
        gm, kv = self.src.telemetry(n.host, "gpumap"), self.src.telemetry(n.host, "kfdvram")
        mine = set(self.procs.get(n.idx, {}))
        held = False  # KFD lists a process holding VRAM
        if gm is not None and kv is not None and mine:
            with gm.open() as f:
                pci = {r["kfd_gpu_id"]: r["gpu"].lower() for r in csv.DictReader(f) if r.get("kfd_gpu_id")}
            got = set()
            with kv.open() as f:
                for r in csv.DictReader(f):
                    pid, mib = _num(r.get("pid")), _num(r.get("vram_mib"))
                    if pid is not None and (mib or 0) >= _STAGE_GPU_MIB and r.get("gpu_id") in pci:
                        held = True
                        if int(pid) in mine:
                            got.add(pci[r["gpu_id"]])
            if got:
                return got, "kfd"
        if n.pci_gpus():
            return n.pci_gpus(), n.gpu_source or "spec"
        return None, "pid namespace" if held else "unidentified"

    def _gpu_set(self, n: Node) -> tuple[set[str] | None, str]:
        if n.idx not in self.gpu_sets:
            self.gpu_sets[n.idx] = self._node_gpus(n)
        return self.gpu_sets[n.idx]

    def _host_process(self, n: Node) -> int:
        """The host-level process of n's host (several nodes): its NICs, and its GPUs when they are not split."""
        if n.host not in self.host_up:
            sib = self._shared(n)
            tags = ",".join(m.tag for m in sib)
            self.host_up[n.host] = self.w.process(
                sib[0].vpid(), f"{n.host} · host ({tags})",
                [f"host={n.host}", f"nodes={tags}", "source=node telemetry shared by the host's nodes"],
                rank=sib[0].idx * 1000 + 5)
        return self.host_up[n.host]

    def _node_counters(self, n: Node) -> None:
        """GPU busy, NIC and memory counters. A host's only node: the spec's GPUs, else its KFD set (_node_gpus), else
        none when KFD's VRAM holders are other pids (M-GPU), else every GPU of the host. A host with several nodes: each node's own GPUs (_node_gpus), the NICs
        on the host's process; GPUs no node identifies on the host's process too (M-GPU), written once by the first
        unidentified node."""
        w, sh, sib = self.w, self._sh(n.host), self._shared(n)
        up = w.process(n.vpid(), f"{n.tag} · node ({n.host})", [f"node={n.tag}"], rank=n.idx * 1000 + 1)
        sel, how = self._gpu_set(n)
        if not sib and n.gpu_source == "spec" and n.pci_gpus():  # the host's only node: the spec's set
            sel, how = n.pci_gpus(), "spec"
        skip: set[str] = set()  # GPUs another node of the host identifies
        gpu_up: int | None = up
        if sib:
            if sel is None:
                first = next(m for m in sib if self._gpu_set(m)[0] is None)
                gpu_up = self._host_process(n) if first is n else None
                skip = set().union(*(s for m in sib if (s := self._gpu_set(m)[0])))
                self.cov[f"gpus {n.name}"] = (f"not measured: GPUs of {n.name} not identified ({len(sib)} nodes on "
                                              f"host {n.host}; give gpus in the spec)")
            else:
                self.cov[f"gpus {n.name}"] = f"present ({how}: {', '.join(sorted(sel))})"
        elif sel is None and how == "pid namespace":
            gpu_up = None
            self.cov[f"gpus {n.name}"] = (f"not measured: GPUs of {n.name} not identified (KFD lists GPU memory only "
                                          f"under pids that are not {n.name}'s: a pid namespace mismatch, as when "
                                          "recorded inside a container; give gpus in the spec)")
        else:
            self.cov[f"gpus {n.name}"] = (f"present ({how}: {', '.join(sorted(sel))})" if sel else
                                          f"present (every GPU of host {n.host})")
        p = self.src.telemetry(n.host, "gpu")
        rows: dict[str, list[tuple[float, float]]] = defaultdict(list)
        if p is not None and gpu_up is not None:
            with p.open() as f:
                for r in csv.DictReader(f):
                    t = float(r["epoch"]) - sh
                    if self._in(t) and (sel is None or r["gpu"].lower() in sel) and r["gpu"].lower() not in skip:
                        rows[r["gpu"]].append((t, float(r["busy_pct"])))
            for i, gpu in enumerate(sorted(rows)):
                tr = w.counter_track(gpu_up, f"gpu{i} busy % ({gpu})", "%")
                prev = None
                for t, v in rows[gpu]:
                    if v != prev:
                        w.counter(tr, _ns(t), v)
                        prev = v
        if gpu_up is not None:
            self._gpu_clocks(n, gpu_up, rows, sel, skip)
        else:
            self.sources[f"gpu clocks {n.tag}"] = (f"on the host's process ({n.host}): this node's GPUs not identified"
                                                   if sib else "not recorded: this node's GPUs not identified")
        p = self.src.telemetry(n.host, "nic") if not sib or sib[0] is n else None
        if p is not None:
            nic_up = self._host_process(n) if sib else up
            raw: dict[str, list[tuple[float, int, int]]] = defaultdict(list)
            with p.open() as f:
                for r in csv.DictReader(f):
                    t = float(r["epoch"]) - sh
                    if self._in(t):
                        raw[r["nic"]].append((t, int(r["tx_bytes"]), int(r["rx_bytes"])))
            for nic in sorted(raw):
                tx = w.counter_track(nic_up, f"{nic} tx GB/s", "GB/s")
                rx = w.counter_track(nic_up, f"{nic} rx GB/s", "GB/s")
                pts = raw[nic]
                for (ta, txa, rxa), (tb, txb, rxb) in itertools.pairwise(pts):
                    d = tb - ta
                    if d <= 0:
                        continue
                    w.counter(tx, _ns(ta), round((txb - txa) / d / 1e9, 4))
                    w.counter(rx, _ns(ta), round((rxb - rxa) / d / 1e9, 4))
        p = self.src.telemetry(n.host, "mem")
        if p is not None:
            rows2: dict[str, list[tuple[float, float]]] = defaultdict(list)
            with p.open() as f:
                for r in csv.DictReader(f):
                    t = float(r["epoch"]) - sh
                    if self._in(t):
                        rows2[r["node"]].append((t, float(r["memfree_gib"])))
            for numa in sorted(rows2):
                tr = w.counter_track(up, f"{numa} MemFree GiB", "GiB")
                for t, v in rows2[numa][::10]:
                    w.counter(tr, _ns(t), v)

    def _gpu_clocks(self, n: Node, up: int, busy: dict[str, list[tuple[float, float]]], sel: set[str] | None = None,
                    skip: set[str] = frozenset()) -> None:
        """gpuclk-<host>.csv: per GPU sclk, power, power cap and junction temperature on the node
        (``up``; only the GPUs of ``sel`` when given); per PP stage the same for its runner's GPU, with that GPU's
        busy %."""
        p = self.src.telemetry(n.host, "gpuclk")
        if p is None:
            self.sources[f"gpu clocks {n.tag}"] = "not recorded (no telemetry/gpuclk-<host>.csv: a kit without the gpuclk sampler)"
            return
        clk: dict[str, list[tuple[float, list[float | None]]]] = defaultdict(list)
        sh = self._sh(n.host)
        with p.open() as f:
            for r in csv.DictReader(f):
                t = _num(r.get("epoch"))
                t = t - sh if t is not None else None
                if (t is not None and self._in(t) and r.get("gpu") and (sel is None or r["gpu"].lower() in sel)
                        and r["gpu"].lower() not in skip):
                    clk[r["gpu"]].append((t, [_num(r.get(c)) for c, _, _ in _GPUCLK]))
        index = {g: i for i, g in enumerate(sorted(busy))}  # the busy tracks' gpu<i>
        for g in sorted(clk):
            index.setdefault(g, len(index))
        for g in sorted(clk):
            for k, (_, name, unit) in enumerate(_GPUCLK):
                self._emit_changes(up, f"gpu{index[g]} {name} ({g})", unit, [(t, v[k]) for t, v in clk[g]])
        stages = self._stage_gpus(n)
        for st in sorted(stages):
            for g, via in sorted(stages[st].items()):
                if g not in clk:
                    continue
                sp = self.w.process(
                    n.vpid(),
                    f"{n.tag} · PP stage {st} GPU ({g})",
                    [f"node={n.tag}", f"pp_stage={st}", f"gpu={g}", f"via={via}", "source=gpuclk + gpu csv, 1 Hz"],
                    rank=n.idx * 1000 + 2,
                )
                for k, (_, name, unit) in enumerate(_GPUCLK):
                    self._emit_changes(sp, f"gpu {name}", unit, [(t, v[k]) for t, v in clk[g]])
                self._emit_changes(sp, "gpu busy %", "%", busy.get(g, []))
        mapped = ", ".join(f"stage {st} {g}" for st in sorted(stages) for g in sorted(stages[st]) if g in clk)
        self.sources[f"gpu clocks {n.tag}"] = f"{len(clk)} GPUs" + (f"; {mapped}" if mapped else "")

    def _stage_gpus(self, n: Node) -> dict[int, dict[str, str]]:
        """Stage -> {PCI address: how it was found}: the GPU each of the stage's runners holds
        (kfdvram's largest VRAM, >= _STAGE_GPU_MIB, in the imported range), KFD gpu_id -> PCI by
        gpumap; a stage without a runner GPU takes its pd-send's."""
        gm, kv = self.src.telemetry(n.host, "gpumap"), self.src.telemetry(n.host, "kfdvram")
        procs = {q: pr for q, pr in self.procs.get(n.idx, {}).items()
                 if pr.stage is not None and pr.role in ("model_worker", "kv_sender")}
        if not procs or gm is None or kv is None:
            return {}
        with gm.open() as f:
            pci = {r["kfd_gpu_id"]: r["gpu"] for r in csv.DictReader(f) if r.get("kfd_gpu_id")}
        top: dict[int, tuple[float, str]] = {}  # host pid -> (MiB, KFD gpu_id) of its largest VRAM
        sh = self._sh(n.host)
        with kv.open() as f:
            for r in csv.DictReader(f):
                t, pid, mib = _num(r.get("epoch")), _num(r.get("pid")), _num(r.get("vram_mib"))
                if t is None or pid is None or mib is None or not self._in(t - sh) or int(pid) not in procs:
                    continue
                if mib > top.get(int(pid), (-1.0, ""))[0]:
                    top[int(pid)] = (mib, r["gpu_id"])
        out: dict[int, dict[str, str]] = defaultdict(dict)
        for role in ("model_worker", "kv_sender"):
            for q, pr in sorted(procs.items(), key=lambda x: (x[1].rank or 0, x[0])):
                if pr.role != role or (role == "kv_sender" and out.get(pr.stage)):
                    continue
                mib, gid = top.get(q, (0.0, ""))
                if mib >= _STAGE_GPU_MIB and gid in pci:
                    out[pr.stage].setdefault(pci[gid], f"{naming.label(pr)} host pid {q}: {mib:.0f} MiB on KFD gpu_id {gid}")
        return out

    def _emit_changes(self, parent: int, name: str, unit: str, pts) -> None:
        """A 1 Hz series as a counter track written where its rounded value changes (empty
        samples skipped); the track is created on its first value."""
        tr, prev = None, None
        for t, v in pts:
            if v is None:
                continue
            v = round(v)
            if v != prev:
                tr = tr or self.w.counter_track(parent, name, unit)
                self.w.counter(tr, _ns(t), v)
                prev = v

    # -- GPU process evictions and node memory (is the point valid) ------------------------
    def _kfd_evictions(self, n: Node) -> None:
        """kfd-<host>.csv -> per GPU process 'kfd evicted share' (each sample interval, mean over its GPUs; 0 where
        not sampled) and its 'kfd sampled' spans, the node's 'kfd sampler' spans (any GPU process sampled) and
        'kfd evictions' slices (a process's runs of minutes evicted > KFD_EVICTED, whole csv); layout in atom.health.
        A CSV with '#tick' lines (written on change, a zero too): a delta across a gap counts when the ticks cover
        it, a process's sampled time is its tick coverage too, and its mean is over every GPU it was seen on.
        A host shared by nodes: a node takes the processes it named; its first node the ones no node named."""
        p = self.src.telemetry(n.host, "kfd")
        if p is None:
            self.sources[f"kfd evictions {n.tag}"] = "not recorded (no telemetry/kfd-<host>.csv)"
            return
        sh, sib = self._sh(n.host), self._shared(n)
        mine = set(self.procs.get(n.idx, {}))
        others = {q for m in sib if m is not n for q in self.procs.get(m.idx, {})}

        def keep(pid: int) -> bool:
            return not sib or pid in mine or (sib[0] is n and pid not in others)

        ticks, gpus_of, tick_cov = self._kfd_ticks(p, sh, keep)
        last: dict[tuple[str, str], tuple[float, float]] = {}  # (pid, gpu_id) -> its last (t, ms)
        iv: dict[int, dict[float, list]] = defaultdict(dict)  # pid -> sample t -> [interval start, sum of GPU shares, GPUs]
        per_min: dict[tuple[int, int], list] = {}  # (pid, minute) -> [evicted s summed over GPUs, its GPUs]
        lines = 0
        with p.open() as f:
            next(f, None)
            for line in f:
                c = line.rstrip().split(",")
                if len(c) != 4 or not c[1].isdigit() or not keep(int(c[1])):
                    continue
                t, ms = _num(c[0]), _num(c[3])
                if t is None or ms is None or not (t > 0 and ms >= 0):  # NaN fails both
                    continue
                t -= sh
                lines += 1
                k = (c[1], c[2])
                prev = last.get(k)
                last[k] = (t, ms)
                # a first sample, a counter reset (pid reuse) or a gap > 5 s the ticks do not cover: not sampled
                if prev is None or ms < prev[1] or not (0 < t - prev[0] <= 5.0 or
                                                        ticks and _covers(tick_cov.get(int(c[1]), []), prev[0], t)):
                    continue
                pid, d = int(c[1]), (ms - prev[1]) / 1000
                m = per_min.setdefault((pid, int(t // 60)), [0.0, set()])
                m[0] += d
                m[1].add(c[2])
                if self._in(prev[0]) and self._in(t):
                    # one sweep reads all of a process's GPUs; an eviction lands on them in adjacent sweeps: mean
                    x = iv[pid].setdefault(t, [prev[0], 0.0, 0])
                    x[0], x[1], x[2] = max(x[0], prev[0]), x[1] + d / (t - prev[0]), x[2] + 1
        if ticks:  # on-change rows: a GPU without a row in an interval had no eviction in it
            for pid, x in iv.items():
                for v in x.values():
                    v[2] = max(len(gpus_of.get(pid, ())), 1)
            for pid, cv in tick_cov.items():  # a process without a change in the range: sampled at 0
                if not iv.get(pid):
                    for a, b in cv:
                        if b > self.t0 and a < self.t1:
                            iv[pid][min(b, self.t1)] = [max(a, self.t0), 0.0, 1]
        minutes: dict[int, dict[int, float]] = defaultdict(dict)  # pid -> minute -> evicted s (mean over its GPUs)
        for (pid, m), (s, gpus) in per_min.items():
            minutes[pid][m] = s / max(len(gpus_of.get(pid, ())), 1) if ticks else s / len(gpus)
        kp = self.w.process(n.vpid(), f"{n.tag} · kfd", [f"node={n.tag}", f"host={n.host}", "source=telemetry/kfd-<host>.csv"],
                            rank=n.idx * 1000 + 4)
        comms = self._last_comms(n, {q for q in iv if (n.idx, q) not in self.proc_uuid})
        (w0, w1), shares, node_spans = self.win, {}, []
        for pid in sorted(iv):
            up = self.proc_uuid.get((n.idx, pid))
            sfx = "" if up else f" · {pid} {comms.get(pid, '?')}"
            tr = self.w.counter_track(up or kp, f"kfd evicted share{sfx}", "fraction of wall")
            spans: list[list[float]] = []  # sampled runs [start, end]
            prev_v, ev = None, 0.0
            for t in sorted(iv[pid]):
                ta, s_sum, n_gpus = iv[pid][t]
                s = s_sum / n_gpus
                if spans and ta <= spans[-1][1]:
                    spans[-1][1] = t
                else:
                    if spans and prev_v:  # not sampled since its last sample: the share drops to 0
                        self.w.counter(tr, _ns(spans[-1][1]), 0.0)
                        prev_v = 0.0
                    spans.append([ta, t])
                ev += s * max(0.0, min(t, w1) - max(ta, w0))
                # at the interval's start; the KFD credits an eviction when it ends, so one interval can read > 1
                if (v := round(s, 3)) != prev_v:
                    self.w.counter(tr, _ns(ta), v)
                    prev_v = v
            if prev_v:
                self.w.counter(tr, _ns(spans[-1][1]), 0.0)  # its last sample: gone or the sampler stopped
            if ticks:  # the process's tick coverage in the range is sampled time too
                spans = _merge(spans + [[max(a, self.t0), min(b, self.t1)] for a, b in tick_cov.get(pid, [])
                                        if b > self.t0 and a < self.t1])
            sp = self.w.track(up or kp, f"kfd sampled{sfx}")
            for a, b in spans:
                self.w.slice(sp, _ns(a), _ns(b) - _ns(a), "kfd sampled", {"pid": pid})
            node_spans += spans
            shares[pid] = ev / (w1 - w0)
            st = None
            for m0, m1, s_ev in self._eviction_runs(minutes.get(pid, {})):
                a, b = m0 * 60.0, (m1 + 1) * 60.0
                if b <= self.t0 or a >= self.t1:
                    continue
                st = st or self.w.track(up or kp, f"kfd evictions{sfx}")
                utc = [dt.datetime.fromtimestamp(x, dt.UTC).strftime("%H:%M") for x in (a, b)]
                self.w.slice(st, _ns(max(a, self.t0)), _ns(min(b, self.t1)) - _ns(max(a, self.t0)), "kfd evictions",
                             {"pid": pid, "onset_epoch": a, "onset_utc": utc[0], "end_utc": utc[1], "evicted_s": round(s_ev, 1),
                              "share": round(s_ev / (b - a), 3), "clipped": a < self.t0 or b > self.t1})
        cover: list[list[float]] = []  # the node's sampled time: the union of its processes' spans
        for a, b in sorted(node_spans):
            if cover and a <= cover[-1][1]:
                cover[-1][1] = max(cover[-1][1], b)
            else:
                cover.append([a, b])
        nt = self.w.track(kp, "kfd sampler")
        for a, b in cover:
            self.w.slice(nt, _ns(a), _ns(b) - _ns(a), "kfd sampler")
        sampled = sum(max(0.0, min(b, w1) - max(a, w0)) for a, b in cover)
        bad = sorted((q for q, s in shares.items() if s > KFD_EVICTED), key=lambda q: -shares[q])
        self.w.instant(self.w.track(kp, "kfd telemetry"), _ns(self.t0), "kfd telemetry",
                       {"file": p.name, "samples": lines, "gpu_processes": len(iv), "over_kfd_evicted_share": len(bad),
                        "window_sampled_s": round(sampled, 1), "window_s": round(w1 - w0, 1)})
        worst = f"; worst pid {bad[0]} {shares[bad[0]]:.1%}" if bad else ""
        self.sources[f"kfd evictions {n.tag}"] = (f"{p.name}: {lines:,} samples, {len(iv)} GPU processes in range, "
                                                  f"window sampled {sampled:,.0f} of {w1 - w0:,.0f} s, "
                                                  f"{len(bad)} evicted > {KFD_EVICTED:.0%} of the window{worst}"
                                                  + (f"; {len(ticks)} tick lines (on-change rows)" if ticks else ""))

    @staticmethod
    def _kfd_ticks(p: Path, sh: float, keep) -> tuple[list, dict[int, set], dict[int, list]]:
        """A kfd CSV's '#tick <epoch> <pid>...' lines ([] in an older CSV), each kept process's GPUs, and its tick
        coverage: between two ticks at most KFD_TICK_GAP_S apart that both read it, or one read it and its first
        (last) row lies between them."""
        ticks: list[tuple[float, set[int]]] = []
        gpus_of: dict[int, set] = defaultdict(set)
        span: dict[int, list[float]] = {}  # pid -> [first row t, last row t]
        with p.open() as f:
            for line in f:
                if line.startswith("#tick"):
                    parts = line.split()
                    if len(parts) >= 2 and (t := _num(parts[1])) is not None:
                        ticks.append((t - sh, {int(x) for x in parts[2:] if x.isdigit() and keep(int(x))}))
                    continue
                c = line.rstrip().split(",")
                if len(c) == 4 and c[1].isdigit() and keep(int(c[1])) and (t := _num(c[0])) is not None:
                    pid = int(c[1])
                    gpus_of[pid].add(c[2])
                    s = span.setdefault(pid, [t - sh, t - sh])
                    s[0], s[1] = min(s[0], t - sh), max(s[1], t - sh)
        cov: dict[int, list] = defaultdict(list)
        ticks.sort(key=lambda x: x[0])
        for (ta, pa), (tb, pb) in itertools.pairwise(ticks):
            if not 0 < tb - ta <= KFD_TICK_GAP_S:
                continue
            for pid in pa | pb:
                first, lst = span.get(pid, (None, None))
                if pid in pa and pid in pb:
                    cov[pid].append([ta, tb])
                elif pid in pb and first is not None and ta <= first <= tb:
                    cov[pid].append([first, tb])
                elif pid in pa and lst is not None and ta <= lst <= tb:
                    cov[pid].append([ta, lst])
        return ticks, gpus_of, {pid: _merge(x) for pid, x in cov.items()}

    @staticmethod
    def _eviction_runs(minutes: dict[int, float]) -> list[tuple[int, int, float]]:
        """(first minute, last minute, evicted s) of each run of minutes evicted > KFD_EVICTED, gaps <= 2 minutes."""
        hot = sorted(m for m, s in minutes.items() if s > 60 * KFD_EVICTED)
        runs: list[list[int]] = []
        for m in hot:
            if runs and m - runs[-1][1] <= 3:
                runs[-1][1] = m
            else:
                runs.append([m, m])
        return [(a, b, sum(s for m, s in minutes.items() if a <= m <= b)) for a, b in runs]

    def _last_comms(self, n: Node, pids: set[int]) -> dict[int, str]:
        """The last comm procinfo-<host>.csv records for each of ``pids``."""
        out: dict[int, str] = {}
        p = self.src.telemetry(n.host, "procinfo")
        if pids and p is not None:
            with p.open() as f:
                for r in csv.DictReader(f):
                    if (q := _num(r.get("pid"))) is not None and int(q) in pids:
                        out[int(q)] = r.get("comm") or "?"
        return out

    def _node_memory(self, n: Node) -> None:
        """mem- / vm-<host>.csv -> '<node> · node memory (kernel)': free and free 2 MiB GiB per NUMA node,
        per-second vmstat rates (compaction, migration, reclaim stalls, major faults, THP fallback, swap)."""
        mem, vm = self.src.telemetry(n.host, "mem"), self.src.telemetry(n.host, "vm")
        sh = self._sh(n.host)
        if mem is None and vm is None:
            self.sources[f"node memory {n.tag}"] = "not recorded (no telemetry/mem- or vm-<host>.csv)"
            return
        up = self.w.process(n.vpid(), f"{n.tag} · node memory (kernel)", [f"node={n.tag}", f"host={n.host}", "source=mem / vm csv, 1 Hz"],
                            rank=n.idx * 1000 + 3)
        found = []
        if mem is not None:
            cols = {"memfree_gib": "free GiB", "free_2m_gib": "free 2 MiB GiB"}
            pts: dict[tuple[str, str], list[tuple[float, float | None]]] = defaultdict(list)
            with mem.open() as f:
                r = csv.DictReader(f)
                have = [c for c in cols if c in (r.fieldnames or [])]
                for row in r:
                    t = _num(row.get("epoch"))
                    t = t - sh if t is not None else None
                    if t is not None and self._in(t):
                        for c in have:
                            pts[(row.get("node") or "?", c)].append((t, _num(row.get(c))))
            for (numa, c), xs in sorted(pts.items()):
                self._emit_rounded(up, f"{numa} {cols[c]}", "GiB", xs, 1)
            found.append(f"{mem.name} ({', '.join(have)})")
        if vm is not None:
            names = ("compact_stall", "compact_fail", "pgmigrate_success", "pgmigrate_fail", "allocstall", "pgmajfault",
                     "thp_fault_fallback", "pswpin", "pswpout")
            rates: dict[str, list[tuple[float, float | None]]] = defaultdict(list)
            with vm.open() as f:
                r = csv.DictReader(f)
                fields = r.fieldnames or []
                cols_of = {k: [c for c in fields if c == k or (k == "allocstall" and c.startswith("allocstall_"))] for k in names}
                cols_of = {k: cs for k, cs in cols_of.items() if cs}
                prev = None
                for row in r:
                    t = _num(row.get("epoch"))
                    t = t - sh if t is not None else None
                    if t is None or not self._in(t):
                        continue
                    vals = [_num(row.get(c)) for k in cols_of for c in cols_of[k]]
                    if any(x is None for x in vals):
                        continue
                    cur = {k: sum(_num(row.get(c)) or 0.0 for c in cs) for k, cs in cols_of.items()}
                    if prev is not None and t > prev[0]:
                        for k, x in cur.items():
                            if x >= prev[1][k]:  # a counter that went back (reboot) gives no rate
                                rates[k].append((prev[0], (x - prev[1][k]) / (t - prev[0])))
                    prev = (t, cur)
            for k in cols_of:
                self._emit_rounded(up, f"{k}/s", "per s", rates.get(k, []), 2)
            found.append(f"{vm.name} ({', '.join(cols_of)}; swap {'recorded' if 'pswpin' in cols_of else 'not recorded'})")
        self.sources[f"node memory {n.tag}"] = "; ".join(found)

    def _emit_rounded(self, parent: int, name: str, unit: str, pts, digits: int) -> None:
        """A series as a counter track written where its value rounded to ``digits`` changes."""
        tr, prev = None, None
        for t, v in pts:
            if v is None:
                continue
            if (v := round(v, digits)) != prev:
                tr = tr or self.w.counter_track(parent, name, unit)
                self.w.counter(tr, _ns(t), v)
                prev = v

    # -- engine (Prometheus samples) ----------------------------------------------------
    def _scrape(self) -> dict[str, list[tuple[float, dict[str, float]]]]:
        """Each target's samples in range, in time order, on the reference clock (the scraper host's offset), from
        every scrape file (a record in two of them once). An error record (a fetch that failed) counts a round the
        target was down (self.rounds: target -> [rounds, down]); self.tg maps the names read to nodes."""
        out: dict[str, list[tuple[float, dict[str, float]]]] = defaultdict(list)
        self.rounds: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        files = self.src.scrape_files()
        if not files:
            self.notes.append("no scrape.jsonl")
            return out
        sh, seen, dup = self._sh(self.src.scrape_host()), set(), 0
        for p in files:
            torn = 0
            with (gzip.open(p, "rt") if p.suffix == ".gz" else p.open()) as f:
                try:
                    for line in f:
                        try:
                            d = json.loads(line)
                            t, target = d["t"] - sh, d["target"]
                        except (json.JSONDecodeError, KeyError, TypeError):
                            torn += 1  # a line cut by a killed scraper
                            continue
                        if not self._in(t):
                            continue
                        if (target, d["t"]) in seen:  # a gzip killed before it removed the .jsonl
                            dup += 1
                            continue
                        seen.add((target, d["t"]))
                        self.rounds[target][0] += 1
                        if not isinstance(d.get("m"), dict):
                            self.rounds[target][1] += 1
                            continue
                        # buckets only of the histograms whose window quantiles are written
                        out[target].append((t, Sample({k: v for k, v in d["m"].items()
                                                       if "_bucket{" not in k or k.startswith(_QUANTILE_HISTS)})))
                except (EOFError, OSError) as e:  # a .gz cut short by a killed scraper: what came before stays
                    self.notes.append(f"{p.name}: read stopped ({type(e).__name__}: {e})")
            if torn:
                self.notes.append(f"{p.name}: {torn} unreadable lines skipped")
        if dup:
            self.notes.append(f"{' + '.join(p.name for p in files)}: {dup} records in two files read once")
        for s in out.values():
            s.sort(key=lambda x: x[0])
        down = {k: v for k, v in self.rounds.items() if v[1]}
        if down:
            self.sources["scrape rounds down"] = ", ".join(f"{k} {v[1]} of {v[0]}" for k, v in sorted(down.items()))
        self.tg = self.src.targets(self.rounds)
        if unmapped := sorted(set(self.rounds) - set(self.tg)):
            self.sources["scrape targets unmapped"] = ", ".join(unmapped)
        return out

    @staticmethod
    def _rate_series(samples, pick):
        """[(t, rate)] of a counter selected by pick(metric_dict) -> float | None, each rate at its interval's start; a
        reset interval has none, so the rate before it holds over it."""
        out = []
        prev = None
        for t, m in samples:
            v = pick(m)
            if v is None:
                continue
            if prev is not None and t > prev[0] and v >= prev[1]:
                out.append((prev[0], (v - prev[1]) / (t - prev[0])))
            prev = (t, v)
        return out

    @staticmethod
    def _sum(m: Sample, name: str, **want: str) -> float | None:
        """Sum of metric ``name``'s series whose labels match ``want``; None when there is none."""
        tot, hit = 0.0, False
        for lab, v in m.series(name):
            if all(lab.get(a) == b for a, b in want.items()):
                tot += v
                hit = True
        return tot if hit else None

    @staticmethod
    def _label_values(s, name: str, label: str, nonzero: bool = False) -> list[str]:
        """Values of ``label`` on metric ``name``; with nonzero, only those that moved in the window."""
        first: dict[tuple, float] = {}
        last: dict[tuple, float] = {}
        for _, m in s:
            for lab, v in m.series(name):
                if label in lab:
                    key = (lab[label], *sorted(lab.items()))
                    first.setdefault(key, v)
                    last[key] = v
        moved: dict[str, bool] = {}
        for key, v in last.items():
            moved[key[0]] = moved.get(key[0], False) or v != first[key]
        return sorted(val for val, m in moved.items() if m or not nonzero)

    # Each emitter creates its track on the first point, so absent series leave no empty track.
    def _emit_rate(self, parent: int, name: str, unit: str, samples, pick, scale: float = 1.0) -> int:
        tr = None
        pts = self._rate_series(samples, pick)
        for t, r in pts:
            tr = tr or self.w.counter_track(parent, name, unit)
            self.w.counter(tr, _ns(t), round(r * scale, 4))
        return len(pts)

    def _emit_ratio(self, parent: int, name: str, unit: str, samples, num, den, scale: float = 1.0) -> int:
        """Δnum/Δden per scrape interval (mean of a histogram, per-step averages) at the interval's start; an interval
        whose Δden is 0 has none, so the mean before it holds over it."""
        tr = None
        prev = None
        k = 0
        for t, m in samples:
            a, b = num(m), den(m)
            if a is None or b is None:
                continue
            if prev is not None and b > prev[1]:
                tr = tr or self.w.counter_track(parent, name, unit)
                self.w.counter(tr, _ns(prev[2]), round((a - prev[0]) / (b - prev[1]) * scale, 4))
                k += 1
            prev = (a, b, t)
        return k

    def _emit_gauge(self, parent: int, name: str, unit: str, samples, pick) -> int:
        tr = None
        k = 0
        for t, m in samples:
            v = pick(m)
            if v is not None:
                tr = tr or self.w.counter_track(parent, name, unit)
                self.w.counter(tr, _ns(t), round(v, 4))
                k += 1
        return k

    def _emit_rows(self, scope: str, up: int, s, want: dict[str, str] | None = None, **fields: str) -> None:
        """Every ENGINE_TRACKS row of ``scope`` from samples ``s`` on process ``up``: ``want`` selects the scope's
        series (a stage's pp_rank, a GC process), ``fields`` fill the names; a row with ``each`` writes one track per
        value of those labels. A row with a stand-in is written by its scope's own code."""
        for row in ENGINE_TRACKS:
            if row.scope != scope or row.stand_in:
                continue
            series = f"{row.metric}_count" if row.kind == "mean" else row.metric
            scale = row.scale / (len(self._label_values(s, series, row.per)) or 1) if row.per else row.scale
            for vals in itertools.product(*(self._label_values(s, series, x, row.nonzero) for x in row.each)):
                sel = {**row.labels, **(want or {}), **dict(zip(row.each, vals, strict=True))}
                name = row.name.format(**fields, **sel)
                if row.kind == "rate":
                    self._emit_rate(up, name, row.unit, s, lambda m, x=row.metric, sel=sel: self._sum(m, x, **sel), scale)
                elif row.kind == "gauge":
                    self._emit_gauge(up, name, row.unit, s, lambda m, x=row.metric, sel=sel, k=scale: self._gauge(m, x, sel, k))
                else:
                    self._emit_ratio(up, name, row.unit, s, lambda m, x=f"{row.metric}_sum", sel=sel: self._sum(m, x, **sel),
                                     lambda m, x=series, sel=sel: self._sum(m, x, **sel), scale)

    @classmethod
    def _gauge(cls, m: Sample, metric: str, want: dict[str, str], scale: float) -> float | None:
        """A gauge row's value: its unlabeled series as scraped when it selects no label (an int stays an int), else
        the sum of its matching series; times scale."""
        v = None if want else m.get(metric)
        v = cls._sum(m, metric, **want) if v is None else v
        return v if v is None or scale == 1.0 else v * scale

    def _window_quantiles(self, s, name: str, want: dict[str, str]) -> dict[str, float] | None:
        """p50 / p90 / p99 of histogram ``name`` (outcome ok) over the window: bucket deltas between the
        first and last scrape inside it, linear inside a bucket (as the readout)."""
        win = [(t, m) for t, m in s if self.win[0] <= t <= self.win[1]]
        if len(win) < 2:
            return None

        def cum(m: Sample) -> dict[float, float]:
            out: dict[float, float] = defaultdict(float)
            for lab, v in m.series(f"{name}_bucket"):
                if lab.get("outcome", "ok") == "ok" and all(lab.get(k) == x for k, x in want.items()):
                    out[float("inf") if lab.get("le") in ("+Inf", "inf") else float(lab.get("le", "inf"))] += v
            return out

        a, b = cum(win[0][1]), cum(win[-1][1])
        bk = sorted((le, b[le] - a.get(le, 0.0)) for le in b)
        if not bk or bk[-1][1] <= 0:
            return None
        out = {}
        for q in (0.5, 0.9, 0.99):
            want_n, prev_le, prev_c, val = q * bk[-1][1], 0.0, 0.0, None
            for le, c in bk:
                if c >= want_n:
                    val = prev_le if le == float("inf") else prev_le + (want_n - prev_c) / max(c - prev_c, 1e-12) * (le - prev_le)
                    break
                prev_le, prev_c = le, c
            out[f"p{round(q * 100)}"] = round(val if val is not None else prev_le, 4)
        return out

    def _emit_quantiles(self, up: int, s, items: list[tuple[str, str, dict[str, str]]]) -> None:
        """One 'window quantiles' instant at the window end: <label>_p50/_p90/_p99 seconds per histogram."""
        args: dict[str, float] = {}
        for label, name, want in items:
            q = self._window_quantiles(s, name, want)
            for k, x in (q or {}).items():
                args[f"{label}_{k}_s"] = x
        if args:
            self.w.instant(self.w.track(up, "window quantiles"), _ns(self.win[1]), "window quantiles", args)

    def _atom_targets(self, roles: tuple[str, ...]) -> list[tuple[str, Node]]:
        """The run's ATOM /metrics targets of ``roles`` on a node of the run, in node order."""
        node = {n.idx: n for n in self.nodes}
        tg = self.tg
        return sorted(((k, node[t.node]) for k, t in tg.items() if t.kind == "atom" and t.role in roles and t.node in node),
                      key=lambda x: (roles.index(tg[x[0]].role), x[1].idx, x[0]))

    def _engine_tracks(self) -> None:
        """Engine series per target: the producer's, each decode's (an aggregated server's as a decode's: it
        decodes), GC, the router's and the Store masters'; a skill run's coverage of each target and family."""
        sc = self._scrape()
        P = self.nodes[0]
        for k, n in self._atom_targets(("prefill",)):
            if sc.get(k):
                self._prefill(n, sc[k])
        if self.sched_up is None and self.src.server("prefill"):  # no producer scrape: its log alone
            self.sched_up = self.w.process(P.vpid(), f"{P.tag} · Store (server log)", [f"node={P.tag}"],
                                           rank=P.idx * 1000 + 7)
            self._store_load(self.sched_up)
        for k, n in self._atom_targets(("decode", "standalone")):
            if sc.get(k):
                self._decode(n, sc[k], k)
        self._gc(sc)
        tg = self.tg
        node = {n.idx: n for n in self.nodes}
        for k in [k for k, t in tg.items() if t.kind == "router" and sc.get(k)]:
            self._router(node.get(tg[k].node, P), sc[k])
        stores = sorted(k for k, t in tg.items() if t.kind in ("store", "mooncake") and sc.get(k))
        if stores:
            S0 = node.get(tg[stores[0]].node, P)
            up = self.w.process(S0.vpid(), f"{S0.tag} · Store masters (metrics)", [f"node={S0.tag}"], rank=S0.idx * 1000 + 8)
            for k in stores:
                self._emit_rows("store", up, sc[k], target=k)
        self._engine_coverage(sc)
        self._store_lookups(P)
        self._store_capacity(sc)

    def _engine_coverage(self, sc) -> None:
        """Per scrape target: its rounds (M-SCR when it was down in every one), each engine family its role exports
        (coverage.ENGINE, M-PR) and the device timer (M-DT); a family no target's role exports is M-NA. The cause of
        an absent family: the keep-list the scrape was taken with."""
        tg, meta = self.tg, self.src.targets_json()
        roles = {s.get("role") for s in self.src.servers() if s["kind"] == "server"}
        judged: set[str] = set()  # families a scraped target gave a status
        where = "telemetry/targets.json"
        for k in sorted(set(self.rounds) - set(tg)):
            self.cov[f"scrape {k}"] = (f"not measured: no /metrics scrape of {k} (no node for it in {where}: "
                                       f"{self.rounds[k][0]} records not read)")
        for k, t in sorted(tg.items()):
            rounds, down = self.rounds.get(k, [0, 0])
            if not rounds:  # the source's 'scraper not run' stands when there is no scrape at all
                self.cov.setdefault(f"scrape {k}",
                                    f"not measured: no /metrics scrape of {k} (no record of it in the point)")
            elif down == rounds:
                self.cov[f"scrape {k}"] = f"not measured: no /metrics scrape of {k} (target down {down} of {rounds} rounds)"
            else:
                self.cov[f"scrape {k}"] = "present" + (f" (target down {down} of {rounds} rounds)" if down else "")
            if t.kind != "atom" or not sc.get(k):
                continue
            names = set().union(*(m.by_name.keys() for _, m in sc[k]))
            cause = cov.scrape_cause(meta.get(k, {}).get("keep"))
            for fam, (_m, _c, fam_roles) in cov.ENGINE.items():
                if t.role in fam_roles:
                    if self.cov.get(f"{fam} {k}") != f"present ({_FORWARD_STEPS.stand_in[2]})":  # _decode's stand-in
                        self.cov[f"{fam} {k}"] = cov.engine_status(fam, names, cause)
                    judged.add(fam)
            moved = any(r > 0 for x in ("atom:decode_batch_size_count", "atom:prefill_batch_tokens_count")
                        for _, r in self._rate_series(sc[k], lambda m, x=x: self._sum(m, x)))
            self.cov[f"device timer {k}"] = cov.device_timer_status(k, names, moved)
        for fam, (_m, _c, fam_roles) in cov.ENGINE.items():
            if not roles & set(fam_roles):
                self.cov[fam] = f"not applicable: no {' or '.join(fam_roles)} server in the deployment"
            elif fam not in judged:
                self.cov[fam] = (f"not measured: no /metrics scrape of a {' or '.join(sorted(roles & set(fam_roles)))} "
                                 "server (scraper not run, target down or not in telemetry/targets.json)")

    def _prefill_stages(self, s) -> tuple[list[str], str]:
        """The producer's PP stages: the union of the pp-stage family's and pd-send's pp_rank labels;
        without the pp-stage family, also the device timer's pp_rank labels (tp_rank 0) of the busy interim.
        (stages, what named them: pp-stage | pd-send | device timer)."""
        pp = {v for x in _PP_STAGE for v in self._label_values(s, x, "pp_rank")}
        send = set(self._label_values(s, "atom:pd_send_phase_seconds_count", "pp_rank"))
        if pp:
            return sorted(pp | send, key=int), "pp-stage"
        timer = {lb["pp_rank"] for _, m in s for lb, _v in m.series("atom:gpu_forward_seconds_count")
                 if lb.get("tp_rank") == "0" and lb.get("pp_rank", "").isdigit()}
        return sorted(send | timer, key=int), "pd-send" if send else "device timer"

    def _stage_busy(self, up: int, s, st: str) -> None:
        """The pp-stage interim: the device timer's forward seconds of stage st (tp_rank 0) as a busy share, which
        holds compute and the wait for the upstream stage (an upper bound of compute), and its forwards as steps."""
        want = {"tp_rank": "0", "pp_rank": st}
        self._emit_rate(up, "device: busy share (compute + upstream wait)", "fraction of wall", s,
                        lambda m: self._sum(m, "atom:gpu_forward_seconds_sum", **want))
        self._emit_rate(up, "steps/s", "1/s", s, lambda m: self._sum(m, "atom:gpu_forward_seconds_count", **want))

    def _prefill(self, P: Node, s) -> None:
        w = self.w
        stages, how = self._prefill_stages(s)
        parts = set(self._label_values(s, "atom:pp_stage_seconds_total", "part"))
        self.sources["pp stage parts"] = ", ".join(sorted(parts)) or "none"
        if how != "pp-stage" and stages:
            self.sources["pp stage list"] = (f"{how} labels (no pp-stage series); device busy share where the device "
                                             "timer runs: compute + upstream wait, an upper bound of compute")
        src = {"pp-stage": "atom:pp_stage_seconds_total", "pd-send": "atom:pd_send_phase_seconds",
               "device timer": "atom:gpu_forward_seconds (busy, an upper bound of compute)"}[how]
        for st in stages:
            up = w.process(
                P.vpid(),
                f"{P.tag} · PP stage {st} (engine metrics)",
                [f"node={P.tag}", f"pp_stage={st}", f"source={src}, 10 s scrape"],
                rank=P.idx * 1000 + 2,
            )
            if how != "pp-stage":
                self._stage_busy(up, s, st)
            self._emit_rows("stage", up, s, {"pp_rank": st})
            self._emit_ratio(
                up,
                "gpu forward ms/step",
                "ms",
                s,
                lambda m, st=st: self._sum(m, "atom:pp_stage_seconds_total", part="gpu_forward", pp_rank=st),
                lambda m, st=st: self._sum(m, "atom:pp_stage_steps_total", pp_rank=st),
                1000.0,
            )
            self._emit_quantiles(up, s, [(f"pd_send_{ph}", "atom:pd_send_phase_seconds", {"phase": ph, "pp_rank": st})
                                         for ph in ("queue", "write", "total")])
            self._pd_send_ranks(up, s, st)
        up = w.process(P.vpid(), f"{P.tag} · scheduler (engine metrics)", [f"node={P.tag}", "source=10 s scrape"], rank=P.idx * 1000 + 1)
        self._emit_rows("scheduler", up, s)
        closed = self._label_values(s, "atom:prefill_admission_gate_seconds_total", "gate", nonzero=True)
        self.sources["admission gate seconds"] = ", ".join(closed) if closed else (
            f"{cov.CAUSE_SCRAPE} (coverage prefill-admission)")
        legs = self._label_values(s, "atom:requests_deferred_free_seconds_total", "leg", nonzero=True)
        self.sources["deferred free legs"] = ", ".join(legs) if legs else f"{cov.CAUSE_SCRAPE} (coverage deferred-free)"
        self._agentx_prefill(up, s, bool(closed))
        self._emit_quantiles(up, s, [("request_queue", "atom:request_queue_time_seconds", {})])
        self.sched_up = up
        self._store_load(up)

    def _pd_send_ranks(self, up: int, s, st: str) -> None:
        """Distinct (tp_rank, dp_rank) pd-send series of stage st: each is a sender pool (utilization is over them,
        not over one pool). Written only when the series carry those labels."""
        tr = None
        for t, m in s:
            ranks = {(lb.get("tp_rank"), lb.get("dp_rank")) for lb, _v in m.series("atom:pd_send_phase_seconds_count")
                     if lb.get("pp_rank") == st and ("tp_rank" in lb or "dp_rank" in lb)}
            if ranks:
                tr = tr or self.w.counter_track(up, "pd-send sender pools (tp_rank x dp_rank series)", "pools")
                self.w.counter(tr, _ns(t), len(ranks))

    def _store_load(self, up: int) -> None:
        """The Store-load path per request over the point's window (storeload.py on the producer's log, its
        LogSlice): one instant."""
        from hostview import storeload

        try:
            s = storeload.analyze_log(self.src.log("prefill", self.point), self.win[0], self.win[1])
        except Exception as e:  # noqa: BLE001 - an optional source: the summary says why
            s = {"status": "not measured", "reason": f"storeload failed: {type(e).__name__}: {e}"}
        storeload.write_summary(self.w, up, _ns(self.win[1]), s)
        self.sources["store load"] = s.get("reason") or f"prefill log [OFFLOAD-LOAD-PROF]: {s['rank_loads']:,} rank-loads"
        self._offload_coverage(s)

    def _store_of(self, server: str) -> bool | None:
        """Whether ``server`` runs a KV Store tier: its launch env's ATOM_KV_OFFLOAD or a mooncake_store connector in
        its --kv-transfer-config; None without a launch snapshot."""
        snap = self.src.launch(server)
        if snap is None:
            return None
        argv = [str(x) for x in snap.get("argv") or []]
        cfg = launchfacts.option(argv, ("--kv-transfer-config",)) or ""
        store = bool((snap.get("env") or {}).get("ATOM_KV_OFFLOAD")) or "mooncake_store" in cfg
        return store

    def _offload_coverage(self, s: dict) -> None:
        """M-OFF: a Store and no [OFFLOAD-LOAD-PROF] line while the producer's env leaves OFFLOAD_PROFILE unset."""
        server = self.src.server_of(self.nodes[0]) or "prefill"
        store = self._store_of(server)
        env = (self.src.launch(server) or {}).get("env") or {}
        if store is False:
            self.cov[f"offload profile {server}"] = "not applicable: no Store in the deployment"
        elif s.get("status") == "measured":
            self.cov[f"offload profile {server}"] = "present"
        elif (log := self.src.log("prefill", self.point)) is None or log.fmt != LOG_ATOM:
            self.cov[f"offload profile {server}"] = (f"not measured: no log for {server} "
                                                    f"({self.src.log_reason('prefill', self.point)})")
        elif store and env.get("OFFLOAD_PROFILE", "0").lower() in ("", "0", "false", "no", "off"):
            self.cov[f"offload profile {server}"] = f"not measured: OFFLOAD_PROFILE off on {server}"
        else:
            self.cov[f"offload profile {server}"] = f"not measured: {s.get('reason') or 'no Store load lines'}"

    def _store_lookups(self, P: Node) -> None:
        """'[OFFLOAD-LOOKUP-STATS] lookups= uneven_lookups= stranded_objects=' (running totals, logged at most once
        a minute) of the producer's log: per interval between lines the stranded objects per minute (a 'stranded
        objects/min' counter) and one atom.store_lookups instant at the window end: the peak minute and the window's
        totals (V4). A skill run says why when there is none (coverage 'store lookups')."""
        server = self.src.server_of(P) or "prefill"
        rows = [(t, *map(int, g.groups())) for t, line in self._log_lines("prefill", "[OFFLOAD-LOOKUP-STATS]")
                if (g := _LOOKUPS.search(line))]
        w0, w1 = self.win
        peak, peak_t, ivs = None, None, []
        for (ta, la, _ua, sa), (tb, lb, _ub, sb) in itertools.pairwise(rows):
            if tb <= ta or sb < sa or lb < la:  # a restart resets the totals
                continue
            per_min = (sb - sa) * 60.0 / max(tb - ta, 60.0)
            ivs.append((ta, per_min))
            if w0 < tb <= w1 and (peak is None or per_min > peak):
                peak, peak_t = per_min, tb
        inside = [r for r in rows if w0 <= r[0] <= w1]
        if not inside:
            store = self._store_of(server)
            log = self.src.log("prefill", self.point)
            self.cov[f"store lookups {server}"] = (
                "not applicable: no Store in the deployment" if store is False else
                f"not measured: no log for {server} ({self.src.log_reason('prefill', self.point)})" if log is None
                or log.fmt != LOG_ATOM else
                f"not measured: no [OFFLOAD-LOOKUP-STATS] line of {server} in the window")
            return
        base, end = next((r for r in reversed(rows) if r[0] < w0), inside[0]), inside[-1]
        up = self.sched_up
        if up is None:
            up = self.w.process(P.vpid(), f"{P.tag} · Store lookups (server log)", [f"node={P.tag}"], rank=P.idx * 1000 + 7)
        tr = self.w.counter_track(up, "stranded objects/min (lookup stats)", "objects/min")
        for t, v in ivs:
            self.w.counter(tr, _ns(t), round(v, 2))
        args: dict = {"lines": len(inside), "source": f"{server} log [OFFLOAD-LOOKUP-STATS] (per-minute deltas)"}
        if base is not end:  # running totals: a window delta needs a line before its end
            args.update(stranded_objects_window=end[3] - base[3], lookups=end[1] - base[1], uneven=end[2] - base[2])
        if peak is not None:
            args["stranded_objects"] = round(peak)
            args["peak_minute_utc"] = dt.datetime.fromtimestamp(peak_t, dt.UTC).strftime("%H:%M:%S")
        else:
            args["status"] = "not measured: no interval between two [OFFLOAD-LOOKUP-STATS] lines ends in the window"
        self.w.instant(self.w.track(up, "store lookups (server log)"), _ns(w1), "atom.store_lookups", args)
        self.sources["store lookups"] = (f"{len(inside)} [OFFLOAD-LOOKUP-STATS] lines in the window; " + (
            f"peak {args['stranded_objects']:,} stranded objects/min" if peak is not None else args["status"]))
        self.cov[f"store lookups {server}"] = "present" if peak is not None else args["status"]

    def _store_capacity(self, sc) -> None:
        """V3's input, one atom.store_capacity instant at the window end when the recording has a Mooncake master
        target or an owner (a mooncake_client procinfo row). A pool is a master target, joined to its mooncake_master
        by its node's host and --metrics_port; its owners point --master_server_address at the master's --rpc_port.
        Per pool: the owners' --global_segment_size (Mooncake's 4 GB when absent), the master's
        master_total_capacity_bytes (its minimum over the window: it reads 0 before the owners mount) and
        master_mount_segment_failures_total. ``status`` names a missing input in place of the plan."""
        def opt(argv: list[str], name: str, default):
            name = name.replace("_", "-")  # as launchfacts reads a flag
            v = launchfacts.option(argv, (f"--{name}", f"-{name}"))
            return default if v is None else v

        procs = [(h, p.pid, _MC_UNIT.sub("", p.cmdline).split(), match_title(p.cmdline).get("role"))
                 for h, ns in self.host_nodes.items() for p in self._procinfo(ns[0]).values()]
        owners = [x for x in procs if x[3] == "store_client"]
        targets = sorted(k for k, t in self.tg.items() if t.kind in ("store", "mooncake"))
        if not owners and not targets:
            return
        hosts, miss, pools = {n.idx: n.host for n in self.nodes}, [], []
        for k in targets:
            url = urllib.parse.urlsplit(self.tg[k].url)
            host = hosts.get(self.tg[k].node) or (url.hostname if url.hostname in self.host_nodes else None)
            m = next((argv for h, _pid, argv, role in procs if role == "store_master" and h == host
                      and str(opt(argv, "metrics_port", MC_METRICS_PORT)) == str(url.port)), None)
            if m is None:
                miss.append(f"master target {k} joins no recorded mooncake_master (on {host or 'no recorded host'} "
                            f"with --metrics_port {url.port})")
                continue
            win = [x for t, x in sc.get(k, ()) if self.win[0] <= t <= self.win[1]]
            cap = [x["master_total_capacity_bytes"] for x in win if "master_total_capacity_bytes" in x]
            rpc = opt(m, "rpc_port", "0")  # 0: --port
            rpc = opt(m, "port", MC_PORT) if rpc == "0" else rpc
            pools.append({"target": k, "rpc": rpc, "planned_gib": 0.0,
                          "mounted_gib": min(cap) / 2**30 if cap else None,
                          "mount_failures": next((x["master_mount_segment_failures_total"] for x in reversed(win)
                                                  if "master_mount_segment_failures_total" in x), None)})
            if not cap:
                miss.append(f"no master_total_capacity_bytes of {k} in the window")
        planned, default, owned = 0.0, 0, set()
        for h, pid, argv, _role in owners:
            port = opt(argv, "master_server_address", MC_MASTER).rpartition(":")[2]
            mine = [p for p in pools if str(p["rpc"]) == port]
            owned.update(p["target"] for p in mine)
            if len(mine) > 1:
                miss.append(f"mooncake_client {pid} on {h} matches pools {', '.join(p['target'] for p in mine)}")
            raw = opt(argv, "global_segment_size", None)
            default += raw is None
            size = _MC_SIZE.fullmatch(MC_SEGMENT if raw is None else raw)
            if size is None or not float(size[1]):
                miss.append(f"mooncake_client {pid} on {h}: --global_segment_size {raw!r} is not a size")
                continue
            gib = float(size[1]) * 1024 ** "BKMGT".index((size[2] or "B").upper()) / 2**30
            for p in mine:
                p["planned_gib"] += gib
            planned += gib
        if not owners:
            miss.append("no mooncake_client command line in the node sampler's procinfo")
        else:
            miss += [f"no mooncake_client command line points at {p['target']}" for p in pools if p["target"] not in owned]
        args: dict = {"source": "owners' --global_segment_size (procinfo" + (f"; Mooncake's {MC_SEGMENT} default for "
                      f"{default}" if default else "") + "), masters' master_total_capacity_bytes (window minimum)"}
        for i, p in enumerate(pools):
            args.update({f"pool{i}_{x}": p[x] for x in ("target", "planned_gib", "mounted_gib", "mount_failures")
                         if p[x] is not None})
        if miss:
            args["status"] = f"not measured: Store plan ({'; '.join(miss)})"
        elif not pools:  # owners, no master target: the plan without what mounted
            args["planned_gib"] = planned
        else:
            lim = min(pools, key=lambda p: p["mounted_gib"] / p["planned_gib"])
            planned = sum(p["planned_gib"] for p in pools)  # an owner of no recorded master is not in the plan
            args.update(planned_gib=planned, have_gib=sum(p["mounted_gib"] for p in pools),
                        usable_gib=planned * lim["mounted_gib"] / lim["planned_gib"], limiting_pool=lim["target"],
                        limiting_pool_gib=lim["mounted_gib"], limiting_pool_planned_gib=lim["planned_gib"])
        self.w.instant(self.w.track(self.run_up, "store capacity"), _ns(self.win[1]), "atom.store_capacity", args)
        self.sources["store capacity"] = args.get("status") or f"{len(owners)} owners, {len(pools)} pools"

    @classmethod
    def _decode_steps(cls, s) -> tuple:
        """(pick, source) of a decode target's step counter, the forward-steps row: atom:forward_steps_total of the
        target model's decode phase (of dp_rank 0 when its series carry the label: each DP rank counts its own steps),
        else the row's stand-in, named by its source; (None, why) without either."""
        row = _FORWARD_STEPS
        labels = [lab for _, m in s for lab, _ in m.series(row.metric)]
        if labels:
            want = {**row.labels, **({"dp_rank": "0"} if any("dp_rank" in x for x in labels) else {})}
            return (lambda m: cls._sum(m, row.metric, **want)), row.metric
        metric, want, source = row.stand_in
        if any(m.by_name.get(metric) for _, m in s):
            return (lambda m: cls._sum(m, metric, **want)), source
        return None, f"not measured: no {row.metric} or {metric} series"

    def _decode(self, n: Node, s, target: str = "") -> None:
        row = _FORWARD_STEPS
        pick, src = self._decode_steps(s)
        stand_in = src if src == row.stand_in[2] else None
        key = self._server_key(n, target) if target else n.tag
        labels = ([f"node={n.tag}", "source=10 s scrape"] + ([f"server={target}"] if target else [])
                  + ([f"decode_steps={stand_in}"] if stand_in else []))
        up = self.w.process(n.vpid(), f"{key} · decode engine (engine metrics)", labels, rank=n.idx * 1000 + 2)
        if pick is not None and self._emit_rate(up, row.name, row.unit, s, pick) and stand_in and target:
            self.cov[f"{row.coverage} {target}"] = f"present ({stand_in})"
        if src != row.metric:  # the engine's own counter needs no label; any other source says itself
            self.w.instant(self.w.track(up, "decode steps source"), _ns(self.win[0]), "decode steps source",
                           {"source": src})
            self.sources[f"decode steps {key}"] = src
        self._emit_rows("decode", up, s)
        self._emit_quantiles(up, s, [("pd_kv_transfer", "atom:pd_kv_transfer_seconds", {}),
                                     ("request_queue", "atom:request_queue_time_seconds", {})])
        self._cache_pool_from_log(n, up, target, key)

    # -- GC pauses ------------------------------------------------------------------
    def _gc(self, sc) -> None:
        """GC pause seconds per engine process (stage loop, worker) and generation, on its process."""
        sources = [(t, n) for t, n in self._atom_targets(("prefill", "decode", "standalone")) if t in sc]
        found = []
        for target, n in sources:
            s = [(t, m) for t, m in sc[target] if m.by_name.get("atom:gc_pause_seconds_sum")]
            if s:
                found.append((n, s, "scrape"))
        if not found:
            self.sources["gc pauses"] = f"{cov.CAUSE_SCRAPE} (coverage gc-pause)"
            return
        for n, s, src in found:
            rows, par = self.procs.get(n.idx, {}), self.parents.get(n.idx, {})

            def engine_label(q: int) -> str | None:
                """The engine's own `process` label: the title below ATOM::, under its ATOM parent's."""
                t, p = rows[q].title or "", par.get(q)
                if not t.startswith("ATOM::"):
                    return None
                up = engine_label(p) if p in rows and p != q else None
                return f"{up}/{t[6:]}" if up else t[6:]

            by_label = {engine_label(q): q for q in rows}
            labels = self._label_values(s, "atom:gc_pause_seconds_sum", "process")
            unmatched = []
            for lab in labels:
                q = by_label.get(lab)
                up = self.proc_uuid.get((n.idx, q)) if q is not None else None
                if up is None:
                    unmatched.append(lab)
                    up = self.w.process(n.vpid(), f"{n.tag} · {lab} (GC metrics)", [f"node={n.tag}", f"process={lab}", f"source={src}"], rank=n.idx * 1000 + 9)
                self._emit_rows("gc", up, s, {"process": lab})
            note = f"{n.tag} {src}: {len(labels)} processes"
            if unmatched:
                note += f" ({len(unmatched)} without an OS process: {', '.join(unmatched[:4])})"
            self.sources[f"gc pauses {n.tag}"] = note

    def _router(self, P: Node, s) -> None:
        up = self.w.process(P.vpid(), f"{P.tag} · router (metrics)", [f"node={P.tag}", "source=10 s scrape"], rank=P.idx * 1000 + 3)
        self._emit_rows("router", up, s)
        for pool in self._label_values(s, "mesh_route_branch_total", "pool"):
            for br in self._label_values(s, "mesh_route_branch_total", "branch"):
                self._emit_ratio(
                    up,
                    f"route {pool}/{br} share",
                    "fraction of routes",
                    s,
                    lambda m, pool=pool, br=br: self._sum(m, "mesh_route_branch_total", pool=pool, branch=br),
                    lambda m, pool=pool: self._sum(m, "mesh_route_branch_total", pool=pool),
                )

    # -- requests (aiperf) ------------------------------------------------------------
    def _requests(self) -> None:
        if self.aiperf is None or not self.aiperf.has_records():
            self.notes.append("no profile_export.jsonl")
            return
        sh = round(self._sh(self.src.load_host()) * S)
        reqs = sorted((r for r in self.aiperf.records() if r.t1), key=lambda r: r.t0)
        if sh:
            reqs = [r._replace(t0=r.t0 - sh, t1=r.t1 - sh) for r in reqs]
        w = self.w
        up = w.process(node_pid(510, 1), "client · requests (aiperf, one lane per in-flight slot)", ["role=client"], rank=5)
        lanes: list[int] = []  # end ts per lane
        tracks: list[int] = []
        ends_sorted: list[tuple[int, int]] = []  # (end, lane) of free candidates
        inflight = w.counter_track(up, "requests in flight", "")
        events: list[tuple[int, int]] = []
        for r in reqs:
            t0, t1 = r.t0, r.t1
            # first lane whose last request ended before t0
            lane = -1
            while ends_sorted and ends_sorted[0][0] <= t0:
                _, lane = ends_sorted.pop(0)
                break
            if lane < 0:
                lane = len(lanes)
                lanes.append(0)
                tracks.append(w.track(up, f"slot {lane:03d}", rank=lane))
            lanes[lane] = t1
            bisect.insort(ends_sorted, (t1, lane))
            args = {
                "isl": r.isl,
                "osl": r.osl,
                "cached_tokens": r.cached,
                "ttft_ms": round(r.ttft_ms, 1),
                "latency_ms": round(r.latency_ms, 1),
                "x_request_id": r.x_request_id,
                "x_correlation_id": r.instance,  # the session instance (atom.sessions)
                "parent_correlation_id": r.parent,
                "conversation": r.conversation,
                "turn": r.turn,
                "agent_depth": r.depth,
                "phase": r.phase,
                "cancelled": r.cancelled,
            }
            if r.error is not None:  # a failed request: TTFT and the result read the others
                args["error"] = 1
            if r.cached is None:  # no cached tokens in the record: NULL for the readers, never 0
                del args["cached_tokens"]
            tr = tracks[lane]
            w.slice(tr, t0, t1 - t0, "request" if r.profiling else "request (warm-up)", args)
            if r.ttft_ms:
                w.slice(tr, t0, int(r.ttft_ms * 1e6), "ttft")
            events.append((t0, 1))
            events.append((t1, -1))
        events.sort()
        # One point per 100 ms bucket: the count at the end of the bucket.
        n = 0
        bucket = None
        for ts, d in events:
            b = ts // (S // 10)
            if bucket is not None and b != bucket:
                w.counter(inflight, bucket * (S // 10), n)
            n += d
            bucket = b
        if bucket is not None:
            w.counter(inflight, bucket * (S // 10), n)
        self.notes.append(f"requests: {len(reqs)} in {len(tracks)} lanes (sub-agent requests overlap their parent's)")

    # -- AgentX hand-off inputs (atom.agentx) ---------------------------------------------
    def _agentx_prefill(self, up: int, s, gates_scraped: bool) -> None:
        """KV held by finished requests; gate seconds from the log when the scrape whitelist dropped them; the
        producer's passes from its log."""

        def held(m):
            a, b = self._sum(m, "atom:kv_cache_blocks_deferred_free"), self._sum(m, "atom:kv_cache_blocks_total")
            return a / b if a is not None and b else None

        self._emit_gauge(up, "kv blocks held by finished requests (share)", "fraction of blocks", s, held)
        if not gates_scraped:
            self._gates_from_log(up)
        self._gate_summaries_from_log(up)
        self._passes_from_log(up, s)

    def _gate_summaries_from_log(self, up: int) -> None:
        """Each 10 s 'Engine 000' summary's closed seconds per gate, at the line before it, where the period it covers
        starts (0 where a gate seen elsewhere is absent; the first line has no start and is left out): the verdict
        joins the summary nearest each scrape interval's start, as the ledger."""
        rows = []
        for t, line in self._log_lines("prefill", "Engine 000:"):
            _, _, tail = line.partition("Gates closed:")
            rows.append((t, {g: float(x) for g, x in _GATE_SECS.findall(tail)}))
        gates = sorted({g for _, d in rows for g in d})
        for g in gates:
            tr = self.w.counter_track(up, f"gate closed s per summary gate={g}", "s")
            for (t, _), (_, d) in itertools.pairwise(rows):
                self.w.counter(tr, _ns(t), d.get(g, 0.0))

    def _passes_from_log(self, up: int, s) -> None:
        """'Scheduled prefill batch' lines per scrape interval (log seconds int(a)+1 .. int(b)), at its start a: passes
        and the share of small passes, under the prefill server's token budget (launchfacts.resolve) less
        SMALL_PASS_SHORT (16,320 new tokens at ATOM's default 16,384)."""
        by_sec: dict[int, list[int]] = defaultdict(list)
        for t, line in self._log_lines("prefill", "Scheduled prefill batch"):
            g = _PASS.search(line)
            if g:
                by_sec[int(t)].append(int(g.group(1)))
        if not by_sec:
            self.sources["prefill passes"] = "absent (no 'Scheduled prefill batch' lines)"
            return
        snap = self.src.launch("prefill") or {}
        cut = launchfacts.resolve([str(x) for x in snap.get("argv") or []],
                                  snap.get("atom_root"))["max_num_batched_tokens"]["value"] - SMALL_PASS_SHORT
        n_tr = self.w.counter_track(up, "prefill passes per interval (server.log)", "passes")
        s_tr = self.w.counter_track(up, f"prefill small-pass share (< {cut:,} new tok)", "fraction of passes")
        for (ta, _), (tb, _) in itertools.pairwise(s):
            toks = [x for sec in range(int(ta) + 1, int(tb) + 1) for x in by_sec.get(sec, [])]
            self.w.counter(n_tr, _ns(ta), len(toks))
            if toks:
                self.w.counter(s_tr, _ns(ta), round(sum(x < cut for x in toks) / len(toks), 4))
        self.sources["prefill passes"] = f"prefill log 'Scheduled prefill batch' ({sum(map(len, by_sec.values()))} passes)"

    def _log_lines(self, server: str, marker: str):
        """(epoch, line) of the lines of ``server``'s log holding ``marker`` inside the imported range, on the
        log's clock (runsrc.LogSlice)."""
        log = self.src.log(server, self.point)
        if log is None:
            return
        try:
            f = log.path.open(errors="replace")
        except OSError as e:  # root-owned or gone: the series is absent, the import goes on
            self.notes.append(f"{log.path}: unreadable ({e.strerror})")
            return
        with f:
            for t, line in log.stamped(f, marker):
                if self._in(t):
                    yield t, line

    def _gates_from_log(self, up: int) -> None:
        """'Gates closed: <gate> <s>s, ...' of the head's 10 s 'Engine 000' summaries: seconds closed
        since the previous summary -> the same 'admission gate closed share gate=<g>' tracks."""
        rows = []
        for t, line in self._log_lines("prefill", "Engine 000:"):
            _, _, tail = line.partition("Gates closed:")
            rows.append((t, {g: float(x) for g, x in _GATE_SECS.findall(tail)}))
        gates = sorted({g for _, d in rows for g, x in d.items() if x > 0})
        for g in gates:
            tr = None
            for (ta, _), (tb, d) in itertools.pairwise(rows):
                if tb > ta:
                    tr = tr or self.w.counter_track(up, f"admission gate closed share gate={g}", "fraction of wall")
                    self.w.counter(tr, _ns(ta), round(d.get(g, 0.0) / (tb - ta), 4))
        if gates:
            self.sources["admission gate seconds"] = f"prefill log 'Gates closed' ({len(rows)} summaries): {', '.join(gates)}"

    def _cache_pool_from_log(self, n: Node, up: int, server: str = "", key: str = "") -> None:
        """'[Cache Pool]' lines of the decode's server.log (~15 s): retained (evictable) prefix blocks
        and blocks evicted per second; their ratio is the LRU retention time."""
        server = server or self.src.server_of(n) or n.role.lower()
        key = key or n.tag
        rows = [(t, int(g.group(1)), int(g.group(2))) for t, line in self._log_lines(server, "[Cache Pool ")
                if (g := _CACHE_POOL.search(line))]
        if len(rows) < 2:
            self.sources[f"decode prefix cache {key}"] = "absent (no '[Cache Pool]' lines in the range)"
            return
        ret = self.w.counter_track(up, "prefix cache retained blocks", "blocks")
        ev = self.w.counter_track(up, "prefix cache evicted blocks/s", "blocks/s")
        for (ta, _, ea), (tb, rb, eb) in itertools.pairwise(rows):
            if tb > ta and eb >= ea:
                self.w.counter(ret, _ns(tb), rb)
                self.w.counter(ev, _ns(ta), round((eb - ea) / (tb - ta), 2))
        self.sources[f"decode prefix cache {key}"] = f"{server} log '[Cache Pool]': {len(rows)} lines"


def _merge(spans: list[list[float]]) -> list[list[float]]:
    """Overlapping or touching [a, b] spans merged, sorted."""
    out: list[list[float]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _covers(spans: list[list[float]], a: float, b: float) -> bool:
    """Whether one of the merged ``spans`` holds [a, b]."""
    i = bisect.bisect_right([s[0] for s in spans], a) - 1
    return i >= 0 and spans[i][1] >= b


# -- router / client health (atom.router: atom_router_health*, atom_router_events) ----------------------
_RH_TS = re.compile(r"^(?:\x1b\[[0-9;]*m)?(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")
_RH_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_RH_RID = re.compile(r'request_id="([^"]+)"')
_RH_STATUS = re.compile(r"status_code=(\d+)")
_RH_LAT_US = re.compile(r"latency=(\d+)")
_RH_URL = re.compile(r"(?:grpc|http)://[\w.-]+:\d+")
_RH_GOAWAY = re.compile(r'GoAway\(b"([^"]*)"')
_RH_MSG = re.compile(r'message: "([^"]*)"')
_RH_LEVEL = re.compile(r"^\S+ \S+\s+(\w+)\s")
_AP_VAR = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}|[0-9a-f]*\d[0-9a-f]*")
_AP_FATAL = re.compile(r"abort|[Tt]erminal|failure")  # the run stops (a failed root warm-up request)
_AP_BAD = re.compile(r"abandon|stuck|leak|kill|fail|errors=[1-9]", re.IGNORECASE)  # worth a card row; others: severity 1
_RH_RUNQ = (("router", "router run-queue max ms"), ("api", "API server run-queue max ms"), ("client", "client run-queue max ms"))


def _rh_fail_kind(x: str) -> str:
    """The cause of one failed upstream attempt (router.log 'ATOM P/D failed' / 'ATOM prefill ... failed')."""
    if g := _RH_GOAWAY.search(x):
        return f"GoAway {g.group(1)}"
    for needle, kind in (('"connection closed"', "connection closed"), ("Too many pings", "Too many pings"),
                         ("Cancelling all calls", "Cancelling all calls"), ("tcp connect error", "connect error"),
                         ("error sending request", "connect error"), ("QueueTimeout", "queue timeout")):
        if needle in x:
            return kind
    return "other"


def _rh_router_log(path: Path, lo: float, hi: float, want: set[str], shift: int = 0) -> tuple[dict, dict, dict, int]:
    """router.log in [lo, hi]: per-second counts, events keyed (second, name), and (status, latency ms)
    of the ``want`` request ids. A failed attempt is retried when its request tries again or answers 2xx;
    outcome_2xx / outcome_error: its request's answer in the end (neither: no answer in range). ``shift``: the
    router host's clock offset in whole seconds (its lines are per second)."""
    sec: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    ev: dict[tuple[int, str], dict] = {}
    pending: dict[str, tuple[int, str]] = {}  # request id -> its last failed attempt's (second, event name)
    failed: dict[str, list[tuple[int, str]]] = defaultdict(list)  # request id -> each failed attempt's event
    finals: dict[str, tuple[int, float]] = {}
    counted: set[str] = set()  # request ids whose error status is counted (one per request)
    lo_s, hi_s = (dt.datetime.fromtimestamp(x + shift, dt.UTC).strftime("%Y-%m-%d %H:%M:%S") for x in (lo, hi))
    epoch: dict[str, int] = {}
    n = 0

    def event(t: int, name: str, sev: int, rid: str, msg: str) -> dict:
        e = ev.get((t, name))
        if e is None:
            e = ev[(t, name)] = {"count": 0, "severity": sev, "retried": 0, "final": 0, "prefill": 0, "decode": 0,
                                 "outcome_2xx": 0, "outcome_error": 0, "upstream": defaultdict(int), "request_id": rid,
                                 "message": msg[:240], "latency_ms": 0.0}
        e["count"] += 1
        return e

    def retried(p: tuple[int, str]) -> None:
        sec[p[0]]["retried"] += 1
        ev[p]["retried"] += 1

    def final(t: int, x: str) -> None:
        g, r = _RH_STATUS.search(x), _RH_RID.search(x)
        if not g or not r:
            return
        st, rid = int(g.group(1)), r.group(1)
        lat = int(g.group(1)) / 1000 if (g := _RH_LAT_US.search(x)) else 0.0
        if rid in want:
            finals[rid] = (st, lat)
        p = pending.pop(rid, None)
        for k in failed.pop(rid, ()):
            ev[k]["outcome_2xx" if 200 <= st < 300 else "outcome_error"] += 1
        if 200 <= st < 300:
            sec[t]["2xx"] += 1
            if p:
                retried(p)
            return
        if rid in counted:
            return
        counted.add(rid)
        sec[t]["5xx" if st >= 500 else "4xx"] += 1
        if p:
            ev[p]["final"] += 1
        e = event(t, f"router: {st} response", 3 if st >= 500 else 2, rid, x.partition("}: ")[2])
        e["latency_ms"] = max(e["latency_ms"], lat)

    with path.open(errors="replace") as f:
        for line in f:
            if "/metrics" in line or not (m := _RH_TS.match(line)):
                continue
            st = m.group(1)
            if st < lo_s or st > hi_s:
                continue
            t = epoch.get(st)
            if t is None:
                t = epoch[st] = int(dt.datetime.strptime(st, "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.UTC).timestamp()) - shift
            n += 1
            if " INFO" in line[:64]:
                if "POST" in line and "started processing request" in line:
                    sec[t]["started"] += 1
                elif "POST" in line and "finished processing request" in line:
                    final(t, _RH_ANSI.sub("", line))
                continue
            x = _RH_ANSI.sub("", line).rstrip()
            r = _RH_RID.search(x)
            rid = r.group(1) if r else ""
            if "request failed with" in x:
                final(t, x)
            elif "ATOM P/D failed" in x or ("ATOM prefill" in x and " failed" in x):
                kind = _rh_fail_kind(x)
                side = "decode" if "Decode server error" in x or "Decode read error" in x else "prefill"
                u = re.search(rf'{side}="([^"]+)"', x) or _RH_URL.search(x)
                msg = x.partition("error=")[2] or x.partition(" failed: ")[2]
                e = event(t, f"router: {kind}", 2, rid, msg)
                e[side] += 1
                e["upstream"][u.group(u.lastindex or 0) if u else "?"] += 1
                sec[t]["fail"] += 1
                sec[t]["goaway"] += kind.startswith("GoAway")
                if rid:
                    if p := pending.get(rid):
                        retried(p)
                    pending[rid] = (t, f"router: {kind}")
                    failed[rid].append(pending[rid])
            elif "ATOM Session failed" in x:
                sec[t]["session"] += 1
                g = _RH_MSG.search(x)
                e = event(t, "router: Session failed", 2, "", g.group(1) if g else x)
                e["upstream"][u.group(0) if (u := _RH_URL.search(x)) else "?"] += 1
            elif "health check" in x or "health RPC error" in x:
                e = event(t, "router: worker health check failed", 2, "", x.partition(": ")[2])
                e["upstream"][u.group(0) if (u := _RH_URL.search(x)) else "?"] += 1
            else:
                lv = g.group(1) if (g := _RH_LEVEL.match(x)) else "?"
                event(t, f"router: other {lv}", 1, rid, x.partition(": ")[2] or x)
    return sec, ev, finals, n


def _rh_aiperf_log(lines: list[tuple[float, str, str]], lo: float, hi: float):
    """AIPerf log lines (AiperfDir.lines) in [lo, hi]: event-loop lateness per second, ERROR lines per second,
    grouped events, the last line's time and the lines in range."""
    late: dict[int, float] = defaultdict(float)
    errs: dict[int, int] = defaultdict(int)
    ev: dict[tuple[int, str], dict] = {}
    last, n = None, 0
    for t, level, msg in lines:
        if not lo <= t <= hi:
            continue
        n += 1
        last, s = t, int(t)
        if lm := LOG.OVERHEAD.search(msg):
            ms = float(lm.group(2).replace(",", ""))
            late[s] = max(late[s], ms)
            k = (s, f"aiperf: event loop late {lm.group(1)}")
            if ms >= ev.get(k, {}).get("overhead_ms", 0.0):
                ev[k] = {"count": 1, "severity": 2 if ms >= 250 else 1, "service": lm.group(1), "overhead_ms": ms,
                         "detail": f"{lm.group(1)} event loop {ms:.0f} ms late", "ts": t}
            continue
        if level not in ("ERROR", "WARNING", "NOTICE", "CRITICAL"):
            continue
        errs[s] += level in ("ERROR", "CRITICAL")
        tmpl = _AP_VAR.sub("N", msg)[:120]
        sev = 3 if level in ("ERROR", "CRITICAL") or _AP_FATAL.search(msg) else 2 if _AP_BAD.search(msg) else 1
        e = ev.setdefault((s, f"aiperf {level}: {tmpl}"), {"count": 0, "severity": sev, "detail": msg[:300], "ts": t})
        e["count"] += 1
    return late, errs, ev, last, n


def _rh_client_records(recs: list[Record], lo: float, hi: float, shift_ns: int = 0) -> tuple[dict[int, float], list[dict], int]:
    """The records started in [lo, hi]: per start second the longest client send delay (credit issued -> request
    sent, ms; none without credit stamps), the records that carry an error, and the records counted. ``shift_ns``:
    the AIPerf host's clock offset."""
    delay: dict[int, float] = defaultdict(float)
    errors: list[dict] = []
    n = 0
    for r in recs:
        t0 = r.t0 - shift_ns
        if not lo <= t0 / S <= hi:
            continue
        n += 1
        if r.credit_ns:
            s = int(t0 // S)
            delay[s] = max(delay[s], (r.t0 - r.credit_ns) / 1e6)  # both on the AIPerf host's clock
        if r.error is not None:
            end = max(r.t1 - shift_ns if r.t1 else t0, t0)
            errors.append({
                "ts": end, "x_request_id": r.x_request_id, "phase": r.phase, "type": r.error[0],
                "message": r.error[1][:240], "isl": r.error_isl, "conversation": r.conversation, "turn": r.turn,
                "agent_depth": r.depth, "cancelled": r.cancelled, "latency_ms": round((end - t0) / 1e6, 1)})
    return delay, errors, n


def _rh_runq(imp: RunImporter, n, lo: float, hi: float) -> dict[str, dict[int, float]] | None:
    """Per group found (router, API server, client = aiperf processes) the largest thread run-queue wait
    of each second; a sample at t covers (t-1, t], so second s takes the samples stamped in [s, s+2)."""
    p = imp.src.telemetry(n.host, "sched")
    if p is None:
        return None
    sh = imp._sh(n.host)
    kind = {pid: pr.role for pid, pr in imp.procs.get(n.idx, {}).items() if pr.role in ("router", "api")}
    by: dict[str, dict[int, float]] = {g: defaultdict(float) for g in set(kind.values())}
    with p.open() as f:
        ix = {k: i for i, k in enumerate(f.readline().strip().split(","))}
        if "runq_max_ms" not in ix:
            return None
        ip, ic, iq = ix["pid"], ix["comm"], ix["runq_max_ms"]
        for line in f:
            r = line.rstrip("\n").split(",")
            try:
                t, q, pid = float(r[0]) - sh, float(r[iq]), int(r[ip])
            except (ValueError, IndexError):
                continue  # a torn line
            if not lo - 1 <= t <= hi + 2:
                continue
            g = kind.get(pid) or ("client" if r[ic].startswith("aiperf") else None)
            if g:
                m = by.setdefault(g, defaultdict(float))
                m[int(t)] = max(m[int(t)], q)
    return {g: {s: max(m.get(s, 0.0), m.get(s + 1, 0.0)) for s in range(int(lo), int(hi) + 1)} for g, m in by.items()}


def router_client_health(imp: RunImporter) -> None:
    """Router / client health per second, from the client's start (warm-up included) to the import's end:
    router.log, the AIPerf dir (records, log, phases) and the sched csv. A source that parsed nothing in the range
    writes no per-second track: its zeros would read as measured. run_all and export-run's run part call it
    after _requests (it reads the node loop's processes; its process comes after every other)."""
    w, ad = imp.w, imp.aiperf
    ash = imp._sh(imp.src.load_host())  # the AIPerf host's offset
    start = ad.client_start() if ad is not None else None  # the AIPerf log's first line
    start = start - ash if start is not None else None
    lo, hi = min(imp.t0, start or imp.t0), imp.t1
    s0, s1 = int(lo), int(hi)
    node = next((n for n in imp.nodes if any(pr.role == "router" for pr in imp.procs.get(n.idx, {}).values())), imp.nodes[0])
    span = "-".join(f"{dt.datetime.fromtimestamp(x, dt.UTC):%H:%M:%S}" for x in (lo, hi))
    up = w.process(node.vpid(), f"{node.tag} · router / client health", [f"node={node.tag}", f"range_utc={span}"],
                   rank=node.idx * 1000 + 4)
    found: list[str] = []

    def dense(name: str, unit: str, vals, digits: int | None = None) -> None:
        tr = w.counter_track(up, name, unit)
        for s in range(s0, s1 + 1):
            v = vals.get(s, 0)
            w.counter(tr, s * S, round(float(v), digits) if digits is not None else int(v))

    errors: list[dict] = []
    recs, nrec = (ad.records() if ad is not None and ad.has_records() else None), 0
    if recs is not None:
        delay, errors, nrec = _rh_client_records(recs, lo, hi, round(ash * S))
        if delay:
            dense("client send delay ms (max)", "ms", delay, 1)
        found.append(f"profile_export: {nrec} records, {len(errors)} with an error"
                     + ("" if delay or not nrec else "; send delay not measured (no credit_issued_ns)"))
    log = imp.src.log("router", imp.point)
    finals: dict[str, tuple[int, float]] = {}
    if log is not None:
        rsh = round(imp._sh(imp.src.host_of((imp.src.server("router") or {}).get("node"))))
        sec, rev, finals, nlines = _rh_router_log(log.path, lo, hi, {e["x_request_id"] for e in errors}, rsh)
        for name, key in (("requests started/s", "started"), ("responses 2xx/s", "2xx"), ("responses 4xx/s", "4xx"),
                          ("responses 5xx/s", "5xx"), ("attempt failures/s", "fail"), ("GoAway/s", "goaway"),
                          ("retried attempts/s", "retried"), ("Session failures/s", "session")):
            if nlines:
                dense(name, "1/s", {s: c[key] for s, c in sec.items()})
        tr = w.track(up, "router events (router.log)")
        for (s, name), e in sorted(rev.items()):
            ups = sorted(e.pop("upstream").items(), key=lambda kv: -kv[1])
            parts = [f"{e['count']}x"]
            if e["prefill"] or e["decode"]:  # failed attempts: re-attempted or not, and how their requests ended
                none = e["count"] - e["outcome_2xx"] - e["outcome_error"]
                parts.append(f"{e['retried']} re-attempted, {e['final']} final; their requests answered 2xx "
                             f"{e['outcome_2xx']}, 4xx/5xx {e['outcome_error']}" + (f", no answer {none}" if none else ""))
                parts.append(f"prefill {e['prefill']} / decode {e['decode']}")
            if ups:
                parts.append(", ".join(f"{u} {k}" for u, k in ups[:3]))
            if e["latency_ms"]:
                parts.append(f"latency up to {e['latency_ms']:.0f} ms")
            if e["request_id"]:
                parts.append(f"e.g. {e['request_id']}")
            e["detail"] = "; ".join(parts) + (f": {e['message']}" if e["message"] else "")
            e["upstream"] = ups[0][0] if ups else ""
            w.instant(tr, s * S, name, e)
        found.append(f"router.log: {nlines} lines in range, {sum(c['started'] for c in sec.values())} requests started")
    tr = w.track(up, "client events (aiperf)")
    per_s: dict[int, int] = defaultdict(int)
    for e in errors:
        st, lat = finals.get(e["x_request_id"], (None, None))
        e["router_status"] = st if st is not None else "not in router.log"
        moved = e["latency_ms"] == 0 and bool(lat)  # aiperf writes end = start for a request it never got an answer to
        ts = int(e.pop("ts") + (lat or 0) * 1e6) if moved else int(e.pop("ts"))
        e["detail"] = (f"{e['phase']} {e['type'] or 'error'} ({e['isl']} tokens in, client {e['latency_ms']:.0f} ms); router "
                       + (f"{st} after {lat:.0f} ms" if st is not None else "status not found")
                       + (" (placed at the router's answer: the record's end is its start)" if moved else "") + f"; {e['message']}")
        e.update(count=1, severity=3)
        w.instant(tr, ts, "client: request error", e)
        per_s[ts // S] += 1
    if nrec:
        dense("client request errors/s", "1/s", per_s)
    if ad is not None and ad.log_path is not None:
        raw = ad.lines(ref=start + ash if start is not None else None)
        phases = {k: [x - ash if x is not None else None for x in v] for k, v in ad.phases(raw).items()}
        lines = [(t - ash, lv, msg) for t, lv, msg in raw] if ash else raw
        late, aerr, aev, last, n = _rh_aiperf_log(lines, lo, hi)
        if n:
            dense("aiperf event loop late ms (max)", "ms", late, 1)
            dense("aiperf log errors/s", "1/s", aerr)
        for (_, name), e in sorted(aev.items()):
            w.instant(tr, _ns(e.pop("ts")), name, e)
        ph = w.track(up, "aiperf phases")
        spans = sorted((a, b or last or a, name, b is not None) for name, (a, b) in phases.items() if a is not None)
        if start and spans and spans[0][0] > start:  # client start -> aiperf's first phase: no aiperf request yet
            spans.insert(0, (start, spans[0][0], "start-up", True))
        for i, (a, b, name, done) in enumerate(spans):  # one level: each ends 1 ns before the next begins
            end = _ns(b) if i + 1 == len(spans) else min(_ns(b), _ns(spans[i + 1][0]) - 1)
            w.slice(ph, _ns(a), max(end - _ns(a), 0), name, {"complete": done})
        rel = ad.log_path.relative_to(imp.src.root) if ad.log_path.is_relative_to(imp.src.root) else ad.log_path
        what = (f"event loop late up to {max(late.values(), default=0):.0f} ms, {sum(aerr.values())} ERROR lines"
                if n else "no line in range in a known format (not parsed)")
        found.append(f"{rel}: {what}, phases {', '.join(phases) or 'none'} "
                     f"({'server_metrics_export.json' if ad.phase_ranges() else 'log'}); clock {ad.zone()[1]}")
    runq = _rh_runq(imp, node, lo, hi)
    if runq:
        for g, name in _RH_RUNQ:
            if g in runq:  # a group without a process stays NULL (n/a), not 0
                dense(name, "ms", runq[g], 1)
        found.append(f"sched-{node.host}.csv: run-queue max of {', '.join(g for g, _ in _RH_RUNQ if g in runq) or 'nothing'}")
    imp.sources["router / client health"] = f"{node.tag}: " + ("; ".join(found) or "no router.log, aiperf.log, records or sched csv")

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Where a run's inputs are: the source an importer reads instead of opening run-dir files itself.

``RunSource`` is the protocol: nodes, a point's window and facts, the AIPerf dir, node telemetry, the /metrics
scrape, server logs with their clock, launch snapshots, collector and spans dirs, clock offsets and the coverage of
each input family. ``open_run`` picks the source of a run dir:

- ``SkillRun``: the skill's run-directory contract (``run.json``, schema RUN_SCHEMA). Its manifest names the hosts
  (exec prefix, clock offsets at the start and the end), the nodes (one pid namespace each: host, tag ``P`` /
  ``D<i>`` / ``S<i>`` / ``R``, GPU set and its source, spans dir), the servers, router and services (role, node,
  snapshot ``launch/<name>.json``, log locator), the load node and the observers. A point is
  ``points/<P>/sysprof-point.json`` (``pointsum``; computed on the fly when absent) beside its AIPerf dir
  ``aiperf/`` and its log slices ``logs/<server>.log``. Node telemetry is ``telemetry/<kind>-<host>.csv``, the
  scrape ``telemetry/scrape.jsonl[.gz]`` with ``targets.json``, the collectors ``sysprof/<node>/``. A run that
  ``convert-kit`` wrote from a kit run is a SkillRun too (run.json ``converted_from``).
- ``KitRun``: a perf-kit run directory (``sweep.json``, ``points/<P>/point.json``, ``telemetry/``, ``p/``,
  ``d<i>/`` and ``router/`` logs). A kit run's clock is UTC: its start is the run dir name's
  ``-YYYYmmddHHMMSS`` suffix, and its windows and engine logs are UTC times of day.

Clock offsets are a host's clock minus the reference (the driver's), ``shared/atomprof.clock_offset``'s sign: a
stamp of that host maps to the reference as ``t - offset``.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

VIRT_PID0 = 4_190_000  # virtual (non-OS) processes per node, below 2**22
RUN_SCHEMA = "atom.sysprof.run/1"
POINT_SCHEMA = "atom.sysprof.point/1"
LOG_ATOM, LOG_MORE = "atom", "ATOM_LOG_MORE"  # engine log formats: [atom HH:MM:SS] lines; the two-line records
_ATOM_TS = re.compile(r"^\[atom (\d\d):(\d\d):(\d\d)\] ")
_MORE_TS = re.compile(r"^\[[\w.]+ (?:DEBUG|INFO|WARNING|ERROR|CRITICAL)\] \d{4}-\d\d-\d\d \d\d:\d\d:\d\d")
_PCI = re.compile(r"^(?:[0-9a-fA-F]{4}:)?[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.\d$")  # the domain may be left out
_TAG_ORDER = {"P": 0, "D": 1, "S": 2, "R": 3}
_RUN_START = re.compile(r"-(\d{14})$")
_CLIENT_START = re.compile(r"\bstart=(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)Z")
_ENV_LINE = re.compile(r"^([A-Z_][A-Z0-9_]*)=(.*)$")


@dataclass
class Node:
    """One node of a run (one pid namespace): its index (the trace's pid space), host and role tag (P, D<i>, S<i>,
    R, N<i>); a skill run's node name and GPU set as its run record gives them."""

    idx: int
    host: str
    role: str  # "P", "D0", ...
    short: str = field(init=False)
    virt: int = 0
    name: str = ""  # a skill run's [[node]] name (its sysprof/<name>/ dir); a kit run's host
    gpus: tuple[str, ...] = ()  # PCI ids or ROCR UUIDs
    gpu_source: str = ""  # spec | kfd | host-all | unidentified

    def __post_init__(self) -> None:
        self.short = self.host.rsplit("-", 1)[-1]
        self.name = self.name or self.host

    def pci_gpus(self) -> set[str]:
        """The GPU set's PCI ids, domain 0000 when the spec leaves it out (a UUID needs the KFD topology to map)."""
        return {(g if g.count(":") == 2 else "0000:" + g).lower() for g in self.gpus if _PCI.match(g)}

    @property
    def tag(self) -> str:
        return f"{self.role}-{self.short}"

    def vpid(self) -> int:
        from hostview.trace.writer import node_pid  # the writer needs perfetto; reading a run does not

        self.virt += 1
        return node_pid(self.idx, VIRT_PID0 + self.virt)


@dataclass(frozen=True)
class Target:
    """One /metrics scrape target: the record's ``target`` name, the node index it belongs to, kind and role."""

    name: str
    node: int
    kind: str  # atom | router | store
    role: str  # prefill | decode | router | store
    url: str = ""


@dataclass(frozen=True)
class LogSlice:
    """A server log and its clock: ``[atom HH:MM:SS]`` stamps, no date, ``gmtoff`` s east of UTC on a host whose
    clock is ``offset`` s ahead of the reference. The first stamp goes on ``start``'s day (the next day when that
    puts it more than an hour before ``start``); the date steps where the clock goes back more than 12 h. A log in
    ATOM_LOG_MORE's format (``fmt``) is not parsed: it yields no line."""

    path: Path
    start: float
    gmtoff: int = 0
    offset: float = 0.0
    fmt: str = LOG_ATOM
    zone: str = "UTC"  # how gmtoff was found

    def stamped(self, lines: Iterable[str], marker: str | tuple[str, ...]) -> Iterator[tuple[float, str]]:
        """(epoch s on the reference clock, line) of each stamped line holding ``marker`` (or one of them)."""
        if self.fmt != LOG_ATOM:
            return
        marks = (marker,) if isinstance(marker, str) else marker
        loc = self.start + self.offset + self.gmtoff
        day, prev = loc - loc % 86400, None
        for line in lines:
            if not any(m in line for m in marks) or not (g := _ATOM_TS.match(line)):
                continue
            sod = int(g.group(1)) * 3600 + int(g.group(2)) * 60 + int(g.group(3))
            if prev is None and day + sod < loc - 3600:
                day += 86400  # the first line is already past midnight
            elif prev is not None and sod < prev - 43200:
                day += 86400
            prev = sod
            yield day + sod - self.gmtoff - self.offset, line

    def timed(self, lines: Iterable[str]) -> Iterator[tuple[float | None, str]]:
        """Every line with the time of the last stamped line at or before it (None before the first): a traceback's
        lines carry no stamp of their own. The day rule runs over every stamped line."""
        if self.fmt != LOG_ATOM:
            return
        loc = self.start + self.offset + self.gmtoff
        day, prev, t = loc - loc % 86400, None, None
        for line in lines:
            if g := _ATOM_TS.match(line):
                sod = int(g.group(1)) * 3600 + int(g.group(2)) * 60 + int(g.group(3))
                if prev is None and day + sod < loc - 3600:
                    day += 86400
                elif prev is not None and sod < prev - 43200:
                    day += 86400
                prev, t = sod, day + sod - self.gmtoff - self.offset
            yield t, line


def log_format(path: Path, env: dict | None = None) -> str:
    """LOG_MORE when the server ran with ATOM_LOG_MORE set (its environ), or the log's first records are in that
    format and none is an ``[atom HH:MM:SS]`` line; else LOG_ATOM."""
    try:
        if int((env or {}).get("ATOM_LOG_MORE") or 0):
            return LOG_MORE
    except ValueError:
        pass
    more = atom = 0
    try:
        with path.open(errors="replace") as f:
            for _, line in zip(range(2000), f, strict=False):
                more += bool(_MORE_TS.match(line))
                atom += bool(_ATOM_TS.match(line))
    except OSError:
        return LOG_ATOM
    return LOG_MORE if more and not atom else LOG_ATOM


class RunSource(Protocol):
    """What an importer reads. Absent inputs are None / empty, never an exception."""

    root: Path

    schema: str  # "kit" | "skill"

    def nodes(self) -> list[Node]: ...

    def window(self, point: str) -> tuple[float, float]: ...  # epoch s on the reference clock

    def point_args(self, point: str) -> dict: ...  # the 'profiling window' slice args

    def aiperf_dir(self, point: str) -> Path | None: ...

    def telemetry(self, host: str, kind: str) -> Path | None: ...

    def scrape(self) -> tuple[Path, dict[str, Target]] | None: ...  # .jsonl or .jsonl.gz

    def scrape_files(self) -> list[Path]: ...  # every scrape file, the gzipped one (older) first

    def log(self, server: str, point: str | None = None) -> LogSlice | None: ...  # a server's name or role alias

    def launch(self, name: str) -> dict | None: ...

    def collector_dirs(self) -> list[tuple[Node, Path]]: ...

    def spans_dirs(self) -> list[tuple[Node, Path]]: ...

    def clock_offsets(self) -> dict[str, float]: ...  # host -> s

    def coverage(self, point: str | None = None) -> dict[str, str]: ...  # family -> 'present' | status text

    def targets(self, seen: Iterable[str] = ()) -> dict[str, Target]: ...  # seen: target names the scrape holds

    def servers(self) -> list[dict]: ...  # name, role, node, kind (server | router | service)

    def server_of(self, node: Node) -> str | None: ...  # the server the node runs (its log's name)

    def scrape_host(self) -> str | None: ...  # whose clock stamps the scrape

    def load_host(self) -> str | None: ...  # whose clock stamps the AIPerf records and log


class KitRun:
    """A perf-kit run directory as a RunSource, plus the kit-only inputs no other layout has (client.txt, the
    CPU-layout probe)."""

    schema = "kit"
    _LOGS = {"prefill": ("p", "server.log"), "router": ("router", "router.log")}

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self._sweep: dict | None = None
        self._points: dict[str, dict] = {}

    @staticmethod
    def detect(root: str | Path) -> bool:
        return (Path(root) / "sweep.json").exists()

    def sweep(self) -> dict:
        if self._sweep is None:
            self._sweep = json.loads((self.root / "sweep.json").read_text())
        return self._sweep

    def point(self, point: str) -> dict:
        """The kit's points/<P>/point.json."""
        if point not in self._points:
            self._points[point] = json.loads((self.root / "points" / point / "point.json").read_text())
        return self._points[point]

    def start(self) -> dt.datetime:
        """The run's start (UTC) from the dir name; ValueError without it."""
        m = _RUN_START.search(self.root.name)
        if not m:
            raise ValueError(f"cannot read the run start from {self.root.name}")
        return dt.datetime.strptime(m.group(1), "%Y%m%d%H%M%S").replace(tzinfo=dt.UTC)

    def nodes(self) -> list[Node]:
        """sweep.json's hosts in order: P, then D0.. (n_decode), then N<i>; fresh objects each call."""
        sweep = self.sweep()
        roles = ["P"] + [f"D{i}" for i in range(int(sweep.get("n_decode", 0)))]
        return [Node(i, h, roles[i] if i < len(roles) else f"N{i}") for i, h in enumerate(sweep["hosts"])]

    def window(self, point: str) -> tuple[float, float]:
        """point.json window_utc: the first wall times at or after the run's start."""
        start = self.start()
        out: list[dt.datetime] = []
        for x in self.point(point)["window_utc"]:
            t = dt.datetime.combine(start.date(), dt.time.fromisoformat(x), tzinfo=dt.UTC)
            if t < start:
                t += dt.timedelta(days=1)
            if out and t < out[-1]:
                t += dt.timedelta(days=1)
            out.append(t)
        return out[0].timestamp(), out[1].timestamp()

    def point_args(self, point: str) -> dict:
        pj = self.point(point)
        infx = pj.get("infx", {})
        args = {"window_utc": "-".join(pj["window_utc"]), "conc": pj.get("conc", 0), "topo": pj.get("topo", "")}
        for k in ("tok_s_gpu", "tpot_p90_ms", "ttft_p50_s", "ttft_p90_s", "req_s"):
            if k in infx:
                args[k] = infx[k]
        return args

    def aiperf_dir(self, point: str) -> Path | None:
        """A kit point dir is the AIPerf artifact dir (the client passes it as --output-artifact-dir)."""
        d = self.root / "points" / point
        return d if d.is_dir() else None

    def telemetry(self, host: str, kind: str) -> Path | None:
        p = self.root / "telemetry" / f"{kind}-{host}.csv"
        return p if p.exists() else None

    def targets(self, seen: Iterable[str] = ()) -> dict[str, Target]:
        """The kit's fixed target names, and its Store masters (store<k>, from its telemetry/targets.json list or
        ``seen``) on the producer node."""
        n_decode = int(self.sweep().get("n_decode", 0))
        out = {"prefill": Target("prefill", 0, "atom", "prefill"), "router": Target("router", 0, "router", "router")}
        out.update({f"decode{i}": Target(f"decode{i}", i + 1, "atom", "decode") for i in range(n_decode)})
        try:
            listed = json.loads((self.root / "telemetry" / "targets.json").read_text())
            names = [d.get("name") for d in listed if isinstance(d, dict)] if isinstance(listed, list) else []
        except (OSError, ValueError):
            names = []
        for k in sorted({*names, *seen}):
            if isinstance(k, str) and re.fullmatch(r"store\d*", k):
                out[k] = Target(k, 0, "store", "store")
        return out

    def scrape(self) -> tuple[Path, dict[str, Target]] | None:
        for name in ("scrape.jsonl", "scrape.jsonl.gz"):
            if (p := self.root / "telemetry" / name).exists():
                return p, self.targets()
        return None

    def scrape_files(self) -> list[Path]:
        return [p for x in ("scrape.jsonl.gz", "scrape.jsonl") if (p := self.root / "telemetry" / x).exists()]

    def servers(self) -> list[dict]:
        """prefill on P, decode<i> on D<i>, the router on P: the kit's servers by its naming rule."""
        nodes = self.nodes()
        out = [{"name": "prefill", "role": "prefill", "node": nodes[0].host, "kind": "server"}]
        out += [{"name": f"decode{n.role[1:]}", "role": "decode", "node": n.host, "kind": "server"}
                for n in nodes if n.role.startswith("D")]
        return out + [{"name": "router", "role": "router", "node": nodes[0].host, "kind": "router"}]

    def _log_path(self, server: str) -> Path | None:
        if server in self._LOGS:
            return self.root.joinpath(*self._LOGS[server])
        m = re.fullmatch(r"decode(\d+)", server)
        return self.root / f"d{m.group(1)}" / "server.log" if m else None

    def log(self, server: str, point: str | None = None) -> LogSlice | None:
        """prefill / decode<i> / router: the run's whole log (a kit keeps one per server, not per point)."""
        p = self._log_path(server)
        return LogSlice(p, self.start().timestamp()) if p is not None and p.exists() else None

    def launch(self, name: str) -> dict | None:
        """prefill / decode<i> / router: the kit's env.txt, {"argv": the ARGS line split, "env": {NAME: value}}."""
        p = self._log_path(name)
        try:
            text = (p.parent / "env.txt").read_text(errors="replace") if p is not None else None
        except OSError:
            return None
        if text is None:
            return None
        lines = text.splitlines()[1:]  # the first is the kit's header: ROLE=<role> host=.. start=..
        env = {m.group(1): m.group(2) for ln in lines if (m := _ENV_LINE.match(ln))}
        args = next((ln[5:] for ln in lines if ln.startswith("ARGS ")), None)
        return {"source": str((p.parent / "env.txt").relative_to(self.root)), "env": env,
                "argv": args.split() if args is not None else None}

    def collector_dirs(self) -> list[tuple[Node, Path]]:
        """Per node its sysprof/<host> (or <short>) dir; the one holding procs.jsonl first."""
        out = []
        for n in self.nodes():
            dirs = [d for x in (n.host, n.short) if (d := self.root / "sysprof" / x).is_dir()]
            d = next((d for d in dirs if (d / "procs.jsonl").exists()), dirs[0] if dirs else None)
            if d is not None:
                out.append((n, d))
        return out

    def spans_dirs(self) -> list[tuple[Node, Path]]:
        return [(n, d / "spans") for n, d in self.collector_dirs() if (d / "spans").is_dir()]

    def clock_offsets(self) -> dict[str, float]:
        return {}  # a kit run records none

    def server_of(self, node: Node) -> str | None:
        return "prefill" if node.role == "P" else f"decode{node.role[1:]}" if node.role.startswith("D") else None

    def scrape_host(self) -> str | None:
        return None

    def load_host(self) -> str | None:
        return None

    def coverage(self, point: str | None = None) -> dict[str, str]:
        """What the kit run dir alone decides (the importer adds each scraped target and engine family)."""
        d = self.aiperf_dir(point) if point else None
        out = {}
        if point:
            out["records"] = ("present" if d is not None and (d / "profile_export.jsonl").exists()
                              else f"not measured: no AIPerf records for point {point}")
        if not self.scrape_files():
            for t in self.targets():
                out[f"scrape {t}"] = f"not measured: no /metrics scrape of {t} (scraper not run)"
        for n in self.nodes():
            out[f"node telemetry {n.host}"] = ("present" if self.telemetry(n.host, "sched")
                                               else f"not recorded: no node sampler on {n.host}")
        for s in self.servers():
            out[f"log {s['name']}"] = ("present" if self.log(s["name"]) else
                                       f"not measured: no log for {s['name']} (not readable)")
        return out

    # -- kit-only inputs --------------------------------------------------------------------------
    def client_start(self, point: str) -> float | None:
        """The client's start (points/<P>/client.txt start=, UTC)."""
        try:
            g = _CLIENT_START.search((self.root / "points" / point / "client.txt").read_text())
        except OSError:
            return None
        return dt.datetime.fromisoformat(g.group(1)).replace(tzinfo=dt.UTC).timestamp() if g else None

    def probe_dir(self, point: str) -> Path:
        """The CPU-layout probe's dir (threads-*.csv, layout.jsonl)."""
        return self.root / "points" / point / "cpu"



class SkillRun:
    """The skill's run directory (run.json, RUN_SCHEMA) as a RunSource. The run.json keys it reads:

      created_utc        the run's start, ISO UTC
      hosts[]            name, exec, clock.start / clock.end: {offset_us, uncertainty_us} (clock_offset rows)
      nodes[]            name, host, tag (P | D<i> | S<i> | R), gpus (PCI ids or ROCR UUIDs), gpu_source, spans_dir
      servers[]          name, role (prefill | decode | standalone), node, url, snapshot, log {kind: path | log_exec |
                         fd1 | pipe | socket, path}; router and services[] the same (no role)
      load               node, host: where AIPerf runs (its clock stamps the records and the AIPerf log)
      observers[]        kind (scraper | node-sampler | collector), host, node
      record.austin      the austin binary ('' when stacks are not recorded)
      atom.interactivity.root   the servers' ATOM tree, named when interactivity.py is absent (why: its cause)

    A launch snapshot (``launch/<name>.json``): argv (the full command line), env (filtered, redacted), env_partial
    (true: env holds some variables only, so an unset one is not known unset), log_clock {gmtoff: tm_gmtoff under the
    server's TZ, source}, gpus, gpu_source, title_prefix. Inputs: the servers' ATOM ``interactivity.py`` at
    ``inputs/atom/interactivity.py``."""

    schema = "skill"

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "run.json").read_text())
        if self.manifest.get("schema") != RUN_SCHEMA:
            raise ValueError(f"{self.root / 'run.json'}: schema {self.manifest.get('schema')!r}, not {RUN_SCHEMA}")
        self._points: dict[str, dict] = {}
        self._offsets: dict[str, float] | None = None

    @staticmethod
    def detect(root: str | Path) -> bool:
        return (Path(root) / "run.json").exists()

    def start(self) -> float:
        """The run's start, epoch s (created_utc)."""
        x = self.manifest.get("created_utc") or ""
        return dt.datetime.fromisoformat(x.replace("Z", "+00:00")).timestamp()

    # -- nodes and servers ------------------------------------------------------------------------
    def _node_rows(self) -> list[dict]:
        def key(ix: tuple[int, dict]):
            tag = ix[1].get("tag") or ""
            return _TAG_ORDER.get(tag[:1], 4), int(tag[1:]) if tag[1:].isdigit() else 0, ix[0]

        return [d for _, d in sorted(enumerate(self.manifest.get("nodes") or []), key=key)]

    def nodes(self) -> list[Node]:
        """run.json nodes: P, D<i> in order, S<i>, R, then the rest; fresh objects each call."""
        return [Node(i, d["host"], d.get("tag") or f"N{i}", name=d["name"], gpus=tuple(d.get("gpus") or ()),
                     gpu_source=d.get("gpu_source") or "") for i, d in enumerate(self._node_rows())]

    def host_of(self, node: str | None) -> str | None:
        return next((d["host"] for d in self.manifest.get("nodes") or [] if d.get("name") == node), None)

    def servers(self) -> list[dict]:
        """The servers, the router and the services run.json names, each with its kind (server | router |
        service)."""
        out = [{**s, "kind": "server"} for s in self.manifest.get("servers") or []]
        if r := self.manifest.get("router"):
            out.append({**r, "kind": "router", "name": r.get("name") or "router", "role": "router"})
        return out + [{**s, "kind": "service"} for s in self.manifest.get("services") or []]

    def server(self, name: str) -> dict | None:
        """A server, the router or a service by name, else by role alias: prefill (the server on node P), decode<i>
        (on D<i>), standalone<i> (on S<i>), router."""
        rows = self.servers()
        if s := next((x for x in rows if x.get("name") == name), None):
            return s
        if name == "router":
            return next((x for x in rows if x["kind"] == "router"), None)
        m = re.fullmatch(r"(prefill|decode|standalone)(\d*)", name)
        if not m:
            return None
        tag = {"prefill": "P", "decode": "D", "standalone": "S"}[m[1]] + (m[2] if m[1] != "prefill" else "")
        node = next((d.get("name") for d in self.manifest.get("nodes") or [] if d.get("tag") == tag), None)
        return next((x for x in rows if x["kind"] == "server" and node and x.get("node") == node), None)

    def server_of(self, node: Node) -> str | None:
        return next((s["name"] for s in self.servers() if s["kind"] == "server" and s.get("node") == node.name), None)

    # -- points --------------------------------------------------------------------------------------
    def point(self, point: str) -> dict:
        """points/<P>/sysprof-point.json; computed by pointsum (not written) when the harness wrote none."""
        if point not in self._points:
            p = self.root / "points" / point / "sysprof-point.json"
            if p.exists():
                self._points[point] = json.loads(p.read_text())
            else:
                from hostview import pointsum

                self._points[point] = pointsum.summarize(self, point)
        return self._points[point]

    def window(self, point: str) -> tuple[float, float]:
        """window_ns (the AIPerf host's clock) on the reference clock; the profiling phase's range when the point
        has no successful record. ValueError without either."""
        pj = self.point(point)
        w = pj.get("window_ns") or (pj.get("phase_ns") or {}).get("profiling")
        if not w:
            raise ValueError(f"point {point}: no window ({pj.get('records_status') or 'no AIPerf records'})")
        sh = self.shift(self.load_host())
        return w[0] / 1e9 - sh, w[1] / 1e9 - sh

    def point_args(self, point: str) -> dict:
        """The 'profiling window' slice args: sysprof-point.json's measured fields (absent ones left out, their
        status beside them) and the events flattened (events_<name>)."""
        pj = self.point(point)
        args: dict = {"topo": pj.get("topo") or "", "source": "sysprof-point.json"}
        if w := pj.get("window_ns"):
            args["window_ns"] = f"{w[0]}-{w[1]}"
        for k in ("conc", "conc_source", "records_status", "window_source", "tok_s", "tok_s_source",
                  "aiperf_total_tok_s", "gpus", "gpus_source", "tok_s_gpu", "tpot_p90_ms", "ttft_p50_s", "ttft_p90_s",
                  "req_s", "completed", "errors", "cancelled", "cancelled_source", "status", "events_status"):
            if pj.get(k) is not None:
                args[k] = pj[k]
        for k, n in (pj.get("events") or {}).items():
            args[f"events_{k}"] = n
        if pj.get("events") is not None:
            args["events_outside_window"] = pj.get("events_outside_window") or 0
            args["transfer_sub_failures"] = sum((pj.get("transfer_sub_failures") or {}).values())
        return args

    def aiperf_dir(self, point: str) -> Path | None:
        d = self.root / "points" / point / "aiperf"
        return d if d.is_dir() else None

    # -- streams ---------------------------------------------------------------------------------------
    def telemetry(self, host: str, kind: str) -> Path | None:
        p = self.root / "telemetry" / f"{kind}-{host}.csv"
        return p if p.exists() else None

    def targets_json(self) -> dict[str, dict]:
        """telemetry/targets.json as {name: entry}; {} without it."""
        try:
            tj = json.loads((self.root / "telemetry" / "targets.json").read_text())
        except (OSError, ValueError):
            return {}
        if isinstance(tj, list):
            tj = {d.get("name"): d for d in tj if isinstance(d, dict)}
        return {k: v for k, v in tj.items() if k and isinstance(v, dict)} if isinstance(tj, dict) else {}

    def targets(self, seen: Iterable[str] = ()) -> dict[str, Target]:
        """targets.json's targets on their nodes (idx -1: a node run.json does not name); the role from the node's
        tag when the entry gives none. A scraped name it does not list maps to nothing (``seen`` is not read)."""
        nodes = {n.name: n for n in self.nodes()}
        by_tag = {"P": "prefill", "D": "decode", "S": "standalone", "R": "router"}
        out = {}
        for name, d in self.targets_json().items():
            n = nodes.get(d.get("node"))
            role = d.get("role") or (by_tag.get(n.role[:1], "") if n else "")
            kind = d.get("kind") or "atom"
            role = "router" if kind == "router" else role
            out[name] = Target(name, n.idx if n else -1, kind, role, d.get("url") or "")
        return out

    def scrape(self) -> tuple[Path, dict[str, Target]] | None:
        for name in ("scrape.jsonl.gz", "scrape.jsonl"):
            if (p := self.root / "telemetry" / name).exists():
                return p, self.targets()
        return None

    def scrape_files(self) -> list[Path]:
        """scrape.jsonl.gz (gzip members of the stopped scrapers) then scrape.jsonl (a scraper killed before its
        gzip, after a resume): both hold records."""
        return [p for x in ("scrape.jsonl.gz", "scrape.jsonl") if (p := self.root / "telemetry" / x).exists()]

    def launch(self, name: str) -> dict | None:
        """launch/<name>.json: argv (the full command line), env (filtered, redacted), log clock, GPUs."""
        s = self.server(name)
        if s is None:
            return None
        p = self.root / (s.get("snapshot") or f"launch/{s['name']}.json")
        try:
            d = json.loads(p.read_text())
        except (OSError, ValueError):
            return None
        return {**d, "source": str(p.relative_to(self.root)) if p.is_relative_to(self.root) else str(p)}

    def _log_ref(self, name: str, point: str | None) -> float:
        """Where a log's first stamp goes: the slice's start time, else the point's first phase start, else the run's
        start."""
        if point is None:
            return self.start()
        pj = self._points.get(point)
        p = self.root / "points" / point / "sysprof-point.json"
        if pj is None and p.exists():
            pj = self.point(point)
        t0 = ((pj or {}).get("log_slices") or {}).get(name, {}).get("t0")
        if t0:
            return float(t0)
        if d := self.aiperf_dir(point):
            from hostview.aiperf import AiperfDir

            if ranges := AiperfDir(d).phase_ranges():
                return min(a for a, _ in ranges.values()) / 1e9 - self.shift(self.load_host())
        return self.start()

    def log(self, server: str, point: str | None = None, ref: float | None = None) -> LogSlice | None:
        """The server's log over the point (points/<P>/logs/<name>.log), else its whole log (logs/<name>.log), on
        its clock: gmtoff from its launch snapshot's log_clock, its host's offset; None without a file. A whole log
        is dated from the run's start (its first line can be hours before the point), a slice from ``ref``."""
        s = self.server(server)
        if s is None:
            return None
        name = s["name"]
        paths = ([self.root / "points" / point / "logs" / f"{name}.log"] if point else []) + [
            self.root / "logs" / f"{name}.log"]
        p = next((x for x in paths if x.is_file()), None)
        if p is None:
            return None
        snap = self.launch(name) or {}
        clock = snap.get("log_clock") or s.get("log_clock") or {}
        if "gmtoff" in clock:
            gmtoff = int(clock["gmtoff"])
            zone = f"UTC{gmtoff / 3600:+g} h ({clock.get('source') or 'launch snapshot'})"
        else:
            gmtoff, zone = 0, "UTC assumed (no log clock in the launch snapshot)"
        whole = p == paths[-1]
        start = self.start() if whole else ref if ref is not None else self._log_ref(name, point)
        return LogSlice(p, start, gmtoff, self.shift(self.host_of(s.get("node"))), log_format(p, snap.get("env")), zone)

    def log_reason(self, server: str, point: str | None = None) -> str | None:
        """Why the server has no parsed log (M-LOG's cause); None when it has one."""
        s = self.server(server)
        log = self.log(server, point) if s else None
        if log is not None:
            return "ATOM_LOG_MORE format" if log.fmt == LOG_MORE else None
        loc = (s or {}).get("log") or {}
        kind = loc.get("kind") if isinstance(loc, dict) else None
        if kind in ("pipe", "socket"):
            return f"stdout is a {kind}"
        return "not readable" if kind in ("path", "log_exec", "fd1") else "path not given"

    def collector_dirs(self) -> list[tuple[Node, Path]]:
        return [(n, d) for n in self.nodes() if (d := self.root / "sysprof" / n.name).is_dir()]

    def probe_dir(self, point: str) -> Path:
        """A converted kit run's CPU-layout probe (convert-kit links points/<P>/cpu: the producer's role registry
        when its node has no collector); absent in a run the harness recorded."""
        return self.root / "points" / point / "cpu"

    def spans_dirs(self) -> list[tuple[Node, Path]]:
        """Per node the drain files' dir: its collector dir's spans/ (launch mode), else the servers' own spans dir
        (attach mode, run.json nodes[].spans_dir)."""
        rows = {d["name"]: d for d in self.manifest.get("nodes") or []}
        out = []
        for n in self.nodes():
            own = self.root / "sysprof" / n.name / "spans"
            other = Path(rows[n.name]["spans_dir"]) if rows.get(n.name, {}).get("spans_dir") else None
            d = own if own.is_dir() else other if other is not None and other.is_dir() else None
            if d is not None:
                out.append((n, d))
        return out

    # -- clocks ------------------------------------------------------------------------------------------
    def clock_table(self) -> dict[str, dict]:
        """host -> {start_us, end_us, uncertainty_us, offset_s (applied: the mean), drift_us}, for hosts with an
        offset."""
        out = {}
        for h in self.manifest.get("hosts") or []:
            c = h.get("clock") or {}
            rows = [c[k] for k in ("start", "end") if isinstance(c.get(k), dict) and c[k].get("offset_us") is not None]
            if not rows:
                continue
            us = [float(r["offset_us"]) for r in rows]
            out[h["name"]] = {"start_us": us[0], "end_us": us[-1], "drift_us": us[-1] - us[0],
                              "uncertainty_us": max(float(r.get("uncertainty_us") or 0.0) for r in rows),
                              "offset_s": sum(us) / len(us) / 1e6}
        return out

    def clock_offsets(self) -> dict[str, float]:
        if self._offsets is None:
            self._offsets = {h: c["offset_s"] for h, c in self.clock_table().items()}
        return self._offsets

    def shift(self, host: str | None) -> float:
        return self.clock_offsets().get(host, 0.0) if host else 0.0

    def load_host(self) -> str | None:
        load = self.manifest.get("load") or {}
        return load.get("host") or self.host_of(load.get("node"))

    def scrape_host(self) -> str | None:
        obs = next((o for o in self.manifest.get("observers") or [] if o.get("kind") == "scraper"), None)
        return (obs or {}).get("host") or self.host_of((obs or {}).get("node")) or self.load_host()

    # -- coverage ------------------------------------------------------------------------------------------
    def coverage(self, point: str | None = None) -> dict[str, str]:
        """'<family> <scope>' -> 'present' or its status text (section 4's vocabulary), for the inputs the run dir
        alone decides; the importer adds what needs its reads (GPU sets, target rounds, engine families)."""
        out: dict[str, str] = {}
        if point:  # the point record's status: warm-up records alone are none
            st, d = self.point(point).get("records_status"), self.aiperf_dir(point)
            out["records"] = st or ("present" if d is not None and (d / "profile_export.jsonl").exists()
                                    else f"not measured: no AIPerf records for point {point}")
        if self.scrape() is None:
            names = self.targets_json() or [s["name"] for s in self.servers() if s["kind"] != "service"]
            for t in names:
                out[f"scrape {t}"] = f"not measured: no /metrics scrape of {t} (scraper not run)"
        elif not self.targets_json():
            out["scrape targets"] = "not measured: no /metrics scrape targets (telemetry/targets.json absent)"
        hosts = dict.fromkeys(n.host for n in self.nodes())
        for h in hosts:
            if self.telemetry(h, "sched") is None:
                out[f"node telemetry {h}"] = f"not recorded: no node sampler on {h}"
                continue
            try:
                ns = json.loads((self.root / "telemetry" / f"sampler-{h}.json").read_text()).get("pid_ns")
            except (OSError, ValueError, AttributeError):
                ns = None
            out[f"node telemetry {h}"] = ("present" if ns != "container" else f"present (in-container sampler on {h}: "
                                          "KFD processes unnamed (host pids); router/client run queue not visible)")
        armed = self._armed_nodes()
        collected = {n.name for n, d in self.collector_dirs() if (d / "procs.jsonl").exists()}
        for s in self.servers():
            if s["kind"] == "service":
                continue
            r = self.log_reason(s["name"], point)
            out[f"log {s['name']}"] = "present" if r is None else f"not measured: no log for {s['name']} ({r})"
            if s["kind"] == "server":
                snap = self.launch(s["name"]) or {}
                env = None if snap.get("env_partial") else snap.get("env")  # a converted kit's env.txt: some only
                hooked = env.get("ATOM_SYSPROF_SPANS") == "1" if env is not None else s.get("node") in armed
                # hooked, but its node's collector saw no drain file: nothing recorded
                silent = hooked and s.get("node") in collected and s.get("node") not in armed
                out[f"hook {s['name']}"] = (
                    f"not measured: {s['name']} launched with the sysprof hook env, but no process of node {s['node']} "
                    "opened a drain file (no catalog target ran: a server Python below 3.12, or a build the catalog "
                    "does not match)" if silent else "present" if hooked else
                    f"not measured: {s['name']} not launched with the sysprof hook env")
        austin = (self.manifest.get("record") or {}).get("austin")
        for n, d in self.collector_dirs():
            try:
                off = json.loads((d / "collector.json").read_text()).get("sched", {}).get("austin_disabled")
            except (OSError, ValueError, AttributeError):
                off = None
            why = "austin not configured" if not austin else f"austin failed: {off}" if off else None
            out[f"stacks {n.name}"] = "present" if why is None else f"not measured: no stack samples ({why})"
        ia = (self.manifest.get("atom") or {}).get("interactivity") or {}
        have = (self.root / "inputs" / "atom" / "interactivity.py").is_file()
        why = ia.get("why") or "non-checkout install"
        out["interactivity"] = ("present" if have else "not measured: interactivity.py not found in "
                                f"{ia.get('root') or 'the servers ATOM tree'} ({why}); "
                                "AIPerf total_token_throughput shown instead")
        return out

    def _armed_nodes(self) -> set[str]:
        """Nodes whose collector found an armed process (it samples only those: a drain file in procs.jsonl)."""
        out = set()
        for n, d in self.collector_dirs():
            try:
                text = (d / "procs.jsonl").read_text()
            except OSError:
                continue
            if '"drain"' in text:
                out.add(n.name)
        return out


def open_run(root: str | Path) -> SkillRun | KitRun:
    """The run dir's source: SkillRun when it has run.json, KitRun when it has sweep.json."""
    if SkillRun.detect(root):
        return SkillRun(root)
    if KitRun.detect(root):
        return KitRun(root)
    raise ValueError(f"{root}: neither run.json (a sysprof run) nor sweep.json (a kit run)")

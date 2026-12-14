# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The recorder, ``python -m hostview record <run_dir> --spec S [--aiperf-dir D] --confirm``: one recording of the
user's servers over one AIPerf profiling phase, under ``<run_dir>/host``. Stdlib only: it imports neither perfetto nor
ATOM, and never starts, restarts or signals a server or AIPerf.

Right after the consent the runtime goes into ``host/runtime`` on every place, so every agent command runs that copy;
then the pre-check (a refused row stops the run before any observer; the servers found on a node no [[server]] row
names join the recording), host facts and the clocks, the node sampler and
the scraper, the servers' launch snapshots. On the AIPerf log's profiling-start line the collectors start; once the
phase completes they stop, then the observers, the clocks are taken again, the server logs are cut to the phase and
each place's files are packed back. Every remote step goes through the place's exec prefixes and
runtime/atom_sysprof_agent.py (transport.Where).

``host/`` holds run.json (what runsrc.SkillRun reads), state.json, record.log, spec.toml, runtime/, agent/,
hosts/<host>.json, launch/<server>.json, logs/<server>.log, nodes/<node>/ (the collectors'), telemetry/, aiperf/ (the
phase's AIPerf dir) and inputs/atom/ (the servers' interactivity.py).

Also here: ``plan`` (what a recording starts, from the spec alone), the pre-check ``check`` and the analysis
dependency rows ``hostview init`` prints.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from hostview import clocks
from hostview.aiperf import LOG
from hostview.harness import spec as specmod
from hostview.harness.transport import RUNTIME, AgentError, Where
from hostview.runsrc import PHASE, RUN_SCHEMA


class Stop(Exception):
    """An orderly end of the recording before its phase, with its reason."""


class Terminated(BaseException):
    """SIGTERM to the recorder (``hostview stop``): tear down, then exit."""


def utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str) + "\n")
    os.replace(tmp, path)


def read_json(path: Path) -> dict | None:
    try:
        d = json.loads(Path(path).read_text())
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def proc_start(pid: int) -> int | None:
    """The start time (clock ticks) of a local process, None when it is gone."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
        f = text[text.rfind(")") + 2:].split()
        return int(f[19]) if f[0] not in ("Z", "X") else None
    except (OSError, IndexError, ValueError):
        return None


@contextlib.contextmanager
def signals_held():
    """SIGTERM and SIGINT ignored for the block (a teardown runs to its end), then the handlers as they were."""
    old = {s: signal.signal(s, signal.SIG_IGN) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield
    finally:
        for s, h in old.items():
            signal.signal(s, signal.SIG_DFL if h is None else h)


def node_tags(spec: dict) -> dict[str, str]:
    """Node name -> tag from the server roles (P, D<i>, S<i>; R a router-only node; N<i> any other)."""
    tags: dict[str, str] = {}
    n = {"decode": 0, "standalone": 0}
    for s in spec["servers"]:
        if s["role"] == "prefill":
            tag = "P"
        else:
            tag = ("D" if s["role"] == "decode" else "S") + str(n[s["role"]])
            n[s["role"]] += 1
        tags.setdefault(s["node"], tag)
    for i, nd in enumerate(x["name"] for x in spec["nodes"]):
        if nd not in tags:
            tags[nd] = "R" if spec["router"] and spec["router"]["node"] == nd else f"N{i}"
    return tags


class Watch:
    """The AIPerf log as the recorder reads it: ``aiperf/logs/aiperf.log``'s dated phase lines say when the profiling
    phase starts and completes."""

    def __init__(self):
        self.started: float | None = None  # recorder time the profiling-start line was seen
        self.completed: dict | None = None  # the profiling-complete line's counts
        self.completed_at: float | None = None

    def feed(self, now: float, text: str) -> None:
        for line in text.splitlines():
            p = LOG.parse(line)
            ev = LOG.phase_event(p[3]) if p else None
            if not ev or "profiling" not in (ev[0], ev[1]):
                continue
            if ev[2] == "started" and self.started is None:
                self.started = now
            elif ev[2] == "complete" and self.completed is None:
                done = LOG.phase_done(p[3])
                self.completed, self.completed_at = (done[0] if done else {}), now


class Driver:
    """One recording: its places, manifest, phase and teardown; ``root`` is ``<run_dir>/host``."""

    def __init__(self, spec: dict, root: Path, spec_path: str | None = None, out=None):
        self.spec, self.root = spec, Path(root)
        self.out = out or sys.stdout
        self.run_id = self.root.parent.name
        self.shared = spec["run"]["shared_fs"]
        self.spec_path = spec_path
        hosts = {h["name"]: h for h in spec["hosts"]}
        self.hosts = {h["name"]: Where(h["name"], h["exec"], h["python"], f"{h['run_dir']}/host", h.get("procfs"),
                                       h.get("sysfs")) for h in spec["hosts"]}
        self.nodes = {n["name"]: Where(n["name"], [*hosts[n["host"]]["exec"], *n["exec"]], n["python"],
                                       f"{n['run_dir']}/host", n.get("procfs"), n.get("sysfs")) for n in spec["nodes"]}
        self.host_of = {n["name"]: n["host"] for n in spec["nodes"]}
        self.m: dict = read_json(self.root / "run.json") or {}
        self.started_collect: dict[str, bool] = {}  # node -> a collector this driver started and has not stopped
        self.collecting = False  # the collectors run over the phase
        self.marks: dict | None = None  # each server log's offset at the phase's wait: where its slice starts
        self.growth_s = 10.0  # the pre-check's wait on the spans dirs' growth

    # -- bookkeeping ----------------------------------------------------------------------------------------------
    def say(self, msg: str) -> None:
        line = f"[{utcnow()}] {msg}"
        print(line, file=self.out, flush=True)
        with contextlib.suppress(OSError), open(self.root / "record.log", "a") as f:
            f.write(line + "\n")

    def save(self) -> None:
        write_json(self.root / "run.json", self.m)

    def state(self, phase: str, **kw) -> None:
        """state.json, whole each time: a key of an earlier phase never stands for this one."""
        write_json(self.root / "state.json", {
            "driver_pid": os.getpid(), "driver_start": proc_start(os.getpid()), "hostname": socket.gethostname(),
            "phase": phase, "heartbeat": round(time.time(), 3), **kw})

    def intrusion(self, kind: str, what: str, start: float, end: float | None = None) -> None:
        self.m.setdefault("intrusions", []).append({"kind": kind, "start_us": round(start * 1e6),
                                                    "end_us": round((end or time.time()) * 1e6), "what": what})

    def note(self, msg: str) -> None:
        self.say(msg)
        self.m.setdefault("notes", []).append(msg)

    def where(self, node: str) -> Where:
        return self.nodes[node]

    def load_where(self) -> Where:
        return self.nodes[self.spec["load"]["node"]]

    # -- creation -------------------------------------------------------------------------------------------------
    def create(self, confirm: str, authority: str) -> None:
        """<run_dir>/host, the spec copy and run.json (status 'starting')."""
        self.root.mkdir(parents=True, exist_ok=False)
        for d in ("logs", "hosts"):  # launch/<server>.json: snapshots() makes its dir
            (self.root / d).mkdir()
        (self.root / "spec.toml").write_text(specmod.dump(self.spec))
        s = self.spec
        tags = node_tags(s)
        self.m = {
            "schema": RUN_SCHEMA, "run": self.run_id, "mode": "observe", "created_utc": utcnow(),
            "spec_path": self.spec_path, "cwd": os.getcwd(),
            "skill_sha": skill_sha(), "source_digest": source_digest(), "status": "starting",
            "atom": {"servers": {}, "interactivity": {"root": None, "present": False}},
            "aiperf": {"argv": s["load"]["aiperf"], "version": None},
            "hosts": [{"name": h["name"], "exec": h["exec"], "run_dir": h["run_dir"], "clock": {}} for h in s["hosts"]],
            "nodes": [{"name": n["name"], "host": n["host"], "tag": tags[n["name"]], "exec": n["exec"],
                       "run_dir": n["run_dir"], "spans_dir": None, "gpus": [], "gpu_source": "unidentified"}
                      for n in s["nodes"]],
            "servers": [server_record(x) for x in s["servers"]],
            "router": router_record(s["router"]) if s["router"] else None,
            "services": [{"name": x["name"], "node": x["node"], "url": x.get("url"), "metrics": x.get("metrics"),
                          "kind": x.get("kind"), "snapshot": None, "log": None} for x in s["services"]],
            "load": {"node": s["load"]["node"], "host": self.host_of[s["load"]["node"]], "url": s["load"]["url"]},
            "record": {k: s["record"][k] for k in ("austin", "roles", "rates", "node_telemetry", "scrape", "cut",
                                                   "title_prefix")},
            "gate": {"confirm": confirm, "authority": authority},
            "intrusions": [], "observers": [], "teardown": {}, "notes": [], "shared_fs": self.shared,
        }
        self.save()

    # -- setup ----------------------------------------------------------------------------------------------------
    def places(self) -> list[Where]:
        """Every distinct place (hosts, then nodes): where the runtime must be visible."""
        out, seen = [], set()
        for w in [*self.hosts.values(), *self.nodes.values()]:
            key = (tuple(w.prefix), w.run_dir)
            if key not in seen:
                seen.add(key)
                out.append(w)
        return out

    def runtime(self) -> None:
        """One frozen copy of the runtime for the recording: host/runtime (shared FS), else installed per place."""
        files = sorted(p for p in RUNTIME.glob("*.py"))
        t0 = time.time()
        dst = self.root / "runtime"
        dst.mkdir(exist_ok=True)
        for p in files:
            if not (dst / p.name).exists():
                shutil.copy2(p, dst / p.name)
        if self.shared:
            for w in self.places():
                try:
                    w.call("status", timeout=120)
                except AgentError as e:
                    raise Stop(f"{w.label} does not see the run dir {w.run_dir} ({e}); without a shared file "
                               "system set [run] shared_fs = false") from None
        else:
            for w in self.places():
                if not w.local or Path(w.run_dir).resolve() != self.root.resolve():
                    w.install([dst / p.name for p in files])
        self.intrusion("install", f"the runtime into <run_dir>/host/runtime for {len(self.places())} places"
                       + (" (one copy on the shared file system)" if self.shared else ""), t0)
        self.m["runtime_ready"] = True

    def facts_and_clocks(self, when: str) -> None:
        """Host facts (at the start) and each host's clock offset at ``when``; at the end, a host whose two offsets
        moved apart gets its warning."""
        for h in self.m["hosts"]:
            w = self.hosts[h["name"]]
            if when == "start":
                w.call("host-facts", {"name": h["name"], "out": f"{w.run_dir}/hosts/{h['name']}.json"})
            try:
                row = w.clock()
            except AgentError as e:
                row = {"host": h["name"], "offset_us": None, "error": str(e)}
            h["clock"][when] = row
            if row.get("warning"):
                self.note(row["warning"])
        if when == "end":
            for c in clocks.table(self.m["hosts"]).values():
                if c.get("warning"):
                    self.note(c["warning"])
        self.save()

    def observers(self) -> None:
        """The node sampler per host (or per node in container mode) and the scraper on the load node."""
        rec, t0 = self.spec["record"], time.time()
        nt = rec["node_telemetry"]
        if nt != "off":
            places = ([(h, self.hosts[h]) for h in self.hosts] if nt == "host" else
                      [(self.host_of[n], self.nodes[n]) for n in self.nodes])
            for host, w in places:
                r = self._observer(w, {"host": host, "node_sampler": True, "no_gpuclk": not rec["gpuclk"],
                                       "title_prefix": rec["title_prefix"], "watch": rec["watch"] or None})
                self.m["observers"].append({"kind": "node-sampler", "host": host, "where": w.label,
                                            "pid": (r.get("started") or {}).get("node", {}).get("pid"),
                                            "start": round(time.time(), 3), "ok": r.get("ok", True),
                                            **({"error": r["error"]} if r.get("error") else {})})
        if rec["scrape"]:
            targets = self.targets()
            if targets:
                w = self.load_where()
                r = self._observer(w, {"host": "scrape", "scrape": True, "target": targets,
                                       "interval": rec["scrape_interval_s"], "mooncake": rec["mooncake"]})
                self.m["observers"].append({"kind": "scraper", "host": self.host_of[self.spec["load"]["node"]],
                                            "node": self.spec["load"]["node"], "targets": len(targets),
                                            "pid": (r.get("started") or {}).get("scrape", {}).get("pid"),
                                            "start": round(time.time(), 3), "ok": r.get("ok", True),
                                            **({"error": r["error"]} if r.get("error") else {})})
        self.intrusion("collection", self.collection(), t0)  # its end and spans: once the observers stop
        self.save()

    def collection(self) -> str:
        """What the collection intrusion names: the hosts, the observers and collectors, and whether spans were on (a
        server whose launch snapshot shows the hook armed)."""
        rec = self.spec["record"]
        what = [x for x, on in (("node sampler", rec["node_telemetry"] != "off"), ("/metrics scraper", rec["scrape"]))
                if on]
        aus = sorted(n for n, note in (self.m.get("austin") or {}).items() if note is None)  # the agent started it
        what.append(f"collectors on {', '.join(sorted({s['node'] for s in self.m['servers']}))} over the profiling "
                    "phase" + (f" with austin on {', '.join(aus)}" if aus else ""))
        armed = [s["name"] for s in self.m["servers"] if self._armed(s)]
        return (f"hosts {', '.join(self.hosts)}: {'; '.join(what)}; spans "
                + (f"on ({', '.join(armed)})" if armed else "off"))

    def _armed(self, server: dict) -> bool:
        """The server's launch snapshot shows the hook armed (span mode)."""
        return bool(server.get("snapshot") and ((read_json(self.root / server["snapshot"]) or {}).get("hook") or {})
                    .get("armed"))

    def _observer(self, w: Where, opts: dict) -> dict:
        st = w.call("status", check=False)
        label = opts["host"]
        kind = "node" if opts.get("node_sampler") else "scrape"
        if any(r.get("what") == kind and r.get("name") == label and r.get("alive") for r in st.get("processes", [])):
            return {"ok": True, "started": {}, "note": "already running"}
        r = w.call("observers-start", opts, check=False)
        if not r.get("ok", True):
            self.note(f"{w.label}: observer {kind} did not start: {r.get('error')}")
        return r

    def targets(self) -> list[str]:
        """The scraper's targets: each server's url + /metrics, the router's metrics URL, mooncake services."""
        out = []
        for s in self.m["servers"]:
            if s.get("metrics"):
                out.append(f"{s['name']}={s['metrics']},kind=atom,node={s['node']},host={self.host_of[s['node']]},"
                           f"role={s['role']}")
        r = self.m.get("router")
        if r and r.get("metrics"):
            out.append(f"router={r['metrics']},kind=router,node={r['node']},host={self.host_of[r['node']]},role=router")
        for x in self.m["services"]:
            if x.get("metrics"):
                out.append(f"{x['name']}={x['metrics']},kind={x.get('kind') or 'atom'},node={x['node']},"
                           f"host={self.host_of[x['node']]},role={x.get('kind') or 'service'}")
        return out

    # -- snapshots ------------------------------------------------------------------------------------------------
    def bind(self) -> dict[str, dict]:
        """Each server and the router's process, found by its URL port among each node's discovered processes."""
        want = {s["name"]: (s["node"], specmod.port_of(s["url"])) for s in self.m["servers"] if s.get("url")}
        r = self.m.get("router")
        if r and r.get("url"):
            want["router"] = (r["node"], specmod.port_of(r["url"]))
        found: dict[str, dict] = {}
        disc = {}
        for node in {nd for nd, _ in want.values()}:
            try:
                disc[node] = self.where(node).call("discover", {"title_prefix": self.spec["record"]["title_prefix"]})
            except AgentError as e:
                self.note(f"discover on {node}: {e}")
                disc[node] = {}
        for name, (node, port) in want.items():
            d = disc.get(node) or {}
            rows = d.get("routers", []) if name == "router" else d.get("servers", [])
            hit = next((x for x in rows if x.get("port") == port), None) or next(
                (x for x in rows if port in (x.get("listening") or [])), None)
            if hit:
                found[name] = {**hit, "pid_ns": d.get("pid_ns")}
        self.m["pids"] = {k: v["pid"] for k, v in found.items()}
        for name in sorted(set(want) - set(found)):
            node, port = want[name]
            self.note(f"{name}: no process listening on port {port} found on node {node}: no launch snapshot")
        self.save()
        return found

    def snapshots(self) -> None:
        """launch/<name>.json per server and the router (argv, filtered env, log clock, GPUs), atom-root, logs."""
        found = self.bind()
        why: dict[str, str] = {}  # per server: why its ATOM tree (interactivity.py) was not read
        for row in [*self.m["servers"], *([self.m["router"]] if self.m.get("router") else []), *self.m["services"]]:
            name, node = row["name"], row["node"]
            w = self.where(node)
            spec_row = self._spec_row(name)
            pid = (found.get(name) or {}).get("pid")
            snap = None
            why[name] = f"no process on port {specmod.port_of(row.get('url'))} of node {node}"
            if pid:
                try:
                    snap = w.call("snapshot", {"pid": pid, "name": name})
                except AgentError as e:
                    self.note(f"snapshot of {name}: {e}")
                    why[name] = f"no launch snapshot ({e})"
            row["log"] = self._locator(spec_row, snap)
            if snap is None:
                continue
            why.pop(name)
            lc = snap.get("log_clock") or {}
            rec = {"name": name, "kind": "router" if name == "router" else "server" if row in self.m["servers"]
                   else "service", "node": node, "role": row.get("role"), "argv": snap.get("argv"),
                   "env": snap.get("environ"), "environ_error": snap.get("environ_error"),
                   "log_clock": ({"gmtoff": lc.get("tm_gmtoff"), "zone": lc.get("zone"),
                                  "source": f"TZ={lc['tz']}" if lc.get("tz") is not None else lc.get("source")}
                                 if lc else None),
                   "pid": snap.get("pid"), "pgid": snap.get("pgid"), "start_ticks": snap.get("start_ticks"),
                   "hostname": snap.get("hostname"), "pid_ns": snap.get("pid_ns"), "title_prefix": snap.get(
                       "title_prefix"), "hook": snap.get("hook"), "spans_dir": snap.get("spans_dir"),
                   "log": row["log"], "kv": snap.get("kv"), "parallel": snap.get("parallel"),
                   "gpus": spec_row.get("gpus") or [], "gpu_source": "spec" if spec_row.get("gpus") else None}
            if rec["kind"] == "server":
                try:
                    root = w.call("atom-root", {"pid": pid, "copy_inputs": True}, timeout=180)
                    rec["atom_root"] = {k: root.get(k) for k in ("root", "sha", "python", "python_ok", "interactivity",
                                                                 "defaults", "argv", "why")}
                    self.m["atom"]["servers"][name] = {k: root.get(k) for k in ("root", "sha", "python", "python_ok")}
                    ia = root.get("interactivity") or {}
                    if root.get("root") and not self.m["atom"]["interactivity"].get("root"):
                        self.m["atom"]["interactivity"] = {"root": root["root"], "present": bool(ia.get("present")),
                                                           "sha256": ia.get("sha256"), "from": name}
                    if root.get("python_ok") is False:
                        self.note(f"{name}: Python {root.get('python')} < 3.12: the hook records nothing in it "
                                  "(process sections not measured)")
                    if not root.get("root"):
                        why[name] = f"atom-root: {root.get('why')}"
                except AgentError as e:
                    rec["atom_root"] = {"why": str(e)}
                    self.note(f"atom-root of {name}: {e}")
                    why[name] = f"atom-root: {e}"
                kv = (snap.get("kv") or {}).get("role")
                want = row.get("role")
                if kv and want and specmod.ROLES.get(kv, kv) != want:
                    raise Stop(f"{name}: spec role {want} but its argv says {kv} (--kv-transfer-config): refused, "
                               "node tags drive every P- and D-keyed view")
            row["snapshot"] = f"launch/{name}.json"
            write_json(self.root / row["snapshot"], rec)
        shas = {v.get("sha") for v in self.m["atom"]["servers"].values() if v.get("sha")}
        if len(shas) > 1:
            self.note(f"servers run different ATOM trees: {sorted(shas)}")
        if not self.shared:
            for node in {r["node"] for r in self.m["servers"]}:
                with contextlib.suppress(AgentError):
                    self.where(node).pack(["inputs"], self.root)
        ia = self.m["atom"]["interactivity"]
        ia["present"] = (self.root / "inputs/atom/interactivity.py").is_file()
        ia.pop("why", None)
        if not ia.get("root"):  # SkillRun's interactivity status names this cause
            servers = {x["name"] for x in self.m["servers"]}
            ia["why"] = "; ".join(f"{k}: {v}" for k, v in why.items() if k in servers) or "no server to read it from"
        self._node_sets()
        self.save()

    def _spec_row(self, name: str) -> dict:
        if name == "router":
            return self.spec["router"] or {}
        return next((x for x in [*self.spec["servers"], *self.spec["services"]] if x["name"] == name), {})

    def _locator(self, spec_row, snap) -> dict:
        if spec_row.get("log"):
            return {"kind": "path", "path": spec_row["log"]}
        if spec_row.get("log_exec"):
            return {"kind": "log_exec", "argv": spec_row["log_exec"]}
        lg = (snap or {}).get("log") or {}
        if lg.get("kind") == "file":
            return {"kind": "fd1", "path": lg.get("path"), "pid": snap["pid"]}
        if lg.get("kind") in ("pipe", "socket"):
            return {"kind": lg["kind"]}
        return {"kind": "none", "why": f"stdout is {lg.get('kind') or 'not readable'}" if snap else "no process"}

    def _node_sets(self) -> None:
        """Each node's GPU set: the spec's, else every GPU of a host with one node; else unidentified (M-GPU)."""
        per_host: dict[str, list[str]] = {}
        for n in self.m["nodes"]:
            per_host.setdefault(n["host"], []).append(n["name"])
        for n in self.m["nodes"]:
            spec_gpus = [g for s in self.spec["servers"] if s["node"] == n["name"] for g in s.get("gpus") or []]
            if spec_gpus:
                n["gpus"], n["gpu_source"] = sorted(set(spec_gpus)), "spec"
            elif len(per_host[n["host"]]) == 1:
                n["gpus"], n["gpu_source"] = [], "host-all"
            else:
                n["gpus"], n["gpu_source"] = [], "unidentified"
        for n in self.m["nodes"]:  # the servers' own spans dir (their environ), else the drain fd's dir
            snaps = [read_json(self.root / s["snapshot"]) or {} for s in self.m["servers"] if s["node"] == n["name"]
                     and s.get("snapshot")]
            dirs = [(x.get("spans_dir") or {}).get("path") for x in snaps if (x.get("spans_dir") or {}).get("path")]
            if dirs:
                n["spans_dir"] = dirs[0]
                if len(set(dirs)) > 1:
                    self.note(f"node {n['name']}: servers record spans into {sorted(set(dirs))}: the collector reads "
                              f"{dirs[0]}")

    # -- the phase ------------------------------------------------------------------------------------------------
    def log_rows(self) -> list[dict]:
        return [r for r in [*self.m["servers"], *([self.m["router"]] if self.m.get("router") else [])]
                if (r.get("log") or {}).get("kind") in ("path", "fd1", "log_exec")]

    def log_marks(self) -> dict[str, dict]:
        out = {}
        for r in self.log_rows():
            lg, now = r["log"], time.time()
            if lg["kind"] == "log_exec":
                out[r["name"]] = {"t0": now}
                continue
            opts = {"path": lg["path"]} if lg["kind"] == "path" else {"pid": lg.get("pid"), "fd": 1}
            try:
                out[r["name"]] = {"start": self.where(r["node"]).call("log-offset", opts)["size"], "t0": now}
            except AgentError as e:
                out[r["name"]] = {"error": str(e), "t0": now}
        return out

    def log_slices(self, marks: dict[str, dict]) -> dict[str, dict]:
        """Each server log from its mark to now into logs/<server>.log."""
        out = {}
        for r in self.log_rows():
            mk, lg, now = marks.get(r["name"]) or {}, r["log"], time.time()
            rel = f"logs/{r['name']}.log"
            if lg["kind"] == "log_exec":
                off = clocks.shift(self.m["hosts"], self.host_of[r["node"]])
                t0, t1 = mk.get("t0", now) + off, now + off
                fmt = {"since": str(int(t0)), "until": str(int(t1) + 1),
                       "since_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
                       "until_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t1 + 1))}
                argv = [*self.hosts[self.host_of[r["node"]]].prefix, *[a.format(**fmt) for a in lg["argv"]]]
                (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
                try:  # the user's command, its stdout the slice: a time range, never bytes
                    with open(self.root / rel, "wb") as f:
                        res = subprocess.run(argv, stdout=f, stderr=subprocess.PIPE, timeout=600, check=False)
                    rc, err = res.returncode, res.stderr.decode(errors="replace")[-300:]
                except (OSError, subprocess.TimeoutExpired) as e:
                    rc, err = None, str(e)
                if rc != 0:
                    (self.root / rel).unlink(missing_ok=True)
                out[r["name"]] = {"kind": "log_exec", "t0": mk.get("t0"), "t1": now, "rc": rc,
                                  "range": [fmt["since"], fmt["until"]], **({"error": err} if rc != 0 else {})}
                continue
            if "start" not in mk:
                out[r["name"]] = {"kind": lg["kind"], "error": mk.get("error") or "no start offset"}
                continue
            opts = {"start": mk["start"], "out": rel, **({"path": lg["path"]} if lg["kind"] == "path" else
                                                         {"pid": lg.get("pid"), "fd": 1})}
            try:
                res = self.where(r["node"]).call("log-slice", opts)
                out[r["name"]] = {"kind": lg["kind"], "start": res["start"], "end": res["end"], "t0": mk["t0"],
                                  "t1": now, "bytes": res["bytes"]}
            except AgentError as e:
                out[r["name"]] = {"kind": lg["kind"], "error": str(e), "t0": mk["t0"]}
        return out

    def collectors(self, duration: float) -> None:
        rec = self.spec["record"]
        spans = {s["node"] for s in self.m["servers"] if self._armed(s)}  # else the collector finds them by title
        for n in self.m["nodes"]:
            if not any(s["node"] == n["name"] for s in self.m["servers"]):
                continue
            opts = {"node": n["name"], "duration": duration, "rates": rec["rates"] or None,
                    "austin": rec["austin"] or None, "spans_dir": n.get("spans_dir"),
                    "title_prefix": None if n["name"] in spans else rec["title_prefix"]}
            r = self.where(n["name"]).call("collect-start", opts, check=False)
            self.started_collect[n["name"]] = bool(r.get("pid"))
            if not r.get("ok", True):
                self.note(f"collector on {n['name']} did not start: {r.get('error')}")
            elif r.get("austin"):  # its stacks note; None where it started austin
                self.m.setdefault("austin", {})[n["name"]] = r["austin"].get("text")

    def collectors_stop(self, when: str) -> list[str]:
        """Each collector this driver started, stopped by its node's agent; '<node>: <why>' of each node that did not
        answer (its collector stays listed, so the teardown tries it again)."""
        errs = []
        for node, on in list(self.started_collect.items()):
            if not on:
                continue
            try:
                r = self.where(node).call("collect-stop", {"node": node, "timeout": 60}, check=False, timeout=300)
            except AgentError as e:
                errs.append(f"{node}: {e}")
                self.note(f"{when}: collector on {node} not stopped: {e}")
                continue
            if not r.get("ok", True):
                self.note(f"{when}: collector on {node} did not stop: {r.get('error') or r.get('how')}")
            self.started_collect[node] = False
        return errs

    def phase(self, wait_s: float) -> None:
        """The collectors over the user's AIPerf profiling phase (its log's dated lines); the phase's status, when it
        failed, into run.json's phase record."""
        w, adir = self.load_where(), self.m["phase"]["aiperf_dir"]
        log = f"{adir}/logs/aiperf.log"
        self.say(f"waiting for AIPerf's profiling phase in {log} (run AIPerf with --output-artifact-dir {adir}); up "
                 f"to {wait_s:g} s")
        self.state("observe", aiperf_dir=adir)
        self.marks = self.log_marks()
        watch = Watch()
        off, t_end = 0, time.time() + wait_s
        tail = self.spec["record"]["tail_s"]
        status = None
        while True:
            r = w.call("read-from", {"path": log, "offset": off}, check=False)
            if r.get("next") is not None:
                watch.feed(time.time(), r.get("text", ""))
                off = r["next"]
            if watch.started is not None and not self.collecting:
                self.collecting = True
                self.say("profiling phase started: collectors on")
                self.collectors(wait_s + tail)
            if watch.completed_at is not None and time.time() - watch.completed_at >= tail:
                break
            if time.time() >= t_end:
                status = (f"failed: no profiling phase in {log} within {wait_s:g} s" if watch.started is None
                          else f"failed: the profiling phase did not complete within {wait_s:g} s")
                break
            self.state("observe", aiperf_started=watch.started is not None)
            time.sleep(self.spec["load"]["poll_s"])
        self.collecting = False
        self.collectors_stop("phase")
        export = f"{adir}/profile_export_aiperf.json"
        end = time.time() + 600
        while status is None:  # AIPerf writes its exports after the profiling-complete line
            r = w.call("read-from", {"path": export, "max": 1, "partial": True}, check=False)
            if r.get("exists"):
                break
            if time.time() >= end:
                status = "failed: AIPerf wrote no profile_export_aiperf.json within 600 s"
                break
            time.sleep(self.spec["load"]["poll_s"])
        time.sleep(1.0)
        self.m["phase"]["status"] = status

    def aiperf(self) -> None:
        """host/aiperf: packed back with the load node's files, else copied from the AIPerf dir when it is readable
        here."""
        local, adir = self.root / "aiperf", self.m["phase"]["aiperf_dir"]
        if not local.exists():
            if Path(adir).is_dir():
                shutil.copytree(adir, local)
            else:
                self.m["phase"]["status"] = self.m["phase"]["status"] or (
                    f"failed: {adir} is not readable here: give an --aiperf-dir this host reads, or none to record "
                    "AIPerf into <run_dir>/host/aiperf")
        d = read_json(local / "profile_export_aiperf.json") or {}
        v = d.get("aiperf_version") or (d.get("run_info") or {}).get("aiperf_version")
        if v and not self.m["aiperf"].get("version"):
            self.m["aiperf"]["version"] = v

    def summarize(self) -> str:
        """The phase's status as the summary of what was recorded gives it ('ok' when it holds profiling records)."""
        from hostview import pointsum
        from hostview.runsrc import SkillRun

        self.save()
        try:
            return pointsum.summarize(SkillRun(self.root), PHASE, self.m["phase"])["status"]
        except Exception as e:  # noqa: BLE001 - a summary that fails is a failed phase, said once
            return self.m["phase"]["status"] or f"failed: summary: {type(e).__name__}: {e}"

    # -- teardown -------------------------------------------------------------------------------------------------
    def teardown(self) -> None:
        """Collectors, observers, the end clocks, the log slices, the pack: every step and place runs past one that
        failed; SIGTERM and SIGINT wait."""
        with signals_held():
            self._teardown()

    def _teardown(self) -> None:
        self.state("teardown")
        td = self.m.setdefault("teardown", {})
        td["started"] = utcnow()
        if not self.m.get("runtime_ready"):  # nothing was started on any place
            td["skipped"] = "nothing started (the runtime was never installed)"
            td["ended"] = utcnow()
            self.save()
            return
        steps = [("collectors", self._td_collectors), ("observers", self._td_observers),
                 ("clocks", lambda: self.facts_and_clocks("end")), ("log slices", self._td_logs)]
        if not self.shared:
            steps.append(("pack", self._td_pack))
        for name, fn in steps:
            try:
                fn()
            except Exception as e:  # noqa: BLE001 - every teardown step runs
                self._td_error(f"{name}: {type(e).__name__}: {e}")
        td["ended"] = utcnow()
        self.save()

    def _td_error(self, what: str) -> None:
        self.m["teardown"].setdefault("errors", []).append(what)
        self.say(f"teardown {what}")

    def _td_collectors(self) -> None:
        for n in self.m["nodes"]:
            self.started_collect.setdefault(n["name"], (self.root / "agent" / f"collect-{n['name']}.json").exists()
                                            or not self.shared)
        for e in self.collectors_stop("teardown"):
            self._td_error(f"collectors: {e}")

    def _td_observers(self) -> None:
        td = self.m["teardown"]
        out = {}
        nt = self.spec["record"]["node_telemetry"]
        places = ([(h, self.hosts[h]) for h in self.hosts] if nt == "host" else
                  [(self.host_of[n], self.nodes[n]) for n in self.nodes] if nt == "container" else [])
        if self.spec["record"]["scrape"]:
            places.append(("scrape", self.load_where()))
        for label, w in places:
            try:
                r = w.call("observers-stop", {"host": label, "timeout": 120}, check=False, timeout=400)
                out[f"{label}@{w.label}"] = r.get("observers") or r.get("error")
            except AgentError as e:
                out[f"{label}@{w.label}"] = f"not stopped: {e}"
                self._td_error(f"observers: {label}@{w.label}: {e}")
        td["observers"] = out
        for o in self.m["observers"]:
            o.setdefault("stop", round(time.time(), 3))
        for i in self.m["intrusions"]:  # one collection intrusion: from the observers' start to their stop
            if i["kind"] == "collection":
                i.update(end_us=round(time.time() * 1e6), what=self.collection())

    def _td_logs(self) -> None:
        if self.marks is not None:  # a teardown run from another process has no marks: no slice
            self.m["phase"]["log_slices"] = self.log_slices(self.marks)

    def _td_pack(self) -> None:
        t0, errs = time.time(), []
        places = [(w, ["telemetry", "hosts", "agent"]) for w in self.hosts.values()]
        places += [(w, [f"nodes/{node}", "logs", "agent", "aiperf", "telemetry"]) for node, w in self.nodes.items()]
        for w, subtrees in places:
            try:
                w.pack(subtrees, self.root)
            except AgentError as e:
                errs.append(str(e))
                self._td_error(f"pack: {e}")
        self.m["teardown"]["pack"] = {"s": round(time.time() - t0, 1), **({"errors": errs} if errs else {})}

    # -- analysis -------------------------------------------------------------------------------------------------
    def analyze_after(self) -> None:
        from hostview import analyze

        self.state("analyze")
        res = analyze.analyze(self.root)
        self.say(f"analysis {res.get('status')}")

    def precheck(self) -> None:
        """The read-only pre-check through the installed agents: each row said; the rows it fills join spec.toml and
        run.json, each noted; a refused row stops the run before any observer starts."""
        names, router = {x["name"] for x in self.spec["servers"]}, self.spec["router"]
        rows, seen = check(self.spec, self.hosts, self.nodes, self.growth_s)
        for r in rows:
            self.say(f"pre-check [{ {True: 'ok', False: 'REFUSED', None: 'note'}[r['ok']]}] {r['what']}: {r['text']}")
        new = [x for x in self.spec["servers"] if x["name"] not in names]
        new_router = self.spec["router"] if router is None else None
        if new or new_router:
            (self.root / "spec.toml").write_text(specmod.dump(self.spec))
            self.m["servers"] += [server_record(x) for x in new]
            if new_router:
                self.m["router"] = router_record(new_router)
            tags = node_tags(self.spec)
            for n in self.m["nodes"]:
                n["tag"] = tags[n["name"]]
            for x in [*new, *([new_router] if new_router else [])]:
                also = seen[x["name"]]
                self.note(f"pre-check: {x['name']} found on node {x['node']}, which has no [[server]] row: recorded "
                          f"at {x['url']}" + (f"; node {', '.join(also)} of the same pid namespace saw it too, and "
                                              f"/proc cannot tell which node runs it" if also else ""))
            self.save()
        refused = [f"{r['what']}: {r['text']}" for r in rows if r["ok"] is False]
        if refused:
            raise Stop("pre-check refused: " + "; ".join(refused))

    # -- the whole run --------------------------------------------------------------------------------------------
    def setup(self) -> None:
        self.state("setup")
        self.runtime()
        self.precheck()
        self.facts_and_clocks("start")
        self.observers()
        self.snapshots()

    def record(self, aiperf_dir: str | None, wait_s: float, growth_s: float = 10.0) -> int:
        """The whole recording; it returns once the phase completed (or the run stopped) and the pack is done."""
        old = signal.signal(signal.SIGTERM, _terminate)
        self.m["status"], rc = "running", 0
        self.m["phase"] = {"aiperf_dir": aiperf_dir or f"{self.load_where().run_dir}/aiperf", "status": None}
        self.growth_s = growth_s
        self.save()
        try:
            self.setup()
            self.phase(wait_s)
        except Stop as e:
            self.note(f"stopped: {e}")
            rc, self.m["status"] = 1, "stopped"
        except Terminated:
            rc, self.m["status"] = 143, "terminated"
        except KeyboardInterrupt:
            rc, self.m["status"] = 130, "terminated"
        except Exception as e:  # noqa: BLE001
            rc, self.m["status"] = 1, "failed"
            self.note(f"driver error: {type(e).__name__}: {e}")
        finally:
            with signals_held():  # the status first: a driver killed in its teardown leaves it to down
                self.save()
                self.teardown()
            signal.signal(signal.SIGTERM, old)
        if self.marks is not None:  # the phase was waited for
            self.aiperf()
        if rc == 0:
            self.m["status"] = "done" if self.summarize() == "ok" else "stopped"
        self.save()
        if self.spec["run"]["analyze"] != "off" and rc not in (130, 143):
            self.analyze_after()
        self.state("done")
        return rc


def server_record(x: dict) -> dict:
    """A spec [[server]] row's run.json record."""
    return {"name": x["name"], "role": x["role"], "node": x["node"], "url": x["url"], "snapshot": None, "log": None,
            "metrics": x["url"].rstrip("/") + "/metrics"}


def router_record(r: dict) -> dict:
    """The spec [router] row's run.json record."""
    return {"name": "router", "node": r["node"], "url": r.get("url"), "metrics": r.get("metrics"), "snapshot": None,
            "log": None}


def _terminate(signum, frame):
    raise Terminated()


def skill_sha() -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(RUNTIME.parent), "rev-parse", "HEAD"], capture_output=True, text=True,
                           timeout=10, check=False)
        return r.stdout.strip() or None if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def source_digest() -> str:
    from hostview import source_digest as digest

    return digest()


def driver_alive(root: Path) -> dict | None:
    """The recorder of ``root`` (<run_dir>/host) when it still runs on this host (pid and start time match), else
    None."""
    st = read_json(Path(root) / "state.json") or {}
    pid = st.get("driver_pid")
    if not pid or st.get("hostname") != socket.gethostname():
        return None
    return st if proc_start(pid) == st.get("driver_start") and st.get("phase") != "done" else None


# -- plan, pre-check, analysis rows ------------------------------------------------------------------------------
def discover(spec: dict, nodes: dict[str, Where]) -> tuple[dict[str, dict], dict[str, str], dict[str, dict]]:
    """Each server's (and the router's) discovered process by its URL port; errors per node; per node, the servers
    and routers found there that no row names (a process a row names through another node of the same pid namespace
    is named). A process several nodes of one pid namespace see goes to one node only, since the shared /proc cannot
    tell which runs it: the first node without a [[server]] row, else the first node; its ``seen_from`` lists the
    other nodes that saw it."""
    out, errs, disc, named, listed = {}, {}, {}, set(), {}
    for n, w in nodes.items():
        try:
            disc[n] = w.call("discover", {"title_prefix": spec["record"]["title_prefix"]}, timeout=120)
        except (AgentError, ValueError) as e:
            errs[n] = str(e)
    rows = [(s["name"], s["node"], s.get("url")) for s in spec["servers"]]
    if spec["router"]:
        rows.append(("router", spec["router"]["node"], spec["router"].get("url")))
    for name, node, url in rows:
        port = specmod.port_of(url)
        d = disc.get(node) or {}
        cands = d.get("routers", []) if name == "router" else d.get("servers", [])
        hit = next((x for x in cands if x.get("port") == port), None) or next(
            (x for x in cands if port in (x.get("listening") or [])), None)
        if hit:
            out[name] = {**hit, "pid_ns": d.get("pid_ns")}
            named.add((d.get("hostname"), d.get("pid_ns_inode"), hit.get("pid")))
    unnamed: dict[str, dict] = {}
    written = {x["node"] for x in spec["servers"]}
    for n in sorted(disc, key=lambda n: n in written):  # nodes without a [[server]] row first, in spec order
        d = disc[n]
        unnamed[n] = {"servers": [], "routers": []}
        for k, procs in unnamed[n].items():
            for x in d.get(k, []):
                key = (d.get("hostname"), d.get("pid_ns_inode"), x.get("pid"))
                if key in listed:  # a process seen from several nodes of one pid namespace is listed once
                    listed[key]["seen_from"].append(n)
                elif key not in named:
                    listed[key] = {**x, "pid_ns": d.get("pid_ns"), "seen_from": []}
                    procs.append(listed[key])
    return out, errs, unnamed


def draft_rows(found: dict, node: str, addr: str, taken: set[str]) -> tuple[list[dict], list[dict]]:
    """The [[server]] rows and the [router] rows of the processes in one node's ``discover`` answer: the role from the
    argv's kv role, the URL at ``addr``, ``log`` when stdout is a file; each server name is new to ``taken``, which
    gains it."""
    servers = []
    for s in found.get("servers", []):
        role = specmod.ROLES.get((s.get("kv") or {}).get("role") or "", "standalone")
        name, i = (role if role == "prefill" else f"{role}0"), 1
        while name in taken:
            name, i = f"{role}{i}", i + 1
        taken.add(name)
        row = {"name": name, "role": role, "node": node, "url": f"http://{addr}:{s.get('port')}"}
        if (s.get("log") or {}).get("kind") == "file":
            row["log"] = s["log"]["path"]
        servers.append(row)
    routers = [{"node": node, "url": f"http://{addr}:{r['port']}",
                "metrics": f"http://{addr}:{r['prometheus_port']}/metrics"} for r in found.get("routers", [])]
    return servers, routers


def fill(s: dict, found: dict[str, dict], unnamed: dict[str, dict]) -> tuple[list[dict], dict[str, list[str]]]:
    """The servers and routers no row names. On a node with no [[server]] row each server, and the first router when
    the spec has no [router], joins ``s`` and ``found`` as a written row; every other one is a note row giving its
    drafted row. The URL host is 127.0.0.1 on a host with no exec prefix, else the host's name. Also returns, per
    written row's name, the other nodes that saw its process."""
    rows, taken, seen = [], {x["name"] for x in [*s["servers"], *s["services"]]}, {}
    written, prefix = {x["node"] for x in s["servers"]}, {h["name"]: h["exec"] for h in s["hosts"]}
    for nd in s["nodes"]:
        n, u = nd["name"], unnamed.get(nd["name"]) or {}
        servers, routers = draft_rows(u, n, nd["host"] if prefix[nd["host"]] else "127.0.0.1", taken)
        for row, proc in zip(servers, u.get("servers", [])):
            if n not in written:
                s["servers"].append(row)
                found[row["name"]], seen[row["name"]] = proc, proc["seen_from"]
            else:
                rows.append(_row(f"{row['name']} not recorded", None, f"found on node {n}, whose [[server]] rows do "
                                 f"not name it: to record it add the [[server]] row {json.dumps(row)}"))
        for row, proc in zip(routers, u.get("routers", [])):
            if n not in written and s["router"] is None:
                s["router"], seen["router"] = {"name": "router", **row}, proc["seen_from"]
            else:
                rows.append(_row(f"router on {n} not recorded", None, f"no row names it: to record it give the "
                                 f"[router] row {json.dumps(row)}"))
    return rows, seen


def plan(s: dict) -> dict:
    """What `hostview record` will do: processes, intrusions, installs."""
    ld, rec = s["load"], s["record"]
    bare = [n["name"] for n in s["nodes"] if n["name"] not in {x["node"] for x in s["servers"]}]
    more = (f"; also each server{'' if s['router'] else ' and router'} the pre-check finds on node "
            f"{', '.join(bare)}" if bare else "")
    procs = []
    if rec["node_telemetry"] != "off":
        where = [x["name"] for x in s["hosts" if rec["node_telemetry"] == "host" else "nodes"]]
        procs += [f"node sampler on {w} (runtime/atom_sysprof_node.py, 1 s, nice 19)" for w in where]
    if rec["scrape"]:
        n = len(s["servers"]) + bool(s["router"] and s["router"].get("metrics"))
        procs.append(f"/metrics scraper on node {ld['node']}: {n} targets every {rec['scrape_interval_s']:g} s{more}")
    austin = f"SCHED_IDLE; austin {'at ' + rec['austin'] if rec['austin'] else 'off'}"
    procs += [f"collector on node {n} ({austin})" for n in sorted({x["node"] for x in s["servers"]})]
    procs += [f"collector on node {n} once the pre-check finds a server there ({austin})" for n in bare]
    intr = ["observers: node sampler (/proc, /sys reads), /metrics scraper (HTTP GET), collectors (SCHED_IDLE)"]
    if rec["austin"]:
        intr.append(f"austin ptrace sampling of armed processes at {rec['rates']}")
    places = len(s["hosts"]) + len(s["nodes"])
    installs = (["runtime/*.py copied into <run_dir>/host/runtime (one hook version for the recording)"]
                if s["run"]["shared_fs"] else
                [f"runtime/*.py installed into <run_dir>/host/runtime on {places} places (no shared FS)"])
    return {"processes": procs, "intrusions": intr, "installs": installs,
            "gate": {"confirm": s["gate"]["confirm"], "authority": s["gate"]["authority"]}}


def render(p: dict) -> str:
    out = ["starts:"]
    out += [f"  - {x}" for x in p["processes"]]
    out += ["", "intrusions:"] + [f"  - {x}" for x in p["intrusions"]]
    out += ["", "installs:"] + [f"  - {x}" for x in p["installs"]]
    g = p["gate"]
    out.append("")
    if g["confirm"] == "given":
        out.append(f"gate: confirmed by the task: {g['authority']}")
    else:
        out.append("gate: not confirmed. Show this plan, ask, then: hostview record <run_dir> --spec <spec> --confirm")
    return "\n".join(out)


def _row(what: str, ok, text: str) -> dict:
    return {"what": what, "ok": ok, "text": text}


def hook_refusal(name: str, path_error: str) -> str:
    """The refusal of a server whose hook env does not load the hook (the agent's hook_state ``path_error``); the
    pre-check and 'hostview env --check' say it alike."""
    return (f"refused: {name} has the hook env but not the hook: {path_error}; relaunch it with 'hostview env''s "
            "PYTHONPATH applied after every other change to PYTHONPATH")


def check(s: dict, hosts: dict[str, Where], nodes: dict[str, Where],
          growth_s: float = 10.0) -> tuple[list[dict], dict[str, list[str]]]:
    """The read-only pre-check of a resolved spec through the installed agents; a row's ok is True, False (refused:
    the run cannot go on) or None (a note, said why). The servers and router ``fill`` adds to ``s`` are checked as
    written rows; with the rows it returns ``fill``'s other nodes per added row. The spans dir's growth over
    ``growth_s`` s sizes the run's disk need."""
    rec, ld = s["record"], s["load"]
    rows: list[dict] = []
    for n, w in nodes.items():
        try:
            d = w.call("disk", {"path": w.run_dir}, timeout=120)
            rows.append(_row(f"run dir from {n}", bool(d.get("writable")),
                             f"{w.run_dir}: {'writable' if d.get('writable') else 'not writable'}, "
                             f"{d.get('free_gib')} GiB free"))
        except (AgentError, ValueError) as e:
            rows.append(_row(f"run dir from {n}", False, f"{n} not reachable: {e}"))
    found, errs, unnamed = discover(s, nodes)
    for n, e in errs.items():
        rows.append(_row(f"discover {n}", None, e))
    filled, seen = fill(s, found, unnamed)
    rows += filled
    for x in s["servers"]:
        name = x["name"]
        f = found.get(name)
        if not f:
            rows.append(_row(f"{name} process", None, f"no process on port {specmod.port_of(x.get('url'))} on node "
                             f"{x['node']}"))
            continue
        kv = (f.get("kv") or {}).get("role")
        ok = kv is None or specmod.ROLES.get(kv, kv) == x["role"]
        rows.append(_row(f"{name} role", ok, f"spec {x['role']}, argv {kv}" + ("" if ok else
                         ": refused (node tags drive every P- and D-keyed view)")))
        par, ids = f.get("parallel") or {}, x.get("gpus") or []
        text = (f"{par.get('gpus')} (tp {par.get('tp')} x pp {par.get('pp')} x dp {par.get('dp')}"
                f"{', dp attention' if par.get('dp_attention') else ''}; running process argv); "
                f"{ids or 'unidentified (the host GPUs)'}")
        if ids and par.get("gpus") and len(ids) != par["gpus"]:
            text += f"; spec gpus lists {len(ids)}, the argv gives {par['gpus']}"
        rows.append(_row(f"{name} GPUs", True if par.get("gpus") else None, text))
        hook = f.get("hook") or {}
        if hook.get("path_error"):  # the hook env without the hook: the run would lose its process sections unsaid
            rows.append(_row(f"{name} hook", False, hook_refusal(name, hook["path_error"])))
        elif hook.get("armed") is None and hook.get("runtime_dir"):  # another sitecustomize first: it may chain
            rows.append(_row(f"{name} hook", None, f"hook may not load on {name} (relaunch with the runtime dir first, "
                             f"or continue) [{hook.get('why')}]"))
        else:
            rows.append(_row(f"{name} hook", True if hook.get("armed") else None,
                             "armed" if hook.get("armed") else f"hook not armed on {name}: process sections not "
                             f"measured (relaunch with 'hostview env' or continue) [{hook.get('why')}]"))
        try:
            ar = nodes[x["node"]].call("atom-root", {"pid": f["pid"]}, timeout=180)
            rows.append(_row(f"{name} Python", True if ar.get("python_ok") else None, f"Python {ar.get('python')} "
                             + ("(>= 3.12)" if ar.get("python_ok") else "< 3.12: the hook records nothing in it")))
            ia = ar.get("interactivity") or {}
            rows.append(_row(f"{name} atom-root", None if not ar.get("root") else True,
                             f"{ar.get('root')} sha {ar.get('sha')}; interactivity.py "
                             f"{'present' if ia.get('present') else 'absent: AIPerf total_token_throughput instead'}"))
        except (AgentError, ValueError) as e:
            rows.append(_row(f"{name} atom-root", None, f"not read: {e}"))
        if x.get("log"):
            try:
                nodes[x["node"]].call("log-offset", {"path": x["log"]})
                rows.append(_row(f"{name} log", True, x["log"]))
            except (AgentError, ValueError) as e:
                rows.append(_row(f"{name} log", None, f"{x['log']}: {e}"))
        elif x.get("log_exec"):
            rows.append(_row(f"{name} log", None, f"log_exec {' '.join(x['log_exec'])}: run after the phase"))
        else:
            lg = f.get("log") or {}
            rows.append(_row(f"{name} log", True if lg.get("kind") == "file" else None,
                             f"fd 1 -> {lg.get('path')}" if lg.get("kind") == "file" else
                             f"not measured: no log for {name} (stdout is a {lg.get('kind')}: give log or log_exec)"))
    total = sum((f.get("parallel") or {}).get("gpus") or 0 for f in found.values())
    rows.append(_row("GPUs", True if total else None, f"{total} in all"))
    for n in sorted({x["node"] for x in s["servers"]}):  # the run's need from the spans dir's growth
        spans = next((p for x in s["servers"] if x["node"] == n and (p := ((found.get(x["name"]) or {}).get(
            "spans_dir") or {}).get("path"))), None) or s["run"]["spans_root"]
        path, grow = (spans, growth_s) if spans else (nodes[n].run_dir, 0.0)  # no spans dir: its free space alone
        try:
            d = nodes[n].call("disk", {"path": path, "growth_s": grow}, timeout=120 + grow)
        except (AgentError, ValueError) as e:
            rows.append(_row(f"disk {n}", None, f"{path}: not measured ({e})"))
            continue
        rate = d.get("growth_bytes_per_s")
        need = None if rate is None else round(rate * ld["duration_s"] / 2**30, 2)
        fits = None if need is None else need < (d.get("free_gib") or 0)
        rows.append(_row(f"disk {n}", True if fits else None, f"{path}: {d.get('free_gib')} GiB free; spans growth "
                         + ("not measured" if rate is None else f"{rate} B/s, this run needs about {need} GiB")
                         + f"; hours to full {d.get('hours_to_full') if d.get('hours_to_full') is not None else 'n/a'}"))
    if rec["austin"]:
        for n in sorted({x["node"] for x in s["servers"]}):
            on = [found[x["name"]] for x in s["servers"] if x["node"] == n and x["name"] in found]
            armed = [f["pid"] for f in on if (f.get("hook") or {}).get("armed")]
            pid = (armed or [f["pid"] for f in on] or [None])[0]
            try:
                c = nodes[n].call("caps", {"austin": rec["austin"], "pid": pid})
                a = c.get("austin") or {}
                if c.get("austin_spans_only") and not armed:  # its collector finds the servers by title, no austin
                    rows.append(_row(f"austin on {n}", None, "off: no armed server on the node, austin runs in span "
                                     "mode only"))
                else:
                    rows.append(_row(f"austin on {n}", True if c.get("ptrace_ok") and a.get("ok") else None,
                                     f"{a.get('version') or a.get('error')}; ptrace {c.get('why')}"))
            except (AgentError, ValueError) as e:
                rows.append(_row(f"austin on {n}", None, str(e)))
    for h, w in hosts.items():
        try:
            f = w.call("host-facts", {"name": h}, timeout=120)
            py = tuple(int(x) for x in str(f.get("python", "0")).split(".")[:2])
            why = ("the agent and node sampler run" if py >= (3, 10) else
                   "below 3.10: set [[host]] python or node_telemetry = 'container'")
            rows.append(_row(f"host {h} Python", py >= (3, 10), f"{f.get('python')} ({f.get('python_exe')}): {why}"))
            g = f.get("gpus") or []
            rows.append(_row(f"GPU telemetry {h}", True if g else None,
                             f"{len(g)} GPUs readable: " + ", ".join(x["pci"] for x in g) if g else
                             "not measured: no GPU found (sysfs drm and KFD topology)"))
        except (AgentError, ValueError) as e:
            rows.append(_row(f"host {h} Python", False, f"{h} not reachable: {e}"))
    return rows, seen


def analysis_rows() -> list[dict]:
    out = []
    have = importlib.util.find_spec("perfetto") is not None
    out.append(_row("analysis: perfetto", have, "importable" if have else "perfetto 0.59.1 not importable: offer "
                    "'pip install --target <cache>/perfetto/0.59.1 perfetto==0.59.1' and install after consent"))
    tp = os.environ.get("ATOM_SYSPROF_TP_BIN") or ""
    ok = bool(tp) and os.access(tp, os.X_OK)
    out.append(_row("analysis: trace_processor", ok, tp if ok else "ATOM_SYSPROF_TP_BIN not set: the perfetto package "
                    "would download trace_processor_shell (SHA-pinned) after consent"))
    return out

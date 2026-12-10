# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The profile driver: one run directory (the run.json contract SkillRun reads), its observers, its points and its
teardown. Stdlib only: it imports neither perfetto nor ATOM, and runs ATOM only in launch mode, by the user's argv.

Modes. observe: the user runs the servers and AIPerf; the driver starts the observers and, on the AIPerf log's
profiling-start line, the collectors. attach: the servers already run (with ``profile env``'s hook env, or without:
those sections are 'not measured'); the driver adds AIPerf per point and the stop rules, and never starts, restarts
or signals a server. launch: the driver starts the user's launch commands with the hook env and the run marker
(ATOM_SYSPROF_RUN=<run>), waits until each is ready, runs the attach sequence and tears down.

Every remote step goes through the place's exec prefixes and runtime/atom_sysprof_agent.py (transport.Where).
"""

from __future__ import annotations

import calendar
import contextlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from hostview.harness import load as loadmod
from hostview.harness import rules
from hostview.harness import spec as specmod
from hostview.harness.transport import RUNTIME, AgentError, Where, run_user
from hostview.runsrc import RUN_SCHEMA

SWEEP_SCHEMA = "atom.sysprof.sweep/1"
DONE = ("done", "stopped")  # a run whose sweep ended; resume runs nothing more
DRIVER_ENDS = ("terminated", "interrupted", "driver error")  # sweep stops a resume goes on from
STOP_ORDER = ("router", "decode", "prefill", "standalone", "launcher", "service")  # services started first, stop last


class Stop(Exception):
    """An orderly end of the run before or between points, with its reason."""


class Terminated(BaseException):
    """SIGTERM to the driver (``profile down``, a unit stop): tear down, then exit."""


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
        nodes = [s["node"], *[p["node"] for p in s.get("part", []) if p.get("node") != s["node"]]]
        if s["role"] == "prefill":
            tag = "P"
        else:
            tag = ("D" if s["role"] == "decode" else "S") + str(n[s["role"]])
            n[s["role"]] += 1
        for nd in nodes:
            tags.setdefault(nd, tag)
    for i, nd in enumerate(x["name"] for x in spec["nodes"]):
        if nd not in tags:
            tags[nd] = "R" if spec["router"] and spec["router"]["node"] == nd else f"N{i}"
    return tags


class Driver:
    """One run: its places, manifest, points and teardown."""

    def __init__(self, spec: dict, root: Path, spec_path: str | None = None, out=None):
        self.spec, self.root = spec, Path(root)
        self.out = out or sys.stdout
        self.run_id = self.root.name
        self.mode = spec["run"]["mode"]
        self.shared = spec["run"]["shared_fs"]
        self.spec_path = spec_path
        hosts = {h["name"]: h for h in spec["hosts"]}
        self.hosts = {h["name"]: Where(h["name"], h["exec"], h["python"], h["run_dir"], h.get("procfs"), h.get("sysfs"))
                      for h in spec["hosts"]}
        self.nodes = {n["name"]: Where(n["name"], [*hosts[n["host"]]["exec"], *n["exec"]], n["python"], n["run_dir"],
                                       n.get("procfs"), n.get("sysfs")) for n in spec["nodes"]}
        self.host_of = {n["name"]: n["host"] for n in spec["nodes"]}
        self.m: dict = read_json(self.root / "run.json") or {}
        self.sweep: dict = read_json(self.root / "sweep.json") or {}
        self.started_collect: dict[str, bool] = {}  # node -> a collector this driver started and has not stopped
        self.collecting: str | None = None  # the point whose collectors run

    # -- bookkeeping ----------------------------------------------------------------------------------------------
    def say(self, msg: str) -> None:
        line = f"[{utcnow()}] {msg}"
        print(line, file=self.out, flush=True)
        with contextlib.suppress(OSError), open(self.root / "driver.log", "a") as f:
            f.write(line + "\n")

    def save(self) -> None:
        write_json(self.root / "run.json", self.m)

    def state(self, phase: str, point: str | None = None, **kw) -> None:
        """state.json, whole each time: a key of an earlier point never stands for this one."""
        write_json(self.root / "state.json", {
            "driver_pid": os.getpid(), "driver_start": proc_start(os.getpid()), "hostname": socket.gethostname(),
            "phase": phase, "point": point, "heartbeat": round(time.time(), 3), **kw})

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
        """The run dir, the redacted spec copy and run.json (status 'starting')."""
        self.root.mkdir(parents=True, exist_ok=False)
        for d in ("points", "launch", "logs", "hosts", "artifacts"):
            (self.root / d).mkdir()
        (self.root / "spec.toml").write_text(specmod.dump(specmod.redacted(self.spec)))
        s = self.spec
        tags = node_tags(s)
        self.m = {
            "schema": RUN_SCHEMA, "run": self.run_id, "mode": self.mode, "created_utc": utcnow(),
            "utc": self.root.name.removeprefix("sysprof-"), "spec_path": self.spec_path, "cwd": os.getcwd(),
            "skill_sha": skill_sha(), "source_digest": source_digest(), "status": "starting",
            "atom": {"servers": {}, "interactivity": {"root": None, "present": False}},
            "aiperf": {"argv": s["load"]["aiperf"], "version": None},
            "hosts": [{"name": h["name"], "exec": h["exec"], "run_dir": h["run_dir"], "clock": {}} for h in s["hosts"]],
            "nodes": [{"name": n["name"], "host": n["host"], "tag": tags[n["name"]], "exec": n["exec"],
                       "run_dir": n["run_dir"], "spans_dir": None, "gpus": [], "gpu_source": "unidentified"}
                      for n in s["nodes"]],
            "servers": [{"name": x["name"], "role": x["role"], "node": x["node"], "url": x.get("url") or next(
                (p["url"] for p in x.get("part", []) if p.get("url")), None), "snapshot": None, "log": None,
                "metrics": (x.get("url") or "").rstrip("/") + "/metrics" if x.get("url") else None}
                for x in s["servers"]],
            "router": ({"name": "router", "node": s["router"]["node"], "url": s["router"].get("url"),
                        "metrics": s["router"].get("metrics"), "snapshot": None, "log": None}
                       if s["router"] else None),
            "services": [{"name": x["name"], "node": x["node"], "url": x.get("url"), "metrics": x.get("metrics"),
                          "kind": x.get("kind"), "snapshot": None, "log": None} for x in s["services"]],
            "launchers": [{"name": x["name"], "node": x["node"]} for x in s["launchers"]],
            "load": {"node": s["load"]["node"], "host": self.host_of[s["load"]["node"]], "url": s["load"]["url"]},
            "record": {k: s["record"][k] for k in ("austin", "roles", "rates", "node_telemetry", "scrape", "cut",
                                                   "title_prefix")},
            "analysis_memory": s["run"]["analysis_memory"],
            "gate": {"confirm": confirm, "authority": authority, "acquire": None, "checks": [], "release": None},
            "intrusions": [], "observers": [], "teardown": {}, "notes": [],
            "throughput_source": None, "shared_fs": self.shared,
        }
        self.save()
        self.sweep = {"schema": SWEEP_SCHEMA, "run": self.run_id, "concurrency": s["sweep"]["concurrency"],
                      "throughput_source": None, "rows": [], "stop": None, "best": None, "notes": []}
        write_json(self.root / "sweep.json", self.sweep)

    # -- setup ----------------------------------------------------------------------------------------------------
    def gate(self, which: str, note: str | None = None) -> dict | None:
        argv = self.spec["gate"][which]
        if not argv:
            return None
        r = run_user(argv, extra=[note] if note is not None else None)
        self.say(f"gate.{which}: exit {r['rc']}")
        return r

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
        """One frozen copy of the runtime for the run: <run>/runtime (shared FS), else installed per place."""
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
            self.m["runtime_ready"] = True
            return
        for w in self.places():
            if not w.local or Path(w.run_dir).resolve() != self.root.resolve():
                w.install([dst / p.name for p in files if p.name != "atom_sysprof_agent.py"])
        self.intrusion("install", f"sysprof runtime into <run_dir>/runtime on {len(self.places())} places", t0)
        self.m["runtime_ready"] = True

    def facts_and_clocks(self, when: str) -> None:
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
        self.intrusion("collection", "node sampler, /metrics scraper", t0)
        self.save()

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

    # -- launch mode ----------------------------------------------------------------------------------------------
    def launch_all(self) -> None:
        s, rec = self.spec, self.spec["record"]
        t0 = time.time()
        for x in s["services"]:
            if x.get("launch"):
                self._launch(x["name"], x["node"], x["launch"], x["env"], x.get("cwd"), hook=False)
                if x.get("url"):
                    self._ready(x["name"], x["node"], x["url"], "health", x, gpus=None, vram=False)
        for x in s["launchers"]:
            self._launch(x["name"], x["node"], x["launch"], x["env"], x.get("cwd"), hook=True)
        for x in s["servers"]:
            parts = x.get("part") or ([{"node": x["node"], "launch": x["launch"], "env": {}, "url": x.get("url"),
                                        "cwd": x.get("cwd")}] if x.get("launch") else [])
            for i, p in enumerate(parts):
                name = x["name"] if i == 0 else f"{x['name']}.part{i}"
                self._launch(name, p["node"], p["launch"], {**x["env"], **p.get("env", {})}, p.get("cwd") or x.get(
                    "cwd"), hook=True)
        if s["launchers"]:
            self.bind(wait_s=max(x["ready_timeout_s"] for x in s["launchers"]))
        for x in s["servers"]:
            api = next((p for p in x.get("part", []) if p.get("url")), None)
            node = api["node"] if api else x["node"]
            name = x["name"] if not api else (x["name"] if x["part"].index(api) == 0 else
                                              f"{x['name']}.part{x['part'].index(api)}")
            self._ready(name, node, x.get("url") or api["url"], x["ready"], x, gpus=x.get("gpus") or None)
        if s["router"] and s["router"].get("launch"):
            r = s["router"]
            self._launch("router", r["node"], r["launch"], r["env"], r.get("cwd"), hook=False)
            if r.get("url"):
                self._ready("router", r["node"], r["url"], "health", r, gpus=None, vram=False)
        self.intrusion("launch", f"{len(s['servers'])} servers with the sysprof hook env (roles "
                       f"{rec['roles'] or 'all'})", t0)
        smoke = self.load_where().call("ready", {"url": s["load"]["url"], "mode": "completion", "timeout": 600,
                                                 "poll": 2}, check=False)
        self.m["smoke"] = {k: smoke.get(k) for k in ("ready", "reason", "model", "text", "last")}
        self.save()
        if not smoke.get("ready"):
            raise Stop(f"smoke completion through {s['load']['url']} failed: {smoke.get('reason')} {smoke.get('last')}")

    def _launch(self, name: str, node: str, argv: list[str], env: dict, cwd: str | None, hook: bool) -> dict:
        rec = self.spec["record"]
        w = self.where(node)
        opts = {"name": name, "run_id": self.run_id, "argv": argv, "env": env, "cwd": cwd, "hook": hook,
                "node": node if hook else None, "roles": rec["roles"] or None, "settle": 1.0}
        r = w.call("launch", opts, check=False)
        self.m.setdefault("launched", []).append({"name": name, "node": node, "pid": r.get("pid"),
                                                  "pgid": r.get("pgid"), "log": r.get("log"), "hook": hook,
                                                  "ok": r.get("ok", True)})
        self.save()
        self.say(f"launch {name} on {node}: pid {r.get('pid')}" + ("" if r.get("ok", True) else f": {r.get('error')}"))
        if not r.get("ok", True):
            raise Stop(f"launch {name}: {r.get('error')}")
        return r

    def _ready(self, name: str, node: str, url: str, mode: str, x: dict, gpus, vram: bool = True) -> None:
        launched = any(lr["name"] == name for lr in self.m.get("launched", []))
        pid = None if launched else (self.m.get("pids") or {}).get(name)
        opts = {"name": name if launched else None, "pid": pid, "url": url, "mode": mode, "gpus": gpus,
                "log": None if launched else x.get("log"),  # a launcher's server: the spec's log for the fatal scan
                "timeout": x.get("ready_timeout_s", 3600.0), "poll": x.get("ready_poll_s", 5.0),
                **({} if vram else {"no_vram_check": True})}  # a router or service holds no VRAM
        r = self.where(node).call("ready", opts, check=False, timeout=opts["timeout"] + 120)
        self.m.setdefault("ready", {})[name] = {k: r.get(k) for k in ("ready", "reason", "after_s", "model", "line",
                                                                      "status", "log_tail", "error")}
        self.save()
        if not r.get("ready"):
            raise Stop(f"{name} not ready: {r.get('reason') or r.get('error')} {r.get('line') or r.get('last') or ''}")
        self.say(f"{name} ready ({r.get('reason')}, {r.get('after_s')} s)")

    # -- snapshots ------------------------------------------------------------------------------------------------
    def bind(self, wait_s: float = 0.0) -> dict[str, dict]:
        """Each server and the router's process, found by its URL port among each node's discovered processes."""
        want = {s["name"]: (s["node"], specmod.port_of(s["url"])) for s in self.m["servers"] if s.get("url")}
        r = self.m.get("router")
        if r and r.get("url"):
            want["router"] = (r["node"], specmod.port_of(r["url"]))
        end = time.monotonic() + wait_s
        while True:
            found: dict[str, dict] = {}
            disc = {}
            for node in {nd for nd, _ in want.values()}:
                try:
                    disc[node] = self.where(node).call("discover",
                                                       {"title_prefix": self.spec["record"]["title_prefix"]})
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
            if len(found) == len(want) or time.monotonic() >= end:
                break
            time.sleep(2)
        self.m["pids"] = {k: v["pid"] for k, v in found.items()}
        self.m["weight_cache_seen"] = sorted({json.dumps(c) for d in disc.values() for c in (d or {}).get(
            "weight_cache", [])})
        for name in sorted(set(want) - set(found)):
            node, port = want[name]
            self.note(f"{name}: no process listening on port {port} found on node {node}: no launch snapshot")
        self._found = found
        self.save()
        return found

    def snapshots(self) -> None:
        """launch/<name>.json per server and the router (argv, filtered env, log clock, GPUs), atom-root, logs."""
        found = getattr(self, "_found", None) or self.bind()
        launched = {lr["name"]: lr for lr in self.m.get("launched", [])}
        why: dict[str, str] = {}  # per server: why its ATOM tree (interactivity.py) was not read
        for row in [*self.m["servers"], *([self.m["router"]] if self.m.get("router") else []), *self.m["services"]]:
            name, node = row["name"], row["node"]
            w = self.where(node)
            spec_row = self._spec_row(name)
            pid = (found.get(name) or {}).get("pid") or (launched.get(name) or {}).get("pid")
            snap = None
            why[name] = f"no process on port {specmod.port_of(row.get('url'))} of node {node}"
            if pid:
                try:
                    snap = w.call("snapshot", {"pid": pid, "name": name})
                except AgentError as e:
                    self.note(f"snapshot of {name}: {e}")
                    why[name] = f"no launch snapshot ({e})"
            row["log"] = self._locator(name, node, spec_row, snap, launched.get(name))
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
                   "gpus": spec_row.get("gpus") or [], "gpu_source": "spec" if spec_row.get("gpus") else None,
                   "launched": name in launched}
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
            write_json(self.root / "launch" / f"{name}.json", rec)
            row["snapshot"] = f"launch/{name}.json"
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
        self._node_sets(found)
        self.save()

    def _spec_row(self, name: str) -> dict:
        if name == "router":
            return self.spec["router"] or {}
        return next((x for x in [*self.spec["servers"], *self.spec["services"]] if x["name"] == name), {})

    def _locator(self, name, node, spec_row, snap, launched) -> dict:
        if spec_row.get("log"):
            return {"kind": "path", "path": spec_row["log"]}
        if spec_row.get("log_exec"):
            return {"kind": "log_exec", "argv": spec_row["log_exec"]}
        if launched and launched.get("log"):
            return {"kind": "path", "path": launched["log"]}
        lg = (snap or {}).get("log") or {}
        if lg.get("kind") == "file":
            return {"kind": "fd1", "path": lg.get("path"), "pid": snap["pid"]}
        if lg.get("kind") in ("pipe", "socket"):
            return {"kind": lg["kind"]}
        return {"kind": "none", "why": f"stdout is {lg.get('kind') or 'not readable'}" if snap else "no process"}

    def _node_sets(self, found: dict) -> None:
        """Each node's GPU set: the spec's, else the KFD holders of its servers' processes (host pid namespace),
        else every GPU of a host with one node; else unidentified (M-GPU)."""
        per_host: dict[str, list[str]] = {}
        for n in self.m["nodes"]:
            per_host.setdefault(n["host"], []).append(n["name"])
        vram: dict[str, dict] = {}
        for n in self.m["nodes"]:
            spec_gpus = [g for s in self.spec["servers"] if s["node"] == n["name"] for g in s.get("gpus") or []]
            if spec_gpus:
                n["gpus"], n["gpu_source"] = sorted(set(spec_gpus)), "spec"
                continue
            pids = set()
            for s in self.m["servers"]:
                f = found.get(s["name"])
                if s["node"] == n["name"] and f and f.get("pid_ns") == "host":
                    pids |= {f["pid"], *[p["pid"] for p in f.get("processes", [])]}
            if pids:
                if n["host"] not in vram:
                    vram[n["host"]] = self.hosts[n["host"]].call("vram", check=False)
                held = [g["pci"] for g in vram[n["host"]].get("gpus", []) if {h["pid"] for h in g.get("holders", [])}
                        & pids]
                if held:
                    n["gpus"], n["gpu_source"] = held, "kfd"
                    continue
            if len(per_host[n["host"]]) == 1:
                n["gpus"], n["gpu_source"] = [], "host-all"
            else:
                n["gpus"], n["gpu_source"] = [], "unidentified"
        for n in self.m["nodes"]:  # attach: the servers' own spans dir (their environ), else the drain fd's dir
            snaps = [read_json(self.root / s["snapshot"]) or {} for s in self.m["servers"] if s["node"] == n["name"]
                     and s.get("snapshot")]
            dirs = [(x.get("spans_dir") or {}).get("path") for x in snaps if (x.get("spans_dir") or {}).get("path")]
            if self.mode != "launch" and dirs:
                n["spans_dir"] = dirs[0]
                if len(set(dirs)) > 1:
                    self.note(f"node {n['name']}: servers record spans into {sorted(set(dirs))}: the collector reads "
                              f"{dirs[0]}")
            elif self.mode == "launch":
                n["spans_dir"] = f"{n['run_dir']}/sysprof/{n['name']}/spans"

    # -- points ---------------------------------------------------------------------------------------------------
    def throughput_source(self) -> str:
        src = "tok_s" if self.m["atom"]["interactivity"].get("present") else "aiperf_total_tok_s"
        self.m["throughput_source"] = self.sweep["throughput_source"] = src
        return src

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

    def log_slices(self, point: str, marks: dict[str, dict]) -> dict[str, dict]:
        out = {}
        for r in self.log_rows():
            mk, lg, now = marks.get(r["name"]) or {}, r["log"], time.time()
            rel = f"points/{point}/logs/{r['name']}.log"
            if lg["kind"] == "log_exec":
                off = self.shift(self.host_of[r["node"]])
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

    def shift(self, host: str) -> float:
        h = next((x for x in self.m["hosts"] if x["name"] == host), {})
        row = (h.get("clock") or {}).get("start") or {}
        return (row.get("offset_us") or 0.0) / 1e6

    def health(self) -> None:
        for s in self.m["servers"]:
            if not s.get("url"):
                continue
            try:
                r = self.where(s["node"]).call("ready", {"url": s["url"], "mode": "health", "timeout": 30,
                                                         "poll": 5}, check=False, timeout=120)
            except AgentError as e:
                raise Stop(f"server down: {s['name']} (its node did not answer: {e})") from None
            if not r.get("ready"):
                raise Stop(f"server down: {s['name']} ({r.get('last') or r.get('reason') or r.get('error')})")

    def collectors(self, point: str, duration: float) -> None:
        rec = self.spec["record"]
        for n in self.m["nodes"]:
            if not any(s["node"] == n["name"] for s in self.m["servers"]):
                continue
            opts = {"node": n["name"], "duration": duration, "point": point, "rates": rec["rates"] or None,
                    "austin": rec["austin"] or None, "spans_dir": n.get("spans_dir") if self.mode != "launch" else None}
            r = self.where(n["name"]).call("collect-start", opts, check=False)
            self.started_collect[n["name"]] = bool(r.get("pid"))
            if not r.get("ok", True):
                self.note(f"{point}: collector on {n['name']} did not start: {r.get('error')}")
            elif (r.get("austin") or {}).get("text"):
                self.m.setdefault("austin", {})[n["name"]] = r["austin"]["text"]

    def collectors_stop(self, point: str | None) -> list[str]:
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
                self.note(f"{point or 'teardown'}: collector on {node} not stopped: {e}")
                continue
            if not r.get("ok", True):
                self.note(f"{point or 'teardown'}: collector on {node} did not stop: {r.get('error') or r.get('how')}")
            self.started_collect[node] = False
        return errs

    def run_point(self, conc: int) -> dict:
        """One point: AIPerf on the load node, the collectors on its profiling phase, the log slices, the record."""
        ld = self.spec["load"]
        point = f"C{conc}"
        w = self.load_where()
        lrun = w.run_dir
        self.state("point", point, conc=conc)
        marks = self.log_marks()
        out_dir = f"{lrun}/points/{point}/aiperf"
        argv = loadmod.aiperf_argv(ld, conc, out_dir)
        rc_file = f"{lrun}/points/{point}/aiperf.rc"
        wrapped = [w.python, "-I", "-c", loadmod.RC_WRAPPER, rc_file, *argv]
        t0 = time.time()
        r = w.call("launch", {"name": f"aiperf-{point}", "run_id": self.run_id, "hook": False, "argv": wrapped,
                              "env": {**loadmod.ENV, **ld["env"]}, "cwd": f"{lrun}/points/{point}",
                              "log": f"{lrun}/points/{point}/aiperf.console.log", "settle": 0.5}, check=False)
        self.say(f"{point}: AIPerf C={conc} for {ld['duration_s']:g} s (pid {r.get('pid')})")
        harness = {"conc": conc, "aiperf_argv": argv, "aiperf_rc": None, "status": None, "stop_rule": None}
        if not r.get("pid"):
            harness["status"] = f"failed: AIPerf did not start ({r.get('error')})"
        else:
            harness.update(self._follow(w, point, lrun, ld))
        self.collectors_stop(point)
        harness["log_slices"] = self.log_slices(point, marks)
        self.intrusion("load", f"AIPerf {point} (C={conc})", t0)
        if not self.shared:
            for node in sorted({w.label, *[n["name"] for n in self.m["nodes"]]}):
                with contextlib.suppress(AgentError):
                    self.where(node).pack([f"points/{point}"], self.root)
        pdir = self.root / "points" / point
        if harness["status"] is None and harness["aiperf_rc"] == 127:  # the wrapper's code for a command not started
            harness["status"] = "failed: AIPerf did not start (exit 127: see aiperf.console.log)"
        if harness["status"] is None and not (pdir / "aiperf" / "profile_export_aiperf.json").exists():
            harness["status"] = ("failed: no aiperf/profile_export_aiperf.json (AIPerf exit "
                                 f"{harness['aiperf_rc']}; it exits 0 even when every request failed)")
        if harness["status"] is None and harness["aiperf_rc"] not in (0, None):
            harness["status"] = f"failed: AIPerf exit {harness['aiperf_rc']}"
        self._aiperf_version(pdir)
        return self.summarize(point, harness)

    def _follow(self, w: Where, point: str, lrun: str, ld: dict) -> dict:
        """Follow AIPerf until it exits: collectors at its profiling start, the watchdog throughout."""
        tail = self.spec["record"]["tail_s"]
        now = time.time()
        watch = loadmod.Watch(now, ld["watchdog_s"], ld["abort_grace_s"], ld["duration_s"] + ld["slack_s"])
        logs = {f"{lrun}/points/{point}/aiperf/logs/aiperf.log": 0, f"{lrun}/points/{point}/aiperf.console.log": 0}
        rc_file = f"{lrun}/points/{point}/aiperf.rc"
        out = {"aiperf_rc": None, "status": None}
        while True:
            now = time.time()
            grew = False
            for path, off in list(logs.items()):
                try:
                    r = w.call("read-from", {"path": path, "offset": off})
                except AgentError:
                    continue
                grew = grew or r["next"] != off
                logs[path] = r["next"]
                watch.feed(now, r["text"], False)
            watch.feed(now, "", grew)
            if watch.started is not None and self.collecting != point:
                self.collecting = point
                self.say(f"{point}: profiling phase started: collectors on")
                self.collectors(point, ld["duration_s"] + tail)
            rc = w.call("read-from", {"path": rc_file, "partial": True}, check=False)
            if rc.get("exists") and rc.get("text", "").strip():
                out["aiperf_rc"] = _int(rc["text"])
                break
            st = w.call("status", check=False)
            alive = any(p.get("what") == "launch" and p.get("name") == f"aiperf-{point}" and p.get("alive")
                        for p in st.get("processes", []))
            if not alive:
                rc = w.call("read-from", {"path": rc_file, "partial": True}, check=False)
                if rc.get("exists") and rc.get("text", "").strip():
                    out["aiperf_rc"] = _int(rc["text"])
                else:
                    out["status"] = "failed: AIPerf ended without an exit code (killed?)"
                break
            why = watch.verdict(now)
            if why:
                self.say(f"{point}: AIPerf watchdog: {why}: stopping it")
                w.call("stop-run", {"name": f"aiperf-{point}", "run_id": self.run_id, "timeout": 10}, check=False,
                       timeout=180)
                out["status"] = f"failed: AIPerf watchdog: {why}"
                break
            self.state("point", point, aiperf_started=watch.started is not None)
            time.sleep(ld["poll_s"])
        self.collecting = None
        if watch.started is None:
            self.note(f"{point}: no 'Phase profiling (profiling) started' line: no collectors ran")
        return out

    def _aiperf_version(self, pdir: Path) -> None:
        d = read_json(pdir / "aiperf" / "profile_export_aiperf.json") or {}
        v = d.get("aiperf_version") or (d.get("run_info") or {}).get("aiperf_version")
        if v and not self.m["aiperf"].get("version"):
            self.m["aiperf"]["version"] = v

    def summarize(self, point: str, harness: dict) -> dict:
        from hostview import pointsum
        from hostview.runsrc import SkillRun

        self.save()
        try:
            pointsum.write(SkillRun(self.root), point, harness)
        except Exception as e:  # noqa: BLE001 - a summary that fails is a failed point, said once
            p = self.root / "points" / point / "sysprof-point.json"
            write_json(p, {"schema": "atom.sysprof.point/1", "point": point, "conc": harness.get("conc"),
                           **{k: harness.get(k) for k in ("aiperf_argv", "aiperf_rc", "log_slices")},
                           "status": harness.get("status") or f"failed: point summary: {type(e).__name__}: {e}"})
        return read_json(self.root / "points" / point / "sysprof-point.json") or {}

    def budget_left(self) -> float:
        t0 = calendar.timegm(time.strptime(self.m["created_utc"], "%Y-%m-%dT%H:%M:%SZ"))
        return self.spec["gate"]["max_hours"] * 3600 - (time.time() - t0)

    def sweep_points(self) -> None:
        s, sw = self.spec, self.spec["sweep"]
        state = {"source": self.throughput_source(), "best": None, "best_point": None, "flat": 0}
        if (self.sweep.get("stop") or {}).get("rule") in DRIVER_ENDS:  # resume: the sweep goes on
            self.sweep["stop"] = None
        done = {r["point"] for r in self.sweep["rows"]}
        for r in self.sweep["rows"]:  # resume: replay the rules over the points already run
            pj = read_json(self.root / "points" / r["point"] / "sysprof-point.json") or r
            v = rules.judge(pj, sw, state)
            if v["stop"]:  # the dead driver judged this point but did not live to end the sweep
                self.end_sweep(v["rule"], v["reason"], after=r["point"])
                return
        self.save()
        for conc in sw["concurrency"]:
            point = f"C{conc}"
            if point in done:
                continue
            g = self.gate("check")
            if g is not None:
                self.m["gate"]["checks"].append({"point": point, "rc": g["rc"], "stdout": g["stdout"][-300:]})
                if g["rc"] != 0:
                    self.end_sweep("gate.check", f"gate.check exit {g['rc']} before {point}", before=point)
                    return
            need = s["load"]["duration_s"] + s["load"]["slack_s"]
            left = self.budget_left()
            if left < need:
                self.end_sweep("budget", f"{left / 3600:.2f} h left of max_hours, {point} needs {need / 3600:.2f} h",
                               before=point)
                return
            try:
                self.health()
            except Stop as e:
                self.end_sweep("server down", f"{e} (before {point})", before=point)
                return
            pj = self.run_point(conc)
            verdict = rules.judge(pj, sw, state)
            row = rules.row(pj)
            row["stop_rule"] = verdict["rule"]
            self.sweep["rows"].append(row)
            self.sweep["notes"] += verdict["notes"]
            if state.get("best_point"):
                self.sweep["best"] = {"point": state["best_point"], "value": state["best"], "source": state["source"]}
            self.say(f"{point}: {pj.get('status')}; tok/s {pj.get('tok_s')} (AIPerf {pj.get('aiperf_total_tok_s')}), "
                     f"errors {pj.get('errors')}")
            for n in verdict["notes"]:
                self.say(n)
            self.write_sweep()
            if self.spec["run"]["analyze"] == "bg":
                self.analyze_bg(point)
            if verdict["stop"]:
                self.end_sweep(verdict["rule"], verdict["reason"], after=point)
                return
        self.end_sweep(None, "every point ran")

    def unfinished(self, rule: str, reason: str) -> None:
        """The sweep's stop when the driver ends before the sweep did: sweep.json never reads 'every point ran'."""
        if not self.sweep.get("stop"):
            self.end_sweep(rule, reason)

    def end_sweep(self, rule: str | None, reason: str, before: str | None = None, after: str | None = None) -> None:
        self.sweep["stop"] = {"rule": rule, "reason": reason, "before": before, "after": after}
        self.say(f"sweep: stop {rule or 'none'}: {reason}")
        self.write_sweep()

    def write_sweep(self) -> None:
        write_json(self.root / "sweep.json", self.sweep)
        (self.root / "sweep.md").write_text(rules.render_md(self.sweep))

    # -- observe mode ---------------------------------------------------------------------------------------------
    def observe_point(self, point: str, aiperf_dir: str | None, wait_s: float) -> dict:
        """One user-driven point: the collectors over the user's AIPerf profiling phase (its log's dated lines)."""
        w = self.load_where()
        adir = aiperf_dir or f"{w.run_dir}/points/{point}/aiperf"
        log = f"{adir}/logs/aiperf.log"
        self.say(f"{point}: waiting for AIPerf's profiling phase in {log} (run AIPerf with --output-artifact-dir "
                 f"{adir}); up to {wait_s:g} s")
        self.state("observe", point, aiperf_dir=adir)
        marks = self.log_marks()
        watch = loadmod.Watch(time.time(), float("inf"), float("inf"), float("inf"))
        off, t_end, t0 = 0, time.time() + wait_s, time.time()
        tail = self.spec["record"]["tail_s"]
        harness = {"conc": None, "aiperf_argv": None, "aiperf_rc": None, "status": None, "stop_rule": None}
        while True:
            r = w.call("read-from", {"path": log, "offset": off}, check=False)
            if r.get("next") is not None:
                watch.feed(time.time(), r.get("text", ""), r["next"] != off)
                off = r["next"]
            if watch.started is not None and self.collecting != point:
                self.collecting = point
                self.say(f"{point}: profiling phase started: collectors on")
                self.collectors(point, wait_s + tail)
            if watch.completed_at is not None and time.time() - watch.completed_at >= tail:
                break
            if time.time() >= t_end:
                harness["status"] = (f"failed: no profiling phase in {log} within {wait_s:g} s" if watch.started is None
                                     else f"failed: the profiling phase did not complete within {wait_s:g} s")
                break
            self.state("observe", point, aiperf_started=watch.started is not None)
            time.sleep(self.spec["load"]["poll_s"])
        self.collecting = None
        self.collectors_stop(point)
        harness["log_slices"] = self.log_slices(point, marks)
        self.intrusion("collection", f"collectors over the user's AIPerf point {point}", t0)
        export = f"{adir}/profile_export_aiperf.json"
        end = time.time() + 600
        while harness["status"] is None:  # AIPerf writes its exports after the profiling-complete line
            r = w.call("read-from", {"path": export, "max": 1, "partial": True}, check=False)
            if r.get("exists"):
                break
            if time.time() >= end:
                harness["status"] = "failed: AIPerf wrote no profile_export_aiperf.json within 600 s"
                break
            time.sleep(self.spec["load"]["poll_s"])
        time.sleep(1.0)
        if not self.shared:
            for node in sorted({w.label, *[n["name"] for n in self.m["nodes"]]}):
                with contextlib.suppress(AgentError):
                    self.where(node).pack([f"points/{point}"], self.root)
        local = self.root / "points" / point / "aiperf"
        if not local.exists() and aiperf_dir:
            if Path(adir).is_dir():
                shutil.copytree(adir, local)
            else:
                harness["status"] = harness["status"] or (f"failed: {adir} is not under the run dir and not readable "
                                                          "here: give --aiperf-dir under <run>/points/<P>/aiperf")
        self._aiperf_version(self.root / "points" / point)
        return self.summarize(point, harness)

    # -- teardown -------------------------------------------------------------------------------------------------
    def teardown(self, note: str) -> None:
        """Collectors, AIPerf, launched processes (router, decodes, prefill, launchers, services), observers, clocks,
        VRAM, pack, gate.release: every step and place runs past one that failed; SIGTERM and SIGINT wait."""
        with signals_held():
            self._teardown(note)

    def _teardown(self, note: str) -> None:
        self.state("teardown")
        td = self.m.setdefault("teardown", {})
        td["started"] = utcnow()
        if not self.m.get("runtime_ready"):  # nothing was started on any place
            td["skipped"] = "nothing started (the runtime was never installed)"
            self._td_release(note)
            td["ended"] = utcnow()
            self.save()
            return
        steps = [("collectors", self._td_collectors), ("aiperf", self._td_aiperf)]
        if self.mode == "launch":
            steps.append(("launched", self._td_launched))
        steps += [("observers", self._td_observers), ("clocks", lambda: self.facts_and_clocks("end"))]
        if self.mode == "launch":
            steps.append(("vram", self._td_vram))
        if not self.shared:
            steps.append(("pack", self._td_pack))
        for name, fn in steps:
            try:
                fn()
            except Exception as e:  # noqa: BLE001 - every teardown step runs
                self._td_error(f"{name}: {type(e).__name__}: {e}")
        self._td_release(note)
        td["ended"] = utcnow()
        self.save()

    def _td_error(self, what: str) -> None:
        self.m["teardown"].setdefault("errors", []).append(what)
        self.say(f"teardown {what}")

    def _td_collectors(self) -> None:
        for n in self.m["nodes"]:
            self.started_collect.setdefault(n["name"], (self.root / "agent" / f"collect-{n['name']}.json").exists()
                                            or not self.shared)
        for e in self.collectors_stop(None):
            self._td_error(f"collectors: {e}")

    def _td_aiperf(self) -> None:
        w = self.load_where()
        st = w.call("status", check=False)
        for p in st.get("processes", []):
            if p.get("what") == "launch" and str(p.get("name", "")).startswith("aiperf-") and p.get("alive"):
                try:
                    r = w.call("stop-run", {"name": p["name"], "run_id": self.run_id, "timeout": 10}, check=False,
                               timeout=180)
                except AgentError as e:
                    r = {"ok": False, "error": str(e)}
                    self._td_error(f"aiperf: {p['name']}: {e}")
                self.m["teardown"].setdefault("aiperf", []).append({"name": p["name"], "ok": r.get("ok")})

    def _launched_and_recorded(self) -> list[dict]:
        """run.json's launched, then each node agent's launch records the driver never heard back from (an answer
        lost to a signal or a dropped channel); AIPerf's are _td_aiperf's."""
        launched = list(self.m.get("launched", []))
        names = {lr["name"] for lr in launched}
        for node, w in self.nodes.items():
            try:
                rows = w.call("status", check=False, timeout=120).get("processes", [])
            except AgentError as e:
                self._td_error(f"launched: {node}: {e}")
                continue
            for r in rows:  # alive None: a record of another pid namespace, not this node's to stop
                name = str(r.get("name"))
                if r.get("what") == "launch" and r.get("alive") is not None and name not in names \
                        and not name.startswith("aiperf-"):
                    names.add(name)
                    launched.append({"name": name, "node": node, "found": "agent record"})
        return launched

    def _td_launched(self) -> None:
        td = self.m["teardown"]
        roles = {s["name"]: s["role"] for s in self.m["servers"]}
        kinds = {x["name"]: "service" for x in self.m["services"]}
        kinds.update({x["name"]: "launcher" for x in self.m["launchers"]})
        launched = self._launched_and_recorded()

        def rank(name: str) -> float:
            base = name.split(".part")[0]
            k = "router" if base == "router" else roles.get(base) or kinds.get(base) or "service"
            return STOP_ORDER.index(k) if k in STOP_ORDER else len(STOP_ORDER)

        jobs = [(rank(lr["name"]), lr["name"], lr["node"], {"name": lr["name"]}, lr.get("found")) for lr in launched]
        servers = [*self.m["servers"], *([self.m["router"]] if self.m.get("router") else [])]
        if self.spec["launchers"]:  # a launcher's servers, in their own sessions: by pid (marker-checked) after it
            for name, pid in (self.m.get("pids") or {}).items():
                node = next((s["node"] for s in servers if s["name"] == name), None)
                if node is not None and not any(lr["name"] == name for lr in launched):
                    jobs.append((STOP_ORDER.index("launcher") + 0.5, name, node, {"pid": pid}, None))
        stops = td.setdefault("stops", [])
        for _, name, node, how, found in sorted(jobs, key=lambda j: j[0]):
            try:
                r = self.where(node).call("stop-run", {**how, "run_id": self.run_id,
                                                       "grace": self.spec["teardown"]["grace_s"]}, check=False,
                                          timeout=600)
            except AgentError as e:
                r = {"ok": False, "error": str(e)}
                self._td_error(f"launched: {name} on {node} not stopped: {e}")
            stops.append({"name": name, **({"by": "pid"} if "pid" in how else {}),
                          **({"found": found} if found else {}),
                          **{k: r.get(k) for k in ("ok", "sigterm", "sigkill", "survivors", "unmarked", "detached",
                                                   "error")}})
        node_of = {lr["name"]: lr["node"] for lr in launched}
        node_of.update({s["name"]: s["node"] for s in servers})
        seen: dict[int, dict] = {}
        for st in stops:  # marked processes outside every swept group: still alive after all sweeps?
            for d in st.get("detached") or []:
                seen.setdefault(d["pid"], {"pid": d["pid"], "comm": d.get("comm"), "title": " ".join(
                    str(d.get("title") or "").split())[:160], "node": node_of.get(st["name"])})
        td["detached"] = []
        for d in seen.values():
            if not d["node"]:
                continue
            try:
                snap = self.where(d["node"]).call("snapshot", {"pid": d["pid"]}, check=False)
            except AgentError as e:
                self._td_error(f"detached: pid {d['pid']} on {d['node']} not checked: {e}")
                continue
            if snap.get("ok") and snap.get("state") not in ("Z", "X"):  # a zombie holds nothing
                td["detached"].append(d)
        caches = []
        for node in {lr["node"] for lr in launched}:
            with contextlib.suppress(AgentError):
                d = self.where(node).call("discover", {"title_prefix": self.spec["record"]["title_prefix"]})
                caches += [{"node": node, **{k: c.get(k) for k in ("pid", "comm", "title")}} for c in d.get(
                    "weight_cache", [])]
        td["weight_cache"] = caches
        for d in td["detached"]:
            self.note(f"teardown: detached process with the run marker left running (reported, not killed): pid "
                      f"{d['pid']} on {d['node']}: {d.get('title') or d.get('comm')}")
        for c in caches:
            self.note(f"teardown: weight-cache daemon pid {c['pid']} on {c['node']} left running (report only; it may "
                      "hold device memory: 'python -m atom.model_loader.weight_cache status')")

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

    def _td_vram(self) -> None:
        td = self.m["teardown"]
        rows = {}
        for host, w in self.hosts.items():
            gpus = sorted({g for n in self.m["nodes"] if n["host"] == host for g in n.get("gpus") or []}
                          | {g for s in self.spec["servers"] if self.host_of.get(s["node"]) == host
                             for g in s.get("gpus") or []})
            try:  # the spec's GPUs too: a server never ready has no node set, and the host's others are not ours
                r = w.call("vram", {"gpus": gpus or None}, check=False)
            except AgentError as e:  # unknown, never clear: the release note names it
                rows[host] = {"held": None, "status": f"not measured: VRAM after the teardown ({e})"}
                continue
            rows[host] = {k: r.get(k) for k in ("held", "unknown", "clear", "status", "missing")}
            rows[host]["holders"] = [{"pci": g["pci"], "holders": g.get("holders")} for g in r.get("gpus", [])
                                     if g.get("holders")]
        td["vram_after"] = rows

    def _td_pack(self) -> None:
        t0, errs = time.time(), []
        places = [(w, ["telemetry", "hosts", "agent"]) for w in self.hosts.values()]
        places += [(w, [f"sysprof/{node}", "points", "logs", "agent"]) for node, w in self.nodes.items()]
        for w, subtrees in places:
            try:
                w.pack(subtrees, self.root)
            except AgentError as e:
                errs.append(str(e))
                self._td_error(f"pack: {e}")
        self.m["teardown"]["pack"] = {"s": round(time.time() - t0, 1), **({"errors": errs} if errs else {})}

    def _td_release(self, note: str) -> None:
        g = self.m["gate"]
        if (g.get("acquire") or {}).get("rc") not in (None, 0):
            g["release"] = {"held": False, "why": "gate.acquire failed: nothing to release"}
            return
        after = self.m["teardown"].get("vram_after") or {}
        held = [f"{h}: {', '.join(r.get('held') or [])}" for h, r in after.items() if r.get("held")]
        if held:
            why = f"VRAM still held after teardown ({'; '.join(held)})"
            self.note(why)
            g["held_vram"] = why
            if self.spec["gate"]["on_held_vram"] == "hold":
                g["release"] = {"held": True, "why": why + ": gate.release not run (on_held_vram = hold)"}
                self.save()
                return
            note = f"{note}; {why}"
        unknown = [r.get("status") for r in after.values() if r.get("status")]
        if unknown:
            note = f"{note}; {'; '.join(unknown)}"
        if self.spec["gate"]["release"]:
            r = self.gate("release", note)
            g["release"] = {"rc": r["rc"], "note": note, "stdout": r["stdout"][-300:]}

    # -- analysis -------------------------------------------------------------------------------------------------
    def analyze_bg(self, point: str) -> None:
        from hostview.harness import analyze

        why = analyze.atom_server_here(self.spec["record"]["title_prefix"])
        if why:
            self.note(f"{point}: analyze = bg not run during the sweep ({why}); it runs after teardown")
            self.m.setdefault("analyze_pending", []).append(point)
            return
        analyze.spawn_bg(self.root, point)

    def analyze_after(self) -> None:
        from hostview.harness import analyze

        points = [r["point"] for r in self.sweep.get("rows", [])] or sorted(
            p.name for p in (self.root / "points").iterdir() if (p / "sysprof-point.json").exists())
        if self.spec["run"]["analyze"] == "bg":
            points = [p for p in points if p in (self.m.get("analyze_pending") or [])]
        for p in points:
            self.state("analyze", p)
            res = analyze.analyze_point(self.root, p, uncapped=False, memory=self.spec["run"]["analysis_memory"])
            self.say(f"{p}: analysis {res.get('status')}")

    def findings(self) -> None:
        from hostview.harness import analyze

        with contextlib.suppress(OSError):
            analyze.write_findings(self.root)

    # -- the whole run --------------------------------------------------------------------------------------------
    def setup(self) -> None:
        if self.m["gate"].get("acquire") is None and self.spec["gate"]["acquire"]:
            g = self.gate("acquire")
            self.m["gate"]["acquire"] = {"rc": g["rc"], "stdout": g["stdout"][-300:], "stderr": g["stderr"][-300:]}
            self.save()
            if g["rc"] != 0:
                raise Stop(f"gate.acquire exit {g['rc']}: nothing started")
        self.state("setup")
        self.runtime()
        if not self.m["hosts"][0]["clock"].get("start"):
            self.facts_and_clocks("start")
        self.observers()
        if self.mode == "launch":
            if not self.m.get("launched"):
                self.launch_all()
            else:
                self.check_launched()
        self.snapshots()

    def check_launched(self) -> None:
        """Resume in launch mode: every process the dead driver launched still runs, else the run cannot go on."""
        for lr in self.m.get("launched", []):
            st = self.where(lr["node"]).call("status", check=False)
            if not any(p.get("what") == "launch" and p.get("name") == lr["name"] and p.get("alive")
                       for p in st.get("processes", [])):
                raise Stop(f"{lr['name']} launched by the earlier driver no longer runs: resume does not relaunch "
                           "(start a new run)")
        if not (self.m.get("smoke") or {}).get("ready"):  # it died inside launch_all: some never launched or ready
            raise Stop("the earlier driver died before the deployment was ready (no smoke completion): the deployment "
                       "was never ready; resume does not relaunch (start a new run)")

    def run(self) -> int:
        """setup, the sweep (or nothing in observe mode), teardown, the analysis; the exit code."""
        old = signal.signal(signal.SIGTERM, _terminate)
        note, rc = "sweep ended", 0
        self.m["status"] = "running"
        self.save()
        try:
            self.setup()
            self.sweep_points()
            stop = self.sweep.get("stop") or {}
            note = f"sweep stop: {stop.get('rule') or 'none'}: {stop.get('reason')}"
            self.m["status"] = "done" if not stop.get("rule") else "stopped"
        except Stop as e:
            self.note(f"stopped: {e}")
            note, rc = f"stopped: {e}", 1
            self.m["status"] = "stopped"
            self.unfinished("stopped", str(e))
        except Terminated:
            note, rc = "terminated (SIGTERM)", 143
            self.m["status"] = "terminated"
            self.say("driver terminated: tearing down")
            self.unfinished("terminated", "the driver got SIGTERM")
        except KeyboardInterrupt:
            note, rc = "interrupted", 130
            self.m["status"] = "terminated"
            self.say("driver interrupted: tearing down")
            self.unfinished("interrupted", "the driver got SIGINT")
        except Exception as e:  # noqa: BLE001 - teardown runs whatever broke
            note, rc = f"driver error: {type(e).__name__}: {e}", 1
            self.m["status"] = "failed"
            self.note(note)
            self.unfinished("driver error", f"{type(e).__name__}: {e}")
        finally:
            with signals_held():  # the status first: a driver killed in its teardown leaves it to resume / down
                self.save()
                self.teardown(note)
            signal.signal(signal.SIGTERM, old)
        self.save()
        if self.spec["run"]["analyze"] != "off" and rc not in (130, 143):
            self.analyze_after()
        self.findings()
        self.state("done")
        self.say(f"run {self.root}: {self.m['status']}")
        return rc

    def observe(self, point: str, aiperf_dir: str | None, wait_s: float) -> int:
        old = signal.signal(signal.SIGTERM, _terminate)
        self.m["status"], rc, note = "running", 0, f"observe {point}"
        self.save()
        try:
            self.setup()
            pj = self.observe_point(point, aiperf_dir, wait_s)
            self.sweep["rows"].append(rules.row(pj))
            ok = pj.get("status") == "ok"
            self.end_sweep(None if ok else "failed", f"one user-driven point {point}: {pj.get('status')}")
            self.m["status"] = "done" if ok else "stopped"
            note = f"observe {point}: {pj.get('status')}"
        except Stop as e:
            self.note(f"stopped: {e}")
            note, rc, self.m["status"] = f"stopped: {e}", 1, "stopped"
            self.unfinished("stopped", str(e))
        except Terminated:
            note, rc, self.m["status"] = "terminated (SIGTERM)", 143, "terminated"
            self.unfinished("terminated", "the driver got SIGTERM")
        except KeyboardInterrupt:
            note, rc, self.m["status"] = "interrupted", 130, "terminated"
            self.unfinished("interrupted", "the driver got SIGINT")
        except Exception as e:  # noqa: BLE001
            note, rc, self.m["status"] = f"driver error: {type(e).__name__}: {e}", 1, "failed"
            self.note(note)
            self.unfinished("driver error", f"{type(e).__name__}: {e}")
        finally:
            with signals_held():  # the status first: a driver killed in its teardown leaves it to resume / down
                self.save()
                self.teardown(note)
            signal.signal(signal.SIGTERM, old)
        self.save()
        if self.spec["run"]["analyze"] != "off" and rc not in (130, 143):
            self.analyze_after()
        self.findings()
        self.state("done")
        return rc

    def resume_prepare(self) -> None:
        """A point the dead driver left half done: its AIPerf and collectors stopped, its dir moved aside."""
        st = read_json(self.root / "state.json") or {}
        point = st.get("point") if st.get("phase") in ("point", "observe") else None
        if not point or any(r["point"] == point for r in self.sweep.get("rows", [])):
            return
        w = self.load_where()
        w.call("stop-run", {"name": f"aiperf-{point}", "run_id": self.run_id, "timeout": 10}, check=False, timeout=180)
        for n in self.m["nodes"]:
            self.started_collect[n["name"]] = True
        self.collectors_stop(point)
        src = self.root / "points" / point
        if src.exists():
            k = 1
            while (self.root / "points" / f"{point}.aborted-{k}").exists():
                k += 1
            src.rename(self.root / "points" / f"{point}.aborted-{k}")
            self.note(f"resume: {point} was cut by the driver's end: moved to points/{point}.aborted-{k}, run again")


def _int(text: str) -> int | None:
    try:
        return int(text.strip())
    except ValueError:
        return None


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
    """The run's driver when it still runs on this host (pid and start time match), else None."""
    st = read_json(Path(root) / "state.json") or {}
    pid = st.get("driver_pid")
    if not pid or st.get("hostname") != socket.gethostname():
        return None
    return st if proc_start(pid) == st.get("driver_start") and st.get("phase") != "done" else None

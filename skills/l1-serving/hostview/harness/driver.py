# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The profile driver: one run directory (the run.json contract SkillRun reads), its observers, its point and its
teardown. Stdlib only: it imports neither perfetto nor ATOM, and never starts, restarts or signals a server.

The user runs the servers and AIPerf; the driver starts the observers and, on the AIPerf log's profiling-start line,
the collectors, and stops them once the profiling phase completes.

Every remote step goes through the place's exec prefixes and runtime/atom_sysprof_agent.py (transport.Where).
"""

from __future__ import annotations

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
from hostview.harness import spec as specmod
from hostview.harness.transport import RUNTIME, AgentError, Where
from hostview.runsrc import RUN_SCHEMA


class Stop(Exception):
    """An orderly end of the run before or between points, with its reason."""


class Terminated(BaseException):
    """SIGTERM to the driver (``profile down``): tear down, then exit."""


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


class Driver:
    """One run: its places, manifest, point and teardown."""

    def __init__(self, spec: dict, root: Path, spec_path: str | None = None, out=None):
        self.spec, self.root = spec, Path(root)
        self.out = out or sys.stdout
        self.run_id = self.root.name
        self.shared = spec["run"]["shared_fs"]
        self.spec_path = spec_path
        hosts = {h["name"]: h for h in spec["hosts"]}
        self.hosts = {h["name"]: Where(h["name"], h["exec"], h["python"], h["run_dir"], h.get("procfs"), h.get("sysfs"))
                      for h in spec["hosts"]}
        self.nodes = {n["name"]: Where(n["name"], [*hosts[n["host"]]["exec"], *n["exec"]], n["python"], n["run_dir"],
                                       n.get("procfs"), n.get("sysfs")) for n in spec["nodes"]}
        self.host_of = {n["name"]: n["host"] for n in spec["nodes"]}
        self.m: dict = read_json(self.root / "run.json") or {}
        self.started_collect: dict[str, bool] = {}  # node -> a collector this driver started and has not stopped
        self.collecting: str | None = None  # the point whose collectors run
        self.growth_s = 10.0  # the pre-check's wait on the spans dirs' growth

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
        """The run dir, the spec copy and run.json (status 'starting')."""
        self.root.mkdir(parents=True, exist_ok=False)
        for d in ("points", "logs", "hosts", "artifacts"):  # launch/<server>.json: snapshots() makes its dir
            (self.root / d).mkdir()
        (self.root / "spec.toml").write_text(specmod.dump(self.spec))
        s = self.spec
        tags = node_tags(s)
        self.m = {
            "schema": RUN_SCHEMA, "run": self.run_id, "mode": "observe", "created_utc": utcnow(),
            "utc": self.root.name.removeprefix("sysprof-"), "spec_path": self.spec_path, "cwd": os.getcwd(),
            "skill_sha": skill_sha(), "source_digest": source_digest(), "status": "starting",
            "atom": {"servers": {}, "interactivity": {"root": None, "present": False}},
            "aiperf": {"argv": s["load"]["aiperf"], "version": None},
            "hosts": [{"name": h["name"], "exec": h["exec"], "run_dir": h["run_dir"], "clock": {}} for h in s["hosts"]],
            "nodes": [{"name": n["name"], "host": n["host"], "tag": tags[n["name"]], "exec": n["exec"],
                       "run_dir": n["run_dir"], "spans_dir": None, "gpus": [], "gpu_source": "unidentified"}
                      for n in s["nodes"]],
            "servers": [{"name": x["name"], "role": x["role"], "node": x["node"], "url": x["url"], "snapshot": None,
                         "log": None, "metrics": x["url"].rstrip("/") + "/metrics"} for x in s["servers"]],
            "router": ({"name": "router", "node": s["router"]["node"], "url": s["router"].get("url"),
                        "metrics": s["router"].get("metrics"), "snapshot": None, "log": None}
                       if s["router"] else None),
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
                w.install([dst / p.name for p in files])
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

    # -- points ---------------------------------------------------------------------------------------------------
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

    def collectors(self, point: str, duration: float) -> None:
        rec = self.spec["record"]
        for n in self.m["nodes"]:
            if not any(s["node"] == n["name"] for s in self.m["servers"]):
                continue
            opts = {"node": n["name"], "duration": duration, "point": point, "rates": rec["rates"] or None,
                    "austin": rec["austin"] or None, "spans_dir": n.get("spans_dir")}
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
        watch = loadmod.Watch()
        off, t_end, t0 = 0, time.time() + wait_s, time.time()
        tail = self.spec["record"]["tail_s"]
        harness = {"conc": None, "aiperf_argv": None, "aiperf_rc": None, "status": None, "stop_rule": None}
        while True:
            r = w.call("read-from", {"path": log, "offset": off}, check=False)
            if r.get("next") is not None:
                watch.feed(time.time(), r.get("text", ""))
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
    def teardown(self) -> None:
        """Collectors, observers, clocks, pack: every step and place runs past one that failed; SIGTERM and SIGINT
        wait."""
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
                 ("clocks", lambda: self.facts_and_clocks("end"))]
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
        for e in self.collectors_stop(None):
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

    # -- analysis -------------------------------------------------------------------------------------------------
    def analyze_after(self, point: str) -> None:
        from hostview.harness import analyze

        self.state("analyze", point)
        res = analyze.analyze_point(self.root, point)
        self.say(f"{point}: analysis {res.get('status')}")

    def findings(self) -> None:
        from hostview.harness import analyze

        with contextlib.suppress(OSError):
            analyze.write_findings(self.root)

    def precheck(self) -> None:
        """The read-only pre-check through the installed agents: each row said; a refused row stops the run before
        any observer starts."""
        from hostview.harness.plan import check

        rows = check(self.spec, self.hosts, self.nodes, self.growth_s)
        for r in rows:
            self.say(f"pre-check [{ {True: 'ok', False: 'REFUSED', None: 'note'}[r['ok']]}] {r['what']}: {r['text']}")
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

    def observe(self, point: str, aiperf_dir: str | None, wait_s: float, growth_s: float = 10.0) -> int:
        old = signal.signal(signal.SIGTERM, _terminate)
        self.m["status"], rc = "running", 0
        self.growth_s = growth_s
        self.save()
        try:
            self.setup()
            pj = self.observe_point(point, aiperf_dir, wait_s)
            self.m["status"] = "done" if pj.get("status") == "ok" else "stopped"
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
        self.save()
        if self.spec["run"]["analyze"] != "off" and rc not in (130, 143):
            self.analyze_after(point)
        self.findings()
        self.state("done")
        return rc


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

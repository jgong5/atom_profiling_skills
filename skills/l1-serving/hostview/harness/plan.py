# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``profile plan`` (what a run will start and cost) and ``profile check`` (read-only preconditions).

Both reach the hosts and nodes before any run dir exists: the agent runs from stdin (``python3 -I -``) through the
exec prefixes and writes nothing there. ``check`` signals no process: the ptrace permission is read from CapEff and
yama (never an attach). GPUs of a server are tp x pp x dp of its running process's argv, without dp under
--enable-dp-attention (ATOM's benchmark metadata rule).
"""

from __future__ import annotations

import importlib.util
import os
import time

from hostview.harness import spec as specmod
from hostview.harness.transport import AGENT, RUNTIME, AgentError, Where

_AGENT_LIB = None


def agentlib():
    """The runtime agent as a module (its pure helpers: kv_role, parallel, opt)."""
    global _AGENT_LIB
    if _AGENT_LIB is None:
        sp = importlib.util.spec_from_file_location("atom_sysprof_agent_lib", RUNTIME / AGENT)
        mod = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(mod)
        _AGENT_LIB = mod
    return _AGENT_LIB


def probes(spec: dict) -> tuple[dict[str, Where], dict[str, Where]]:
    """Hosts and nodes as stdin-agent places (nothing installed)."""
    hosts = {h["name"]: Where(h["name"], h["exec"], h["python"], h["run_dir"], h.get("procfs"), h.get("sysfs"),
                              installed=False) for h in spec["hosts"]}
    hx = {h["name"]: h["exec"] for h in spec["hosts"]}
    nodes = {n["name"]: Where(n["name"], [*hx[n["host"]], *n["exec"]], n["python"], n["run_dir"], n.get("procfs"),
                              n.get("sysfs"), installed=False) for n in spec["nodes"]}
    return hosts, nodes


def discover(spec: dict, nodes: dict[str, Where]) -> tuple[dict[str, dict], dict[str, str]]:
    """Each server's (and the router's) discovered process by its URL port; errors per node."""
    out, errs, disc = {}, {}, {}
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
    return out, errs


def gpu_rows(spec: dict, found: dict[str, dict] | None = None) -> list[dict]:
    """Per server: GPUs from its running process's argv; identities."""
    lib = agentlib()
    out = []
    for s in spec["servers"]:
        argv = ((found or {}).get(s["name"]) or {}).get("argv")
        par = lib.parallel(argv) if argv else {"gpus": None}
        ids = s.get("gpus") or []
        row = {"server": s["name"], "role": s["role"], "gpus": par.get("gpus"), "source": "running process argv"
               if argv else "not measured: no argv (no process on the url's port)",
               "parallel": {k: par.get(k) for k in ("tp", "pp", "dp", "dp_attention")},
               "identities": ids or "unidentified (the host's GPUs)"}
        if ids and par.get("gpus") and len(ids) != par["gpus"]:
            row["note"] = f"spec gpus lists {len(ids)}, the argv gives {par['gpus']}"
        out.append(row)
    return out


def plan(spec: dict, probe: bool = True, growth_s: float = 10.0) -> dict:
    """What `profile observe` will do: run dir, processes, GPUs, disk budget, intrusions, installs."""
    s = specmod.resolve(spec, specmod.utc_stamp(time.time()))
    ld, rec = s["load"], s["record"]
    hosts, nodes = probes(s)
    found, errs = discover(s, nodes) if probe else ({}, {})
    procs = []
    if rec["node_telemetry"] != "off":
        where = list(hosts) if rec["node_telemetry"] == "host" else list(nodes)
        procs += [f"node sampler on {w} (runtime/atom_sysprof_node.py, 1 s, nice 19)" for w in where]
    if rec["scrape"]:
        n = len(s["servers"]) + bool(s["router"] and s["router"].get("metrics"))
        procs.append(f"/metrics scraper on node {ld['node']}: {n} targets every {rec['scrape_interval_s']:g} s")
    server_nodes = sorted({x["node"] for x in s["servers"]})
    procs += [f"collector on node {n} (SCHED_IDLE; austin {'at ' + rec['austin'] if rec['austin'] else 'off'})"
              for n in server_nodes]
    gpus = gpu_rows(s, found)
    total = sum(r["gpus"] or 0 for r in gpus)
    disk = []
    if probe:
        for n in server_nodes:
            dirs = [((found.get(x["name"]) or {}).get("spans_dir") or {}).get("path") for x in s["servers"]
                    if x["node"] == n]
            path = next((d for d in dirs if d), None) or s["run"]["spans_root"] or None
            grow = growth_s if path else 0.0
            path = path or os.path.dirname(nodes[n].run_dir.rstrip("/"))
            try:
                d = nodes[n].call("disk", {"path": path, "growth_s": grow}, timeout=120)
                rate = d.get("growth_bytes_per_s")
                hours = d.get("hours_to_full")
                need = None if rate is None else rate * ld["duration_s"] / 2**30
                disk.append({"node": n, "path": path, "free_gib": d.get("free_gib"), "growth_bytes_per_s": rate,
                             "hours_to_full": hours, "run_need_gib": None if need is None else round(need, 2),
                             "fits": None if rate is None else need < (d.get("free_gib") or 0)})
            except (AgentError, ValueError) as e:
                disk.append({"node": n, "path": path, "error": str(e)})
    intr = ["observers: node sampler (/proc, /sys reads), /metrics scraper (HTTP GET), collectors (SCHED_IDLE)"]
    if rec["austin"]:
        intr.append(f"austin ptrace sampling of armed processes at {rec['rates']}")
    installs = (["runtime/*.py copied into <run>/runtime (one hook version for the run)"] if s["run"]["shared_fs"] else
                [f"runtime/*.py installed into <run_dir>/runtime on {len(hosts) + len(nodes)} places (no shared FS)"])
    return {"run_dir": s["run"]["dir"], "processes": procs, "gpus": gpus, "gpus_total": total, "disk": disk,
            "intrusions": intr, "installs": installs, "discover_errors": errs,
            "gate": {"confirm": s["gate"]["confirm"], "authority": s["gate"]["authority"]}}


def render(p: dict) -> str:
    out = [f"run dir: {p['run_dir']}", "", "starts:"]
    out += [f"  - {x}" for x in p["processes"]]
    out += ["", f"GPUs: {p['gpus_total']} in all"]
    for g in p["gpus"]:
        par = g["parallel"]
        out.append(f"  - {g['server']} ({g['role']}): {g['gpus'] if g['gpus'] is not None else 'not measured'} "
                   f"(tp {par.get('tp')} x pp {par.get('pp')} x dp {par.get('dp')}"
                   f"{', dp attention' if par.get('dp_attention') else ''}; {g['source']}); {g['identities']}"
                   + (f"; {g['note']}" if g.get("note") else ""))
    out.append("")
    for d in p["disk"]:
        if "error" in d:
            out.append(f"disk {d['node']}: not measured ({d['error']})")
        else:
            rate = d["growth_bytes_per_s"]
            out.append(f"disk {d['node']} at {d['path']}: {d['free_gib']} GiB free; spans growth "
                       + (f"{rate} B/s; " if rate is not None else "not measured; ")
                       + f"hours to full {d['hours_to_full'] if d['hours_to_full'] is not None else 'n/a'}; "
                       + (f"this run needs about {d['run_need_gib']} GiB" if d["run_need_gib"] is not None else
                          "this run's need not measured (no spans growth read)"))
    out += ["", "intrusions:"] + [f"  - {x}" for x in p["intrusions"]]
    out += ["", "installs:"] + [f"  - {x}" for x in p["installs"]]
    for n, e in p["discover_errors"].items():
        out.append(f"discover on {n}: {e}")
    g = p["gate"]
    out.append("")
    if g["confirm"] == "given":
        out.append(f"gate: confirmed by the task: {g['authority']}")
    else:
        out.append("gate: not confirmed. Show this plan, ask, then: profile observe <spec> --point P --confirm")
    return "\n".join(out)


def _row(what: str, ok, text: str) -> dict:
    return {"what": what, "ok": ok, "text": text}


def check(spec: dict) -> list[dict]:
    """The read-only preconditions; a row's ok is True, False (refused) or None (not judged, said why)."""
    s = specmod.resolve(spec, specmod.utc_stamp(time.time()))
    rec = s["record"]
    hosts, nodes = probes(s)
    rows: list[dict] = []
    for n, w in nodes.items():
        base = w.run_dir if not s["run"]["shared_fs"] else os.path.dirname(w.run_dir.rstrip("/"))
        try:
            d = w.call("disk", {"path": base}, timeout=120)
            rows.append(_row(f"run dir from {n}", bool(d.get("writable")),
                             f"{base}: {'writable' if d.get('writable') else 'not writable'}, {d.get('free_gib')} GiB "
                             "free"))
        except (AgentError, ValueError) as e:
            rows.append(_row(f"run dir from {n}", False, f"{n} not reachable: {e}"))
    found, errs = discover(s, nodes)
    for n, e in errs.items():
        rows.append(_row(f"discover {n}", False, e))
    for x in s["servers"]:
        name = x["name"]
        f = found.get(name)
        if not f:
            rows.append(_row(f"{name} process", False, f"no process on port {specmod.port_of(x.get('url'))} on node "
                             f"{x['node']}"))
            continue
        kv = (f.get("kv") or {}).get("role")
        ok = kv is None or specmod.ROLES.get(kv, kv) == x["role"]
        rows.append(_row(f"{name} role", ok, f"spec {x['role']}, argv {kv}" + ("" if ok else
                         ": refused (node tags drive every P- and D-keyed view)")))
        hook = f.get("hook") or {}
        rows.append(_row(f"{name} hook", True if hook.get("armed") else None,
                         "armed" if hook.get("armed") else f"hook not armed on {name}: process sections not measured "
                         f"(relaunch with 'profile env' or continue) [{hook.get('why')}]"))
        try:
            ar = nodes[x["node"]].call("atom-root", {"pid": f["pid"]}, timeout=180)
            rows.append(_row(f"{name} Python", bool(ar.get("python_ok")), f"Python {ar.get('python')} "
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
                rows.append(_row(f"{name} log", False, f"{x['log']}: {e}"))
        elif x.get("log_exec"):
            rows.append(_row(f"{name} log", None, f"log_exec {' '.join(x['log_exec'])}: run per point"))
        else:
            lg = f.get("log") or {}
            rows.append(_row(f"{name} log", True if lg.get("kind") == "file" else None,
                             f"fd 1 -> {lg.get('path')}" if lg.get("kind") == "file" else
                             f"not measured: no log for {name} (stdout is a {lg.get('kind')}: give log or log_exec)"))
    if rec["austin"]:
        for n in sorted({x["node"] for x in s["servers"]}):
            pid = next((found[x["name"]]["pid"] for x in s["servers"] if x["node"] == n and x["name"] in found), None)
            try:
                c = nodes[n].call("caps", {"austin": rec["austin"], "pid": pid})
                a = c.get("austin") or {}
                rows.append(_row(f"austin on {n}", bool(c.get("ptrace_ok") and a.get("ok")),
                                 f"{a.get('version') or a.get('error')}; ptrace {c.get('why')}"))
            except (AgentError, ValueError) as e:
                rows.append(_row(f"austin on {n}", False, str(e)))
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
    rows += analysis_rows()
    return rows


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

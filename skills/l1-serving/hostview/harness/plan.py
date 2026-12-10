# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``profile plan`` (what a run will start), the pre-check a run makes once the runtime is installed, and the
analysis dependency rows ``profile init`` prints.

``plan`` reads the spec alone and reaches no host. The pre-check runs the installed agents through the exec
prefixes, after the user's consent: it signals no process, and reads the ptrace permission from CapEff and yama
(never an attach). GPUs of a server are tp x pp x dp of its running process's argv, without dp under
--enable-dp-attention (ATOM's benchmark metadata rule).
"""

from __future__ import annotations

import importlib.util
import os
import time

from hostview.harness import spec as specmod
from hostview.harness.transport import AgentError, Where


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


def plan(spec: dict) -> dict:
    """What `profile observe` will do: run dir, processes, intrusions, installs."""
    s = specmod.resolve(spec, specmod.utc_stamp(time.time()))
    ld, rec = s["load"], s["record"]
    procs = []
    if rec["node_telemetry"] != "off":
        where = [x["name"] for x in s["hosts" if rec["node_telemetry"] == "host" else "nodes"]]
        procs += [f"node sampler on {w} (runtime/atom_sysprof_node.py, 1 s, nice 19)" for w in where]
    if rec["scrape"]:
        n = len(s["servers"]) + bool(s["router"] and s["router"].get("metrics"))
        procs.append(f"/metrics scraper on node {ld['node']}: {n} targets every {rec['scrape_interval_s']:g} s")
    procs += [f"collector on node {n} (SCHED_IDLE; austin {'at ' + rec['austin'] if rec['austin'] else 'off'})"
              for n in sorted({x["node"] for x in s["servers"]})]
    intr = ["observers: node sampler (/proc, /sys reads), /metrics scraper (HTTP GET), collectors (SCHED_IDLE)"]
    if rec["austin"]:
        intr.append(f"austin ptrace sampling of armed processes at {rec['rates']}")
    places = len(s["hosts"]) + len(s["nodes"])
    installs = (["runtime/*.py copied into <run>/runtime (one hook version for the run)"] if s["run"]["shared_fs"] else
                [f"runtime/*.py installed into <run_dir>/runtime on {places} places (no shared FS)"])
    return {"run_dir": s["run"]["dir"], "processes": procs, "intrusions": intr, "installs": installs,
            "gate": {"confirm": s["gate"]["confirm"], "authority": s["gate"]["authority"]}}


def render(p: dict) -> str:
    out = [f"run dir: {p['run_dir']}", "", "starts:"]
    out += [f"  - {x}" for x in p["processes"]]
    out += ["", "intrusions:"] + [f"  - {x}" for x in p["intrusions"]]
    out += ["", "installs:"] + [f"  - {x}" for x in p["installs"]]
    g = p["gate"]
    out.append("")
    if g["confirm"] == "given":
        out.append(f"gate: confirmed by the task: {g['authority']}")
    else:
        out.append("gate: not confirmed. Show this plan, ask, then: profile observe <spec> --point P --confirm")
    return "\n".join(out)


def _row(what: str, ok, text: str) -> dict:
    return {"what": what, "ok": ok, "text": text}


def check(s: dict, hosts: dict[str, Where], nodes: dict[str, Where], growth_s: float = 10.0) -> list[dict]:
    """The read-only pre-check of a resolved spec through the installed agents; a row's ok is True, False (refused:
    the run cannot go on) or None (a note, said why). The spans dir's growth over ``growth_s`` s sizes the run's disk
    need."""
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
    found, errs = discover(s, nodes)
    for n, e in errs.items():
        rows.append(_row(f"discover {n}", None, e))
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
        rows.append(_row(f"{name} hook", True if hook.get("armed") else None,
                         "armed" if hook.get("armed") else f"hook not armed on {name}: process sections not measured "
                         f"(relaunch with 'profile env' or continue) [{hook.get('why')}]"))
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
            rows.append(_row(f"{name} log", None, f"log_exec {' '.join(x['log_exec'])}: run per point"))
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
            pid = next((found[x["name"]]["pid"] for x in s["servers"] if x["node"] == n and x["name"] in found), None)
            try:
                c = nodes[n].call("caps", {"austin": rec["austin"], "pid": pid})
                a = c.get("austin") or {}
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

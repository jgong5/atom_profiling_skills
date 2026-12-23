# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``hostview analyze RUN_DIR [--cut auto|full|A:B]``: a recording (``<run_dir>/host``) into L1's timeline,
``artifacts/l1_timeline.pftrace.gz`` (export-run, with a counter track per panel of ``inputs/report-data.json``), and
``artifacts/host/``: the card, the verdict (its window is the detail cut), the export
log, analysis.json and host.json, the findings' ``host`` block. Each step but host.json is a child process.

--cut auto exports the middle 120 s of the phase's window in detail (the whole window aggregated), full the whole
window, A:B those seconds after the window start. trace_processor comes from ATOM_SYSPROF_TP_BIN: the perfetto
package would download its own, which happens only after the user's consent (``hostview init`` offers it).

host.json: ``spans`` (a server's hook armed), ``clocks`` (per host its start and end offsets, or why not),
``trace``, ``card``, ``verdict`` (path, gpu_bound, binding_role, the ranked failing ids), ``roles`` (the armed
roles), ``tp_state`` and ``records_lost`` (the drain headers' tracepoint state and the decoder's lost records; null
without spans), ``missing`` (each absent input with its coverage status) and ``l2_target`` (the producer's pacing
stage when the producer binds, else a decode node that fails D6, else null).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]  # <skill-dir>: holds the package the children import
STEPS = ("export", "card", "verdict")
TRACE = "artifacts/l1_timeline.pftrace.gz"  # under the run dir, as every host.json path
HOST = "artifacts/host"
REPORT = "inputs/report-data.json"


def read_json(path: Path) -> dict | None:
    try:
        d = json.loads(Path(path).read_text())
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def parse_cut(cut: str, length: float) -> tuple[float, float] | None:
    """(A, B) s after the window start, or None for the whole window."""
    if cut == "full":
        return None
    if cut == "auto":
        return (round(length / 2 - 60), round(length / 2 + 60)) if length >= 180 else None
    a, sep, b = cut.partition(":")
    if not sep:
        raise ValueError(f"--cut {cut!r}: auto, full or A:B")
    return float(a), float(b)


def export_problems(log: Path) -> tuple[int | None, list[str]]:
    n, lines = None, []
    try:
        for line in log.read_text(errors="replace").splitlines():
            if line.startswith("export problem: "):
                lines.append(line[16:][:300])
            if line.startswith("packets: ") and "export problems: " in line:
                try:
                    n = int(line.rsplit("export problems: ", 1)[1].split()[0].rstrip(";"))
                except (ValueError, IndexError):
                    pass
    except OSError:
        pass
    return n, lines[:50]


def _env() -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(SRC), env.get("PYTHONPATH")]))
    return env


def artifacts(root: Path) -> Path:
    """``artifacts/host`` of the recording ``root`` (``<run_dir>/host``)."""
    return Path(root).parent / HOST


def analyze(root: Path, *, cut: str | None = None) -> dict:
    """The recording's artifacts; its analysis.json (status 'ok', 'failed: ...' or 'not run: ...'); host.json once
    every step passed."""
    from hostview.runsrc import PHASE, SkillRun

    root, point = Path(root), PHASE
    out = artifacts(root)
    out.mkdir(parents=True, exist_ok=True)
    run = read_json(root / "run.json") or {}
    cut = cut or (run.get("record") or {}).get("cut") or "auto"
    info: dict = {"run": str(root), "point": point, "cut_arg": cut, "started": round(time.time(), 3)}

    def done(status: str) -> dict:
        info.update(status=status, ended=round(time.time(), 3))
        (out / "analysis.json").write_text(json.dumps(info, indent=1) + "\n")
        return info

    try:
        w0, w1 = SkillRun(root).window(point)
    except (OSError, ValueError, KeyError) as e:
        return done(f"not run: no window for {point} ({e})")
    info["window"] = [w0, w1]
    try:
        info["cut"] = parse_cut(cut, w1 - w0)
    except ValueError as e:
        return done(f"not run: {e}")
    tp = os.environ.get("ATOM_SYSPROF_TP_BIN") or ""
    if not (tp and os.access(tp, os.X_OK)):
        return done("not run: trace_processor_shell not found (set ATOM_SYSPROF_TP_BIN; the perfetto package would "
                    "download its own, which needs the user's consent)")
    from hostview import source_digest

    info["source_digest"] = source_digest()
    trace = root.parent / TRACE
    py = [sys.executable, "-m", "hostview"]
    cmds = {"export": [*py, "export-run", str(root), "--point", point, "-o", str(trace),
                       *(["--cut", f"{info['cut'][0]:g}:{info['cut'][1]:g}"] if info["cut"] else [])],
            "card": [*py, "card", str(trace)],
            "verdict": [*py, "verdict", str(trace), "-o", str(out)]}
    files = {"export": out / "export.log", "card": out / "card.md", "verdict": out / "verdict.log"}
    info["steps"] = {}
    for step in STEPS:
        t = time.time()
        with open(files[step], "w") as f, open(out / "export.log", "a") as err:
            if step == "export":
                f.write(f"# {' '.join(cmds[step])}\n")
                f.flush()
            rc = subprocess.call(cmds[step], env=_env(), cwd=out, stdout=f,
                                 stderr=subprocess.STDOUT if step == "export" else err)
        info["steps"][step] = {"rc": rc, "s": round(time.time() - t, 1)}
        if step == "export":
            info["export_problems"], info["problems"] = export_problems(files["export"])
        if rc != 0:
            return done(f"failed: {step} exit {rc} (see {files[step].name})")
    (out / "host.json").write_text(json.dumps(host_block(SkillRun(root), trace), indent=1) + "\n")
    return done("ok")


def host_block(src, trace: Path) -> dict:
    """The findings' ``host`` block of the analysed recording ``src`` (a runsrc.SkillRun)."""
    from hostview.query import _rows, _tp

    tp = _tp(str(trace))
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.base")
        cov = _rows(tp, "SELECT family, scope, status, measured FROM atom_coverage ORDER BY family, scope")
    finally:
        tp.close()
    missing = [{"input": f"{c['family']} {c['scope']}".strip(), "status": c["status"]} for c in cov if not c["measured"]]
    if not (src.root.parent / REPORT).is_file():
        missing.append({"input": REPORT, "status": f"not measured: no {REPORT} (l1_report.py writes it from the "
                                                   "scrape): the timeline has no panel tracks"})
    spans = any(c["family"] == "hook" and c["measured"] for c in cov)
    vj = read_json(artifacts(src.root) / "verdict.json") or {}
    tp_state, lost = _drains(src) if spans else (None, None)
    block = {"spans": spans, "clocks": _clocks(src.manifest.get("hosts") or []), "trace": TRACE,
            "card": f"{HOST}/card.md",
            "verdict": {"path": f"{HOST}/verdict.md", "gpu_bound": vj.get("gpu_bound"),
                        "binding_role": vj.get("binding_role"),
                        "failing": [c["id"] for c in vj.get("failing_ranked") or []]},
            "roles": _armed_roles(src), "tp_state": tp_state, "records_lost": lost, "missing": missing,
            "l2_target": None if vj.get("topology_guard") else l2_target(src, vj)}
    if vj.get("topology_guard"):
        block["topology_guard"] = vj["topology_guard"]
    return block


def _clocks(hosts: list[dict]) -> list[dict]:
    """Per host the offsets at the recording's start and end (clocks.table), or null with ``not measured: <why>``."""
    from hostview import clocks

    table, out = clocks.table(hosts), []
    for h in hosts:
        rows = [(h.get("clock") or {}).get(k) or {} for k in ("start", "end")]
        if (c := table.get(h["name"])) is None:
            why = next((r["error"] for r in rows if r.get("error")), "no clock taken")
            out.append({"host": h["name"], "start_us": None, "end_us": None, "uncertainty_us": None,
                        "method": f"not measured: {why}"})
            continue
        out.append({"host": h["name"], "start_us": c["start_us"], "end_us": c["end_us"],
                    "uncertainty_us": c["uncertainty_us"], "method": next((r["method"] for r in rows
                                                                           if r.get("method")), None)})
    return out


def _armed_roles(src) -> list[str]:
    """The roles of the processes whose drain file the collectors found (procs.jsonl), in the catalog's order."""
    from atom_sysprof_catalog import ROLES

    seen = set()
    for _n, d in src.collector_dirs():
        try:
            lines = (d / "procs.jsonl").read_text().splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict) and r.get("drain") and r.get("role"):
                seen.add(r["role"])
    return [r for r in ROLES if r in seen] + sorted(seen - set(ROLES))


def _drains(src) -> tuple[str, int | None]:
    """(the drain headers' tracepoint states, distinct, '; '-joined, the decoder's lost records summed) over every
    drain file of the recording; 'not measured: ...' and None without a drain file."""
    from atom_sysprof_spans import decode
    from drain import DRAIN_GLOB

    states, lost = {}, None
    for _n, d in src.spans_dirs():
        for p in sorted(d.glob(DRAIN_GLOB)):
            r = decode(str(p), headers_only=True)
            lost = (lost or 0) + r["stats"]["lost_total"]
            if r["meta"].get("tp"):
                states.setdefault(r["meta"]["tp"], None)
    return "; ".join(states) or "not measured: no readable drain header", lost


def l2_target(src, vj: dict) -> dict | None:
    """L2's target from the verdict (``vj``, verdict.json): the prefill server and its pacing PP stage when the
    producer binds, else the decode node that fails D6 by the most, else None."""
    def target(server: str | None, role: str, stage, reason: str) -> dict:
        t = src.targets_json().get(server) or {}
        return {"role": role, "instance": urllib.parse.urlsplit(t.get("url") or "").netloc or None,
                "host": t.get("host"), "stage": stage, "reason": reason}

    stage = (vj.get("producer") or {}).get("binding_stage")
    if vj.get("binding_role") == "producer" and stage is not None:
        server = next((s["name"] for s in src.servers() if s["kind"] == "server" and s.get("role") == "prefill"), None)
        return target(server, "prefill", stage, f"the producer binds; PP stage {stage} paces it")
    slow = [c for c in vj.get("criteria") or [] if c["id"] == "D6" and c["pass"] is False]
    if not slow:
        return None
    c = max(slow, key=lambda c: c["value"] or 0)
    tag, _, server = c["scope"].partition("/")  # a node's key, or <node>/<server> on a node of several servers
    node = next((n for n in src.nodes() if n.tag == tag), None)
    server = server or (src.server_of(node) if node is not None else None)
    return target(server, "decode", None, f"decode {c['scope']} fails D6: {c['note']}")

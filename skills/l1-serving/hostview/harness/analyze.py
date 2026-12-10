# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``profile analyze RUN [--point P] [--cut auto|full|A:B] [--uncapped]``: per point, export-run, the card, the verdict
(the trace as its own --spans: its window is the detail cut) and analysis.json into <run>/artifacts/<P>/, each step a
child process under a memory cap.

The cap is a systemd user scope (``systemd-run --user --scope -p MemoryMax=<run.analysis_memory>``). Without a user
systemd manager the analysis runs only with --uncapped, and only when no ATOM server runs on this host (process
titles <prefix>:: or the server entrypoint argv, found by the agent's discover): an analysis that grows unbounded
must not take a server's host memory. An uncapped run is an intrusion of kind 'uncapped analysis' in run.json.
A stdlib RLIMIT_AS cap is not offered: whether trace_processor tolerates one is not known.

--cut auto exports the middle 120 s of the point's window in detail (the whole window aggregated), full the whole
window, A:B those seconds after the window start. trace_processor comes from ATOM_SYSPROF_TP_BIN: the perfetto
package would download its own, which happens only after the user's consent (``profile check`` offers it).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from hostview.harness.transport import AGENT, RUNTIME

SRC = Path(__file__).resolve().parents[2]  # <skill-dir>: holds the package the children import
STEPS = ("export", "card", "verdict")


def read_json(path: Path) -> dict | None:
    try:
        d = json.loads(Path(path).read_text())
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def cap_prefix(memory: str) -> list[str] | None:
    """The memory-cap prefix when a user systemd manager answers, else None."""
    exe = shutil.which("systemd-run")
    if not exe:
        return None
    pre = [exe, "--user", "--scope", "--quiet", "-p", f"MemoryMax={memory}", "--"]
    try:
        r = subprocess.run([*pre, "true"], capture_output=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return pre if r.returncode == 0 else None


def atom_server_here(title_prefix: str = "ATOM") -> str | None:
    """Why this host serves ATOM now (a server by argv or a titled process), else None."""
    try:
        r = subprocess.run([sys.executable, "-I", str(RUNTIME / AGENT), "discover", "--title-prefix", title_prefix],
                           capture_output=True, text=True, timeout=120, check=False)
        d = json.loads(r.stdout.strip().splitlines()[-1])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired) as e:
        return f"this host's processes could not be read ({e})"
    rows = d.get("servers") or []
    if rows:
        s = rows[0]
        return f"an ATOM server runs on this host (pid {s['pid']}: {s.get('title', '')[:80]})"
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


def analyze_point(root: Path, point: str, *, uncapped: bool = False, memory: str = "8G", cut: str | None = None,
                  record: bool = True) -> dict:
    """One point's artifacts; its analysis.json (status 'ok', 'failed: ...' or 'not run: ...')."""
    from hostview.runsrc import SkillRun

    root = Path(root)
    out = root / "artifacts" / point
    out.mkdir(parents=True, exist_ok=True)
    run = read_json(root / "run.json") or {}
    cut = cut or (run.get("record") or {}).get("cut") or "auto"
    info: dict = {"run": str(root), "point": point, "cut_arg": cut, "started": round(time.time(), 3)}
    pending: list[str] = []  # the uncapped intrusion, recorded once the analysis ends (its whole span)

    def done(status: str) -> dict:
        info.update(status=status, ended=round(time.time(), 3))
        (out / "analysis.json").write_text(json.dumps(info, indent=1) + "\n")
        for what in pending:
            _intrusion(root, what, info["started"])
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
    pre = cap_prefix(memory)
    if pre is None:
        if not uncapped:
            return done(f"not run: no systemd user scope for the memory cap (MemoryMax={memory}); run 'profile analyze "
                        f"{root} --uncapped' on a host that serves no ATOM server")
        why = atom_server_here((run.get("record") or {}).get("title_prefix") or "ATOM")
        if why:
            return done(f"not run: --uncapped refused: {why}")
        info["cap"] = "uncapped (no systemd user scope; no ATOM server on this host)"
        if record:
            pending.append(f"uncapped analysis of {point}")
        pre = []
    else:
        info["cap"] = f"systemd-run --user --scope MemoryMax={memory}"
    from hostview import source_digest

    info["source_digest"] = source_digest()
    trace = out / "run.pftrace.gz"
    py = [sys.executable, "-m", "hostview"]
    cmds = {"export": [*py, "export-run", str(root), "--point", point, "-o", str(trace),
                       *(["--cut", f"{info['cut'][0]:g}:{info['cut'][1]:g}"] if info["cut"] else [])],
            "card": [*py, "card", str(trace)],
            "verdict": [*py, "verdict", str(trace), "-o", str(out), "--spans", str(trace)]}  # its window is the cut
    files = {"export": out / "export.log", "card": out / "card.md", "verdict": out / "verdict.log"}
    info["steps"] = {}
    for step in STEPS:
        t = time.time()
        with open(files[step], "w") as f, open(out / "export.log", "a") as err:
            if step == "export":
                f.write(f"# {' '.join(cmds[step])}\n")
                f.flush()
            rc = subprocess.call([*pre, *cmds[step]], env=_env(), cwd=out, stdout=f,
                                 stderr=subprocess.STDOUT if step == "export" else err)
        info["steps"][step] = {"rc": rc, "s": round(time.time() - t, 1)}
        if step == "export":
            info["export_problems"], info["problems"] = export_problems(files["export"])
        if rc != 0:
            return done(f"failed: {step} exit {rc} (see {files[step].name})")
    return done("ok")


def _intrusion(root: Path, what: str, start: float) -> None:
    p = root / "run.json"
    m = read_json(p)
    if m is None:
        return
    m.setdefault("intrusions", []).append({"kind": "uncapped analysis", "start_us": round(start * 1e6),
                                           "end_us": round(time.time() * 1e6), "what": what})
    tmp = p.with_name(f".run.json.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(m, indent=1) + "\n")
    os.replace(tmp, p)


def spawn_bg(root: Path, point: str) -> int:
    """analyze = bg: the point's analysis in its own session while the next point runs."""
    log = Path(root) / "artifacts" / point / "analyze-bg.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "ab") as f:
        p = subprocess.Popen([sys.executable, "-m", "hostview", "profile", "analyze", str(root), "--point", point],
                             stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
                             env=_env(), cwd=log.parent)
    return p.pid


def points_of(root: Path) -> list[str]:
    sw = read_json(Path(root) / "sweep.json") or {}
    rows = [r["point"] for r in sw.get("rows") or [] if (Path(root) / "points" / r["point"]).is_dir()]
    return rows or sorted(p.name for p in (Path(root) / "points").glob("*") if (p / "sysprof-point.json").exists())


def write_findings(root: Path) -> Path:
    """findings.md: what each point's card and verdict say, and the handoff block (layer sysprof)."""
    root = Path(root)
    run = read_json(root / "run.json") or {}
    rows, viewers, lines = [], [], [f"# sysprof {run.get('run')}", ""]
    for p in points_of(root):
        a = read_json(root / "artifacts" / p / "analysis.json") or {}
        pj = read_json(root / "points" / p / "sysprof-point.json") or {}
        a["status"] = a.get("status") or f"not run: no analysis yet (profile analyze {root} --point {p})"
        pj["status"] = pj.get("status") or "not recorded: no sysprof-point.json"
        rows.append({"point": p, "status": pj["status"], "analysis": a["status"],
                     "card": f"artifacts/{p}/card.md", "verdict": f"artifacts/{p}/verdict.md"})
        if (root / "artifacts" / p / "run.pftrace.gz").exists():
            viewers.append({"path": f"artifacts/{p}/run.pftrace.gz",
                            "open_with": "Perfetto UI (https://ui.perfetto.dev)"})
        lines.append(f"- {p}: point {pj['status']}; analysis {a['status']}")
    clocks = [{**(h.get("clock") or {}).get("start", {}), "host": h["name"]} for h in run.get("hosts") or []]
    for c in clocks:  # a clock not taken keeps its row, with the cause as its method
        if c.get("offset_us") is None:
            c.update(uncertainty_us=None, method=f"not measured: {c.get('error') or 'no clock taken'}")
    block = {"layer": "sysprof", "run": run.get("run"), "mode": run.get("mode"), "points": rows,
             "clock_offsets": [{k: c.get(k) for k in ("host", "offset_us", "uncertainty_us", "method")}
                               for c in clocks],
             "intrusions": run.get("intrusions") or [], "viewers": viewers, "notes": run.get("notes") or []}
    lines += ["", ("Every 'not measured', 'not applicable' and 'not judged' line of each card and verdict stands as "
                   "written: an absent input is never a zero or a pass."), "", "```json", json.dumps(block, indent=1),
              "```"]
    p = root / "findings.md"
    p.write_text("\n".join(lines) + "\n")
    return p

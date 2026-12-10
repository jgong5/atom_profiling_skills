# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``python -m hostview profile <command>``: the harness's command line (stdlib only except ``analyze``).

  init (--discover HOST[=EXEC] ... | --launch [--url U] -- ARGV | --observe) -o SPEC   draft a spec
  env --node N [--spans-root DIR] [--roles R]    the hook env for servers the user starts (attach mode)
  plan SPEC [--json] [--no-probe]                what a run starts, occupies and costs; exit 3 until confirmed
  check SPEC [--json]                            read-only preconditions; exit 1 on a refusal
  run SPEC [--confirm] [--authority TEXT] [--detach]   a run; exit 3 without the gate's confirmation
  observe SPEC --point P [--aiperf-dir D] [--wait-s S] [--confirm]   one point of the user's AIPerf
  resume RUN [--spec SPEC] [--detach]            continue a run whose driver died
  status RUN [--json] [--agents]                 point, phase, stop rule, observers
  down RUN                                       stop the run's driver, or tear its run down
  analyze RUN [--point P] [--cut auto|full|A:B] [--uncapped]   export, card, verdict, analysis.json
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from hostview.harness import spec as specmod
from hostview.harness.transport import RUNTIME, AgentError, Where

GATE_EXIT = 3


def _load(path: str) -> dict | None:
    try:
        return specmod.load(path)
    except specmod.SpecError as e:
        print(f"spec {path}:", file=sys.stderr)
        for p in e.problems:
            print(f"  - {p}", file=sys.stderr)
        return None


def _confirmed(spec: dict, a) -> tuple[str, str] | None:
    """(how, authority) when the gate is satisfied, else None."""
    if getattr(a, "confirm", False):
        return "--confirm", getattr(a, "authority", None) or "confirmed by the user after the plan"
    if spec["gate"]["confirm"] == "given":
        return "given", spec["gate"]["authority"]
    return None


def cmd_plan(a) -> int:
    from hostview.harness.plan import plan, render

    spec = _load(a.spec)
    if spec is None:
        return 2
    p = plan(spec, probe=not a.no_probe, growth_s=a.growth_s)
    print(json.dumps(p, indent=1) if a.json else render(p))
    return 0 if spec["gate"]["confirm"] == "given" else GATE_EXIT


def cmd_check(a) -> int:
    from hostview.harness.plan import check

    spec = _load(a.spec)
    if spec is None:
        return 2
    rows = check(spec)
    if a.json:
        print(json.dumps(rows, indent=1))
    else:
        for r in rows:
            mark = {True: "ok", False: "REFUSED", None: "note"}[r["ok"]]
            print(f"[{mark}] {r['what']}: {r['text']}")
    return 1 if any(r["ok"] is False for r in rows) else 0


def _new_run(spec: dict, spec_path: str, how: str, authority: str):
    from hostview.harness.driver import Driver

    t = time.time()
    while True:  # one run dir per second at most: {utc} names it
        s = specmod.resolve(spec, specmod.utc_stamp(t))
        root = Path(s["run"]["dir"])
        if not root.exists():
            break
        if "{utc}" not in spec["run"]["dir"]:
            raise FileExistsError(f"{root} exists: put {{utc}} in [run] dir or remove it")
        t += 1
    d = Driver(s, root, spec_path=str(Path(spec_path).resolve()))
    d.create(how, authority)
    return d


def cmd_run(a) -> int:
    spec = _load(a.spec)
    if spec is None:
        return 2
    if spec["run"]["mode"] == "observe":
        print("mode = 'observe': use 'profile observe <spec> --point P'", file=sys.stderr)
        return 2
    gate = _confirmed(spec, a)
    if gate is None:
        from hostview.harness.plan import plan, render

        print(render(plan(spec, probe=False)))
        print("\nnot started: the gate needs the user's confirmation (--confirm) or [gate] confirm = 'given'",
              file=sys.stderr)
        return GATE_EXIT
    d = _new_run(spec, a.spec, *gate)
    print(f"run: {d.root}", flush=True)
    if a.detach:
        return detach(d.root)
    return d.run()


def cmd_observe(a) -> int:
    spec = _load(a.spec)
    if spec is None:
        return 2
    if spec["run"]["mode"] != "observe":
        print(f"mode = {spec['run']['mode']!r}: 'profile observe' needs mode = 'observe'", file=sys.stderr)
        return 2
    gate = _confirmed(spec, a)
    if gate is None:
        print("not started: the gate needs the user's confirmation (--confirm) or [gate] confirm = 'given'",
              file=sys.stderr)
        return GATE_EXIT
    if not specmod.NAME.fullmatch(a.point):
        print(f"--point {a.point!r}: letters, digits and _.@%+- only", file=sys.stderr)
        return 2
    d = _new_run(spec, a.spec, *gate)
    print(f"run: {d.root}", flush=True)
    return d.observe(a.point, a.aiperf_dir, a.wait_s)


def _driver_for(root: Path, spec_path: str | None):
    from hostview.harness.driver import Driver, read_json

    m = read_json(root / "run.json")
    if m is None:
        raise SystemExit(f"{root}: no run.json")
    sp = spec_path or m.get("spec_path")
    if not sp or not Path(sp).exists():
        sp = str(root / "spec.toml")
        print(f"the original spec is gone: {sp} (env values redacted) stands in", file=sys.stderr)
    spec = _load(sp)
    if spec is None:
        raise SystemExit(2)
    s = specmod.resolve(spec, m.get("utc") or root.name.removeprefix("sysprof-"), m.get("cwd"))
    if Path(s["run"]["dir"]).resolve() != root.resolve():
        s["run"]["dir"] = str(root)
        for rows in (s["hosts"], s["nodes"]):
            for r in rows:
                r["run_dir"] = next((x["run_dir"] for x in m.get("hosts", []) + m.get("nodes", [])
                                     if x["name"] == r["name"] and x.get("run_dir")), str(root))
    return Driver(s, root, spec_path=sp)


def cmd_resume(a) -> int:
    from hostview.harness.driver import DONE, driver_alive

    root = Path(a.run).resolve()
    live = driver_alive(root)
    if live:
        print(f"{root}: its driver still runs (pid {live['driver_pid']}, phase {live.get('phase')})", file=sys.stderr)
        return 1
    d = _driver_for(root, a.spec)
    if d.m.get("status") in DONE:
        if (d.m.get("teardown") or {}).get("ended"):
            print(f"{root}: the run is {d.m['status']}; nothing to resume")
            return 0
        print(f"{root}: the run is {d.m['status']} but its driver died before its teardown ended: finishing the "
              "teardown")
        d.say("resume: finishing the teardown the dead driver left")
        d.teardown(f"teardown finished by resume (the run is {d.m['status']})")
        d.state("done")
        return 0
    if d.mode == "observe":
        print(f"{root}: an observe run is one user-driven point: start a new one", file=sys.stderr)
        return 2
    if a.detach:
        return detach(root)
    d.say(f"resume (status was {d.m.get('status')})")
    d.resume_prepare()
    return d.run()


def detach(root: Path) -> int:
    """`profile resume <run>` in the background: a systemd user unit when one answers, else its own session."""
    from hostview.harness.analyze import SRC

    argv = [sys.executable, "-m", "hostview", "profile", "resume", str(root)]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(SRC), env.get("PYTHONPATH")]))
    sd = shutil.which("systemd-run")
    if sd and subprocess.run([sd, "--user", "--scope", "--quiet", "true"], capture_output=True,
                             check=False).returncode == 0:
        unit = f"atom-sysprof-{root.name}".replace("+", "-")
        keep = ("PYTHONPATH", "PATH", "ATOM_SYSPROF_TP_BIN", "HOME", "LANG")
        cmd = [sd, "--user", "--quiet", "--collect", f"--unit={unit}", f"--working-directory={root}",
               *[f"--setenv={k}={env[k]}" for k in keep if k in env], "--", *argv]
        r = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if r.returncode == 0:
            print(f"detached: systemd user unit {unit}; follow with: profile status {root}")
            return 0
        print(f"systemd-run failed ({r.stderr.strip()[-200:]}): own session instead", file=sys.stderr)
    with open(root / "driver.out", "ab") as f:
        p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=root,
                             start_new_session=True)
    print(f"detached: pid {p.pid} in its own session; follow with: profile status {root}")
    return 0


def cmd_status(a) -> int:
    from hostview.harness.driver import driver_alive, read_json

    root = Path(a.run).resolve()
    m, st, sw = (read_json(root / f) or {} for f in ("run.json", "state.json", "sweep.json"))
    if not m:
        print(f"{root}: no run.json", file=sys.stderr)
        return 1
    live = driver_alive(root)
    out = {"run": str(root), "mode": m.get("mode"), "status": m.get("status"), "phase": st.get("phase"),
           "point": st.get("point"), "heartbeat_age_s": round(time.time() - st["heartbeat"], 1) if st.get("heartbeat")
           else None, "driver": (f"pid {live['driver_pid']} alive" if live else "not running (on this host)"),
           "rows": sw.get("rows", []), "stop": sw.get("stop"), "throughput_source": sw.get("throughput_source"),
           "notes": (m.get("notes") or [])[-10:]}
    if a.agents:
        out["processes"] = {}
        d = _driver_for(root, None)
        for w in d.places():
            try:
                out["processes"][w.label] = w.call("status", timeout=60).get("processes")
            except AgentError as e:
                out["processes"][w.label] = str(e)
    if a.json:
        print(json.dumps(out, indent=1))
        return 0
    print(f"{out['run']}: {out['status']} ({out['mode']}); phase {out['phase']} {out['point'] or ''}; driver "
          f"{out['driver']}; heartbeat {out['heartbeat_age_s']} s ago")
    for r in out["rows"]:
        print(f"  {r['point']}: {r['status']}; tok/s {r.get('tok_s')}, AIPerf {r.get('aiperf_total_tok_s')}, "
              f"errors {r.get('errors')} ({r.get('error_rate')})")
    if out["stop"]:
        print(f"  stop: {out['stop'].get('rule') or 'none'}: {out['stop'].get('reason')}")
    for n in out["notes"]:
        print(f"  note: {n}")
    for w, rows in (out.get("processes") or {}).items():
        for r in rows if isinstance(rows, list) else [{"what": rows}]:
            print(f"  {w}: {r.get('what')} {r.get('name', '')} alive={r.get('alive')}")
    return 0


def cmd_down(a) -> int:
    from hostview.harness.driver import driver_alive

    root = Path(a.run).resolve()
    live = driver_alive(root)
    if live:
        os.kill(live["driver_pid"], signal.SIGTERM)
        print(f"SIGTERM to the driver (pid {live['driver_pid']}); it tears down")
        end = time.monotonic() + a.wait_s
        while driver_alive(root) and time.monotonic() < end:
            time.sleep(1)
        if driver_alive(root):
            print(f"the driver still runs after {a.wait_s:g} s", file=sys.stderr)
            return 1
        return 0
    d = _driver_for(root, a.spec)
    d.say("down: the driver is not running: teardown from here")
    d.teardown("down by the user")
    d.m["status"] = d.m.get("status") if d.m.get("status") in ("done", "stopped") else "down"
    d.save()
    d.state("done")
    return 0


def cmd_analyze(a) -> int:
    from hostview.harness import analyze

    root = Path(a.run).resolve()
    m = analyze.read_json(root / "run.json")
    if m is None:
        print(f"{root}: no run.json (a sysprof run dir)", file=sys.stderr)
        return 2
    points = [a.point] if a.point else analyze.points_of(root)
    worst = 0
    for p in points:
        r = analyze.analyze_point(root, p, uncapped=a.uncapped, memory=a.memory or m.get("analysis_memory") or "8G",
                                  cut=a.cut)
        print(f"{p}: {r['status']}" + (f" -> {root / 'artifacts' / p}" if r["status"] == "ok" else ""))
        worst = max(worst, 0 if r["status"] == "ok" else 2 if r["status"].startswith("not run") else 1)
    analyze.write_findings(root)
    return worst


def cmd_env(a) -> int:
    if not specmod.NAME.fullmatch(a.node):
        print(f"--node {a.node!r}: letters, digits and _.@%+- only", file=sys.stderr)
        return 2
    root = Path(a.spans_root or "atomprof_spans").resolve()
    print(f"export PYTHONPATH={shlex.quote(str(RUNTIME))}${{PYTHONPATH:+:$PYTHONPATH}}")
    print(f"export ATOM_SYSPROF_SPANS=1 ATOM_SYSPROF_SPANS_DIR={shlex.quote(str(root / a.node))}"
          "   # stable across runs, not per run")
    if a.roles:
        print(f"export ATOM_SYSPROF_ROLES={shlex.quote(a.roles)}")
    else:
        print("# optional: export ATOM_SYSPROF_ROLES=pp_head,pp_stage,runner,pd_send,engine_core")
    print("# recommended: export ATOM_ENABLE_METRICS_DEVICE_TIMER=1 OFFLOAD_PROFILE=1")
    print("# AIPerf run by the user (observe mode): export AIPERF_SERVER_METRICS_COLLECTION_INTERVAL=10")
    print(f"# in a container: -v {root}:{root} -v <run-root>:<run-root> --cap-add SYS_PTRACE")
    print("# recording stops only by relaunching without these: drains have no size cap and no runtime off switch")
    return 0


def _host_arg(x: str) -> tuple[str, list[str]]:
    name, _, ex = x.partition("=")
    if ex:
        return name, shlex.split(ex)
    local = name in ("local", "localhost", socket.gethostname())
    return name, [] if local else ["ssh", "-o", "BatchMode=yes", name]


def cmd_init(a) -> int:
    from hostview.harness.plan import agentlib

    if Path(a.out).exists() and not a.force:
        print(f"{a.out} exists (--force to replace it)", file=sys.stderr)
        return 1
    d: dict = {"run": {"dir": "atomprof_runs/sysprof-{utc}"}, "gate": {"confirm": "ask"}, "record": {},
               "load": {"aiperf": ["aiperf"], "args": [
                   "--endpoint-type", "chat", "--endpoint", "/v1/chat/completions", "--streaming", "--model", "<model>",
                   "--tokenizer", "<model>", "--use-server-token-count", "--no-gpu-telemetry", "<workload flags>"],
                   "warmup": ["--warmup-request-count", "64"],
                   "env": {"AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT": "300", "AIPERF_HTTP_TCP_USER_TIMEOUT": "900000"},
                   "duration_s": 1200.0},
               "sweep": {"concurrency": [32, 64, 128]}, "hosts": [], "nodes": [], "servers": [], "services": [],
               "launchers": [], "router": None}
    if a.launch:
        argv = a.argv
        if not argv:
            print("--launch: the server command after --", file=sys.stderr)
            return 2
        lib = agentlib()
        role = lib.kv_role(argv)["role"] or "standalone"
        port = lib.opt(argv, ("--server-port",)) or "8000"
        d["run"]["mode"] = "launch"
        d["hosts"] = [{"name": "local", "exec": []}]
        d["nodes"] = [{"name": a.node or "local", "host": "local", "exec": []}]
        d["servers"] = [{"name": "server0" if role == "standalone" else role, "role": role, "node": a.node or "local",
                         "url": a.url or f"http://127.0.0.1:{port}", "launch": argv, "ready": "completion"}]
    elif a.discover:
        d["run"]["mode"] = "attach"
        n = {"prefill": 0, "decode": 0, "standalone": 0}
        for x in a.discover:
            name, ex = _host_arg(x)
            d["hosts"].append({"name": name, "exec": ex})
            d["nodes"].append({"name": name, "host": name, "exec": []})
            try:
                found = Where(name, ex, "python3", "/", installed=False).call("discover", {}, timeout=120)
            except (AgentError, ValueError) as e:
                print(f"discover on {name}: {e}", file=sys.stderr)
                return 1
            addr = "127.0.0.1" if not ex else name
            for s in found.get("servers", []):
                role = specmod.ROLES.get((s.get("kv") or {}).get("role") or "", "standalone")
                sname = role if role == "prefill" and not n["prefill"] else f"{role}{n[role]}"
                n[role] += 1
                row = {"name": sname, "role": role, "node": name, "url": f"http://{addr}:{s.get('port')}"}
                if (s.get("log") or {}).get("kind") == "file":
                    row["log"] = s["log"]["path"]
                d["servers"].append(row)
            for r in found.get("routers", [])[:1]:
                d["router"] = {"node": name, "url": f"http://{addr}:{r['port']}",
                               "metrics": f"http://{addr}:{r['prometheus_port']}/metrics"}
        if not d["servers"]:
            print("no ATOM server found: write an observe or launch spec instead", file=sys.stderr)
    else:
        d["run"]["mode"] = "observe"
        d["hosts"] = [{"name": "local", "exec": []}]
        d["nodes"] = [{"name": "local", "host": "local", "exec": []}]
    if d["run"]["mode"] == "observe":
        d.pop("sweep")
    text = specmod.dump(d, {"load": "AIPerf: the workload flags; the harness sets --url, --concurrency, "
                                    "--benchmark-duration, --slice-duration and the artifact dir",
                            "node": "one pid namespace = one collector; a container: exec = [\"docker\", \"exec\", "
                                    "\"-i\", \"<ctr>\"]"})
    Path(a.out).write_text(text)
    print(f"wrote {a.out} (mode {d['run']['mode']}): edit [load] and [sweep], then 'profile plan {a.out}'")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hostview profile", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init", help="draft a spec")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--discover", nargs="+", metavar="HOST[=EXEC]", help="find running ATOM servers (attach spec)")
    g.add_argument("--launch", action="store_true", help="a launch-mode spec of the command after --")
    g.add_argument("--observe", action="store_true", help="an observe-mode spec")
    p.add_argument("--node", help="launch: the node name")
    p.add_argument("--url", help="launch: the server's URL")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_init)
    p = sub.add_parser("env", help="the hook env for servers the user starts")
    p.add_argument("--node", required=True)
    p.add_argument("--spans-root")
    p.add_argument("--roles")
    p.set_defaults(fn=cmd_env)
    p = sub.add_parser("plan", help="what a run starts, occupies and costs (exit 3 until confirmed)")
    p.add_argument("spec")
    p.add_argument("--json", action="store_true")
    p.add_argument("--no-probe", action="store_true", help="no discover / disk probes on the nodes")
    p.add_argument("--growth-s", type=float, default=10.0, help="s over which the spans dirs' growth is measured")
    p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("check", help="read-only preconditions")
    p.add_argument("spec")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_check)
    for name in ("run", "observe"):
        p = sub.add_parser(name)
        p.add_argument("spec")
        p.add_argument("--confirm", action="store_true", help="the user confirmed the plan")
        p.add_argument("--authority", help="who or what confirmed it (recorded)")
        p.set_defaults(fn=cmd_run if name == "run" else cmd_observe)
        if name == "run":
            p.add_argument("--detach", action="store_true")
        else:
            p.add_argument("--point", required=True)
            p.add_argument("--aiperf-dir", help="the AIPerf --output-artifact-dir (default <run>/points/<P>/aiperf)")
            p.add_argument("--wait-s", type=float, default=3600.0, help="how long to wait for the profiling phase")
    p = sub.add_parser("resume")
    p.add_argument("run")
    p.add_argument("--spec", help="the spec (default: the one run.json names)")
    p.add_argument("--detach", action="store_true")
    p.set_defaults(fn=cmd_resume)
    p = sub.add_parser("status")
    p.add_argument("run")
    p.add_argument("--json", action="store_true")
    p.add_argument("--agents", action="store_true", help="also ask each place what runs")
    p.set_defaults(fn=cmd_status)
    p = sub.add_parser("down")
    p.add_argument("run")
    p.add_argument("--spec")
    p.add_argument("--wait-s", type=float, default=900.0)
    p.set_defaults(fn=cmd_down)
    p = sub.add_parser("analyze")
    p.add_argument("run")
    p.add_argument("--point")
    p.add_argument("--cut", help="auto (middle 120 s) | full | A:B (default: the run's [record] cut)")
    p.add_argument("--uncapped", action="store_true", help="no memory cap: only on a host that serves no ATOM server")
    p.add_argument("--memory", help="the cap (default 8G)")
    p.set_defaults(fn=cmd_analyze)
    rest = []
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1:]
    a = ap.parse_args(argv)
    a.argv = rest
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())

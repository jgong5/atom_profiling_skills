# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``python -m hostview``: record the host view of one AIPerf phase, export it, print its card, query it, compare
runs, judge a phase, serve it.

  init (--discover HOST[=EXEC] ... | --observe) -o SPEC   draft a spec (servers discovered on this host only; the
                                                 recording's pre-check finds another host's), print the analysis
                                                 dependency rows; runs nothing remote
  env --node N [--spans-root DIR] [--roles R]    the hook env for servers the user starts (span mode)
  env --check PID                                whether a running server's env loads the hook (this pid namespace):
                                                 exit 1 with the pre-check's refusal when its PYTHONPATH lacks the
                                                 runtime dir, 2 when not told (environ unreadable, or another
                                                 sitecustomize before the runtime dir)
  plan SPEC [--json]                             what a recording starts, from the spec alone; exit 3 until confirmed
  record RUN_DIR --spec SPEC [--aiperf-dir D] [--wait-s S] [--growth-s S] --confirm
                                                 RUN_DIR/host over the user's AIPerf profiling phase: the runtime
                                                 installed, the read-only pre-check (a refusal stops it), observers,
                                                 collectors over the phase, clocks at both ends, log slices, the pack;
                                                 exits once that is done; exit 3 without the consent
  status RUN_DIR [--json] [--agents]             phase, recorder, observers
  stop RUN_DIR                                   stop the recorder (it tears down and packs), or tear down from here
  analyze RUN_DIR [--cut auto|full|A:B]          artifacts/l1_timeline.pftrace.gz; artifacts/host/: card, verdict,
                                                 host.json (the findings' host block)

The recording commands import the standard library only; the card and every number in it are SQL views in
``sql/atom``, which the analysis commands load into trace_processor.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from atom_sysprof_catalog import ROLES
from hostview.harness import spec as specmod
from hostview.harness.transport import RUNTIME, AgentError, Where
from hostview.overlay import overlay_problems
from hostview.query import _rows, _tp, sql_packages, thresholds

GATE_EXIT = 3


def cmd_card(args) -> int:
    tp = _tp(args.trace)
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.card")
        rows = _rows(tp, "SELECT * FROM atom_card ORDER BY ord, section = 'finding'")  # findings after a tie
    finally:
        tp.close()
    if args.json:
        print(json.dumps(rows, indent=1))
        return 0
    print(f"# Bottleneck card: {Path(args.trace).name}\n")
    for p in overlay_problems():
        print(f"> {p}\n")
    section = None
    for r in rows:
        if r["section"] != section:
            section = r["section"]
            print(f"\n## {section}\n\n| item | value | note |\n|---|---|---|")
        print(f"| {r['item']} | {r['value']} | {r['note'] or ''} |")
    return 0


def cmd_query(args) -> int:
    tp = _tp(args.trace)
    try:
        for m in args.include:
            tp.query(f"INCLUDE PERFETTO MODULE {m}")
        rows = _rows(tp, args.sql)
    finally:
        tp.close()
    if args.json:
        print(json.dumps(rows, indent=1, default=str))
        return 0
    if not rows:
        print("(no rows)")
        return 0
    cols = list(rows[0])
    print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(f"{r[c]:.4g}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
    return 0


def cmd_serve(args) -> int:
    """Run trace_processor's HTTP RPC; open https://ui.perfetto.dev and it attaches."""
    tp_bin = os.environ.get("ATOM_SYSPROF_TP_BIN")
    if not tp_bin:
        print("set ATOM_SYSPROF_TP_BIN to a trace_processor_shell binary", file=sys.stderr)
        return 2
    # v59: server http --port N (--http-port is gone); 127.0.0.1 unless --ip-address says otherwise
    cmd = [tp_bin, "server", "http", "--port", str(args.port), "--ip-address", args.ip_address,
           *(x for pkg in sql_packages() for x in ("--add-sql-package", pkg)), args.trace]
    print(" ".join(cmd), file=sys.stderr)
    return subprocess.call(cmd)


def cmd_compare(args) -> int:
    from hostview.compare import main_compare

    return main_compare(args)


def cmd_verdict(args) -> int:
    from hostview.verdict import main_verdict

    return main_verdict(args)


MODULE_CMDS = ("capacity", "sessions", "storeload")  # their own CLIs: = python -m hostview.<name>


def cmd_module(args) -> int:
    import importlib

    return importlib.import_module(f"hostview.{args.cmd}").main(args.rest)


def cmd_export_run(args) -> int:
    from hostview.export.run import run_arguments

    return run_arguments(args)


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
    from hostview.record import plan, render

    spec = _load(a.spec)
    if spec is None:
        return 2
    p = plan(spec)
    print(json.dumps(p, indent=1) if a.json else render(p))
    return 0 if spec["gate"]["confirm"] == "given" else GATE_EXIT


def cmd_record(a) -> int:
    from hostview.record import Driver

    spec = _load(a.spec)
    if spec is None:
        return 2
    gate = _confirmed(spec, a)
    if gate is None:
        print("not started: recording needs the user's consent (--confirm) or [gate] confirm = 'given'",
              file=sys.stderr)
        return GATE_EXIT
    root = Path(a.run_dir).resolve() / "host"
    if root.exists():
        print(f"{root} exists: one recording per run dir", file=sys.stderr)
        return 1
    d = Driver(specmod.resolve(spec, a.run_dir), root, spec_path=str(Path(a.spec).resolve()))
    d.create(*gate)
    print(f"recording: {root} (log {root / 'record.log'})", flush=True)
    return d.record(a.aiperf_dir, a.wait_s, a.growth_s)


def _driver_for(root: Path, spec_path: str | None):
    """The recorder of ``root`` (<run_dir>/host) rebuilt from its spec and run.json."""
    from hostview.record import Driver, read_json

    m = read_json(root / "run.json")
    if m is None:
        raise SystemExit(f"{root}: no run.json")
    sp = spec_path or m.get("spec_path")
    if not sp or not Path(sp).exists():
        sp = str(root / "spec.toml")
        print(f"the original spec is gone: {sp} stands in", file=sys.stderr)
    spec = _load(sp)
    if spec is None:
        raise SystemExit(2)
    if Path(sp).resolve() != (root / "spec.toml").resolve():  # the recording's copy is already resolved
        spec = specmod.resolve(spec, root.parent, m.get("cwd"))
    return Driver(spec, root, spec_path=sp)


def cmd_status(a) -> int:
    from hostview.record import driver_alive, read_json

    root = Path(a.run_dir).resolve() / "host"
    m, st = (read_json(root / f) or {} for f in ("run.json", "state.json"))
    if not m:
        print(f"{root}: no run.json", file=sys.stderr)
        return 1
    live = driver_alive(root)
    out = {"run": str(root), "status": m.get("status"), "phase": st.get("phase"),
           "heartbeat_age_s": round(time.time() - st["heartbeat"], 1) if st.get("heartbeat") else None,
           "recorder": (f"pid {live['driver_pid']} alive" if live else "not running (on this host)"),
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
    print(f"{out['run']}: {out['status']}; phase {out['phase']}; recorder {out['recorder']}; "
          f"heartbeat {out['heartbeat_age_s']} s ago")
    for n in out["notes"]:
        print(f"  note: {n}")
    for w, rows in (out.get("processes") or {}).items():
        for r in rows if isinstance(rows, list) else [{"what": rows}]:
            print(f"  {w}: {r.get('what')} {r.get('name', '')} alive={r.get('alive')}")
    return 0


def cmd_stop(a) -> int:
    from hostview.record import driver_alive

    root = Path(a.run_dir).resolve() / "host"
    live = driver_alive(root)
    if live:
        os.kill(live["driver_pid"], signal.SIGTERM)
        print(f"SIGTERM to the recorder (pid {live['driver_pid']}); it tears down and packs")
        end = time.monotonic() + a.wait_s
        while driver_alive(root) and time.monotonic() < end:
            time.sleep(1)
        if driver_alive(root):
            print(f"the recorder still runs after {a.wait_s:g} s", file=sys.stderr)
            return 1
        return 0
    d = _driver_for(root, a.spec)
    d.say("stop: the recorder is not running: teardown from here")
    d.teardown()
    d.m["status"] = d.m.get("status") if d.m.get("status") in ("done", "stopped") else "down"
    d.save()
    d.state("done")
    return 0


def cmd_analyze(a) -> int:
    from hostview import analyze

    root = Path(a.run_dir).resolve() / "host"
    if analyze.read_json(root / "run.json") is None:
        print(f"{root}: no run.json (not a recording)", file=sys.stderr)
        return 2
    r = analyze.analyze(root, cut=a.cut)
    print(f"{r['status']}" + (f" -> {root.parent / analyze.TRACE}, {analyze.artifacts(root)}"
                              if r["status"] == "ok" else ""))
    return 0 if r["status"] == "ok" else 2 if r["status"].startswith("not run") else 1


def _env_check(pid: int) -> int:
    """A running server's hook env, read by the agent's snapshot in this pid namespace: 0 when it loads the hook, 1
    refused (the pre-check's words), 2 not read or not told (another sitecustomize first)."""
    from hostview.record import hook_refusal

    name = f"pid {pid}"
    try:
        hook = Where("local", [], sys.executable, str(RUNTIME.parent)).call("snapshot", {"pid": pid},
                                                                             timeout=120).get("hook") or {}
    except (AgentError, ValueError) as e:
        print(f"{name}: not checked: {e}", file=sys.stderr)
        return 2
    if hook.get("path_error"):
        print(hook_refusal(name, hook["path_error"]), file=sys.stderr)
        return 1
    if hook.get("armed") is None:
        print(f"{name}: not told: {hook.get('why')}", file=sys.stderr)
        return 2
    if not hook["armed"]:
        print(f"refused: {name} has no hook env: {hook.get('why')}", file=sys.stderr)
        return 1
    print(f"{name}: hook armed ({hook.get('why')}); runtime dir {hook.get('runtime_dir')}")
    return 0


def cmd_env(a) -> int:
    if a.check is not None:
        return _env_check(a.check)
    if not a.node:
        print("--node is required (or --check PID)", file=sys.stderr)
        return 2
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
        print(f"# optional: export ATOM_SYSPROF_ROLES={','.join(r for r, row in ROLES.items() if row['triggers'])}")
    print("# recommended: export ATOM_ENABLE_METRICS_DEVICE_TIMER=1 OFFLOAD_PROFILE=1")
    print("# AIPerf run by the user: export AIPERF_SERVER_METRICS_COLLECTION_INTERVAL=10")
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
    from hostview.record import analysis_rows, draft_rows

    if Path(a.out).exists() and not a.force:
        print(f"{a.out} exists (--force to replace it)", file=sys.stderr)
        return 1
    d: dict = {"gate": {"confirm": "ask"}, "record": {},
               "load": {"aiperf": ["aiperf"], "duration_s": 1200.0}, "hosts": [], "nodes": [], "servers": [],
               "services": [], "router": None}
    if a.discover:
        taken: set[str] = set()
        for x in a.discover:
            name, ex = _host_arg(x)
            d["hosts"].append({"name": name, "exec": ex})
            d["nodes"].append({"name": name, "host": name, "exec": []})
            if ex:  # nothing runs on another host before the user's consent
                print(f"discover on {name}: not run (the runtime reaches it only in a consented recording): the "
                      "recording's pre-check finds its servers and router and fills their rows", file=sys.stderr)
                continue
            try:  # this host: the skill's own runtime
                found = Where(name, [], "python3", str(RUNTIME.parent)).call("discover", {}, timeout=120)
            except (AgentError, ValueError) as e:
                print(f"discover on {name}: {e}", file=sys.stderr)
                return 1
            servers, routers = draft_rows(found, name, "127.0.0.1", taken)
            d["servers"] += servers
            if routers and not d["router"]:
                d["router"] = routers[0]
        if not d["servers"] and all(not h["exec"] for h in d["hosts"]):
            print("no ATOM server found: add [[server]] rows by hand", file=sys.stderr)
    else:
        d["hosts"] = [{"name": "local", "exec": []}]
        d["nodes"] = [{"name": "local", "host": "local", "exec": []}]
    text = specmod.dump(d, {"load": "the user's AIPerf: its command and benchmark duration",
                            "node": "one pid namespace = one collector; a container: exec = [\"docker\", \"exec\", "
                                    "\"-i\", \"<ctr>\"]"})
    Path(a.out).write_text(text)
    print(f"wrote {a.out}: edit [load], then 'hostview plan {a.out}'")
    for r in analysis_rows():
        print(f"[{'ok' if r['ok'] else 'missing'}] {r['what']}: {r['text']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in MODULE_CMDS:  # every argument is the module's, --help too
        import importlib

        return importlib.import_module(f"hostview.{argv[0]}").main(argv[1:])
    ap = argparse.ArgumentParser(prog="python -m hostview")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("card", help="print the bottleneck card of a trace")
    p.add_argument("trace")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_card)
    p = sub.add_parser("query", help="run SQL on a trace (atom modules available)")
    p.add_argument("trace")
    p.add_argument("sql")
    p.add_argument("--include", action="append", default=[], help="PerfettoSQL module, e.g. atom.pp")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_query)
    p = sub.add_parser("compare", help="what moved between two traces or L1 run directories (atom_metrics joined on "
                                       "metric + scope); 3+: a wide table")
    p.add_argument("traces", nargs="+", help="two traces or L1 run directories (A B), or more for a wide table vs the "
                                             "first; a run directory without a host view is skipped")
    p.add_argument("--label-a", help="name of A in the output (default: its file stem or directory name)")
    p.add_argument("--label-b", help="name of B")
    p.add_argument("--labels", help="comma-separated names, one per trace")
    p.add_argument("--min-rel", type=float, default=0.03, help="smallest relative change shown (default 0.03)")
    p.add_argument("--top", type=int, default=25, help="rows per section (0 = all)")
    p.add_argument("--stage-ref", help="stage-fit reference JSON (atom.stagefit) for the producer noise band "
                                       "(default: $ATOM_SYSPROF_STAGE_REF)")
    p.add_argument("--decode-ref", help="decode-index reference JSON (decode_index) for the decode noise band "
                                        "(default: $ATOM_SYSPROF_DECODE_REF)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("verdict", help="is the point bound by GPU compute alone: verdict.md + verdict.json; each "
                                       "criterion is one row of hostview/criteria.py: CRITERIA")
    p.add_argument("trace")
    p.add_argument("-o", "--out-dir", required=True)
    p.add_argument("--ceiling", type=float, default=None,
                   help="producer computed tok/s at full steps (default: the run's own: its capacity C, its full-feed "
                        "rate at F = 1, else the stage fit; without them the ceiling and the spare read against it are "
                        "not measured)")
    p.add_argument("--held-ok", type=float, default=None,
                   help=f"D7's decode prefix held threshold (default {thresholds()['held_ok']:g}, calibrated on one "
                        "workload, not derived)")
    p.add_argument("--register", help="a register Markdown file: each failing criterion names the rows (levers) it maps to")
    p.add_argument("--stage-ref", help="atom.stagefit reference JSON: per-token ratio of the producer stages (P7)")
    p.add_argument("--decode-ref", help="decode_index reference JSON: decode node speed index (D6)")
    p.set_defaults(fn=cmd_verdict)
    for name, what in (
        ("capacity", ("capacity ledger of a point: pass-time fit, ceilings A / C / B1 / B2, closed loop, Store shrink "
                      "(TRACE [--run DIR] [--json OUT] [--md OUT] [--hop-us X])")),
        ("sessions", ("session turns: per-request recompute, prefix losses, avoidable prefill (TRACE [TRACE_B] "
                      "[--records F] [--window T0:T1] [--json])")),
        ("storeload", ("Store load path per request from the producer's log (RUN --point P | --window-from E0 "
                       "--window-to E1; [--skip-s S] [--json])")),
    ):
        p = sub.add_parser(name, help=what, add_help=False)
        p.add_argument("rest", nargs=argparse.REMAINDER)
        p.set_defaults(fn=cmd_module)
    p = sub.add_parser("serve", help="serve a trace to the Perfetto UI over trace_processor's HTTP RPC")
    p.add_argument("trace")
    p.add_argument("--port", type=int, default=9001)
    p.add_argument("--ip-address", default="127.0.0.1", help="bind address (default 127.0.0.1)")
    p.set_defaults(fn=cmd_serve)
    p = sub.add_parser("export-run", help="a recording, RUN_DIR/host (run.json and/or nodes/<node>/ dirs) -> one trace")
    p.add_argument("run")
    p.add_argument("--point", help="the phase's label in the trace: include everything the run importer writes")
    p.add_argument("-o", "--out", required=True, help="output .pftrace (.gz compresses)")
    p.add_argument("--window-from", type=float, help="without --point: profiling window start, epoch s")
    p.add_argument("--window-to", type=float, help="without --point: profiling window end, epoch s")
    p.add_argument("--pad", type=float, default=60.0, help="without --point: seconds kept around the window")
    # the options of export/run.py's add_arguments (not imported here: it loads the writer)
    p.add_argument("--cut", action="append", default=[],
                   help="A:B seconds after the window start, repeatable: only these parts in detail (slices, "
                        "samples, thread CPU); the first is the profiling window. Only they are decoded whole.")
    p.add_argument("--aggregate", action=argparse.BooleanOptionalAction, default=None,
                   help="per-second span sums of the whole range ('agg ...' counters, atom.ledger); "
                        "default: on with --cut")
    p.add_argument("--agg-bin", type=int, default=1, help="aggregate bin, whole seconds dividing 60 (default 1)")
    p.add_argument("--agg-jobs", type=int, default=None,
                   help="worker processes for the aggregates and the sample scans (default: CPUs allowed, at most "
                        "8, minus 1; 1 = in-process)")
    p.set_defaults(fn=cmd_export_run)
    p = sub.add_parser("init", help="draft a spec; print the analysis dependency rows")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--discover", nargs="+", metavar="HOST[=EXEC]", help="find running ATOM servers")
    g.add_argument("--observe", action="store_true", help="a spec of the local host, servers added by hand")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_init)
    p = sub.add_parser("env", help="the hook env for servers the user starts (span mode); --check PID: whether a "
                                   "running server's env loads the hook")
    p.add_argument("--node", help="the node the servers run on (required without --check)")
    p.add_argument("--check", type=int, metavar="PID", help="check the env of the running server PID instead")
    p.add_argument("--spans-root")
    p.add_argument("--roles")
    p.set_defaults(fn=cmd_env)
    p = sub.add_parser("plan", help="what a recording starts (exit 3 until confirmed)")
    p.add_argument("spec")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("record", help="RUN_DIR/host over the user's AIPerf profiling phase (exit 3 without consent)")
    p.add_argument("run_dir")
    p.add_argument("--spec", required=True)
    p.add_argument("--confirm", action="store_true", help="the user consented to the plan")
    p.add_argument("--authority", help="who or what consented (recorded)")
    p.add_argument("--aiperf-dir", help="the AIPerf --output-artifact-dir (default <run_dir>/host/aiperf on the load "
                   "node)")
    p.add_argument("--wait-s", type=float, default=3600.0, help="how long to wait for the profiling phase")
    p.add_argument("--growth-s", type=float, default=10.0, help="s over which the pre-check measures the spans dirs' "
                   "growth")
    p.set_defaults(fn=cmd_record)
    p = sub.add_parser("status", help="a recording's phase, recorder and notes")
    p.add_argument("run_dir")
    p.add_argument("--json", action="store_true")
    p.add_argument("--agents", action="store_true", help="also ask each place what runs")
    p.set_defaults(fn=cmd_status)
    p = sub.add_parser("stop", help="end a recording early: the recorder tears down and packs")
    p.add_argument("run_dir")
    p.add_argument("--spec")
    p.add_argument("--wait-s", type=float, default=900.0)
    p.set_defaults(fn=cmd_stop)
    p = sub.add_parser("analyze", help="L1's timeline from the recording, its card, verdict and host.json")
    p.add_argument("run_dir")
    p.add_argument("--cut", help="auto (middle 120 s) | full | A:B (default: the recording's [record] cut)")
    p.set_defaults(fn=cmd_analyze)
    args = ap.parse_args(argv)
    return args.fn(args)

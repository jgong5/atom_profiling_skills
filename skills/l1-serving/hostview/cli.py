# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``python -m hostview``: export a run, print its card, query it, compare runs, judge a point, serve it.

The card and every number in it are SQL views in ``sql/atom``; this module only
loads the trace, runs a view and formats rows.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from hostview.overlay import overlay_problems
from hostview.query import _rows, _tp, sql_packages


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


def cmd_import_kit(args) -> int:
    from hostview.legacy.kit_run import import_kit_run

    for note in import_kit_run(args.run, args.point, args.out):
        print(note)
    return 0



MODULE_CMDS = ("capacity", "pointsum", "sessions", "storeload")  # their own CLIs: = python -m hostview.<name>


def cmd_module(args) -> int:
    import importlib

    return importlib.import_module(f"hostview.{args.cmd}").main(args.rest)


def cmd_convert_kit(args) -> int:
    from hostview import convert

    return convert.main(args.rest)


def cmd_export_run(args) -> int:
    from hostview.export.run import run_arguments

    return run_arguments(args)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "profile":  # the harness: its own command line (stdlib only but its analyze)
        from hostview.harness.cli import main as profile_main

        return profile_main(argv[1:])
    if argv and argv[0] in MODULE_CMDS:  # every argument is the module's, --help too
        import importlib

        return importlib.import_module(f"hostview.{argv[0]}").main(argv[1:])
    if argv and argv[0] == "convert-kit":  # its own CLI too (hostview.convert)
        return cmd_convert_kit(argparse.Namespace(rest=argv[1:]))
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
    p = sub.add_parser("compare", help="what moved between two traces (atom_metrics joined on metric + scope); 3+: a wide table")
    p.add_argument("traces", nargs="+", help="two traces (A B), or more for a wide table vs the first")
    p.add_argument("--label-a", help="name of A in the output (default: its file stem)")
    p.add_argument("--label-b", help="name of B")
    p.add_argument("--labels", help="comma-separated names, one per trace")
    p.add_argument("--min-rel", type=float, default=0.03, help="smallest relative change shown (default 0.03)")
    p.add_argument("--top", type=int, default=25, help="rows per section (0 = all)")
    p.add_argument("--no-kit", action="store_true",
                   help="do not read the run dir the trace names (a kit run's sweep env and launch argv)")
    p.add_argument("--stage-ref", help="stage-fit reference JSON (atom.stagefit) for the producer noise band "
                                       "(default: $ATOM_SYSPROF_STAGE_REF)")
    p.add_argument("--decode-ref", help="decode-index reference JSON (decode_index) for the decode noise band "
                                        "(default: $ATOM_SYSPROF_DECODE_REF)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("verdict", help="is the point bound by GPU compute alone: verdict.md + verdict.json")
    p.add_argument("trace")
    p.add_argument("-o", "--out-dir", required=True)
    p.add_argument("--ceiling", type=float, default=None,
                   help="producer computed tok/s at full steps (default: the run's own: its capacity C, its full-feed "
                        "rate at F = 1, else the stage fit; without them the ceiling and the spare read against it are "
                        "not measured)")
    p.add_argument("--held-ok", type=float, default=None,
                   help="D7's decode prefix held threshold (default 0.73, calibrated on one workload, not derived)")
    p.add_argument("--spans", help="a spans trace of the same point (export-run --cut): judges host pacing (P5) and GC (P9)")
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
        ("pointsum", "a sysprof run's point summary, sysprof-point.json (RUN --point P [--write] [--json])"),
        ("profile", "the harness: init, env, plan, check, run, observe, resume, status, down, analyze (stdlib only)"),
    ):
        p = sub.add_parser(name, help=what, add_help=False)
        p.add_argument("rest", nargs=argparse.REMAINDER)
        p.set_defaults(fn=cmd_module)
    p = sub.add_parser("serve", help="serve a trace to the Perfetto UI over trace_processor's HTTP RPC")
    p.add_argument("trace")
    p.add_argument("--port", type=int, default=9001)
    p.add_argument("--ip-address", default="127.0.0.1", help="bind address (default 127.0.0.1)")
    p.set_defaults(fn=cmd_serve)
    p = sub.add_parser("export-run", help="a run dir (run.json or kit files, and/or sysprof/<node>/ dirs) -> one trace")
    p.add_argument("run")
    p.add_argument("--point", help="the run's point (points/<P>/): include everything the run importer writes")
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
    p = sub.add_parser("convert-kit", add_help=False,
                       help=("one point of a perf-kit run as a sysprof run dir, raw streams symlinked (KIT_RUN "
                             "--point P -o RUN [--cut A:B|window] [--pad S] [--keep] [--interactivity FILE])"))
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(fn=cmd_convert_kit)
    p = sub.add_parser("import-kit", help="convert a perf-kit run directory into a run trace")
    p.add_argument("run")
    p.add_argument("point")
    p.add_argument("out")
    p.set_defaults(fn=cmd_import_kit)
    args = ap.parse_args(argv)
    return args.fn(args)

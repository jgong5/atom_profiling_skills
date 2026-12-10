"""Every host-view function of the system profile at bb41f47 runs on the host fixture: each subcommand, SQL module,
card section and verdict criterion gives rows, or a `not measured` / `not judged` status with its reason.

The fixture runs as the default host view records it (no server launched with the span hook), plus the router's
route counters and the PP head's thread CPU, and is exported with a detail cut, as analyze exports a point. A part
whose input the fixture does not hold (spans, stack samples, tracepoint notes, a ROCm/ATOM#4369 family) names the
coverage family whose `not measured` row the card carries.
"""

import gzip
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

import host_fixture as hf

SKILL = Path(__file__).resolve().parents[2] / "skills" / "l1-serving"
SUBCOMMANDS = ("card", "query", "compare", "verdict", "serve", "export-run", "capacity", "sessions", "storeload")
# module: None when it gives rows on the fixture, else the coverage family that says why it gives none
SQL_MODULES = {
    "agentx": None, "base": None, "capacity": None, "card": None, "classes": None, "cpu": None,
    "cpuprof": "stacks", "decode": None, "decode_bins": None, "gc": "hook", "gpu": None, "headreplay": None,
    "health": None, "hold": None, "ledger": None, "ledger_base": None, "metrics": None, "pdsend": "hook",
    "pdsend_detail": None, "pp": None, "procs": None, "requests": None, "router": None, "scheduler": None,
    "sessions": None, "spans": "hook", "stagefit": "pp-stage", "stages": "hook", "storeload": None,
    "tp": "tracepoints", "tp_summary": "tracepoints", "verdict": None,
}
# section: None when the card has rows in it, else the coverage family that says why it has none
CARD_SECTIONS = {
    "finding": None, "run": None, "producer PP stage": None, "producer PP stage loop (engine metrics)": "pp-stage",
    "PP stage GPU (clock/power)": None, "node GPU active": None, "node GPU (clock/power)": None,
    "head threads (samples)": "stacks", "head threads (CPU)": None,
    "PP stage loops (spans, share of the window)": "hook", "decode loops (spans, share of the window)": "hook",
    "PP stage loops: on-CPU hot functions (samples)": "stacks", "PP stage loops: where they wait (samples)": "stacks",
    "pd-send (spans)": "hook", "router": None,
    "producer CPU": None, "P->D send": None, "pd-send detail": "hook", "admission gates (closed time)": None,
    "deferred free (engine metrics)": None, "GC pauses (engine metrics)": None, "GC pauses (spans)": "hook",
    "head loop (spans, main thread)": "hook", "dispatch (main thread samples)": "stacks",
    "main thread: on-CPU hot functions (all phases)": "stacks",
    "main thread: where it waits (off-CPU samples)": "stacks", "PP stages: own host work (not waiting)": "hook",
    "span targets (hook)": "hook", "decode": None, "router / client health": None, "AgentX handoff": None,
    "request chain (tracepoints)": "tracepoints", "PP pass (tracepoints)": "tracepoints",
    "P->D send exact (tracepoints)": "tracepoints",
    "decode prefix hit per request (tracepoints)": "tracepoints", "capacity": None, "sessions": None,
    "Store load": None, "hand-off hold": None, "PP head (replay)": None, "not measured": None,
}
# the verdict writes C when the client's concurrency binds, S9 otherwise: one of the two
CRITERIA = (*(f"P{i}" for i in range(1, 13)), "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S10", "S11",
            *(f"D{i}" for i in range(1, 8)), "V1", "V2", "V3", "V4")
STATUSES = ("not measured", "not judged", "not decided")


def _env() -> dict:
    env = {k: v for k, v in os.environ.items() if k != "ATOM_SYSPROF_OVERLAY"}
    return {**env, "PYTHONPATH": os.pathsep.join(filter(None, [str(SKILL), env.get("PYTHONPATH")]))}


def _cli(*args, cwd: Path) -> str:
    r = subprocess.run([sys.executable, "-m", "hostview", *map(str, args)], cwd=cwd, env=_env(), capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0, f"{args[0]}: exit {r.returncode}\n{r.stderr[-2000:]}"
    return r.stdout


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    """(run dir, trace, work dir, card rows, verdict criteria): the fixture without the hook env, with route counters
    and the PP head's thread CPU, exported by `export-run --cut`."""
    path = os.environ.get("ATOM_SYSPROF_TP_BIN") or ""
    if not path or not os.access(path, os.X_OK):
        pytest.skip("trace_processor_shell not found (ATOM_SYSPROF_TP_BIN)")
    pytest.importorskip("perfetto", reason="the perfetto package (v59.1) is not importable")
    tmp = tmp_path_factory.mktemp("parity")
    run = hf.build(tmp / "runs")
    for name in ("prefill", "decode0"):
        p = run / "launch" / f"{name}.json"
        launch = json.loads(p.read_text())
        launch["env"].pop("ATOM_SYSPROF_SPANS")
        p.write_text(json.dumps(launch))
    scrape = run / "telemetry" / "scrape.jsonl.gz"  # the router's route counters (the router section)
    rows = [json.loads(x) for x in gzip.decompress(scrape.read_bytes()).splitlines()]
    for r in rows:
        if r["target"] == "router" and "m" in r:
            r["m"]['mesh_route_branch_total{pool="decode",branch="prefix"}'] = r["m"]["mesh_router_requests_total"]
    scrape.write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode()))
    (run / "sysprof" / "P" / "threads").mkdir()  # the thread sampler's file of the PP head (pid 20, head threads)
    (run / "sysprof" / "P" / "threads" / "20.csv").write_text("# clk_tck=100\nepoch,tid,ticks,comm\n" + "".join(
        f"{t:.3f},20,{50 * i},ATOM::EngineCor\n" for i, t in enumerate(hf._seconds(hf.TA, hf.TB))))
    trace = tmp / "run.pftrace"
    _cli("export-run", run, "--point", hf.POINT, "-o", trace, "--cut", "0:180", "--agg-jobs", "1", cwd=tmp)
    card = json.loads(_cli("card", trace, "--json", cwd=tmp))
    _cli("verdict", trace, "-o", tmp / "verdict", cwd=tmp)
    return run, trace, tmp, card, json.loads((tmp / "verdict" / "verdict.json").read_text())["criteria"]


def _not_measured(card: list[dict], family: str) -> list[dict]:
    """The card's `not measured` rows of a coverage family that carry a status."""
    item = re.compile(rf"{re.escape(family)}( \(.*\))?")
    return [r for r in card if r["section"] == "not measured" and item.fullmatch(r["item"])
            and r["note"].startswith("not ")]


def test_parity_subcommands(host):
    run, trace, tmp, card, criteria = host
    assert trace.is_file() and card and criteria  # export-run, card, verdict
    rows = json.loads(_cli("query", trace, "SELECT family, status FROM atom_coverage", "--include", "atom.base",
                           "--json", cwd=tmp))
    assert {r["family"] for r in rows} >= {"scrape", "hook", "tracepoints"}
    assert json.loads(_cli("compare", trace, trace, "--json", cwd=tmp))["rows"]
    _cli("capacity", trace, "--run", run, "--json", tmp / "capacity.json", cwd=tmp)
    cap = json.loads((tmp / "capacity.json").read_text())
    assert cap.get("skipped", "").startswith("no PP stage engine metrics (atom:pp_stage_seconds_total")
    assert _not_measured(card, "pp-stage")  # the same reason on the card
    sessions = json.loads(_cli("sessions", trace, "--json", cwd=tmp))
    assert sessions["points"][0]["summary"]["requests"] > 0
    store = json.loads(_cli("storeload", run, "--point", hf.POINT, "--json", cwd=tmp))
    assert store["status"] == "not measured" and store["reason"]
    assert [c for c in SUBCOMMANDS if c not in _cli("--help", cwd=tmp)] == []


def test_parity_serve(host):
    _, trace, tmp, _, _ = host
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    p = subprocess.Popen([sys.executable, "-m", "hostview", "serve", str(trace), "--port", str(port)], cwd=tmp,
                         env=_env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        deadline = time.monotonic() + 60
        while True:
            assert p.poll() is None, f"serve exited {p.returncode}"
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                assert time.monotonic() < deadline, "serve did not listen within 60 s"
                time.sleep(0.2)
    finally:
        os.killpg(p.pid, signal.SIGKILL)  # serve's trace_processor_shell child too
        p.wait(timeout=30)


def test_parity_sql_modules(host, monkeypatch):
    from hostview import query

    monkeypatch.delenv("ATOM_SYSPROF_OVERLAY", raising=False)
    _, trace, _, card, _ = host
    tp = query._tp(str(trace))
    try:
        for module, family in SQL_MODULES.items():
            sql = (query.SQL_PKG / f"{module}.sql").read_text()
            tables = re.findall(r"CREATE PERFETTO (?:TABLE|VIEW) (atom_\w+)", sql)
            tp.query(f"INCLUDE PERFETTO MODULE atom.{module}")
            n = sum(query._rows(tp, f"SELECT count(*) AS n FROM {t}")[0]["n"] for t in tables)
            assert tables and (n if family is None else _not_measured(card, family)), (module, n, family)
        tp.query("INCLUDE PERFETTO MODULE atom_overlay.patterns")  # the shipped overlay: its slot, no rows
        assert query._rows(tp, "SELECT count(*) AS n FROM atom_overlay_pattern")[0]["n"] == 0
    finally:
        tp.close()


def test_parity_card_sections(host, monkeypatch):
    from hostview import query

    monkeypatch.delenv("ATOM_SYSPROF_OVERLAY", raising=False)
    _, trace, _, card, _ = host
    for section, family in CARD_SECTIONS.items():
        rows = [r for r in card if r["section"] == section]
        assert rows if family is None else _not_measured(card, family), section
        assert not [r for r in rows if r["value"].startswith("not ") and not r["note"]], section
    tp = query._tp(str(trace))  # export problems: one row per problem, and the fixture's export has none
    try:
        tp.query("INCLUDE PERFETTO MODULE atom.base")
        assert query._rows(tp, "SELECT count(*) AS n FROM atom_export_problem")[0]["n"] == 0
    finally:
        tp.close()
    assert not [r for r in card if r["section"] == "export problems"]


def test_parity_verdict_criteria(host):
    rows = host[4]
    ids = {c["id"] for c in rows}
    assert [i for i in CRITERIA if i not in ids] == [] and len(ids & {"S9", "C"}) == 1
    for c in rows:  # D2's reason is its source: kernel-level, outside the host view
        why = c["note"] or (c["source"] if c["id"] == "D2" else "")
        assert c["status"] in ("pass", "FAIL") or (c["status"] in STATUSES and why), (c["id"], c["scope"])

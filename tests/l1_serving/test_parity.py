"""Every host-view function of the system profile at bb41f47 runs on the host fixture: each subcommand, SQL module,
card section and verdict criterion gives rows, or a `not measured` / `not judged` status with its reason.

The fixture runs as the default host view records it (no server launched with the span hook), plus the router's
route counters and the PP head's thread CPU, and is exported with a detail cut, as analyze exports a point. A part
whose input the fixture does not hold (spans, stack samples, tracepoint notes, a ROCm/ATOM#4369 family) names the
coverage family whose `not measured` row the card carries. A second leg feeds those inputs (the fed leg): there
every part that names a family gives rows.
"""

import gzip
import itertools
import json
import os
import re
import signal
import socket
import struct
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


def _need_tp() -> None:
    path = os.environ.get("ATOM_SYSPROF_TP_BIN") or ""
    if not path or not os.access(path, os.X_OK):
        pytest.skip("trace_processor_shell not found (ATOM_SYSPROF_TP_BIN)")
    pytest.importorskip("perfetto", reason="the perfetto package (v59.1) is not importable")


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    """(run dir, trace, work dir, card rows, verdict criteria): the fixture without the hook env, with route counters
    and the PP head's thread CPU, exported by `export-run --cut`."""
    _need_tp()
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
    (run / "nodes" / "P" / "threads").mkdir()  # the thread sampler's file of the PP head (pid 20, head threads)
    (run / "nodes" / "P" / "threads" / "20.csv").write_text("# clk_tck=100\nepoch,tid,ticks,comm\n" + "".join(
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


def _module_rows(query, tp, module: str) -> tuple[list[str], int]:
    """The module's tables and their rows summed."""
    tables = re.findall(r"CREATE PERFETTO (?:TABLE|VIEW) (atom_\w+)", (query.SQL_PKG / f"{module}.sql").read_text())
    tp.query(f"INCLUDE PERFETTO MODULE atom.{module}")
    return tables, sum(query._rows(tp, f"SELECT count(*) AS n FROM {t}")[0]["n"] for t in tables)


def test_parity_sql_modules(host, monkeypatch):
    from hostview import query

    monkeypatch.delenv("ATOM_SYSPROF_OVERLAY", raising=False)
    _, trace, _, card, _ = host
    tp = query._tp(str(trace))
    try:
        for module, family in SQL_MODULES.items():
            tables, n = _module_rows(query, tp, module)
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


# The fed leg: the fixture plus the inputs the default leg lacks, written the way their writers write them.
MS = hf.S // 1000
STEP = 200 * MS  # a loop step every 200 ms over the profiling window
# role -> one step's spans: (thread slot, label, from ms, to ms, records thread CPU, args of step k); slot 1 is the
# MainThread, a pd-send child's listener 2 and its worker 3
LOOPS = {
    "pp_head_engine": [(1, "head.step", 0, 95, False, None), (1, "schedule", 1, 10, True, None),
                (1, "batch.build", 2, 8, True, lambda k: {"tokens": 4000 + 100 * (k % 5), "reqs": 2}),
                (1, "dispatch.rpc", 11, 60, True, lambda k: {"wait": 1}),
                (1, "dispatch.rpc_enqueue", 12, 14, False, None), (1, "poll", 61, 70, False, None),
                (1, "poll.recv_kv_status", 62, 66, False, None), (1, "collect", 71, 90, False, None),
                (1, "collect.recv", 72, 80, False, None)],
    "pp_stage_engine": [(1, "stage.recv", 0, 30, True, None), (1, "stage.rpc", 31, 80, False, None),
                 (1, "stage.rpc.enqueue", 32, 34, False, None), (1, "stage.kv_status", 81, 90, False, None)],
    "model_worker": [(1, "rpc.recv", 0, 20, True, None), (1, "rpc.dequeue", 10, 19, False, None),
               (1, "runner.forward", 21, 95, True, None), (1, "runner.prepare", 22, 30, True, None),
               (1, "runner.run_model", 31, 90, False, None), (1, "runner.recv", 32, 50, False, None),
               (1, "runner.send", 70, 80, False, None)],
    "engine": [(1, "ec.step", 0, 95, False, None), (1, "schedule", 1, 10, True, None),
                    (1, "dispatch.rpc", 11, 60, True, lambda k: {"wait": 1}), (1, "collect", 61, 90, False, None)],
    "kv_sender": [(2, "pd.listen.submit", 0, 1, False, lambda k: {"nonce": k, "transfer": k}),
                (3, "pd.xfer", 5, 40, True, lambda k: {"nonce": k, "transfer": k, "dst_blocks": 8 + k % 4}),
                (3, "pd.ready_wait", 6, 10, False, None), (3, "pd.staged", 11, 35, False, None),
                (3, "pd.slot", 12, 30, False, None),
                (3, "pd.build", 13, 20, False, lambda k: {"items": 10 + k % 7, "plan_pages": 64, "desc": 20 + k % 7}),
                (3, "pd.rdma", 21, 29, True, None), (3, "pd.notify", 36, 39, False, None)],
}
M2E = int(hf.TA * hf.S) - 10**12  # epoch minus the writers' monotonic and boot clocks


def _notes(tp, role: str, j: int) -> list[tuple]:
    """Profiling request j's tracepoint notes on a process of `role`: (ms after its start, slot, kind, a, b)."""
    seq, xfer = j + 1, tp.key("10.0.0.1", 9000, j + 1)
    return {
        "pp_head_engine": [(0, 1, tp.REQ_ARRIVE, seq, tp.key(f"req-{j}")), (10, 1, tp.REQ_ADMIT, seq, 1000),
                    (20, 1, tp.PP_BATCH, seq, 1), (200, 1, tp.D_FIRST, seq, 7), (210, 1, tp.PD_HANDOFF, seq, xfer)],
        "pp_stage_engine": [(25, 1, tp.PP_STAGE_RECV, seq, 1), (100, 1, tp.PP_STAGE_DONE, seq, 0)],
        "kv_sender": [(300, 2, tp.PD_SUBMIT, xfer, 16), (310, 3, tp.PD_EXEC, xfer, 16), (350, 3, tp.PD_DONE, xfer, 1)],
        "engine": [(250, 1, tp.REQ_ARRIVE, seq, tp.key(f"req-{j}")), (260, 1, tp.REQ_ADMIT, seq, 1000),
                        (270, 1, tp.D_RECV, xfer, seq), (400, 1, tp.D_LANDED, seq, 512 << 32 | 1024),
                        (450, 1, tp.D_FIRST, seq, 8)],
    }.get(role, [])


def _drain(path: Path, host: str, proc: tuple) -> None:
    """The process's drain file as the hook's drainer writes it (through drain.py): its header, then a records chunk
    a second. Each step of LOOPS[role], a GC pass on the MainThread after it, the profiling requests' notes."""
    from hostview.export import tpnotes as tp  # hostview puts runtime/ on sys.path

    import atom_sysprof_spans as sp
    from drain import BASE, HDR, HDR_MAGIC, REC, THR, THR_OFF, write_block, write_header, write_records

    _hp, _pp, _comm, cmd, ticks, _cg, pid, role, _key = proc
    fids, arg_names, groups = {}, {}, []  # groups: (epoch ns, exits first, slot, [(kind, fid, ts field or None)])
    t0 = int((hf.W0 + hf.OFF_A) * hf.S)
    for k in range(int((hf.W1 + 1 - hf.W0) * hf.S) // STEP):
        ts = t0 + k * STEP
        for slot, label, a, b, cpu, args in LOOPS[role]:
            fid = fids.setdefault(label, len(fids) + 1)
            av = args(k) if args else {}
            arg_names[label] = list(av)
            groups += [(ts + a * MS, 1, slot, [(sp.ENTER, fid, None), *[(sp.CPU_ENTER, fid, 0)] * cpu,
                                               *[(sp.ARG0 + i, fid, v) for i, v in enumerate(av.values())]]),
                       (ts + b * MS, 0, slot, [*[(sp.CPU_EXIT, fid, (b - a) * MS // 2)] * cpu, (sp.EXIT, fid, None)])]
        groups += [(ts + 96 * MS, 1, 1, [(sp.GC_START, 0, None)]), (ts + 97 * MS, 0, 1, [(sp.GC_STOP, 5, None)])]
    for j in range(hf.N_PROF):
        for ms, slot, kind, a, b in _notes(tp, role, j):
            t = int((hf.W0 + 0.5 + 6 * j + hf.OFF_A) * hf.S) + ms * MS
            groups.append((t, 1, slot, [(sp.NOTE, kind, None), (sp.NOTE_A, 0, a), (sp.NOTE_B, 0, b)]))
    meta = {"meta_version": 2, "role": role, "pid": pid, "ppid": 1, "title": cmd.split()[0], "host": host,
            "start_ticks": ticks, "tp": "armed", "missing": [], "missing_n": 0,
            "targets": [{"fid": f, "label": lb, "args": [{"kind": sp.ARG0 + i, "name": n}
                                                          for i, n in enumerate(arg_names[lb])]}
                        for lb, f in fids.items()]}
    head = bytearray(BASE)
    blob = json.dumps(meta).encode()
    head[HDR.size:HDR.size + len(blob)] = blob
    threads = {1: (pid, "MainThread"), **({2: (pid + 100, "listener"), 3: (pid + 101, "worker")}
                                          if role == "kv_sender" else {})}
    for slot, (tid, name) in threads.items():
        THR.pack_into(head, THR_OFF + slot * THR.size, tid, slot, name.encode())

    def anchor(t: int) -> bytearray:
        HDR.pack_into(head, 0, HDR_MAGIC, 1, pid, REC.size, 1 << 22, t - M2E, t, t - M2E, len(blob))
        return head

    recs, note = [], 0
    for t, _o, slot, rs in sorted(groups, key=lambda g: g[:2]):
        for kind, fid, v in rs:
            note = len(recs) if kind == sp.NOTE else note
            fid = note & 0xFFFF if kind in (sp.NOTE_A, sp.NOTE_B) else fid
            recs.append((t, REC.pack(t - M2E if v is None else v, len(recs) & 0xFFFFFFFF, fid, kind, slot)))
    path.parent.mkdir(exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        good = write_header(fd, anchor(recs[0][0]), write_block(fd))
        for sec, chunk in itertools.groupby(enumerate(recs), key=lambda r: r[1][0] // hf.S):
            chunk = list(chunk)
            lo = chunk[0][0]
            body = b"".join(r for _i, (_t, r) in chunk)
            good = write_records(fd, anchor((sec + 1) * hf.S), lo, lo + len(chunk), [(lo, body)], good)
    finally:
        os.close(fd)


def _mojo(path: Path, pid: int, thread: str = "MainThread") -> None:
    """austin's MOJO (v3) of one thread every 20 ms over the window, every other sample off-CPU, with
    austin_tap's index: its JSON header, then (end offset, CLOCK_BOOTTIME ns) a sample."""
    from hostview.sampling import mojo as mj

    def vi(n: int) -> bytes:  # Mojo.int's varint, n >= 0
        out = [n & 0x3F | (0x80 if n >> 6 else 0)]
        n >>= 6
        while n:
            out.append(n & 0x7F | (0x80 if n >> 7 else 0))
            n >>= 7
        return bytes(out)

    defs = b"".join(bytes([mj.STRING]) + vi(i) + s + b"\0" for i, s in enumerate(
        (b"engine.py", b"busy_loop", b"step", b"encode", b"threading.py", b"wait"), 2))
    defs += b"".join(bytes([mj.FRAME]) + vi(k) + vi(f) + vi(fn) + vi(k) + vi(0) * 3  # key, file, function, line
                     for k, (f, fn) in enumerate(((2, 3), (2, 4), (2, 5), (6, 7)), 1))
    step_us, n = 20_000, int((hf.W1 + 1 - hf.W0) * 50)
    data = bytearray(b"MOJ" + vi(3))
    idx = [json.dumps({"argv": ["austin", "-i", "20ms", "-P", "-p", str(pid)], "epoch_minus_boot_ns": M2E}).encode()
           + b"\n"]
    for k in range(n):
        idle = k % 2
        data += bytes([mj.STACK]) + vi(pid) + vi(0) + thread.encode() + b"\0" + (defs if k == 0 else b"")
        data += b"".join(bytes([mj.FRAME_REF]) + vi(f) for f in ((1, 4) if idle else (1, 2, 3)))
        data += bytes([mj.METRIC_TIME]) + vi(step_us) + bytes([mj.IDLE]) * idle
        idx.append(struct.pack("<QQ", len(data), int((hf.W0 + hf.OFF_A) * hf.S) - M2E + (k + 1) * step_us * 1000))
    data += bytes([mj.METADATA]) + b"duration\0" + str(n * step_us).encode() + b"\0"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(bytes(data))
    Path(f"{path}.idx").write_bytes(b"".join(idx))


@pytest.fixture(scope="module")
def fed(tmp_path_factory):
    """(trace, card rows): the fixture with ROCm/ATOM#4369's pp-stage series, austin configured, a drain file per
    hooked process and a MOJO per loop process, exported as the default leg."""
    _need_tp()
    tmp = tmp_path_factory.mktemp("parity-fed")
    orig = hf._scrape

    def scrape(k, t):
        out = orig(k, t)
        for st in ("0", "1"):
            for part, v in (("gpu_forward", 6.0), ("loop_rpc", 3.0), ("loop_idle", 1.0)):  # seconds per 10 s round
                out["prefill"][f'atom:pp_stage_seconds_total{{pp_rank="{st}",part="{part}"}}'] = v * k
            out["prefill"][f'atom:pp_stage_steps_total{{pp_rank="{st}"}}'] = 30 * k
        return out

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(hf, "_scrape", scrape)
        run = hf.build(tmp / "runs")
    manifest = json.loads((run / "run.json").read_text())
    manifest["record"]["austin"] = "/usr/bin/austin"
    (run / "run.json").write_text(json.dumps(manifest))
    for node, procs in (("P", hf.PROCS_P), ("D0", hf.PROCS_D0)):
        for proc in procs:
            if proc[7] in LOOPS:
                _drain(run / "nodes" / node / "spans" / f"spans-{proc[6]}.bin", hf.HOST_A, proc)
            if proc[7] in ("pp_head_engine", "pp_stage_engine", "model_worker", "engine"):
                _mojo(run / "nodes" / node / "samples" / f"{proc[6]}.mojo", proc[6])
    trace = tmp / "run.pftrace"
    _cli("export-run", run, "--point", hf.POINT, "-o", trace, "--cut", "0:180", "--agg-jobs", "1", cwd=tmp)
    return trace, json.loads(_cli("card", trace, "--json", cwd=tmp))


def test_parity_fed_sql_modules(fed, monkeypatch):
    from hostview import query

    monkeypatch.delenv("ATOM_SYSPROF_OVERLAY", raising=False)
    tp = query._tp(str(fed[0]))
    try:
        empty = [m for m, family in SQL_MODULES.items() if family and not _module_rows(query, tp, m)[1]]
    finally:
        tp.close()
    assert empty == []


def test_parity_fed_card_sections(fed):
    card = fed[1]
    measured = {r["section"] for r in card if not r["value"].startswith("not ")}
    assert [s for s, family in CARD_SECTIONS.items() if family and s not in measured] == []


def test_the_card_reads_the_samples_of_a_process_without_a_drain_file(tmp_path):
    _need_tp()
    run = hf.build(tmp_path / "runs")
    _mojo(run / "nodes" / "D1" / "samples" / "9.mojo", 9)  # D1's EngineCore: a collector found it by title
    trace = tmp_path / "run.pftrace"
    _cli("export-run", run, "--point", hf.POINT, "-o", trace, "--cut", "0:180", "--agg-jobs", "1", cwd=tmp_path)
    rows = {r["item"]: r["value"] for r in json.loads(_cli("card", trace, "--json", cwd=tmp_path))
            if r["section"] == "main threads (samples)"}
    assert rows == {"D1-b · EngineCore": "running 50% · GC 0.0% · off-CPU 50% · unreadable 0%"}

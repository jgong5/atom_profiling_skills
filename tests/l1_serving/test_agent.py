# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""runtime/atom_sysprof_agent.py and shared/atomprof.py's exec-prefix transport: fake /proc and /sys trees, fake
ssh and docker prefixes, a toy HTTP server, and real child processes for the observers and the collector."""

import gzip
import hashlib
import http.server
import importlib.util
import io
import json
import os
import signal
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "skills" / "l1-serving" / "runtime"
AGENT = RUNTIME / "atom_sysprof_agent.py"
if str(ROOT / "shared") not in sys.path:
    sys.path.insert(0, str(ROOT / "shared"))
import atomprof  # noqa: E402

spec = importlib.util.spec_from_file_location("sysprof_rt_agent", AGENT)
agent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent)
PY = sys.executable
SHA = "0123456789abcdef0123456789abcdef01234567"

# Stand-ins for the user's exec prefixes. `ssh [-o opt] host words...` joins the words into one shell command line,
# as ssh does; `docker exec [-i] ctr argv...` runs the argv as it is. A non-zero skew (ns) shifts each stamp loop stamp.
FAKE_PREFIX = """\
import os, subprocess, sys
skew, kind, args = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
if kind == "ssh":
    while args[0].startswith("-"):
        args = args[2:] if args[0] in ("-o", "-l", "-p") else args[1:]
    argv = ["sh", "-c", " ".join(args[1:])]
else:
    args = args[1:]
    while args[0].startswith("-"):
        args = args[1:]
    argv = args[1:]
if not skew or "stamp-loop" not in " ".join(argv):
    os.execvp(argv[0], argv)
loop = subprocess.Popen(argv, stdout=subprocess.PIPE)
for line in loop.stdout:
    sys.stdout.write(f"{int(line) + skew}\\n")
    sys.stdout.flush()
"""


@pytest.fixture
def prefixes(tmp_path_factory):
    """make(skew_ns) -> an ssh prefix to host-a followed by a docker exec prefix into ctr-a."""
    script = tmp_path_factory.mktemp("prefix") / "prefix.py"
    script.write_text(FAKE_PREFIX)

    def make(skew_ns=0):
        return ([PY, str(script), str(skew_ns), "ssh", "-o", "BatchMode=yes", "host-a",
                 PY, str(script), "0", "docker", "exec", "-i", "ctr-a"])

    return make


def call(*args, run=None, prefix=(), stdin=b"", agent_path=AGENT, timeout=120):
    """One agent command; its JSON line, with the exit code checked against "ok"."""
    argv = [*prefix, PY, "-I", str(agent_path), *(("--run", str(run)) if run else ()), *map(str, args)]
    r = subprocess.run(argv, input=stdin, capture_output=True, timeout=timeout, check=False)
    lines = r.stdout.decode(errors="replace").strip().splitlines()
    assert lines, f"no output (exit {r.returncode}): {r.stderr.decode(errors='replace')[-2000:]}"
    out = json.loads(lines[-1])
    assert r.returncode == (0 if out["ok"] else 1), (r.returncode, out)
    return out


class FakeProc:
    """A /proc tree as plain files: stat, cmdline, status, environ, fd/ links, net/tcp, exe and cwd."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def add(self, pid, argv, ppid=1, pgid=None, sid=None, ticks=1000, env=None, uid=None, fds=None, listen=(),
            exe=None, cwd=None):
        d = self.root / str(pid)
        (d / "fd").mkdir(parents=True)
        (d / "net").mkdir()
        comm = os.path.basename(argv[0])[:15]
        fields = ["S", ppid, pgid or pid, sid or pid, *[0] * 15, ticks, *[0] * 30]
        (d / "stat").write_text(f"{pid} ({comm}) {' '.join(map(str, fields))}\n")
        (d / "cmdline").write_bytes(b"\0".join(x.encode() for x in argv) + b"\0")
        uid = os.geteuid() if uid is None else uid
        (d / "status").write_text(f"Name:\t{comm}\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\n")
        if env is not None:
            (d / "environ").write_bytes(b"".join(f"{k}={v}".encode() + b"\0" for k, v in env.items()))
        for fd, target in {**(fds or {}), **({50: f"socket:[{7000 + pid}]"} if listen else {})}.items():
            os.symlink(target, d / "fd" / str(fd))
        rows = [f"  {i}: 00000000:{port:04X} 00000000:0000 0A 00000000:00000000 00:00000000 00000000 {uid} 0 "
                f"{7000 + pid} 1" for i, port in enumerate(listen)]
        (d / "net/tcp").write_text("  sl  local_address rem_address   st\n" + "".join(r + "\n" for r in rows))
        for name, target in (("exe", exe), ("cwd", cwd)):
            if target:
                os.symlink(target, d / name)


class Toy(http.server.BaseHTTPRequestHandler):
    """A server's /health, /v1/models, /v1/completions (greedy only) and /metrics."""

    def reply(self, code, body: bytes):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        pages = {"/health": b"ok", "/v1/models": json.dumps({"data": [{"id": "toy-model"}]}).encode(),
                 "/metrics": b"# TYPE atom:requests_total counter\natom:requests_total 3\n"}
        self.reply(200 if self.path in pages else 404, pages.get(self.path, b""))

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        good = self.path == "/v1/completions" and body.get("model") == "toy-model" and body.get("temperature") == 0
        self.reply(200 if good else 400, json.dumps({"choices": [{"text": " Paris"}]}).encode() if good else b"no")

    def log_message(self, *args):
        pass


@pytest.fixture
def toy_server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Toy)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def wait_for(cond, timeout=30.0, what="condition"):
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, f"timed out waiting for {what}"
        time.sleep(0.1)


def roots(tmp_path) -> tuple:
    """--proc and --sys: empty trees under tmp_path, so no command reads this host's."""
    for d in ("fakeproc", "fakesys"):
        (tmp_path / d).mkdir(exist_ok=True)
    return ("--proc", tmp_path / "fakeproc", "--sys", tmp_path / "fakesys")


def alive(pid) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] not in ("Z", "X")
    except OSError:
        return False


# -- transport: exec prefixes, install, clock, pack -------------------------------------------------------------
def test_exec_prefix_is_ssh_in_batch_mode_unless_the_user_gives_one():
    assert atomprof.exec_prefix("node-b") == ["ssh", "-o", "BatchMode=yes", "node-b"]
    assert atomprof.exec_prefix("localhost") == atomprof.exec_prefix(None) == []
    assert atomprof.exec_prefix("node-b", ["srun", "-w", "node-b"]) == ["srun", "-w", "node-b"]
    assert atomprof.exec_prefix("node-b", [], ["docker", "exec", "-i", "c"]) == ["docker", "exec", "-i", "c"]


def test_exec_argv_refuses_what_a_remote_shell_would_split():
    assert atomprof.exec_argv(["ssh", "h"], ["python3", "-I", "/r/a.py", "--x=1,2"])[-1] == "--x=1,2"
    for bad in ("import os; os.system('x')", "{\"kv_role\": \"kv_producer\"}", "a|b", "$HOME"):
        with pytest.raises(ValueError, match="pass it on stdin"):
            atomprof.exec_argv(["ssh", "h"], ["python3", "-c", bad])


def test_install_through_ssh_then_docker_without_shell_or_shared_fs(tmp_path, prefixes):
    far = tmp_path / "far" / "run"
    dest = far / "runtime" / AGENT.name
    assert atomprof.install_file(prefixes(), AGENT, dest, python=PY) == AGENT.stat().st_size
    assert dest.read_bytes() == AGENT.read_bytes()
    alone = subprocess.run([PY, "-I", str(dest), "host-facts"], capture_output=True, text=True, timeout=60)
    assert alone.returncode and "ModuleNotFoundError" in alone.stderr  # it needs its siblings beside it
    for p in sorted(RUNTIME.glob("*.py")):
        atomprof.install_file(prefixes(), p, far / "runtime" / p.name, python=PY)
        assert (far / "runtime" / p.name).read_bytes() == p.read_bytes()
    facts = call(*roots(tmp_path), "host-facts", "--name", "A", prefix=prefixes(), agent_path=dest)
    assert (facts["name"], facts["python"].count(".")) == ("A", 2) and facts["clk_tck"] > 0
    assert facts["gpus"] == []  # listed from --sys, not this host's /sys
    assert isinstance(facts["clock"]["tm_gmtoff"], int) and facts["pid_ns"] in ("host", "container", "unknown")
    assert (far / "hosts").exists() is False  # printed; written only with --out


@pytest.mark.parametrize("value", ["0", "1", "2", "3", "16"])
def test_host_facts_reads_kernel_numa_balancing_once_with_source_and_time(tmp_path, monkeypatch, value):
    from types import SimpleNamespace

    root_args = roots(tmp_path)
    proc, sysfs = Path(root_args[1]), Path(root_args[3])
    path = proc / "sys/kernel/numa_balancing"
    path.parent.mkdir(parents=True)
    path.write_text(f"  {value}\n")
    vm = proc / "sys/vm"
    vm.mkdir()
    original = {"compaction_proactiveness": "20", "extfrag_threshold": "500", "zone_reclaim_mode": "0",
                "swappiness": "60"}
    for key, setting in original.items():
        (vm / key).write_text(setting + "\n")
    reads = []
    read_text = Path.read_text

    def observe_read(target, *args, **kwargs):
        if target == path:
            reads.append(target)
        return read_text(target, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", observe_read)
    before = time.time()
    facts = agent.cmd_host_facts(SimpleNamespace(proc=proc, sys=sysfs, name="fake", out=None))
    after = time.time()
    assert facts["vm"] == {**original, "numa_balancing": value}
    observed = facts["vm_observations"]["numa_balancing"]
    assert observed["status"] == "observed" and observed["value"] == value
    assert observed["sysctl"] == "kernel.numa_balancing" and observed["source"] == str(path)
    assert before <= observed["read_started_epoch"] <= observed["read_completed_epoch"] <= after
    assert reads == [path]
    assert read_text(path) == f"  {value}\n"


def test_host_facts_missing_numa_balancing_is_unknown_and_json_compatible(tmp_path):
    root_args = roots(tmp_path)
    wrong_path = Path(root_args[1]) / "sys/vm/numa_balancing"
    wrong_path.parent.mkdir(parents=True)
    wrong_path.write_text("1\n")
    out = tmp_path / "facts.json"
    facts = call(*root_args, "host-facts", "--name", "fake", "--out", out)
    assert facts["ok"] is True and facts["vm"]["numa_balancing"] is None
    observed = facts["vm_observations"]["numa_balancing"]
    assert observed["status"] == "unknown" and observed["value"] is None
    assert observed["error_class"] == "FileNotFoundError"
    assert observed["source"] == str(Path(root_args[1]) / "sys/kernel/numa_balancing")
    written = json.loads(out.read_text())
    assert written["vm"] == facts["vm"] and written["vm_observations"] == facts["vm_observations"]


@pytest.mark.parametrize("exc", [PermissionError(13, "Permission denied"), OSError(5, "Input/output error")])
def test_numa_balancing_unreadable_is_unknown(tmp_path, monkeypatch, exc):
    def fail_read(*args, **kwargs):
        raise exc

    monkeypatch.setattr(Path, "read_text", fail_read)
    observed = agent.read_numa_balancing(tmp_path)
    assert observed["status"] == "unknown" and observed["value"] is None
    assert observed["error_class"] == type(exc).__name__
    assert observed["read_started_epoch"] <= observed["read_completed_epoch"]


@pytest.mark.parametrize("raw", [b"", b"\n", b"-1\n", b"1.0\n", b"1 0\n", b"enabled\n"])
def test_numa_balancing_preserves_readable_text_without_interpreting_it(tmp_path, raw):
    path = tmp_path / "sys/kernel/numa_balancing"
    path.parent.mkdir(parents=True)
    path.write_bytes(raw)
    observed = agent.read_numa_balancing(tmp_path)
    assert observed["status"] == "observed" and observed["value"] == raw.decode("ascii").strip()
    assert "error_class" not in observed
    assert path.read_bytes() == raw


def test_numa_balancing_undecodable_value_stays_unknown(tmp_path):
    path = tmp_path / "sys/kernel/numa_balancing"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"\xff")
    observed = agent.read_numa_balancing(tmp_path)
    assert observed["status"] == "unknown" and observed["value"] is None
    assert observed["error_class"] == "UnicodeDecodeError"
    assert path.read_bytes() == b"\xff"


def test_clock_offset_through_an_exec_prefix_keeps_the_stamp_loop(tmp_path, prefixes):
    dest = tmp_path / "far" / "run" / "runtime" / AGENT.name
    for p in RUNTIME.glob("*.py"):  # the agent imports its siblings
        atomprof.install_file(prefixes(), p, dest.parent / p.name, python=PY)
    t0 = time.time_ns()
    row = atomprof.clock_offset("host-a", exec=prefixes(5_000_000_000), agent=str(dest), python=PY)
    elapsed_us = (time.time_ns() - t0) / 1000
    assert (row["host"], row["method"]) == ("host-a", "exec")
    assert 0 < row["uncertainty_us"] <= elapsed_us / 20  # ten round trips inside the call
    assert abs(row["offset_us"] - 5_000_000) <= row["uncertainty_us"] + 1
    assert "over 1 ms" in row["warning"]
    zero = atomprof.clock_offset("host-a", exec=prefixes(), agent=str(dest), python=PY)
    assert abs(zero["offset_us"]) <= zero["uncertainty_us"] + 1
    assert atomprof.clock_offset("host-a", exec=[])["method"] == "local"
    with pytest.raises(ValueError, match="needs agent"):
        atomprof.clock_offset("host-a", exec=prefixes())
    with pytest.raises(RuntimeError, match="exec host-a failed"):
        atomprof.clock_offset("host-a", exec=prefixes(), agent=str(tmp_path / "none.py"), python=PY)


def test_stamp_loop_answers_each_line_with_epoch_ns():
    t0 = time.time_ns()
    r = subprocess.run([PY, "-I", str(AGENT), "stamp-loop"], input=b"\n\n\n", capture_output=True, check=True)
    stamps = [int(x) for x in r.stdout.split()]
    assert len(stamps) == 3 and t0 <= stamps[0] <= stamps[-1] <= time.time_ns()


def test_pack_streams_a_subtree_through_ssh(tmp_path, fake_ssh):
    fake_ssh(0)
    far = tmp_path / "far"
    files = {"sysprof/D0/procs.jsonl": b'{"pid": 1}\n', "sysprof/D0/spans/spans-h-1-2.bin": os.urandom(70_000),
             "telemetry/gpu-A.csv": b"epoch,gpu,busy_pct,vram_used_mib\n", "other/not-asked.txt": b"no"}
    for rel, data in files.items():
        (far / rel).parent.mkdir(parents=True, exist_ok=True)
        (far / rel).write_bytes(data)
    os.symlink("/etc/passwd", far / "sysprof/D0/link")
    argv = [*atomprof.SSH, "node-a", PY, "-I", str(AGENT), "--run", str(far), "pack", "sysprof/D0", "telemetry"]
    r = subprocess.run(argv, capture_output=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    local = tmp_path / "run"
    with tarfile.open(fileobj=io.BytesIO(r.stdout), mode="r|*") as tf:
        tf.extractall(local, filter="data")
    got = {str(p.relative_to(local)): p.read_bytes() for p in local.rglob("*") if p.is_file()}
    assert got == {k: v for k, v in files.items() if not k.startswith("other/")}
    summary = json.loads(r.stderr.decode().strip().splitlines()[-1])
    assert (summary["files"], summary["skipped"]) == (3, ["sysprof/D0/link"])
    assert "outside" in call("pack", "../far", run=far)["error"] or "plain relative" in call(
        "pack", "../far", run=far)["error"]


def test_json_stdin_carries_options_and_refuses_unknown_ones(tmp_path):
    out = call("--json-stdin", "disk", stdin=json.dumps({"path": str(tmp_path)}).encode())
    assert out["writable"] and out["free_gib"] > 0 and out["exists"]
    assert "has no option" in call("--json-stdin", "disk", stdin=b'{"path": "/", "nope": 1}')["error"]
    assert "reads stdin itself" in call("--json-stdin", "stamp-loop", run=tmp_path, stdin=b"{}")["error"]


# -- discovery, snapshot, logs, caps, atom-root ----------------------------------------------------------------
def test_discover_finds_servers_by_argv_and_title(tmp_path):
    fp = FakeProc(tmp_path / "proc")
    spans, log = tmp_path / "spans", tmp_path / "decode.log"
    log.write_text("[atom 10:00:00] up\n")
    kv = json.dumps({"kv_connector": "mooncake", "kv_role": "kv_consumer"})
    fp.add(100, [PY, "-m", "atom.entrypoints.openai_server", "--model", "m", "-tp", "4", "-dp", "2",
                 "--server-port", "8100", "--kv-transfer-config", kv],
           env={"ATOM_SYSPROF_SPANS": "1", "ATOM_SYSPROF_SPANS_DIR": str(spans), "PYTHONPATH": str(RUNTIME)},
           fds={1: str(log)}, listen=[8100, 8006])
    fp.add(101, ["ATOM::EngineCore_PP0"], ppid=100, pgid=100, sid=100, fds={9: f"{spans}/spans-n-101-555.bin"})
    fp.add(102, ["ATOM::TP0"], ppid=101, pgid=100, sid=100)
    fp.add(200, [PY, "-m", "atom.entrypoints.openai_server", "-tp", "8", "-dp", "8", "--enable_dp_attention"],
           env={"PATH": "/usr/bin"}, fds={1: "pipe:[42]"})
    fp.add(300, [PY, "my_launcher.py"], env={})
    fp.add(301, ["ATOM::EngineCore"], ppid=300)
    fp.add(400, ["/opt/bin/atomesh", "--port", "28000", "--prometheus-port", "29001"], fds={1: "socket:[9]"})
    fp.add(500, [PY, "-m", "atom.model_loader.weight_cache", "daemon", "/tmp/launch.json"])
    fp.add(501, ["ATOM::WeightCache_TP0"], ppid=500)
    fp.add(600, [PY, "-m", "atom.entrypoints.openai_server"], env={"ATOM_SYSPROF_SPANS": "1"})
    os.chmod(fp.root / "600" / "environ", 0)
    fp.add(700, ["sleep", "100"])
    fp.add(800, [PY, "-m", "atom.entrypoints.atomesh.server", "--port", "31000", "--server-port", "9"], env={})
    fp.add(810, [PY, "-m", "atom.entrypoints.openai_server", "--port", "8006"], env={"USE_ATOMESH_ENTRYPOINTS": "1"})
    out = call("--proc", fp.root, "discover")
    by = {s["pid"]: s for s in out["servers"]}
    assert sorted(by) == [100, 200, 300, 600, 800, 810]
    assert (by[800]["port"], by[800]["port_source"]) == (31000, "argv --port / --server-port (atomesh)")
    assert (by[810]["port"], by[810]["port_source"]) == (8006, "argv --port / --server-port (atomesh)")
    s = by[100]
    assert (s["found_by"], s["port"], s["port_source"], s["listening"]) == ("argv", 8100, "argv --server-port",
                                                                            [8006, 8100])
    assert (s["kv"]["role"], s["kv"]["kv_connector"], s["parallel"]["gpus"]) == ("decode", "mooncake", 8)
    assert (s["hook"]["armed"], s["hook"]["recording"], s["hook"]["runtime_dir"]) == (True, True, str(RUNTIME))
    assert s["spans_dir"] == {"path": str(spans), "source": "environ", "drain_dirs": [str(spans)]}
    assert (s["log"]["kind"], s["log"]["path"]) == ("file", str(log))
    assert [p["title"] for p in s["processes"]] == ["ATOM::EngineCore_PP0", "ATOM::TP0"]
    s = by[200]
    assert (s["kv"]["role"], s["parallel"]["gpus"], s["port"], s["port_source"]) == ("aggregated", 8, 8000,
                                                                                    "ATOM default")
    assert (s["hook"]["armed"], s["hook"]["why"], s["log"]["kind"]) == (False, "ATOM_SYSPROF_SPANS is not 1", "pipe")
    assert (by[300]["found_by"], by[300]["entrypoint"], by[300]["port"]) == ("title", None, None)
    assert [p["title"] for p in by[300]["processes"]] == ["ATOM::EngineCore"]
    if os.geteuid() != 0:
        assert by[600]["hook"]["armed"] is None and by[600]["hook"]["why"].startswith("environ not readable")
        assert by[600]["port_source"] == "ATOM default (environ not readable: atomesh mode unknown)"
    assert agent.server_port([PY, "-m", agent.MESH_ENTRY], {}) == (30000, "atomesh default")
    assert [(r["pid"], r["port"], r["prometheus_port"], r["log"]["kind"]) for r in out["routers"]] == [
        (400, 28000, 29001, "socket")]


def test_kv_role_follows_the_connector_name_not_kv_role():
    def role(cfg):
        return agent.kv_role(["--kv-transfer-config", json.dumps(cfg)])["role"]

    assert role({"kv_connector": "mooncake", "kv_role": "kv_producer"}) == "prefill"
    assert role({"kv_role": "kv_consumer"}) == "decode"  # no name: moriio
    assert role({"kv_connector": "lmcache", "kv_role": "kv_producer"}) == "aggregated"  # an offload tier
    multi = {"kv_connector": "multi", "connectors": [{"kv_connector": "lmcache", "kv_role": "kv_both"},
                                                      {"kv_connector": "MoRIIO", "kv_role": "kv_producer"}]}
    assert role(multi) == "prefill"
    assert role({}) == "aggregated" and agent.kv_role([])["role"] == "aggregated"
    assert agent.kv_role(["--kv-transfer-config", "{bad"])["role"] is None


def test_parallel_reads_atoms_short_flags_and_dp_attention():
    m = ["python3", "-m", "atom.entrypoints.openai_server"]
    assert agent.parallel([*m, "-tp", "4", "-pp", "2", "-dp", "2"])["gpus"] == 16
    assert agent.parallel([*m, "--tensor_parallel_size=8", "-dp", "8", "--enable-dp-attention"]) == {
        "tp": 8, "pp": 1, "dp": 8, "dp_attention": True, "gpus": 8}
    assert agent.parallel([*m, "-tp", "x"])["gpus"] is None


def test_snapshot_records_the_filtered_redacted_env_and_log_clock(tmp_path):
    fp = FakeProc(tmp_path / "proc")
    log = tmp_path / "s.log"
    log.write_text("x\n")
    env = {"ATOM_X": "1", "ATOM_API_KEY": "k", "HF_TOKEN": "t", "PATH": "/bin", "TZ": "XST-8", "OFFLOAD_PROFILE": "1",
           "HIP_VISIBLE_DEVICES": "0,1", "ATOM_LOG_MORE": "1", "ATOM_PROCESS_NAME_PREFIX": "MYCO",
           "AITER_LOG_LEVEL": "WARNING", "ATOM_SYSPROF_RUN": "r1"}
    argv = [PY, "-m", "atom.entrypoints.openai_server", "-tp", "2"]
    fp.add(42, argv, env=env, fds={1: str(log)})
    out = call("--proc", fp.root, "snapshot", "--pid", 42, "--name", "decode0", "--out", tmp_path / "decode0.json")
    assert out["environ"] == {"AITER_LOG_LEVEL": "WARNING", "ATOM_API_KEY": "<redacted>", "ATOM_LOG_MORE": "1",
                              "ATOM_PROCESS_NAME_PREFIX": "MYCO", "ATOM_SYSPROF_RUN": "r1", "ATOM_X": "1",
                              "HIP_VISIBLE_DEVICES": "0,1", "OFFLOAD_PROFILE": "1", "TZ": "XST-8"}
    assert (out["log_clock"]["tm_gmtoff"], out["log_clock"]["source"]) == (8 * 3600, "TZ")
    assert (out["title_prefix"], out["log_more"], out["parallel"]["gpus"], out["argv"]) == ("MYCO", "1", 2, argv)
    assert json.loads((tmp_path / "decode0.json").read_text())["name"] == "decode0"


def test_env_filter_keeps_the_pp_layer_partition_a_compare_reads():
    env = {"VLLM_PP_LAYER_PARTITION": "30,31", "VLLM_USE_V1": "1", "PATH": "/bin"}
    assert agent.env_filter(env) == {"VLLM_PP_LAYER_PARTITION": "30,31"}


def test_log_locate_names_files_pipes_and_sockets(tmp_path):
    fp = FakeProc(tmp_path / "proc")
    log = tmp_path / "a.log"
    log.write_text("hello\n")
    fp.add(10, ["x"], fds={1: str(log)})
    fp.add(11, ["y"], fds={1: "pipe:[5]"})
    fp.add(12, ["z"], fds={1: "socket:[6]"})
    f = call("--proc", fp.root, "log-locate", "--pid", 10)
    assert (f["kind"], f["path"], f["size"], "status" in f) == ("file", str(log), 6, False)
    assert call("--proc", fp.root, "log-locate", "--pid", 11)["status"] == (
        "not measured: no log for pid 11 (stdout is a pipe: give log or log_exec)")
    assert call("--proc", fp.root, "log-locate", "--pid", 12)["kind"] == "socket"
    assert call("--proc", fp.root, "log-offset", "--pid", 10)["size"] == 6
    log.write_text("hello world\n")
    assert call("log-offset", "--path", log)["size"] == 12


def test_caps_reads_capeff_and_yama_and_never_attaches(tmp_path):
    def caps(cap_eff, scope, *more):
        root = tmp_path / f"proc-{cap_eff}-{scope}"
        (root / "self").mkdir(parents=True, exist_ok=True)
        (root / "self/status").write_text(f"Name:\tx\nCapEff:\t{cap_eff}\n")
        if scope is not None:
            (root / "sys/kernel/yama").mkdir(parents=True, exist_ok=True)
            (root / "sys/kernel/yama/ptrace_scope").write_text(f"{scope}\n")
        return call("--proc", root, "caps", *more)

    default, ptrace = "00000000a80425fb", "00000000a80c25fb"  # a container's CapEff without / with SYS_PTRACE
    assert (caps(default, 1)["cap_sys_ptrace"], caps(default, 1)["ptrace_ok"]) == (False, False)
    assert (caps(ptrace, 1)["cap_sys_ptrace"], caps(ptrace, 1)["ptrace_ok"]) == (True, True)
    assert caps(ptrace, 3)["ptrace_ok"] is False
    none = caps(default, None)
    assert (none["ptrace_scope"], none["ptrace_ok"], none["why"]) == (None, True, "same uid")
    austin = tmp_path / "austin"
    austin.write_text("#!/bin/sh\necho 'austin 4.1.0'\n")
    austin.chmod(0o755)
    assert caps(ptrace, 0, "--austin", austin)["austin"] == {"bin": str(austin), "ok": True, "version": "austin 4.1.0"}
    assert caps(ptrace, 0, "--austin", tmp_path / "none")["austin"]["ok"] is False
    assert caps(ptrace, 0)["austin"] == {"bin": None, "ok": False, "error": "not configured"}


@pytest.mark.parametrize("spans_only", [False, True])
def test_caps_tells_whether_austin_runs_in_span_mode_only(tmp_path, monkeypatch, capsys, spans_only):
    monkeypatch.setitem(agent.OBSERVER, "austin", agent.OBSERVER["austin"]._replace(spans_only=spans_only))
    (tmp_path / "self").mkdir()
    (tmp_path / "self/status").write_text("Name:\tx\nCapEff:\t0\n")
    assert agent.main(["--proc", str(tmp_path), "caps"]) == 0
    assert json.loads(capsys.readouterr().out)["austin_spans_only"] is spans_only


ARG_UTILS = '''\
from dataclasses import dataclass


@dataclass
class EngineArgs:
    max_num_seqs: int = 384
    cudagraph_capture_sizes: str = "[1,2,4,8]"

    @staticmethod
    def add_cli_args(parser):
        parser.add_argument("--max-num-seqs", type=int, default=384)
        parser.add_argument("--cudagraph-capture-sizes", type=str, default=EngineArgs.cudagraph_capture_sizes)
        parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
'''


def fake_atom_tree(root: Path, arg_utils) -> Path:
    (root / "atom/model_engine").mkdir(parents=True)
    (root / "atom/__init__.py").write_text("raise SystemExit('atom was imported')\n")
    if arg_utils is not None:
        (root / "atom/model_engine/arg_utils.py").write_text(arg_utils)
    (root / ".github/scripts/atomesh").mkdir(parents=True)
    (root / ".github/scripts/atomesh/interactivity.py").write_text("DEFAULT_PERCENTILE = 90\n")
    (root / ".git").mkdir()
    (root / ".git/HEAD").write_text("ref: refs/heads/main\n")
    (root / ".git/packed-refs").write_text(f"# pack-refs with: peeled\n{SHA} refs/heads/main\n")
    return root


def test_atom_root_reads_the_servers_tree_by_ast_without_importing_atom(tmp_path):
    tree = fake_atom_tree(tmp_path / "ATOM", ARG_UTILS)
    fp = FakeProc(tmp_path / "proc")
    fp.add(70, [PY, "-m", "atom.entrypoints.openai_server", "--max-num-seqs", "256"], env={"PYTHONPATH": ""},
           exe=PY, cwd=str(tree))
    run = tmp_path / "run"
    out = call("--proc", fp.root, "atom-root", "--pid", 70, "--copy-inputs", run=run)
    assert (out["root"], out["sha"], out["python_ok"]) == (str(tree), SHA, sys.version_info >= (3, 12))
    assert out["interactivity"]["sha256"] == hashlib.sha256(b"DEFAULT_PERCENTILE = 90\n").hexdigest()
    assert (run / "inputs/atom/interactivity.py").read_text() == "DEFAULT_PERCENTILE = 90\n"
    assert {k: v["value"] for k, v in out["defaults"].items()} == {
        "max_num_seqs": 384, "cudagraph_capture_sizes": [1, 2, 4, 8], "max_num_batched_tokens": 8192}
    assert all(v["source"].startswith("ast ") for v in out["defaults"].values())
    assert out["argv"] == {"max_num_seqs": "256", "cudagraph_capture_sizes": None, "max_num_batched_tokens": None}
    bare = fake_atom_tree(tmp_path / "ATOM2", None)
    fp.add(71, [PY, "-m", "atom.entrypoints.openai_server"], env={}, exe=PY, cwd=str(bare))
    out = call("--proc", fp.root, "atom-root", "--pid", 71)
    assert {k: v["value"] for k, v in out["defaults"].items()} == agent.FALLBACK
    assert all(v["source"] == agent.FALLBACK_SOURCE and "miss" in v for v in out["defaults"].values())


def test_the_hook_drops_the_skill_src_from_a_servers_path(tmp_path):
    src = ROOT / "skills" / "l1-serving"
    env = {**{k: v for k, v in os.environ.items() if k != "PYTHONPATH"}, "PYTHONPATH": f"{RUNTIME}:{src}"}
    r = subprocess.run([PY, "-c", "import json, sys; print(json.dumps(sys.path))"], env=env, cwd=tmp_path,
                       capture_output=True, text=True, timeout=60, check=True)
    path = json.loads(r.stdout)
    assert str(RUNTIME) in path and str(src) not in path


def test_the_hook_keeps_the_skill_src_for_sp_itself(tmp_path):
    # Setup's shell after eval of 'hostview env': $SP (python -m hostview) still finds its own package
    src = ROOT / "skills" / "l1-serving"
    env = {**{k: v for k, v in os.environ.items() if k != "PYTHONPATH"}, "PYTHONPATH": f"{RUNTIME}:{src}",
           "ATOM_SYSPROF_SPANS": "1", "ATOM_SYSPROF_SPANS_DIR": str(tmp_path / "spans")}
    r = subprocess.run([PY, "-m", "hostview", "env", "--node", "N0"], env=env, cwd=tmp_path,
                       capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith(f"export PYTHONPATH={RUNTIME}")


# -- observers and the collector -------------------------------------------------------------------------------
def test_collector_starts_once_stops_on_stop_and_falls_back_to_sigterm(tmp_path, monkeypatch, capsys):
    run = tmp_path / "run"
    nd = run / "nodes/D0"
    fake = roots(tmp_path)
    out = call(*fake, "collect-start", "--node", "D0", "--duration", "120", "--stop-timeout", "5", run=run)
    try:
        assert (out["austin"], out["stop_file"]) == ({"status": "not configured", "text": (
            "not measured: no stack samples (austin not configured)")}, str(nd / "STOP"))
        assert "already runs" in call(*fake, "collect-start", "--node", "D0", run=run)["error"]
        wait_for(lambda: (nd / "collector.json").exists(), what="collector.json")
        stop = call(*fake, "collect-stop", "--node", "D0", "--timeout", "30", run=run)
        assert (stop["how"], stop["status"], stop["live"]) == (["STOP"], "stopped", False)
        assert (nd / "collect.log").exists()
    finally:
        if alive(out["pid"]):
            os.kill(out["pid"], signal.SIGKILL)
    out = call(*fake, "collect-start", "--node", "D0", "--duration", "120", "--stop-timeout", "5", run=run)
    try:  # a STOP this identity cannot write (another one's dir): SIGTERM to the recorded pid instead
        monkeypatch.setattr(agent, "touch", lambda path: "Permission denied")
        assert agent.main(["--run", str(run), *map(str, fake), "collect-stop", "--node", "D0", "--timeout", "30"]) == 0
        stop = json.loads(capsys.readouterr().out)
        assert (stop["how"], stop["status"], stop["live"]) == (["STOP not written (Permission denied)", "SIGTERM"],
                                                               "stopped", False)
        (nd / "STOP").mkdir()
        assert "cannot remove the last" in call(*fake, "collect-start", "--node", "D0", run=run)["error"]
    finally:
        if alive(out["pid"]):
            os.kill(out["pid"], signal.SIGKILL)


@pytest.mark.parametrize("spans_only", [False, True])
def test_a_default_collect_start_samples_the_titled_server_with_austin_unless_spans_only(tmp_path, monkeypatch, capsys,
                                                                                         spans_only):
    import harness_fixture as hf

    run, prefix = tmp_path / "run", f"Agent{os.getpid()}"
    nd = run / "nodes" / "N0"
    monkeypatch.setitem(agent.OBSERVER, "austin", agent.OBSERVER["austin"]._replace(spans_only=spans_only))
    srv = subprocess.Popen([f"{prefix}::EngineCore", "-c", "import time; time.sleep(120)"], executable=sys.executable)
    fake = ("--proc", hf.proc_view(tmp_path / "proc", srv), *roots(tmp_path)[2:])  # its procfs: the server alone
    try:
        assert agent.main(["--run", str(run), *map(str, fake), "collect-start", "--node", "N0", "--title-prefix",
                           prefix, "--austin", str(hf.fake_austin(tmp_path / "austin")), "--stop-timeout", "5"]) == 0
        out = json.loads(capsys.readouterr().out)
        csvs = [nd / d / f"{srv.pid}.csv" for d in ("threads", "proc")]
        mojo = nd / "samples" / f"{srv.pid}.mojo"
        wait_for(lambda: all(f.exists() and len(f.read_text().splitlines()) > 2 for f in csvs)
                 and (spans_only or (mojo.exists() and mojo.stat().st_size > 64)), what="CPU rows and samples")
    finally:
        call(*fake, "collect-stop", "--node", "N0", "--timeout", "30", run=run)
        srv.kill()
    rec = json.loads((nd / "procs.jsonl").read_text())
    assert (out["austin"]["status"], out["spans_dir"], rec["title"].split()[0], rec["role"], rec["mojo"],
            mojo.exists()) == (
        ("off: it runs in span mode only", None, f"{prefix}::EngineCore", "engine", None, False) if spans_only else
        ("on", None, f"{prefix}::EngineCore", "engine", f"samples/{srv.pid}.mojo", True))


def test_collector_liveness_reads_snapshot_epoch_never_mtime(tmp_path):
    live, now, mono = agent.snapshot_live, time.time(), time.monotonic()
    cj = tmp_path / "collector.json"
    cj.write_text(json.dumps({"status": "running", "snapshot_epoch": now}))
    os.utime(cj, (now - 3600, now - 3600))  # the file server's clock an hour behind
    assert live(agent.load(cj), {}, "p", mono - 100, 30, 12)
    old = {"status": "running", "snapshot_epoch": now - 600}
    os.utime(cj, (now, now))
    assert not live(old, {}, "p", mono - 100, 30, 12)  # stale and past the wait's probation
    assert live(old, {}, "p", mono, 30, 12)  # within the probation
    watch = {}
    assert not live(old, watch, "p", mono - 100, 30, 12)
    assert live({**old, "snapshot_epoch": now - 590}, watch, "p", mono - 100, 30, 12)  # moved: a skewed host clock
    assert not live({"status": "stopped", "snapshot_epoch": now}, {}, "p", mono, 30, 12)


def test_observers_start_says_when_one_exits_at_once(tmp_path):
    run = tmp_path / "run"
    out = call(*roots(tmp_path), "--json-stdin", "observers-start", run=run, stdin=json.dumps(
        {"host": "hb", "node_sampler": True, "no_gpuclk": True, "watch": "(", "settle": 5}).encode())
    assert out["ok"] is False and out["started"]["node"]["exited"] == 2
    assert out["error"].startswith("the node observer exited at once with 2 (log ") and "--watch" in out["error"]
    assert call(*roots(tmp_path), "collect-start", "--node", "D9", "--rates", "nonsense", "--settle", "5",
                run=run)["error"].startswith(
        "the collector exited at once with ")


def test_observers_start_once_and_stop_on_their_stop_files(tmp_path, toy_server):
    run = tmp_path / "run"
    tel = run / "telemetry"
    fake = roots(tmp_path)  # no process or GPU of this host read
    out = call(*fake, "observers-start", "--host", "ha", "--node-sampler", "--no-gpuclk", "--scrape", "--target",
               f"e0={toy_server}", "--interval", "1", run=run)
    pids = [out["started"][k]["pid"] for k in ("node", "scrape")]
    try:
        assert "already runs" in call(*fake, "observers-start", "--host", "ha", "--scrape", "--target",
                                      f"e0={toy_server}", run=run)["error"]
        st = call(*fake, "status", run=run)["processes"]
        assert {(r["what"], r["alive"]) for r in st} == {("node", True), ("scrape", True)}
        wait_for(lambda: (tel / "scrape.jsonl").exists() and (tel / "scrape.jsonl").stat().st_size, what="a scrape")
        stop = call(*fake, "observers-stop", "--host", "ha", "--timeout", "60", run=run)
        assert {k: (v["stopped"], v["how"]) for k, v in stop["observers"].items() if k != "sampler"} == {
            "node": (True, "stop file"), "scrape": (True, "stop file")}
        assert not [pid for pid in pids if alive(pid)]
        rows = [json.loads(x) for x in gzip.decompress((tel / "scrape.jsonl.gz").read_bytes()).splitlines()]
        assert rows and rows[0]["target"] == "e0" and "atom:requests_total" in rows[0]["m"]
        assert (tel / "sampler-ha.json").exists() and (tel / "node-ha.log").exists()
    finally:
        for pid in pids:
            if alive(pid):
                os.kill(pid, signal.SIGKILL)


# -- read-from and log-slice (the driver's view of a log behind the prefix) ------------------------------------
def test_read_from_returns_whole_lines_and_rereads_a_rewritten_file(tmp_path):
    f = tmp_path / "aiperf.log"
    assert call("read-from", "--path", f) == {"ok": True, "exists": False, "size": None, "next": 0, "text": ""}
    f.write_bytes(b"one\ntwo\nthr")
    r = call("read-from", "--path", f)
    assert (r["text"], r["next"], r["reset"]) == ("one\ntwo\n", 8, False)
    assert call("read-from", "--path", f, "--offset", 8)["text"] == ""
    assert call("read-from", "--path", f, "--offset", 8, "--partial")["text"] == "thr"
    f.write_bytes(b"new\n")  # cut shorter than the offset: read from the start again
    r = call("read-from", "--path", f, "--offset", 8)
    assert (r["text"], r["next"], r["reset"]) == ("new\n", 4, True)


def test_log_slice_copies_a_byte_range_by_path_or_by_fd(tmp_path):
    run, log = tmp_path / "run", tmp_path / "srv.log"
    log.write_bytes(b"0123456789")
    out = call("log-slice", "--path", log, "--start", 3, "--end", 7, "--out", "logs/srv.log", run=run)
    assert (out["start"], out["end"], out["bytes"]) == (3, 7, 4)
    assert (run / "logs/srv.log").read_bytes() == b"3456"
    fp = FakeProc(tmp_path / "proc")
    fp.add(10, ["x"], fds={1: str(log)})
    out = call("--proc", fp.root, "log-slice", "--pid", 10, "--start", 8, "--out", "s.log", run=run)
    assert ((run / "s.log").read_bytes(), out["short"]) == (b"89", False)
    out = call("log-slice", "--path", log, "--start", 50, "--out", "t.log", run=run)
    assert (out["bytes"], out["short"]) == (0, True)  # the log was rewritten since the start offset
    assert "plain relative path" in call("log-slice", "--path", log, "--out", "../x.log", run=run)["error"]
    assert "--path or --pid" in call("log-slice", "--out", "y.log", run=run)["error"]

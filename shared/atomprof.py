"""Shared helpers for the ATOM profiling skills.

Skill scripts and tools import this module by path. It holds the ATOM
checkout lookup, input fetching, the exec-prefix transport, clock offsets,
the findings handoff block and its required keys, and environment redaction.
"""

import base64
import importlib.util
import json
import re
import shlex
import socket
import subprocess
import threading
import time
from pathlib import Path

# The one ssh argv prefix every remote step runs, rsync's `-e` included.
# Tests point it at a local fake.
SSH = ["ssh", "-o", "BatchMode=yes"]


def atom_root() -> Path:
    """The ATOM checkout that `import atom` loads, found without importing it."""
    spec = importlib.util.find_spec("atom")
    if spec is None or spec.origin is None:
        raise RuntimeError("`import atom` finds no ATOM package on this interpreter")
    return Path(spec.origin).parents[1]


def _split_remote(src: str):
    """(host, path) for `host:path`, None for a local path (rsync's rule)."""
    host, sep, path = src.partition(":")
    if sep and host and "/" not in host:
        return host, path
    return None


def fetch(srcs, run_dir) -> list:
    """Copy local paths or `host:path` sources into `<run_dir>/inputs/`.

    A local source lands in `inputs/`, a remote one in `inputs/<host>/`,
    each under its own base name. Remote sources go through rsync over
    `SSH`, in batch mode, so a missing key fails instead of prompting. When any
    source fails, raises RuntimeError listing one `scp` command per failed
    source for a human to run.
    """
    if isinstance(srcs, str):
        srcs = [srcs]
    inputs = Path(run_dir).resolve() / "inputs"
    fetched, failed = [], []
    for src in srcs:
        src = src.rstrip("/")
        remote = _split_remote(src)
        dest = (inputs / remote[0].rpartition("@")[2]) if remote else inputs
        dest.mkdir(parents=True, exist_ok=True)
        run = subprocess.run(
            ["rsync", "-a", "-e", shlex.join(SSH), src, f"{dest}/"],
            capture_output=True,
            text=True,
        )
        if run.returncode:
            failed.append((src, dest, run.stderr.strip()))
        else:
            fetched.append(dest / Path(remote[1] if remote else src).name)
    if failed:
        lines = [f"rsync failed for {len(failed)} source(s); copy them by hand:"]
        lines += [f"  scp -r {shlex.quote(s)} {shlex.quote(str(d))}/" for s, d, _ in failed]
        lines += [f"  ({s}: {err.splitlines()[-1] if err else 'no output'})" for s, _, err in failed]
        raise RuntimeError("\n".join(lines))
    return fetched


# Remote stamp loop: one epoch-ns stamp per input line. Written for a remote
# Python 3.6, which lacks time.time_ns().
_STAMP_LOOP = "import sys,time\nfor _ in sys.stdin: print(int(time.time()*1e9))"

# What an argv item may hold through an exec prefix: ssh hands the argv to a
# remote shell and docker exec does not, so only what both read alike passes.
SAFE_ARG = re.compile(r"[A-Za-z0-9_./:=,@%+-]+")


def exec_prefix(host=None, exec=None, node_exec=()) -> list:
    """The argv prefix that runs a command on `host`: the user's `exec`
    when given (`[]` = this host), else `SSH` to a remote host; then the
    node's own prefix (`docker exec -i <ctr>`, say) when it has one."""
    if exec is None:
        local = host in (None, "localhost", socket.gethostname(), socket.getfqdn())
        exec = [] if local else [*SSH, host]
    return [*exec, *node_exec]


def exec_argv(prefix, argv) -> list:
    """The user's exec prefix (`[]` for this host) followed by `argv`.

    Raises ValueError for an item a remote shell would split or expand; such
    a value goes on the program's stdin instead.
    """
    bad = [str(x) for x in argv if not SAFE_ARG.fullmatch(str(x))]
    if bad:
        raise ValueError(f"not safe through an exec prefix (pass it on stdin): {bad}")
    return [*prefix, *map(str, argv)]


_INSTALL = ("import base64, os, sys\n"
            "path, data = sys.argv[1], base64.b64decode({data!r})\n"
            "os.makedirs(os.path.dirname(path), exist_ok=True)\n"
            "with open(path + '.tmp', 'wb') as f:\n"
            "    f.write(data)\n"
            "os.replace(path + '.tmp', path)\n"
            "print(len(data))\n")


def install_file(prefix, src, dest, python="python3", timeout=None) -> int:
    """Copy the local file `src` to the path `dest` behind the exec prefix.

    `<python> -I - <dest>` runs a program read from stdin that holds the
    file, so no shell, scp or shared file system is assumed. Returns the byte
    count; raises RuntimeError when the far side did not write it, and
    subprocess.TimeoutExpired when it does not answer within `timeout` s.
    """
    data = Path(src).read_bytes()
    program = _INSTALL.format(data=base64.b64encode(data))
    run = subprocess.run(exec_argv(prefix, [python, "-I", "-", dest]), input=program.encode(),
                         capture_output=True, check=False, timeout=timeout)
    if run.returncode or run.stdout.split()[-1:] != [str(len(data)).encode()]:
        err = run.stderr.decode(errors="replace").strip()[-500:]
        raise RuntimeError(f"install of {dest} via {shlex.join(prefix) or 'this host'} failed: {err}")
    return len(data)


def clock_offset(host=None, *, exec=None, agent=None, python="python3", timeout=None) -> dict:
    """Clock offset of a host against this host, as a findings row.

    The local host is offset 0, method `local`. A remote host gets one
    session running a stamp loop, asked for ten stamps; offset is the remote
    stamp minus the local midpoint of the smallest-RTT round trip,
    uncertainty half that RTT. A `warning` key is added when |offset| +
    uncertainty exceeds 1 ms.

    By default the session is `SSH` to `host`, method `ssh`. With `exec`, the
    user's exec prefix for the host (`[]` = this host), it is that prefix
    running `<python> -I <agent> stamp-loop`, where `agent` is the sysprof
    agent's path as the far side sees it; method `exec`, `host` the row's
    label. Containers share their host's clock: a host's prefix is enough.
    A session that has not answered within `timeout` s is killed and raises
    RuntimeError, so a far side that never answers cannot hang the caller.
    """
    if exec is not None:
        if not exec:
            return _local_row(host)
        if not agent:
            raise ValueError("clock_offset(exec=...) needs agent=<the agent's path behind the prefix>")
        argv = exec_argv(exec, [python, "-I", agent, "stamp-loop"])
        return _stamp_offset(argv, host or shlex.join(exec), "exec", timeout)
    if host in (None, "localhost", socket.gethostname(), socket.getfqdn()):
        return _local_row(host)
    return _stamp_offset([*SSH, host, shlex.join(["python3", "-uc", _STAMP_LOOP])], host, "ssh", timeout)


def _local_row(host) -> dict:
    return {"host": host or socket.gethostname(), "offset_us": 0.0,
            "uncertainty_us": 0.0, "method": "local"}


def _stamp_offset(argv, host, method, timeout=None) -> dict:
    session = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE)
    fired = []

    def late():
        if session.poll() is None:
            fired.append(True)
            session.kill()

    deadline = threading.Timer(timeout, late) if timeout else None
    if deadline:
        deadline.daemon = True
        deadline.start()
    trips = []
    try:
        for _ in range(10):
            t0 = time.time_ns()
            session.stdin.write(b"\n")
            session.stdin.flush()
            stamp = session.stdout.readline()
            trips.append((t0, int(stamp), time.time_ns()))
    except (BrokenPipeError, ValueError):  # the session died; its stderr says why
        pass
    err = session.communicate()[1].decode(errors="replace")
    if deadline:
        deadline.cancel()
    if fired:
        raise RuntimeError(f"{method} {host}: stamp loop: no answer in {timeout:g} s")
    if len(trips) < 10:
        raise RuntimeError(f"{method} {host} failed: {err.strip()}")
    t0, remote, t1 = min(trips, key=lambda r: r[2] - r[0])
    row = {"host": host, "offset_us": (remote - (t0 + t1) / 2) / 1000,
           "uncertainty_us": (t1 - t0) / 2000, "method": method}
    if abs(row["offset_us"]) + row["uncertainty_us"] > 1000:
        row["warning"] = (f"clock of {host} is off by {row['offset_us']:.0f} us "
                          f"+/- {row['uncertainty_us']:.0f} us, over 1 ms")
    return row


_SECRET_NAME = re.compile("TOKEN|KEY|SECRET|PASSWORD", re.IGNORECASE)


def redact_env(env: dict) -> dict:
    """A copy of `env` with the value of every secret-looking name replaced."""
    return {k: "<redacted>" if _SECRET_NAME.search(k) else v for k, v in env.items()}


# Required handoff keys per layer. A spec is a type or tuple of types, a set
# of allowed strings, a dict of required keys (extra keys allowed), or a
# one-item list whose item spec every element must match.
NUM = (int, float)
OPT_NUM = (int, float, type(None))
OPT_INT = (int, type(None))
OPT_LIST = (list, type(None))
OPT_STR = (str, type(None))
ANY = object
RANK = (int, str)
INTRUSIONS = [{"kind": {"window", "collection", "download", "install"},
               "start_us": NUM, "end_us": NUM, "what": str}]
VIEWERS = [{"path": str, "open_with": str}]

REQUIRED = {
    "l1": {
        "inputs": ANY,
        "e2e": {
            "ttft_split_ms": {k: OPT_NUM for k in ("routing", "prefill_queue", "prefill_forward",
                                                   "kv_transfer_wait", "first_decode")},
            "itl_vs_batch": ANY,
            "throughput": ANY,
            "failures": {k: OPT_INT for k in ("kv_transfer", "cancelled", "empty_replies")},
        },
        "anomalies": [{"start_us": NUM, "end_us": NUM, "role": str, "instance": str,
                       "series": str, "regime": ANY}],
        "forward_verdict": {"verdict": {"inside", "outside"}, "itl_forward_share": NUM,
                            "ttft_forward_share": NUM, "ttft_queue_share": NUM},
        "clock_offsets": [{"host": str, "offset_us": NUM, "uncertainty_us": NUM, "method": str}],
        "intrusions": INTRUSIONS,
        "timeline": str,
        "l2_handoff": {"role": str, "instance": str, "suggested_window_s": NUM,
                       "step_regime": ANY, "baseline_forward_ms": NUM},
        "viewers": VIEWERS,
    },
    "l2": {
        "capture": {"instance": str, "host": str, "window": ANY,
                    "polluted_interval": (list, type(None)), "server_profiler_flags": ANY,
                    "server_pid": (int, type(None)), "server_env": (dict, type(None)),
                    "inflation": OPT_NUM, "l1_baseline_forward_ms": OPT_NUM},
        "ranks": [{"rank": RANK, "trace": str}],
        "rank_steps": [{"rank": RANK, "steps": ANY, "step_ms": ANY, "compute_ms": ANY,
                        "collective_ms": ANY, "wait_ms": ANY, "straggler": bool,
                        "dummy_share": OPT_NUM}],
        "breakdown": {"rank": RANK, "categories": ANY, "top_kernels": list, "overlap_ms": NUM,
                      "graph_mode": ANY, "launch_gap_share": NUM},
        "kernel_verdict": ANY,
        "l3_handoff": {"kernel": str, "grid": OPT_LIST, "block": OPT_LIST, "registers": OPT_NUM,
                       "lds_bytes": OPT_NUM, "time_share": NUM, "shapes": ANY, "shapes_source": str,
                       "step_regime": str, "tp": int, "dcp": int, "family": str,
                       "server_env": (dict, type(None))},
        "intrusions": INTRUSIONS,
        "viewers": VIEWERS,
    },
    "l3": {
        "run": {"venue": {"in_situ", "in_service", "standalone"}, "command": str,
                "tool_flags": ANY, "arch": str, "consistency": (dict, type(None)),
                "perturbation": ANY},
        "pipeline": dict,
        "verdict": {"class": str, "evidence": list},
        "directions": [{"text": str, "confidence": {"high", "low"}}],
        "intrusions": INTRUSIONS,
        "viewers": VIEWERS,
    },
}
# Keys a layer's block may hold, checked as REQUIRED's when present. L1's `host` is the host view's block,
# `artifacts/host/host.json` as `hostview analyze` writes it; a host whose clock was not taken has null offsets.
OPTIONAL = {
    "l1": {
        "host": {
            "spans": bool,
            "clocks": [{"host": str, "start_us": OPT_NUM, "end_us": OPT_NUM, "uncertainty_us": OPT_NUM,
                        "method": str}],
            "trace": str,
            "card": str,
            "verdict": {"path": str, "gpu_bound": str, "binding_role": str, "failing": [str]},
            "roles": [str],
            "tp_state": OPT_STR,
            "records_lost": OPT_INT,
            "missing": [{"input": str, "status": str}],
            "l2_target": (dict, type(None)),
        },
    },
}


def _check(value, spec, where: str, problems: list) -> None:
    if isinstance(spec, dict):
        if not isinstance(value, dict):
            problems.append(f"{where}: expected an object")
            return
        for key, sub in spec.items():
            path = f"{where}.{key}" if where else key
            if key in value:
                _check(value[key], sub, path, problems)
            else:
                problems.append(f"{path}: missing")
    elif isinstance(spec, list):
        if not isinstance(value, list):
            problems.append(f"{where}: expected a list")
            return
        for i, item in enumerate(value):
            _check(item, spec[0], f"{where}[{i}]", problems)
    elif isinstance(spec, set):
        if not isinstance(value, str) or value not in spec:
            problems.append(f"{where}: {value!r} is not one of {sorted(spec)}")
    elif not isinstance(value, spec):
        types = spec if isinstance(spec, tuple) else (spec,)
        names = " or ".join("null" if t is type(None) else t.__name__ for t in types)
        problems.append(f"{where}: {type(value).__name__}, expected {names}")


JSON_BLOCK = re.compile(r"^```json[ \t]*\n(.*?)^```", re.MULTILINE | re.DOTALL)


def findings_block(path, layers=None) -> dict:
    """The last fenced json block of a findings.md (or of `<run_dir>/findings.md`).

    Checks only that it parses and names one of `layers` (default: every
    layer of REQUIRED); raises ValueError with one line otherwise, and
    OSError when the file is unreadable.
    """
    layers = sorted(REQUIRED if layers is None else layers)
    path = Path(path)
    if path.is_dir():
        path = path / "findings.md"
    blocks = JSON_BLOCK.findall(path.read_text())
    if not blocks:
        raise ValueError(f"{path}: no fenced json block")
    try:
        block = json.loads(blocks[-1])
    except json.JSONDecodeError as e:
        raise ValueError(f"{path}: last json block does not parse: {e}") from None
    layer = block.get("layer") if isinstance(block, dict) else None
    if not isinstance(layer, str) or layer not in layers:
        raise ValueError(f"{path}: layer: expected one of {layers}")
    return block


def read_findings(path) -> dict:
    """`findings_block`, with its layer's REQUIRED keys and types checked, and its OPTIONAL ones when present.

    Raises ValueError with one line per problem.
    """
    block = findings_block(path)
    problems = []
    required = REQUIRED[block["layer"]]
    e2e = block.get("e2e")
    guard = e2e.get("topology_guard") if block["layer"] == "l1" and isinstance(e2e, dict) else None
    if guard and not isinstance(guard, dict):
        problems.append("e2e.topology_guard: expected an object")
    elif guard:
        _check(guard, {"status": {"not judged"}, "reason": str, "affected_servers": list},
               "e2e.topology_guard", problems)
        required = {**required,
                    "forward_verdict": {"verdict": {"not judged"}, "itl_forward_share": type(None),
                                        "ttft_forward_share": type(None), "ttft_queue_share": type(None),
                                        "reason": str},
                    "l2_handoff": dict}
        if block.get("l2_handoff"):
            problems.append("l2_handoff: must be empty for a guarded topology")
        if block.get("anomalies"):
            problems.append("anomalies: must be empty for a guarded topology")
        split = e2e.get("ttft_split_ms")
        if isinstance(split, dict) and any(value is not None for value in split.values()):
            problems.append("e2e.ttft_split_ms: must have null values for a guarded topology")
        if not guard.get("reason") or not guard.get("affected_servers"):
            problems.append("e2e.topology_guard: requires a reason and affected server evidence")
    _check(block, required, "", problems)
    for key, spec in OPTIONAL.get(block["layer"], {}).items():
        if key in block:
            _check(block[key], spec, key, problems)
    if problems:
        raise ValueError("\n".join(problems))
    return block

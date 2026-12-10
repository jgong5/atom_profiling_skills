# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""How the driver reaches a host or a node: the user's exec prefixes (``host.exec``, then ``node.exec``) in front of
``<python> -I <run_dir>/runtime/atom_sysprof_agent.py``. Stdlib only.

The skill names no ssh or docker: a prefix is whatever the user's site uses (``[]`` = the driver host). An ssh prefix
hands the argv to a remote shell and a docker one does not, so every argv item is checked against SAFE_ARG and any
other value (a server argv, a URL with a query, a regex) goes to the agent as one JSON object on stdin. Before the run
dir exists (plan, check, init), the agent runs from stdin (``python3 -I -``), its options on the argv; nothing is
written on the far side. The clock offset keeps D9's method: one session, a stamp loop, the smallest-RTT stamp of ten.
"""

from __future__ import annotations

import base64
import io
import json
import re
import shlex
import subprocess
import tarfile
import threading
import time
from pathlib import Path

RUNTIME = Path(__file__).resolve().parents[2] / "runtime"  # <skill-dir>/runtime
AGENT = "atom_sysprof_agent.py"
SAFE_ARG = re.compile(r"[A-Za-z0-9_./:=,@%+-]+")  # what ssh and docker exec both pass through alike
_INSTALL = ("import base64, os, sys\n"
            "path, data = sys.argv[1], base64.b64decode({data!r})\n"
            "os.makedirs(os.path.dirname(path), exist_ok=True)\n"
            "with open(path + '.tmp', 'wb') as f:\n"
            "    f.write(data)\n"
            "os.replace(path + '.tmp', path)\n"
            "print(len(data))\n")


class AgentError(RuntimeError):
    """An agent command that failed: its refusal, or why there is no answer."""


class _Deadline(threading.Timer):
    """Kills a streaming agent session still running after ``timeout`` s; ``fired`` says it did."""

    def __init__(self, proc: subprocess.Popen, timeout: float):
        super().__init__(timeout, self._kill, args=(proc,))
        self.daemon, self.fired = True, False
        self.start()

    def _kill(self, proc: subprocess.Popen) -> None:
        if proc.poll() is None:
            self.fired = True
            proc.kill()


def exec_argv(prefix: list[str], argv: list) -> list[str]:
    """``prefix`` + ``argv``; ValueError for an item a remote shell would split or expand (it goes on stdin)."""
    bad = [str(x) for x in argv if not SAFE_ARG.fullmatch(str(x))]
    if bad:
        raise ValueError(f"not safe through an exec prefix (pass it on stdin): {bad}")
    return [*prefix, *map(str, argv)]


def run_user(argv: list[str], timeout: float = 600.0, extra: list[str] | None = None) -> dict:
    """A user command on the driver host (a gate command, a log_exec through host.exec): rc and output tails."""
    cmd = [*argv, *(extra or [])]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
        rc, out, err = r.returncode, r.stdout, r.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        rc, out, err = None, b"", str(getattr(e, "strerror", None) or e).encode()
    return {"argv": cmd, "rc": rc, "stdout": out.decode(errors="replace")[-2000:],
            "stderr": err.decode(errors="replace")[-2000:], "at": round(t0, 3), "s": round(time.time() - t0, 2)}


class Where:
    """One place agent commands run: a host (outside containers) or a node (one pid namespace)."""

    def __init__(self, label: str, prefix: list[str], python: str, run_dir: str, procfs: str | None = None,
                 sysfs: str | None = None, installed: bool = True):
        self.label, self.prefix, self.python, self.run_dir = label, list(prefix), python, run_dir
        self.procfs, self.sysfs, self.installed = procfs, sysfs, installed

    @property
    def local(self) -> bool:
        return not self.prefix

    def agent_path(self) -> str:
        return f"{self.run_dir}/runtime/{AGENT}"

    def _roots(self) -> list[str]:
        return [*(["--proc", self.procfs] if self.procfs else []), *(["--sys", self.sysfs] if self.sysfs else [])]

    def argv(self, cmd: str, *args) -> list[str]:
        """The full argv of an installed agent command (positional args after the command)."""
        return exec_argv(self.prefix, [self.python, "-I", self.agent_path(), "--run", self.run_dir, *self._roots(),
                                       cmd, *args])

    def call(self, cmd: str, opts: dict | None = None, *, timeout: float = 600.0, check: bool = True) -> dict:
        """One agent command, its options as JSON on stdin (installed) or as argv (from stdin, before the run);
        its JSON answer. AgentError when it gives none, or (check) when it refuses."""
        opts = {k: v for k, v in (opts or {}).items() if v is not None}
        if self.installed:
            argv = self.argv("--json-stdin", cmd)
            data = json.dumps(opts).encode()
        else:
            flags = []
            for k, v in opts.items():
                flag = "--" + k.replace("_", "-")
                if v is True:
                    flags.append(flag)
                elif v is not False:
                    flags += [flag, ",".join(map(str, v)) if isinstance(v, list) else str(v)]
            argv = exec_argv(self.prefix, [self.python, "-I", "-", *self._roots(), cmd, *flags])
            data = (RUNTIME / AGENT).read_bytes()
        try:
            r = subprocess.run(argv, input=data, capture_output=True, timeout=timeout, check=False)
        except subprocess.TimeoutExpired:
            raise AgentError(f"{self.label}: agent {cmd}: no answer in {timeout:g} s") from None
        except OSError as e:
            raise AgentError(f"{self.label}: agent {cmd}: {e.strerror or e} ({shlex.join(self.prefix)})") from None
        lines = [x for x in r.stdout.decode(errors="replace").splitlines() if x.strip()]
        try:
            out = json.loads(lines[-1])
        except (IndexError, ValueError):
            err = r.stderr.decode(errors="replace").strip()[-600:]
            raise AgentError(f"{self.label}: agent {cmd}: exit {r.returncode}, no answer: {err}") from None
        if check and not out.get("ok", False):
            raise AgentError(f"{self.label}: agent {cmd}: {out.get('error') or out}")
        return out

    def install(self, files: list[Path]) -> dict:
        """The agent, then the other runtime files, into <run_dir>/runtime behind the prefix (no shared FS)."""
        agent = RUNTIME / AGENT
        data = agent.read_bytes()
        program = _INSTALL.format(data=base64.b64encode(data))
        r = subprocess.run(exec_argv(self.prefix, [self.python, "-I", "-", self.agent_path()]), input=program.encode(),
                           capture_output=True, check=False, timeout=300)
        if r.returncode or r.stdout.split()[-1:] != [str(len(data)).encode()]:
            raise AgentError(f"{self.label}: install of {self.agent_path()} failed: "
                             f"{r.stderr.decode(errors='replace').strip()[-500:]}")
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for p in files:
                tf.add(p, arcname=p.name, recursive=False)
        r = subprocess.run(self.argv("install"), input=buf.getvalue(), capture_output=True, check=False, timeout=300)
        try:
            out = json.loads(r.stdout.decode().strip().splitlines()[-1])
        except (IndexError, ValueError):
            out = {"ok": False, "error": r.stderr.decode(errors="replace")[-500:]}
        if not out.get("ok"):
            raise AgentError(f"{self.label}: install: {out.get('error')}")
        return out

    def clock(self, timeout: float = 60.0) -> dict:
        """This place's clock minus the driver's: the stamp loop through the prefix (D9), a clock_offset row."""
        if self.local:
            return {"host": self.label, "offset_us": 0.0, "uncertainty_us": 0.0, "method": "local"}
        session = subprocess.Popen(self.argv("stamp-loop"), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE)
        late = _Deadline(session, timeout)  # a far side that never answers cannot hang the run
        trips = []
        try:
            for _ in range(10):
                t0 = time.time_ns()
                session.stdin.write(b"\n")
                session.stdin.flush()
                stamp = session.stdout.readline()
                trips.append((t0, int(stamp), time.time_ns()))
        except (BrokenPipeError, ValueError):
            pass
        err = session.communicate()[1].decode(errors="replace")
        late.cancel()
        if late.fired:
            raise AgentError(f"{self.label}: stamp loop: no answer in {timeout:g} s")
        if len(trips) < 10:
            raise AgentError(f"{self.label}: stamp loop failed: {err.strip()[-500:]}")
        t0, remote, t1 = min(trips, key=lambda x: x[2] - x[0])
        row = {"host": self.label, "offset_us": (remote - (t0 + t1) / 2) / 1000, "uncertainty_us": (t1 - t0) / 2000,
               "method": "exec"}
        if abs(row["offset_us"]) + row["uncertainty_us"] > 1000:
            row["warning"] = (f"clock of {self.label} is off by {row['offset_us']:.0f} us "
                              f"+/- {row['uncertainty_us']:.0f} us, over 1 ms")
        return row

    def pack(self, subtrees: list[str], dest: Path, timeout: float = 7200.0) -> dict:
        """<run_dir>/<subtree>... behind the prefix, unpacked into ``dest`` (regular files only)."""
        p = subprocess.Popen(self.argv("pack", *subtrees), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        late = _Deadline(p, timeout)
        errs = []  # stderr is read alongside stdout: either pipe filling up while the other is read cannot stall it
        reader = threading.Thread(target=lambda: errs.append(p.stderr.read()), daemon=True)
        reader.start()
        try:
            with tarfile.open(fileobj=p.stdout, mode="r|*") as tf:
                tf.extractall(dest, filter="data")
            p.stdout.read()  # the end padding after the archive: the agent blocks writing it until it is read
        except tarfile.TarError as e:
            p.kill()
            p.wait()
            reader.join()
            late.cancel()
            if late.fired:
                raise AgentError(f"{self.label}: pack {subtrees}: no answer in {timeout:g} s") from None
            raise AgentError(f"{self.label}: pack: {e}: {errs[0].decode(errors='replace')[-500:]}") from None
        p.wait()
        reader.join()
        err = errs[0].decode(errors="replace")
        late.cancel()
        if late.fired:
            raise AgentError(f"{self.label}: pack {subtrees}: no answer in {timeout:g} s")
        try:
            out = json.loads(err.strip().splitlines()[-1])
        except (IndexError, ValueError):
            out = {"ok": False, "error": err[-500:]}
        if p.returncode or not out.get("ok"):
            raise AgentError(f"{self.label}: pack {subtrees}: {out.get('error') or err[-500:]}")
        return out

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""How the recorder reaches a host or a node: the user's exec prefixes (``host.exec``, then ``node.exec``) in front of
``<python> -I <run_dir>/host/runtime/atom_sysprof_agent.py``; ``Where.run_dir`` is the place's ``<run_dir>/host``.
Stdlib only.

The skill names no ssh or docker: a prefix is whatever the user's site uses (``[]`` = the driver host). An ssh prefix
hands the argv to a remote shell and a docker one does not, so every argv item is checked (``atomprof.exec_argv``) and
any other value (a server argv, a URL with a query, a regex) goes to the agent as one JSON object on stdin. Every agent
command runs the runtime installed in the run dir, after ``atomprof.install_file`` has put each of its files there.
The clock offset uses one session, a stamp loop, and the smallest-RTT stamp of ten.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "shared"))
from atomprof import exec_argv, install_file  # noqa: E402

RUNTIME = Path(__file__).resolve().parents[2] / "runtime"  # <skill-dir>/runtime
AGENT = "atom_sysprof_agent.py"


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


class Where:
    """One place agent commands run: a host (outside containers) or a node (one pid namespace)."""

    def __init__(self, label: str, prefix: list[str], python: str, run_dir: str, procfs: str | None = None,
                 sysfs: str | None = None):
        self.label, self.prefix, self.python, self.run_dir = label, list(prefix), python, run_dir
        self.procfs, self.sysfs = procfs, sysfs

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
        """One agent command of the installed runtime, its options as JSON on stdin; its JSON answer. AgentError when
        it gives none, or (check) when it refuses."""
        opts = {k: v for k, v in (opts or {}).items() if v is not None}
        try:
            r = subprocess.run(self.argv("--json-stdin", cmd), input=json.dumps(opts).encode(), capture_output=True,
                               timeout=timeout, check=False)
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

    def install(self, files: list[Path], timeout: float = 300.0) -> None:
        """Each runtime file into <run_dir>/runtime behind the prefix (no shared FS), one session a file."""
        for p in files:
            try:
                install_file(self.prefix, p, f"{self.run_dir}/runtime/{p.name}", self.python, timeout=timeout)
            except (RuntimeError, subprocess.TimeoutExpired) as e:
                raise AgentError(f"{self.label}: {e}") from None

    def clock(self, timeout: float = 60.0) -> dict:
        """This place's clock minus the driver's: the stamp loop through the prefix, a clock_offset row."""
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

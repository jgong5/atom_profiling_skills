# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""One node's sysprof dir -> process records.

Layout read here (the collector's, ``runtime/atom_sysprof_collector.py``)::

    procs.jsonl              one line per process: pid, ppid, role, title, host, first_seen,
                             key, stage, rank, start_ticks, start_boot_s, drain, threads_csv,
                             proc_csv, mojo, austin_interval_us (paths relative to the node dir)
    spans/spans-<host>-<pid>-<start_ticks>.bin
                             the attach hook's drain files (v1: spans-<host>-<pid>.bin)
    samples/<key>.mojo       austin through austin_tap.py (+ .idx arrivals, .end.json costs)
    threads/<key>.csv        "# clk_tck=N", then epoch,tid,comm,ticks
    proc/<key>.csv           "# clk_tck=N", then epoch,ticks,threads,rss_kb
    collector.json           the collector's self-accounting

``key`` is the pid, or ``<pid>-r<n>`` for a pid the collector saw again with
another start time. A dir without procs.jsonl (or with files it does not
name) is read by file name: a drain file's pid is the one its first header
holds (a host name may end in ``-<digits>``), another file's the name's last
``-`` part. A pid with several unnamed drain files (lives) gives the oldest
the pid's other files; each later one is a process of its own. Pids are the
collector's namespace (the server container's).
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field

from drain import DRAIN_GLOB, drain_pid

_PATH_FIELDS = {"drain": "spans", "mojo": "mojo", "threads_csv": "threads_csv", "proc_csv": "proc_csv"}


@dataclass
class ProcRec:
    pid: int
    key: str = ""
    ppid: int = 0
    role: str = ""
    title: str = ""
    host: str = ""
    first_seen: float = 0.0
    start_boot_s: float | None = None
    stage: int | None = None
    stage_source: str = ""  # record, title, role, or parent (<its source>)
    rank: int | None = None
    austin_interval_us: int | None = None
    spans: str | None = None
    mojo: str | None = None
    threads_csv: str | None = None
    proc_csv: str | None = None
    extra: dict = field(default_factory=dict)
    labels: list[str] = field(default_factory=list)  # more process labels (the sampler's)

    def __post_init__(self) -> None:
        self.key = self.key or str(self.pid)


def _key_of(path: str, suffix: str) -> str:
    return os.path.basename(path)[: -len(suffix)]


def _pid_of(key: str) -> int | None:
    """``<pid>`` -> pid; ``<pid>-r<n>`` (a reused pid) -> None."""
    try:
        return int(key.rsplit("-", 1)[-1])
    except ValueError:
        return None


class NodeDir:
    def __init__(self, path: str, host: str | None = None):
        self.path = path
        self.host = host or os.path.basename(os.path.normpath(path))
        self.extra_spans: list[str] = []  # other dirs of drain files (attach mode: the servers' own spans dir)

    def collector(self) -> dict:
        p = os.path.join(self.path, "collector.json")
        if not os.path.exists(p):
            return {}
        with open(p) as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:  # a collector killed mid-write
                return {}

    def _abs(self, rel: str) -> str | None:
        p = os.path.join(self.path, rel)
        return p if os.path.exists(p) else None

    def procs(self) -> dict[str, ProcRec]:
        """key -> record; a later procs.jsonl line of a key updates the earlier one."""
        out: dict[str, ProcRec] = {}
        p = os.path.join(self.path, "procs.jsonl")
        if os.path.exists(p):
            with open(p) as f:
                for line in f:
                    try:
                        d = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # a torn last line
                    pid = int(d["pid"])
                    key = str(d.get("key") or pid)
                    r = out.setdefault(key, ProcRec(pid, key))
                    for k, v in d.items():
                        if v is None or k in ("pid", "key"):
                            continue
                        if k in _PATH_FIELDS:
                            setattr(r, _PATH_FIELDS[k], self._abs(v))
                        elif k in ("spans", "extra") or not hasattr(r, k):
                            r.extra[k] = v
                        else:
                            setattr(r, k, v)
        named = {getattr(r, f) for r in out.values() for f in _PATH_FIELDS.values()}
        by_pid = {}
        for r in out.values():
            by_pid.setdefault(r.pid, r)  # the first life of a pid owns its unnamed files

        def rec_for(key: str) -> ProcRec | None:
            if key in out:
                return out[key]
            pid = _pid_of(key)
            if pid is None:
                return None
            if pid in by_pid:
                return by_pid[pid]
            r = out[key] = by_pid[pid] = ProcRec(pid, key)
            return r

        files = sorted((f for d in (os.path.join(self.path, "spans"), *self.extra_spans)
                        for f in glob.glob(os.path.join(d, DRAIN_GLOB))), key=os.path.getmtime)
        for f in files:  # only where procs.jsonl names no drain file
            if f in named or (pid := drain_pid(f)) is None:
                continue
            r = by_pid.get(pid) or rec_for(str(pid))
            if r is not None and r.spans is not None:  # a later life of a reused pid
                key = f"{pid}-{_key_of(f, '.bin').rsplit('-', 1)[-1]}"
                r = out.setdefault(key, ProcRec(pid, key))
            if r is not None and r.spans is None:
                r.spans = f
        for sub, suffix, attr in (("samples", ".mojo", "mojo"), ("threads", ".csv", "threads_csv"), ("proc", ".csv", "proc_csv")):
            for f in glob.glob(os.path.join(self.path, sub, "*" + suffix)):
                if f in named:
                    continue
                r = rec_for(_key_of(f, suffix))
                if r is not None and getattr(r, attr) is None:
                    setattr(r, attr, f)
        for r in out.values():
            r.host = r.host or self.host
        return out


def node_dirs(run: str) -> list[NodeDir]:
    root = os.path.join(run, "nodes")
    if not os.path.isdir(root):
        return []
    return [NodeDir(os.path.join(root, d)) for d in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, d))]

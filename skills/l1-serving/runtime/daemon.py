# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""What every long-running runtime script does the same way: lower its priority, stop on a signal or a stop
file, keep a tick that never piles up, write JSON whole or not at all, read a process's start ticks, and tell
whether a process carries the ATOM process title.

Stdlib only. A script imports it as a sibling, after putting its own directory on sys.path (it runs under
``python3 -I``, which leaves that directory off the path).
"""

import json
import os
import signal
import time


def lower_priority(idle: bool = True) -> dict:
    """SCHED_IDLE (unless idle is False) and nice 19, inherited by the children started after.
    -> what took: "policy" or "policy_error", "nice_error" when nice failed, and the "nice" now in force."""
    out = {}
    if idle:
        try:
            os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
            out["policy"] = "SCHED_IDLE"
        except (OSError, AttributeError) as e:
            out["policy_error"] = str(e)
    try:
        os.setpriority(os.PRIO_PROCESS, 0, 19)
    except OSError as e:
        out["nice_error"] = str(e)
    out["nice"] = os.getpriority(os.PRIO_PROCESS, 0)
    return out


def stop_signals() -> list:
    """SIGTERM and SIGINT stop the caller's loop: each one's name is appended to the list returned."""
    got = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda s, _f: got.append(signal.Signals(s).name))
    return got


def stop_file_seen(path) -> bool:
    """The stop file, from a listing of its dir. Opening a dir revalidates it on NFS (close-to-open), while a
    bare stat may trust a cached "no such file" for up to acdirmax (60 s) after another client created it."""
    d, base = os.path.split(os.path.abspath(path))
    try:
        return base in os.listdir(d)
    except OSError:
        return os.path.exists(path)


def next_due(due: float, every: float, rest: float = 0.0) -> float:
    """The monotonic time of the tick after the one due at `due`: a period on, or `rest` s from now when that
    has passed. A late tick is skipped, never run again to catch up."""
    return max(due + every, time.monotonic() + rest)


def write_json(path, data) -> None:
    """path whole or not at all: a temporary file beside it, then a rename."""
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        f.write(json.dumps(data, indent=1) + "\n")
    os.replace(tmp, path)


def start_ticks(pid: int, proc="/proc"):
    """Field 22 of <proc>/<pid>/stat, the start time in clock ticks since boot (a reused pid's differs);
    None when there is no such process."""
    try:
        with open(f"{proc}/{pid}/stat", "rb") as f:
            raw = f.read(1024)
    except OSError:
        return None
    fields = raw[raw.rfind(b")") + 2 :].split(None, 20)  # fields[k] is field k + 3
    return int(fields[19]) if len(fields) > 19 else None


def titled(prefix: str, comm: str, cmdline: str) -> bool:
    """Does the process carry the title <prefix>:: (ATOM's set_process_title)? Its comm, which the kernel cuts to 15
    characters, or its command line starts with it."""
    title = f"{prefix}::"
    return comm.startswith(title[:15]) or cmdline.startswith(title)

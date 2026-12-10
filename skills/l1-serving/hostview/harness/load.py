# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The load of one point: the AIPerf command line, and the watchdog that reads its log. Stdlib only.

The command is ``<aiperf> profile <load.args> <load.warmup> --url <load url> --concurrency C --benchmark-duration D
--slice-duration 1.0 --output-artifact-dir <run>/points/C<C>/aiperf`` with AIPERF_SERVER_METRICS_COLLECTION_INTERVAL=10
in its environment: AIPerf's default renders the servers' /metrics three times a second, which competes with the
SSE streams for the API server's GIL. The flags the harness sets are refused in the user's args (spec.FORCED).

The watchdog follows ``aiperf/logs/aiperf.log`` (and the console capture): the dated phase lines say when the
profiling phase starts and completes; an AIPerf that logged 'Run aborted' and is still there after abort_grace_s,
or whose logs stopped growing for watchdog_s, or that outlives the point's budget, is killed by its own process group
and the point fails, so a dead client never holds the GPUs idle.
"""

from __future__ import annotations

import re

from hostview.aiperf import LOG
from hostview.harness.spec import FORCED, forced_flags

ENV = {"AIPERF_SERVER_METRICS_COLLECTION_INTERVAL": "10"}
ABORTED = re.compile(r"Run aborted")
# runs AIPerf and writes its exit code to a file (127: it could not start); a watchdog kill leaves the file absent
RC_WRAPPER = ("import os, subprocess, sys\n"
              "try:\n"
              "    r = subprocess.call(sys.argv[2:])\n"
              "except OSError as e:\n"
              "    print(f'AIPerf did not start: {sys.argv[2]}: {e}', file=sys.stderr, flush=True)\n"
              "    r = 127\n"
              "open(sys.argv[1] + '.tmp', 'w').write(str(r))\n"
              "os.replace(sys.argv[1] + '.tmp', sys.argv[1])\n"
              "sys.exit(r)\n")


def aiperf_argv(load: dict, conc: int, out_dir: str) -> list[str]:
    """AIPerf's argv for one point; ValueError when the user's flags repeat a forced one."""
    bad = forced_flags([*load["args"], *load["warmup"]])
    if bad:
        raise ValueError(f"[load] args / warmup set {', '.join(bad)}: the harness sets {', '.join(FORCED)}")
    base = list(load["aiperf"])
    if base[-1:] != ["profile"]:
        base.append("profile")
    return [*base, *load["args"], *load["warmup"], "--url", load["url"], "--concurrency", str(int(conc)),
            "--benchmark-duration", f"{load['duration_s']:g}", "--slice-duration", "1.0",
            "--output-artifact-dir", out_dir]


class Watch:
    """The AIPerf logs as the driver reads them: profiling start / complete, the abort line, the last growth."""

    def __init__(self, now: float, idle_s: float, abort_grace_s: float, timeout_s: float):
        self.t0, self.idle_s, self.abort_grace_s, self.timeout_s = now, idle_s, abort_grace_s, timeout_s
        self.grown = now
        self.started: float | None = None  # driver time the profiling-start line was seen
        self.completed: dict | None = None  # the profiling-complete line's counts
        self.completed_at: float | None = None
        self.aborted: float | None = None
        self.abort_line: str | None = None

    def feed(self, now: float, text: str, grew: bool) -> None:
        if grew:
            self.grown = now
        for line in text.splitlines():
            if self.aborted is None and ABORTED.search(line):
                self.aborted, self.abort_line = now, line.strip()[:300]
            p = LOG.parse(line)
            ev = LOG.phase_event(p[3]) if p else None
            if not ev or "profiling" not in (ev[0], ev[1]):
                continue
            if ev[2] == "started" and self.started is None:
                self.started = now
            elif ev[2] == "complete" and self.completed is None:
                done = LOG.phase_done(p[3])
                self.completed, self.completed_at = (done[0] if done else {}), now

    def verdict(self, now: float) -> str | None:
        """Why AIPerf must be killed now, or None."""
        if self.aborted is not None and now - self.aborted >= self.abort_grace_s:
            return f"aborted ({self.abort_line})"
        if now - self.grown >= self.idle_s:
            return f"log idle {now - self.grown:.0f} s (watchdog {self.idle_s:g} s)"
        if now - self.t0 >= self.timeout_s:
            return f"timeout {self.timeout_s:g} s"
        return None

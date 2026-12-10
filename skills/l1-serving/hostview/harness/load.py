# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The user's AIPerf as the driver reads it: ``aiperf/logs/aiperf.log``'s dated phase lines say when the profiling
phase starts and completes. Stdlib only."""

from __future__ import annotations

from hostview.aiperf import LOG


class Watch:
    """The AIPerf log as the driver reads it: profiling start / complete."""

    def __init__(self):
        self.started: float | None = None  # driver time the profiling-start line was seen
        self.completed: dict | None = None  # the profiling-complete line's counts
        self.completed_at: float | None = None

    def feed(self, now: float, text: str) -> None:
        for line in text.splitlines():
            p = LOG.parse(line)
            ev = LOG.phase_event(p[3]) if p else None
            if not ev or "profiling" not in (ev[0], ev[1]):
                continue
            if ev[2] == "started" and self.started is None:
                self.started = now
            elif ev[2] == "complete" and self.completed is None:
                done = LOG.phase_done(p[3])
                self.completed, self.completed_at = (done[0] if done else {}), now

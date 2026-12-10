# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""AIPerf's log lines, read by the L1 serving skill and its host view (stdlib only); both import this file by path.

AIPerf writes each record twice: to ``logs/aiperf.log`` in its artifact dir as ``YYYY-mm-dd HH:MM:SS.mmm -
<logger> - <LEVEL> - <message>``, and to the console, which callers tee, as ``HH:MM:SS.mmm <LEVEL> <message>
(<file>.py:<line>)`` without a tty. Both stamps are the AIPerf host's local time with no zone. Phase lines name the
phase's kind in parentheses since AIPerf 0.12 (``Phase profiling (profiling) complete | completed=67,300,
cancelled=79, errors=0``); 0.8.0 wrote ``Phase profiling complete | ...``. Counts carry thousands separators.
"""

import re

DATED = re.compile(r"^(\d{4}-\d\d-\d\d) (\d\d):(\d\d):(\d\d)\.(\d{3}) - (\S+) - (\w+) - (.*)$")
CONSOLE = re.compile(r"^(\d\d):(\d\d):(\d\d)\.(\d{3}) (\w+)\s+(.*)$")
SOURCE = re.compile(r"\s*\([\w.]+\.py:\d+\)\s*$")  # the console line's "(file.py:N)" tail
PHASE = re.compile(r"^Phase (\S+)(?: \((\w+)\))? (started|sending complete|complete)\b")
CREDIT_START = re.compile(r"^Credit phase start: (\w+)")
_N = r"(\d+(?:,\d{3})*)"  # a count with thousands separators, not the comma after it
PHASE_DONE = re.compile(rf"Phase (\S+)(?: \((\w+)\))? complete \| completed={_N}, cancelled={_N}(?:, errors={_N})?")
OVERHEAD = re.compile(r"Event loop for (\S+) is taking too long to run\. Overhead: ([\d,.]+)ms")


def count(s: str | None) -> int | None:
    """A logged count without its thousands separators; None for an absent one."""
    return int(s.replace(",", "")) if s else None


def parse(line: str) -> tuple[str | None, float, str, str] | None:
    """(date or None for a console line, seconds of the day, level, message) of a line in either format; None for
    any other line (a traceback, a progress bar)."""
    line = line.rstrip("\n")
    if g := DATED.match(line):
        return g[1], int(g[2]) * 3600 + int(g[3]) * 60 + int(g[4]) + int(g[5]) / 1000, g[7], g[8]
    if g := CONSOLE.match(line):
        return None, int(g[1]) * 3600 + int(g[2]) * 60 + int(g[3]) + int(g[4]) / 1000, g[5], SOURCE.sub("", g[6])
    return None


def phase_event(msg: str) -> tuple[str, str | None, str] | None:
    """(phase name, kind or None, event) of a message: event 'started', 'sending complete' or 'complete' of a phase
    line, 'credit start' of a 'Credit phase start: <phase>' line; None for any other message."""
    if g := PHASE.match(msg):
        return g[1], g[2], g[3]
    if g := CREDIT_START.match(msg):
        return g[1], None, "credit start"
    return None


def phase_done(text: str, phase: str | None = None) -> list[dict]:
    """Each phase-complete line of ``phase`` (its name or kind; None: every phase), in order: {"phase", "kind",
    "completed", "cancelled", "errors"}, counts without separators, errors None when the line has none."""
    return [{"phase": m[1], "kind": m[2], "completed": count(m[3]), "cancelled": count(m[4]), "errors": count(m[5])}
            for m in PHASE_DONE.finditer(text) if phase is None or phase in (m[1], m[2])]

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Run austin -P and stamp its output stream with arrival times.

    austin_tap.py OUT.mojo -- austin -P -i 10ms -f -g -p PID

Writes OUT.mojo (the raw stream) and OUT.mojo.idx: one JSON header line
(clock pairs, argv) then little-endian (end_offset u64, CLOCK_BOOTTIME ns u64)
per read. Pipe mode flushes every sample (austin src/events.c), so each read
ends on sample boundaries and its arrival time bounds those samples' sweep
start from above. SIGINT/SIGTERM are forwarded to austin, which finishes its
sample and writes the closing metadata (src/austin.c); the tap drains to EOF.

A SIGKILL of everything at once (docker rm -f) loses at most FLUSH_S of samples:
both files are written from the tap's own buffers at the first read, then once
FLUSH_S has passed (or FLUSH_BYTES are held), the stream before the index entries
that point into it. (Unbuffered, a write per read costs +8 us a read on NFS.)
"""

import json
import os
import resource
import signal
import struct
import subprocess
import sys
import time

BOOT = time.CLOCK_BOOTTIME
FLUSH_NS = 500_000_000  # FLUSH_S = 0.5: stream bytes and index entries held at most this long
FLUSH_BYTES = 1 << 20
WRITE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_CLOEXEC", 0)


def epoch_minus_boot_ns(n=9):
    """Tightest (epoch - boot) over n bracketed reads."""
    best = None
    for _ in range(n):
        b0 = time.clock_gettime_ns(BOOT)
        e = time.time_ns()
        b1 = time.clock_gettime_ns(BOOT)
        if best is None or b1 - b0 < best[0]:
            best = (b1 - b0, e - (b0 + b1) // 2)
    return best[1]


def write_all(fd, data):
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]


def write_end(out, end):
    """OUT.mojo.end.json, whole or not at all."""
    tmp = out + ".end.json.tmp"
    with open(tmp, "w") as f:
        json.dump(end, f)
    os.replace(tmp, out + ".end.json")


def main():
    out = sys.argv[1]
    cmd = sys.argv[sys.argv.index("--") + 1 :]
    header = {"argv": cmd, "epoch_minus_boot_ns": epoch_minus_boot_ns(),
              "mono_minus_boot_ns": time.monotonic_ns() - time.clock_gettime_ns(BOOT)}
    proc, early = None, []

    def forward(s, _f):
        if proc is None:
            early.append(s)  # before austin exists: sent once it does
        else:
            proc.send_signal(s)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, forward)
    fo = os.open(out, WRITE_FLAGS, 0o644)
    fi = os.open(out + ".idx", WRITE_FLAGS, 0o644)
    header["spawn_boot_ns"] = time.clock_gettime_ns(BOOT)
    write_all(fi, (json.dumps(header) + "\n").encode())
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=sys.stderr)
    except OSError as e:
        write_end(out, {"rc": None, "error": f"spawn: {e}"})
        return 127
    if early:
        proc.send_signal(early[0])
    fd = proc.stdout.fileno()
    off, flushed_ns, error = 0, 0, None
    pack = struct.Struct("<QQ").pack
    buf, idx = bytearray(), bytearray()

    def flush():
        write_all(fo, buf)  # the stream first: an index entry never points past it
        write_all(fi, idx)
        buf.clear()
        idx.clear()

    while True:
        try:
            b = os.read(fd, 1 << 16)
        except InterruptedError:
            continue
        t = time.clock_gettime_ns(BOOT)
        if not b:
            break
        if error is not None:
            continue  # a failed file: drain until austin, told to stop, has ended
        buf += b
        off += len(b)
        idx += pack(off, t)
        if t - flushed_ns >= FLUSH_NS or len(buf) >= FLUSH_BYTES:
            try:
                flush()
            except OSError as e:  # ENOSPC, an NFS error: keep what is written, stop austin
                error = f"write: {e}"
                proc.send_signal(signal.SIGINT)
            flushed_ns = t
    if error is None:
        try:
            flush()
        except OSError as e:
            error = f"write: {e}"
    os.close(fo)
    os.close(fi)
    rc = proc.wait()
    ru_s, ru_c = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    end = {"epoch_minus_boot_ns_end": epoch_minus_boot_ns(), "rc": rc,
           "tap_cpu_s": ru_s.ru_utime + ru_s.ru_stime, "austin_cpu_s": ru_c.ru_utime + ru_c.ru_stime}
    if error is not None:
        end["error"] = error
    try:
        write_end(out, end)
    except OSError:
        pass  # the collector then counts no cost for this tap
    return rc


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The span drain file: its format, the hook's chunk writer and the reader's scan.

Stdlib only; the hook (atom_sysprof_spans.py) writes through it and the decoder, the
collector and the host view's node-directory reader read through it. A file is one or
more lives, each b"ATSPANF1" + u32 base, then chunks appended whole or not at all:
b"HDR1" + the ring's first `base` bytes (fixed header, JSON meta, thread table) when
they change, and b"REC1" + the fixed header + i64 lo, hi + records [lo, hi).
"""

import contextlib
import json
import os
import struct

REC = struct.Struct("<qIHBB")

HDR = struct.Struct("<8sIIIIqqqI")  # magic, version, pid, rec_size, nrec, mono0, real0, boot0, json_len
HDR_JSON_MAX = 60 * 1024
THR = struct.Struct("<qQ48s")  # native tid, ident, name
THR_OFF, THR_SLOTS = 64 * 1024, 256
BASE = THR_OFF + THR_SLOTS * THR.size  # records start here (80 KiB)

_REC_HEAD = 4 + HDR.size + 16  # "REC1", the fixed header, lo, hi
FILE_MAGIC, HDR_MAGIC = b"ATSPANF1", b"ATSPAN01"

DRAIN_GLOB = "spans-*.bin"


def drain_name(host: str, pid: int, start_ticks: int) -> str:
    """The drain file of one process life: spans-<host>-<pid>-<start_ticks>.bin.
    start_ticks (/proc/<pid>/stat field 22) differs for a pid's next life, so a reused
    pid never appends to an old life's file (v1 files, spans-<host>-<pid>.bin, could
    hold several lives: decode() reads one). parse_drain_name() reads it back."""
    return f"spans-{host}-{pid}-{start_ticks}.bin"


def parse_drain_name(name: str, host: str) -> tuple[int, int | None] | None:
    """spans-<host>-<pid>-<start_ticks>.bin -> (pid, start_ticks); the v1 name
    spans-<host>-<pid>.bin -> (pid, None); None for another host's file or another
    name. Parsed against the known host: a host name may itself end in -<digits>."""
    pre = f"spans-{host}-"
    if not (name.startswith(pre) and name.endswith(".bin")):
        return None
    parts = name[len(pre) : -len(".bin")].split("-")
    if len(parts) > 2 or not all(x.isdigit() for x in parts):
        return None
    return int(parts[0]), int(parts[1]) if len(parts) == 2 else None


def _append(fd: int, buf: bytes, good: int) -> int:
    """Append buf whole or not at all: a failed or short write (ENOSPC, NFS) is cut
    back to `good`, the size after the last whole chunk. -> the new good size."""
    try:
        n = os.write(fd, buf)
    except OSError:
        n = -1
    if n != len(buf):
        with contextlib.suppress(OSError):
            os.ftruncate(fd, good)
        raise OSError(f"short write ({n} of {len(buf)} B at {good})" if n >= 0 else f"write failed at {good}")
    return good + n


def _find_magic(fd: int, start: int, size: int) -> int:
    """Offset of the next b"ATSPANF1" at or after start, else -1."""
    pos = start
    while pos < size:
        buf = os.pread(fd, min(1 << 22, size - pos), pos)
        i = buf.find(FILE_MAGIC)
        if i >= 0:
            return pos + i
        if pos + len(buf) >= size or len(buf) <= 8:
            return -1
        pos += len(buf) - 7
    return -1


_SCAN_BLOCK = 4 << 20


def scan(fd: int, size: int, st: dict) -> list[dict]:
    """Pass 1, fixed parts only: per life (one ATSPANF1 block) its HDR1 offsets and
    REC1 chunks [body, records readable, lo, hi, mono, real, boot]. A cut or torn
    chunk keeps its whole records; a later life (a v1 file: a reused pid appended after
    a torn chunk) is found by its magic; anything else ends the scan (st truncated /
    corrupt say where)."""
    lives: list[dict] = []
    life, pos, end_ok = None, 0, 0
    blk_at, blk = 0, b""  # chunk heads from 4 MiB reads: a pread each costs a round trip on NFS
    while pos < size:
        if not blk_at <= pos <= blk_at + len(blk) - _REC_HEAD:
            blk_at, blk = pos, os.pread(fd, _SCAN_BLOCK, pos)
        head = blk[pos - blk_at:pos - blk_at + _REC_HEAD]
        bad = None
        if head[:8] == FILE_MAGIC and len(head) >= 12:
            life = {"start": pos, "base": struct.unpack_from("<I", head, 8)[0], "hdrs": [], "chunks": [],
                    "pid": None}
            lives.append(life)
            pos = end_ok = pos + 12
            continue
        tag = head[:4]
        if life is None:
            bad = "not a drain file (no ATSPANF1 block)"
        elif tag == b"HDR1":
            pid = struct.unpack_from("<I", head, 16)[0] if len(head) >= 20 else None
            if pos + 4 + life["base"] > size:
                bad = "header chunk cut"
            elif head[4:12] != HDR_MAGIC or (life["pid"] is not None and pid != life["pid"]):
                bad = "header chunk not this life's"
            else:
                life["pid"] = pid
                life["hdrs"].append(pos)
                pos = end_ok = pos + 4 + life["base"]
                continue
        elif tag == b"REC1" and len(head) == _REC_HEAD:
            h = HDR.unpack_from(head, 4)
            lo, hi = struct.unpack_from("<qq", head, 4 + HDR.size)
            if (h[0] != HDR_MAGIC or h[3] != REC.size or not 0 <= lo <= hi or hi - lo > max(h[4], 1)
                    or (life["pid"] is not None and h[2] != life["pid"])):
                bad = "record chunk header not this life's"
            else:
                life["pid"] = h[2]
                body = pos + _REC_HEAD
                n = max(0, min(hi - lo, (size - body) // REC.size))
                life["chunks"].append([body, n, lo, hi, h[5], h[6], h[7]])
                end_ok = body + n * REC.size
                if n == hi - lo:
                    pos = end_ok
                    continue
                bad = f"record chunk cut after {n} of {hi - lo} records"
        else:
            bad = "chunk cut in its tag or fixed header" if len(head) < _REC_HEAD else f"unknown chunk tag {tag!r}"
        # A torn chunk can hide a later life's start (v1 file names): look for it from
        # the start of this life's last chunk.
        last = -3
        if life is not None:
            last = max([life["start"], *life["hdrs"], *(c[0] - _REC_HEAD for c in life["chunks"])])
        nxt = _find_magic(fd, last + 4, size)
        st["corrupt"].append(f"{pos}: {bad}" + (f"; next life at {nxt}" if nxt >= 0 else ""))
        if nxt < 0 or nxt == pos:
            st["truncated"] = size - end_ok
            break
        if life is not None:  # what lies past the next life's magic is not this life's
            life["hdrs"] = [p for p in life["hdrs"] if p + 4 + life["base"] <= nxt]
            life["chunks"] = [c for c in life["chunks"] if c[0] <= nxt]
            for c in life["chunks"]:
                c[1] = min(c[1], (nxt - c[0]) // REC.size)
        pos = end_ok = nxt
    return lives


def read_header(fd: int, life: dict):
    """The life's last readable header: (meta, fixed tuple, raw bytes) or Nones (a copy
    taken mid-rewrite is torn: the one before it is used)."""
    for pos in reversed(life["hdrs"]):
        raw = os.pread(fd, life["base"], pos + 4)
        if len(raw) < HDR.size:
            continue
        h = HDR.unpack_from(raw, 0)
        try:
            meta = json.loads(raw[HDR.size:HDR.size + h[-1]])
        except ValueError:
            continue
        if isinstance(meta, dict):
            return meta, h, raw
    return None, None, None


def drain_pid(path: str) -> int | None:
    """A drain file's writer pid: from its first header (the drainer writes "ATSPANF1",
    the base size, then an HDR1 whose fixed part holds the pid at byte 28), else from
    the name (spans-<host>-<pid>-<start_ticks>.bin or v1 spans-<host>-<pid>.bin)."""
    try:
        with open(path, "rb") as f:
            head = f.read(32)
        if head[:8] == FILE_MAGIC and head[12:16] == b"HDR1" and len(head) == 32:
            return struct.unpack_from("<I", head, 28)[0]
    except OSError:
        pass
    parts = os.path.basename(path)[: -len(".bin")].split("-")
    if len(parts) >= 4 and parts[-1].isdigit() and parts[-2].isdigit():
        return int(parts[-2])
    return int(parts[-1]) if parts[-1].isdigit() else None


def write_block(fd: int) -> int:
    """Start a life: the file magic and the base size. -> the new good size."""
    return _append(fd, FILE_MAGIC + struct.pack("<I", BASE), os.fstat(fd).st_size)


def write_header(fd: int, mm, good: int) -> int:
    """The ring's first BASE bytes as a header chunk. -> the new good size."""
    return _append(fd, b"HDR1" + mm[:BASE], good)


def write_records(fd: int, mm, lo: int, hi: int, chunks, good: int) -> int:
    """Records [lo, hi), as (seq, bytes) chunks, under the ring's fixed header. -> the new good size."""
    return _append(fd, b"REC1" + mm[:HDR.size] + struct.pack("<qq", lo, hi) + b"".join(c for _, c in chunks), good)

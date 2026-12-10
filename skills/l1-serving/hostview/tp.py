# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""sysprof tracepoints: notes the engine writes into its process's sysprof ring.

Stdlib only; any ATOM process may import it. A call site is

    if tp.ON:
        tp.note(tp.PD_SUBMIT, xfer_key, n_blocks)

`ON` stays False until the sysprof attach hook arms this process (`arm`), so a
site costs one attribute read and a branch when sysprof is off. `note` hands
(kind, a, b) to the hook's sink, which writes a NOTE record (time, kind, thread
slot) and two VAL records (a, b: int64) into the ring: no allocation, lock, I/O
or GIL release. It never raises: an a or b of None counts as 0, and a note
with any other non-int is lost. A site runs at most ~1K times a second, never
per block or token, never in compiled or captured-graph code.

ROCm/ATOM#4348 (open) carries this API as `atom.utils.tracepoints` with the
same kind numbers; the hook arms that module first. This file is an older
tree's patch and the decoder's source of kind names.

Ids. `seq.id` is unique within one server launch only, so a note passes it as
is and a reader qualifies it by the process life the note came from (host, pid,
start ticks, which `INSTANCE` hashes). An id that crosses processes or nodes is
a `key`: a P->D transfer is key(producer IP, transfer_id) in this patch and
key(producer IP, producer base handshake port, transfer_id) in #4348 (the port
tells apart producers sharing a host), transfer_id being the producer head's
seq.id, which P's handoff params carry to D and D echoes in each write request.

Kinds (the ring stores the number: never renumber one). a, b:
  REQ_ARRIVE     EngineCore (P head, D): seq.id, key(external request id)
  REQ_ADMIT      EngineCore: seq.id, tokens it computes (blocks allocated); on D
                 (#4348) the tokens it must receive
  PP_BATCH       P head: metadata batch seq, rows (sent to every stage; #4348
                 notes it before the first send)
  PP_STAGE_RECV  P stage k: metadata batch seq, k
  PP_STAGE_DONE  P stage k: metadata batch seq (its forward RPC answered)
  RPC_ENQ        EngineCore: forward delta seq, key(method) (`call_func` RPCs)
  RPC_DEQ        worker: forward delta seq, key(method) (the same RPCs, decoded)
  PD_SUBMIT      P stage / pd-send: xfer key, blocks (write request received)
  PD_EXEC        P stage / pd-send: xfer key, blocks (a send worker took it)
  PD_DONE        P stage / pd-send: xfer key, ok (written, write-done handed off)
                 (#4348: b = consumer TP rank << 32 | blocks or ok: each D TP rank
                 sends its own write request; a reader takes b < 2^32 as rank 0)
  D_LANDED       D: seq.id, own prefix hit tokens << 32 | prompt tokens (KV landed, first decode)
  D_FIRST        EngineCore: seq.id (first token; on the P head: the prefill's)
  PD_HANDOFF     P head: seq.id, xfer key (prefill done, handoff params built)
  D_RECV         D: xfer key, seq.id (blocks allocated for the receive; #4348:
                 only with a transfer id, again on a re-admission after preemption)
  PD_NOTIFY      pd-send notifier: sends still queued (one notification sent)
The batch seq is the metadata fan-out's `BlockTableDelta.seq`, which every stage
decodes; the forward delta seq is the worker channel's, which an RPC that is not
a forward repeats from the forward before it; 0 when there is none yet (a codec
seq starts at 1). The KV aggregation poll is not an RPC note: it repeats at the
workers' round trip while D waits for KV.
"""

from __future__ import annotations

import os
import socket
import zlib

ON = False

REQ_ARRIVE = 1
REQ_ADMIT = 2
PP_BATCH = 3
PP_STAGE_RECV = 4
PP_STAGE_DONE = 5
RPC_ENQ = 6
RPC_DEQ = 7
PD_SUBMIT = 8
PD_EXEC = 9
PD_DONE = 10
D_LANDED = 11
D_FIRST = 12
PD_HANDOFF = 13
D_RECV = 14
PD_NOTIFY = 15

NAMES = {
    REQ_ARRIVE: "req.arrive",
    REQ_ADMIT: "req.admit",
    PP_BATCH: "pp.batch",
    PP_STAGE_RECV: "pp.stage_recv",
    PP_STAGE_DONE: "pp.stage_done",
    RPC_ENQ: "rpc.enq",
    RPC_DEQ: "rpc.deq",
    PD_SUBMIT: "pd.submit",
    PD_EXEC: "pd.exec",
    PD_DONE: "pd.done",
    D_LANDED: "d.landed",
    D_FIRST: "d.first",
    PD_HANDOFF: "pd.handoff",
    D_RECV: "d.recv",
    PD_NOTIFY: "pd.notify",
}

_sink = None


def note(kind: int, a: int = 0, b: int = 0) -> None:
    """One note through the armed sink; never raises."""
    try:
        _sink(kind, a or 0, b or 0)
    except Exception:  # noqa: BLE001, S110 - off, disarmed, or a / b not int64
        pass


def key(*parts) -> int:
    """A signed 64-bit id of `parts` (each as its str(), so 7 and "7" agree),
    the same in every process and run, unlike hash(); 0 if one cannot be made."""
    try:
        data = "\x1f".join(map(str, parts)).encode()
        k = zlib.crc32(data) << 32 | zlib.crc32(data[::-1])
    except Exception:  # noqa: BLE001 - a part whose str() raises
        return 0
    return k - (1 << 64) if k >> 63 else k


def arm(sink) -> None:
    """The attach hook, once it armed this process: notes go to sink(kind, a, b)."""
    global _sink, ON
    _sink = sink
    ON = True


def disarm() -> None:
    global _sink, ON
    ON = False
    _sink = None


def _start_ticks() -> int:
    """/proc/self/stat field 22, as the sysprof drain file name carries it."""
    try:
        with open("/proc/self/stat", "rb") as fh:
            raw = fh.read()
        return int(raw[raw.rindex(b")") + 2 :].split()[19])
    except (OSError, ValueError, IndexError):
        return 0


def _instance() -> int:
    return key(socket.gethostname(), os.getpid(), _start_ticks())


# This process life: host, pid and start ticks, which name its drain file too.
INSTANCE = _instance()


def _after_fork() -> None:
    # A forked child must not write into its parent's ring.
    global INSTANCE
    disarm()
    INSTANCE = _instance()


os.register_at_fork(after_in_child=_after_fork)

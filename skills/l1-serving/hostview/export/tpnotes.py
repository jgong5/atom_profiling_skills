# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Tracepoint notes (``atom.utils.tracepoints``) -> instants on their threads' tracks, with flows.

``write_process`` hands each process's decoded notes in its range to the export's one
``TpNotes`` (``add``); ``write`` puts them out once every process is in, so flows can
cross processes and nodes. A note is an instant of category ``tp`` named
``tp.NAMES[kind]`` (the drain header's names first) with int args ``tp`` (the kind),
``a``, ``b``, ``instance`` (the noting process life), ``seq_key`` where the note carries
a seq.id, ``hit_tokens`` / ``prompt_tokens`` on ``d.landed``, and on pd.submit / pd.exec /
pd.done ``ctp`` (the consumer TP rank: b >> 32 since ROCm/ATOM#4348, 0 on an older note) and
``blocks`` / ``ok`` (b & 0xFFFFFFFF). Flows, each link its own flow id:

  * one request inside one process life, by seq_key, in time order (P head:
    req.arrive -> req.admit -> d.first -> pd.handoff; D: req.arrive -> req.admit ->
    d.recv -> d.landed -> d.first);
  * one P->D transfer, by its key, from the D request's first d.recv (a re-admission
    after preemption notes it again): the P head pd.handoff nearest to it -> that
    d.recv -> each P stage process's first pd.submit of each consumer TP rank (the D
    rank's ask); on a stage, per consumer rank, the k-th submit -> the k-th exec of the
    key (one FIFO executor), an exec -> the next done of the key on its thread; each
    stage's last pd.done -> the D's d.landed;
  * one PP pass, by (P node, metadata batch seq > 0): the last head pp.batch up to
    1 ms after a stage's pp.stage_recv (#4348 notes it before the fan-out send, so it
    precedes every recv; the 1 ms covers an older patch's note after the send) -> that
    recv -> its next pp.stage_done.

seq.id restarts at every launch, so seq_key = tp.key(INSTANCE, seq.id), INSTANCE =
tp.key(host, pid, start_ticks) of the writer's life (its drain header): the value
tp.key(tp.INSTANCE, seq.id) has in that process. A link is drawn only when its end
comes after its start in the written (time) order: trace processor links flows in
time order, so cross-node clock error or a note placed after the send it reports
can drop one (counted in the notes).
"""

from __future__ import annotations

import bisect
import itertools
import zlib
from array import array
from collections import Counter, defaultdict

# The kinds, names and key() of ATOM's atom.utils.tracepoints, held equal to it by a test.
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
STATE_LOAD_OK = 16
STATE_LOAD_FAILED = 17
LOAD_JOINT_OK = 18
LOAD_JOINT_FAILED = 19
LOAD_ENGINE_OK = 20
LOAD_ENGINE_FAILED = 21
LOAD_IDENTITY_UNSUPPORTED = 22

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
    STATE_LOAD_OK: "state.load_ok",
    STATE_LOAD_FAILED: "state.load_failed",
    LOAD_JOINT_OK: "load.joint_ok",
    LOAD_JOINT_FAILED: "load.joint_failed",
    LOAD_ENGINE_OK: "load.engine_ok",
    LOAD_ENGINE_FAILED: "load.engine_failed",
    LOAD_IDENTITY_UNSUPPORTED: "load.identity_unsupported",
}


def key(*parts) -> int:
    """A signed 64-bit id of `parts` (each as its str(), so 7 and "7" agree),
    the same in every process and run, unlike hash(); 0 if one cannot be made."""
    try:
        data = "\x1f".join(map(str, parts)).encode()
        k = zlib.crc32(data) << 32 | zlib.crc32(data[::-1])
    except Exception:  # noqa: BLE001 - a part whose str() raises
        return 0
    return k - (1 << 64) if k >> 63 else k


LOAD_TERMINALS = frozenset({STATE_LOAD_OK, STATE_LOAD_FAILED, LOAD_JOINT_OK,
                            LOAD_JOINT_FAILED, LOAD_ENGINE_OK, LOAD_ENGINE_FAILED})

SEQ_A = frozenset({REQ_ARRIVE, REQ_ADMIT, D_LANDED, D_FIRST, PD_HANDOFF})  # a is a seq.id
SEQ_B = frozenset({D_RECV})  # b is
SEND = (PD_SUBMIT, PD_EXEC, PD_DONE)
FLOW0 = 1 << 56  # flow ids from here: the trace has no other flows
SLACK_NS = 1_000_000_000  # a match may sit this far after the note it answers (clock error)
PP_SLACK_NS = 1_000_000  # pp.batch after the stage's recv: the head's fan-out send, then its note (one node)
CATEGORY = "tp"


def _before(cands: list[int], ts: array, t: int, slack: int = SLACK_NS) -> int | None:
    """The last of `cands` (sorted by ts) at or before t + slack."""
    j = bisect.bisect_right([ts[i] for i in cands], t + slack) - 1
    return cands[j] if j >= 0 else None


def _nearest(cands: list[int], ts: array, t: int, slack: int = SLACK_NS) -> int | None:
    """The one of `cands` (sorted by ts) at or before t + slack nearest to t: an earlier
    process life's note neither wins over a later one skewed past t, nor the reverse."""
    tl = [ts[i] for i in cands]
    j = bisect.bisect_right(tl, t)
    best = cands[j - 1] if j else None
    if j < len(cands) and tl[j] <= t + slack and (best is None or tl[j] - t < t - ts[best]):
        best = cands[j]
    return best


class TpNotes:
    """Every process's notes of one export, as array columns (~45 B a note)."""

    def __init__(self) -> None:
        self.ts, self.track, self.kind = array("q"), array("q"), array("H")
        self.a, self.b, self.seq, self.life = array("q"), array("q"), array("q"), array("I")
        self.lives: list[dict] = []
        self._life_of: dict[str, int] = {}
        self.shift_ns = 0  # added to the notes add() takes (the noting node's clock offset)

    def __len__(self) -> int:
        return len(self.ts)

    def add(self, spans: dict, path: str, node_idx: int, tag: str, t_range: tuple[int, int],
            slot_tid: dict[int, int], thread_track) -> str | None:
        """One process's decoded notes in t_range (epoch ns); thread_track(tid) -> its track."""
        nt = spans.get("notes")
        if not nt:
            return None
        meta = spans["meta"]
        li = self._life_of.get(path)
        if li is None:
            li = self._life_of[path] = len(self.lives)
            self.lives.append({"node": node_idx, "tag": tag, "names": {**NAMES, **nt.names},
                               "instance": key(meta.get("host"), meta.get("pid"), meta.get("start_ticks"))})
        inst = self.lives[li]["instance"]
        m2e, (t0, t1) = spans["mono_to_epoch"] + self.shift_ns, t_range
        n_in = n_out = n_thread = 0
        for ts, slot, kind, a, b in nt:
            e = ts + m2e
            if e < t0 or e > t1:
                n_out += 1
                continue
            tid = slot_tid.get(slot)
            if tid is None:
                n_thread += 1
                continue
            self.ts.append(e)
            self.track.append(thread_track(tid))
            self.kind.append(kind)
            self.a.append(a)
            self.b.append(b)
            self.seq.append(key(inst, a) if kind in SEQ_A else key(inst, b) if kind in SEQ_B else 0)
            self.life.append(li)
            n_in += 1
        st = spans["stats"]
        return (f"{tag}: tp notes {n_in} ({n_out} outside the range, {n_thread} without a thread, "
                f"{st.get('notes_partial', 0)} partial (cut at the decoded edges, or a record lost); "
                f"tp {meta.get('tp', '?')!r}, "
                f"dropped {meta.get('tp_dropped', 0)})")

    def links(self) -> list[tuple[int, int, str]]:
        """(from, to, what) note index pairs: what 'request', 'handoff', 'ask', 'queue',
        'write', 'landing', 'pp.recv', 'pp.done'."""
        ts, kind, a, b, seq, life = self.ts, self.kind, self.a, self.b, self.seq, self.life
        by_seq: dict[int, list[int]] = defaultdict(list)
        handoff: dict[int, list[int]] = defaultdict(list)
        recv: dict[int, list[int]] = defaultdict(list)
        # key -> stage life -> consumer TP rank -> kind -> notes
        sends: dict[int, dict[int, dict[int, dict[int, list[int]]]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
        landed: dict[int, list[int]] = defaultdict(list)
        pp_batch: dict[tuple[int, int], list[int]] = defaultdict(list)
        pp_recv: dict[tuple[int, int], list[int]] = defaultdict(list)
        pp_done: dict[tuple[int, int], list[int]] = defaultdict(list)
        recv_seen: set[int] = set()
        for i in sorted(range(len(ts)), key=ts.__getitem__):  # every list below in time order
            k = kind[i]
            if seq[i]:
                by_seq[seq[i]].append(i)
            if k == PD_HANDOFF:
                handoff[b[i]].append(i)
            elif k == D_RECV:
                if seq[i] not in recv_seen:  # the request's first: a re-admission notes it again
                    recv_seen.add(seq[i])
                    recv[a[i]].append(i)
            elif k in SEND:
                sends[a[i]][life[i]][b[i] >> 32][k].append(i)
            elif k == D_LANDED:
                landed[seq[i]].append(i)
            elif k in (PP_BATCH, PP_STAGE_RECV, PP_STAGE_DONE) and a[i] > 0:
                node = self.lives[life[i]]["node"]
                if k == PP_BATCH:
                    pp_batch[(node, a[i])].append(i)
                elif k == PP_STAGE_RECV:
                    pp_recv[(node, a[i])].append(i)
                else:
                    pp_done[(life[i], a[i])].append(i)
        out: list[tuple[int, int, str]] = []
        for idx in by_seq.values():
            out += [(x, y, "request") for x, y in itertools.pairwise(idx)]
        for key in set(handoff) | set(recv) | set(sends):
            hs, rs = handoff.get(key, []), recv.get(key, [])
            for r in rs:
                h = _nearest(hs, ts, ts[r])
                if h is not None:
                    out.append((h, r, "handoff"))
            for per_rank in sends.get(key, {}).values():
                last = None  # (the stage's last done, its d.recv)
                for per_kind in per_rank.values():
                    subs, exs, dns = per_kind[PD_SUBMIT], per_kind[PD_EXEC], per_kind[PD_DONE]
                    first = (subs or exs or dns)[0]
                    r = _before(rs, ts, ts[first])
                    src = r if r is not None else _before(hs, ts, ts[first])
                    if src is not None and subs:
                        out.append((src, subs[0], "ask"))
                    if subs and len(subs) == len(exs):  # fail closed: a lost note would shift every pair
                        out += [(s, e, "queue") for s, e in zip(subs, exs, strict=True)]
                    per_thread: dict[int, list[list[int]]] = defaultdict(lambda: [[], []])
                    for e in exs:
                        per_thread[self.track[e]][0].append(e)
                    for d in dns:
                        per_thread[self.track[d]][1].append(d)
                    for e_l, d_l in per_thread.values():
                        if len(e_l) == len(d_l):
                            out += [(e, d, "write") for e, d in zip(e_l, d_l, strict=True)]
                    if dns and (last is None or ts[dns[-1]] >= ts[last[0]]):
                        last = (dns[-1], r)
                if last is not None and last[1] is not None:  # the stage's last done, whichever rank's
                    ld = landed.get(seq[last[1]], [])
                    if ld:
                        out.append((last[0], ld[0], "landing"))
        for (node, n), rcv in pp_recv.items():
            hb = pp_batch.get((node, n), [])
            for r in rcv:
                h = _before(hb, ts, ts[r], PP_SLACK_NS)
                if h is not None:
                    out.append((h, r, "pp.recv"))
                ds = pp_done.get((life[r], n), [])
                j = bisect.bisect_left([ts[d] for d in ds], ts[r])
                if j < len(ds):
                    out.append((r, ds[j], "pp.done"))
        return out

    def write(self, w) -> list[str]:
        """Every note as an instant, in time order, with its flows; -> export notes."""
        n = len(self.ts)
        if not n:
            return []
        order = sorted(range(n), key=lambda i: (self.ts[i], i))
        pos = array("q", bytes(8 * n))
        for r, i in enumerate(order):
            pos[i] = r
        out_f: dict[int, list[int]] = defaultdict(list)
        in_f: dict[int, list[int]] = defaultdict(list)
        drawn, against = Counter(), Counter()
        fid = FLOW0
        for s, d, what in self.links():
            if pos[s] >= pos[d]:
                against[what] += 1
                continue
            fid += 1
            out_f[s].append(fid)
            in_f[d].append(fid)
            drawn[what] += 1
        for i in order:
            k, a, b = self.kind[i], self.a[i], self.b[i]
            args = {"tp": k, "a": a, "b": b, "instance": self.lives[self.life[i]]["instance"]}
            if self.seq[i]:
                args["seq_key"] = self.seq[i]
            if k in LOAD_TERMINALS:
                args["request_id"] = a
                args["generation"] = b
            if k == D_LANDED:
                args["hit_tokens"], args["prompt_tokens"] = b >> 32, b & 0xFFFFFFFF
            elif k in SEND:  # consumer TP rank << 32 | blocks (ok on pd.done)
                args["ctp"], args["ok" if k == PD_DONE else "blocks"] = b >> 32, b & 0xFFFFFFFF
            name = self.lives[self.life[i]]["names"].get(k) or f"tp.{k}"
            w.instant(self.track[i], self.ts[i], name, args, flows=out_f.get(i, ()),
                      terminating_flows=in_f.get(i, ()), category=CATEGORY)
        by_kind = Counter(self.kind)
        notes = [f"tp notes: {n} instants from {len(self.lives)} processes ("
                 + ", ".join(f"{NAMES.get(k, k)} {c}" for k, c in sorted(by_kind.items())) + "); flows "
                 + (", ".join(f"{w_} {c}" for w_, c in sorted(drawn.items())) or "none")]
        if against:
            notes.append("tp flows not drawn (end not after start: clock error or note placement): "
                         + ", ".join(f"{w_} {c}" for w_, c in sorted(against.items())))
        return notes

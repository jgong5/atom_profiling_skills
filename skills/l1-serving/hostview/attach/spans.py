# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM sysprof: phase spans in every ATOM process role, from a start-up hook.

Standalone (stdlib only, mountable outside the atom package): deployed as
`atom_sysprof_spans.py` next to `atom_sysprof_catalog.py` (catalog.py, the roles' span
lists). `python3.12 spans.py --selftest` runs it on toy loops (one process, then two
roles in two child processes) and decodes what they recorded.

What it does:
  * install() (sitecustomize, ATOM_SYSPROF_SPANS=1) adds a meta-path finder and a
    PY_START trigger on each role's loop (catalog.ROLES). The first trigger a process
    runs arms that role, once: pp_head, pp_stage, runner, pd_send, engine_core.
  * CPython 3.12 sys.monitoring, LOCAL events only: PY_START / PY_RETURN on the code
    objects of the armed role's targets (PY_YIELD / PY_RESUME too for one flagged
    "gen"). Nothing else in the interpreter is instrumented.
  * each event -> one 16-byte record (ts_ns, seq32, fid, kind, thread slot) packed with
    struct.pack_into into a preallocated mmap ring. No GC-tracked allocation on the hot
    path (ints only), no I/O, no GIL release.
  * "cpu" spans also record CLOCK_THREAD_CPUTIME at enter / exit (one syscall each), so
    wall - cpu inside the span = GIL wait + blocking.
  * gc.callbacks start / stop -> GC records on whatever thread ran the pass.
  * a daemon drainer thread copies the ring to $ATOM_SYSPROF_SPANS_DIR once a second,
    one file per process life: spans-<host>-<pid>-<start_ticks>.bin (drain_name();
    start_ticks = /proc/self/stat field 22, the collector's start_ticks). The header
    (targets, thread table, role / pid / ppid / title / host) is rewritten when it
    changes, so a title set after arming (setproctitle) still lands. A chunk lands
    whole or not at all; a failed round (disk full) is retried.
  * decode() reads a drain file back, streaming: optionally only a time range, never
    raising on a cut or torn file (a SIGKILL at teardown).
  * args (catalog flags `arg:` / `ret:`, low-rate targets only): up to ARGS_MAX int64s a
    span read from the monitored function's frame (parameters at PY_START, any local or
    the return value `_rv` at PY_RETURN), one ARG record each; decode() hangs them on the
    slice (Slices.args_of / arg_map). Targets without args keep the plain callbacks.
  * tracepoint notes: arming a role also arms the engine tree's tracepoint module,
    atom.utils.tracepoints, else atom.sysprof.tp (older trees), when it has one
    (note(kind, a, b) at the engine's own call sites): one NOTE record (time, tp
    kind, thread slot) and two (NOTE_A, NOTE_B: a, b) a note; decode() returns them
    as "notes" (Notes). Kinds 32-34, so decoders older than notes skip them.
PY_UNWIND cannot be a local event in 3.12: an exit by exception has no record; the
decoder closes such a span at its parent's exit.

Env:
  ATOM_SYSPROF_SPANS=1            install (sitecustomize gate)
  ATOM_SYSPROF_SPANS_DIR=<dir>    drainer output dir (spans-<host>-<pid>-<start_ticks>.bin); unset: ring only
  ATOM_SYSPROF_ROLES=a,b          arm only these roles (default: every catalog role)
  ATOM_SYSPROF_SPANS_RECORDS=<n>  ring records, power of two (default: the role's)
  ATOM_SYSPROF_SPANS_RING_DIR=<d> file-backed ring <d>/atom-spans-<pid>-<start_ticks>.ring (tmpfs only)
  ATOM_SYSPROF_SPANS_EXTRA=[role/]mod:Qual.name=label[@cpu][@gen][@arg:n=len(x)],...   more
                                  targets (no role/: every role; @-tokens are catalog flags)
  ATOM_SYSPROF_ARGS=1|0           every catalog arg on (also the opt-in `arg?:` / `ret?:`) |
                                  none (plain callbacks only); unset: the catalog's default ones
  ATOM_SYSPROF_SPANS_ONLY=1       only the EXTRA targets (tests)
  ATOM_SYSPROF_SPANS_TRIGGER=[role=]mod:Qual.name,...   replace a role's triggers
                                  (no role=: pp_head; tests and benches)
  ATOM_SYSPROF_TP=0               do not arm the tracepoint module (its sites stay off)
"""

from __future__ import annotations

import ast
import bisect
import contextlib
import gc
import importlib.abc
import importlib.util
import inspect
import itertools
import json
import mmap
import operator
import os
import re
import socket
import statistics
import struct
import sys
import threading
import time
import types
import zlib
from array import array

try:
    from . import catalog as _catalog
except ImportError:  # standalone: the catalog sits next to this file
    _here = os.path.dirname(os.path.abspath(__file__))
    for _name in ("atom_sysprof_catalog.py", "catalog.py"):
        _path = os.path.join(_here, _name)
        if os.path.exists(_path):
            _spec = importlib.util.spec_from_file_location("atom_sysprof_catalog", _path)
            _catalog = importlib.util.module_from_spec(_spec)
            _spec.loader.exec_module(_catalog)
            break
    else:
        raise ImportError(f"sysprof spans: no atom_sysprof_catalog.py next to {__file__}") from None

# record: ts_ns (or thread-CPU ns for CPU_*), seq32, fid (GC: generation / collected), kind, thread slot
REC = struct.Struct("<qIHBB")
ENTER, EXIT, GC_START, GC_STOP, YIELD, RESUME, CPU_ENTER, CPU_EXIT = 1, 2, 3, 4, 5, 6, 7, 8
ARG0, ARGS_MAX = 9, 3  # kinds ARG0.. ARG0+2: a span's int64 args, the value in the ts field
# a tp note: NOTE (ts, fid = tp kind), then NOTE_A / NOTE_B (a / b in the ts field, fid = NOTE's seq & 0xFFFF)
NOTE, NOTE_A, NOTE_B = 32, 33, 34
_NOTE_CHECK = struct.Struct("<qqH")  # a, b, kind: packed into a scratch before any ring slot is claimed
HDR = struct.Struct("<8sIIIIqqqI")  # magic, version, pid, rec_size, nrec, mono0, real0, boot0, json_len
HDR_JSON_MAX = 60 * 1024
THR = struct.Struct("<qQ48s")  # native tid, ident, name
THR_OFF, THR_SLOTS = 64 * 1024, 256
BASE = THR_OFF + THR_SLOTS * THR.size  # records start here (80 KiB)
_GEN_FLAGS = inspect.CO_GENERATOR | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR
DEFAULT_RECORDS = 1 << 22

M = sys.monitoring
E = M.events
_S: dict = {"armed": False, "role": None, "mm": None, "tool": None, "trigger_tool": None, "ncpu": 0}
_ROLES: dict[str, dict] = {}  # role -> {"triggers": [(mod, qual)], "spans": [(mod, qual, label, flags)]}
_WATCH: set[str] = set()  # modules the finder resolves as they load
_TRIG: dict[str, list[tuple[str, str]]] = {}  # module -> [(qualname, role)]
_TRIGGER_CODES: dict[int, tuple[str, object]] = {}  # id(code) -> (role, code)
_SPEC: dict[str, list[list]] = {}  # the armed role's: module -> [[qualname, label, flags, fid], ...]
_TARGETS: dict[int, dict] = {}  # fid -> resolved target
_FID: dict[int, int] = {}  # id(code) -> fid (targets only; codes kept alive in _TARGETS)
_LOADED: set[str] = set()  # modules the armed role looked its targets up in
_TSLOT: dict[int, int] = {}  # threading.get_ident() -> slot
_SLOT_SEQ = itertools.count(1)
_SEQ = itertools.count()  # one ring cursor for every thread: next() is atomic under the GIL
_FINDING = threading.local()  # the module names this thread's _Finder.find_spec is resolving
SHARED_SLOT = 255  # every thread past the 254th shares it (its table row: the last one's)
ERRORS_KEPT = 50  # the header keeps the last errors only (its JSON must stay whole)
_ARG_TOKEN = re.compile(r"^(arg|ret)(\?)?:([a-z][a-z0-9_]*)=(.+)$")  # flags token: [opt-in] name=expr
_ARG_RESERVED = frozenset({"cpu_ms", "offcpu_ms", "flags", "queue_ms", "collected"})  # export's slice args
_ARG_FAULTS = [0]  # a capture that raised past its own guards (never expected): counted, never raised
_TP_DROPS = [0]  # tp notes not written (a or b not an int64): counted, never raised


def _flag_tokens(flags: str) -> tuple[set[str], list[tuple[str, bool, str, str]]]:
    """A catalog flags string -> (plain flags, [(at, opt_in, name, expr)]), at "start" | "return".
    Tokens split on ","; an arg expr holds none (its grammar has no tuples or calls of two)."""
    plain, args = set(), []
    for tok in filter(None, (s.strip() for s in flags.split(","))):
        m = _ARG_TOKEN.match(tok)
        if m:
            args.append(("start" if m[1] == "arg" else "return", bool(m[2]), m[3], m[4].strip()))
        else:
            plain.add(tok)
    return plain, args


def _args_mode() -> str:
    """ATOM_SYSPROF_ARGS: "all" (1), "off" (0), else "default" (the catalog's non-opt-in args)."""
    v = os.environ.get("ATOM_SYSPROF_ARGS", "").strip().lower()
    mode = {"1": "all", "all": "all", "on": "all", "0": "off", "off": "off", "": "default", "default": "default"}.get(v)
    if mode is None:
        _note_error(f"ATOM_SYSPROF_ARGS={v!r} is not 1 / 0: the catalog's default args")
        mode = "default"
    return mode


def _active_flags(flags: str, mode: str) -> str:
    """The flags with the arg tokens `mode` keeps: none (off), all, or those without "?"."""
    keep = []
    for tok in filter(None, (s.strip() for s in flags.split(","))):
        m = _ARG_TOKEN.match(tok)
        if m and (mode == "off" or (mode == "default" and m[2])):
            continue
        keep.append(tok)
    return ",".join(keep)


def _parse_extra(text: str):
    """[role/]mod:Qual=label[@cpu][@gen][@arg:n=expr] -> (role or None, mod, qual, label, flags)."""
    for item in filter(None, (s.strip() for s in text.split(","))):
        target, _, label = item.partition("=")
        label, *flags = label.split("@")
        role, _, target = target.rpartition("/")
        mod, _, qual = target.partition(":")
        if not mod or not qual:
            _note_error(f"ATOM_SYSPROF_SPANS_EXTRA item {item!r} is not [role/]mod:Qual=label: skipped")
            continue
        yield role or None, mod, qual, label or qual, ",".join(flags)


def _plan_roles() -> dict[str, dict]:
    """The catalog's roles with the env's restriction, extra targets and triggers."""
    mode = _S["args_mode"] = _args_mode()
    roles = {name: {"triggers": list(r["triggers"]), "records": r.get("records", DEFAULT_RECORDS),
                    "spans": [] if os.environ.get("ATOM_SYSPROF_SPANS_ONLY") == "1"
                    else [(m, q, lb, _active_flags(fl, mode)) for m, q, lb, fl in r["spans"]]}
             for name, r in _catalog.ROLES.items()}
    replaced: set[str] = set()
    for item in filter(None, (s.strip() for s in os.environ.get("ATOM_SYSPROF_SPANS_TRIGGER", "").split(","))):
        role, _, target = item.rpartition("=")
        role = role or "pp_head"
        mod, _, qual = target.partition(":")
        if not mod or not qual:
            _note_error(f"ATOM_SYSPROF_SPANS_TRIGGER item {item!r} is not [role=]mod:Qual: skipped")
            continue
        r = roles.setdefault(role, {"triggers": [], "spans": [], "records": DEFAULT_RECORDS})
        if role not in replaced:  # the env's triggers replace the catalog's
            r["triggers"] = []
            replaced.add(role)
        r["triggers"].append((mod, qual))
    for role, mod, qual, label, flags in _parse_extra(os.environ.get("ATOM_SYSPROF_SPANS_EXTRA", "")):
        for name in [role] if role else list(roles):
            r = roles.setdefault(name, {"triggers": [], "spans": [], "records": DEFAULT_RECORDS})
            r["spans"].append((mod, qual, label, _active_flags(flags, mode)))
    only = {s.strip() for s in os.environ.get("ATOM_SYSPROF_ROLES", "").split(",") if s.strip()}
    return {name: r for name, r in roles.items() if not only or name in only}


# --------------------------------------------------------------------- resolution
def _find_local_code(outer, qualname: str):
    """The code object `qualname` (a.<locals>.b ...) among `outer`'s nested constants."""
    found, stack = [], [outer]
    while stack:
        code = stack.pop()
        for const in code.co_consts:
            if isinstance(const, types.CodeType):
                if const.co_qualname == qualname:
                    found.append(const)
                stack.append(const)
    if len(found) != 1:
        raise AttributeError(f"{qualname}: {len(found)} code objects")
    return found[0]


def _lookup(module, qualname: str):
    if ".<locals>." in qualname:
        outer = _lookup(module, qualname.partition(".<locals>.")[0])
        return _find_local_code(outer, qualname)
    obj = module
    for part in qualname.split("."):
        obj = inspect.getattr_static(obj, part)  # no descriptor calls, no __getattr__
    obj = getattr(obj, "__func__", obj)  # staticmethod / classmethod
    if isinstance(obj, property):
        obj = obj.fget
    return inspect.unwrap(obj).__code__  # functools.wraps: the body, not the wrapper


def _resolve_module(module) -> None:
    name = module.__name__
    if not _S["armed"]:
        for qual, role in _TRIG.get(name, ()):
            try:
                _add_trigger(role, _lookup(module, qual))
            except (AttributeError, TypeError):
                continue
        return
    changed = False
    for entry in _SPEC.get(name, ()):
        qual, label, flags, fid = entry
        if fid in _TARGETS:
            continue
        try:
            code = _lookup(module, qual)
        except (AttributeError, TypeError):
            continue  # retried at arm time (a later patch may define it)
        except Exception as exc:  # noqa: BLE001 - one bad target, not the import
            _TARGETS[fid] = {"fid": fid, "module": name, "qualname": qual, "label": label,
                             "refused": f"lookup failed: {exc!r}"}
            changed = True
            continue
        base = {"fid": fid, "module": name, "qualname": qual, "label": label}
        gen = bool(code.co_flags & _GEN_FLAGS)
        plain, arg_specs = _flag_tokens(flags)
        refused = None
        if code.co_qualname != qual:
            refused = f"code is {code.co_qualname} (an alias, or a wrapper without functools.wraps)"
        elif id(code) in _FID:
            refused = f"same code as fid {_FID[id(code)]}"
        elif gen and "gen" not in plain:
            refused = "generator: flag it 'gen' (PY_YIELD/PY_RESUME)"
        if refused:
            _TARGETS[fid] = {**base, "refused": refused}
            changed = True
            continue
        info = {**base, "flags": flags, "code": code, "gen": gen,
                "file": code.co_filename, "line": code.co_firstlineno}
        if arg_specs:
            caps, rows, bad = _build_caps(code, arg_specs, gen)
            if rows:
                info["args"] = rows
            if bad:
                info["args_refused"] = bad
            table = _S.get("caps")
            if table is not None and fid < len(table["start"]):
                table["start"][fid], table["return"][fid] = caps
        _TARGETS[fid] = info
        _FID[id(code)] = fid
        _enable(_TARGETS[fid])
        changed = True
    if name not in _LOADED:  # a target still missing now is absent from its module
        _LOADED.add(name)
        changed = changed or any(e[3] not in _TARGETS for e in _SPEC.get(name, ()))
    if changed:
        _write_header()


class _Loader(importlib.abc.Loader):
    """Run the real loader, then resolve."""

    def __init__(self, inner):
        self.inner = inner

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        try:
            _resolve_module(module)
        except Exception as exc:  # noqa: BLE001 - never fail the import it hooks
            _note_error(f"resolving {module.__name__}: {exc!r}")

    def __getattr__(self, name):
        return getattr(self.inner, name)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in _WATCH:
            return None
        busy = _FINDING.__dict__.setdefault("names", set())
        if name in busy:  # re-entered by a finder we asked that asks back (kit_step_markers)
            return None
        busy.add(name)
        try:
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(name, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _Loader(spec.loader)
                    return spec
        finally:
            busy.discard(name)
        return None


# --------------------------------------------------------------------- arguments
_MISS = object()  # a local the frame does not hold: every expression on it raises, so no record
_READ_ERRORS = (LookupError, TypeError, AttributeError, ValueError)  # a value not there: no record
_I63, _M64 = 1 << 63, (1 << 64) - 1


def h64(data) -> int:
    """A stable 63-bit hash of a str / bytes (zlib adler32 << 32 | crc32: the same in every
    process and run; never hash(), which is salted per process). Captured str args are this."""
    if isinstance(data, str):
        data = data.encode("utf-8", "surrogatepass")
    return ((zlib.adler32(data) << 32) | zlib.crc32(data)) & (_I63 - 1)


_H64_SEEN: dict = {}  # str -> h64: a transfer id comes once per consumer rank (8 under DCP8)


def _fold(v) -> int:
    """A captured value -> the int64 an ARG record holds: an int as is (wider ones mod 2**64,
    signed: equal values stay equal), str / bytes h64() (a str's remembered, <= 4096),
    bool / numpy ints by operator.index; anything else raises (no record)."""
    if v.__class__ is not int:
        if v.__class__ is str:
            h = _H64_SEEN.get(v)
            if h is None:
                if len(_H64_SEEN) >= 4096:
                    _H64_SEEN.clear()
                h = _H64_SEEN[v] = h64(v)
            return h
        if isinstance(v, (str, bytes, bytearray)):
            return h64(v)
        v = operator.index(v)
    if -_I63 <= v < _I63:
        return v
    return ((v + _I63) & _M64) - _I63


def _arg_names(node) -> set[str]:
    """The locals an arg expression reads; ValueError for anything outside its grammar:
    a local, local.attr, local[int or str constant], len(x), int(x), nested."""
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
        return {node.id}
    if isinstance(node, ast.Attribute):
        if node.attr.startswith("__"):
            raise ValueError(f"attribute {node.attr} is not allowed")
        return _arg_names(node.value)
    if isinstance(node, ast.Subscript):
        k = node.slice
        if isinstance(k, ast.UnaryOp) and isinstance(k.op, ast.USub):
            k = k.operand
        if not (isinstance(k, ast.Constant) and type(k.value) in (int, str)):
            raise ValueError("a subscript takes one int or str constant")
        return _arg_names(node.value)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("len", "int")
            and len(node.args) == 1 and not node.keywords and not isinstance(node.args[0], ast.Starred)):
        return _arg_names(node.args[0])
    raise ValueError(f"{type(node).__name__} is not allowed: a local, len(), int(), .attr, [constant]")


class _Rename(ast.NodeTransformer):
    """Locals to the capture's variables, len / int to the names its namespace gives them."""

    def __init__(self, names: dict[str, str]):
        self.names = names

    def visit_Name(self, node):
        return ast.copy_location(ast.Name(id=self.names[node.id], ctx=ast.Load()), node)


def _frame_getvar():
    """PyFrame_GetVar (CPython 3.12+) through ctypes, in its own PyDLL handle (holds the
    GIL): one local of a frame without building f_locals. None where it is missing."""
    if "getvar" not in _S:
        try:
            import ctypes

            fn = ctypes.PyDLL(None).PyFrame_GetVar
            fn.restype, fn.argtypes = ctypes.py_object, (ctypes.py_object, ctypes.py_object)
        except (ImportError, AttributeError, OSError):
            fn = None
        _S["getvar"] = fn
    return _S["getvar"]


def _compile_cap(code, at: str, items: list, nparams: int, kind: int):
    """One phase's capture, cap(frame, rv, fid, slot): writes one ARG record (kind, kind + 1,
    ...) per value it could read, none for one it could not; never raises. Generated from
    the checked expressions, so a capture is one call: it reads each local once, by f_locals
    (3.12 builds the whole dict and raises a KeyError for every unbound local: ~75 ns each,
    ~2.4 us at PY_START of a 32-local function) or by PyFrame_GetVar (~0.45 us a name,
    flat), whichever the frame's shape makes cheaper; len()
    needs no fold, other values only when not an int64. A value that is not there (unbound,
    a missing key or attribute, a wrong type) writes nothing; anything else (a bug) counts in
    _ARG_FAULTS (header "arg_faults") and ends that capture."""
    names = sorted({n for _row, _body, ns in items for n in ns} - {"_rv"})
    nl = code.co_nlocals + len(code.co_cellvars) + len(code.co_freevars)
    bound = min(nl, nparams + len(code.co_freevars)) if at == "start" else nl
    est = {"f_locals": 60 + 75 * (nl - bound) + 25 * bound, "PyFrame_GetVar": 450 * len(names)}
    getvar = _frame_getvar() if names else None
    reader = "none" if not names else (
        "PyFrame_GetVar" if getvar is not None and est["PyFrame_GetVar"] < est["f_locals"] else "f_locals")
    var = {n: f"_v{i}" for i, n in enumerate(names)}
    var.update(_rv="_rv", len="_len", int="_int")
    lines = ["def _cap(_fr, _rv, _f, _t):", "  try:"]
    if reader == "f_locals":
        lines += ["    _L = _fr.f_locals"]
        lines += [f"    {var[n]} = _L.get({n!r}, _MISS)" for n in names]
    elif reader == "PyFrame_GetVar":
        for n in names:
            lines += ["    try:", f"      {var[n]} = _get(_fr, {n!r})", "    except NameError:", f"      {var[n]} = _MISS"]
    for i, (row, body, _ns) in enumerate(items):
        is_len = isinstance(body, ast.Call) and body.func.id == "len"
        lines += ["    try:", f"      _a = {ast.unparse(_Rename(var).visit(body))}"]
        if not is_len:  # len() is an int64 already
            lines += ["      if _a.__class__ is not _int:", "        _a = _fold(_a)",
                      "      elif not -_I63 <= _a < _I63:", "        _a = ((_a + _I63) & _M64) - _I63"]
        lines += ["      _k = _nxt(_seq)", f"      _pack(_mm, _BASE + ((_k & _mask) << 4), _a, _k & 0xFFFFFFFF, _f, {kind + i}, _t)",
                  "    except _READ_ERRORS:  # not readable: no record", "      pass"]
        row.update(reader=reader, phase_est_ns=est.get(reader, 0) + 250 * len(items))
    lines += ["  except Exception:", "    _faults[0] += 1"]
    ns = {"__builtins__": {}, "Exception": Exception, "NameError": NameError, "_READ_ERRORS": _READ_ERRORS,
          "_fold": _fold, "_get": getvar, "_MISS": _MISS,
          "_len": len, "_int": int, "_I63": _I63, "_M64": _M64, "_nxt": next, "_seq": _SEQ, "_pack": REC.pack_into,
          "_mm": _S.get("mm"), "_mask": (_S.get("nrec") or 1) - 1, "_BASE": BASE, "_faults": _ARG_FAULTS}
    exec(compile("\n".join(lines), f"<sysprof args of {code.co_qualname}>", "exec"), ns)  # noqa: S102 - checked grammar
    return ns["_cap"]


def _build_caps(code, specs: list, gen: bool):
    """A target's arg specs -> ((start cap, return cap), header rows, refused notes); a cap
    is _compile_cap's function or None. Start args may read parameters only: PY_START fires
    before the body binds anything else. Kinds: the start args', then the return's."""
    if gen:
        return (None, None), [], [f"{n}: a 'gen' target takes no args" for _at, _o, n, _e in specs]
    flags = code.co_flags
    nparams = (code.co_argcount + code.co_kwonlyargcount + bool(flags & inspect.CO_VARARGS)
               + bool(flags & inspect.CO_VARKEYWORDS))
    params = set(code.co_varnames[:nparams]) | set(code.co_freevars)
    every = set(code.co_varnames) | set(code.co_cellvars) | set(code.co_freevars)
    ok, bad, seen = [], [], set()
    for at, _opt, name, expr in specs:
        if name in seen or name in _ARG_RESERVED:
            bad.append(f"{name}: a duplicate or reserved name")
            continue
        try:
            body = ast.parse(expr, mode="eval").body
            used = _arg_names(body)
        except (SyntaxError, ValueError) as exc:
            bad.append(f"{name}={expr}: {exc}")
            continue
        allowed = params if at == "start" else every | {"_rv"}
        missing = sorted(used - allowed)
        if missing:
            why = ("not bound at PY_START (only parameters are)" if at == "start" and set(missing) <= every
                   else "not a local of the code")
            bad.append(f"{name}={expr}: {', '.join(missing)} {why}")
            continue
        if len(ok) == ARGS_MAX:
            bad.append(f"{name}: more than {ARGS_MAX} args")
            continue
        seen.add(name)
        ok.append(({"name": name, "at": at, "expr": expr}, body, used))
    ok.sort(key=lambda x: x[0]["at"] != "start")  # stable: the start args take the low kinds
    caps, rows = [], []
    for at in ("start", "return"):
        items = [x for x in ok if x[0]["at"] == at]
        if not items:
            caps.append(None)
            continue
        first = ARG0 + len(rows)
        for row, _b, _u in items:
            row["kind"] = ARG0 + len(rows)
            rows.append(row)
        caps.append(_compile_cap(code, at, items, nparams, first))
    return tuple(caps), rows, bad


# --------------------------------------------------------------------- hot path
class _ThreadLife:
    """Held in a threading.local by a thread that got a slot: freed when the thread's
    state is cleared at its exit, before glibc can hand its ident to a new thread, so
    the next thread with that ident takes a new slot instead of this one."""

    __slots__ = ("ident", "slot")

    def __init__(self, ident: int, slot: int):
        self.ident, self.slot = ident, slot

    def __del__(self):
        try:
            if _TSLOT.get(self.ident) == self.slot:
                _TSLOT.pop(self.ident, None)
        except Exception:  # noqa: BLE001, S110 - at interpreter exit the globals may be gone
            pass


_THREAD_LIFE = threading.local()


def _thread_slot() -> int:
    """Slow path, once per thread: a slot number and its row in the thread table."""
    ident = threading.get_ident()
    slot = _TSLOT.setdefault(ident, min(next(_SLOT_SEQ), SHARED_SLOT))  # first writer wins (reentrant)
    mm = _S["mm"]
    if mm is not None and slot < THR_SLOTS:
        me = threading.current_thread()
        THR.pack_into(mm, THR_OFF + slot * THR.size, threading.get_native_id(), ident, me.name.encode()[:48])
        # not a foreign thread's: its state may be rebuilt at every entry into Python
        if not isinstance(me, getattr(threading, "_DummyThread", ())):
            _THREAD_LIFE.life = _ThreadLife(ident, slot)
    return slot


def _register_all_threads() -> None:
    """Every live thread into the table, so a sampler's thread names resolve to tids
    even for threads that never enter a span (called at arming and per drain round).
    glibc hands a dead thread's ident to the next thread: a dead ident is dropped, and
    a live one whose row holds another tid gets a new slot (its events since it started
    and before this round stay on the old slot)."""
    mm = _S["mm"]
    if mm is None:
        return
    live = {t.ident: t for t in threading.enumerate() if t.ident is not None}
    for ident in list(_TSLOT):  # list(): one C call, the hot path may add meanwhile
        if ident not in live:
            _TSLOT.pop(ident, None)
    for ident, t in live.items():
        slot = _TSLOT.get(ident)
        if (slot is not None and slot < SHARED_SLOT and t.native_id
                and THR.unpack_from(mm, THR_OFF + slot * THR.size)[0] != t.native_id):
            _TSLOT.pop(ident, None)
            slot = None
        if slot is None:
            slot = _TSLOT.setdefault(ident, min(next(_SLOT_SEQ), SHARED_SLOT))
            if slot < THR_SLOTS:
                THR.pack_into(mm, THR_OFF + slot * THR.size, t.native_id or 0, ident, t.name.encode()[:48])


def _make_callbacks(mm, mask: int, ncpu: int):
    pack, now, cpu = REC.pack_into, time.perf_counter_ns, time.thread_time_ns
    ident, nxt, seq, fids, slots, slow = threading.get_ident, next, _SEQ, _FID, _TSLOT, _thread_slot

    def on_start(code, off):
        f = fids[id(code)]
        t = slots.get(ident()) or slow()
        k = nxt(seq)
        pack(mm, BASE + ((k & mask) << 4), now(), k & 0xFFFFFFFF, f, ENTER, t)
        if f <= ncpu:
            k = nxt(seq)
            pack(mm, BASE + ((k & mask) << 4), cpu(), k & 0xFFFFFFFF, f, CPU_ENTER, t)

    def on_return(code, off, rv):
        f = fids[id(code)]
        t = slots.get(ident()) or slow()
        if f <= ncpu:
            k = nxt(seq)
            pack(mm, BASE + ((k & mask) << 4), cpu(), k & 0xFFFFFFFF, f, CPU_EXIT, t)
        k = nxt(seq)
        pack(mm, BASE + ((k & mask) << 4), now(), k & 0xFFFFFFFF, f, EXIT, t)

    def on_yield(code, off, rv):
        k = nxt(seq)
        pack(mm, BASE + ((k & mask) << 4), now(), k & 0xFFFFFFFF, fids[id(code)], YIELD,
             slots.get(ident()) or slow())

    def on_resume(code, off):
        k = nxt(seq)
        pack(mm, BASE + ((k & mask) << 4), now(), k & 0xFFFFFFFF, fids[id(code)], RESUME,
             slots.get(ident()) or slow())

    def on_gc(phase, info):
        t = slots.get(ident()) or slow()
        k = nxt(seq)
        if phase == "start":
            pack(mm, BASE + ((k & mask) << 4), now(), k & 0xFFFFFFFF, info["generation"], GC_START, t)
        else:
            c = info["collected"]
            pack(mm, BASE + ((k & mask) << 4), now(), k & 0xFFFFFFFF, min(65535, c), GC_STOP, t)

    return on_start, on_return, on_yield, on_resume, on_gc


def _make_arg_callbacks(mm, mask: int, nco: int, ncpu: int, nlow: int, caps: dict):
    """_make_callbacks' on_start / on_return for a role with arg targets. Fids: 1..nco cpu
    targets without args, ..ncpu cpu ones with, ..nlow args only, the rest plain. A plain
    target runs exactly _make_callbacks' instructions (12 closure cells, one compare,
    against nlow instead of ncpu): what only the low fids use sits in one cell, unpacked
    past that compare (a cpu target without args pays that 3-unpack and one compare). An
    arg target's capture (_compile_cap: never raises) writes its start values after ENTER
    (and CPU_ENTER: the capture is CPU time inside the span), its return values before
    CPU_EXIT / EXIT, from the monitored frame (the callback's caller)."""
    pack, now = REC.pack_into, time.perf_counter_ns
    ident, nxt, seq, fids, slots, slow = threading.get_ident, next, _SEQ, _FID, _TSLOT, _thread_slot
    low = (nco, time.thread_time_ns, (ncpu, sys._getframe, caps["start"], caps["return"]))

    def on_start(code, off):
        f = fids[id(code)]
        t = slots.get(ident()) or slow()
        k = nxt(seq)
        pack(mm, BASE + ((k & mask) << 4), now(), k & 0xFFFFFFFF, f, ENTER, t)
        if f <= nlow:
            nco, cpu, more = low
            if f <= nco:
                k = nxt(seq)
                pack(mm, BASE + ((k & mask) << 4), cpu(), k & 0xFFFFFFFF, f, CPU_ENTER, t)
                return
            ncpu, getframe, start_caps, _ret_caps = more
            if f <= ncpu:
                k = nxt(seq)
                pack(mm, BASE + ((k & mask) << 4), cpu(), k & 0xFFFFFFFF, f, CPU_ENTER, t)
            cap = start_caps[f]
            if cap is not None:
                cap(getframe(1), None, f, t)

    def on_return(code, off, rv):
        f = fids[id(code)]
        t = slots.get(ident()) or slow()
        if f <= nlow:
            nco, cpu, more = low
            if f > nco:
                ncpu, getframe, _start_caps, ret_caps = more
                cap = ret_caps[f]
                if cap is not None:
                    cap(getframe(1), rv, f, t)
                if f <= ncpu:
                    k = nxt(seq)
                    pack(mm, BASE + ((k & mask) << 4), cpu(), k & 0xFFFFFFFF, f, CPU_EXIT, t)
            else:
                k = nxt(seq)
                pack(mm, BASE + ((k & mask) << 4), cpu(), k & 0xFFFFFFFF, f, CPU_EXIT, t)
        k = nxt(seq)
        pack(mm, BASE + ((k & mask) << 4), now(), k & 0xFFFFFFFF, f, EXIT, t)

    return on_start, on_return


def _make_note_sink(mm, mask: int):
    """The sink tp.arm takes: sink(kind, a, b) writes NOTE (now, tp kind, the caller's
    thread slot), then NOTE_A (a) and NOTE_B (b) on that slot, whose fid is the NOTE's seq
    & 0xFFFF (other threads' records may fall between the three, any number of them: the
    decoder pairs by slot and fid). a, b and kind are packed into a scratch first, so a
    value that is not an int64 writes nothing (counted in _TP_DROPS). Any thread; ints
    only, no lock; never raises."""
    pack, check, now = REC.pack_into, _NOTE_CHECK.pack_into, time.perf_counter_ns
    ident, nxt, seq, slots, slow, drops = threading.get_ident, next, _SEQ, _TSLOT, _thread_slot, _TP_DROPS
    scratch = bytearray(_NOTE_CHECK.size)

    def sink(kind, a, b):
        try:
            check(scratch, 0, a, b, kind)
            t = slots.get(ident()) or slow()
            k = nxt(seq)
            pack(mm, BASE + ((k & mask) << 4), now(), k & 0xFFFFFFFF, kind, NOTE, t)
            f = k & 0xFFFF
            k = nxt(seq)
            pack(mm, BASE + ((k & mask) << 4), a, k & 0xFFFFFFFF, f, NOTE_A, t)
            k = nxt(seq)
            pack(mm, BASE + ((k & mask) << 4), b, k & 0xFFFFFFFF, f, NOTE_B, t)
        except Exception:  # noqa: BLE001 - not an int64 (checked before any slot), or a closed ring
            drops[0] += 1

    return sink


def _fid_order(span) -> int:
    """Fid order of a role's spans: cpu, cpu with args, args only, plain (a stable sort, so a
    role without args keeps the old order: cpu first)."""
    plain, args = _flag_tokens(span[3])
    return (1 if args else 0) if "cpu" in plain else (2 if args else 3)


# --------------------------------------------------------------------- arming
def _note_error(msg: str) -> None:
    errors = _S.setdefault("errors", [])
    errors.append(msg)
    del errors[:-ERRORS_KEPT]
    _S["errors_total"] = _S.get("errors_total", 0) + 1
    with contextlib.suppress(OSError, ValueError, AttributeError):  # no / a closed stderr
        sys.stderr.write(f"atom sysprof spans: {msg}\n")


def _free_tool(name: str) -> int:
    for tool in (3, 4):  # 0 debugger, 1 coverage, 2 profiler (cProfile), 5 optimizer
        if M.get_tool(tool) is None:
            M.use_tool_id(tool, name)
            return tool
    raise RuntimeError("no free sys.monitoring tool id (3, 4)")


def _add_trigger(role: str, code) -> None:
    """PY_START on a role's loop under the trigger tool (taken by the first trigger
    a process loads; most processes load some, few run one)."""
    if id(code) in _TRIGGER_CODES:
        return
    if _S["trigger_tool"] is None:
        _S["trigger_tool"] = _free_tool("atom-sysprof-trigger")
        M.register_callback(_S["trigger_tool"], E.PY_START, _on_trigger)
    _TRIGGER_CODES[id(code)] = (role, code)
    M.set_local_events(_S["trigger_tool"], code, E.PY_START)


def _on_trigger(code, off):
    hit = _TRIGGER_CODES.get(id(code))
    if hit is not None and not _S["armed"]:
        try:
            _arm(hit[0])
        except Exception as exc:  # noqa: BLE001 - the loop it fires in must run on
            _note_error(f"arming {hit[0]} failed: {exc!r}")
    return M.DISABLE  # each trigger fires once


def _enable(t: dict) -> None:
    ev = E.PY_START | E.PY_RETURN | ((E.PY_YIELD | E.PY_RESUME) if t["gen"] else 0)
    M.set_local_events(_S["tool"], t["code"], ev)


def _proc_text(name: str) -> str:
    try:
        with open(f"/proc/self/{name}", "rb") as fh:
            raw = fh.read(4096)
    except OSError:
        return ""
    return b" ".join(p for p in raw.split(b"\0") if p).decode(errors="replace").strip()


def _write_header() -> None:
    mm = _S["mm"]
    if mm is None:
        return
    # list(): one C call each, so a module resolving on another thread cannot change
    # them mid-iteration (the drainer writes headers too)
    targets = list(_TARGETS.values())
    table = [{k: v for k, v in t.items() if k != "code"} for t in targets]
    done, loaded = {t["fid"] for t in targets}, set(_LOADED)
    # why: absent from a module the process imported, or its module never imported (a path not run)
    missing = [{"fid": e[3], "module": m, "qualname": e[0], "label": e[1],
                "why": "not found in its module" if m in loaded else "module not imported",
                **({"optional": True} if "opt" in _flag_tokens(e[2])[0] else {})}
               for m, es in list(_SPEC.items()) for e in es if e[3] not in done]
    doc = {"meta_version": 2, "role": _S["role"], "pid": os.getpid(), "ppid": os.getppid(),
           "title": _S.get("title", ""), "comm": _S.get("comm", ""),
           "host": socket.gethostname(), "argv": sys.argv[:4],
           "start_ticks": _S.get("start_ticks"), "clk_tck": os.sysconf("SC_CLK_TCK"),
           "drain": os.path.basename(_S.get("drain_path") or ""),
           "triggers": [":".join(t) for t in _ROLES[_S["role"]]["triggers"]],
           "targets": table, "missing": missing, "missing_n": len(missing), "ncpu": _S["ncpu"],
           "errors": list(_S.get("errors", [])), "errors_total": _S.get("errors_total", 0),
           "threads_overflow": max(0, int(repr(_SLOT_SEQ)[6:-1]) - SHARED_SLOT),
           "args_mode": _S.get("args_mode", "default"), "arg_faults": _ARG_FAULTS[0],
           "tp": _S.get("tp_state", ""), "tp_names": _S.get("tp_names", {}), "tp_dropped": _TP_DROPS[0],
           "kinds": {"ENTER": ENTER, "EXIT": EXIT, "GC_START": GC_START, "GC_STOP": GC_STOP,
                     "YIELD": YIELD, "RESUME": RESUME, "CPU_ENTER": CPU_ENTER,
                     "CPU_EXIT": CPU_EXIT, **{f"ARG{i}": ARG0 + i for i in range(ARGS_MAX)},
                     "NOTE": NOTE, "NOTE_A": NOTE_A, "NOTE_B": NOTE_B}}
    blob = json.dumps(doc).encode()
    if len(blob) > HDR_JSON_MAX:  # shed the long lists rather than write a torn JSON
        doc.update(errors=doc["errors"][-3:], missing=missing[:20], argv=[])
        doc["targets"] = [{k: v for k, v in t.items() if k != "file"} for t in table]
        blob = json.dumps(doc).encode()[:HDR_JSON_MAX]
    mm[HDR.size:HDR.size + len(blob)] = blob
    _write_anchor(len(blob))


def _write_anchor(json_len: int | None = None) -> None:
    mm = _S["mm"]
    if json_len is None:
        json_len = HDR.unpack_from(mm, 0)[-1]
    HDR.pack_into(mm, 0, b"ATSPAN01", 1, os.getpid(), REC.size, _S["nrec"],
                  time.perf_counter_ns(), time.time_ns(), time.clock_gettime_ns(time.CLOCK_BOOTTIME),
                  json_len)


def _refresh_title() -> bool:
    """The process title (after setproctitle) and comm; True if either changed."""
    title, comm = _proc_text("cmdline"), _proc_text("comm")
    if (title, comm) == (_S.get("title"), _S.get("comm")):
        return False
    _S.update(title=title, comm=comm)
    return True


TP_MODULES = ("atom.utils.tracepoints", "atom.sysprof.tp")  # ATOM's, then an older tree's patch


def _tp_module():
    """The engine tree's tracepoint module, the first of TP_MODULES it has (its call
    sites import it first) -> (module, "") or (None, why: each failed import)."""
    why = []
    for name in TP_MODULES:
        if name in sys.modules:
            return sys.modules[name], ""
        try:
            return importlib.import_module(name), ""
        except ImportError:
            why.append(f"no {name}")
        except Exception as exc:  # noqa: BLE001 - a tree whose import fails has none: the next one
            why.append(f"{name}: {exc!r}")
    return None, "; ".join(why)


def _arm_tp(mm, mask: int) -> None:
    """tp.arm(a sink into this ring) where the engine tree carries a tracepoint module;
    the header's "tp" says what happened, "tp_names" its kind names. Never raises."""
    if os.environ.get("ATOM_SYSPROF_TP", "").strip() == "0":
        _S["tp_state"] = "off (ATOM_SYSPROF_TP=0)"
        return
    tp = None
    try:
        tp, why = _tp_module()
        if tp is None:
            _S["tp_state"] = f"absent ({why})"
            return
        names = getattr(tp, "NAMES", None)
        _S["tp_names"] = {str(int(k)): str(v) for k, v in names.items()} if isinstance(names, dict) else {}
        tp.arm(_make_note_sink(mm, mask))
    except Exception as exc:  # noqa: BLE001 - the role stays armed, without notes
        _S["tp_state"] = f"failed: {exc!r}"
        _note_error(f"arming {getattr(tp, '__name__', 'the tracepoint module')} failed: {exc!r}")
        return
    _S["tp"] = tp
    _S["tp_state"] = f"armed ({getattr(tp, '__file__', '?')})"


def _disarm_tp() -> None:
    tp = _S.pop("tp", None)
    if tp is not None:
        with contextlib.suppress(Exception):
            tp.disarm()


def _arm(role: str) -> None:
    """The first trigger a process runs: open the ring, enable that role's spans."""
    spans = _ROLES[role]["spans"]
    nrec = int(os.environ.get("ATOM_SYSPROF_SPANS_RECORDS") or _ROLES[role]["records"])
    assert nrec & (nrec - 1) == 0, "ATOM_SYSPROF_SPANS_RECORDS must be a power of two"
    tool = _free_tool("atom-sysprof-spans")
    size = BASE + nrec * REC.size
    life = _start_ticks()
    out = os.environ.get("ATOM_SYSPROF_SPANS_DIR")
    _S.update(start_ticks=life, drain_path=os.path.join(out, drain_name(socket.gethostname(), os.getpid(), life))
              if out else None)
    ring_dir = os.environ.get("ATOM_SYSPROF_SPANS_RING_DIR")
    if ring_dir:  # tmpfs only: a write fault on an NFS-backed MAP_SHARED page can block
        fd = os.open(os.path.join(ring_dir, f"atom-spans-{os.getpid()}-{life}.ring"),
                     os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        os.ftruncate(fd, size)
        mm = mmap.mmap(fd, size)
        os.close(fd)
    else:
        mm = mmap.mmap(-1, size)
    # cpu spans take the low fids: the hot path tests `fid <= ncpu`, one compare (with args:
    # `fid <= nlow`, the cpu and then the arg targets below it)
    plan = sorted(spans, key=_fid_order)
    _SPEC.clear()
    for fid, (mod, qual, label, flags) in enumerate(plan, start=1):
        _SPEC.setdefault(mod, []).append([qual, label, flags, fid])
    order = [_fid_order(s) for s in plan]
    nco, ncpu, nlow = order.count(0), order.count(0) + order.count(1), len(plan) - order.count(3)
    _S.update(mm=mm, nrec=nrec, role=role, tool=tool, ncpu=ncpu, nco=nco, nlow=nlow)
    _refresh_title()
    on_start, on_return, on_yield, on_resume, on_gc = _make_callbacks(mm, nrec - 1, ncpu)
    if nlow > nco:  # arg targets: their callbacks; a role without keeps the plain ones
        _S["caps"] = {"start": [None] * (len(plan) + 1), "return": [None] * (len(plan) + 1)}
        on_start, on_return = _make_arg_callbacks(mm, nrec - 1, nco, ncpu, nlow, _S["caps"])
    M.register_callback(tool, E.PY_START, on_start)
    M.register_callback(tool, E.PY_RETURN, on_return)
    M.register_callback(tool, E.PY_YIELD, on_yield)
    M.register_callback(tool, E.PY_RESUME, on_resume)
    _arm_tp(mm, nrec - 1)
    _S["armed"] = True  # from here a module loaded late is enabled as it resolves
    for t_role, code in _TRIGGER_CODES.values():  # one role a process: the others stay off
        M.set_local_events(_S["trigger_tool"], code, 0)
    _write_header()
    _register_all_threads()
    for mod_name in list(_SPEC):  # loaded already, or a class patched in after import
        mod = sys.modules.get(mod_name)
        if mod is not None:
            try:
                _resolve_module(mod)
            except Exception as exc:  # noqa: BLE001 - the other modules still resolve
                _note_error(f"resolving {mod_name}: {exc!r}")
    gc.callbacks.append(on_gc)
    _S["on_gc"] = on_gc
    if out:
        _start_drainer(out)


def _disarm_child() -> None:
    """A forked child must not write into its parent's ring; it may arm its own role."""
    _disarm_tp()
    if _S.get("on_gc") in gc.callbacks:
        gc.callbacks.remove(_S["on_gc"])
    if _S.get("tool") is not None:
        for t in _TARGETS.values():
            if "code" in t:
                M.set_local_events(_S["tool"], t["code"], 0)
        for ev in (E.PY_START, E.PY_RETURN, E.PY_YIELD, E.PY_RESUME):
            M.register_callback(_S["tool"], ev, None)
        M.free_tool_id(_S["tool"])
    if _S.get("trigger_tool") is not None:
        for _role, code in _TRIGGER_CODES.values():
            M.set_local_events(_S["trigger_tool"], code, E.PY_START)
    _SPEC.clear()
    _TARGETS.clear()
    _FID.clear()
    _LOADED.clear()
    _TSLOT.clear()
    for key in ("on_gc", "drain_stop", "drain_path", "drain_thread", "title", "comm", "errors", "errors_total",
                "start_ticks", "caps", "nco", "nlow", "tp_state", "tp_names"):
        _S.pop(key, None)
    _ARG_FAULTS[0] = 0
    _TP_DROPS[0] = 0
    _S.update(armed=False, role=None, mm=None, tool=None, ncpu=0)


# --------------------------------------------------------------------- drainer
def _start_ticks() -> int:
    """This process's start: /proc/self/stat field 22 (clock ticks since boot), the
    number the collector reads as start_ticks; the drain file name carries it."""
    try:
        with open("/proc/self/stat", "rb") as fh:
            raw = fh.read()
        return int(raw[raw.rindex(b")") + 2:].split()[19])
    except (OSError, ValueError, IndexError):  # no /proc: arming time, not the start
        return time.clock_gettime_ns(time.CLOCK_BOOTTIME) * os.sysconf("SC_CLK_TCK") // 1_000_000_000


def drain_name(host: str, pid: int, start_ticks: int) -> str:
    """The drain file of one process life: spans-<host>-<pid>-<start_ticks>.bin.
    start_ticks (/proc/<pid>/stat field 22) differs for a pid's next life, so a reused
    pid never appends to an old life's file (v1 files, spans-<host>-<pid>.bin, could
    hold several lives: decode() reads one). Readers parse it against the known host;"""
    return f"spans-{host}-{pid}-{start_ticks}.bin"


def _start_drainer(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    path = _S["drain_path"]
    stop = threading.Event()
    _S["drain_stop"] = stop
    t = threading.Thread(target=_drain_loop, args=(path, stop), name="sysprof-drain", daemon=True)
    t.start()
    _S["drain_thread"] = t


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


_PLANE0 = bytes(range(256))
_PLANE1 = b"".join(bytes((v,)) * 256 for v in range(256))


def _seq_plane(k0: int, m: int, p: int) -> bytes:
    """Byte p of the seq32 of seqs k0 .. k0 + m - 1 (what their slots hold once packed)."""
    if p < 2:
        cyc = (_PLANE0, _PLANE1)[p]
        off = k0 % len(cyc)
        return (cyc * ((off + m) // len(cyc) + 1))[off:off + m]
    sh, out, k, end = 8 * p, [], k0, k0 + m
    while k < end:  # runs of 2^(8p) equal bytes: <= m / 65536 + 2 of them
        nxt = min(((k >> sh) + 1) << sh, end)
        out.append(bytes(((k >> sh) & 0xFF,)) * (nxt - k))
        k = nxt
    return b"".join(out)


def _first_diff(a: bytes, b: bytes) -> int:
    """The first index where a and b (same length, not equal) differ: bisection by slices."""
    lo, hi = 0, len(a)
    while hi - lo > 32:
        mid = (lo + hi) >> 1
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid
    while a[lo] == b[lo]:
        lo += 1
    return lo


def _first_unpacked(pieces: list[tuple[int, bytes]], fresh: int) -> int | None:
    """The first seq >= fresh of the copied pieces [(first seq, records)] whose slot did not
    hold it yet (claimed, not packed when copied), else None. Compares each seq32 byte
    plane with the expected one in C: ~2-4 ns a record, the GIL held."""
    for k0, buf in pieces:
        m = len(buf) >> 4
        skip = max(0, fresh - k0)
        first = m - skip
        if first <= 0:
            continue
        n_new = first
        for p in range(4):
            got = buf[(skip << 4) + 8 + p:(skip + first) << 4:16]
            exp = _seq_plane(k0 + skip, first, p)
            if got != exp:
                first = _first_diff(got, exp)
        if first < n_new:
            return k0 + skip + first
    return None


def _drain_loop(path: str, stop: threading.Event, overlap: int = 256) -> None:
    """Once a second: the records since the last round ("REC1": the header's 64-byte
    fixed part with the clock anchors, lo, hi, records), and the whole header
    ("HDR1", 80 KiB) only when its targets / thread table / title / errors changed (a
    new tp_dropped rides along, else once a minute and in the last round). A slot
    claimed (next) but not yet packed by a thread paused mid-callback is copied stale:
    the next round starts at the first such slot this round copied for the first time
    (else `overlap` records back), so each gets a second copy; the decoder keeps a slot
    only where its seq32 matches (one stale in every copy is its stats "unwritten").
    Every chunk lands whole or not at all; a round that fails (disk full, NFS) is noted
    and retried from the same records next round (what the ring lapped meanwhile is the
    decoder's "lost")."""
    mm, nrec = _S["mm"], _S["nrec"]
    fd, good, last, hold, seen, marks_seen, failing = None, 0, 0, None, b"", None, 0
    drops_seen, drops_at = 0, time.monotonic()
    done = False
    while True:
        if fd is not None:  # the first round opens the file at once (the collector finds it)
            done = stop.wait(1.0)
            try:
                _register_all_threads()
                retitled = _refresh_title()
                marks = (_S.get("errors_total", 0), repr(_SLOT_SEQ), _ARG_FAULTS[0])  # errors, slots, faults
                drops = _TP_DROPS[0]
                if (retitled or marks != marks_seen
                        or (drops != drops_seen and (done or time.monotonic() - drops_at >= 60))):
                    marks_seen, drops_seen, drops_at = marks, drops, time.monotonic()
                    _write_header()
                else:
                    _write_anchor()
            except Exception as exc:  # noqa: BLE001 - the records still go out
                _note_error(f"drain header: {exc!r}")
        try:
            if fd is None:
                f = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
                try:
                    good = _append(f, b"ATSPANF1" + struct.pack("<I", BASE), os.fstat(f).st_size)
                except OSError:
                    os.close(f)
                    raise
                fd, seen = f, b""  # a new block needs its header
                continue
            hdr = mm[HDR.size:BASE]
            if hdr != seen:  # 80 KiB compare in C, once a second
                good = _append(fd, b"HDR1" + mm[:BASE], good)
                seen = hdr
            n = int(repr(_SEQ)[6:-1])  # "count(N)": the next seq to be handed out
            lo = max(last - overlap if hold is None else min(last - overlap, hold), n - nrec, 0)
            chunks = []
            k = lo
            while k < n:  # at most two slices (ring wrap)
                i = k & (nrec - 1)
                m = min(n - k, nrec - i)
                chunks.append((k, mm[BASE + i * REC.size:BASE + (i + m) * REC.size]))
                k += m
            good = _append(fd, b"REC1" + mm[:HDR.size] + struct.pack("<qq", lo, n) + b"".join(c for _k, c in chunks),
                           good)
            try:
                hold = _first_unpacked(chunks, max(last, lo))
            except Exception as exc:  # noqa: BLE001 - never expected; the drain goes on with the overlap
                hold = None
                _note_error(f"drain stale-slot scan: {exc!r}")
            last = n
            if failing:
                _note_error(f"drain writes recovered after {failing} failed round(s)")
                failing = 0
        except OSError as exc:
            if failing % 60 == 0:  # the first failure, then once a minute
                _note_error(f"drain write failed (round {failing + 1}): {exc!r}")
            failing += 1
            if fd is None:
                done = stop.wait(1.0) or done  # no file yet: retry the open next second
        if done:
            break
    if fd is not None:
        os.close(fd)


def stop() -> None:
    """Final drain (the selftest; a server process just dies, losing <= 1 s); tp is
    disarmed first, so every note it took is in that drain."""
    _disarm_tp()
    ev = _S.get("drain_stop")
    if ev is not None:
        ev.set()
        _S["drain_thread"].join()


# --------------------------------------------------------------------- install
def install() -> None:
    """Never raises: a server starts without spans rather than not at all (a gate that
    does not catch would also skip the image's own sitecustomize)."""
    if _S.get("installed"):
        return
    _S["installed"] = True
    try:
        _ROLES.update(_plan_roles())
    except Exception as exc:  # noqa: BLE001 - bad env: no spans, the process starts
        _note_error(f"not installed: {exc!r}")
        return
    for role, r in _ROLES.items():
        for mod, qual in r["triggers"]:
            _TRIG.setdefault(mod, []).append((qual, role))
            _WATCH.add(mod)
        _WATCH.update(s[0] for s in r["spans"])
    sys.meta_path.insert(0, _Finder())
    os.register_at_fork(after_in_child=_disarm_child)
    for name in list(_TRIG):  # modules imported before the hook
        if name in sys.modules:
            try:
                _resolve_module(sys.modules[name])
            except Exception as exc:  # noqa: BLE001 - install must not fail start-up
                _note_error(f"resolving {name}: {exc!r}")


# --------------------------------------------------------------------- decoder
FIFO_LABELS = ("pd.listen.submit", "pd.xfer")  # counted before a cut: pd-send's queue pairing
DEFAULT_PAD_NS = 10_000_000_000  # decode(t_range) also decodes this much on each side
FLAGS = ("", "unwound", "clipped", "resumed")  # Slices.flag codes -> the old flags string
UNWOUND, CLIPPED, RESUMED = 1, 2, 3
_NO_CPU = -(1 << 63)
_M32 = 0xFFFFFFFF
_REC_HEAD = 4 + HDR.size + 16  # "REC1", the fixed header, lo, hi
_FILE_MAGIC, _HDR_MAGIC = b"ATSPANF1", b"ATSPAN01"


class Slices:
    """Decoded slices as array columns (~30 B a slice, no Python object per slice).
    Reads as the tuples decode() always returned, by index or iteration:
    (slot, label, ts, dur, depth, flags, cpu_ns or None); `.label(i)` and the columns
    (slot fid ts dur depth flag cpu; flag indexes FLAGS, cpu _NO_CPU = None) for speed.
    Args (targets flagged arg: / ret:) sit beside them, sparse: `.args_of(i)` -> {name:
    int64}, `.arg_map()` -> {slice index: {name: int64}}; columns arg_slice (ascending),
    arg_key (kind - ARG0), arg_val; `.arg_names` {fid: {kind: name}} from the header."""

    def __init__(self, labels: dict, arg_names: dict | None = None):
        self.labels = labels
        self.arg_names = arg_names or {}
        self.slot, self.fid, self.depth, self.flag = array("B"), array("H"), array("H"), array("B")
        self.ts, self.dur, self.cpu = array("q"), array("q"), array("q")
        self.arg_slice, self.arg_key, self.arg_val = array("q"), array("B"), array("q")

    def add_args(self, pairs) -> None:
        """(kind, value) pairs of the slice appended next."""
        i = len(self.ts)
        for kind, v in pairs:
            self.arg_slice.append(i)
            self.arg_key.append(kind - ARG0)
            self.arg_val.append(v)

    def _arg_name(self, fid: int, key: int) -> str:
        return self.arg_names.get(fid, {}).get(ARG0 + key, f"arg{key}")

    def args_of(self, i: int) -> dict:
        """The slice's args {name: int64}; {} for a slice without (most)."""
        i = range(len(self.ts))[i]
        lo, out = bisect.bisect_left(self.arg_slice, i), {}
        while lo < len(self.arg_slice) and self.arg_slice[lo] == i:
            out[self._arg_name(self.fid[i], self.arg_key[lo])] = self.arg_val[lo]
            lo += 1
        return out

    def arg_map(self) -> dict:
        """{slice index: {name: int64}} of every slice with args."""
        out: dict[int, dict] = {}
        for i, key, v in zip(self.arg_slice, self.arg_key, self.arg_val, strict=True):
            d = out.get(i)
            if d is None:
                d = out[i] = {}
            d[self._arg_name(self.fid[i], key)] = v
        return out

    def append(self, slot: int, fid: int, ts: int, dur: int, depth: int, flag: int, cpu: int | None) -> None:
        self.slot.append(slot)
        self.fid.append(fid)
        self.ts.append(ts)
        self.dur.append(dur)
        self.depth.append(min(depth, 0xFFFF))
        self.flag.append(flag)
        self.cpu.append(_NO_CPU if cpu is None else cpu)

    def __len__(self) -> int:
        return len(self.ts)

    def label(self, i: int):
        f = self.fid[i]
        return self.labels.get(f, f)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        c = self.cpu[i]
        return (self.slot[i], self.label(i), self.ts[i], self.dur[i], self.depth[i], FLAGS[self.flag[i]],
                None if c == _NO_CPU else c)

    def __iter__(self):
        labels = self.labels
        for s, f, t, d, dp, g, c in zip(self.slot, self.fid, self.ts, self.dur, self.depth, self.flag, self.cpu,
                                        strict=True):
            yield s, labels.get(f, f), t, d, dp, FLAGS[g], (None if c == _NO_CPU else c)


class Notes:
    """Decoded tracepoint notes (TP_MODULES) as array columns, in the order their
    records completed (~ the writers' order). Reads as tuples (ts, slot, kind, a, b), ts
    on the writer's monotonic clock as the slices'; `.name(i)` the kind's name from the
    header's tp_names, else "tp.<kind>"."""

    def __init__(self, names: dict | None = None):
        self.names = names or {}
        self.ts, self.slot, self.kind = array("q"), array("B"), array("H")
        self.a, self.b = array("q"), array("q")

    def append(self, ts: int, slot: int, kind: int, a: int, b: int) -> None:
        self.ts.append(ts)
        self.slot.append(slot)
        self.kind.append(kind)
        self.a.append(a)
        self.b.append(b)

    def name(self, i: int) -> str:
        k = self.kind[i]
        return self.names.get(k) or f"tp.{k}"

    def __len__(self) -> int:
        return len(self.ts)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        return self.ts[i], self.slot[i], self.kind[i], self.a[i], self.b[i]

    def __iter__(self):
        return zip(self.ts, self.slot, self.kind, self.a, self.b, strict=True)


def _tp_names(meta: dict) -> dict[int, str]:
    names, out = meta.get("tp_names"), {}
    for k, v in (names.items() if isinstance(names, dict) else ()):
        with contextlib.suppress(TypeError, ValueError):
            out[int(k)] = str(v)
    return out


def _find_magic(fd: int, start: int, size: int) -> int:
    """Offset of the next b"ATSPANF1" at or after start, else -1."""
    pos = start
    while pos < size:
        buf = os.pread(fd, min(1 << 22, size - pos), pos)
        i = buf.find(_FILE_MAGIC)
        if i >= 0:
            return pos + i
        if pos + len(buf) >= size or len(buf) <= 8:
            return -1
        pos += len(buf) - 7
    return -1


_SCAN_BLOCK = 4 << 20


def _scan(fd: int, size: int, st: dict) -> list[dict]:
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
        if head[:8] == _FILE_MAGIC and len(head) >= 12:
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
            elif head[4:12] != _HDR_MAGIC or (life["pid"] is not None and pid != life["pid"]):
                bad = "header chunk not this life's"
            else:
                life["pid"] = pid
                life["hdrs"].append(pos)
                pos = end_ok = pos + 4 + life["base"]
                continue
        elif tag == b"REC1" and len(head) == _REC_HEAD:
            h = HDR.unpack_from(head, 4)
            lo, hi = struct.unpack_from("<qq", head, 4 + HDR.size)
            if (h[0] != _HDR_MAGIC or h[3] != REC.size or not 0 <= lo <= hi or hi - lo > max(h[4], 1)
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


def _read_header(fd: int, life: dict):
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


def _count_enters(fd: int, chunks: list, upto: int, pats: dict[bytes, str], out: dict) -> None:
    """ENTER records of the FIFO fids in chunks[:upto] (each seq counted once, from the
    last chunk holding it), found by bytes.find: no Python object per record."""
    for c in range(upto):
        body, n, lo = chunks[c][:3]
        take = min(n, (chunks[c + 1][2] if c + 1 < len(chunks) else lo + n) - lo)
        if take <= 0:
            continue
        raw = os.pread(fd, take * REC.size, body)
        for pat, label in pats.items():
            i = raw.find(pat, 12)
            while i >= 0:
                if i & 15 == 12:
                    if struct.unpack_from("<I", raw, i - 4)[0] == (lo + (i >> 4)) & _M32:
                        out[label] += 1
                    i = raw.find(pat, i + 16)
                else:
                    i = raw.find(pat, i + 1)


def _chunk_records(data: bytes, lo: int, defer: int, carry: dict, tail: dict, unwritten: list | None = None):
    """One chunk's records in seq order: its own copy where the slot's seq32 matches,
    else the previous chunk's (carry). From `defer` on (the next chunk copies them
    again), records go to `tail` for the next chunk instead. None = a slot never seen
    whole (claimed, not yet packed): a lost record; unwritten [count, from, to] counts
    those at seqs in [from, to) (no chunk of the file holds them whole)."""
    k = lo
    for rec in REC.iter_unpack(data):
        ok = rec[1] == (k & _M32)
        if k >= defer:
            if ok or k in carry:
                tail[k] = rec if ok else carry[k]
        elif ok:
            yield rec
        else:
            r = carry.get(k)
            if r is None and unwritten is not None and unwritten[1] <= k < unwritten[2]:
                unwritten[0] += 1
            yield r
        k += 1
    for k2 in sorted(x for x in carry if x >= k):  # a cut last chunk: the earlier copy
        if k2 < defer:
            yield carry[k2]


def decode(path: str, t_range: tuple[int, int] | None = None, *, pad_ns: int = DEFAULT_PAD_NS,
           life: int | None = None, headers_only: bool = False, count_before: bool = True,
           scan_cache: dict | None = None) -> dict:
    """Drain file -> {"meta", "header", "anchors", "mono_to_epoch", "threads", "slices",
    "gc", "notes", "before", "stats"}; "slices" a Slices of (slot, label, ts, dur, depth,
    flags, cpu_ns) with ts on the writer's monotonic clock (+ mono_to_epoch = epoch ns), args
    beside them (Slices.args_of / arg_map). Exits missing (exception) close at the
    parent's exit ("unwound"); a span clipped at the region's start keeps no args. "notes"
    a Notes of the tp notes, (ts, slot, kind, a, b) on the same clock, from the same
    chunks; a note whose three records are not all in them is dropped (stats notes_partial
    counts such notes). stats "unwritten": records the decoded chunks prove lost (a slot
    stale in every copy: its thread was paused between claiming and packing it past the
    drainer's second copy); "lost" / "lost_total": records the ring lapped.

    t_range (epoch ns, CLOCK_REALTIME) decodes only the chunks that can hold records in
    [t_from - pad_ns, t_to + pad_ns]; the others are never unpacked. A span cut by that
    region is "clipped" to it: open at its start, from min(its first record, the drain
    anchor before it); open at its end, to max(its last record, its last chunk's anchor),
    where the drain protocol proves it still open; stats["clipped_end_from"] = the index
    of the first slice clipped at the end (they are appended last). "before" counts the
    FIFO_LABELS ENTER records ahead of it (pd-send queue pairing: in-region xfer i pairs
    with in-region submit i + before[xfer] - before[submit]; count_before=False skips that
    read of the file before the region: before stays 0). life picks one ATSPANF1 block of
    a v1 file (default: the last overlapping t_range, else the last). scan_cache: a dict the
    caller keeps over several decodes of one file; the first stores the file's chunk index
    in it, the later ones reuse it (one snapshot: what is appended after is not read). Never
    raises: a cut, torn or
    unreadable file returns what it holds, stats["error"] says why"""
    st = {"records": 0, "repaired": 0, "orphan_exits": 0, "open": 0, "clipped": 0, "lost": 0, "lost_total": 0,
          "truncated": 0, "corrupt": [], "error": None, "lives": [], "life": None, "chunks_decoded": 0,
          "chunks_total": 0, "args": 0, "notes": 0, "notes_partial": 0, "unwritten": 0}
    out = {"meta": {}, "header": None, "anchors": [], "mono_to_epoch": None, "threads": {},
           "slices": Slices({}), "gc": [], "notes": Notes(), "before": dict.fromkeys(FIFO_LABELS, 0),
           "stats": st}
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError as exc:
        st["error"] = f"cannot open: {exc!r}"
        return out
    try:
        _decode_fd(fd, out, t_range, pad_ns, life, headers_only, count_before, scan_cache)
    except Exception as exc:  # noqa: BLE001 - one bad file must not stop an export: the caller notes it
        tb = exc.__traceback__
        while tb is not None and tb.tb_next is not None:
            tb = tb.tb_next
        st["error"] = f"decode stopped: {exc!r} (spans.py:{tb.tb_lineno if tb else '?'})"
    finally:
        os.close(fd)
    if st["error"] is None and (st["truncated"] or st["corrupt"]):
        st["error"] = "; ".join(st["corrupt"][:3]) or "cut"
        if st["truncated"]:
            st["error"] += f" ({st['truncated']} B after the last whole record not decoded)"
    return out


def _decode_fd(fd: int, out: dict, t_range, pad_ns: int, life: int | None, headers_only: bool,
               count_before: bool = True, scan_cache: dict | None = None) -> None:
    st = out["stats"]
    if scan_cache and "lives" in scan_cache:  # read-only below: shared by every decode of the file
        lives = scan_cache["lives"]
        st["corrupt"].extend(scan_cache["corrupt"])
        st["truncated"] = scan_cache["truncated"]
    else:
        lives = _scan(fd, os.fstat(fd).st_size, st)
        if scan_cache is not None:
            scan_cache.update(lives=lives, corrupt=list(st["corrupt"]), truncated=st["truncated"])
    if not lives:
        st["error"] = st["error"] or ("empty file" if not st["corrupt"] else "not a drain file")
        return
    headers = [_read_header(fd, lf) for lf in lives]
    for lf, (meta, _h, _raw) in zip(lives, headers, strict=True):
        ch = lf["chunks"]
        st["lives"].append({"pid": lf["pid"], "start_ticks": (meta or {}).get("start_ticks"), "chunks": len(ch),
                            "boot_first": ch[0][6] if ch else None, "boot_last": ch[-1][6] if ch else None,
                            "real_first": ch[0][5] if ch else None, "real_last": ch[-1][5] if ch else None})
    if life is None:
        life = len(lives) - 1
        if t_range is not None and len(lives) > 1:
            lo_r, hi_r = t_range[0] - pad_ns, t_range[1] + pad_ns
            hits = [i for i, x in enumerate(st["lives"])
                    if x["chunks"] and x["real_first"] - 1_000_000_000 <= hi_r and x["real_last"] >= lo_r]
            life = hits[-1] if hits else life
    if not -len(lives) <= life < len(lives):
        st["error"] = f"life {life}: the file holds {len(lives)}"
        return
    life %= len(lives)
    st["life"] = life
    lf = lives[life]
    meta, h, raw = headers[life]
    if meta is None:
        st["error"] = "no readable header"
        return
    out["meta"], out["header"] = meta, h
    threads = out["threads"]
    for slot in range(1, THR_SLOTS):
        off = THR_OFF + slot * THR.size
        if off + THR.size > len(raw):
            break
        nat, ident, name = THR.unpack_from(raw, off)
        if ident:
            threads[slot] = (nat, name.rstrip(b"\0").decode(errors="replace"))
    chunks = lf["chunks"]
    out["anchors"] = [(c[4], c[5], c[6]) for c in chunks]
    if chunks:
        out["mono_to_epoch"] = int(statistics.median(c[5] - c[4] for c in chunks))
    st["chunks_total"] = len(chunks)
    st["lost_total"] = sum(max(0, chunks[i][2] - chunks[i - 1][3]) for i in range(1, len(chunks)))
    labels = {t["fid"]: t["label"] for t in meta.get("targets", []) if "fid" in t}
    arg_names = {t["fid"]: {a["kind"]: a["name"] for a in t["args"] if "kind" in a and "name" in a}
                 for t in meta.get("targets", []) if "fid" in t and isinstance(t.get("args"), list)}
    out["slices"] = slices = Slices(labels, arg_names)
    out["notes"] = notes = Notes(_tp_names(meta))
    if headers_only:  # per chunk (real ns, seqs claimed since the previous chunk): window sizing
        out["chunk_records"] = [(c[5], c[3] - (chunks[i - 1][3] if i else c[2])) for i, c in enumerate(chunks)]
    if headers_only or not chunks:
        return
    s, e = 0, len(chunks) - 1
    if t_range is not None:
        monos = [c[4] for c in chunks]
        s = bisect.bisect_left(monos, t_range[0] - pad_ns - out["mono_to_epoch"])
        e = min(bisect.bisect_left(monos, t_range[1] + pad_ns - out["mono_to_epoch"]), e)
        if s > e:
            return
        live = [(t["label"], t["fid"]) for t in meta.get("targets", []) if "refused" not in t and "fid" in t]
        if s and count_before and all(any(lb == x for x, _f in live) for lb in FIFO_LABELS):  # pd-send queue pairing
            pats = {struct.pack("<HB", fid, ENTER): lb for lb, fid in live if lb in FIFO_LABELS}
            _count_enters(fd, chunks, s, pats, out["before"])
    st["chunks_decoded"] = e - s + 1
    clip = s > 0  # records before the region: an exit on an empty stack began before it
    # _drain_loop stamps a chunk's anchor before it reads the seq it copies up to: an enter
    # missing from chunk s was claimed before chunk s-1's anchor, an exit missing from e after e's
    start_anchor = chunks[s - 1][4] if s > 0 else 1 << 62
    end_anchor = chunks[e][4]
    stacks: dict[int, list] = {}
    gc_open: dict[int, tuple] = {}
    gcs = out["gc"]
    carry: dict[int, tuple] = {}  # a chunk's tail the next chunk copies again (stale slots)
    prev_hi = chunks[s - 1][3] if s else None
    first_ts = last_ts = None  # wall clock only: a CPU_* / ARG record's ts is CPU time / a value
    n_rec = orphans = repaired = clipped = n_args = n_lone = 0
    arg_end = ARG0 + ARGS_MAX
    pend: dict[int, list] = {}  # slot -> its open notes [seq & 0xFFFF, ts, kind, a, b] (one a thread)
    lone_a: dict[int, int] = {}  # slot -> fid of its last NOTE_A without a NOTE: its NOTE_B is the same note
    unwritten = [0, 0, 0]
    ap_slot, ap_fid, ap_ts, ap_dur = slices.slot.append, slices.fid.append, slices.ts.append, slices.dur.append
    ap_depth, ap_flag, ap_cpu = slices.depth.append, slices.flag.append, slices.cpu.append
    for c in range(s, e + 1):
        body, n, lo, hi = chunks[c][:4]
        if prev_hi is not None and lo > prev_hi:
            st["lost"] += lo - prev_hi
            clip = False  # a lost enter would read as one begun before the region
        prev_hi = hi
        defer = chunks[c + 1][2] if c < e else 1 << 62
        data = os.pread(fd, n * REC.size, body)
        if len(data) < n * REC.size:  # the file shrank since the scan
            st["corrupt"].append(f"{body}: chunk shorter than scanned")
            data = data[:len(data) - len(data) % REC.size]
        tail: dict[int, tuple] = {}
        # proven lost: copied whole by no chunk (chunk s-1, not decoded, may hold its first ones)
        unwritten[1] = chunks[s - 1][3] if c == s and s > 0 else lo
        unwritten[2] = chunks[c + 1][2] if c + 1 < len(chunks) else 1 << 62
        for rec in _chunk_records(data, lo, defer, carry, tail, unwritten):
            if rec is None:
                clip = False
                continue
            ts, s32, fid, kind, slot = rec
            if kind < CPU_ENTER:  # ENTER .. RESUME
                if first_ts is None:
                    first_ts = ts
                if last_ts is None or ts > last_ts:
                    last_ts = ts
            n_rec += 1
            stk = stacks.get(slot)
            if stk is None:
                stk = stacks[slot] = []
            if kind == ENTER or kind == RESUME:
                stk.append([fid, ts, None, None, kind == RESUME, None])
            elif kind == CPU_ENTER:
                if stk and stk[-1][0] == fid:
                    stk[-1][2] = ts
            elif kind == CPU_EXIT:
                if stk and stk[-1][0] == fid:
                    stk[-1][3] = ts
            elif kind == EXIT or kind == YIELD:
                if stk and stk[-1][0] == fid:  # the usual exit: Slices.append inline
                    f, t0, c0, c1, resumed, a = stk.pop()
                    if a is not None:
                        slices.add_args(a)
                    ap_slot(slot)
                    ap_fid(f)
                    ap_ts(t0)
                    ap_dur(ts - t0)
                    ap_depth(min(len(stk), 0xFFFF))
                    ap_flag(RESUMED if resumed else 0)
                    ap_cpu((c1 - c0) if (c0 is not None and c1 is not None) else _NO_CPU)
                    continue
                if not any(x[0] == fid for x in stk):
                    if clip and not stk:  # open since before the region: cut to it
                        t_in = min(first_ts, ts, start_anchor)
                        slices.append(slot, fid, t_in, ts - t_in, 0, CLIPPED, None)
                        clipped += 1
                    else:
                        orphans += 1
                    continue
                while stk:
                    f, t0, c0, c1, resumed, a = stk.pop()
                    if a is not None:
                        slices.add_args(a)
                    if f == fid:
                        cpu = (c1 - c0) if (c0 is not None and c1 is not None) else None
                        slices.append(slot, f, t0, ts - t0, len(stk), RESUMED if resumed else 0, cpu)
                        break
                    repaired += 1  # exited by exception: closed at the parent's exit
                    slices.append(slot, f, t0, ts - t0, len(stk), UNWOUND, None)
            elif kind == GC_START:
                gc_open[slot] = (ts, fid)
            elif kind == GC_STOP and slot in gc_open:
                t0, gen = gc_open.pop(slot)
                gcs.append((slot, f"gc.gen{gen}", t0, ts - t0, fid))
            elif ARG0 <= kind < arg_end and stk and stk[-1][0] == fid:  # an arg of the open span
                a = stk[-1][5]
                if a is None:
                    stk[-1][5] = [(kind, ts)]
                else:
                    a.append((kind, ts))
                n_args += 1
            elif NOTE <= kind <= NOTE_B:  # a tp note: its a / b follow on its slot, fid = the NOTE's seq & 0xFFFF
                op = pend.get(slot)
                if kind == NOTE:
                    if op is None:
                        op = pend[slot] = []
                    low = s32 & 0xFFFF
                    for j, q in enumerate(op):  # an open note of these low bits: its a / b were lost
                        if q[0] == low:
                            del op[j]
                            n_lone += 1
                            break
                    if len(op) >= 64:
                        del op[0]
                        n_lone += 1
                    op.append([low, ts, fid, None, None])
                    continue
                q = None
                for x in op or ():  # more than one open only on the shared slot, or after a lost record
                    if x[0] == fid:
                        q = x
                        break
                if q is None:  # its NOTE was lost: the note counts once, at its first lone record
                    if kind == NOTE_B and lone_a.get(slot) == fid:
                        del lone_a[slot]
                    else:
                        n_lone += 1
                        if kind == NOTE_A:
                            lone_a[slot] = fid
                    continue
                q[kind - NOTE_A + 3] = ts
                if q[3] is not None and q[4] is not None:
                    op.remove(q)
                    notes.append(q[1], slot, q[2], q[3], q[4])
        carry = tail
    st["clipped_end_from"] = len(slices)  # slices from here on: open at the region's end
    if e < len(chunks) - 1:  # stopped at the region's end: what is open is cut there
        for slot, stk in stacks.items():
            for depth, (f, t0, _c0, _c1, _r, a) in enumerate(stk):
                if a is not None:
                    slices.add_args(a)
                slices.append(slot, f, t0, max(last_ts, end_anchor, t0) - t0, depth, CLIPPED, None)
                clipped += 1
            stk.clear()
    st.update(records=n_rec, orphan_exits=orphans, repaired=repaired, clipped=clipped,
              open=sum(len(x) for x in stacks.values()), args=n_args, notes=len(notes),
              notes_partial=n_lone + sum(map(len, pend.values())), unwritten=unwritten[0])


# --------------------------------------------------------------------- selftest
_TOY = '''
import sys, threading, time
TP_MODULE = "atom.utils.tracepoints"  # the tracepoint module the self-test armed (it sets this)
class Head:
    def _head_busy_loop(self, passes):
        for i in range(passes):
            self._pp_head_step(i)
    def _pp_head_step(self, i):
        self.schedule(i)
        if i % 97 == 0:
            try:
                self.call_func(fail=True)
            except ValueError:
                pass
        self.call_func()
        self.send_metadata(i)
        self.tag(f"req-{i}")
        self.xfer({"nonce": (1 << 64) - 1 - i, "blocks": [0] * (i % 7)} if i % 10 else {"blocks": []})
        for _ in self.items(3):
            pass
        tp = sys.modules.get(TP_MODULE)
        if tp is not None and tp.ON:  # a tracepoint site; a str is not an int64: dropped
            tp.note(3, i, (1 << 63) - 1 - i)
            if i % 100 == 0:
                tp.note(4, "x", i)
        self.wait_head()
    def schedule(self, i):
        out = [{"i": j} for j in range(200)]
        for d in out:
            d["self"] = d  # cycles: only the collector frees them, so gen0 passes run inside spans
        return len(out)
    def call_func(self, fail=False):
        if fail:
            raise ValueError("rpc failed")
        return self.encode([1, 2, 3])
    def encode(self, xs):
        return bytes(xs)
    def send_metadata(self, i):
        return sum(range(500))
    def tag(self, name):
        return name
    def xfer(self, request_data):  # 30 locals, 2 of them parameters: PyFrame_GetVar reads it
        l0 = 0; l1 = 1; l2 = 2; l3 = 3; l4 = 4; l5 = 5; l6 = 6; l7 = 7; l8 = 8; l9 = 9; l10 = 10; l11 = 11; l12 = 12; l13 = 13; l14 = 14; l15 = 15; l16 = 16; l17 = 17; l18 = 18; l19 = 19; l20 = 20; l21 = 21; l22 = 22; l23 = 23; l24 = 24; l25 = 25; l26 = 26; l27 = 27
        return l0
    def items(self, n):
        for j in range(n):
            yield j
    def items2(self, n):
        yield from range(n)
    def wait_head(self):
        time.sleep(0.0002)
def bg_work(n):
    for j in range(n):
        sum(range(2000)); time.sleep(0.0005)
        tp = sys.modules.get(TP_MODULE)
        if tp is not None and tp.ON:
            tp.note(4, -j, j)
'''

_TOY_SPANS = (
    "toyhead:Head._pp_head_step=head.step", "toyhead:Head.schedule=schedule@cpu@arg:bad=out",
    "toyhead:Head.call_func=dispatch.rpc", "toyhead:Head.encode=dispatch.rpc_encode@arg:n=len(xs)",
    "toyhead:Head.send_metadata=dispatch.send_metadata@cpu@arg:i=i@ret:r=_rv@arg?:opt=i",
    "toyhead:Head.tag=tag@arg:h=name", "toyhead:Head.items=gen.items@gen@arg:n=n",
    'toyhead:Head.xfer=pd.xfer@arg:nonce=request_data["nonce"]@arg:blocks=len(request_data["blocks"])',
    "toyhead:Head.items2=gen.refused", "toyhead:Head.wait_head=loop.idle_wait",
    "toyhead:bg_work=bg.work", "toyhead:Head.missing=nope", "toyhead:Head.gone=gone.opt@opt",
    "toyabsent:f=absent.module",
)

# Two roles, one config for every process (as in a server): a process arms the role
# whose loop it runs first; the other loop it runs later records nothing.
_TOY_ROLES = '''
import time
def deco(fn):
    def wrapper(*a, **k):
        return fn(*a, **k)
    return wrapper
class Head:
    def loop(self, n):
        for i in range(n):
            self.step(i)
    def step(self, i):
        return sum(range(100))
class Stage:
    def loop(self, n):
        send = make_sender()
        for i in range(n):
            self.recv(i)
            self.rpc(i)
            send(i)
            self.report(i)
            Inner().work(i)
    def recv(self, i):
        time.sleep(0.0001)
        return i
    def rpc(self, i):
        return [i] * 10
    def report(self, i):
        f = lambda x: x + 1
        return f(i)
    @deco
    def unwrapped(self):
        return 0
def make_sender():
    def send(i):
        return i * 2
    return send
def factory():
    class Inner:
        def work(self, i):
            return i
    return Inner
Inner = factory()
'''

_TOY_ROLE_SPANS = (
    "pp_head/toyroles:Head.step=head.step",
    "pp_stage/toyroles:Stage.recv=stage.recv@cpu", "pp_stage/toyroles:Stage.rpc=stage.rpc",
    "pp_stage/toyroles:make_sender.<locals>.send=stage.send",
    "pp_stage/toyroles:Stage.report.<locals>.<lambda>=stage.report.lambda",
    "pp_stage/toyroles:factory.<locals>.Inner.work=stage.inner",
    "pp_stage/toyroles:Stage.unwrapped=refused.wrapper",
)


class _DelegatingFinder(importlib.abc.MetaPathFinder):
    """A delegating finder (another start-up hook's): asks every other finder on
    sys.meta_path, ours included, and wraps the loader; ours asks it back."""

    def __init__(self, names):
        self.names, self.wrapped = names, []

    def find_spec(self, name, path, target=None):
        if name not in self.names:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None and spec.loader is not None:
                self.wrapped.append(name)
                spec.loader = _Loader(spec.loader)  # a loader around ours (or ours around it)
                return spec
        return None


def _selftest_child(which: str) -> int:
    """One role's toy process (run by _selftest with -I, its env set)."""
    sys.path.insert(0, os.environ["ATOM_SYSPROF_SELFTEST_DIR"])
    install()
    order = os.environ.get("ATOM_SYSPROF_SELFTEST_FINDER")  # "first" / "second": before / after ours
    if order:
        sys.meta_path.insert(0 if order == "first" else 1, _DelegatingFinder({"toyroles"}))
    import toyroles  # resolved by the finder as it loads

    if which == "stage-only":  # ATOM_SYSPROF_ROLES leaves pp_stage out: nothing arms
        toyroles.Stage().loop(400)
    elif which == "stage":
        toyroles.Stage().loop(400)
        with open("/proc/self/comm", "w") as fh:  # a title set after arming still lands
            fh.write("toy-stage")
        time.sleep(1.2)  # one drain round sees the new comm
        toyroles.Head().loop(300)  # the other role's trigger: no second arming
    else:
        toyroles.Head().loop(300)
        toyroles.Stage().loop(400)
    stop()
    return 0


def _selftest_roles(tmp: str) -> bool:
    import subprocess

    with open(os.path.join(tmp, "toyroles.py"), "w") as f:
        f.write(_TOY_ROLES)
    out_dir = os.path.join(tmp, "roles")
    env = {k: v for k, v in os.environ.items() if not k.startswith("ATOM_SYSPROF")}
    env.update(ATOM_SYSPROF_SELFTEST_DIR=tmp, ATOM_SYSPROF_SPANS_ONLY="1", ATOM_SYSPROF_SPANS_DIR=out_dir,
               ATOM_SYSPROF_SPANS_RECORDS=str(1 << 16),
               ATOM_SYSPROF_SPANS_TRIGGER="pp_head=toyroles:Head.loop,pp_stage=toyroles:Stage.loop",
               ATOM_SYSPROF_SPANS_EXTRA=",".join(_TOY_ROLE_SPANS))
    me = os.path.abspath(__file__)
    pids = {}
    for which, extra in (("head", {"ATOM_SYSPROF_SELFTEST_FINDER": "first"}),
                         ("stage", {"ATOM_SYSPROF_SELFTEST_FINDER": "second"}),
                         ("restricted", {"ATOM_SYSPROF_ROLES": "pp_head"})):
        p = subprocess.run([sys.executable, "-I", me, "--selftest-child",
                            "stage-only" if which == "restricted" else which],
                           env={**env, **extra}, capture_output=True, text=True, timeout=120, check=False)
        if p.returncode != 0:
            print(f"child {which} failed: {p.stderr[-2000:]}")
            return False
        pids[which] = int(p.stdout.split()[-1]) if p.stdout.strip() else None
    files = sorted(os.listdir(out_dir))
    by_pid = {}
    for name in files:
        d = decode(os.path.join(out_dir, name))
        by_pid[d["meta"]["pid"]] = d
    ok = len(files) == 2 and pids["restricted"] not in by_pid  # restricted: pp_stage not armed
    want = {"head": ("pp_head", {"head.step": 300}),
            "stage": ("pp_stage", {"stage.recv": 400, "stage.rpc": 400, "stage.send": 400,
                                   "stage.report.lambda": 400, "stage.inner": 400})}
    for which, (role, counts) in want.items():
        d = by_pid.get(pids[which])
        if d is None:
            print(f"  {which}: no drain file")
            ok = False
            continue
        m = d["meta"]
        got: dict[str, int] = {}
        for s in d["slices"]:
            got[s[1]] = got.get(s[1], 0) + 1
        refused = {t["label"]: t["refused"] for t in m["targets"] if "refused" in t}
        cpu = [s for s in d["slices"] if s[6] is not None]
        print(f"  {which}: role={m['role']} pid={m['pid']} ppid={m['ppid']} comm={m['comm']!r} "
              f"title={m['title'][-40:]!r}\n    slices {got}; refused {refused}; missing "
              f"{[x['label'] for x in m['missing']]}; cpu-timed {len(cpu)}; stats {d['stats']}")
        name = drain_name(socket.gethostname(), m["pid"], m["start_ticks"])
        ok &= os.path.exists(os.path.join(out_dir, name)) and m["drain"] == name
        ok &= (m["role"] == role and m["ppid"] == os.getpid() and "--selftest-child" in m["title"]
               and got == counts and not m["missing"] and d["stats"]["open"] == 0
               and m["host"] == socket.gethostname() and m["tp"].startswith("absent") and not d["notes"])
        if which == "stage":
            ok &= (m["comm"] == "toy-stage" and len(cpu) == 400
                   and list(refused) == ["refused.wrapper"] and "wrapper" in refused["refused.wrapper"])
    return ok


def _selftest() -> int:
    import tempfile

    tmp = tempfile.mkdtemp(prefix="sysprof-spans-", dir="/dev/shm")
    with open(os.path.join(tmp, "toyhead.py"), "w") as f:
        f.write(_TOY)
    print("two roles, two processes:")
    roles_ok = _selftest_roles(tmp)
    sys.path.insert(0, tmp)
    os.environ.update(
        ATOM_SYSPROF_SPANS_ONLY="1", ATOM_SYSPROF_SPANS_DIR=tmp, ATOM_SYSPROF_SPANS_RECORDS=str(1 << 20),
        ATOM_SYSPROF_SPANS_TRIGGER="toyhead:Head._head_busy_loop",
        ATOM_SYSPROF_SPANS_EXTRA=",".join(_TOY_SPANS))
    tp, tp_kind = _selftest_tp()
    install()
    import toyhead  # resolved by the finder as it loads

    toyhead.TP_MODULE = tp.__name__
    passes = 3000
    bg = threading.Thread(target=toyhead.bg_work, args=(400,), name="toy-bg")
    bg.start()
    t0 = time.perf_counter()
    toyhead.Head()._head_busy_loop(passes)  # first call arms (the trigger), so bg_work started before is not seen
    dt = time.perf_counter() - t0
    toyhead.bg_work(50)  # once armed: one slice on the main thread; toy-bg's call began unarmed (orphan exit)
    bg.join()
    stop()
    out = decode(_S["drain_path"])
    by = {}
    for slot, label, ts, dur, depth, flags, cpu in out["slices"]:
        d = by.setdefault(label, [0, 0, 0, 0])
        d[0] += 1
        d[1] += dur
        d[2] += flags == "unwound"
        d[3] = max(d[3], depth)
    print(f"one role in-process (legacy env): role={out['meta']['role']}")
    print(f"toy: {passes} passes in {dt * 1e3:.0f} ms; drain file {os.path.getsize(_S['drain_path'])} B")
    print(f"stats: {out['stats']}; gc slices {len(out['gc'])} "
          f"(gens {sorted({g[1] for g in out['gc']})}); threads {out['threads']}")
    print("missing / refused:", [(m["qualname"]) for m in out["meta"]["missing"]],
          [(t["qualname"], t["refused"]) for t in out["meta"]["targets"] if "refused" in t])
    for label, (n, dur, unw, depth) in sorted(by.items()):
        print(f"  {label:24s} n={n:6d} total={dur / 1e6:8.2f} ms unwound={unw} max_depth={depth}")
    cpu = [s for s in out["slices"] if s[6] is not None]
    if cpu:
        print(f"  cpu-timed slices: {len(cpu)}; schedule wall/cpu ms = "
              f"{sum(s[3] for s in cpu if s[1] == 'schedule') / 1e6:.2f} / "
              f"{sum(s[6] for s in cpu if s[1] == 'schedule') / 1e6:.2f}")
    miss = {m["label"]: (m.get("why"), m.get("optional", False)) for m in out["meta"]["missing"]}
    ok = (by["head.step"][0] == passes and by["dispatch.rpc"][2] == passes // 97 + 1
          and by["gen.items"][0] == passes * 4 and out["stats"]["open"] == 0 and out["gc"]
          and by.get("bg.work", [0])[0] == 1 and out["stats"]["orphan_exits"] >= 1
          and out["meta"]["role"] == "pp_head"
          and miss == {"nope": ("not found in its module", False), "gone.opt": ("not found in its module", True),
                       "absent.module": ("module not imported", False)})
    args_ok = _selftest_args(out, passes)
    st = _start_ticks()
    ok &= os.path.basename(_S["drain_path"]) == drain_name(socket.gethostname(), os.getpid(), st)
    notes_ok = _selftest_notes(out, passes, tp, tp_kind)
    cut_ok = _selftest_cut(_S["drain_path"], out, tmp)
    print("roles:", "PASS" if roles_ok else "FAIL", "| in-process:", "PASS" if ok else "FAIL",
          "| args:", "PASS" if args_ok else "FAIL", "| notes:", "PASS" if notes_ok else "FAIL",
          "| cut files:", "PASS" if cut_ok else "FAIL")
    import shutil

    shutil.rmtree(tmp, ignore_errors=True)
    ok = ok and roles_ok and cut_ok and args_ok and notes_ok
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


_TP_STANDIN = '''
ON = False
NAMES = {3: "pp.batch", 4: "pp.stage_recv"}
_sink = None
def note(kind, a=0, b=0):
    try:
        _sink(kind, a or 0, b or 0)
    except Exception:
        pass
def arm(sink):
    global _sink, ON
    _sink, ON = sink, True
def disarm():
    global _sink, ON
    ON, _sink = False, None
'''


def _selftest_tp():
    """The engine's tracepoint module when importable, else a stand-in with its interface
    as atom.utils.tracepoints (a copy of the runtime runs outside any ATOM tree) ->
    (module, "real <its name>" | "stand-in")."""
    tp, _ = _tp_module()
    if tp is not None:
        return tp, f"real {tp.__name__}"
    tp = types.ModuleType(TP_MODULES[0])
    exec(_TP_STANDIN, tp.__dict__)  # noqa: S102 - a fixed stand-in
    sys.modules[TP_MODULES[0]] = tp
    return tp, "stand-in"


def _selftest_notes(out: dict, passes: int, tp, tp_kind: str) -> bool:
    """The toy's notes: one (3, i, 2**63-1-i) a pass on the main thread, inside its
    head.step; (4, -j, j) from bg_work on two threads; a str a: dropped, counted; tp
    disarmed by stop(); every note whole."""
    nt, sl, meta = out["notes"], out["slices"], out["meta"]
    main = [n for n in nt if n[2] == 3]
    want = [(3, i, (1 << 63) - 1 - i) for i in range(passes)]
    steps = sorted((s[2], s[2] + s[3], s[0]) for s in sl if s[1] == "head.step")
    inside = len(steps) == len(main) and all(t0 <= n[0] <= t1 and n[1] == slot
                                             for (t0, t1, slot), n in zip(steps, main, strict=True))
    bg = [n for n in nt if n[2] == 4]
    slot_main = main[0][1] if main else None
    ok = ([(n[2], n[3], n[4]) for n in main] == want and inside
          and all(n[3] == -n[4] for n in bg) and sum(1 for n in bg if n[1] == slot_main) == 50
          and meta.get("tp_dropped") == len(range(0, passes, 100)) and out["stats"]["notes_partial"] == 0
          and out["stats"]["notes"] == len(nt) == len(main) + len(bg) and str(meta.get("tp", "")).startswith("armed")
          and not tp.ON and nt.name(nt.kind.index(3)) == "pp.batch")
    print(f"notes ({tp_kind} tp): {len(main)} on head.step, {len(bg)} from bg_work "
          f"({len({n[1] for n in bg})} threads), dropped {meta.get('tp_dropped')}, partial "
          f"{out['stats']['notes_partial']}; inside their step: {inside}; tp after stop: ON={tp.ON}")
    return ok


def _selftest_args(out: dict, passes: int) -> bool:
    """The toy's args: a parameter at PY_START (encode's len(xs), tag's str -> h64), a cpu
    target's start and return args (send_metadata i, _rv), xfer's dict reads through
    PyFrame_GetVar (a u64 folded to int64; a missing key: no value), none on plain targets;
    the opt-in one off by default; a local read at PY_START, a 'gen' target: refused."""
    sl, got = out["slices"], {}
    for i, a in sl.arg_map().items():
        got.setdefault(sl.label(i), []).append((sl.ts[i], a))
    for v in got.values():
        v.sort()
    t = {x["label"]: x for x in out["meta"]["targets"]}
    enc = [a for _t, a in got.get("dispatch.rpc_encode", [])]
    meta_ = [a for _t, a in got.get("dispatch.send_metadata", [])]
    tags = [a for _t, a in got.get("tag", [])]
    xf = [a for _t, a in got.get("pd.xfer", [])]
    want_xf = [{"nonce": -1 - i, "blocks": i % 7} if i % 10 else {"blocks": 0} for i in range(passes)]
    cpu_meta = [s for s in sl if s[1] == "dispatch.send_metadata" and s[6] is not None]
    ok = (len(enc) == passes and all(a == {"n": 3} for a in enc)  # a failed rpc raises before its encode
          and meta_ == [{"i": i, "r": 124750} for i in range(passes)] and len(cpu_meta) == passes
          and tags == [{"h": h64(f"req-{i}")} for i in range(passes)]
          and xf == want_xf and t["pd.xfer"]["args"][0]["reader"] == "PyFrame_GetVar"
          and set(got) == {"dispatch.rpc_encode", "dispatch.send_metadata", "tag", "pd.xfer"}
          and out["stats"]["args"] == len(enc) + 2 * len(meta_) + len(tags) + sum(map(len, xf))
          and [r["name"] for r in t["dispatch.send_metadata"]["args"]] == ["i", "r"]
          and "not bound at PY_START" in t["schedule"]["args_refused"][0]
          and "gen" in t["gen.items"]["args_refused"][0] and out["meta"]["arg_faults"] == 0
          and out["meta"]["args_mode"] == "default")
    print(f"args: {out['stats']['args']} values; encode {enc[:1]}, send_metadata {meta_[:2]}, tag {tags[:1]}, "
          f"xfer {xf[:3]} (wanted {want_xf[:3]}); "
          f"readers {[(r['name'], r['reader']) for x in t.values() for r in x.get('args', [])]}; refused "
          f"{[x.get('args_refused') for x in t.values() if x.get('args_refused')]}")
    return ok


def _selftest_cut(path: str, whole: dict, tmp: str) -> bool:
    """Copies of a drain file cut anywhere (a SIGKILL mid-write) decode without
    raising, to a prefix of the whole file's slices; a cut first life followed by a
    whole one (a v1 name, a reused pid) decodes as two lives."""

    def rows(d):
        s = d["slices"]
        return list(zip(s.slot, s.fid, s.ts, s.dur, s.depth, s.flag, s.cpu, strict=True)), list(d["notes"])

    with open(path, "rb") as fh:
        data = fh.read()
    (full, full_n), ok, notes = rows(whole), True, []
    p = os.path.join(tmp, "cut.bin")
    for cut in (0, 7, 12, 100, len(data) // 3, len(data) // 2, len(data) - 5000, len(data) - 7, len(data) - 1):
        with open(p, "wb") as fh:
            fh.write(data[:max(cut, 0)])
        d = decode(p)
        got, got_n = rows(d)
        good = (got == full[:len(got)] and got_n == full_n[:len(got_n)]
                and (cut < len(data) - 7 or d["stats"]["error"] is not None))
        ok &= good
        notes.append(f"{cut}:{len(got)}/{len(got_n)}{'' if good else '!'}")
    with open(p, "wb") as fh:
        fh.write(data[:len(data) - 5000] + data)
    d0, d1 = decode(p, life=0), decode(p)
    (s0, n0), (s1, n1) = rows(d0), rows(d1)
    lives_ok = (len(d1["stats"]["lives"]) == 2 and (s1, n1) == (full, full_n)
                and s0 == full[:len(s0)] and n0 == full_n[:len(n0)] and d0["stats"]["corrupt"])
    print(f"cut copies (offset:slices/notes) {' '.join(notes)} of {len(full)}/{len(full_n)}; two lives "
          f"{[x['chunks'] for x in d1['stats']['lives']]}: {'ok' if lives_ok else 'WRONG'}")
    return ok and lives_ok


if __name__ == "__main__":
    if "--selftest-child" in sys.argv:
        rc = _selftest_child(sys.argv[sys.argv.index("--selftest-child") + 1])
        print(os.getpid())
        sys.exit(rc)
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    print(__doc__)

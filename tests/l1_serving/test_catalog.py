# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The hook's span catalog against ATOM source trees (attach/check.py), and the hook's own
record of the targets it could not arm."""

import ast
import json
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

SKILL = Path(__file__).resolve().parents[2] / "skills" / "l1-serving"
ATOM_ROOT_ENV = "ATOM_SYSPROF_ATOM_ROOT"


def test_catalog_resolves_on_the_atom_tree(sp):
    root = os.environ.get(ATOM_ROOT_ENV, "")
    if not root or not (Path(root) / "atom" / "model_engine").is_dir():
        pytest.skip(f"{ATOM_ROOT_ENV} does not name an ATOM tree (the directory holding atom/): export one, "
                    "e.g. git -C <ATOM checkout> archive origin/main atom | tar -x -C <dir>")
    rep = sp.check.check(root)
    bad = rep.failures()
    assert not bad, "\n".join(f"{r.role}: {r.module}:{r.qualname} = {r.label}: {r.status}: {r.why}" for r in bad)
    ours = [r for r in rep.results if r.module.split(".")[0] == "atom"]
    assert ours and all(r.status == "ok" or r.optional for r in ours)
    hooked = {role for role, row in sp.catalog.ROLES.items() if row["triggers"]}
    assert {r.role for r in rep.results if r.label == "trigger" and r.status == "ok"} == hooked
    # the stdlib targets resolve against this interpreter; only third-party ones stay unchecked
    assert {r.module.split(".")[0] for r in rep.results if r.status == "unchecked"} <= {"aiter", "torch"}


_TREE = {
    "atom/__init__.py": "",
    "atom/pkg/__init__.py": "def p():\n    pass\n",
    "atom/m.py": '''
        import functools

        class A:
            def f(self, x, *args, wait_out=False):
                y = x + 1
                return y

            def gen(self):
                yield 1

            if True:
                def under_if(self):
                    pass

            @functools.cache
            def cached(self):
                return 1

        class B(A):
            pass

        def outer():
            class Inner:
                def meth(self):
                    pass

            cb = lambda: 0
            return Inner, cb

        def twice(flag):
            if flag:
                def g():
                    pass
            else:
                def g():
                    pass
            return g

        alias = outer
        ''',
}

_ROLES = {"r": {"triggers": (("atom.m", "A.f"), ("atom.m", "A.loop")), "spans": (
    ("atom.m", "A.f", "a.f", "cpu,arg:wait=int(wait_out),arg:n=len(args),ret:y=y"),  # ARGS_MAX args
    ("atom.m", "A.gen", "a.gen", ""),
    ("atom.m", "A.gen", "a.gen.flagged", "gen"),
    ("atom.m", "A.under_if", "a.under_if", ""),
    ("atom.m", "A.cached", "a.cached", ""),
    ("atom.m", "B.f", "b.f", ""),
    ("atom.m", "outer.<locals>.Inner.meth", "inner", ""),
    ("atom.m", "outer.<locals>.<lambda>", "lambda", ""),
    ("atom.m", "twice.<locals>.g", "twice", ""),
    ("atom.m", "alias", "alias", ""),
    ("atom.m", "A", "a.class", ""),
    ("atom.m", "A.f", "a.f.bad_arg", "arg:z=x2,ret:w=nope"),
    ("atom.m", "A.gone", "a.gone", "opt"),
    ("atom.gone", "f", "no.module", ""),
    ("atom.pkg", "p", "pkg", ""),
    ("concurrent.futures.thread", "ThreadPoolExecutor.submit", "stdlib", ""),
    ("aiter.dist.shm_broadcast", "MessageQueue.enqueue", "third.party", ""),
)}}


def test_check_resolves_as_the_hook_does(sp, tmp_path):
    for rel, text in _TREE.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(textwrap.dedent(text))
    rep = sp.check.check(tmp_path, _ROLES)
    got = {(r.label, r.qualname): (r.status, r.optional) for r in rep.results}
    assert got == {
        ("trigger", "A.f"): ("ok", False),
        ("trigger", "A.loop"): ("missing", False),
        ("a.f", "A.f"): ("ok", False),
        ("a.gen", "A.gen"): ("refused", False),  # a generator without "gen"
        ("a.gen.flagged", "A.gen"): ("ok", False),
        ("a.under_if", "A.under_if"): ("ok", False),
        ("a.cached", "A.cached"): ("ok", False),  # the decorator is the hook's to unwrap
        ("b.f", "B.f"): ("missing", False),  # inherited: another code object's qualname
        ("inner", "outer.<locals>.Inner.meth"): ("ok", False),
        ("lambda", "outer.<locals>.<lambda>"): ("ok", False),
        ("twice", "twice.<locals>.g"): ("missing", False),  # two code objects of one qualname
        ("alias", "alias"): ("missing", False),
        ("a.class", "A"): ("missing", False),
        ("a.f.bad_arg", "A.f"): ("refused", False),
        ("a.gone", "A.gone"): ("missing", True),
        ("no.module", "f"): ("missing", False),
        ("pkg", "p"): ("ok", False),
        ("stdlib", "ThreadPoolExecutor.submit"): ("ok", False),
        ("third.party", "MessageQueue.enqueue"): ("unchecked", False),
    }
    why = {r.label: r.why for r in rep.results}
    assert "x2 is not a parameter" in why["a.f.bad_arg"] and "nope is not a local" in why["a.f.bad_arg"]
    assert why["no.module"] == "no module atom.gone"
    failing = {r.label for r in rep.failures()}
    assert "a.gone" not in failing and "third.party" not in failing
    assert failing == {"trigger", "a.gen", "b.f", "twice", "alias", "a.class", "a.f.bad_arg", "no.module"}


def test_check_cli_exit_status(sp, tmp_path):
    for rel, text in _TREE.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(textwrap.dedent(text))
    p = subprocess.run([sys.executable, "-m", "hostview.attach.check", str(tmp_path)], capture_output=True,
                       text=True, cwd=tmp_path.parent, env={**os.environ, "PYTHONPATH": str(SKILL)}, check=False)
    # the shipped catalog against a tree without ATOM's modules: every atom target absent
    assert p.returncode == 1 and "missing: atom.model_engine" in p.stdout and "failing of" in p.stdout


def test_span_target_summary_classes(sp):
    pytest.importorskip("perfetto")
    process = sp.load("hostview.export.process")
    meta = {
        "targets": [{"fid": 1, "label": "head.step"}, {"fid": 2, "label": "x.wrapped", "refused": "code is w (an alias)"}],
        "missing": [
            {"fid": 3, "module": "atom.a", "qualname": "A.f", "label": "a.f", "why": "not found in its module"},
            {"fid": 4, "module": "atom.a", "qualname": "A.g", "label": "a.g", "why": "not found in its module",
             "optional": True},
            {"fid": 5, "module": "atom.b", "qualname": "B.h", "label": "b.h", "why": "module not imported"},
            {"fid": 6, "module": "atom.b", "qualname": "B.i", "label": "b.i", "why": "module not imported"},
            {"fid": 7, "module": "atom.c", "qualname": "C.j", "label": "c.j"},  # an older hook: no cause
        ],
        "missing_n": 5,
    }
    s = process.span_target_summary(meta)
    assert (s["targets"], s["absent"], s["optional"], s["unused"], s["unclassified"], s["refused"]) == (7, 1, 1, 2, 1, 1)
    assert s["absent_names"] == "a.f (atom.a:A.f)" and s["optional_names"] == "a.g (atom.a:A.g)"
    assert s["unused_names"] == "b.h (atom.b:B.h), b.i (atom.b:B.i)" and s["refused_names"] == "x.wrapped (code is w (an alias))"
    # a header that shed its list (over 60 KiB): the unlisted ones are unclassified, never dropped
    shed = process.span_target_summary({"targets": [], "missing": meta["missing"][:2], "missing_n": 30})
    assert (shed["absent"], shed["optional"], shed["unclassified"], shed["targets"]) == (1, 1, 28, 30)
    assert process.span_target_summary({"targets": [{"fid": 1}]})["targets"] == 1


@pytest.mark.skipif(sys.version_info < (3, 12), reason="the hook needs CPython 3.12 sys.monitoring")
def test_hook_selftest_records_why_a_target_is_missing():
    # the self-test asserts a target absent from its loaded module, an absent "opt" one and one in a
    # module never imported are told apart in the drain header (and everything else it checks)
    p = subprocess.run([sys.executable, "-I", str(SKILL / "runtime" / "atom_sysprof_spans.py"), "--selftest"],
                       capture_output=True, text=True, timeout=300, check=False)
    assert p.returncode == 0 and "SELFTEST PASS" in p.stdout, p.stdout[-3000:] + p.stderr[-2000:]


_LATE_BG = '''
import runpy, sys, threading, time
run = threading.Thread.run
def late(self):
    if self.name == "toy-bg":
        time.sleep(0.5)  # scheduled late, as on a loaded host
    run(self)
threading.Thread.run = late
sys.argv = [sys.argv[1], "--selftest"]
runpy.run_path(sys.argv[0], run_name="__main__")
'''


def test_hook_selftest_arms_after_its_background_thread_is_inside():
    # the self-test expects toy-bg's bg_work call to begin unarmed; a thread that starts late must
    # still be inside it before the main thread arms the hook
    p = subprocess.run([sys.executable, "-I", "-c", _LATE_BG, str(SKILL / "runtime" / "atom_sysprof_spans.py")],
                       capture_output=True, text=True, timeout=300, check=False)
    assert p.returncode == 0 and "SELFTEST PASS" in p.stdout, p.stdout[-3000:] + p.stderr[-2000:]


@pytest.mark.skipif(sys.version_info < (3, 12), reason="the hook needs CPython 3.12 sys.monitoring")
def test_hook_cut_check_tears_a_chunk_that_ends_5000_bytes_before_the_end(sp, tmp_path):
    # the cut-copy check builds a torn first life followed by a whole one; when its cut lands
    # on a chunk boundary, the first life is not torn and the check fails a correct decoder
    spans, drain = sp.load("atom_sysprof_spans"), sp.load("drain")
    meta = json.dumps({"role": "pp_head", "targets": [{"fid": 1, "label": "step"}]}).encode()
    ring = bytearray(drain.BASE)
    drain.HDR.pack_into(ring, 0, drain.HDR_MAGIC, 1, 4242, drain.REC.size, 1024, 0, 0, 0, len(meta))
    ring[drain.HDR.size : drain.HDR.size + len(meta)] = meta
    recs = [drain.REC.pack(1000 * k, k, 1, (spans.ENTER, spans.EXIT)[k % 2], 1) for k in range(318)]
    path = tmp_path / "spans.bin"
    fd = os.open(path, os.O_RDWR | os.O_CREAT)
    try:
        good = drain.write_header(fd, ring, drain.write_block(fd))
        good = drain.write_records(fd, ring, 0, 10, [(0, b"".join(recs[:10]))], good)
        boundary = good
        good = drain.write_records(fd, ring, 10, 318, [(0, b"".join(recs[10:]))], good)
    finally:
        os.close(fd)
    assert good - boundary == 5000
    whole = spans.decode(str(path))
    assert len(whole["slices"]) == 159 and whole["stats"]["error"] is None
    assert spans._selftest_cut(str(path), whole, str(tmp_path))


_ARG_TREE = '''
def f_grammar(a):
    pass

def f_reserved(a):
    pass

def f_many(a, b, c, d):
    pass

def f_twice(a):
    pass

def f_token(a):
    pass

def f_ok(a, *, k=0):
    x = a
    return x

def g_args(a):
    yield a

def outer(x):
    y = 2

    def reads_x(z):
        return x + z

    def reads_none(z):
        return z

    return reads_x, reads_none, y

def in_genexp(a):
    return (lambda: 0 for _ in a)
'''

_ARG_SPANS = (
    ("atom.n", "f_grammar", "grammar", "arg:s=a+1"),
    ("atom.n", "f_reserved", "reserved", "arg:cpu_ms=a"),
    ("atom.n", "f_many", "many", "arg:a=a,arg:b=b,arg:c=c,arg?:d=d"),  # opt-in args count too
    ("atom.n", "f_twice", "twice", "arg:n=len(a),ret:n=int(_rv)"),
    ("atom.n", "f_token", "bad.token", "arg:Bad=a"),
    ("atom.n", "f_ok", "ok", "arg:k=int(k),arg:s=a.b[0],ret:x=len(x)"),
    ("atom.n", "f_ok", "same.code", ""),
    ("atom.n", "g_args", "gen.args", "gen,arg:n=len(a)"),
    ("atom.n", "outer.<locals>.reads_x", "closure", "arg:x=x,ret:r=_rv"),
    ("atom.n", "outer.<locals>.reads_none", "no.closure", "arg:y=y"),
    ("atom.n", "in_genexp.<locals>.<lambda>", "genexp", ""),  # in the generator expression's code
)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="the hook needs CPython 3.12 sys.monitoring")
def test_check_arg_rules_are_the_hooks(sp, tmp_path):
    (tmp_path / "atom").mkdir()
    (tmp_path / "atom/__init__.py").write_text("")
    (tmp_path / "atom/n.py").write_text(textwrap.dedent(_ARG_TREE))
    got = {r.label: r for r in sp.check.check(tmp_path, {"r": {"triggers": (), "spans": _ARG_SPANS}}).results}
    assert {k: r.status for k, r in got.items()} == {
        "grammar": "refused", "reserved": "refused", "many": "refused", "twice": "refused", "bad.token": "refused",
        "ok": "ok", "same.code": "refused", "gen.args": "refused", "closure": "ok", "no.closure": "refused",
        "genexp": "missing"}
    assert got["same.code"].why == "same code as ok" and "more than 3 args" in got["many"].why
    # the oracle is the hook itself: its lookup and its arg compiler on the same source
    spans = sp.load("atom_sysprof_spans")
    assert (sp.check.ARGS_MAX, sp.check._ARG_RESERVED, sp.check._ARG_TOKEN.pattern) == (
        spans.ARGS_MAX, spans._ARG_RESERVED, spans._ARG_TOKEN.pattern)
    mod = types.ModuleType("atom.n")
    exec(compile(textwrap.dedent(_ARG_TREE), "n.py", "exec"), mod.__dict__)  # noqa: S102 - the fixture above
    for _m, qual, label, flags in _ARG_SPANS:
        if label in ("same.code", "bad.token"):  # the hook's arm-time refusal; a token it reads as a plain flag
            continue
        try:
            code = spans._lookup(mod, qual)
        except (AttributeError, TypeError):
            assert got[label].status == "missing", label
            continue
        _plain, specs = spans._flag_tokens(flags)
        bad = spans._build_caps(code, specs, bool(code.co_flags & spans._GEN_FLAGS))[2]
        assert bool(bad) == (got[label].status == "refused"), (label, bad, got[label].why)
    for expr in ("a", "a.b", "a[0]", "a[-1]", 'a["k"]', "len(a)", "int(a.b[0])", "a + 1", "a.__class__", "a[b]",
                 "f(a)", "len(*a)", "len(a, b)", "(a, b)", "a()", "-a", "a[0:1]"):
        def names(fn, expr=expr):
            try:
                return fn(ast.parse(expr, mode="eval").body)
            except ValueError:
                return "refused"
        assert names(sp.check._arg_names) == names(spans._arg_names), expr

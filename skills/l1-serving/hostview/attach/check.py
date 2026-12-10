# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM sysprof: check the span catalog against an ATOM source tree by AST (stdlib only).

``python -m hostview.attach.check <atom-root>`` parses every catalog module the tree
holds, without importing it, and resolves each target and trigger the way the hook does
(spans.py ``_lookup``): a def in the named module's class / function body itself (the hook
refuses an inherited one; a re-exported one is not followed: name the defining module),
``<locals>`` searched through the enclosing function's body (CPython 3.12 scopes: a
generator expression is its own code object), exactly one match. It also checks what the
hook refuses at arm time: the same code armed twice in a role, a generator without the
"gen" flag, and every ``arg:`` / ``ret:`` token as spans.py ``_build_caps`` reads it (its
grammar, a reserved or repeated name, at most ARGS_MAX, none on a generator, a start arg
reading a parameter or a closure name only), the opt-in ``arg?:`` / ``ret?:`` ones too.

Modules outside ``atom`` resolve against the running interpreter's stdlib; others (aiter,
torch) are reported as unchecked. A target flagged "opt" may be absent from an ATOM build
(the hook lists it as missing, expected); every other absent target is a failure.
"""

from __future__ import annotations

import ast
import re
import sys
import sysconfig
from dataclasses import dataclass, field
from pathlib import Path

try:
    from . import catalog as _catalog
except ImportError:  # run as a file next to the catalog
    import catalog as _catalog  # type: ignore[no-redef]

_FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)
_SCOPES = (*_FUNCS, ast.ClassDef, ast.Lambda)
_BLOCKS = (ast.If, ast.Try, getattr(ast, "TryStar", ast.Try), ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While)
# spans.py's, kept equal by tests/l1_serving (the hook needs 3.12, this module runs on 3.10)
_ARG_TOKEN = re.compile(r"^(arg|ret)(\?)?:([a-z][a-z0-9_]*)=(.+)$")
_ARG_RESERVED = frozenset({"cpu_ms", "offcpu_ms", "flags", "queue_ms", "collected"})
ARGS_MAX = 3


@dataclass
class Result:
    role: str
    module: str
    qualname: str
    label: str  # the span label; "trigger" for a role's trigger
    flags: str
    status: str  # ok | missing | refused | unchecked
    why: str = ""
    optional: bool = False
    path: str = ""
    line: int = 0


@dataclass
class Report:
    root: str
    results: list[Result] = field(default_factory=list)

    def failures(self) -> list[Result]:
        """Refused targets, and absent ones not flagged "opt"."""
        return [r for r in self.results if r.status == "refused" or (r.status == "missing" and not r.optional)]


def flag_set(flags: str) -> set[str]:
    """A catalog flags string's plain flags (cpu, gen, opt), without the arg tokens."""
    return {t.strip() for t in flags.split(",") if t.strip() and ":" not in t}


def _module_file(module: str, roots: list[Path]) -> Path | None:
    rel = Path(*module.split("."))
    for root in roots:
        for p in (root / rel.with_suffix(".py"), root / rel / "__init__.py"):
            if p.is_file():
                return p
    return None


def _children(body: list[ast.stmt]):
    """Defs a module or class body binds at its own level (also under if / try / with / loops)."""
    for node in body:
        if isinstance(node, (*_FUNCS, ast.ClassDef)):
            yield node
        elif isinstance(node, _BLOCKS):
            for name in ("body", "orelse", "finalbody"):
                yield from _children(getattr(node, name, None) or [])
            for h in getattr(node, "handlers", None) or []:
                yield from _children(h.body)
        elif isinstance(node, ast.Match):
            for case in node.cases:
                yield from _children(case.body)


def _own_scope(node: ast.AST) -> list[ast.AST]:
    """The child nodes in the same code object: a generator expression keeps only its first
    iterable (evaluated by the enclosing code); its body is a code object of its own."""
    if isinstance(node, ast.GeneratorExp):
        return [node.generators[0].iter]
    return list(ast.iter_child_nodes(node))


def _nested(fn: ast.AST):
    """Defs, classes and lambdas in a function's own body (not in a nested scope's): the code
    objects among its constants."""
    stack = list(ast.iter_child_nodes(fn))
    while stack:
        node = stack.pop()
        if isinstance(node, _SCOPES):
            yield node
        else:
            stack.extend(_own_scope(node))


def _name(node: ast.AST) -> str:
    return "<lambda>" if isinstance(node, ast.Lambda) else node.name  # type: ignore[attr-defined]


def resolve(tree: ast.Module, qualname: str) -> tuple[ast.AST | None, str]:
    """The function ``qualname`` names in a module's AST -> (node, "") or (None, why)."""
    parts = qualname.split(".")
    node: ast.AST = tree
    i = 0
    while i < len(parts):
        local = parts[i] == "<locals>"
        if local:
            if not isinstance(node, _FUNCS):
                return None, f"{'.'.join(parts[:i])} is not a function"
            i += 1
            if i == len(parts):
                return None, "nothing after <locals>"
            found = [n for n in _nested(node) if _name(n) == parts[i]]
        elif isinstance(node, (ast.Module, ast.ClassDef)):
            found = [n for n in _children(node.body) if n.name == parts[i]]
        else:
            return None, f"{'.'.join(parts[:i])} is a function: a name in it needs <locals>"
        if not found:
            return None, f"no {'.'.join(parts[:i + 1])}"
        if local and len(found) > 1:
            return None, f"{len(found)} code objects named {'.'.join(parts[:i + 1])} (the hook needs one)"
        node = found[-1]  # in a module or class body the last def wins, as at run time
        i += 1
    if not isinstance(node, (*_FUNCS, ast.Lambda)):
        return None, f"{qualname} is a class, not a function"
    return node, ""


def is_generator(fn: ast.AST) -> bool:
    if isinstance(fn, ast.AsyncFunctionDef):
        return True
    stack = list(ast.iter_child_nodes(fn))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.Yield, ast.YieldFrom)):
            return True
        if not isinstance(node, _SCOPES):
            stack.extend(ast.iter_child_nodes(node))
    return False


def _params(fn: ast.AST) -> set[str]:
    a = fn.args  # type: ignore[attr-defined]
    names = {x.arg for x in (*a.posonlyargs, *a.args, *a.kwonlyargs)}
    names.update(x.arg for x in (a.vararg, a.kwarg) if x is not None)
    return names


def _locals(fn: ast.AST) -> set[str]:
    out = _params(fn)
    stack = list(ast.iter_child_nodes(fn))
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            out.add(node.id)
        elif isinstance(node, ast.alias):
            out.add((node.asname or node.name).split(".")[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            out.add(node.name)
        if isinstance(node, _SCOPES):
            if not isinstance(node, ast.Lambda):
                out.add(node.name)
            continue
        stack.extend(_own_scope(node))
    return out


def _free_vars(tree: ast.Module, qualname: str, fn: ast.AST) -> set[str]:
    """The names ``fn`` reads from its enclosing functions (its code's co_freevars), which the
    hook lets a start arg read beside the parameters."""
    outer: set[str] = set()
    scopes = qualname.split(".<locals>.")
    for i in range(1, len(scopes)):
        enc, _ = resolve(tree, ".<locals>.".join(scopes[:i]))
        if isinstance(enc, _FUNCS):
            outer |= _locals(enc)
    loads, declared = set(), set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            loads.add(node.id)
        elif isinstance(node, ast.Nonlocal):
            declared.update(node.names)
    return ((loads - _locals(fn)) | declared) & outer


def _arg_names(node: ast.AST) -> set[str]:
    """spans.py's arg grammar: the names an expression reads, ValueError outside it (a local,
    local.attr, local[int or str constant], len(x), int(x), nested)."""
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


def _arg_problems(fn: ast.AST, flags: str, free: set[str] | frozenset = frozenset()) -> list[str]:
    """arg: / ret: tokens the hook refuses (spans._build_caps), the opt-in ones too: outside its
    grammar, a reserved or repeated name, past ARGS_MAX, any on a generator, a start arg reading
    other than a parameter or a closure name, a return arg other than a local or _rv."""
    bad, seen, every = [], set(), None
    gen, params = is_generator(fn), _params(fn) | set(free)
    for tok in filter(None, (s.strip() for s in flags.split(","))):
        at, sep, _rest = tok.partition(":")
        if not sep or at.rstrip("?") not in ("arg", "ret"):
            continue
        m = _ARG_TOKEN.match(tok)
        if not m:
            bad.append(f"{tok}: not an arg token (the hook reads it as a plain flag)")
            continue
        start, name, expr = m[1] == "arg", m[3], m[4].strip()
        if gen:
            bad.append(f"{name}: a 'gen' target takes no args")
            continue
        if name in seen or name in _ARG_RESERVED:
            bad.append(f"{name}: a duplicate or reserved name")
            continue
        try:
            used = _arg_names(ast.parse(expr, mode="eval").body)
        except (SyntaxError, ValueError) as exc:
            bad.append(f"{name}={expr}: {exc}")
            continue
        if start:
            allowed, what = params, "a parameter"
        else:
            every = every if every is not None else _locals(fn) | set(free) | {"_rv"}
            allowed, what = every, "a local"
        if used - allowed:
            bad.append(f"{name}={expr}: {', '.join(sorted(used - allowed))} is not {what}")
            continue
        if len(seen) == ARGS_MAX:
            bad.append(f"{name}: more than {ARGS_MAX} args")
            continue
        seen.add(name)
    return bad


def check(atom_root: str | Path, roles: dict | None = None) -> Report:
    """Every trigger and target of ``roles`` (the catalog's by default) against ``atom_root``,
    the directory that holds the ``atom`` package."""
    roles = _catalog.ROLES if roles is None else roles
    roots = {True: [Path(atom_root)], False: [Path(sysconfig.get_paths()["stdlib"])]}
    trees: dict[str, tuple[Path, ast.Module] | None] = {}
    report = Report(str(atom_root))

    def tree_of(module: str):
        if module not in trees:
            path = _module_file(module, roots[module.split(".")[0] == "atom"])
            trees[module] = (path, ast.parse(path.read_text(encoding="utf-8"), str(path))) if path else None
        return trees[module]

    for role, spec in roles.items():
        armed: dict[int, str] = {}  # id(def node) -> the label armed on it: the hook refuses that code twice
        items = [(m, q, "trigger", "", True) for m, q in spec["triggers"]] + [(*s, False) for s in spec["spans"]]
        for module, qual, label, flags, trigger in items:
            r = Result(role, module, qual, label, flags, "ok", optional="opt" in flag_set(flags))
            report.results.append(r)
            got = tree_of(module)
            if got is None:
                if module.split(".")[0] == "atom":
                    r.status, r.why = "missing", f"no module {module}"
                else:
                    r.status, r.why = "unchecked", "not in the ATOM tree or the stdlib"
                continue
            r.path = str(got[0])
            node, why = resolve(got[1], qual)
            if node is None:
                r.status, r.why = "missing", why
                continue
            r.line = getattr(node, "lineno", 0)
            refusing = [f"same code as {armed[id(node)]}"] if not trigger and id(node) in armed else []
            if is_generator(node) and "gen" not in flag_set(flags):
                refusing.append("a generator without the 'gen' flag")
            free = _free_vars(got[1], qual, node) if ".<locals>." in qual else set()
            problems = refusing + _arg_problems(node, flags, free)
            if problems:
                r.status, r.why = "refused", "; ".join(problems)
            if not trigger and not refusing:  # armed, its bad args left out
                armed[id(node)] = label
    return report


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m hostview.attach.check", description=__doc__.splitlines()[0])
    ap.add_argument("atom_root", help="the directory that holds the atom package (an ATOM checkout)")
    ap.add_argument("--all", action="store_true", help="list every target, not only the absent and refused ones")
    a = ap.parse_args(argv)
    rep = check(a.atom_root)
    by_role: dict[str, list[Result]] = {}
    for r in rep.results:
        by_role.setdefault(r.role, []).append(r)
    for role, rs in by_role.items():
        n = {s: sum(r.status == s for r in rs) for s in ("ok", "missing", "refused", "unchecked")}
        print(f"{role}: {len(rs)} targets and triggers: " + ", ".join(f"{v} {k}" for k, v in n.items() if v))
        for r in rs:
            if a.all or r.status in ("missing", "refused"):
                opt = " (opt)" if r.optional else ""
                print(f"  {r.status}{opt}: {r.module}:{r.qualname} = {r.label}" + (f": {r.why}" if r.why else ""))
    bad = rep.failures()
    print(f"{len(bad)} failing of {len(rep.results)}" + (": refused, or absent and not 'opt'" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
